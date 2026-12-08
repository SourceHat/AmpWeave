//! Per-block learned LTX modulation, indexed by compact timestep rows.
use super::{
    Const, Gpu, Ptr,
    ltx_time::{AvTime, TimeIndex},
    status,
};
use ampweave_core::{
    ltx::{Checkpoint, TimeRole},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use half::bf16;
use std::ops::Range;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub width: u32,
    pub parts: u32,
    pub slots: u32,
    pub first: u32,
    pub stride: u32,
}

/// Learned tables are stored in FP32 or BF16 and enter the transformer in BF16.
pub(super) fn learned_words(
    archive: &WeightArchive,
    key: &str,
    span: Range<usize>,
) -> Result<Vec<u16>> {
    let t = archive.tensor(key)?;
    let dtype = t.dtype;
    let bytes = |start: usize, len: usize, size: usize| -> Result<Vec<u8>> {
        let offset = start
            .checked_mul(size)
            .context("LTX table offset overflow")?;
        let len = len.checked_mul(size).context("LTX table length overflow")?;
        archive.read_slice(key, offset.try_into()?, len)
    };
    Ok(match dtype {
        Dtype::F32 => bytes(span.start, span.len(), 4)?
            .chunks_exact(4)
            .map(|b| bf16::from_f32(f32::from_le_bytes(b.try_into().unwrap())).to_bits())
            .collect(),
        Dtype::Bf16 => bytes(span.start, span.len(), 2)?
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        _ => anyhow::bail!("unsupported LTX learned table dtype: {key}"),
    })
}

unsafe extern "C" {
    pub(super) fn ampweave_ltx_merge_modulation(
        s: Ptr,
        learned: Const,
        time: Const,
        out: Ptr,
        n: usize,
        period: usize,
    ) -> i32;
    pub(super) fn ampweave_ltx_adaptive_norm(
        s: Ptr,
        x: Const,
        mods: Const,
        map: Const,
        out: Ptr,
        l: Layout,
        rows: u32,
        shift: u32,
        scale: u32,
        mode: u32,
    ) -> i32;
    fn ampweave_ltx_gated_residual(
        s: Ptr,
        state: Ptr,
        branch: Const,
        mods: Const,
        map: Const,
        l: Layout,
        rows: u32,
        part: u32,
        fused: bool,
    ) -> i32;
}

#[derive(Clone, Copy)]
pub enum AffineMode {
    FusedRms,
    StagedRms,
    NoNorm,
}

struct Learned {
    role: TimeRole,
    width: usize,
    parts: usize,
    values: CudaSlice<u16>,
}

pub struct BlockTables {
    learned: Vec<Learned>,
}

impl BlockTables {
    pub fn load(g: &Gpu, pack: &Checkpoint, block: usize) -> Result<Self> {
        ensure!(block < pack.layers, "LTX modulation block out of range");
        let mut learned = Vec::new();
        for spec in pack.timestep_blocks()? {
            use TimeRole::*;
            let (name, total_parts, first_part) = match spec.role {
                VideoSelf => ("scale_shift_table", spec.parts, 0),
                AudioSelf => ("audio_scale_shift_table", spec.parts, 0),
                VideoPrompt => ("prompt_scale_shift_table", 2, 0),
                AudioPrompt => ("audio_prompt_scale_shift_table", 2, 0),
                VideoCross => ("scale_shift_table_a2v_ca_video", 5, 0),
                AudioCross => ("scale_shift_table_a2v_ca_audio", 5, 0),
                AudioToVideoGate => ("scale_shift_table_a2v_ca_video", 5, 4),
                VideoToAudioGate => ("scale_shift_table_a2v_ca_audio", 5, 4),
            };
            let key = format!("model.diffusion_model.transformer_blocks.{block}.{name}");
            let t = pack.denoiser.tensor(&key)?;
            ensure!(
                t.shape == [total_parts, spec.width],
                "wrong LTX learned modulation shape: {key}"
            );
            let start = first_part * spec.width;
            let count = spec.parts * spec.width;
            // Comfy casts these FP32 checkpoint tables before adding the BF16 timestep.
            let values = learned_words(&pack.denoiser, &key, start..start + count)?;
            learned.push(Learned {
                role: spec.role,
                width: spec.width,
                parts: spec.parts,
                values: g.upload(&values)?,
            });
        }
        Ok(Self { learned })
    }

    pub fn prepare<'a>(&self, g: &Gpu, step: &'a AvTime) -> Result<BlockModulations<'a>> {
        let mut values = Vec::with_capacity(self.learned.len());
        for base in &self.learned {
            let clock = step
                .clocks
                .iter()
                .find(|c| c.role == base.role)
                .context("missing LTX timestep projection")?;
            let n = clock.modulation.len();
            let period = base.values.len();
            ensure!(
                n > 0 && n.is_multiple_of(period),
                "LTX modulation shape mismatch"
            );
            use TimeRole::*;
            let map = match base.role {
                VideoSelf | VideoCross => Some(&step.video),
                AudioSelf | AudioCross => Some(&step.audio),
                _ => None,
            };
            ensure!(
                map.is_some() || n == period,
                "LTX broadcast modulation does not have one row"
            );
            let mut out = unsafe { g.overwritten(n)? };
            status(
                unsafe {
                    ampweave_ltx_merge_modulation(
                        g.raw(),
                        g.read(&base.values),
                        g.read(&clock.modulation),
                        g.write(&mut out),
                        n,
                        period,
                    )
                },
                "LTX learned and timestep modulation",
            )?;
            values.push(Modulation {
                role: base.role,
                width: base.width,
                parts: base.parts,
                slots: n / period,
                map,
                values: out,
            });
        }
        Ok(BlockModulations { values })
    }
}

pub struct BlockModulations<'a> {
    values: Vec<Modulation<'a>>,
}

impl BlockModulations<'_> {
    pub fn get(&self, role: TimeRole) -> Result<&Modulation<'_>> {
        self.values
            .iter()
            .find(|m| m.role == role)
            .context("missing LTX block modulation")
    }
}

pub struct Modulation<'a> {
    role: TimeRole,
    width: usize,
    parts: usize,
    slots: usize,
    map: Option<&'a TimeIndex>,
    values: CudaSlice<u16>,
}

impl Modulation<'_> {
    pub fn compact(&self) -> &CudaSlice<u16> {
        &self.values
    }

    fn layout(&self, g: &Gpu, first: usize, len: usize) -> Result<(Layout, Const, u32)> {
        ensure!(
            len > 0 && len.is_multiple_of(self.width),
            "invalid LTX modulation row span"
        );
        let rows = len / self.width;
        let (slots, stride) = if let Some(map) = self.map {
            map.device_span(g, first, rows)?
        } else {
            (std::ptr::null(), 1)
        };
        Ok((
            Layout {
                width: self.width.try_into()?,
                parts: self.parts.try_into()?,
                slots: self.slots.try_into()?,
                first: first.try_into()?,
                stride,
            },
            slots,
            rows.try_into()?,
        ))
    }

    pub fn transform(
        &self,
        g: &Gpu,
        first: usize,
        input: &impl DevicePtr<u16>,
        out: &mut impl DevicePtrMut<u16>,
        [shift, scale]: [u32; 2],
        mode: AffineMode,
    ) -> Result<()> {
        ensure!(out.len() == input.len(), "LTX adaptive output span");
        let (layout, map, rows) = self.layout(g, first, input.len())?;
        status(
            unsafe {
                ampweave_ltx_adaptive_norm(
                    g.raw(),
                    g.read_view(input),
                    g.read(&self.values),
                    map,
                    g.write(out),
                    layout,
                    rows,
                    shift,
                    scale,
                    mode as u32,
                )
            },
            "LTX adaptive normalization",
        )
    }

    pub fn add_residual(
        &self,
        g: &Gpu,
        first: usize,
        state: &mut impl DevicePtrMut<u16>,
        branch: &impl DevicePtr<u16>,
        gate: u32,
        fused: bool,
    ) -> Result<()> {
        ensure!(branch.len() == state.len(), "LTX gated residual span");
        let (layout, map, rows) = self.layout(g, first, state.len())?;
        status(
            unsafe {
                ampweave_ltx_gated_residual(
                    g.raw(),
                    g.write(state),
                    g.read_view(branch),
                    g.read(&self.values),
                    map,
                    layout,
                    rows,
                    gate,
                    fused,
                )
            },
            "LTX gated residual",
        )
    }
}
