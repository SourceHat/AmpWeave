//! Causal mel reconstruction with the saved LTX VAE's FP32 arithmetic.
use super::{Const, Gpu, Ptr, status};
use ampweave_core::{
    ltx::{AudioConv, AudioDecoderLayout, AudioResBlock},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use std::ptr;

const TILE: usize = 512;

#[repr(C)]
struct Shape {
    time: i32,
    bins: i32,
    channels: i32,
}

impl Shape {
    fn new([time, bins, channels]: [usize; 3]) -> Result<Self> {
        Ok(Self {
            time: time.try_into()?,
            bins: bins.try_into()?,
            channels: channels.try_into()?,
        })
    }
}

unsafe extern "C" {
    fn ampweave_ltx_audio_ingress(
        s: Ptr,
        x: Const,
        mean: Const,
        stddev: Const,
        out: Ptr,
        shape: Shape,
    ) -> i32;
    fn ampweave_ltx_audio_columns(
        s: Ptr,
        x: Const,
        dst: Ptr,
        shape: Shape,
        first: i32,
        rows: i32,
        up: bool,
    ) -> i32;
    fn ampweave_ltx_audio_norm_silu(s: Ptr, x: Const, out: Ptr, rows: i32, width: i32) -> i32;
    fn ampweave_ltx_audio_merge(
        s: Ptr,
        x: Ptr,
        bias: Const,
        residual: Const,
        width: i32,
        n: usize,
    ) -> i32;
}

/// FP32 rows in [time, frequency, channel] order.
pub struct DecodedMel {
    pub shape: [usize; 3],
    pub values: CudaSlice<f32>,
}

impl DecodedMel {
    fn allocate(g: &Gpu, shape: [usize; 3]) -> Result<Self> {
        let n = shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| n > 0)
            .context("invalid LTX audio plane")?;
        Ok(Self {
            shape,
            values: unsafe { g.overwritten(n)? },
        })
    }

    fn normalize(&self, g: &Gpu) -> Result<Self> {
        let mut h = Self::allocate(g, self.shape)?;
        let width = self.shape[2];
        status(
            unsafe {
                ampweave_ltx_audio_norm_silu(
                    g.raw(),
                    g.read(&self.values),
                    g.write(&mut h.values),
                    (self.values.len() / width).try_into()?,
                    width.try_into()?,
                )
            },
            "LTX audio pixel norm and SiLU",
        )?;
        Ok(h)
    }
}

fn words(weights: &WeightArchive, key: &str) -> Result<Vec<f32>> {
    Ok(weights
        .read_u16(key)?
        .into_iter()
        .map(|x| bf16::from_bits(x).to_f32())
        .collect())
}

struct Conv {
    input: usize,
    output: usize,
    taps: usize,
    weights: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

impl Conv {
    fn load(g: &Gpu, weights: &WeightArchive, c: &AudioConv) -> Result<Self> {
        let taps = c.kernel * c.kernel;
        let raw = weights.read_u16(&format!("{}.weight", c.tensor))?;
        let mut matrix = vec![0f32; raw.len()];
        for (src, dst) in raw
            .chunks_exact(c.input * taps)
            .zip(matrix.chunks_exact_mut(c.input * taps))
        {
            for j in 0..c.input {
                for k in 0..taps {
                    dst[k * c.input + j] = bf16::from_bits(src[j * taps + k]).to_f32();
                }
            }
        }
        Ok(Self {
            input: c.input,
            output: c.output,
            taps,
            weights: g.upload(&matrix)?,
            bias: g.upload(&words(weights, &format!("{}.bias", c.tensor))?)?,
        })
    }

    fn forward(
        &self,
        g: &Gpu,
        input: &DecodedMel,
        columns: &mut CudaSlice<f32>,
        up: bool,
        residual: Option<&DecodedMel>,
    ) -> Result<DecodedMel> {
        let [time, bins, channels] = input.shape;
        ensure!(
            channels == self.input && (!up || self.taps == 9),
            "wrong LTX mel convolution input"
        );
        let geometry = if up {
            [
                time.checked_mul(2).context("LTX mel time")? - 1,
                bins.checked_mul(2).context("LTX mel bins")?,
                self.output,
            ]
        } else {
            [time, bins, self.output]
        };
        let mut out = DecodedMel::allocate(g, geometry)?;
        let rows = out.values.len() / self.output;
        let width = self.input * self.taps;
        let _: i32 = rows.try_into()?;
        if self.taps == 1 {
            g.gemm_f32(
                &input.values,
                &self.weights,
                &mut out.values,
                (rows, width, self.output),
                true,
            )?;
        } else {
            for first in (0..rows).step_by(TILE) {
                let take = TILE.min(rows - first);
                let mut col = columns.slice_mut(..take * width);
                status(
                    unsafe {
                        ampweave_ltx_audio_columns(
                            g.raw(),
                            g.read(&input.values),
                            g.write(&mut col),
                            Shape::new(input.shape)?,
                            first.try_into()?,
                            take.try_into()?,
                            up,
                        )
                    },
                    "LTX causal mel convolution gather",
                )?;
                let mut dst = out
                    .values
                    .slice_mut(first * self.output..(first + take) * self.output);
                g.gemm_f32_view(
                    &col,
                    &self.weights,
                    &mut dst,
                    (take, width, self.output),
                    true,
                )?;
            }
        }
        ensure!(
            residual.is_none_or(|r| r.shape == geometry),
            "wrong LTX mel residual shape"
        );
        let skip = residual.map_or(ptr::null(), |x| g.read(&x.values));
        status(
            unsafe {
                ampweave_ltx_audio_merge(
                    g.raw(),
                    g.write(&mut out.values),
                    g.read(&self.bias),
                    skip,
                    self.output.try_into()?,
                    out.values.len(),
                )
            },
            "LTX mel convolution bias and residual",
        )?;
        Ok(out)
    }
}

struct Residual {
    first: Conv,
    second: Conv,
    shortcut: Option<Conv>,
}

impl Residual {
    fn load(g: &Gpu, w: &WeightArchive, c: &AudioResBlock) -> Result<Self> {
        Ok(Self {
            first: Conv::load(g, w, &c.first)?,
            second: Conv::load(g, w, &c.second)?,
            shortcut: c
                .shortcut
                .as_ref()
                .map(|v| Conv::load(g, w, v))
                .transpose()?,
        })
    }

    fn forward(
        &self,
        g: &Gpu,
        input: &DecodedMel,
        columns: &mut CudaSlice<f32>,
    ) -> Result<DecodedMel> {
        let h = self
            .first
            .forward(g, &input.normalize(g)?, columns, false, None)?;
        let h = h.normalize(g)?;
        let short = self
            .shortcut
            .as_ref()
            .map(|c| c.forward(g, input, columns, false, None))
            .transpose()?;
        self.second
            .forward(g, &h, columns, false, Some(short.as_ref().unwrap_or(input)))
    }
}

struct Stage {
    blocks: Vec<Residual>,
    upsample: Option<Conv>,
}

pub struct AudioMelDecoder {
    pub layout: AudioDecoderLayout,
    mean: CudaSlice<f32>,
    deviation: CudaSlice<f32>,
    ingress: Conv,
    middle: [Residual; 2],
    stages: Vec<Stage>,
    egress: Conv,
    column_words: usize,
}

impl AudioMelDecoder {
    pub fn load(g: &Gpu, weights: &WeightArchive) -> Result<Self> {
        let layout = AudioDecoderLayout::open(weights)?;
        let [mean, deviation] = AudioDecoderLayout::STATISTICS;
        let width = layout
            .stages
            .iter()
            .flat_map(|s| s.blocks.iter().map(|b| b.second.input))
            .chain([layout.ingress.output, layout.ingress.input])
            .max()
            .unwrap();
        let mut stages = Vec::new();
        for s in &layout.stages {
            let blocks = s
                .blocks
                .iter()
                .map(|b| Residual::load(g, weights, b))
                .collect::<Result<_>>()?;
            let upsample = s
                .upsample
                .as_ref()
                .map(|v| Conv::load(g, weights, v))
                .transpose()?;
            stages.push(Stage { blocks, upsample });
        }
        Ok(Self {
            mean: g.upload(&words(weights, mean)?)?,
            deviation: g.upload(&words(weights, deviation)?)?,
            ingress: Conv::load(g, weights, &layout.ingress)?,
            middle: [
                Residual::load(g, weights, &layout.middle[0])?,
                Residual::load(g, weights, &layout.middle[1])?,
            ],
            egress: Conv::load(g, weights, &layout.egress)?,
            stages,
            layout,
            column_words: TILE * 9 * width,
        })
    }

    /// Decode normalized FP32 [channel,time,frequency] latents into stereo mel frames.
    pub fn forward(&self, g: &Gpu, latents: &CudaSlice<f32>, time: usize) -> Result<DecodedMel> {
        self.forward_observed(g, latents, time, |_, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn forward_observed(
        &self,
        g: &Gpu,
        latents: &CudaSlice<f32>,
        time: usize,
        mut observe: impl FnMut(usize, &DecodedMel) -> Result<()>,
    ) -> Result<DecodedMel> {
        let l = self.layout.latent;
        let mut input = DecodedMel::allocate(g, [time, l.frequencies, l.channels])?;
        ensure!(
            input.values.len() == latents.len(),
            "wrong LTX mel latent shape"
        );
        status(
            unsafe {
                ampweave_ltx_audio_ingress(
                    g.raw(),
                    g.read(latents),
                    g.read(&self.mean),
                    g.read(&self.deviation),
                    g.write(&mut input.values),
                    Shape::new(input.shape)?,
                )
            },
            "LTX mel denormalization",
        )?;
        observe(0, &input)?;
        let mut columns = unsafe { g.overwritten(self.column_words)? };
        let mut h = self.ingress.forward(g, &input, &mut columns, false, None)?;
        drop(input);
        for block in &self.middle {
            h = block.forward(g, &h, &mut columns)?;
        }
        observe(1, &h)?;
        for (i, stage) in self.stages.iter().enumerate() {
            for block in &stage.blocks {
                h = block.forward(g, &h, &mut columns)?;
            }
            if let Some(up) = &stage.upsample {
                h = up.forward(g, &h, &mut columns, true, None)?;
            }
            observe(i + 2, &h)?;
        }
        let out = self
            .egress
            .forward(g, &h.normalize(g)?, &mut columns, false, None)?;
        ensure!(
            out.shape == self.layout.mel_shape(time)?,
            "wrong final LTX mel geometry"
        );
        Ok(out)
    }
}
