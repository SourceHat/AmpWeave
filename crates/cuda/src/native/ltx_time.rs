//! Original LTX adaptive normalisation projections, one row per distinct time.
use super::{Const, Gpu, Ptr, inkling::loader::Stager, status};
use ampweave_core::{
    ltx::{Checkpoint, TimeBlock, TimeRole, TimeRows, TimeStep, sinusoidal_time},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;

unsafe extern "C" {
    fn ampweave_ltx_bias(
        stream: Ptr,
        input: Const,
        bias: Const,
        out: Ptr,
        width: usize,
        count: usize,
    ) -> i32;
}

struct Dense {
    input: usize,
    output: usize,
    weight: CudaSlice<u16>,
    bias: CudaSlice<u16>,
}

impl Dense {
    fn load(
        archive: &WeightArchive,
        stager: &mut Stager<'_>,
        prefix: &str,
        (suffix, input, output): (&str, usize, usize),
    ) -> Result<Self> {
        let mut read = |kind: &str| {
            let name = format!("{prefix}.{suffix}.{kind}");
            let bytes = archive.tensor(&name)?.byte_len().try_into()?;
            stager.upload(&mut archive.open_tensor(&name)?, bytes, |_| Ok(()))
        };
        Ok(Self {
            input,
            output,
            weight: read("weight")?,
            bias: read("bias")?,
        })
    }

    fn project(
        &self,
        g: &Gpu,
        x: &CudaSlice<u16>,
        scratch: &mut CudaSlice<f32>,
    ) -> Result<CudaSlice<u16>> {
        ensure!(
            x.len().is_multiple_of(self.input),
            "LTX timestep projection input width"
        );
        let rows = x.len() / self.input;
        let count = rows
            .checked_mul(self.output)
            .context("LTX conditioning output overflow")?;
        ensure!(
            rows > 0 && scratch.len() >= count,
            "LTX conditioning workspace too small"
        );
        let mut y = unsafe { g.overwritten(count)? };
        g.gemm(
            x,
            &self.weight,
            scratch,
            (rows, self.input, self.output),
            false,
            true,
        )?;
        status(
            unsafe {
                ampweave_ltx_bias(
                    g.raw(),
                    g.read(scratch),
                    g.read(&self.bias),
                    g.write(&mut y),
                    self.output,
                    count,
                )
            },
            "LTX timestep bias and cast",
        )?;
        Ok(y)
    }
}

struct Clock {
    spec: TimeBlock,
    input: Dense,
    hidden: Dense,
    modulation: Dense,
}

pub struct TimeBank {
    clocks: Vec<Clock>,
}

pub struct TimeWork {
    partial: CudaSlice<f32>,
    ones: CudaSlice<u16>,
}

pub struct TimeIndex {
    /// No allocation is needed when every token uses row zero.
    pub slots: Option<CudaSlice<u32>>,
    pub stride: usize,
    pub rows: usize,
}

impl TimeIndex {
    fn upload(g: &Gpu, plan: &TimeRows) -> Result<Self> {
        let (slots, stride) = plan.index_table();
        let slots = (!slots.is_empty()).then(|| g.upload(slots)).transpose()?;
        Ok(Self {
            slots,
            stride,
            rows: plan.rows(),
        })
    }

    pub(super) fn device_span(&self, g: &Gpu, first: usize, rows: usize) -> Result<(Const, u32)> {
        let end = first
            .checked_add(rows)
            .context("LTX timestep row overflow")?;
        ensure!(
            rows > 0 && end <= self.rows && self.stride > 0,
            "LTX timestep span exceeds its grid"
        );
        let slots = match &self.slots {
            Some(table) => {
                ensure!(
                    (end - 1) / self.stride < table.len(),
                    "LTX timestep map is too short"
                );
                g.read(table)
            }
            None => std::ptr::null(),
        };
        Ok((slots, self.stride.try_into()?))
    }
}

pub struct ConditionedTime {
    pub role: TimeRole,
    /// One row per distinct time: [distinct_time, part, hidden].
    pub modulation: CudaSlice<u16>,
    /// The self-attention embedding is also used by the output head.
    pub embedded: Option<CudaSlice<u16>>,
}

pub struct AvTime {
    pub video: TimeIndex,
    pub audio: TimeIndex,
    pub clocks: Vec<ConditionedTime>,
}

impl TimeBank {
    pub fn load(g: &Gpu, checkpoint: &Checkpoint) -> Result<Self> {
        let blocks = checkpoint.timestep_blocks()?;
        let mut stager = Stager::new(g)?;
        let mut clocks = Vec::with_capacity(blocks.len());
        for spec in blocks {
            let [a, b, c] = spec.projections();
            let prefix = spec.role.weight_prefix();
            let archive = &checkpoint.denoiser;
            clocks.push(Clock {
                spec,
                input: Dense::load(archive, &mut stager, prefix, a)?,
                hidden: Dense::load(archive, &mut stager, prefix, b)?,
                modulation: Dense::load(archive, &mut stager, prefix, c)?,
            });
        }
        Ok(Self { clocks })
    }

    pub fn workspace(&self, g: &Gpu, step: &TimeStep) -> Result<TimeWork> {
        let (mut hidden, mut output) = (0, 0);
        for clock in &self.clocks {
            let n = step.values(clock.spec.role).len();
            hidden = hidden.max(
                n.checked_mul(clock.spec.width)
                    .context("LTX conditioning width overflow")?,
            );
            output = output.max(
                n.checked_mul(clock.modulation.output)
                    .context("LTX conditioning width overflow")?,
            );
        }
        Ok(TimeWork {
            partial: unsafe { g.overwritten(output.max(hidden))? },
            ones: g.upload(&vec![bf16::ONE.to_bits(); hidden])?,
        })
    }

    pub fn forward(&self, g: &Gpu, step: &TimeStep, work: &mut TimeWork) -> Result<AvTime> {
        let mut clocks = Vec::with_capacity(self.clocks.len());
        for clock in &self.clocks {
            let role = clock.spec.role;
            let x = g.upload(&sinusoidal_time(step.values(role))?)?;
            let mut h = clock.input.project(g, &x, &mut work.partial)?;
            let count = h.len();
            g.elementwise(&mut h, &work.ones, count, true, false)?;
            let mut h = clock.hidden.project(g, &h, &mut work.partial)?;
            let keep = matches!(role, TimeRole::VideoSelf | TimeRole::AudioSelf);
            let embedded = if keep {
                let mut copy = unsafe { g.overwritten(count)? };
                g.copy(&h, &mut copy)?;
                Some(copy)
            } else {
                None
            };
            g.elementwise(&mut h, &work.ones, count, true, false)?;
            clocks.push(ConditionedTime {
                role,
                embedded,
                modulation: clock.modulation.project(g, &h, &mut work.partial)?,
            });
        }
        Ok(AvTime {
            video: TimeIndex::upload(g, &step.video)?,
            audio: TimeIndex::upload(g, &step.audio)?,
            clocks,
        })
    }
}
