//! Resident Wan denoising with FP16 tensor core projections.
use super::{Const, Gpu, Ptr, ampweave_gemm, status};
use ampweave_core::{
    model::Dtype,
    wan::{Expert, Geometry},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use half::f16;

mod attention;
mod denoiser;
mod pipeline;
mod sampling;
mod text;
mod vae;
pub use attention::{Attention, AttentionKind, TextKv, VideoRope};
pub use denoiser::{Denoiser, PreparedDenoiser};
pub use pipeline::{
    ExpertFiles, VideoFiles, VideoPipeline, VideoProgress, VideoRequest, VideoSettings,
};
pub use sampling::{ExpertSource, LatentCondition, SamplingProgress, VideoSampling, seeded_noise};
pub use text::TextEncoder;
pub use vae::{DecodedFrames, EncodedLatents, VaeDecoder, VaeEncoder};

type Words = CudaSlice<u16>;

unsafe extern "C" {
    fn ampweave_wan_expand_e4m3(stream: Ptr, weights: Const, out: Ptr, count: usize) -> i32;
    fn ampweave_wan_patch_rows(
        stream: Ptr,
        input: Const,
        output: Ptr,
        frames: i32,
        height: i32,
        width: i32,
        channels: i32,
        first: i32,
        rows: i32,
    ) -> i32;
    fn ampweave_wan_patch_bias(
        stream: Ptr,
        projection: Const,
        bias: Const,
        output: Ptr,
        width: i32,
        rows: i32,
    ) -> i32;
    fn ampweave_wan_timestep_rows(s: Ptr, time: Const, out: Ptr, rows: i32, width: i32) -> i32;
    fn ampweave_wan_condition_activation(
        s: Ptr,
        input: Const,
        output: Ptr,
        count: usize,
        silu: bool,
    ) -> i32;
}

fn upload_f32(g: &Gpu, expert: &Expert, name: &str) -> Result<CudaSlice<f32>> {
    g.upload(&expert.read_f32(name)?)
}

fn upload_words(g: &Gpu, expert: &Expert, name: &str) -> Result<Words> {
    let values = if expert.weights.tensor(name)?.dtype == Dtype::F16 {
        expert.weights.read_u16(name)?
    } else {
        expert
            .read_f32(name)?
            .into_iter()
            .map(|x| f16::from_f32(x).to_bits())
            .collect()
    };
    g.upload(&values)
}

fn expand_e4m3(g: &Gpu, weights: &CudaSlice<u8>) -> Result<Words> {
    let mut out = unsafe { g.overwritten(weights.len())? };
    status(
        unsafe {
            ampweave_wan_expand_e4m3(g.raw(), g.read(weights), g.write(&mut out), weights.len())
        },
        "expand Wan E4M3 projection to FP16",
    )?;
    Ok(out)
}

pub struct PatchEmbedding {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    channels: usize,
}

impl PatchEmbedding {
    pub fn load(g: &Gpu, expert: &Expert) -> Result<Self> {
        // The original patch convolution runs with FP32 weights and inputs.
        Ok(Self {
            weight: upload_f32(g, expert, "patch_embedding.weight")?,
            bias: upload_f32(g, expert, "patch_embedding.bias")?,
            channels: expert.layout.task.input_channels(),
        })
    }

    /// Embed channel-major [C, T, H, W] latents as row-major FP16 patches.
    pub fn forward(
        &self,
        g: &Gpu,
        latent: &CudaSlice<f32>,
        geometry: Geometry,
        chunk_rows: usize,
    ) -> Result<CudaSlice<u16>> {
        let [frames, height, width] = geometry.latent;
        let input_count = self
            .channels
            .checked_mul(frames)
            .and_then(|v| v.checked_mul(height))
            .and_then(|v| v.checked_mul(width))
            .context("Wan input span overflow")?;
        let columns = 4 * self.channels;
        let out_width = self.bias.len();
        let rows = geometry.rows;
        ensure!(
            rows > 0
                && chunk_rows > 0
                && height.is_multiple_of(2)
                && width.is_multiple_of(2)
                && input_count == latent.len()
                && input_count / columns == rows,
            "invalid Wan patch input"
        );
        let tile = rows.min(chunk_rows);
        let output_count = rows
            .checked_mul(out_width)
            .context("Wan patch span overflow")?;
        let (mut packed, mut linear, mut output) = unsafe {
            (
                g.overwritten::<f32>(tile * columns)?,
                g.overwritten::<f32>(tile * out_width)?,
                g.overwritten(output_count)?,
            )
        };
        for start in (0..rows).step_by(tile) {
            let end = (start + tile).min(rows);
            let count: i32 = (end - start).try_into()?;
            status(
                unsafe {
                    ampweave_wan_patch_rows(
                        g.raw(),
                        g.read(latent),
                        g.write(&mut packed),
                        frames.try_into()?,
                        height.try_into()?,
                        width.try_into()?,
                        self.channels.try_into()?,
                        start.try_into()?,
                        count,
                    )
                },
                "Wan latent patch packing",
            )?;
            status(
                unsafe {
                    ampweave_gemm(
                        g.blas,
                        g.read(&packed),
                        g.read(&self.weight),
                        g.write(&mut linear),
                        count,
                        columns.try_into()?,
                        out_width.try_into()?,
                        2,
                        1,
                        1,
                    )
                },
                "Wan FP32 patch projection",
            )?;
            let mut destination = output.slice_mut(start * out_width..end * out_width);
            status(
                unsafe {
                    ampweave_wan_patch_bias(
                        g.raw(),
                        g.read(&linear),
                        g.read(&self.bias),
                        g.write(&mut destination),
                        out_width.try_into()?,
                        count,
                    )
                },
                "Wan patch bias and cast",
            )?;
        }
        Ok(output)
    }
}

struct Projection {
    weights: StoredMatrix,
    bias: CudaSlice<f32>,
    input: usize,
    output: usize,
}

enum StoredMatrix {
    F16(Words),
    E4m3(CudaSlice<u8>),
}

enum MatrixView<'a> {
    Resident(&'a Words),
    Expanded(Words),
}

struct PreparedProjection<'a> {
    source: &'a Projection,
    weights: MatrixView<'a>,
}

impl Projection {
    fn load(g: &Gpu, expert: &Expert, name: &str, input: usize, output: usize) -> Result<Self> {
        let weight = format!("{name}.weight");
        let bias = format!("{name}.bias");
        let tensor = expert.weights.tensor(&weight)?;
        ensure!(
            tensor.shape == [output, input],
            "invalid Wan projection shape for {name}"
        );
        let weights = match tensor.dtype {
            Dtype::F16 => StoredMatrix::F16(g.upload(&expert.weights.read_u16(&weight)?)?),
            Dtype::F8E4M3 => StoredMatrix::E4m3(g.upload(&expert.weights.read(&weight)?)?),
            _ => anyhow::bail!("unsupported Wan matrix type for {name}"),
        };
        let bias = upload_f32(g, expert, &bias)?;
        ensure!(
            bias.len() == output,
            "invalid Wan projection bias for {name}"
        );
        Ok(Self {
            weights,
            bias,
            input,
            output,
        })
    }

    fn prepare(&self, g: &Gpu) -> Result<PreparedProjection<'_>> {
        let weights = match &self.weights {
            StoredMatrix::F16(values) => MatrixView::Resident(values),
            StoredMatrix::E4m3(codes) => MatrixView::Expanded(expand_e4m3(g, codes)?),
        };
        Ok(PreparedProjection {
            source: self,
            weights,
        })
    }

    fn forward(&self, g: &Gpu, input: &Words, scratch: &mut CudaSlice<f32>) -> Result<Words> {
        let rows = input.len() / self.input;
        let words = rows
            .checked_mul(self.output)
            .context("Wan projection overflow")?;
        let mut out = unsafe { g.overwritten(words)? };
        self.prepare(g)?.forward_into(g, input, scratch, &mut out)?;
        Ok(out)
    }
}

impl PreparedProjection<'_> {
    fn forward_into(
        &self,
        g: &Gpu,
        input: &impl DevicePtr<u16>,
        scratch: &mut CudaSlice<f32>,
        out: &mut impl DevicePtrMut<u16>,
    ) -> Result<()> {
        let p = self.source;
        let weights = match &self.weights {
            MatrixView::Resident(x) => *x,
            MatrixView::Expanded(x) => x,
        };
        let rows = input.len() / p.input;
        let words = rows
            .checked_mul(p.output)
            .context("Wan projection overflow")?;
        ensure!(
            rows > 0
                && rows * p.input == input.len()
                && words <= scratch.len()
                && words == out.len(),
            "invalid Wan projection input or workspace"
        );
        let rows_i: i32 = rows.try_into()?;
        status(
            unsafe {
                ampweave_gemm(
                    g.blas,
                    g.read_view(input),
                    g.read(weights),
                    g.write(scratch),
                    rows_i,
                    p.input.try_into()?,
                    p.output.try_into()?,
                    1,
                    1,
                    1,
                )
            },
            "Wan FP16 projection",
        )?;
        status(
            unsafe {
                ampweave_wan_patch_bias(
                    g.raw(),
                    g.read(scratch),
                    g.read(&p.bias),
                    g.write(out),
                    p.output.try_into()?,
                    rows_i,
                )
            },
            "Wan FP16 projection bias",
        )
    }
}

fn activation(g: &Gpu, x: &Words, silu: bool) -> Result<Words> {
    let mut y = unsafe { g.overwritten(x.len())? };
    status(
        unsafe {
            ampweave_wan_condition_activation(g.raw(), g.read(x), g.write(&mut y), x.len(), silu)
        },
        "Wan conditioning activation",
    )?;
    Ok(y)
}

pub struct Conditioning {
    text: [Projection; 2],
    time: [Projection; 2],
    time_projection: Projection,
}

pub struct TimeConditioning {
    /// One hidden row per timestep for the final head.
    pub embedding: Words,
    /// Six consecutive hidden rows per timestep for block modulation.
    pub modulation: Words,
}

impl Conditioning {
    pub fn load(g: &Gpu, expert: &Expert) -> Result<Self> {
        let spec = &expert.layout;
        let h = spec.hidden;
        let p = |name, input, output| Projection::load(g, expert, name, input, output);
        Ok(Self {
            text: [
                p("text_embedding.0", spec.text_width, h)?,
                p("text_embedding.2", h, h)?,
            ],
            time: [
                p("time_embedding.0", spec.time_width, h)?,
                p("time_embedding.2", h, h)?,
            ],
            time_projection: p("time_projection.1", h, 6 * h)?,
        })
    }

    /// Project the text once per expert and reuse it across diffusion steps.
    pub fn project_text(&self, g: &Gpu, input: &Words) -> Result<Words> {
        let [first, last] = &self.text;
        let rows = input.len() / first.input;
        let words = rows
            .checked_mul(last.output)
            .context("Wan text span overflow")?;
        ensure!(
            rows > 0 && rows * first.input == input.len(),
            "invalid Wan text input"
        );
        let mut scratch = unsafe { g.overwritten(words)? };
        let first = first.forward(g, input, &mut scratch)?;
        last.forward(g, &activation(g, &first, false)?, &mut scratch)
    }

    pub fn project_time(&self, g: &Gpu, steps: &CudaSlice<f32>) -> Result<TimeConditioning> {
        let [first, last] = &self.time;
        let rows = steps.len();
        let words = rows
            .checked_mul(self.time_projection.output)
            .context("Wan timestep span overflow")?;
        let rows_i: i32 = rows.try_into()?;
        ensure!(rows > 0, "empty Wan timestep input");
        let mut input = unsafe { g.overwritten(rows * first.input)? };
        status(
            unsafe {
                ampweave_wan_timestep_rows(
                    g.raw(),
                    g.read(steps),
                    g.write(&mut input),
                    rows_i,
                    first.input.try_into()?,
                )
            },
            "Wan sinusoidal timesteps",
        )?;
        let mut scratch = unsafe { g.overwritten(words)? };
        let hidden = first.forward(g, &input, &mut scratch)?;
        let embedding = last.forward(g, &activation(g, &hidden, true)?, &mut scratch)?;
        let modulation =
            self.time_projection
                .forward(g, &activation(g, &embedding, true)?, &mut scratch)?;
        Ok(TimeConditioning {
            embedding,
            modulation,
        })
    }
}
