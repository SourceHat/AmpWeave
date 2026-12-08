//! LTX audio and video patch projections with the original BF16 weights.
use super::{Const, Gpu, Ptr, ampweave_gemm, status};
use ampweave_core::{
    ltx::{AudioGeometry, Checkpoint, Geometry},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

mod attention;
mod audio_vae;
mod block;
mod connector;
mod denoiser;
mod egress;
mod feed_forward;
mod gemma4;
mod sampling;
mod text_projection;
mod upscale;
mod video_vae;
mod vocoder;
pub use attention::AttentionBias;
pub use audio_vae::{AudioMelDecoder, DecodedMel};
pub use block::{AvBlock, AvBlockOptions, AvBlockWork, AvPrompt};
pub use connector::{ConnectedText, TextConnectors};
pub use denoiser::{AvDenoiser, AvDenoiserWork, DenoiserStep};
pub use egress::{EgressWork, LatentEgress, PredictedLatents};
pub use feed_forward::{AvFeedForward, FeedForwardWork};
pub use gemma4::{EncodedText, TextEncoder, probe_text_layer};
pub use sampling::{EulerInput, EulerProgress, LatentSeed, SampledLatents};
pub use text_projection::{ProjectedText, TextProjection, TextProjectionWork};
pub use upscale::LatentUpscaler;
pub use video_vae::{RgbFrames, VideoPlayback, pixel_noise};
pub use video_vae::{VideoContext, VideoVaeContext, VideoVaePixels, probe_video_context_block};
pub use vocoder::{AudioPcm, AudioVocoder, hann_skip_filter};

const BLAS_NOT_SUPPORTED: i32 = -315;

unsafe extern "C" {
    fn ampweave_ltx_pack(s: Ptr, input: Const, out: Ptr, c: usize, t: usize, f: usize) -> i32;
    fn ampweave_ltx_unpack(s: Ptr, input: Const, out: Ptr, c: usize, t: usize, f: usize) -> i32;
    fn ampweave_ltx_bias(
        s: Ptr,
        input: Const,
        bias: Const,
        out: Ptr,
        width: usize,
        n: usize,
    ) -> i32;
    fn ampweave_ltx_bias_bf16(s: Ptr, output: Ptr, bias: Const, width: usize, n: usize) -> i32;
    fn ampweave_bf16_linear_bias(
        stream: Ptr,
        blas: Ptr,
        input: Const,
        weight: Const,
        bias: Const,
        output: Ptr,
        workspace: Ptr,
        bytes: usize,
        rows: i32,
        width: i32,
        columns: i32,
    ) -> i32;
    fn ampweave_bf16_linear_bias_fp32_reduce(
        stream: Ptr,
        blas: Ptr,
        input: Const,
        weight: Const,
        bias: Const,
        output: Ptr,
        workspace: Ptr,
        bytes: usize,
        rows: i32,
        width: i32,
        columns: i32,
    ) -> i32;
}

fn words(shape: [usize; 3]) -> Result<usize> {
    let [c, t, f] = shape;
    ensure!(c > 0 && t > 0 && f > 0, "empty LTX latent shape");
    c.checked_mul(t)
        .and_then(|n| n.checked_mul(f))
        .context("LTX latent size overflow")
}

/// Convert FP32 sampler latents in [channel, time, frequency] order to BF16 rows.
/// Video uses one frequency bin and the flattened time, height and width grid.
pub fn pack_latent(
    g: &Gpu,
    shape: [usize; 3],
    input: &CudaSlice<f32>,
    output: &mut impl DevicePtrMut<u16>,
) -> Result<()> {
    let n = words(shape)?;
    ensure!(
        input.len() == n && output.len() == n,
        "invalid LTX pack span"
    );
    let [c, t, f] = shape;
    status(
        unsafe { ampweave_ltx_pack(g.raw(), g.read(input), g.write(output), c, t, f) },
        "LTX latent pack and BF16 cast",
    )
}

pub fn unpack_latent(g: &Gpu, shape: [usize; 3], input: &CudaSlice<u16>) -> Result<CudaSlice<f32>> {
    let n = words(shape)?;
    ensure!(input.len() == n, "invalid LTX unpack span");
    let [c, t, f] = shape;
    let mut output = unsafe { g.overwritten(n)? };
    status(
        unsafe { ampweave_ltx_unpack(g.raw(), g.read(input), g.write(&mut output), c, t, f) },
        "LTX latent unpack and FP32 cast",
    )?;
    Ok(output)
}

struct Linear {
    width: usize,
    columns: usize,
    weight: CudaSlice<u16>,
    bias: Option<CudaSlice<u16>>,
}

impl Linear {
    fn load(
        g: &Gpu,
        source: &WeightArchive,
        name: &str,
        width: usize,
        columns: usize,
        biased: bool,
    ) -> Result<Self> {
        Self::load_with(
            source,
            &format!("model.diffusion_model.{name}"),
            width,
            columns,
            biased,
            |key, _| g.upload(&source.read_u16(key)?),
        )
    }

    fn load_with(
        source: &WeightArchive,
        prefix: &str,
        width: usize,
        columns: usize,
        biased: bool,
        mut read: impl FnMut(&str, usize) -> Result<CudaSlice<u16>>,
    ) -> Result<Self> {
        let mut tensor = |suffix: &str, shape: &[usize]| {
            let key = format!("{prefix}.{suffix}");
            source.require(&key, Dtype::Bf16, shape)?;
            read(&key, source.tensor(&key)?.byte_len().try_into()?)
        };
        Ok(Self {
            width,
            columns,
            weight: tensor("weight", &[columns, width])?,
            bias: biased.then(|| tensor("bias", &[columns])).transpose()?,
        })
    }

    fn rows(&self, words: usize) -> Result<usize> {
        ensure!(
            words > 0 && words.is_multiple_of(self.width),
            "invalid LTX linear span"
        );
        Ok(words / self.width)
    }

    fn forward_into(
        &self,
        g: &Gpu,
        input: &impl DevicePtr<u16>,
        output: &mut impl DevicePtrMut<u16>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<()> {
        self.forward_bf16(g, input, output, scratch, false)
    }

    fn forward_bf16(
        &self,
        g: &Gpu,
        input: &impl DevicePtr<u16>,
        output: &mut impl DevicePtrMut<u16>,
        scratch: &mut CudaSlice<u8>,
        allow_reduced: bool,
    ) -> Result<()> {
        let rows = self.rows(input.len())?;
        ensure!(
            rows.checked_mul(self.columns) == Some(output.len()),
            "invalid LTX linear output span"
        );
        let blas = g.default_blas()?;
        let src = g.read_view(input).cast::<u16>();
        let dst = g.write(output).cast::<u16>();
        let weight = g.read(&self.weight);
        let m = rows.try_into()?;
        let k = self.width.try_into()?;
        let n = self.columns.try_into()?;
        let Some(bias) = &self.bias else {
            return status(
                unsafe { ampweave_gemm(blas, src.cast(), weight, dst.cast(), m, k, n, 0, 1, 0) },
                "LTX BF16 linear",
            );
        };
        let affine = if allow_reduced {
            ampweave_bf16_linear_bias
        } else {
            ampweave_bf16_linear_bias_fp32_reduce
        };
        let code = unsafe {
            affine(
                g.raw(),
                blas,
                src.cast(),
                weight,
                g.read(bias),
                dst.cast(),
                g.write(scratch),
                scratch.len(),
                m,
                k,
                n,
            )
        };
        if code == BLAS_NOT_SUPPORTED {
            let step = rows.min(128);
            let mut partial = unsafe { g.overwritten::<f32>(step * self.columns)? };
            self.forward_f32_bias(g, input, output, &mut partial)?;
        } else {
            status(code, "LTX bias GEMM")?;
        }
        Ok(())
    }

    fn forward_f32_bias(
        &self,
        g: &Gpu,
        input: &impl DevicePtr<u16>,
        output: &mut impl DevicePtrMut<u16>,
        partial: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let rows = self.rows(input.len())?;
        let step = rows.min(partial.len() / self.columns);
        let bias = self.bias.as_ref().context("missing LTX linear bias")?;
        ensure!(
            step > 0 && rows.checked_mul(self.columns) == Some(output.len()),
            "invalid LTX FP32 projection span"
        );
        let blas = g.default_blas()?;
        let src = g.read_view(input).cast::<u16>();
        let dst = g.write(output).cast::<u16>();
        let weight = g.read(&self.weight);
        let k = self.width.try_into()?;
        let n = self.columns.try_into()?;
        for first in (0..rows).step_by(step) {
            let count = step.min(rows - first);
            status(
                unsafe {
                    ampweave_gemm(
                        blas,
                        src.add(first * self.width).cast(),
                        weight,
                        g.write(partial),
                        count.try_into()?,
                        k,
                        n,
                        0,
                        1,
                        1,
                    )
                },
                "LTX FP32-accumulating GEMM",
            )?;
            status(
                unsafe {
                    ampweave_ltx_bias(
                        g.raw(),
                        g.read(partial),
                        g.read(bias),
                        dst.add(first * self.columns).cast(),
                        self.columns,
                        count * self.columns,
                    )
                },
                "LTX fused bias and BF16 cast",
            )?;
        }
        Ok(())
    }

    fn forward(
        &self,
        g: &Gpu,
        input: &impl DevicePtr<u16>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<CudaSlice<u16>> {
        let count = self
            .rows(input.len())?
            .checked_mul(self.columns)
            .context("LTX linear size overflow")?;
        let mut output = unsafe { g.overwritten(count)? };
        self.forward_into(g, input, &mut output, scratch)?;
        Ok(output)
    }

    fn forward_wide(
        &self,
        g: &Gpu,
        input: &impl DevicePtr<u16>,
        partial: &mut CudaSlice<f32>,
    ) -> Result<CudaSlice<u16>> {
        let words = self
            .rows(input.len())?
            .checked_mul(self.columns)
            .context("LTX linear size overflow")?;
        let mut output = unsafe { g.overwritten(words)? };
        self.forward_f32_bias(g, input, &mut output, partial)?;
        Ok(output)
    }

    fn forward_rounded_bias(&self, g: &Gpu, input: &impl DevicePtr<u16>) -> Result<CudaSlice<u16>> {
        let count = self
            .rows(input.len())?
            .checked_mul(self.columns)
            .context("LTX linear size overflow")?;
        let mut output = unsafe { g.overwritten(count)? };
        self.forward_rounded_into(g, input, &mut output)?;
        Ok(output)
    }

    fn forward_rounded_into(
        &self,
        g: &Gpu,
        input: &impl DevicePtr<u16>,
        output: &mut impl DevicePtrMut<u16>,
    ) -> Result<()> {
        let m = self.rows(input.len())?;
        ensure!(
            m.checked_mul(self.columns) == Some(output.len()),
            "invalid LTX rounded projection span"
        );
        let bias = self.bias.as_ref().context("missing LTX linear bias")?;
        status(
            unsafe {
                ampweave_gemm(
                    g.default_blas()?,
                    g.read_view(input),
                    g.read(&self.weight),
                    g.write(output),
                    m.try_into()?,
                    self.width.try_into()?,
                    self.columns.try_into()?,
                    0,
                    1,
                    0,
                )
            },
            "LTX BF16 product",
        )?;
        status(
            unsafe {
                ampweave_ltx_bias_bf16(
                    g.raw(),
                    g.write(output),
                    g.read(bias),
                    self.columns,
                    output.len(),
                )
            },
            "LTX bias after BF16 product",
        )
    }
}

pub struct LatentIngress {
    video: Linear,
    audio: Linear,
}

pub struct IngressWork {
    packed: CudaSlice<u16>,
    affine: CudaSlice<u8>,
}

pub struct HiddenLatents {
    pub video: CudaSlice<u16>,
    pub audio: CudaSlice<u16>,
}

impl LatentIngress {
    pub fn load(g: &Gpu, checkpoint: &Checkpoint) -> Result<Self> {
        Ok(Self {
            video: Linear::load(
                g,
                &checkpoint.denoiser,
                "patchify_proj",
                checkpoint.video.latent_features,
                checkpoint.video.width,
                true,
            )?,
            audio: Linear::load(
                g,
                &checkpoint.denoiser,
                "audio_patchify_proj",
                checkpoint.audio.latent_features,
                checkpoint.audio.width,
                true,
            )?,
        })
    }

    pub fn workspace(&self, g: &Gpu, video: Geometry, audio: AudioGeometry) -> Result<IngressWork> {
        let packed = words([self.video.width, video.video_tokens, 1])?.max(words(audio.shape)?);
        Ok(IngressWork {
            packed: unsafe { g.overwritten(packed)? },
            affine: unsafe { g.overwritten(1 << 20)? },
        })
    }

    pub fn forward(
        &self,
        g: &Gpu,
        video: (&CudaSlice<f32>, Geometry),
        audio: (&CudaSlice<f32>, AudioGeometry),
        work: &mut IngressWork,
    ) -> Result<HiddenLatents> {
        let [c, _, f] = audio.1.shape;
        ensure!(
            c.checked_mul(f) == Some(self.audio.width),
            "LTX audio patch width mismatch"
        );
        let mut project = |input: &CudaSlice<f32>, shape, linear: &Linear| {
            let n = words(shape)?;
            ensure!(n <= work.packed.len(), "LTX packing workspace is too small");
            let mut packed = work.packed.slice_mut(..n);
            pack_latent(g, shape, input, &mut packed)?;
            linear.forward(g, &packed, &mut work.affine)
        };
        let video = project(
            video.0,
            [self.video.width, video.1.video_tokens, 1],
            &self.video,
        )?;
        let audio = project(audio.0, audio.1.shape, &self.audio)?;
        Ok(HiddenLatents { video, audio })
    }
}
