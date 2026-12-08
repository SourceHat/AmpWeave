//! Final adaptive normalization and original MiniMax H3 flow/PDD heads.
use super::denoiser::{Adaptive, DenoiseCondition, tensor};
use crate::native::{Const, Gpu, Ptr, ampweave_gemm, inkling::loader::Stager, status};
use ampweave_core::minimax_h3::{DenoiseLayout, DenoiseTime, DenoiserPack as P, PddStep, Stream};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use std::ops::Range;

const H: usize = P::HIDDEN;

unsafe extern "C" {
    fn ampweave_h3_normalize_output(
        stream: Ptr,
        input: Const,
        gamma: Const,
        modulation: Const,
        map: Const,
        output: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_h3_blend_head(
        stream: Ptr,
        bank: Const,
        coeff: Const,
        out: Ptr,
        width: i32,
        heads: i32,
    ) -> i32;
    fn ampweave_h3_head_bias(stream: Ptr, value: Ptr, bias: Const, rows: i32, width: i32) -> i32;
}

/// Positive head outputs in latent patch order, before unpacking and negation.
pub struct PackedPrediction {
    pub video: CudaSlice<f32>,
    pub audio: Option<CudaSlice<f32>>,
}

pub struct OutputHeads {
    adaptive: Adaptive,
    norm: CudaSlice<u16>,
    video: Head,
    audio: Option<Head>,
    grid: Option<Vec<f64>>,
}

struct Head {
    bank: CudaSlice<u16>,
    width: usize,
    heads: usize,
}

impl Head {
    fn load(g: &Gpu, pack: &P, name: &str, width: usize) -> Result<Self> {
        let weights = pack.weights.read(&format!("final_layer.{name}.weight"))?;
        let bias = pack.weights.read(&format!("final_layer.{name}.bias"))?;
        let words = |buf: &[u8]| {
            buf.chunks_exact(4)
                .map(|v| bf16::from_f32(f32::from_le_bytes(v.try_into().unwrap())).to_bits())
                .collect::<Vec<_>>()
        };
        let weights = words(&weights);
        let bias = words(&bias);
        // Comfy materializes original untagged output weights at BF16, then
        // widens them for the FP32 projection. Keep only the resident BF16 copy.
        let mut bank = Vec::with_capacity(weights.len() + bias.len());
        for (w, b) in weights
            .chunks_exact(width * H)
            .zip(bias.chunks_exact(width))
        {
            bank.extend_from_slice(w);
            bank.extend_from_slice(b);
        }
        ensure!(
            bank.len() == pack.heads_per_output * width * (H + 1)
                && bank.iter().all(|v| bf16::from_bits(*v).is_finite()),
            "invalid MiniMax H3 output head"
        );
        Ok(Self {
            bank: g.upload(&bank)?,
            width,
            heads: pack.heads_per_output,
        })
    }

    fn project(
        &self,
        g: &Gpu,
        input: &CudaSlice<u16>,
        rows: Range<usize>,
        coeff: &[f32],
        w: &mut OutputScratch,
    ) -> Result<CudaSlice<f32>> {
        ensure!(
            coeff.len() == self.heads,
            "invalid MiniMax H3 coefficient span"
        );
        let coefficients = g.upload(coeff)?;
        let width = self.width;
        let n = width as i32;
        let stream = g.raw();
        status(
            unsafe {
                ampweave_h3_blend_head(
                    stream,
                    g.read(&self.bank),
                    g.read(&coefficients),
                    g.write(&mut w.head),
                    n,
                    self.heads.try_into()?,
                )
            },
            "MiniMax H3 output head blend",
        )?;
        let mut result = unsafe { g.overwritten(rows.len() * width)? };
        let weights = g.read(&w.head);
        let bias = weights.wrapping_byte_add(H * width * size_of::<f32>());
        let chunk = w.hidden.len() / H;
        for start in (rows.start..rows.end).step_by(chunk) {
            let count = (rows.end - start).min(chunk);
            let m: i32 = count.try_into()?;
            let mut span = w.hidden.slice_mut(..count * H);
            let norm = g.write(&mut span);
            status(
                unsafe {
                    ampweave_h3_normalize_output(
                        stream,
                        g.read_view(&input.slice(start * H..(start + count) * H)),
                        w.gamma,
                        g.read(&w.modulation),
                        w.map.wrapping_byte_add(start * size_of::<i32>()),
                        norm,
                        m,
                    )
                },
                "MiniMax H3 final normalization",
            )?;
            let offset = (start - rows.start) * width;
            let mut tile = result.slice_mut(offset..offset + count * width);
            let out = g.write(&mut tile);
            status(
                unsafe {
                    ampweave_gemm(
                        g.blas,
                        norm.cast_const(),
                        weights,
                        out,
                        m,
                        H as i32,
                        n,
                        2,
                        1,
                        1,
                    )
                },
                "MiniMax H3 FP32 output projection",
            )?;
            status(
                unsafe { ampweave_h3_head_bias(stream, out, bias, m, n) },
                "MiniMax H3 output bias",
            )?;
        }
        Ok(result)
    }
}

// Scratch lives for one prediction pass and is reused across streams and row tiles.
struct OutputScratch {
    gamma: Const,
    map: Const,
    modulation: CudaSlice<f32>,
    head: CudaSlice<f32>,
    hidden: CudaSlice<f32>,
}

impl OutputHeads {
    pub fn load(g: &Gpu, pack: &P) -> Result<Self> {
        let mut stager = Stager::new(g)?;
        Ok(Self {
            adaptive: Adaptive::stage(g, pack, "final_layer", true, &mut stager)?,
            norm: tensor(&pack.weights, "final_layer.norm.weight", &mut stager)?,
            video: Head::load(g, pack, "video_out", P::VIDEO_PATCH)?,
            audio: matches!(pack.mode, ampweave_core::minimax_h3::Mode::Video)
                .then(|| Head::load(g, pack, "audio_out", P::AUDIO_PATCH))
                .transpose()?,
            grid: pack.pdd_sigmas().map(<[f64]>::to_vec),
        })
    }

    /// Project only the target rows. Each row selects the timestep already
    /// prepared for the body; modality tags do not index the final AdaLN.
    pub fn project(
        &self,
        g: &Gpu,
        state: &CudaSlice<u16>,
        condition: &DenoiseCondition,
        layout: &DenoiseLayout,
        step: (DenoiseTime, &[f32]),
        chunk: usize,
    ) -> Result<PackedPrediction> {
        let segment = |stream| {
            layout
                .segments()
                .iter()
                .find(|seg| seg.stream == stream)
                .map(|s| s.rows.clone())
        };
        let video = segment(Stream::Video).context("missing MiniMax H3 video target")?;
        let audio = segment(Stream::Audio);
        let rows = layout.positions().len();
        let states = condition.time.len() / P::TIME_DIM;
        ensure!(
            condition.map.len() == rows
                && state.len() == rows * H
                && self.audio.is_some() == audio.is_some()
                && chunk > 0,
            "invalid MiniMax H3 output layout"
        );
        let (video_coeff, audio_coeff) = self.coefficients(step.0, step.1)?;
        let chunk = chunk.min(video.len().max(audio.as_ref().map_or(0, Range::len)));
        let mut w = unsafe {
            OutputScratch {
                gamma: g.read(&self.norm),
                map: g.read(&condition.map),
                modulation: g.overwritten(states * H * 2)?,
                head: g.overwritten(P::VIDEO_PATCH * (H + 1))?,
                hidden: g.overwritten(chunk * H)?,
            }
        };
        self.adaptive
            .project(g, &condition.time, &mut w.modulation, &mut None)?;
        Ok(PackedPrediction {
            video: self.video.project(g, state, video, &video_coeff, &mut w)?,
            audio: self
                .audio
                .as_ref()
                .zip(audio)
                .map(|(head, rows)| head.project(g, state, rows, &audio_coeff, &mut w))
                .transpose()?,
        })
    }

    fn coefficients(&self, time: DenoiseTime, schedule: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let heads = self.video.heads;
        if heads == 1 {
            return Ok((vec![1.], vec![1.]));
        }
        let flow_grid = |shift: f32| {
            let shift = f64::from(shift);
            (0..=heads)
                .rev()
                .map(|i| {
                    let t = i as f64 / heads as f64;
                    shift * t / (1. + (shift - 1.) * t)
                })
                .collect::<Vec<_>>()
        };
        let primary = self
            .grid
            .clone()
            .unwrap_or_else(|| flow_grid(time.video_shift));
        let step = PddStep::new(&primary, schedule, time.sigma)?;
        let video = step.coefficients(&primary)?;
        let audio = if self.audio.is_some() {
            step.coefficients(&flow_grid(time.audio_shift))?
        } else {
            Vec::new()
        };
        Ok((video, audio))
    }
}
