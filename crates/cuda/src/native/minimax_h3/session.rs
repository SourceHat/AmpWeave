//! Per-request assembly and denoising with reusable geometry and reference embeddings.
use super::{
    AudioCarry, DenoiseCondition, DenoiserBody, DenoiserWorkspace, FlowUpdate, LatentPacking,
    OutputHeads, PackedPrediction, denoiser::fused_linear_f32, flow_update, model_latents,
    sampling::finish_audio,
};
use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::{
    minimax_h3::{
        DenoiseLayout, DenoiseTime, DenoiserPack as P, LatentVideo, Mode, Stream, TimePlan,
    },
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use half::bf16;
use std::{ops::Range, ptr};

const H: usize = P::HIDDEN;
const TEXT: usize = 5120;

unsafe extern "C" {
    fn ampweave_h3_cast_affine(
        stream: Ptr,
        input: Const,
        bias: Const,
        out: Ptr,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_h3_text_linear(
        stream: Ptr,
        blas: Ptr,
        x: Const,
        w: Const,
        bias: Const,
        y: Ptr,
        work: Ptr,
        work_size: usize,
        rows: i32,
        width: i32,
    ) -> i32;
}

pub struct MediaDenoiser {
    body: DenoiserBody,
    text: TextAffine,
    video: Affine,
    audio: Option<Affine>,
    output: OutputHeads,
}

/// Refined text and FP32 reference patches for each stream in layout order.
pub struct StaticRows<'a> {
    pub text: &'a CudaSlice<u16>,
    pub video: Option<&'a CudaSlice<f32>>,
    pub audio: Option<&'a CudaSlice<f32>>,
}

/// Current packed patches. The caller supplies the model input dtype widened
/// to FP32 here; reference patches retain their original FP32 values.
pub struct TargetRows<'a> {
    pub video: &'a CudaSlice<f32>,
    pub audio: Option<&'a CudaSlice<f32>>,
}

/// Channel-major visual and optional stereo latents, resident on the device.
pub struct MediaLatents {
    pub video: CudaSlice<f32>,
    pub audio: Option<CudaSlice<f32>>,
}

pub struct SamplingRequest<'a> {
    pub video: LatentVideo,
    pub time: DenoiseTime,
    pub sigmas: &'a [f32],
    pub text_tags: Option<&'a [u8]>,
}

pub struct DenoiseSession<'a> {
    g: &'a Gpu,
    model: &'a MediaDenoiser,
    layout: DenoiseLayout,
    prefix: CudaSlice<u16>,
    state: CudaSlice<u16>,
    affine: AffineScratch,
    condition: DenoiseCondition,
    workspace: DenoiserWorkspace,
    video: Range<usize>,
    audio: Option<Range<usize>>,
    chunk: usize,
}

struct Affine {
    width: usize,
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

struct AffineScratch {
    projected: CudaSlice<f32>,
    workspace: CudaSlice<u8>,
}

struct TextAffine {
    weight: CudaSlice<u16>,
    bias: CudaSlice<u16>,
}

fn cast(
    g: &Gpu,
    x: &impl DevicePtr<f32>,
    bias: Const,
    y: &mut impl DevicePtrMut<u16>,
    rows: usize,
    width: usize,
) -> Result<()> {
    status(
        unsafe {
            ampweave_h3_cast_affine(
                g.raw(),
                g.read_view(x),
                bias,
                g.write(y),
                rows.try_into()?,
                width.try_into()?,
            )
        },
        "MiniMax H3 input materialization",
    )
}

fn materialized_f32(archive: &WeightArchive, key: &str) -> Result<Vec<f32>> {
    Ok(archive
        .read(key)?
        .chunks_exact(4)
        .map(|b| bf16::from_f32(f32::from_le_bytes(b.try_into().unwrap())).to_f32())
        .collect())
}

impl Affine {
    fn load(g: &Gpu, w: &WeightArchive, name: &str, width: usize) -> Result<Self> {
        let weight = materialized_f32(w, &format!("{name}.weight"))?;
        let bias = materialized_f32(w, &format!("{name}.bias"))?;
        ensure!(
            weight.len() == width * H
                && bias.len() == H
                && weight.iter().chain(&bias).all(|x| x.is_finite()),
            "invalid MiniMax H3 patch projection"
        );
        Ok(Self {
            width,
            weight: g.upload(&weight)?,
            bias: g.upload(&bias)?,
        })
    }
}

impl TextAffine {
    fn load(g: &Gpu, w: &WeightArchive) -> Result<Self> {
        Ok(Self {
            weight: g.upload(&w.read_u16("condition_proj.weight")?)?,
            bias: g.upload(&w.read_u16("condition_proj.bias")?)?,
        })
    }

    fn project(&self, g: &Gpu, source: &CudaSlice<u16>, dest: &mut CudaSlice<u16>) -> Result<()> {
        let mut work = unsafe { g.overwritten::<u8>(1 << 20)? };
        status(
            unsafe {
                ampweave_h3_text_linear(
                    g.raw(),
                    g.default_blas()?,
                    g.read(source),
                    g.read(&self.weight),
                    g.read(&self.bias),
                    g.write(dest),
                    g.write(&mut work),
                    work.len(),
                    (source.len() / TEXT).try_into()?,
                    TEXT as i32,
                )
            },
            "MiniMax H3 text projection with fused bias",
        )
    }
}

/// Run the conditioning projection in isolation for the numeric replay tool.
#[doc(hidden)]
pub fn project_text(
    g: &Gpu,
    weights: &WeightArchive,
    source: &CudaSlice<u16>,
) -> Result<CudaSlice<u16>> {
    ensure!(
        !source.is_empty() && source.len().is_multiple_of(TEXT),
        "invalid H3 conditioning rows"
    );
    let projection = TextAffine::load(g, weights)?;
    let mut projected = unsafe { g.overwritten(source.len() / TEXT * H)? };
    projection.project(g, source, &mut projected)?;
    Ok(projected)
}

impl Affine {
    fn project(
        &self,
        g: &Gpu,
        source: &impl DevicePtr<f32>,
        dest: &mut impl DevicePtrMut<u16>,
        scratch: &mut AffineScratch,
    ) -> Result<()> {
        let rows = source.len() / self.width;
        ensure!(
            rows > 0 && source.len() == rows * self.width && dest.len() == rows * H,
            "invalid MiniMax H3 input rows"
        );
        let chunk = scratch.projected.len() / H;
        for start in (0..rows).step_by(chunk) {
            let end = rows.min(start + chunk);
            let m = end - start;
            let src = g
                .read_view(source)
                .wrapping_byte_add(start * self.width * size_of::<f32>());
            let mut tile = scratch.projected.slice_mut(..m * H);
            fused_linear_f32(
                g,
                (
                    src,
                    g.read(&self.weight),
                    g.read(&self.bias),
                    g.write(&mut tile),
                ),
                &mut scratch.workspace,
                (m, self.width, H),
            )?;
            status(
                unsafe {
                    ampweave_h3_cast_affine(
                        g.raw(),
                        g.read_view(&tile),
                        ptr::null(),
                        g.write(dest)
                            .wrapping_byte_add(start * H * size_of::<u16>()),
                        m.try_into()?,
                        H as i32,
                    )
                },
                "MiniMax H3 patch projection output cast",
            )?;
        }
        Ok(())
    }
}

impl MediaDenoiser {
    pub fn load(g: &Gpu, pack: &P, adapter: Option<&WeightArchive>) -> Result<Self> {
        Ok(Self {
            body: DenoiserBody::load(g, pack, adapter)?,
            text: TextAffine::load(g, &pack.weights)?,
            video: Affine::load(g, &pack.weights, "video_patch_proj", P::VIDEO_PATCH)?,
            audio: matches!(pack.mode, Mode::Video)
                .then(|| Affine::load(g, &pack.weights, "audio_patch_proj", P::AUDIO_PATCH))
                .transpose()?,
            output: OutputHeads::load(g, pack)?,
        })
    }

    /// Cast the conditioner output and run the two text refiner blocks once.
    pub fn refine_text(
        &self,
        g: &Gpu,
        text: &CudaSlice<f32>,
        chunk: usize,
    ) -> Result<CudaSlice<u16>> {
        let rows = text.len() / TEXT;
        ensure!(
            rows > 0 && rows <= 65536 && text.len() == rows * TEXT && chunk > 0,
            "invalid MiniMax H3 unrefined text rows"
        );
        let mut cast_text = unsafe { g.overwritten(text.len())? };
        cast(g, text, ptr::null(), &mut cast_text, rows, TEXT)?;
        let mut state = unsafe { g.overwritten(rows * H)? };
        self.text.project(g, &cast_text, &mut state)?;
        self.body.refine_hidden(g, &mut state, chunk)?;
        Ok(state)
    }

    pub fn prepare<'a>(
        &'a self,
        g: &'a Gpu,
        layout: DenoiseLayout,
        input: StaticRows<'_>,
        time: &TimePlan,
        chunk: usize,
    ) -> Result<DenoiseSession<'a>> {
        let target = |stream| {
            layout
                .segments()
                .iter()
                .find(|s| s.stream == stream)
                .map(|s| s.rows.clone())
        };
        let video = target(Stream::Video).context("missing MiniMax H3 target video")?;
        let audio = target(Stream::Audio);
        let first = audio.as_ref().map_or(video.start, |r| r.start);
        let text = target(Stream::Text).context("missing MiniMax H3 text")?;
        let rows = layout.positions().len();
        let ref_values = |stream, width| {
            layout
                .segments()
                .iter()
                .filter(|s| s.stream == stream)
                .map(|s| s.rows.len() * width)
                .sum::<usize>()
        };
        ensure!(
            chunk > 0
                && input.text.len() == text.len() * H
                && input.video.map_or(0, CudaSlice::len)
                    == ref_values(Stream::VisualReference, P::VIDEO_PATCH)
                && input.audio.map_or(0, CudaSlice::len)
                    == ref_values(Stream::AudioReference, P::AUDIO_PATCH)
                && self.audio.is_some() == audio.is_some(),
            "invalid MiniMax H3 request conditioning layout"
        );
        let mut prefix = unsafe { g.overwritten(first * H)? };
        g.stream.memcpy_dtod(
            input.text,
            &mut prefix.slice_mut(text.start * H..text.end * H),
        )?;
        let mut affine = unsafe {
            AffineScratch {
                projected: g.overwritten(rows.min(chunk) * H)?,
                workspace: g.overwritten(1 << 20)?,
            }
        };
        let mut seen = [0; 2];
        for seg in layout.segments() {
            let (index, data, proj) = match seg.stream {
                Stream::VisualReference => (0, input.video, Some(&self.video)),
                Stream::AudioReference => (1, input.audio, self.audio.as_ref()),
                _ => continue,
            };
            let proj = proj.context("unexpected MiniMax H3 audio reference")?;
            let lo = seen[index];
            let hi = lo + seg.rows.len() * proj.width;
            let data = data.context("missing MiniMax H3 reference rows")?;
            proj.project(
                g,
                &data.slice(lo..hi),
                &mut prefix.slice_mut(seg.rows.start * H..seg.rows.end * H),
                &mut affine,
            )?;
            seen[index] = hi;
        }
        let state = unsafe { g.overwritten(rows * H)? };
        let (condition, workspace) = self.body.prepare(g, &layout, time, chunk)?;
        Ok(DenoiseSession {
            g,
            model: self,
            layout,
            prefix,
            state,
            affine,
            condition,
            workspace,
            video,
            audio,
            chunk,
        })
    }
}

impl DenoiseSession<'_> {
    /// Run the unmasked Image Euler or Pika renoise sampler. The incoming
    /// state is in sampler coordinates; the final audio state is unscaled.
    pub fn sample(
        &mut self,
        state: MediaLatents,
        request: SamplingRequest<'_>,
        renoise: impl FnMut(usize) -> Result<MediaLatents>,
        check: impl FnMut() -> Result<()>,
    ) -> Result<MediaLatents> {
        self.sample_observed(state, request, renoise, check, |_, _| Ok(()))
    }

    pub(super) fn sample_observed(
        &mut self,
        mut state: MediaLatents,
        request: SamplingRequest<'_>,
        mut renoise: impl FnMut(usize) -> Result<MediaLatents>,
        mut check: impl FnMut() -> Result<()>,
        mut observe: impl FnMut(usize, &MediaLatents) -> Result<()>,
    ) -> Result<MediaLatents> {
        ensure!(
            request.sigmas.len() >= 2
                && request.sigmas.last() == Some(&0.)
                && request.sigmas[0] <= 1.
                && request.sigmas.windows(2).all(|s| s[0] > s[1])
                && state.audio.is_some() == self.audio.is_some(),
            "invalid MiniMax H3 sampler state or schedule"
        );
        let g = self.g;
        let visual = LatentPacking::Video(request.video);
        let stereo = self.audio.as_ref().map(|r| LatentPacking::Stereo {
            frames: r.len() / 2,
        });
        for (index, step) in request.sigmas.windows(2).enumerate() {
            check()?;
            observe(index, &state)?;
            let sigma = step[0];
            let next = step[1];
            let time = DenoiseTime {
                sigma,
                ..request.time
            };
            let (model_time, plan) =
                self.layout
                    .sampler_time_plan(time, request.text_tags, None, None)?;
            let audio_carry = stereo.map(|_| AudioCarry::at(time)).transpose()?;
            let video = visual.pack(g, &model_latents(g, &state.video, None)?)?;
            let audio = stereo
                .zip(state.audio.as_ref())
                .map(|(p, x)| p.pack(g, &model_latents(g, x, audio_carry)?))
                .transpose()?;
            let value = self.predict_observed(
                TargetRows {
                    video: &video,
                    audio: audio.as_ref(),
                },
                &plan,
                (model_time, request.sigmas),
                |_, _| check(),
            )?;
            let noise = if stereo.is_some() && next > 0. {
                Some(renoise(index)?)
            } else {
                None
            };
            let video_head = visual.unpack(g, &value.video)?;
            let video_update = if stereo.is_some() {
                FlowUpdate::Renoise {
                    noise: noise.as_ref().map(|n| &n.video),
                    audio: None,
                }
            } else {
                FlowUpdate::Euler
            };
            flow_update(
                g,
                &mut state.video,
                &video_head,
                (sigma, next),
                video_update,
            )?;
            if let (Some(packing), Some(audio), Some(head)) =
                (stereo, &mut state.audio, value.audio)
            {
                let head = packing.unpack(g, &head)?;
                flow_update(
                    g,
                    audio,
                    &head,
                    (sigma, next),
                    FlowUpdate::Renoise {
                        noise: noise.as_ref().and_then(|n| n.audio.as_ref()),
                        audio: audio_carry,
                    },
                )?;
            }
        }
        if let Some(audio) = &mut state.audio {
            finish_audio(g, audio, request.time)?;
        }
        observe(request.sigmas.len() - 1, &state)?;
        Ok(state)
    }

    pub fn predict(
        &mut self,
        target: TargetRows<'_>,
        plan: &TimePlan,
        step: (DenoiseTime, &[f32]),
    ) -> Result<PackedPrediction> {
        self.predict_observed(target, plan, step, |_, _| Ok(()))
    }

    /// The first event reports the packed input; subsequent events mark completed blocks.
    #[doc(hidden)]
    pub fn predict_observed(
        &mut self,
        target: TargetRows<'_>,
        plan: &TimePlan,
        step: (DenoiseTime, &[f32]),
        mut observe: impl FnMut(Option<usize>, &CudaSlice<u16>) -> Result<()>,
    ) -> Result<PackedPrediction> {
        let g = self.g;
        ensure!(
            target.audio.is_some() == self.audio.is_some(),
            "MiniMax H3 target audio mismatch"
        );
        self.model
            .body
            .update_time(g, plan, &mut self.condition, &mut self.workspace)?;
        g.stream
            .memcpy_dtod(&self.prefix, &mut self.state.slice_mut(..self.prefix.len()))?;
        self.model.video.project(
            g,
            target.video,
            &mut self
                .state
                .slice_mut(self.video.start * H..self.video.end * H),
            &mut self.affine,
        )?;
        if let (Some(data), Some(rows), Some(proj)) = (target.audio, &self.audio, &self.model.audio)
        {
            proj.project(
                g,
                data,
                &mut self.state.slice_mut(rows.start * H..rows.end * H),
                &mut self.affine,
            )?;
        }
        observe(None, &self.state)?;
        self.model.body.observe(
            g,
            &mut self.state,
            &self.condition,
            &mut self.workspace,
            |layer, state| observe(Some(layer), state),
        )?;
        self.model.output.project(
            g,
            &self.state,
            &self.condition,
            &self.layout,
            step,
            self.chunk,
        )
    }
}
