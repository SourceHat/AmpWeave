//! Native Wan video generation with bounded clip and expert residency.
use super::sampling::SamplingEvent;
use super::{
    DecodedFrames, EncodedLatents, Expert, ExpertSource, Geometry, Gpu, LatentCondition,
    TextEncoder, VaeDecoder, VaeEncoder, VideoSampling, seeded_noise,
};
use ampweave_core::wan::{Schedule, Task, Umt5Xxl, VaeCheckpoint};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::path::Path;

pub struct ExpertFiles<'a> {
    pub high: &'a Path,
    pub low: &'a Path,
}

pub struct VideoFiles<'a> {
    pub text_to_video: Option<ExpertFiles<'a>>,
    pub image_to_video: Option<ExpertFiles<'a>>,
    pub text: &'a Path,
    pub vae: &'a Path,
}

#[derive(Clone, Copy)]
pub struct VideoSettings {
    pub steps: usize,
    pub shift: f32,
    pub split: f64,
    pub guidance: [f32; 2],
}

impl VideoSettings {
    pub fn for_task(task: Task) -> Self {
        let (shift, split, guidance) = match task {
            Task::TextToVideo => (12., 0.875, [4., 3.]),
            Task::ImageToVideo => (5., 0.9, [3.5; 2]),
        };
        Self {
            steps: 40,
            shift,
            split,
            guidance,
        }
    }

    pub fn remix(task: Task) -> Self {
        let (shift, split) = match task {
            Task::TextToVideo => (5., 0.56),
            Task::ImageToVideo => (8., 0.67),
        };
        Self {
            steps: 12,
            shift,
            split,
            guidance: [1.; 2],
        }
    }
}

pub struct VideoRequest<'a> {
    pub prompt: &'a str,
    pub negative_prompt: Option<&'a str>,
    /// FP32 RGB image resized to the target width and height, in [0,1].
    pub image: Option<&'a CudaSlice<f32>>,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub chunk_frames: usize,
    pub seed: u64,
    pub settings: Option<VideoSettings>,
    pub projection_rows: usize,
    pub vae_rows: usize,
}

#[derive(Clone, Copy)]
pub enum VideoProgress {
    Encoding,
    EncodingImage,
    LoadingExpert {
        low_noise_expert: bool,
    },
    StartingSampling,
    Sampling {
        completed: usize,
        total: usize,
        low_noise_expert: bool,
    },
    Decoding,
}

const OVERLAP_LATENTS: usize = 2;
const OVERLAP: usize = 1 + 4 * (OVERLAP_LATENTS - 1);
const NEGATIVE: &str =
    "blurry, low quality, deformed, distorted, static, still frame, watermark, subtitles";

pub struct VideoPipeline {
    text_to_video: Option<[Expert; 2]>,
    image_to_video: Option<[Expert; 2]>,
    text: TextEncoder,
    encoder: VaeEncoder,
    decoder: VaeDecoder,
}

impl VideoPipeline {
    pub fn load(g: &Gpu, files: VideoFiles<'_>) -> Result<Self> {
        ensure!(
            files.text_to_video.is_some() || files.image_to_video.is_some(),
            "supply at least one Wan expert pair"
        );
        let open = |files: ExpertFiles<'_>, mode| -> Result<[Expert; 2]> {
            Ok([
                Expert::open(files.high, mode)?,
                Expert::open(files.low, mode)?,
            ])
        };
        let t2v = files
            .text_to_video
            .map(|p| open(p, Task::TextToVideo))
            .transpose()?;
        let i2v = files
            .image_to_video
            .map(|p| open(p, Task::ImageToVideo))
            .transpose()?;
        let vae = VaeCheckpoint::open(files.vae)?;
        Ok(Self {
            text_to_video: t2v,
            image_to_video: i2v,
            text: TextEncoder::load(g, Umt5Xxl::open(files.text)?)?,
            encoder: VaeEncoder::load(g, &vae)?,
            decoder: VaeDecoder::load(g, &vae)?,
        })
    }

    /// Generate VAE chunks and emit exactly the requested number of RGB frames.
    pub fn generate(
        &self,
        g: &Gpu,
        request: &VideoRequest<'_>,
        progress: impl FnMut(VideoProgress) -> Result<()>,
        emit: impl FnMut(DecodedFrames) -> Result<()>,
    ) -> Result<()> {
        self.generate_controlled(g, request, &|| false, progress, emit)
    }

    pub fn generate_controlled(
        &self,
        g: &Gpu,
        request: &VideoRequest<'_>,
        cancelled: &dyn Fn() -> bool,
        mut progress: impl FnMut(VideoProgress) -> Result<()>,
        mut emit: impl FnMut(DecodedFrames) -> Result<()>,
    ) -> Result<()> {
        ensure!(!cancelled(), "Wan generation cancelled");
        let VideoRequest {
            width,
            height,
            frames,
            chunk_frames,
            projection_rows,
            vae_rows,
            ..
        } = *request;
        Geometry::new(width, height, frames)?;
        ensure!(
            projection_rows > 0 && vae_rows > 0,
            "empty Wan workspace tile"
        );
        let (mode, pair) = if request.image.is_some() {
            (
                Task::ImageToVideo,
                self.image_to_video
                    .as_ref()
                    .context("Wan I2V pair unavailable")?,
            )
        } else {
            (
                Task::TextToVideo,
                self.text_to_video
                    .as_ref()
                    .context("Wan T2V pair unavailable")?,
            )
        };
        let chunks = chunks(frames, chunk_frames)?;
        let settings = request
            .settings
            .unwrap_or_else(|| VideoSettings::for_task(mode));
        let schedule = Schedule::simple(settings.steps, settings.shift, settings.split)?;
        let total = chunks
            .len()
            .checked_mul(settings.steps)
            .context("Wan step count overflow")?;
        progress(VideoProgress::Encoding)?;
        let positive = self.text.encode(g, request.prompt)?;
        let negative = (settings.guidance != [1.; 2])
            .then(|| {
                self.text
                    .encode(g, request.negative_prompt.unwrap_or(NEGATIVE))
            })
            .transpose()?;
        let mut previous = None;
        let mut gray: Option<EncodedLatents> = None;
        for (index, count) in chunks.iter().copied().enumerate() {
            ensure!(!cancelled(), "Wan generation cancelled");
            let geometry = Geometry::new(width, height, count)?;
            let image = if mode == Task::ImageToVideo {
                progress(VideoProgress::EncodingImage)?;
                Some(if let Some(tail) = &previous {
                    if gray.as_ref().is_none_or(|v| v.shape != geometry.latent) {
                        gray = Some(self.encoder.encode_still(
                            g,
                            None,
                            [count, height, width],
                            vae_rows,
                        )?);
                    }
                    let source = gray.as_ref().unwrap();
                    let mut latent = unsafe { g.overwritten::<f32>(source.latent.len())? };
                    g.copy(&source.latent, &mut latent)?;
                    overlay_prefix(g, &mut latent, tail, geometry.latent)?;
                    EncodedLatents {
                        latent,
                        shape: geometry.latent,
                    }
                } else {
                    self.encoder
                        .encode_still(g, request.image, [count, height, width], vae_rows)?
                })
            } else {
                None
            };
            let noise = seeded_noise(g, geometry, request.seed.wrapping_add(index as u64))?;
            let sample = VideoSampling {
                geometry,
                chunk_rows: projection_rows,
                schedule: &schedule,
                noise: &noise,
                positive: &positive,
                negative: negative.as_ref(),
                guidance: settings.guidance,
                image: image.as_ref().map(|v| LatentCondition {
                    latent: &v.latent,
                    prefix_frames: if index == 0 { 1 } else { OVERLAP_LATENTS },
                }),
                overlap: previous.as_ref().map(|latent| LatentCondition {
                    latent,
                    prefix_frames: OVERLAP_LATENTS,
                }),
            }
            .sample_controlled(
                g,
                [
                    ExpertSource::FromArchive(&pair[0]),
                    ExpertSource::FromArchive(&pair[1]),
                ],
                cancelled,
                |event| {
                    progress(match event {
                        SamplingEvent::Loading { low_noise_expert } => {
                            VideoProgress::LoadingExpert { low_noise_expert }
                        }
                        SamplingEvent::Running => VideoProgress::StartingSampling,
                        SamplingEvent::Step(step) => VideoProgress::Sampling {
                            completed: index * settings.steps + step.completed,
                            total,
                            low_noise_expert: step.low_noise_expert,
                        },
                    })
                },
            )?;
            progress(VideoProgress::Decoding)?;
            let mut skip = if index == 0 { 0 } else { OVERLAP };
            self.decoder
                .decode(g, &sample, geometry.latent, vae_rows, |frames| {
                    ensure!(!cancelled(), "Wan generation cancelled");
                    let [n, h, w] = frames.shape;
                    let drop = skip.min(n);
                    skip -= drop;
                    if drop == 0 {
                        emit(frames)
                    } else if drop == n {
                        Ok(())
                    } else {
                        let plane = frames.rgb.len() / n;
                        let mut rgb = unsafe { g.overwritten((n - drop) * plane)? };
                        g.stream
                            .memcpy_dtod(&frames.rgb.slice(drop * plane..), &mut rgb)?;
                        emit(DecodedFrames {
                            rgb,
                            shape: [n - drop, h, w],
                        })
                    }
                })?;
            previous = if index + 1 < chunks.len() {
                Some(tail(g, &sample, geometry.latent)?)
            } else {
                None
            };
        }
        Ok(())
    }
}

fn chunks(frames: usize, cap: usize) -> Result<Vec<usize>> {
    ensure!(cap % 4 == 1, "Wan chunk frames must be 4n+1");
    if frames <= cap {
        return Ok(vec![frames]);
    }
    ensure!(
        cap > OVERLAP,
        "Wan continuation chunk must extend the overlap"
    );
    let mut remaining = frames - cap;
    let mut out = vec![cap];
    while remaining > 0 {
        let n = remaining.min(cap - OVERLAP);
        out.push(n + OVERLAP);
        remaining -= n;
    }
    Ok(out)
}

fn tail(g: &Gpu, x: &CudaSlice<f32>, [frames, h, w]: [usize; 3]) -> Result<CudaSlice<f32>> {
    let plane = h * w;
    let span = OVERLAP_LATENTS * plane;
    let mut tail = unsafe { g.overwritten(VaeCheckpoint::LATENT * span)? };
    for c in 0..VaeCheckpoint::LATENT {
        let end = (c + 1) * frames * plane;
        g.stream.memcpy_dtod(
            &x.slice(end - span..end),
            &mut tail.slice_mut(c * span..(c + 1) * span),
        )?;
    }
    Ok(tail)
}

fn overlay_prefix(
    g: &Gpu,
    x: &mut CudaSlice<f32>,
    prefix: &CudaSlice<f32>,
    [frames, h, w]: [usize; 3],
) -> Result<()> {
    let plane = h * w;
    let span = OVERLAP_LATENTS * plane;
    for c in 0..VaeCheckpoint::LATENT {
        let start = c * frames * plane;
        g.stream.memcpy_dtod(
            &prefix.slice(c * span..(c + 1) * span),
            &mut x.slice_mut(start..start + span),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_video_chunk_keeps_the_requested_frame_count() -> Result<()> {
        assert_eq!(chunks(81, 81)?, [81]);
        let plan = chunks(165, 81)?;
        assert_eq!(plan, [81, 81, 13]);
        assert_eq!(plan.iter().sum::<usize>() - 2 * OVERLAP, 165);
        Ok(())
    }
}
