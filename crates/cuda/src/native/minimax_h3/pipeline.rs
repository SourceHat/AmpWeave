use super::{
    AudioVae, Conditioner, Gpu, LatentPacking, MediaDenoiser, MediaLatents, PikaNoise,
    SamplingRequest, StaticRows, StereoWaveform, VisualEncoderVae, VisualFrameChunk, VisualVae,
    initial_noise,
};
use crate::native::{Const, Ptr, status};
use ampweave_core::{
    minimax_h3::{
        CpuNormal, DenoiseLayout, DenoiseTime, DenoiserPack, ImageReference, Keyframe, LatentVideo,
        Mode, PikaGeometry, PromptEncoder, ReferenceLatents, VisionInput, image_sigmas,
        pika_sigmas,
    },
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::path::Path;

const VISUAL_CONDITION: f32 = 0.999;
const IMAGE_POSTERIOR_SEED: u64 = 42;
const VISUAL_CHANNELS: usize = 24;

unsafe extern "C" {
    fn ampweave_h3_reference_noise(
        stream: Ptr,
        x: Ptr,
        noise: Const,
        len: usize,
        strength: f32,
        gain: f32,
    ) -> i32;
}

pub struct CheckpointFiles<'a> {
    pub denoiser: &'a Path,
    pub conditioner: &'a Path,
    pub tokenizer: &'a Path,
    pub visual_vae: &'a Path,
    pub stereo_vae: Option<&'a Path>,
    pub adapter: Option<&'a Path>,
}

#[derive(Clone, Copy)]
pub enum RenderMode {
    Image {
        steps: usize,
    },
    Pika {
        frames: usize,
        video_shift: f32,
        audio_shift: f32,
    },
}

/// A prepared still for the vision tower and the VAE. The two inputs can
/// have different resize policies; Pika's keyframes use the output canvas.
pub struct Guide {
    pub vision: VisionInput,
    pub vae_rgb: CudaSlice<f32>,
    pub vae_size: [usize; 2],
    pub keyframe: Option<usize>,
    pub posterior_noise: Option<CudaSlice<f32>>,
    /// FP32 noise in the denoiser's packed visual row order.
    pub condition_noise: CudaSlice<f32>,
}

impl Guide {
    pub fn image(g: &Gpu, reference: ImageReference, seed: u64) -> Result<Self> {
        let [height, width] = [
            reference.vae.height() as usize,
            reference.vae.width() as usize,
        ];
        ensure!(
            valid_dimensions([height, width]),
            "invalid H3 image reference size"
        );
        let extent = words(
            LatentVideo {
                frames: 1,
                height: height / 16,
                width: width / 16,
            },
            0,
        )?
        .0;
        let mut host = reference
            .vae
            .into_raw()
            .into_iter()
            .map(|x| f32::from(x) / 255.)
            .collect::<Vec<_>>();
        let vae_rgb = g.upload(&host)?;
        host.resize(extent, 0.);
        CpuNormal::new(IMAGE_POSTERIOR_SEED).fill(&mut host)?;
        let posterior_noise = Some(g.upload(&host)?);
        // Each reference starts the request's noise sequence again.
        CpuNormal::new(seed).fill(&mut host)?;
        let condition_noise = g.upload(&host)?;
        Ok(Self {
            vision: reference.vision,
            vae_rgb,
            vae_size: [height, width],
            keyframe: None,
            posterior_noise,
            condition_noise,
        })
    }
}

pub struct MediaRequest<'a> {
    pub prompt: &'a str,
    pub size: [usize; 2],
    pub mode: RenderMode,
    pub guides: Vec<Guide>,
    pub projection_rows: usize,
}

pub struct Generation {
    latents: MediaLatents,
    shape: LatentVideo,
    frames: usize,
    stereo: bool,
}

pub enum MediaStage<'a> {
    Condition(&'a CudaSlice<f32>),
    Refined(&'a CudaSlice<u16>),
    Sampler(usize, &'a MediaLatents),
}

pub struct MediaPipeline {
    mode: Mode,
    tokenizer: PromptEncoder,
    conditioner: Conditioner,
    denoiser: MediaDenoiser,
    vae_encoder: VisualEncoderVae,
    visual: VisualVae,
    audio: Option<AudioVae>,
    pdd_grid: Option<Vec<f64>>,
}

fn words(shape: LatentVideo, audio_frames: usize) -> Result<(usize, usize)> {
    let video = shape
        .frames
        .checked_mul(shape.height)
        .and_then(|n| n.checked_mul(shape.width))
        .and_then(|n| n.checked_mul(VISUAL_CHANNELS))
        .context("H3 visual latent extent overflow")?;
    let audio = audio_frames
        .checked_mul(64)
        .context("H3 audio latent extent overflow")?;
    Ok((video, audio))
}

fn valid_dimensions([h, w]: [usize; 2]) -> bool {
    h >= 32 && w >= 32 && h.is_multiple_of(32) && w.is_multiple_of(32)
}

fn archive(path: &Path) -> Result<WeightArchive> {
    WeightArchive::open_shard(
        path.parent()
            .context("missing MiniMax H3 checkpoint directory")?,
        path.file_name()
            .and_then(|n| n.to_str())
            .context("invalid MiniMax H3 checkpoint filename")?,
    )
}

impl MediaPipeline {
    #[doc(hidden)]
    pub fn use_reference_f32_weights(&mut self, enabled: bool) {
        self.conditioner.use_reference_f32_weights(enabled);
    }

    pub fn load(g: &Gpu, files: CheckpointFiles<'_>) -> Result<Self> {
        let pack = DenoiserPack::open(files.denoiser)?;
        let image = matches!(pack.mode, Mode::Image);
        ensure!(
            image == files.stereo_vae.is_none() && image == files.adapter.is_none(),
            "image or Pika checkpoints and auxiliary files do not match"
        );
        let image_vae = archive(files.visual_vae)?;
        let vae_encoder = VisualEncoderVae::load(g, &image_vae)?;
        ensure!(
            image == vae_encoder.is_image(),
            "wrong MiniMax H3 visual VAE"
        );
        let adapter = files.adapter.map(archive).transpose()?;
        Ok(Self {
            mode: pack.mode,
            tokenizer: PromptEncoder::open(files.tokenizer)?,
            conditioner: Conditioner::load(g, &archive(files.conditioner)?)?,
            denoiser: MediaDenoiser::load(g, &pack, adapter.as_ref())?,
            vae_encoder,
            visual: VisualVae::load(g, &image_vae)?,
            audio: files
                .stereo_vae
                .map(|p| AudioVae::load(g, &archive(p)?))
                .transpose()?,
            pdd_grid: pack.pdd_sigmas().map(<[f64]>::to_vec),
        })
    }

    pub fn generate_seeded(
        &self,
        g: &Gpu,
        request: MediaRequest<'_>,
        seed: u64,
        cancelled: impl Fn() -> bool,
    ) -> Result<Generation> {
        ensure!(
            valid_dimensions(request.size),
            "invalid MiniMax H3 media geometry"
        );
        let [h, w] = request.size;
        let (shape, audio_frames) = match request.mode {
            RenderMode::Image { .. } => (
                LatentVideo {
                    frames: 1,
                    height: h / 16,
                    width: w / 16,
                },
                0,
            ),
            RenderMode::Pika { frames, .. } => {
                let shape = PikaGeometry::new(request.size, frames)?;
                (shape.latent, shape.audio_frames)
            }
        };
        ensure!(
            matches!(self.mode, Mode::Image) == (audio_frames == 0) && !cancelled(),
            "invalid or cancelled MiniMax H3 request"
        );
        let (v, a) = words(shape, audio_frames)?;
        let initial = initial_noise(g, seed, v, a)?;
        let mut noise = PikaNoise::new(seed);
        self.generate(g, request, initial, |_| noise.draw(g, v, a), cancelled)
    }

    pub fn generate(
        &self,
        g: &Gpu,
        request: MediaRequest<'_>,
        initial: MediaLatents,
        renoise: impl FnMut(usize) -> Result<MediaLatents>,
        cancelled: impl Fn() -> bool,
    ) -> Result<Generation> {
        self.generate_observed(g, request, initial, renoise, cancelled, |_| Ok(()))
    }

    #[doc(hidden)]
    pub fn generate_observed(
        &self,
        g: &Gpu,
        request: MediaRequest<'_>,
        initial: MediaLatents,
        renoise: impl FnMut(usize) -> Result<MediaLatents>,
        cancelled: impl Fn() -> bool,
        mut observe: impl FnMut(MediaStage<'_>) -> Result<()>,
    ) -> Result<Generation> {
        let [h, w] = request.size;
        ensure!(
            request.projection_rows > 0
                && valid_dimensions(request.size)
                && request
                    .guides
                    .iter()
                    .all(|guide| valid_dimensions(guide.vae_size)),
            "invalid MiniMax H3 media geometry"
        );
        let image = matches!(self.mode, Mode::Image);
        let (shape, audio_frames, frames, padded_frames, sigmas, shifts) = match request.mode {
            RenderMode::Image { steps } => {
                ensure!(image, "Pika requires video rendering");
                (
                    LatentVideo {
                        frames: 1,
                        height: h / 16,
                        width: w / 16,
                    },
                    0,
                    1,
                    1,
                    image_sigmas(
                        self.pdd_grid.as_deref().context("missing H3 sigma grid")?,
                        steps,
                    )?,
                    (1., 1.),
                )
            }
            RenderMode::Pika {
                frames,
                video_shift,
                audio_shift,
            } => {
                ensure!(!image, "MiniMax H3 Image requires still rendering");
                let s = PikaGeometry::new(request.size, frames)?;
                (
                    s.latent,
                    s.audio_frames,
                    s.output_frames,
                    s.padded_frames,
                    pika_sigmas(video_shift)?.to_vec(),
                    (video_shift, audio_shift),
                )
            }
        };
        let (v, a) = words(shape, audio_frames)?;
        ensure!(
            initial.video.len() == v
                && initial.audio.as_ref().map_or(0, CudaSlice::len) == a
                && image == initial.audio.is_none(),
            "MiniMax H3 generation noise does not match the geometry"
        );
        let check = || {
            ensure!(!cancelled(), "MiniMax H3 generation cancelled");
            Ok(())
        };
        check()?;
        let mut pictures = Vec::with_capacity(request.guides.len());
        let mut references = Vec::new();
        let mut keyframes = Vec::new();
        let mut static_video = Vec::new();
        for guide in request.guides {
            check()?;
            let [rh, rw] = guide.vae_size.map(|n| n / 16);
            match guide.keyframe {
                None if image => references.push(ReferenceLatents::Image {
                    height: rh,
                    width: rw,
                }),
                Some(at) if !image && at < padded_frames && guide.vae_size == request.size => {
                    keyframes.push(Keyframe {
                        pixel_frame: at,
                        visual_frames: 1,
                        audio_frames: 0,
                    });
                }
                _ => anyhow::bail!("invalid MiniMax H3 keyframe or still reference"),
            }
            let latent = self
                .vae_encoder
                .encode_reference(
                    g,
                    &guide.vae_rgb,
                    guide.vae_size,
                    guide.posterior_noise.as_ref(),
                    &cancelled,
                )
                .context("H3 reference VAE encoding")?;
            let mut row = LatentPacking::Video(LatentVideo {
                frames: 1,
                height: rh,
                width: rw,
            })
            .pack(g, &latent)?;
            ensure!(
                row.len() == guide.condition_noise.len(),
                "wrong H3 visual condition noise span"
            );
            status(
                unsafe {
                    ampweave_h3_reference_noise(
                        g.raw(),
                        g.write(&mut row),
                        g.read(&guide.condition_noise),
                        row.len(),
                        VISUAL_CONDITION,
                        0.001,
                    )
                },
                "H3 visual condition noise augmentation",
            )?;
            static_video.push(row);
            pictures.push(guide.vision);
        }
        let grids = pictures.iter().map(|x| x.grid).collect::<Vec<_>>();
        let prompt = self.tokenizer.prepare(self.mode, request.prompt, &grids)?;
        let layout = DenoiseLayout::new(
            prompt.tokens.len(),
            shape,
            audio_frames,
            &keyframes,
            &references,
        )?;
        let time = DenoiseTime {
            sigma: sigmas[0],
            video_shift: shifts.0,
            audio_shift: shifts.1,
            visual_reference: VISUAL_CONDITION,
            audio_reference: 1.,
        };
        let (_, initial_plan) = layout.sampler_time_plan(time, Some(&prompt.tags), None, None)?;
        check()?;
        let text = self
            .conditioner
            .encode(g, &prompt, &pictures)
            .context("H3 multimodal conditioning")?;
        observe(MediaStage::Condition(&text))?;
        let text = self
            .denoiser
            .refine_text(g, &text, request.projection_rows)
            .context("H3 text refinement")?;
        observe(MediaStage::Refined(&text))?;
        let packed = match static_video.len() {
            0 => None,
            1 => static_video.pop(),
            _ => {
                let mut joined =
                    unsafe { g.overwritten(static_video.iter().map(CudaSlice::len).sum())? };
                let mut start = 0;
                for x in static_video {
                    let end = start + x.len();
                    g.stream
                        .memcpy_dtod(&x, &mut joined.slice_mut(start..end))?;
                    start = end;
                }
                Some(joined)
            }
        };
        let mut session = self
            .denoiser
            .prepare(
                g,
                layout,
                StaticRows {
                    text: &text,
                    video: packed.as_ref(),
                    audio: None,
                },
                &initial_plan,
                request.projection_rows,
            )
            .context("H3 denoiser workspace and packing")?;
        drop(packed);
        drop(text);
        let latents = session.sample_observed(
            initial,
            SamplingRequest {
                video: shape,
                time,
                sigmas: &sigmas,
                text_tags: Some(&prompt.tags),
            },
            renoise,
            check,
            |step, state| observe(MediaStage::Sampler(step, state)),
        )?;
        Ok(Generation {
            latents,
            shape,
            frames,
            stereo: !image,
        })
    }

    pub fn decode_visual(
        &self,
        g: &Gpu,
        job: &Generation,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(VisualFrameChunk) -> Result<()>,
    ) -> Result<()> {
        self.visual
            .decode(g, &job.latents.video, job.shape, cancelled, |mut part| {
                part.frames = part.frames.min(job.frames.saturating_sub(part.start));
                if part.frames == 0 {
                    return Ok(());
                }
                part.pixels
                    .truncate(part.frames * part.width * part.height * 3);
                emit(part)
            })
    }

    pub fn decode_audio(
        &self,
        g: &Gpu,
        job: &Generation,
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<StereoWaveform>> {
        if !job.stereo {
            return Ok(None);
        }
        let vae = self.audio.as_ref().context("missing Pika stereo VAE")?;
        let mut waveform = vae.decode(
            g,
            job.latents
                .audio
                .as_ref()
                .context("missing Pika audio latents")?,
            cancelled,
        )?;
        let samples = job
            .frames
            .checked_mul(waveform.sample_rate as usize)
            .context("Pika PCM output duration overflow")?
            / PikaGeometry::FPS;
        waveform.left.truncate(samples);
        waveform.right.truncate(samples);
        Ok(Some(waveform))
    }
}
