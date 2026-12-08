//! Euler sampling with device-resident state and text conditioning per expert.
use super::{Const, Denoiser, Expert, Geometry, Gpu, Ptr, VideoRope, Words, status};
use ampweave_core::{minimax_h3::CpuNormal, wan::Schedule};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{ptr::null, rc::Rc};

const LATENT: usize = 16;
const MASK: usize = 4;
type Floats = CudaSlice<f32>;

unsafe extern "C" {
    fn ampweave_wan_sample_input(
        s: Ptr,
        state: Const,
        image: Const,
        out: Ptr,
        volume: usize,
        prefix: usize,
    ) -> i32;
    fn ampweave_wan_euler(
        s: Ptr,
        state: Ptr,
        positive: Const,
        negative: Const,
        noise: Const,
        anchor: Const,
        volume: usize,
        pinned: usize,
        sigma: f32,
        next: f32,
        cfg: f32,
    ) -> i32;
    fn ampweave_wan_handoff(s: Ptr, state: Ptr, volume: usize, pinned: usize, sigma: f32) -> i32;
    fn ampweave_wan_finish_sample(
        s: Ptr,
        state: Ptr,
        anchor: Const,
        volume: usize,
        pinned: usize,
    ) -> i32;
}

fn volume(geometry: Geometry) -> Result<usize> {
    let size = geometry
        .latent
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .context("Wan latent span overflow")?;
    ensure!(
        size > 0 && size.checked_mul(2 * LATENT + MASK).is_some(),
        "invalid Wan latent volume"
    );
    Ok(size)
}

pub fn seeded_noise(g: &Gpu, geometry: Geometry, seed: u64) -> Result<Floats> {
    let mut noise = vec![0.; LATENT * volume(geometry)?];
    CpuNormal::new(seed).fill(&mut noise)?;
    g.upload(&noise)
}

pub enum ExpertSource<'a> {
    /// Load only the active expert. Drop it before loading the next.
    FromArchive(&'a Expert),
    /// Reuse a model already resident on this GPU.
    Resident(&'a Denoiser),
}

impl ExpertSource<'_> {
    fn input_channels(&self) -> usize {
        match self {
            Self::FromArchive(expert) => expert.layout.input_channels,
            Self::Resident(expert) => expert.input_channels(),
        }
    }

    fn with_model<T>(
        &self,
        g: &Gpu,
        cancelled: &dyn Fn() -> bool,
        f: impl FnOnce(&Denoiser) -> Result<T>,
    ) -> Result<T> {
        match self {
            Self::FromArchive(expert) => f(&Denoiser::load_controlled(
                g,
                expert,
                expert.layout.layers,
                cancelled,
            )?),
            Self::Resident(expert) => f(expert),
        }
    }
}

#[derive(Clone, Copy)]
pub struct LatentCondition<'a> {
    /// FP32 VAE-space [16, T, H, W].
    pub latent: &'a Floats,
    pub prefix_frames: usize,
}

pub struct VideoSampling<'a> {
    pub geometry: Geometry,
    pub chunk_rows: usize,
    pub schedule: &'a Schedule,
    pub noise: &'a Floats,
    pub positive: &'a Words,
    pub negative: Option<&'a Words>,
    pub guidance: [f32; 2],
    /// I2V reference including padded frames; prefix builds the four mask planes.
    pub image: Option<LatentCondition<'a>>,
    /// Clean previous chunk tail, sized to only the frames to preserve.
    pub overlap: Option<LatentCondition<'a>>,
}

#[derive(Clone, Copy)]
pub struct SamplingProgress {
    pub completed: usize,
    pub total: usize,
    pub low_noise_expert: bool,
}

pub(super) enum SamplingEvent {
    Loading { low_noise_expert: bool },
    Running,
    Step(SamplingProgress),
}

impl VideoSampling<'_> {
    /// Run both experts without bringing an intermediate latent back to the host.
    pub fn sample(
        &self,
        g: &Gpu,
        experts: [ExpertSource<'_>; 2],
        mut did_step: impl FnMut(SamplingProgress) -> Result<()>,
    ) -> Result<Floats> {
        self.sample_controlled(g, experts, &|| false, |event| match event {
            SamplingEvent::Step(step) => did_step(step),
            _ => Ok(()),
        })
    }

    pub(super) fn sample_controlled(
        &self,
        g: &Gpu,
        experts: [ExpertSource<'_>; 2],
        cancelled: &dyn Fn() -> bool,
        mut progress: impl FnMut(SamplingEvent) -> Result<()>,
    ) -> Result<Floats> {
        ensure!(!cancelled(), "Wan generation cancelled");
        let phases = self.schedule.stages()?;
        ensure!(
            self.chunk_rows > 0
                && self.guidance.iter().all(|v| v.is_finite())
                && (self.guidance == [1.; 2] || self.negative.is_some()),
            "invalid Wan sampling inputs"
        );
        let channels = if self.image.is_some() {
            2 * LATENT + MASK
        } else {
            LATENT
        };
        ensure!(
            experts
                .iter()
                .all(|model| model.input_channels() == channels),
            "Wan experts and image conditioning use different input layouts"
        );
        let rope = Rc::new(VideoRope::new(g, self.geometry)?);
        let mut state = FlowState::new(g, self.geometry, self.noise, self.image, self.overlap)?;
        let mut completed = 0;
        let total = self.schedule.sigmas.len() - 1;
        for (phase, (expert, sigmas)) in experts.iter().zip(phases).enumerate() {
            ensure!(!cancelled(), "Wan generation cancelled");
            let low_noise_expert = phase == 1;
            let cfg = self.guidance[phase];
            if low_noise_expert {
                state.handoff(g, sigmas[0])?;
            }
            progress(SamplingEvent::Loading { low_noise_expert })?;
            expert
                .with_model(g, cancelled, |model| {
                    let prepare = |text| {
                        model.prepare_with_rope(
                            g,
                            text,
                            self.geometry,
                            self.chunk_rows,
                            Rc::clone(&rope),
                        )
                    };
                    let positive = prepare(self.positive)?;
                    let negative = self
                        .negative
                        .filter(|_| cfg != 1.)
                        .map(prepare)
                        .transpose()?;
                    progress(SamplingEvent::Running)?;
                    for sigmas in sigmas.windows(2) {
                        let (sigma, next) = (sigmas[0], sigmas[1]);
                        let time = sigma * 1000.;
                        let input = state.input(g)?;
                        let cond = positive.predict_controlled(g, input, time, cancelled)?;
                        let uncond = negative
                            .as_ref()
                            .map(|p| p.predict_controlled(g, input, time, cancelled))
                            .transpose()?;
                        state.advance(g, &cond, uncond.as_ref(), (sigma, next), cfg)?;
                        g.synchronize()?;
                        completed += 1;
                        progress(SamplingEvent::Step(SamplingProgress {
                            completed,
                            total,
                            low_noise_expert,
                        }))?;
                    }
                    Ok(())
                })
                .with_context(|| {
                    if phase == 0 {
                        "Wan high-noise expert"
                    } else {
                        "Wan low-noise expert"
                    }
                })?;
        }
        state.finish(g)
    }
}

struct FlowState<'a> {
    sample: Floats,
    input: Floats,
    noise: &'a Floats,
    anchor: Option<&'a Floats>,
    pinned: usize,
    volume: usize,
}

impl<'a> FlowState<'a> {
    fn new(
        g: &Gpu,
        geometry: Geometry,
        noise: &'a Floats,
        image: Option<LatentCondition<'a>>,
        overlap: Option<LatentCondition<'a>>,
    ) -> Result<Self> {
        let volume = volume(geometry)?;
        let frames = geometry.latent[0];
        let words = volume * LATENT;
        ensure!(
            noise.len() == words,
            "Wan noise shape differs from geometry"
        );
        let plane = volume / frames;
        let (image, image_prefix) = match image {
            Some(image) => {
                ensure!(
                    image.prefix_frames <= frames && image.latent.len() == words,
                    "invalid Wan image latent"
                );
                (Some(image.latent), image.prefix_frames * plane)
            }
            None => (None, 0),
        };
        let (anchor, pinned) = match overlap {
            Some(overlap) => {
                ensure!(
                    overlap.prefix_frames <= frames,
                    "invalid Wan overlap length"
                );
                let pinned = overlap.prefix_frames * plane;
                ensure!(
                    overlap.latent.len() == LATENT * pinned,
                    "invalid Wan overlap latent"
                );
                (Some(overlap.latent), pinned)
            }
            None => (None, 0),
        };
        let input_words = if image.is_some() {
            (2 * LATENT + MASK) * volume
        } else {
            words
        };
        let mut sample = unsafe { g.overwritten(words)? };
        g.copy(noise, &mut sample)?;
        let mut input = unsafe { g.overwritten(input_words)? };
        if let Some(reference) = image {
            status(
                unsafe {
                    ampweave_wan_sample_input(
                        g.raw(),
                        g.read(noise),
                        g.read(reference),
                        g.write(&mut input),
                        volume,
                        image_prefix,
                    )
                },
                "Wan image reference planes",
            )?;
        }
        Ok(Self {
            sample,
            input,
            noise,
            anchor,
            pinned,
            volume,
        })
    }

    fn input(&mut self, g: &Gpu) -> Result<&Floats> {
        status(
            unsafe {
                ampweave_wan_sample_input(
                    g.raw(),
                    g.read(&self.sample),
                    null(),
                    g.write(&mut self.input),
                    self.volume,
                    0,
                )
            },
            "Wan sample input cast",
        )?;
        Ok(&self.input)
    }

    fn advance(
        &mut self,
        g: &Gpu,
        positive: &Floats,
        negative: Option<&Floats>,
        (sigma, next): (f32, f32),
        cfg: f32,
    ) -> Result<()> {
        ensure!(
            positive.len() == self.sample.len()
                && negative.is_none_or(|n| n.len() == positive.len()),
            "Wan velocity shape differs from sampler"
        );
        status(
            unsafe {
                ampweave_wan_euler(
                    g.raw(),
                    g.write(&mut self.sample),
                    g.read(positive),
                    negative.map_or(null(), |x| g.read(x)),
                    g.read(self.noise),
                    self.anchor.map_or(null(), |x| g.read(x)),
                    self.volume,
                    self.pinned,
                    sigma,
                    next,
                    cfg,
                )
            },
            "Wan guided Euler update",
        )
    }

    fn handoff(&mut self, g: &Gpu, sigma: f32) -> Result<()> {
        status(
            unsafe {
                ampweave_wan_handoff(
                    g.raw(),
                    g.write(&mut self.sample),
                    self.volume,
                    self.pinned,
                    sigma,
                )
            },
            "Wan low-noise expert handoff",
        )
    }

    fn finish(mut self, g: &Gpu) -> Result<Floats> {
        status(
            unsafe {
                ampweave_wan_finish_sample(
                    g.raw(),
                    g.write(&mut self.sample),
                    self.anchor.map_or(null(), |x| g.read(x)),
                    self.volume,
                    self.pinned,
                )
            },
            "Wan VAE-space sample",
        )?;
        Ok(self.sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    #[ignore = "requires one managed CUDA allocation"]
    fn guided_two_expert_flow_preserves_clean_overlap() -> Result<()> {
        ensure!(
            std::env::var_os("MESHIFY_JOB_ID").is_some(),
            "requires a managed job"
        );
        let device = std::env::var("CUDA_VISIBLE_DEVICES")?;
        let g = Gpu::open_ampweave(&device)?;
        let geometry = Geometry::new(32, 32, 5)?;
        let volume = volume(geometry)?;
        let plane = volume / 2;
        let noise_words = (0..LATENT * volume)
            .map(|i| i as f32 / 128. - 1.)
            .collect::<Vec<_>>();
        let anchor_words = (0..LATENT * plane)
            .map(|i| i as f32 / 256. - 0.25)
            .collect::<Vec<_>>();
        let noise = g.upload(&noise_words)?;
        let anchor = g.upload(&anchor_words)?;
        let image = g.upload(&[0.; 32 * LATENT])?;
        let condition = |latent| {
            Some(LatentCondition {
                latent,
                prefix_frames: 1,
            })
        };
        let mut flow = FlowState::new(&g, geometry, &noise, condition(&image), condition(&anchor))?;
        let input = g.download(flow.input(&g)?)?;
        assert_eq!(input.len(), (2 * LATENT + MASK) * volume);
        assert!((0..MASK).all(|i| {
            let start = (LATENT + i) * volume;
            input[start..start + plane].iter().all(|&x| x == 1.)
                && input[start + plane..start + volume]
                    .iter()
                    .all(|&x| x == 0.)
        }));
        let ref_value = f16::from_f32(0.7571 / 2.8184).to_f32();
        assert_eq!(input[(LATENT + MASK) * volume], ref_value);

        let positive = g.upload(&vec![0.25; LATENT * volume])?;
        let negative = g.upload(&vec![-0.5; LATENT * volume])?;
        let schedule = Schedule::simple(40, 5., 0.9)?;
        let [high, low] = schedule.stages()?;
        for (phase, steps) in [high, low].into_iter().enumerate() {
            if phase == 1 {
                flow.handoff(&g, steps[0])?;
            }
            for pair in steps.windows(2) {
                let neg = (phase == 0).then_some(&negative);
                flow.advance(
                    &g,
                    &positive,
                    neg,
                    (pair[0], pair[1]),
                    if phase == 0 { 4. } else { 1. },
                )?;
            }
        }
        let output = g.download(&flow.finish(&g)?)?;
        for (out, known) in output
            .chunks_exact(volume)
            .zip(anchor_words.chunks_exact(plane))
        {
            assert!(
                out[..plane]
                    .iter()
                    .zip(known)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        // Constant velocity has a closed form. High CFG gives 2.5; low CFG1 gives 0.25.
        let split = low[0];
        let end = noise_words[plane] + (split - 1.) * 2.5 - split * 0.25;
        assert!((output[plane] - (end * 2.8184 - 0.7571)).abs() < 1e-5);
        Ok(())
    }
}
