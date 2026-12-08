use super::{
    AvBlockOptions, AvDenoiser, AvDenoiserWork, AvPrompt, Const, DenoiserStep, Gpu, Ptr, status,
    words,
};
use crate::native::av_noise::PackedAvNoise;
use ampweave_core::ltx::{AncestralStep, TimeMask, TimeStep};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy)]
struct Grid {
    words: usize,
    rows: usize,
    frequencies: usize,
    mask_stride: usize,
}

#[repr(C)]
struct Renoise {
    noise: Const,
    carry: f32,
    alpha: f32,
    gain: f32,
}

enum Update<'a> {
    Euler(f32),
    Ancestral(AncestralStep, Option<&'a CudaSlice<f32>>),
}

unsafe extern "C" {
    fn ampweave_ltx_seed(
        stream: Ptr,
        state: Ptr,
        noise: Const,
        clean: Const,
        n: usize,
        sigma: f32,
    ) -> i32;
    fn ampweave_ltx_sampler_input(
        stream: Ptr,
        state: Const,
        clean: Const,
        out: Ptr,
        mask: Const,
        grid: Grid,
        uniform: f32,
    ) -> i32;
    fn ampweave_ltx_euler_step(
        stream: Ptr,
        state: Ptr,
        input: Const,
        positive: Const,
        negative: Const,
        clean: Const,
        mask: Const,
        grid: Grid,
        uniform: f32,
        sigma: f32,
        next: f32,
        cfg: f32,
    ) -> i32;
    fn ampweave_ltx_ancestral_step(
        stream: Ptr,
        state: Ptr,
        input: Const,
        positive: Const,
        negative: Const,
        clean: Const,
        mask: Const,
        grid: Grid,
        uniform: f32,
        sigma: f32,
        cfg: f32,
        step: Renoise,
    ) -> i32;
}

#[derive(Clone, Copy)]
pub struct LatentSeed<'a> {
    pub noise: &'a CudaSlice<f32>,
    pub clean: Option<&'a CudaSlice<f32>>,
    pub mask: TimeMask<'a>,
}

pub struct EulerInput<'a> {
    pub video: LatentSeed<'a>,
    pub audio: LatentSeed<'a>,
    pub positive: AvPrompt<'a>,
    pub negative: Option<AvPrompt<'a>>,
    pub cfg: f32,
    pub sigmas: &'a [f32],
    pub attention: AvBlockOptions<'a>,
}

#[derive(Clone, Copy)]
pub struct EulerProgress {
    pub step: usize,
    pub block: usize,
    pub negative: bool,
}

pub struct SampledLatents {
    pub video: CudaSlice<f32>,
    pub audio: CudaSlice<f32>,
}

struct Stream<'a> {
    state: CudaSlice<f32>,
    input: Option<CudaSlice<f32>>,
    clean: Option<&'a CudaSlice<f32>>,
    mask: Option<CudaSlice<f32>>,
    uniform: f32,
    grid: Grid,
}

impl<'a> Stream<'a> {
    fn new(
        g: &Gpu,
        seed: LatentSeed<'a>,
        shape: [usize; 3],
        frame_stride: usize,
        sigma: f32,
    ) -> Result<Self> {
        let n = words(shape)?;
        ensure!(
            seed.noise.len() == n && seed.clean.is_none_or(|x| x.len() == n),
            "LTX sampler seed geometry differs from its clip"
        );
        let rows = shape[1];
        let (map, mask_stride, uniform) = match seed.mask {
            TimeMask::Uniform(fraction) => (None, 1, fraction),
            TimeMask::Tokens(table) => (Some(table), 1, 1.),
            TimeMask::Frames(table) => (Some(table), frame_stride, 1.),
        };
        ensure!(
            uniform.is_finite()
                && map.is_none_or(|m| mask_stride > 0
                    && rows.is_multiple_of(mask_stride)
                    && m.len() == rows / mask_stride
                    && m.iter().all(|r| r.is_finite())),
            "invalid LTX sampler mask"
        );
        let grid = Grid {
            words: n,
            rows,
            frequencies: shape[2],
            mask_stride,
        };
        let mask = map
            .filter(|m| m.iter().any(|r| *r != 1.))
            .map(|m| g.upload(m))
            .transpose()?;
        let input = (uniform != 1. || mask.is_some())
            .then(|| unsafe { g.overwritten(n) })
            .transpose()?;
        let mut state = unsafe { g.overwritten(n)? };
        status(
            unsafe {
                ampweave_ltx_seed(
                    g.raw(),
                    g.write(&mut state),
                    g.read(seed.noise),
                    optional(g, seed.clean),
                    n,
                    sigma,
                )
            },
            "LTX flow seed",
        )?;
        Ok(Self {
            state,
            input,
            clean: seed.clean,
            mask,
            uniform,
            grid,
        })
    }

    fn prepare(&mut self, g: &Gpu) -> Result<&CudaSlice<f32>> {
        let Some(input) = &mut self.input else {
            return Ok(&self.state);
        };
        // LTX supplies clean, rather than re-noised, context on frozen rows.
        status(
            unsafe {
                ampweave_ltx_sampler_input(
                    g.raw(),
                    g.read(&self.state),
                    optional(g, self.clean),
                    g.write(input),
                    optional(g, self.mask.as_ref()),
                    self.grid,
                    self.uniform,
                )
            },
            "LTX flow input",
        )?;
        Ok(input)
    }

    fn advance(
        &mut self,
        g: &Gpu,
        positive: &CudaSlice<f32>,
        negative: Option<&CudaSlice<f32>>,
        sigma: f32,
        cfg: f32,
        update: Update<'_>,
    ) -> Result<()> {
        ensure!(
            positive.len() == self.grid.words
                && negative.is_none_or(|n| n.len() == self.grid.words),
            "invalid LTX flow prediction span"
        );
        let state = g.write(&mut self.state);
        let input = self
            .input
            .as_ref()
            .map_or(state.cast_const(), |x| g.read(x));
        let positive = g.read(positive);
        let negative = optional(g, negative);
        let clean = optional(g, self.clean);
        let mask = optional(g, self.mask.as_ref());
        let rc = unsafe {
            match update {
                Update::Euler(next) => ampweave_ltx_euler_step(
                    g.raw(),
                    state,
                    input,
                    positive,
                    negative,
                    clean,
                    mask,
                    self.grid,
                    self.uniform,
                    sigma,
                    next,
                    cfg,
                ),
                Update::Ancestral(step, noise) => {
                    ensure!(
                        noise.is_none_or(|n| n.len() == self.grid.words),
                        "invalid LTX renoise span"
                    );
                    ampweave_ltx_ancestral_step(
                        g.raw(),
                        state,
                        input,
                        positive,
                        negative,
                        clean,
                        mask,
                        self.grid,
                        self.uniform,
                        sigma,
                        cfg,
                        Renoise {
                            noise: optional(g, noise),
                            carry: step.carry,
                            alpha: step.alpha,
                            gain: step.noise,
                        },
                    )
                }
            }
        };
        status(rc, "LTX masked flow step")
    }
}

fn optional(g: &Gpu, x: Option<&CudaSlice<f32>>) -> Const {
    x.map_or(ptr::null(), |v| g.read(v))
}

impl AvDenoiser {
    /// Integrate the supplied flow schedule. Both CFG branches share one timestep projection.
    pub fn sample_euler(
        &self,
        g: &Gpu,
        input: EulerInput<'_>,
        work: &mut AvDenoiserWork,
        before_block: impl FnMut(EulerProgress) -> Result<()>,
    ) -> Result<SampledLatents> {
        self.sample(g, input, work, None, before_block)
    }

    /// Rectified-flow Euler ancestral with one seeded stream in video-then-audio order.
    pub fn sample_ancestral(
        &self,
        g: &Gpu,
        input: EulerInput<'_>,
        work: &mut AvDenoiserWork,
        seed: u64,
        before_block: impl FnMut(EulerProgress) -> Result<()>,
    ) -> Result<SampledLatents> {
        self.sample(g, input, work, Some(seed), before_block)
    }

    fn sample(
        &self,
        g: &Gpu,
        input: EulerInput<'_>,
        work: &mut AvDenoiserWork,
        ancestral_seed: Option<u64>,
        mut before_block: impl FnMut(EulerProgress) -> Result<()>,
    ) -> Result<SampledLatents> {
        ensure!(
            input.sigmas.len() >= 2
                && input.cfg.is_finite()
                && (0. ..=1.).contains(&input.sigmas[0])
                && input.sigmas.windows(2).all(|s| s[0] > s[1] && s[1] >= 0.),
            "invalid LTX Euler schedule"
        );
        let (v, a) = work.geometry();
        let channel = self.checkpoint().video.latent_features;
        let plane = v.latent[1]
            .checked_mul(v.latent[2])
            .context("LTX sampler video frame overflow")?;
        let sigma = input.sigmas[0];
        let mut video = Stream::new(g, input.video, [channel, v.video_tokens, 1], plane, sigma)?;
        let mut audio = Stream::new(g, input.audio, a.shape, 1, sigma)?;
        let mut renoise = ancestral_seed
            .filter(|_| input.sigmas[1] > 0.)
            .map(|seed| -> Result<_> {
                Ok((
                    PackedAvNoise::new(seed),
                    unsafe { g.overwritten(video.grid.words)? },
                    unsafe { g.overwritten(audio.grid.words)? },
                ))
            })
            .transpose()?;
        let negative = input.negative.filter(|_| input.cfg != 1.);
        for (step, times) in input.sigmas.windows(2).enumerate() {
            let (sigma, next) = (times[0], times[1]);
            let clock = TimeStep::new(
                self.checkpoint().time,
                (v, sigma, input.video.mask),
                (a, sigma, input.audio.mask),
            )?;
            let time = self.condition(g, &clock)?;
            let vx = video.prepare(g)?;
            let ax = audio.prepare(g)?;
            let mut predict = |prompt, negative| {
                self.forward(
                    g,
                    DenoiserStep {
                        video: vx,
                        audio: ax,
                        prompt,
                        time: &time,
                        options: input.attention,
                    },
                    work,
                    |block| {
                        before_block(EulerProgress {
                            step,
                            block,
                            negative,
                        })
                    },
                )
            };
            let positive = predict(input.positive, false)?;
            let uncond = negative.map(|p| predict(p, true)).transpose()?;
            let (video_update, audio_update) = if ancestral_seed.is_some() {
                let coefficients = AncestralStep::new(sigma, next, 1.)?;
                let (v, a) = if next > 0. {
                    let (rng, v, a) = renoise.as_mut().context("missing LTX ancestral buffers")?;
                    rng.fill(g, v, a)?;
                    (Some(&*v), Some(&*a))
                } else {
                    (None, None)
                };
                (
                    Update::Ancestral(coefficients, v),
                    Update::Ancestral(coefficients, a),
                )
            } else {
                (Update::Euler(next), Update::Euler(next))
            };
            video.advance(
                g,
                &positive.video,
                uncond.as_ref().map(|x| &x.video),
                sigma,
                input.cfg,
                video_update,
            )?;
            audio.advance(
                g,
                &positive.audio,
                uncond.as_ref().map(|x| &x.audio),
                sigma,
                input.cfg,
                audio_update,
            )?;
        }
        Ok(SampledLatents {
            video: video.state,
            audio: audio.state,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires one admitted CUDA device"]
    fn flow_matches_clean_anchored_euler() -> Result<()> {
        let device = std::env::var("CUDA_VISIBLE_DEVICES")?;
        let job = std::env::var("MESHIFY_JOB_ID")?;
        ensure!(
            (job.starts_with("ampweave-ltx-euler-r1-") || job.starts_with("ltx-upscale-r1-"))
                && device.starts_with("GPU-")
                && !device.contains(','),
            "run through single-GPU admission"
        );
        let g = Gpu::open_ampweave(&device)?;
        let mut checked = 0;
        let mut max_error = 0f64;
        for (freq, mask, fractions, cfg) in [
            (1, TimeMask::Uniform(1.), [1.; 6], 1.),
            (1, TimeMask::Frames(&[0., 1.]), [0., 0., 0., 1., 1., 1.], 3.),
            (
                3,
                TimeMask::Tokens(&[0.2, 0., 1., 0.5, 0.7, 1.]),
                [0.2, 0., 1., 0.5, 0.7, 1.],
                2.5,
            ),
        ] {
            let shape = [2, 6, freq];
            let n = words(shape)?;
            let fixture = |seed: usize| {
                (0..n)
                    .map(|i| ((i * 7 + seed) % 31) as f32 / 13. - 1.)
                    .collect::<Vec<_>>()
            };
            let (noise, clean, pos, neg) = (fixture(3), fixture(7), fixture(11), fixture(19));
            let (eps, base, pos_gpu, neg_gpu) = (
                g.upload(&noise)?,
                g.upload(&clean)?,
                g.upload(&pos)?,
                g.upload(&neg)?,
            );
            let seed = LatentSeed {
                noise: &eps,
                clean: Some(&base),
                mask,
            };
            let mut compare = |actual: Vec<f32>, want: &[f64]| -> Result<()> {
                ensure!(actual.len() == want.len(), "flow result size mismatch");
                for (&a, b) in actual.iter().zip(want) {
                    let error = (f64::from(a) - b).abs();
                    ensure!(
                        error.is_finite() && error <= 2e-6,
                        "LTX Euler arithmetic differs from independent reference"
                    );
                    max_error = max_error.max(error);
                    checked += 1;
                }
                Ok(())
            };
            let fractions = fractions
                .into_iter()
                .flat_map(|m| std::iter::repeat_n(m, freq))
                .cycle()
                .take(n)
                .collect::<Vec<_>>();
            for ancestral in [false, true] {
                let mut model = Stream::new(&g, seed, shape, 3, 0.85)?;
                let mut state = noise
                    .iter()
                    .zip(&clean)
                    .map(|(&n, &c)| f64::from(c) + 0.85 * f64::from(n - c))
                    .collect::<Vec<_>>();
                compare(g.download(&model.state)?, &state)?;
                let mut rng = PackedAvNoise::new(73);
                let mut v = unsafe { g.overwritten(n)? };
                let mut a = unsafe { g.overwritten(19)? };
                for (sigma, next) in [(0.85, 0.725), (0.725, 0.4219), (0.4219, 0.)] {
                    let input = fractions
                        .iter()
                        .enumerate()
                        .map(|(i, &m)| f64::from(clean[i]) + m * (state[i] - f64::from(clean[i])))
                        .collect::<Vec<_>>();
                    compare(g.download(model.prepare(&g)?)?, &input)?;
                    let draw = if ancestral && next > 0. {
                        rng.fill(&g, &mut v, &mut a)?;
                        g.download(&v)?
                    } else {
                        vec![0.; n]
                    };
                    let down = next * next / sigma;
                    let ratio = (1. - next) / (1. - down);
                    let gain = f64::sqrt(next * next - (ratio * down) * (ratio * down));
                    for i in 0..n {
                        let velocity = f64::from(neg[i]) + cfg * f64::from(pos[i] - neg[i]);
                        let predicted = input[i] - sigma * velocity;
                        let denoised =
                            f64::from(clean[i]) + fractions[i] * (predicted - f64::from(clean[i]));
                        state[i] = match (ancestral, next == 0.) {
                            (true, true) => denoised,
                            (true, false) => {
                                let at_down = denoised + down / sigma * (state[i] - denoised);
                                ratio * at_down + gain * f64::from(draw[i])
                            }
                            (false, _) => state[i] + (1. - next / sigma) * (denoised - state[i]),
                        };
                    }
                    let update = if ancestral {
                        Update::Ancestral(
                            AncestralStep::new(sigma as f32, next as f32, 1.)?,
                            (next > 0.).then_some(&v),
                        )
                    } else {
                        Update::Euler(next as f32)
                    };
                    model.advance(
                        &g,
                        &pos_gpu,
                        (cfg != 1.).then_some(&neg_gpu),
                        sigma as f32,
                        cfg as f32,
                        update,
                    )?;
                    let actual = g.download(&model.state)?;
                    if ancestral && next == 0. {
                        ensure!(
                            (0..n)
                                .all(|i| fractions[i] != 0.
                                    || actual[i].to_bits() == clean[i].to_bits()),
                            "LTX terminal anchor changed"
                        );
                    }
                    compare(actual, &state)?;
                }
            }
        }
        println!("LTX flow checked={checked} max_abs={max_error:.9}");
        Ok(())
    }
}
