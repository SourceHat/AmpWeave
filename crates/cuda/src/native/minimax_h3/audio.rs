//! FP32 stereo decoding with the original H3 BigVGAN checkpoint.
use crate::native::{
    Const, Gpu, Ptr, status,
    vocoder::{Conv, Filter, Generator, Names, Spec, parameter},
};
use ampweave_core::model::WeightArchive;
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

type Device = CudaSlice<f32>;
const LATENT: usize = 32;

unsafe extern "C" {
    fn ampweave_h3_audio_input(
        s: Ptr,
        stereo: Const,
        mean: Const,
        std: Const,
        out: Ptr,
        frames: i32,
        channel: i32,
    ) -> i32;
}

pub struct AudioVae {
    mean: Device,
    std: Device,
    embed: Conv,
    generator: Generator,
}

pub struct StereoWaveform {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

impl AudioVae {
    pub const SAMPLE_RATE: u32 = 32_000;
    pub const HOP: usize = 800;

    pub fn load(g: &Gpu, a: &WeightArchive) -> Result<Self> {
        let filters = [3, 7, 11].map(|taps| Filter {
            taps,
            dilation: &[1, 3, 5],
        });
        let generator = Generator::load(
            g,
            a,
            Spec {
                root: "decoder",
                names: Names::Flat,
                input: 2048,
                hidden: 1024,
                output: 1,
                upsamples: &[(5, 9), (5, 9), (2, 4), (2, 4), (2, 4), (2, 4), (2, 4)],
                filters: &filters,
                post_bias: false,
                clamp: true,
            },
        )?;
        Ok(Self {
            mean: parameter(g, a, "latents_mean", &[LATENT])?,
            std: parameter(g, a, "latents_std", &[LATENT])?,
            embed: Conv::load(g, a, "dec_in_proj", (LATENT, 2048), 1, 1, true)?,
            generator,
        })
    }

    /// Decode [32, 2, frames] normalized latents, reusing workspace between channels.
    pub fn decode(
        &self,
        g: &Gpu,
        latent: &Device,
        cancelled: impl Fn() -> bool,
    ) -> Result<StereoWaveform> {
        let frames = latent.len() / (2 * LATENT);
        ensure!(
            frames > 0
                && frames <= i32::MAX as usize / (Self::HOP * 16)
                && latent.len() == 2 * LATENT * frames,
            "invalid H3 stereo latent extent"
        );
        let mut scratch = self.generator.work(g, frames)?;
        let mut channel = |channel| -> Result<Vec<f32>> {
            let mut input: Device = unsafe { g.overwritten(frames * LATENT)? };
            status(
                unsafe {
                    ampweave_h3_audio_input(
                        g.raw(),
                        g.read(latent),
                        g.read(&self.mean),
                        g.read(&self.std),
                        g.write(&mut input),
                        frames as i32,
                        channel,
                    )
                },
                "H3 audio latent normalization",
            )?;
            let x = self.embed.run(g, &input, &mut scratch.columns)?;
            g.download(&self.generator.run(g, &x, &mut scratch, &cancelled)?)
        };
        Ok(StereoWaveform {
            sample_rate: Self::SAMPLE_RATE,
            left: channel(0)?,
            right: channel(1)?,
        })
    }
}
