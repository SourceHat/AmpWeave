use super::MediaLatents;
use crate::native::{Gpu, av_noise::PackedAvNoise};
use ampweave_core::minimax_h3::CpuNormal;
use anyhow::{Result, ensure};

pub fn initial_noise(g: &Gpu, seed: u64, video: usize, stereo: usize) -> Result<MediaLatents> {
    ensure!(
        video >= 16
            && video
                .checked_add(stereo)
                .is_some_and(|n| n <= i32::MAX as usize),
        "invalid H3 initial latent extent"
    );
    let mut rng = CpuNormal::new(seed);
    let mut host = vec![0.; video.max(stereo)];
    rng.fill(&mut host[..video])?;
    let video = g.upload(&host[..video])?;
    let audio = if stereo > 0 {
        // Comfy draws both tensors consecutively from the same CPU generator.
        rng.fill(&mut host[..stereo])?;
        Some(g.upload(&host[..stereo])?)
    } else {
        None
    };
    Ok(MediaLatents { video, audio })
}

/// The renoise generator draws a single flat video-plus-audio tensor.
/// It writes the two halves directly to device buffers, without a copy.
pub struct PikaNoise(PackedAvNoise);

impl PikaNoise {
    pub fn new(seed: u64) -> Self {
        Self(PackedAvNoise::new(seed.wrapping_add(1)))
    }

    pub fn draw(&mut self, g: &Gpu, video: usize, stereo: usize) -> Result<MediaLatents> {
        ensure!(
            video > 0
                && stereo > 0
                && video
                    .checked_add(stereo)
                    .is_some_and(|n| n <= i32::MAX as usize),
            "invalid Pika renoise extent"
        );
        let mut v = unsafe { g.overwritten::<f32>(video)? };
        let mut a = unsafe { g.overwritten::<f32>(stereo)? };
        self.0.fill(g, &mut v, &mut a)?;
        Ok(MediaLatents {
            video: v,
            audio: Some(a),
        })
    }
}
