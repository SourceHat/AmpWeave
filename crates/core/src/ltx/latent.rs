use super::{Geometry, SPATIAL, TEMPORAL};
use anyhow::{Context, Result, ensure};
use serde::Serialize;

/// Start and end positions per axis, in the order used by LTX rotary embeddings.
pub type TokenBounds<const AXES: usize> = [[f32; 2]; AXES];

#[derive(Debug, Clone, Copy, Serialize)]
pub struct AudioLayout {
    pub channels: usize,
    pub frequencies: usize,
    pub mel_sample_rate: usize,
    pub mel_hop: usize,
    pub mel_frames_per_latent: usize,
    pub waveform_sample_rate: usize,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct AudioGeometry {
    /// Channels, time, latent frequency bins.
    pub shape: [usize; 3],
    pub waveform_samples: usize,
}

impl AudioLayout {
    pub fn geometry(self, frames: usize, fps: usize) -> Result<AudioGeometry> {
        ensure!(
            frames > 0
                && fps > 0
                && self.mel_sample_rate > 0
                && self.mel_hop > 0
                && self.mel_frames_per_latent > 0
                && self.waveform_sample_rate > 0,
            "invalid LTX audio timing"
        );
        let duration = frames as f64 / fps as f64;
        let latent_hz =
            self.mel_sample_rate as f64 / self.mel_hop as f64 / self.mel_frames_per_latent as f64;
        let time = (duration * latent_hz).round_ties_even();
        let samples = (duration * self.waveform_sample_rate as f64).round_ties_even();
        ensure!(
            time < usize::MAX as f64 && samples < usize::MAX as f64,
            "LTX audio duration overflow"
        );
        Ok(AudioGeometry {
            shape: [self.channels, time as usize, self.frequencies],
            waveform_samples: samples as usize,
        })
    }

    /// The first audio token has one mel frame; later tokens have the full stride.
    pub fn token_bounds(self, token: usize) -> TokenBounds<1> {
        let stride = self.mel_frames_per_latent as f32;
        let time = |n: f32| {
            let mel = (n * stride + 1. - stride).max(0.);
            mel * self.mel_hop as f32 / self.mel_sample_rate as f32
        };
        let start = token as f32;
        [[time(start), time(start + 1.)]]
    }
}

impl AudioGeometry {
    pub fn patchify<T: Copy>(self, latents: &[T]) -> Result<Vec<T>> {
        let [channels, time, freq] = self.shape;
        transpose_blocks(latents, channels, time, freq)
    }

    pub fn unpatchify<T: Copy>(self, tokens: &[T]) -> Result<Vec<T>> {
        let [channels, time, freq] = self.shape;
        transpose_blocks(tokens, time, channels, freq)
    }
}

impl Geometry {
    /// Video latent order is channel, time, height, width.
    pub fn patchify<T: Copy>(self, latents: &[T], channels: usize) -> Result<Vec<T>> {
        transpose_blocks(latents, channels, self.video_tokens, 1)
    }

    pub fn unpatchify<T: Copy>(self, tokens: &[T], channels: usize) -> Result<Vec<T>> {
        transpose_blocks(tokens, self.video_tokens, channels, 1)
    }

    /// Time is in seconds and the two spatial axes are in source pixels.
    pub fn token_bounds(self, token: usize, fps: usize, causal: bool) -> Result<TokenBounds<3>> {
        let [_, h, w] = self.latent;
        ensure!(
            token < self.video_tokens && fps > 0 && h > 0 && w > 0,
            "invalid LTX video position"
        );
        let [t, y, x] = [token / w / h, token / w % h, token % w];
        let seconds = 1.0 / fps as f32;
        let time = |n: usize| {
            let pixel = if causal && n > 0 {
                (n - 1) as f32 * TEMPORAL as f32 + 1.
            } else {
                n as f32 * TEMPORAL as f32
            };
            pixel * seconds
        };
        let pixels = |n: usize| [n as f32 * SPATIAL as f32, (n + 1) as f32 * SPATIAL as f32];
        Ok([[time(t), time(t + 1)], pixels(y), pixels(x)])
    }
}

/// Transpose the first two axes and keep the contiguous third axis intact.
fn transpose_blocks<T: Copy>(input: &[T], a: usize, b: usize, span: usize) -> Result<Vec<T>> {
    let row = b.checked_mul(span).context("LTX row width overflow")?;
    ensure!(
        a.checked_mul(row) == Some(input.len()),
        "LTX latent shape does not match its storage"
    );
    let mut result = Vec::new();
    result.try_reserve_exact(input.len())?;
    if input.is_empty() {
        return Ok(result);
    }
    for j in 0..b {
        for i in 0..a {
            let start = i * row + j * span;
            result.extend_from_slice(&input[start..start + span]);
        }
    }
    Ok(result)
}
