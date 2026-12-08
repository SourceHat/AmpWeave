//! Geometry and shifted Euler schedule for LTX-2.5.
use anyhow::{Context, Result, ensure};

mod archive;
mod audio_vae;
mod connector;
mod latent;
mod rope;
mod text;
mod time;
mod upscale;
mod video_tiles;
mod video_vae;
mod vocoder;
pub use archive::{Checkpoint, Stream};
pub use audio_vae::{AudioConv, AudioDecoderLayout, AudioResBlock, AudioStage};
pub use connector::TextConnectorLayout;
pub use latent::{AudioGeometry, AudioLayout, TokenBounds};
pub use rope::{AvRope, RopeConfig, SplitLayout, SplitRope};
pub use text::{
    Gemma4Text, TextCheckpoint, TextLayer, TextLayerKind, TextPositions, TextPrompt, TextRope,
    TextTokenizer,
};
pub use time::{TimeBlock, TimeConfig, TimeMask, TimeRole, TimeRows, TimeStep, sinusoidal_time};
pub use upscale::LatentUpscalerLayout;
pub use video_tiles::{VideoBand, VideoDecodePlan, VideoTile, VideoTileSettings};
pub use video_vae::{DecodeGrid, VideoDecoderLayout, VideoRotary, VideoStage, VideoUpsample};
pub use vocoder::{AudioVocoderLayout, GeneratorLayout};

const TEMPORAL: usize = 8;
const SPATIAL: usize = 32;
pub const DEFAULT_MAX_SHIFT: f64 = 2.05;
pub const REFINE_SIGMAS: [f32; 4] = [0.85, 0.725, 0.4219, 0.0];
pub const REFINE_SEED_OFFSET: u64 = 10_000;
pub const REMIX_SIGMAS: [f32; 9] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0,
];
const BASE_SHIFT: f64 = 0.95;
const TERMINAL: f64 = 0.1;

/// Nearest 8n+1 frame count, resolving ties like the reference worker.
pub fn frame_count(seconds: usize, fps: usize) -> Result<usize> {
    let n = seconds
        .checked_mul(fps)
        .and_then(|n| n.checked_sub(1))
        .context("invalid LTX duration")?;
    let q = n / TEMPORAL;
    let rem = n % TEMPORAL;
    let round_up = rem > TEMPORAL / 2 || (rem == TEMPORAL / 2 && q % 2 == 1);
    (q + usize::from(round_up))
        .checked_mul(TEMPORAL)
        .and_then(|n| n.checked_add(1))
        .context("LTX duration overflow")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// Width and height presented to the video VAE.
    pub padded: [usize; 2],
    /// Left and top offsets to crop the decoded video back to the request.
    pub crop: [usize; 2],
    /// Temporal, height and width token extents.
    pub latent: [usize; 3],
    pub video_tokens: usize,
}

impl Geometry {
    pub fn new(width: usize, height: usize, frames: usize) -> Result<Self> {
        Self::aligned(width, height, frames, SPATIAL)
    }

    fn aligned(width: usize, height: usize, frames: usize, alignment: usize) -> Result<Self> {
        ensure!(
            width > 0 && height > 0 && frames % TEMPORAL == 1,
            "LTX expects positive dimensions and 8n+1 frames"
        );
        let pad_w = width
            .div_ceil(alignment)
            .checked_mul(alignment)
            .context("LTX width overflow")?;
        let pad_h = height
            .div_ceil(alignment)
            .checked_mul(alignment)
            .context("LTX height overflow")?;
        let [w, h] = [pad_w / SPATIAL, pad_h / SPATIAL];
        let t = frames / TEMPORAL + 1;
        let video_tokens = t
            .checked_mul(h)
            .and_then(|n| n.checked_mul(w))
            .context("LTX latent grid overflow")?;
        Ok(Self {
            padded: [pad_w, pad_h],
            crop: [(pad_w - width) / 2, (pad_h - height) / 2],
            latent: [t, h, w],
            video_tokens,
        })
    }
}

pub struct RemixGeometry {
    pub first: Geometry,
    pub refine: Option<Geometry>,
}

impl RemixGeometry {
    /// Pad the final canvas before halving it, so sizes on odd latent boundaries crop cleanly.
    pub fn new(width: usize, height: usize, frames: usize, refine: bool) -> Result<Self> {
        if !refine {
            return Ok(Self {
                first: Geometry::new(width, height, frames)?,
                refine: None,
            });
        }
        let output = Geometry::aligned(width, height, frames, 2 * SPATIAL)?;
        let [w, h] = output.padded;
        Ok(Self {
            first: Geometry::new(w / 2, h / 2, frames)?,
            refine: Some(output),
        })
    }
}

/// The three coefficients of the rectified-flow ancestral update.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct AncestralStep {
    pub carry: f32,
    pub alpha: f32,
    pub noise: f32,
}

impl AncestralStep {
    pub fn new(sigma: f32, next: f32, eta: f32) -> Result<Self> {
        ensure!(
            sigma > next && next >= 0. && sigma <= 1. && eta.is_finite() && eta >= 0.,
            "invalid LTX ancestral transition"
        );
        let down = next * (1. + (next / sigma - 1.) * eta);
        ensure!(
            down >= 0.,
            "LTX ancestral eta exceeds the step's noise budget"
        );
        let a = 1. - next;
        let b = 1. - down;
        let noise = (next.powi(2) - down.powi(2) * a.powi(2) / b.powi(2))
            .max(0.)
            .sqrt();
        Ok(Self {
            carry: down / sigma,
            alpha: a / b,
            noise,
        })
    }
}

pub fn euler_sigmas(steps: usize, video_tokens: usize, max_shift: f64) -> Result<Vec<f32>> {
    ensure!(
        steps >= 2 && video_tokens > 0 && max_shift.is_finite() && max_shift > 0.0,
        "invalid LTX Euler schedule"
    );
    let shift = BASE_SHIFT + (video_tokens as f64 - 1024.) * ((max_shift - BASE_SHIFT) / 3072.);
    let exp = (-shift.abs()).exp();
    let last = (steps - 1) as f64;
    let mut out = Vec::new();
    out.try_reserve_exact(steps.checked_add(1).context("LTX step count overflow")?)?;
    out.push(1.);
    for i in 1..steps {
        let odds = i as f64 / (steps - i) as f64;
        // Divide the deficits before subtraction to avoid rounding 1 - sigma to zero.
        let ratio = if shift >= 0. {
            (odds / last) * ((1. + last * exp) / (1. + odds * exp))
        } else {
            (odds / last) * ((exp + last) / (exp + odds))
        };
        out.push((1. - (1. - TERMINAL) * ratio) as f32);
    }
    out.push(0.);
    Ok(out)
}

/// An explicit shift uses the geometry-dependent schedule, even at eight steps.
pub fn remix_sigmas(steps: usize, video_tokens: usize, max_shift: Option<f64>) -> Result<Vec<f32>> {
    ensure!(video_tokens > 0, "empty LTX clip");
    if steps == REMIX_SIGMAS.len() - 1 && max_shift.is_none() {
        Ok(REMIX_SIGMAS.to_vec())
    } else {
        euler_sigmas(steps, video_tokens, max_shift.unwrap_or(DEFAULT_MAX_SHIFT))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_video_uses_reference_frames_and_center_crop() -> Result<()> {
        let frames = frame_count(5, 24)?;
        assert_eq!(frames, 121);
        assert_eq!(frame_count(10, 24)?, 241);
        assert_eq!(Geometry::new(1920, 1088, frames)?.video_tokens, 32_640);
        let portrait = Geometry::new(720, 1280, frames)?;
        assert_eq!(portrait.padded, [736, 1280]);
        assert_eq!(portrait.crop, [8, 0]);
        assert_eq!(portrait.latent, [16, 40, 23]);
        Ok(())
    }

    #[test]
    fn schedule_preserves_terminal_sigma_on_large_grids() -> Result<()> {
        for tokens in [32640, 63240, 131072, 1048576] {
            let sigmas = euler_sigmas(40, tokens, DEFAULT_MAX_SHIFT)?;
            assert_eq!(sigmas.len(), 41);
            assert_eq!(sigmas[0], 1.);
            assert_eq!(sigmas[39..], [0.1, 0.]);
            assert!(sigmas.windows(2).all(|p| p[0] > p[1]));
        }
        Ok(())
    }

    #[test]
    fn remix_uses_saved_schedule_unless_the_request_overrides_it() -> Result<()> {
        for rows in [32640, 63240] {
            assert_eq!(remix_sigmas(8, rows, None)?, REMIX_SIGMAS);
            let shifted = remix_sigmas(8, rows, Some(DEFAULT_MAX_SHIFT))?;
            assert_eq!(shifted[7], 0.1);
            assert_ne!(shifted, REMIX_SIGMAS);
            assert_eq!(remix_sigmas(12, rows, None)?.len(), 13);
        }
        Ok(())
    }
}
