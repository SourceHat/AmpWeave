//! The BF16 causal VAE shared by the two Wan A14B modes.
use super::open_shard;
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub struct VaeCheckpoint {
    pub weights: WeightArchive,
    pub base: usize,
}

impl VaeCheckpoint {
    pub const LATENT: usize = 16;
    pub const RGB: usize = 3;

    pub fn open(path: &Path) -> Result<Self> {
        let weights = open_shard(path)?;
        let gamma = weights.tensor("decoder.head.0.gamma")?;
        let base = *gamma.shape.first().context("missing Wan VAE width")?;
        let wide = base.checked_mul(4).context("Wan VAE width overflow")?;
        ensure!(base > 0, "empty Wan VAE width");
        for (name, shape) in [
            ("decoder.head.0.gamma", vec![base, 1, 1, 1]),
            ("conv2.weight", vec![Self::LATENT, Self::LATENT, 1, 1, 1]),
            ("decoder.conv1.weight", vec![wide, Self::LATENT, 3, 3, 3]),
            ("decoder.head.2.weight", vec![Self::RGB, base, 3, 3, 3]),
            ("encoder.conv1.weight", vec![base, Self::RGB, 3, 3, 3]),
        ] {
            weights.require(name, Dtype::Bf16, &shape)?;
        }
        Ok(Self { weights, base })
    }

    /// Output dimensions in time, height, width order.
    pub fn output_shape([t, h, w]: [usize; 3]) -> Result<[usize; 3]> {
        ensure!(t > 0 && h > 0 && w > 0, "empty Wan VAE latent");
        Ok([
            (t - 1)
                .checked_mul(4)
                .and_then(|x| x.checked_add(1))
                .context("Wan VAE video length overflow")?,
            h.checked_mul(8).context("Wan VAE height overflow")?,
            w.checked_mul(8).context("Wan VAE width overflow")?,
        ])
    }

    /// Keep the first frame plus complete groups of four. Crop spatial edges symmetrically.
    pub fn encoded_shape([t, h, w]: [usize; 3]) -> Result<[usize; 3]> {
        ensure!(t > 0 && h >= 8 && w >= 8, "empty Wan VAE input crop");
        Ok([1 + (t - 1) / 4, h / 8, w / 8])
    }
}
