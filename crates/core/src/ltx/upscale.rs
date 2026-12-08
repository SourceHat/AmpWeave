//! The checkpoint's frame-preserving, two-times spatial latent upscaler.
use super::{DecodeGrid, archive};
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Config {
    #[serde(rename = "_class_name")]
    class: String,
    in_channels: usize,
    mid_channels: usize,
    num_blocks_per_stage: usize,
    dims: usize,
    spatial_upsample: bool,
    temporal_upsample: bool,
    spatial_scale: f32,
    rational_resampler: bool,
}

#[derive(Serialize)]
pub struct LatentUpscalerLayout {
    pub latent_channels: usize,
    pub hidden: usize,
    pub blocks: usize,
}

impl LatentUpscalerLayout {
    pub const GROUPS: usize = 32;

    pub fn open(weights: &WeightArchive) -> Result<Self> {
        let file = weights
            .files
            .iter()
            .next()
            .context("empty LTX upscaler archive")?;
        let c: Config = serde_json::from_value(archive::config(weights, file)?)?;
        ensure!(
            c.class == "LatentUpsampler"
                && c.dims == 3
                && c.spatial_upsample
                && !c.temporal_upsample
                && !c.rational_resampler
                && c.spatial_scale == 2.
                && c.in_channels > 0
                && c.mid_channels > 0
                && c.mid_channels.is_multiple_of(Self::GROUPS)
                && c.num_blocks_per_stage > 0,
            "unsupported LTX latent upscaler architecture"
        );
        let conv = |name: &str, a, b, spatial| -> Result<()> {
            let shape = if spatial {
                vec![b, a, 3, 3]
            } else {
                vec![b, a, 3, 3, 3]
            };
            weights.require(&format!("{name}.weight"), Dtype::Bf16, &shape)?;
            weights.require(&format!("{name}.bias"), Dtype::Bf16, &[b])
        };
        let norm = |name: &str| -> Result<()> {
            for suffix in ["weight", "bias"] {
                weights.require(&format!("{name}.{suffix}"), Dtype::Bf16, &[c.mid_channels])?;
            }
            Ok(())
        };
        conv("initial_conv", c.in_channels, c.mid_channels, false)?;
        norm("initial_norm")?;
        for stage in ["res_blocks", "post_upsample_res_blocks"] {
            for i in 0..c.num_blocks_per_stage {
                for branch in 1..=2 {
                    conv(
                        &format!("{stage}.{i}.conv{branch}"),
                        c.mid_channels,
                        c.mid_channels,
                        false,
                    )?;
                    norm(&format!("{stage}.{i}.norm{branch}"))?;
                }
            }
        }
        conv(
            "upsampler.0",
            c.mid_channels,
            c.mid_channels.checked_mul(4).context("LTX upscale width")?,
            true,
        )?;
        conv("final_conv", c.mid_channels, c.in_channels, false)?;
        Ok(Self {
            latent_channels: c.in_channels,
            hidden: c.mid_channels,
            blocks: c.num_blocks_per_stage,
        })
    }

    pub fn output(&self, mut axes: [usize; 3]) -> Result<DecodeGrid> {
        for dim in &mut axes[1..] {
            *dim = dim.checked_mul(2).context("LTX upscale dimensions")?;
        }
        let grid = DecodeGrid {
            axes,
            channels: self.latent_channels,
        };
        grid.words()?;
        Ok(grid)
    }
}
