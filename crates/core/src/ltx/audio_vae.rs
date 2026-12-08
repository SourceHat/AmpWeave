//! Checkpoint layout for LTX's causal mel decoder.
use super::{AudioLayout, archive};
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

const DECODER: &str = "audio_vae.decoder";
pub const MEAN: &str = "audio_vae.per_channel_statistics.mean-of-means";
pub const DEVIATION: &str = "audio_vae.per_channel_statistics.std-of-means";

#[derive(Deserialize)]
struct DecoderConfig {
    ch: usize,
    ch_mult: Vec<usize>,
    num_res_blocks: usize,
    out_ch: usize,
    attn_resolutions: Vec<usize>,
    mid_block_add_attention: bool,
    norm_type: String,
    causality_axis: String,
    #[serde(default)]
    give_pre_end: bool,
    #[serde(default)]
    tanh_out: bool,
}

#[derive(Serialize)]
pub struct AudioConv {
    pub tensor: String,
    pub input: usize,
    pub output: usize,
    pub kernel: usize,
}

impl AudioConv {
    fn read(
        weights: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
        kernel: usize,
    ) -> Result<Self> {
        let tensor = format!("{DECODER}.{name}.conv");
        weights.require(
            &format!("{tensor}.weight"),
            Dtype::Bf16,
            &[output, input, kernel, kernel],
        )?;
        weights.require(&format!("{tensor}.bias"), Dtype::Bf16, &[output])?;
        Ok(Self {
            tensor,
            input,
            output,
            kernel,
        })
    }
}

#[derive(Serialize)]
pub struct AudioResBlock {
    pub first: AudioConv,
    pub second: AudioConv,
    pub shortcut: Option<AudioConv>,
}

impl AudioResBlock {
    fn read(weights: &WeightArchive, name: &str, input: usize, output: usize) -> Result<Self> {
        let conv = |suffix, a, b, k| AudioConv::read(weights, &format!("{name}.{suffix}"), a, b, k);
        Ok(Self {
            first: conv("conv1", input, output, 3)?,
            second: conv("conv2", output, output, 3)?,
            shortcut: (input != output)
                .then(|| conv("nin_shortcut", input, output, 1))
                .transpose()?,
        })
    }
}

#[derive(Serialize)]
pub struct AudioStage {
    pub level: usize,
    pub blocks: Vec<AudioResBlock>,
    pub upsample: Option<AudioConv>,
}

#[derive(Serialize)]
pub struct AudioDecoderLayout {
    pub latent: AudioLayout,
    pub mel_bins: usize,
    pub ingress: AudioConv,
    pub middle: [AudioResBlock; 2],
    pub stages: Vec<AudioStage>,
    pub egress: AudioConv,
}

impl AudioDecoderLayout {
    pub const STATISTICS: [&str; 2] = [MEAN, DEVIATION];

    pub fn open(weights: &WeightArchive) -> Result<Self> {
        let name = weights
            .files
            .iter()
            .next()
            .context("empty LTX audio archive")?;
        let metadata = archive::config(weights, name)?;
        let latent = archive::audio_layout(&metadata)?;
        let codec = metadata
            .pointer("/audio_vae/model/params/ddconfig")
            .context("missing LTX decoder configuration")?;
        let d: DecoderConfig = serde_json::from_value(codec.clone())?;
        ensure!(
            d.norm_type == "pixel"
                && d.causality_axis == "height"
                && d.attn_resolutions.is_empty()
                && !d.mid_block_add_attention
                && !d.give_pre_end
                && !d.tanh_out,
            "unsupported LTX audio decoder operations"
        );
        let reductions: u32 = d
            .ch_mult
            .len()
            .checked_sub(1)
            .context("missing LTX mel stages")?
            .try_into()?;
        ensure!(
            1usize.checked_shl(reductions) == Some(latent.mel_frames_per_latent)
                && d.ch > 0
                && d.out_ch > 0
                && d.ch_mult.iter().all(|&x| x > 0),
            "LTX audio latent geometry differs from the decoder"
        );
        let widths = d
            .ch_mult
            .iter()
            .map(|&n| d.ch.checked_mul(n).context("LTX mel channels"))
            .collect::<Result<Vec<_>>>()?;
        let mut channels = *widths.last().unwrap();
        let ingress = AudioConv::read(weights, "conv_in", latent.channels, channels, 3)?;
        let middle = [
            AudioResBlock::read(weights, "mid.block_1", channels, channels)?,
            AudioResBlock::read(weights, "mid.block_2", channels, channels)?,
        ];
        let mut stages = Vec::new();
        for (level, &width) in widths.iter().enumerate().rev() {
            let mut blocks = Vec::new();
            for index in 0..=d.num_res_blocks {
                blocks.push(AudioResBlock::read(
                    weights,
                    &format!("up.{level}.block.{index}"),
                    channels,
                    width,
                )?);
                channels = width;
            }
            let upsample = (level != 0)
                .then(|| {
                    AudioConv::read(
                        weights,
                        &format!("up.{level}.upsample.conv"),
                        channels,
                        channels,
                        3,
                    )
                })
                .transpose()?;
            stages.push(AudioStage {
                level,
                blocks,
                upsample,
            });
        }
        for key in Self::STATISTICS {
            let words = latent
                .channels
                .checked_mul(latent.frequencies)
                .context("LTX audio statistics size")?;
            weights.require(key, Dtype::Bf16, &[words])?;
        }
        let egress = AudioConv::read(weights, "conv_out", channels, d.out_ch, 3)?;
        let mel_bins = latent.frequencies * latent.mel_frames_per_latent;
        Ok(Self {
            latent,
            mel_bins,
            ingress,
            middle,
            stages,
            egress,
        })
    }

    /// Time, frequency and channel, with the causal leading frames removed.
    pub fn mel_shape(&self, time: usize) -> Result<[usize; 3]> {
        let frames = time
            .checked_sub(1)
            .and_then(|t| t.checked_mul(self.latent.mel_frames_per_latent))
            .and_then(|t| t.checked_add(1))
            .context("invalid LTX mel duration")?;
        Ok([frames, self.mel_bins, self.egress.output])
    }
}
