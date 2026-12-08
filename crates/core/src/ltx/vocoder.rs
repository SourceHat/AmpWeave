//! Geometry of the two AMP1 generators and the saved analysis filters.
use super::archive;
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
pub struct GeneratorLayout {
    pub upsample_initial_channel: usize,
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub use_bias_at_final: bool,
    stereo: bool,
    resblock: String,
    activation: String,
    use_tanh_at_final: bool,
}

impl GeneratorLayout {
    fn validate(&self, n: usize) -> Result<()> {
        ensure!(
            self.stereo
                && self.resblock == "AMP1"
                && self.activation == "snakebeta"
                && !self.use_tanh_at_final,
            "unsupported LTX vocoder operations"
        );
        ensure!(
            self.upsample_initial_channel
                .checked_shr(self.upsample_rates.len().try_into()?)
                .unwrap_or(0)
                > 0
                && !self.upsample_rates.is_empty()
                && self.upsample_rates.len() == self.upsample_kernel_sizes.len()
                && self
                    .upsample_rates
                    .iter()
                    .zip(&self.upsample_kernel_sizes)
                    .all(|(&rate, &kernel)| rate > 0
                        && kernel >= rate
                        && (kernel - rate).is_multiple_of(2))
                && !self.resblock_kernel_sizes.is_empty()
                && self.resblock_kernel_sizes.len() == self.resblock_dilation_sizes.len()
                && self
                    .resblock_kernel_sizes
                    .iter()
                    .zip(&self.resblock_dilation_sizes)
                    .all(|(&kernel, dilations)| kernel % 2 == 1
                        && dilations.len() == 3
                        && dilations.iter().all(|&d| d > 0))
                && self
                    .upsample_rates
                    .iter()
                    .copied()
                    .try_fold(1usize, usize::checked_mul)
                    == Some(n),
            "invalid LTX vocoder geometry"
        );
        Ok(())
    }
}

#[derive(Deserialize)]
struct Metadata {
    vocoder: GeneratorLayout,
    bwe: Bwe,
}

#[derive(Deserialize)]
struct Bwe {
    #[serde(flatten)]
    generator: GeneratorLayout,
    input_sampling_rate: usize,
    output_sampling_rate: usize,
    hop_length: usize,
    n_fft: usize,
    num_mels: usize,
}

#[derive(Serialize)]
pub struct AudioVocoderLayout {
    pub mel_bins: usize,
    pub base: GeneratorLayout,
    pub extension: GeneratorLayout,
    pub input_rate: usize,
    pub output_rate: usize,
    pub mel_hop: usize,
    pub analysis_hop: usize,
    pub analysis_fft: usize,
    pub analysis_mels: usize,
    pub ratio: usize,
}

impl AudioVocoderLayout {
    pub const FORWARD_BASIS: &str = "vocoder.mel_stft.stft_fn.forward_basis";
    pub const MEL_BASIS: &str = "vocoder.mel_stft.mel_basis";

    pub fn open(weights: &WeightArchive) -> Result<Self> {
        let name = weights
            .files
            .iter()
            .next()
            .context("empty LTX audio archive")?;
        let config = archive::config(weights, name)?;
        let l = archive::audio_layout(&config)?;
        let meta: Metadata = serde_json::from_value(
            config
                .get("vocoder")
                .context("missing LTX vocoder metadata")?
                .clone(),
        )?;
        let Bwe {
            generator,
            input_sampling_rate: input_rate,
            output_sampling_rate: output_rate,
            hop_length: analysis_hop,
            n_fft: analysis_fft,
            num_mels: analysis_mels,
        } = meta.bwe;
        ensure!(
            input_rate == l.mel_sample_rate
                && output_rate == l.waveform_sample_rate
                && output_rate >= input_rate
                && output_rate.is_multiple_of(input_rate)
                && analysis_hop > 0
                && analysis_fft >= analysis_hop
                && analysis_fft.is_multiple_of(2)
                && analysis_mels > 0,
            "invalid LTX bandwidth extension geometry"
        );
        let ratio = output_rate / input_rate;
        meta.vocoder.validate(l.mel_hop)?;
        generator.validate(
            analysis_hop
                .checked_mul(ratio)
                .context("LTX bandwidth extension hop")?,
        )?;
        let frequencies = analysis_fft / 2 + 1;
        weights.require(
            Self::FORWARD_BASIS,
            Dtype::Bf16,
            &[2 * frequencies, 1, analysis_fft],
        )?;
        weights.require(Self::MEL_BASIS, Dtype::Bf16, &[analysis_mels, frequencies])?;
        Ok(Self {
            mel_bins: l.frequencies * l.mel_frames_per_latent,
            base: meta.vocoder,
            extension: generator,
            input_rate,
            output_rate,
            mel_hop: l.mel_hop,
            analysis_hop,
            analysis_fft,
            analysis_mels,
            ratio,
        })
    }

    /// Rendered samples per channel, before and after bandwidth extension.
    pub fn samples(&self, mel_frames: usize) -> Result<(usize, usize)> {
        let low = mel_frames
            .checked_mul(self.mel_hop)
            .filter(|n| *n > 0)
            .context("invalid LTX vocoder duration")?;
        let high = low
            .checked_mul(self.ratio)
            .context("LTX PCM extent overflow")?;
        Ok((low, high))
    }
}
