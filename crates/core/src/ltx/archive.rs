use super::connector::ConnectorConfig;
use super::{AudioLayout, RopeConfig, TimeConfig};
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

const DENOISER: &str = "model.diffusion_model.";
const AUDIO_DOWNSAMPLE: usize = 4;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Stream {
    pub heads: usize,
    pub head_dim: usize,
    pub width: usize,
    pub latent_features: usize,
}

pub struct Checkpoint {
    pub denoiser: WeightArchive,
    pub video_vae: WeightArchive,
    pub audio_vae: WeightArchive,
    pub video: Stream,
    pub audio: Stream,
    pub audio_layout: AudioLayout,
    pub layers: usize,
    pub video_text_width: usize,
    pub audio_text_width: usize,
    pub gated_attention: bool,
    pub video_ff_bias: bool,
    pub audio_ff_bias: bool,
    pub causal_video_positions: bool,
    pub rotary: RopeConfig,
    pub time: TimeConfig,
    pub(super) connector_config: ConnectorConfig,
}

#[derive(Deserialize)]
struct DenoiserConfig {
    num_layers: usize,
    num_attention_heads: usize,
    attention_head_dim: usize,
    in_channels: usize,
    out_channels: usize,
    cross_attention_dim: Option<usize>,
    audio_num_attention_heads: usize,
    audio_attention_head_dim: usize,
    audio_out_channels: usize,
    causal_temporal_positioning: bool,
    #[serde(default)]
    apply_gated_attention: bool,
    #[serde(default = "default_bias")]
    ff_bias: bool,
    #[serde(default = "default_bias")]
    audio_ff_bias: bool,
    #[serde(flatten)]
    rotary: RopeConfig,
    #[serde(flatten)]
    time: TimeConfig,
    #[serde(flatten)]
    connector: ConnectorConfig,
}

fn default_bias() -> bool {
    true
}

impl Checkpoint {
    pub fn open(denoiser: &Path, video_vae: &Path, audio_vae: &Path) -> Result<Self> {
        let (denoiser, denoiser_name) = open(denoiser)?;
        let (video_vae, _) = open(video_vae)?;
        let (audio_vae, audio_name) = open(audio_vae)?;
        let metadata = config(&denoiser, &denoiser_name)?;
        let c: DenoiserConfig = serde_json::from_value(
            metadata
                .get("transformer")
                .context("LTX transformer metadata")?
                .clone(),
        )?;
        ensure!(
            c.num_layers > 0 && c.in_channels == c.out_channels,
            "invalid LTX transformer geometry"
        );
        let audio_layout = audio_layout(&config(&audio_vae, &audio_name)?)?;
        let audio_features = audio_layout
            .channels
            .checked_mul(audio_layout.frequencies)
            .context("LTX audio feature overflow")?;
        ensure!(
            audio_features == c.audio_out_channels,
            "LTX audio checkpoint feature mismatch"
        );
        let video = stream(c.num_attention_heads, c.attention_head_dim, c.in_channels)?;
        let audio = stream(
            c.audio_num_attention_heads,
            c.audio_attention_head_dim,
            audio_features,
        )?;
        for (s, patch, output) in [
            (video, "patchify_proj", "proj_out"),
            (audio, "audio_patchify_proj", "audio_proj_out"),
        ] {
            tensor(
                &denoiser,
                &format!("{DENOISER}{patch}.weight"),
                &[s.width, s.latent_features],
            )?;
            tensor(
                &denoiser,
                &format!("{DENOISER}{output}.weight"),
                &[s.latent_features, s.width],
            )?;
        }
        for (archive, prefix, stream) in
            [(&video_vae, "", video), (&audio_vae, "audio_vae.", audio)]
        {
            for name in ["mean-of-means", "std-of-means"] {
                tensor(
                    archive,
                    &format!("{prefix}per_channel_statistics.{name}"),
                    &[stream.latent_features],
                )?;
            }
        }
        Ok(Self {
            denoiser,
            video_vae,
            audio_vae,
            video,
            audio,
            audio_layout,
            layers: c.num_layers,
            video_text_width: c.cross_attention_dim.unwrap_or(video.width),
            audio_text_width: c.rotary.audio_text_width(),
            gated_attention: c.apply_gated_attention,
            video_ff_bias: c.ff_bias,
            audio_ff_bias: c.audio_ff_bias,
            causal_video_positions: c.causal_temporal_positioning,
            rotary: c.rotary,
            time: c.time,
            connector_config: c.connector,
        })
    }
}

pub(super) fn open(path: &Path) -> Result<(WeightArchive, String)> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .context("LTX archive file name")?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok((WeightArchive::open_shard(dir, name)?, name.into()))
}

pub(super) fn config(archive: &WeightArchive, name: &str) -> Result<Value> {
    let meta = archive.shard_metadata(name)?;
    Ok(serde_json::from_str(
        meta.get("config").context("missing LTX archive config")?,
    )?)
}

pub(super) fn audio_layout(config: &Value) -> Result<AudioLayout> {
    let number = |path: &str| -> Result<usize> {
        let value = config
            .pointer(path)
            .and_then(Value::as_u64)
            .with_context(|| format!("missing LTX audio metadata {path}"))?;
        ensure!(value > 0, "zero LTX audio geometry");
        Ok(value.try_into()?)
    };
    let mel = number("/audio_vae/model/params/ddconfig/mel_bins")?;
    ensure!(
        mel.is_multiple_of(AUDIO_DOWNSAMPLE),
        "invalid LTX audio mel frequency"
    );
    Ok(AudioLayout {
        channels: number("/audio_vae/model/params/ddconfig/z_channels")?,
        frequencies: mel / AUDIO_DOWNSAMPLE,
        mel_sample_rate: number("/audio_vae/preprocessing/audio/sampling_rate")?,
        mel_hop: number("/audio_vae/preprocessing/stft/hop_length")?,
        mel_frames_per_latent: AUDIO_DOWNSAMPLE,
        waveform_sample_rate: number("/vocoder/bwe/output_sampling_rate")?,
    })
}

fn stream(heads: usize, head_dim: usize, latent_features: usize) -> Result<Stream> {
    ensure!(
        heads > 0 && head_dim > 0 && latent_features > 0,
        "empty LTX stream"
    );
    let width = heads
        .checked_mul(head_dim)
        .context("LTX attention width overflow")?;
    Ok(Stream {
        heads,
        head_dim,
        width,
        latent_features,
    })
}

fn tensor(archive: &WeightArchive, name: &str, shape: &[usize]) -> Result<()> {
    let tensor = archive.tensor(name)?;
    ensure!(
        tensor.shape == shape && matches!(tensor.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32),
        "invalid LTX tensor layout: {name}"
    );
    Ok(())
}
