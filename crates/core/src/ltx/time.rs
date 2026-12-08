use super::{AudioGeometry, Checkpoint, Geometry};
use crate::model::Dtype;
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, slice};

const TIME_WIDTH: usize = 256;

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct TimeConfig {
    timestep_scale_multiplier: f64,
    av_ca_timestep_scale_multiplier: f64,
    cross_attention_adaln: bool,
}

impl TimeConfig {
    pub fn prompt_adaln(&self) -> bool {
        self.cross_attention_adaln
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeRole {
    VideoSelf,
    AudioSelf,
    VideoPrompt,
    AudioPrompt,
    VideoCross,
    AudioCross,
    AudioToVideoGate,
    VideoToAudioGate,
}

impl TimeRole {
    pub const ALL: [Self; 8] = [
        Self::VideoSelf,
        Self::AudioSelf,
        Self::VideoPrompt,
        Self::AudioPrompt,
        Self::VideoCross,
        Self::AudioCross,
        Self::AudioToVideoGate,
        Self::VideoToAudioGate,
    ];

    pub fn weight_prefix(self) -> &'static str {
        match self {
            Self::VideoSelf => "model.diffusion_model.adaln_single",
            Self::AudioSelf => "model.diffusion_model.audio_adaln_single",
            Self::VideoPrompt => "model.diffusion_model.prompt_adaln_single",
            Self::AudioPrompt => "model.diffusion_model.audio_prompt_adaln_single",
            Self::VideoCross => "model.diffusion_model.av_ca_video_scale_shift_adaln_single",
            Self::AudioCross => "model.diffusion_model.av_ca_audio_scale_shift_adaln_single",
            Self::AudioToVideoGate => "model.diffusion_model.av_ca_a2v_gate_adaln_single",
            Self::VideoToAudioGate => "model.diffusion_model.av_ca_v2a_gate_adaln_single",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct TimeBlock {
    pub role: TimeRole,
    pub width: usize,
    pub parts: usize,
}

impl TimeBlock {
    pub const INPUT_WIDTH: usize = TIME_WIDTH;

    /// Input projection, hidden projection, then modulation projection.
    pub fn projections(self) -> [(&'static str, usize, usize); 3] {
        [
            ("emb.timestep_embedder.linear_1", TIME_WIDTH, self.width),
            ("emb.timestep_embedder.linear_2", self.width, self.width),
            ("linear", self.width, self.width * self.parts),
        ]
    }
}

impl Checkpoint {
    pub fn timestep_blocks(&self) -> Result<Vec<TimeBlock>> {
        let mut result = Vec::new();
        for role in TimeRole::ALL {
            use TimeRole::*;
            let width = match role {
                VideoSelf | VideoPrompt | VideoCross | AudioToVideoGate => self.video.width,
                _ => self.audio.width,
            };
            let parts = match role {
                VideoSelf | AudioSelf => {
                    if self.time.cross_attention_adaln {
                        9
                    } else {
                        6
                    }
                }
                VideoPrompt | AudioPrompt => {
                    let key = format!("{}.linear.weight", role.weight_prefix());
                    if !self.denoiser.tensors.contains_key(&key) {
                        continue;
                    }
                    2
                }
                VideoCross | AudioCross => 4,
                AudioToVideoGate | VideoToAudioGate => 1,
            };
            width
                .checked_mul(parts)
                .context("LTX modulation width overflow")?;
            let block = TimeBlock { role, width, parts };
            for (suffix, input, output) in block.projections() {
                let prefix = role.weight_prefix();
                self.denoiser.require(
                    &format!("{prefix}.{suffix}.weight"),
                    Dtype::Bf16,
                    &[output, input],
                )?;
                self.denoiser.require(
                    &format!("{prefix}.{suffix}.bias"),
                    Dtype::Bf16,
                    &[output],
                )?;
            }
            result.push(block);
        }
        Ok(result)
    }
}

/// Denoise fractions, before multiplying by the current sampler timestep.
#[derive(Clone, Copy)]
pub enum TimeMask<'a> {
    Uniform(f32),
    Frames(&'a [f32]),
    Tokens(&'a [f32]),
}

pub struct TimeRows {
    values: Vec<f32>,
    indices: Vec<u32>,
    rows: usize,
    stride: usize,
}

impl TimeRows {
    fn build(
        sigma: f32,
        mask: TimeMask<'_>,
        frames: usize,
        per_frame: usize,
        scale: f32,
    ) -> Result<Self> {
        ensure!(
            frames > 0 && per_frame > 0 && sigma.is_finite(),
            "invalid LTX timestep grid"
        );
        let rows = frames
            .checked_mul(per_frame)
            .context("LTX timestep grid overflow")?;
        let clock = |fraction: f32| -> Result<f32> {
            let step = (sigma * fraction) * scale;
            ensure!(step.is_finite(), "non-finite LTX timestep");
            Ok(step)
        };
        let (fractions, stride) = match mask {
            TimeMask::Uniform(value) => {
                return Ok(Self {
                    values: vec![clock(value)?],
                    indices: Vec::new(),
                    rows,
                    stride: rows,
                });
            }
            TimeMask::Frames(values) => {
                ensure!(values.len() == frames, "LTX timestep frame mask shape");
                (values, per_frame)
            }
            TimeMask::Tokens(values) => {
                ensure!(values.len() == rows, "LTX timestep token mask shape");
                (values, 1)
            }
        };
        let mut values = Vec::new();
        let mut indices = Vec::with_capacity(fractions.len());
        let mut seen = BTreeMap::new();
        for &fraction in fractions {
            let time = clock(fraction)?;
            let key = time.to_bits();
            let slot = if let Some(&slot) = seen.get(&key) {
                slot
            } else {
                let slot = values.len().try_into()?;
                seen.insert(key, slot);
                values.push(time);
                slot
            };
            indices.push(slot);
        }
        if values.len() == 1 {
            indices = Vec::new();
        }
        Ok(Self {
            values,
            indices,
            rows,
            stride,
        })
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// An empty index table broadcasts the first value. Otherwise each entry
    /// applies to stride consecutive rows.
    pub fn index_table(&self) -> (&[u32], usize) {
        (&self.indices, self.stride)
    }

    pub fn slot(&self, row: usize) -> Option<usize> {
        (row < self.rows)
            .then(|| self.indices.get(row / self.stride).copied().unwrap_or(0) as usize)
    }

    fn maximum(&self) -> f32 {
        self.values
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
    }
}

pub struct TimeStep {
    pub video: TimeRows,
    pub audio: TimeRows,
    video_prompt: f32,
    audio_prompt: f32,
    audio_to_video: f32,
    video_to_audio: f32,
}

impl TimeStep {
    pub fn new(
        config: TimeConfig,
        video: (Geometry, f32, TimeMask<'_>),
        audio: (AudioGeometry, f32, TimeMask<'_>),
    ) -> Result<Self> {
        let scale = config.timestep_scale_multiplier;
        let factor = config.av_ca_timestep_scale_multiplier / scale;
        ensure!(
            scale > 0. && (scale as f32).is_finite() && (factor as f32).is_finite(),
            "invalid LTX timestep scaling"
        );
        let [frames, h, w] = video.0.latent;
        let per_frame = h.checked_mul(w).context("LTX timestep frame overflow")?;
        ensure!(
            frames.checked_mul(per_frame) == Some(video.0.video_tokens),
            "inconsistent LTX timestep grid"
        );
        let video = TimeRows::build(video.1, video.2, frames, per_frame, scale as f32)?;
        let audio = TimeRows::build(audio.1, audio.2, audio.0.shape[1], 1, scale as f32)?;
        let video_prompt = video.maximum();
        let audio_prompt = audio.maximum();
        let audio_to_video = audio_prompt * factor as f32;
        let video_to_audio = video_prompt * factor as f32;
        ensure!(
            audio_to_video.is_finite() && video_to_audio.is_finite(),
            "non-finite LTX gate timestep"
        );
        Ok(Self {
            video,
            audio,
            video_prompt,
            audio_prompt,
            audio_to_video,
            video_to_audio,
        })
    }

    pub fn values(&self, role: TimeRole) -> &[f32] {
        match role {
            TimeRole::VideoSelf | TimeRole::VideoCross => self.video.values(),
            TimeRole::AudioSelf | TimeRole::AudioCross => self.audio.values(),
            TimeRole::VideoPrompt => slice::from_ref(&self.video_prompt),
            TimeRole::AudioPrompt => slice::from_ref(&self.audio_prompt),
            TimeRole::AudioToVideoGate => slice::from_ref(&self.audio_to_video),
            TimeRole::VideoToAudioGate => slice::from_ref(&self.video_to_audio),
        }
    }
}

/// Checkpoint cosine/sine order, with one cast to the input BF16 dtype.
pub fn sinusoidal_time(times: &[f32]) -> Result<Vec<u16>> {
    const HALF: usize = TIME_WIDTH / 2;
    ensure!(
        times.iter().all(|x| x.is_finite()),
        "non-finite LTX sinusoidal timestep"
    );
    let mut output = Vec::new();
    output.try_reserve_exact(
        times
            .len()
            .checked_mul(TIME_WIDTH)
            .context("LTX timestep size overflow")?,
    )?;
    let exponent: [f32; HALF] =
        std::array::from_fn(|i| ((-10_000f64.ln() as f32 * i as f32) / HALF as f32).exp());
    for &time in times {
        let pairs = exponent.map(|frequency| (time * frequency).sin_cos());
        output.extend(pairs.iter().map(|&(_, cos)| bf16::from_f32(cos).to_bits()));
        output.extend(pairs.iter().map(|&(sin, _)| bf16::from_f32(sin).to_bits()));
    }
    Ok(output)
}
