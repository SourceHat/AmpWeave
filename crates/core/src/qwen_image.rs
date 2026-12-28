//! Checkpoint layout and deterministic flow schedule for Qwen Image 2.1.

use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{fs::File, path::Path};

mod conditioning;
mod layout;
pub use conditioning::{PromptEncoder, PromptPlan};
pub use layout::{
    AttentionLayout, AttentionSpan, JointLayout, JointSource, JointToken, LatentShape,
};

const DIFFUSION_WEIGHTS: &str = "diffusion_pytorch_model";

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_reader(File::open(path)?).with_context(|| format!("parse {}", path.display()))
}

#[derive(Deserialize)]
struct Components {
    #[serde(rename = "_class_name")]
    class: String,
    transformer: [String; 2],
    vae: [String; 2],
    text_encoder: [String; 2],
    scheduler: [String; 2],
}

#[derive(Deserialize, Serialize)]
pub struct Transformer {
    #[serde(rename = "_class_name")]
    class: String,
    pub in_channels: usize,
    pub out_channels: usize,
    pub patch_size: usize,
    pub num_layers: usize,
    pub attention_head_dim: usize,
    pub num_attention_heads: usize,
    pub context_in_dim: usize,
    pub mlp_ratio: usize,
    pub axes_dims_rope: [usize; 3],
    pub eps: f32,
    pub causal_condition: bool,
}

impl Transformer {
    fn verify(&self, weights: &WeightArchive) -> Result<()> {
        let h = self
            .num_attention_heads
            .checked_mul(self.attention_head_dim)
            .context("Qwen Image head dimension overflow")?;
        ensure!(
            self.class == "QwenImage21Transformer2DModel"
                && (1..=128).contains(&self.num_layers)
                && (1..=16384).contains(&h)
                && (1..=16384).contains(&self.context_in_dim)
                && (1..=16).contains(&self.mlp_ratio)
                && (1..=16).contains(&self.patch_size)
                && (1..=512).contains(&self.in_channels)
                && (1..=512).contains(&self.out_channels)
                && self
                    .axes_dims_rope
                    .iter()
                    .all(|&d| d <= h && d > 0 && d.is_multiple_of(2))
                && self.axes_dims_rope.iter().sum::<usize>() == self.attention_head_dim
                && self.eps.is_finite()
                && self.eps > 0.0,
            "unsupported Qwen Image transformer geometry"
        );
        let patch = self.patch_size * self.patch_size;
        let check = |name: &str, shape: &[usize]| weights.require(name, Dtype::Bf16, shape);
        for (name, shape) in [
            ("img_in.weight", [h, patch * self.in_channels]),
            ("txt_in.in_layer.weight", [h, self.context_in_dim]),
            ("txt_in.out_layer.weight", [h, h]),
            (
                "time_text_embed.timestep_embedder.linear_1.weight",
                [h, 256],
            ),
            ("time_text_embed.timestep_embedder.linear_2.weight", [h, h]),
            ("modulation.1.weight", [4 * h, h]),
            ("norm_out.linear.weight", [h, h]),
            ("proj_out.weight", [patch * self.out_channels, h]),
        ] {
            check(name, &shape)?;
        }
        check("txt_in.text_norm.weight", &[self.context_in_dim])?;
        let mlp = self.mlp_ratio * h;
        for i in 0..self.num_layers {
            let root = format!("transformer_blocks.{i}");
            for (name, shape) in [
                ("attn.to_q.weight", [h, h]),
                ("attn.to_k.weight", [h, h]),
                ("attn.to_v.weight", [h, h]),
                ("attn.to_out.0.weight", [h, h]),
                ("img_mlp.gate_layer.weight", [mlp, h]),
                ("img_mlp.proj.weight", [mlp, h]),
                ("img_mlp.out.weight", [h, mlp]),
            ] {
                check(&format!("{root}.{name}"), &shape)?;
            }
            for name in ["attn.norm_q.weight", "attn.norm_k.weight"] {
                check(&format!("{root}.{name}"), &[self.attention_head_dim])?;
            }
        }
        ensure!(
            weights.tensors.len() == 9 + 9 * self.num_layers,
            "unexpected tensors in Qwen Image transformer"
        );
        Ok(())
    }
}

#[derive(Deserialize)]
pub struct Vae {
    #[serde(rename = "_class_name")]
    class: String,
    pub z_dim: usize,
    pub scale_factor_spatial: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    base_dim: usize,
    decoder_base_dim: Option<usize>,
    dim_mult: Vec<usize>,
    num_res_blocks: usize,
    in_channels: usize,
    out_channels: usize,
    is_residual: bool,
    patch_size: Option<usize>,
    #[serde(rename = "temperal_downsample")]
    temporal_downsample: Vec<bool>,
}

pub struct VaeDecoderLayout {
    pub latent: usize,
    pub stage_channels: Vec<usize>,
    pub temporal_upsample: Vec<bool>,
    pub res_blocks: usize,
    pub output: usize,
    pub spatial_scale: usize,
}

pub struct VaeEncoderLayout {
    pub input: usize,
    pub stem: usize,
    pub latent: usize,
    pub stage_channels: Vec<usize>,
    pub temporal_downsample: Vec<bool>,
    pub res_blocks: usize,
    pub spatial_scale: usize,
}

impl Vae {
    fn validate_single_frame(&self) -> Result<()> {
        let stages = self.dim_mult.len();
        ensure!(
            self.class == "AutoencoderKLQwenImage21"
                && self.is_residual
                && self.patch_size.is_none()
                && (1..=8).contains(&stages)
                && self.temporal_downsample.len() == stages - 1
                && self.scale_factor_spatial == 1 << (stages - 1)
                && (1..=512).contains(&self.z_dim)
                && (1..=16).contains(&self.in_channels)
                && (1..=16).contains(&self.out_channels)
                && (1..=8).contains(&self.num_res_blocks),
            "unsupported Qwen Image single-frame VAE geometry"
        );
        Ok(())
    }

    fn stage_channels(&self, base: usize) -> Result<Vec<usize>> {
        ensure!(
            (1..=4096).contains(&base),
            "unsupported Qwen Image VAE base width"
        );
        self.dim_mult
            .iter()
            .map(|&mult| {
                base.checked_mul(mult)
                    .filter(|n| (1..=4096).contains(n))
                    .context("unsupported Qwen Image VAE stage width")
            })
            .collect()
    }

    pub fn encoder_layout(&self) -> Result<VaeEncoderLayout> {
        self.validate_single_frame()?;
        Ok(VaeEncoderLayout {
            input: self.in_channels,
            stem: self.base_dim,
            latent: self.z_dim,
            stage_channels: self.stage_channels(self.base_dim)?,
            temporal_downsample: self.temporal_downsample.clone(),
            res_blocks: self.num_res_blocks,
            spatial_scale: self.scale_factor_spatial,
        })
    }

    pub fn decoder_layout(&self) -> Result<VaeDecoderLayout> {
        self.validate_single_frame()?;
        let mut stage_channels =
            self.stage_channels(self.decoder_base_dim.unwrap_or(self.base_dim))?;
        stage_channels.reverse();
        Ok(VaeDecoderLayout {
            latent: self.z_dim,
            stage_channels,
            temporal_upsample: self.temporal_downsample.iter().rev().copied().collect(),
            res_blocks: self.num_res_blocks + 1,
            output: self.out_channels,
            spatial_scale: self.scale_factor_spatial,
        })
    }

    /// Convert one channel-major VAE sample into or out of diffusion space.
    pub fn transform_latents(&self, sample: &mut [bf16], encode: bool) -> Result<()> {
        ensure!(
            self.z_dim > 0
                && !sample.is_empty()
                && sample.len().is_multiple_of(self.z_dim)
                && self.latents_mean.len() == self.z_dim
                && self.latents_std.len() == self.z_dim,
            "invalid VAE latent span"
        );
        let pixels = sample.len() / self.z_dim;
        let channels = self.latents_mean.iter().zip(&self.latents_std);
        for (&mean, &std) in channels.clone() {
            ensure!(
                mean.is_finite() && std.is_finite() && bf16::from_f32(std).to_f32() > 0.0,
                "invalid VAE latent calibration"
            );
        }
        for ((&mean, &std), row) in channels.zip(sample.chunks_exact_mut(pixels)) {
            let mean = bf16::from_f32(mean).to_f32();
            let std = bf16::from_f32(std).to_f32();
            for x in row {
                // The reference performs each operation on a BF16 tensor.
                let y = if encode {
                    bf16::from_f32(x.to_f32() - mean).to_f32() / std
                } else {
                    bf16::from_f32(x.to_f32() * std).to_f32() + mean
                };
                *x = bf16::from_f32(y);
            }
        }
        Ok(())
    }
}

#[derive(Deserialize)]
pub struct FlowMatch {
    #[serde(rename = "_class_name")]
    class: String,
    pub num_train_timesteps: usize,
    base_image_seq_len: usize,
    max_image_seq_len: usize,
    base_shift: f64,
    max_shift: f64,
    shift_terminal: Option<f32>,
    use_dynamic_shifting: bool,
    time_shift_type: String,
    #[serde(default)]
    invert_sigmas: bool,
    #[serde(default)]
    stochastic_sampling: bool,
    #[serde(default)]
    use_beta_sigmas: bool,
    #[serde(default)]
    use_exponential_sigmas: bool,
    #[serde(default)]
    use_karras_sigmas: bool,
}

impl FlowMatch {
    fn verify(&self) -> Result<()> {
        ensure!(
            self.class == "FlowMatchEulerDiscreteScheduler"
                && self.num_train_timesteps > 0
                && self.base_image_seq_len > 0
                && self.base_image_seq_len < self.max_image_seq_len
                && self.base_shift.is_finite()
                && self.max_shift.is_finite()
                && self.shift_terminal.is_none_or(|s| (0.0..1.0).contains(&s))
                && self.use_dynamic_shifting
                && self.time_shift_type == "exponential"
                && !self.invert_sigmas
                && !self.stochastic_sampling
                && !self.use_beta_sigmas
                && !self.use_exponential_sigmas
                && !self.use_karras_sigmas,
            "unsupported Qwen Image flow scheduler"
        );
        Ok(())
    }

    /// Qwen Image 2.1 uses one sigma per denoise step and an appended zero.
    pub fn sigmas(&self, latent_tokens: usize, steps: usize) -> Result<Vec<f32>> {
        self.verify()?;
        ensure!(
            latent_tokens > 0 && steps > 0,
            "invalid Qwen Image schedule dimensions"
        );
        // Terminal stretching requires two distinct sigmas. A single step
        // advances directly from the initial noise to zero.
        if steps == 1 {
            return Ok(vec![1.0, 0.0]);
        }
        let slope = (self.max_shift - self.base_shift)
            / (self.max_image_seq_len - self.base_image_seq_len) as f64;
        let mu = self.base_shift + slope * (latent_tokens as f64 - self.base_image_seq_len as f64);
        let shift = mu.exp() as f32;
        let mut sigmas: Vec<f32> = Vec::new();
        sigmas.try_reserve_exact(steps.checked_add(1).context("sigma count overflow")?)?;
        for step in 0..steps {
            let t = ((steps - step) as f64 / steps as f64) as f32;
            sigmas.push(shift / (shift + (t.recip() - 1.0)));
        }
        if let Some(terminal) = self.shift_terminal.filter(|&s| s > 0.0) {
            let stretch = (1.0 - sigmas[steps - 1]) / (1.0 - terminal);
            for sigma in &mut sigmas {
                *sigma = 1.0 - (1.0 - *sigma) / stretch;
            }
        }
        sigmas.push(0.0);
        ensure!(
            sigmas[0] == 1.0 && sigmas.windows(2).all(|s| s[1] < s[0]),
            "degenerate Qwen Image flow schedule"
        );
        Ok(sigmas)
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod schedule_tests {
    use super::FlowMatch;

    #[test]
    fn one_step_works_with_terminal_shift() -> anyhow::Result<()> {
        let schedule: FlowMatch = serde_json::from_value(serde_json::json!({
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "num_train_timesteps": 1000,
            "base_image_seq_len": 256,
            "max_image_seq_len": 8192,
            "base_shift": 0.5,
            "max_shift": 0.9,
            "shift_terminal": 0.02,
            "use_dynamic_shifting": true,
            "time_shift_type": "exponential"
        }))?;
        assert_eq!(schedule.sigmas(4096, 1)?, [1.0, 0.0]);
        let two = schedule.sigmas(4096, 2)?;
        assert!((two[1] - 0.02).abs() < 1e-6);
        assert!(schedule.sigmas(4096, 0).is_err());
        assert!(schedule.sigmas(0, 1).is_err());
        Ok(())
    }
}

/// Advance the target only. The scheduler upcasts the sample but multiplies
/// the model's BF16 velocity by the scalar timestep before adding it.
pub fn euler_step(sample: &mut [bf16], velocity: &[bf16], sigma: f32, next: f32) -> Result<()> {
    ensure!(
        !sample.is_empty()
            && sample.len() == velocity.len()
            && (0.0..=1.0).contains(&next)
            && sigma <= 1.0
            && sigma > next,
        "invalid Qwen Image Euler step"
    );
    let dt = bf16::from_f32(next - sigma).to_f32();
    for (x, v) in sample.iter_mut().zip(velocity) {
        let update = bf16::from_f32(dt * v.to_f32()).to_f32();
        *x = bf16::from_f32(x.to_f32() + update);
    }
    Ok(())
}

/// Qwen Image 2.1 rounds the scheduler timestep to BF16 before scaling it
/// to the unit interval. The transformer uses cosine followed by sine.
pub fn timestep_embedding(timestep: f32) -> Result<[f32; 256]> {
    ensure!(
        timestep.is_finite() && timestep >= 0.0,
        "invalid Qwen Image timestep"
    );
    let rounded = bf16::from_f32(timestep).to_f32();
    let t = 1000.0 * bf16::from_f32(rounded / 1000.0).to_f32();
    ensure!(t.is_finite(), "Qwen Image timestep overflow");
    let mut output = [0.0; 256];
    for i in 0..128 {
        let freq = (-10000.0_f32.ln() * i as f32 / 128.0).exp();
        let (sin, cos) = (t * freq).sin_cos();
        output[i] = cos;
        output[128 + i] = sin;
    }
    Ok(output)
}

pub struct Checkpoint {
    pub geometry: Transformer,
    pub vae_config: Vae,
    pub schedule: FlowMatch,
    pub transformer: WeightArchive,
    pub text_encoder: WeightArchive,
    pub vae: WeightArchive,
}

impl Checkpoint {
    pub fn open(root: &Path) -> Result<Self> {
        let c: Components = read(&root.join("model_index.json"))?;
        ensure!(
            c.class == "QwenImage21Pipeline"
                && c.transformer == ["diffusers", "QwenImage21Transformer2DModel"]
                && c.vae == ["diffusers", "AutoencoderKLQwenImage21"]
                && c.text_encoder == ["transformers", "Qwen3VLForConditionalGeneration"]
                && c.scheduler == ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "unsupported Qwen Image component manifest"
        );
        let transformer = root.join("transformer");
        let vae = root.join("vae");
        let text = root.join("text_encoder");
        let geometry: Transformer = read(&transformer.join("config.json"))?;
        let vae_config: Vae = read(&vae.join("config.json"))?;
        let schedule: FlowMatch = read(&root.join("scheduler/scheduler_config.json"))?;
        let transformer = WeightArchive::open_named(&transformer, DIFFUSION_WEIGHTS)?;
        geometry.verify(&transformer)?;
        schedule.verify()?;
        ensure!(
            vae_config.class == "AutoencoderKLQwenImage21"
                && geometry.in_channels == vae_config.z_dim
                && geometry.out_channels == vae_config.z_dim
                && vae_config.scale_factor_spatial > 0
                && vae_config.latents_mean.len() == vae_config.z_dim
                && vae_config.latents_std.len() == vae_config.z_dim
                && vae_config.latents_mean.iter().all(|x| x.is_finite())
                && vae_config
                    .latents_std
                    .iter()
                    .all(|x| x.is_finite() && *x > 0.0),
            "invalid Qwen Image latent geometry"
        );
        let vae = WeightArchive::open_named(&vae, DIFFUSION_WEIGHTS)?;
        let text_encoder = WeightArchive::open(&text)?;
        let embedding = text_encoder.tensor("model.language_model.embed_tokens.weight")?;
        ensure!(
            embedding.shape.len() == 2
                && embedding.shape[1] == geometry.context_in_dim
                && embedding.dtype == Dtype::Bf16,
            "Qwen Image text width or dtype mismatch"
        );
        Ok(Self {
            geometry,
            vae_config,
            schedule,
            transformer,
            text_encoder,
            vae,
        })
    }
}
