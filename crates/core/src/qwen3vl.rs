use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{fs::File, path::Path};

mod vision;
pub use vision::{VisionLayout, VisionPlan};

#[derive(Deserialize)]
struct Config {
    model_type: String,
    text_config: Text,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    rope_scaling: Rope,
    hidden_act: String,
    attention_bias: bool,
}

#[derive(Deserialize)]
struct Rope {
    rope_type: String,
    mrope_interleaved: bool,
    mrope_section: [usize; 3],
}

pub struct TextLayout {
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub context: usize,
    pub norm_epsilon: f32,
    pub rope_theta: f32,
    pub rotary_sections: [usize; 3],
}

impl TextLayout {
    pub const HEAD: usize = 128;
    pub const PREFIX: &str = "model.language_model";

    /// MiniMax H3 keeps the first 50 Qwen3-VL-32B blocks and omits the head.
    pub fn minimax_h3() -> Self {
        Self {
            hidden: 5120,
            intermediate: 25600,
            vocab: 151936,
            layers: 50,
            heads: 64,
            kv_heads: 8,
            context: 262144,
            norm_epsilon: 1e-6,
            rope_theta: 5_000_000.,
            rotary_sections: [24, 20, 20],
        }
    }

    pub fn open(model: &Path) -> Result<Self> {
        let c: Config = serde_json::from_reader(File::open(model.join("config.json"))?)?;
        let cfg = c.text_config;
        let sections = cfg.rope_scaling.mrope_section;
        ensure!(
            c.model_type == "qwen3_vl"
                && (128..=16384).contains(&cfg.hidden_size)
                && (128..=65536).contains(&cfg.intermediate_size)
                && (128..=262144).contains(&cfg.vocab_size)
                && (1..=128).contains(&cfg.num_hidden_layers)
                && (1..=64).contains(&cfg.num_attention_heads)
                && cfg.num_key_value_heads > 0
                && cfg
                    .num_attention_heads
                    .is_multiple_of(cfg.num_key_value_heads)
                && cfg.head_dim == Self::HEAD
                && (1..=2097152).contains(&cfg.max_position_embeddings)
                && cfg.rms_norm_eps.is_finite()
                && cfg.rms_norm_eps > 0.
                && cfg.rope_theta.is_finite()
                && cfg.rope_theta > 1.
                && cfg.rope_scaling.rope_type == "default"
                && cfg.rope_scaling.mrope_interleaved
                && sections.iter().all(|&n| n <= Self::HEAD / 2)
                && sections.iter().sum::<usize>() == Self::HEAD / 2
                && sections[1..].iter().all(|&n| 3 * n <= Self::HEAD / 2 + 2)
                && !cfg.attention_bias
                && cfg.hidden_act == "silu",
            "unsupported Qwen3-VL text layout"
        );
        Ok(Self {
            hidden: cfg.hidden_size,
            intermediate: cfg.intermediate_size,
            vocab: cfg.vocab_size,
            layers: cfg.num_hidden_layers,
            heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
            context: cfg.max_position_embeddings,
            norm_epsilon: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            rotary_sections: sections,
        })
    }
}
