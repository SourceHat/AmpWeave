//! Text-side layout shared by the dense Qwen hybrid and SenseNova Loop packs.
mod execution;
pub mod vision;

pub use execution::{Execution, LoopSettings, Mhc};

use crate::{
    exl3::LinearSpec,
    model::{Dtype, SnapshotSeal, WeightArchive},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read,
    path::Path,
};

pub const TEXT: &str = "model.language_model";

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct TextConfig {
    pub model_type: String,
    pub layer_types: Vec<LayerKind>,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    #[serde(default)]
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub eos_token_id: u32,
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_parameters: Rope,
    pub(crate) hidden_act: String,
    pub(crate) attention_bias: bool,
    #[serde(default)]
    pub(crate) attn_output_gate: bool,
    #[serde(default)]
    pub(crate) use_sliding_window: bool,
    #[serde(default)]
    pub(crate) num_experts: Option<usize>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Rope {
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub rope_type: String,
    #[serde(default)]
    pub factor: Option<f64>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub attention_factor: Option<f64>,
    #[serde(default)]
    pub beta_fast: Option<f64>,
    #[serde(default)]
    pub beta_slow: Option<f64>,
    #[serde(default)]
    pub truncate: Option<bool>,
    #[serde(default)]
    pub mrope_section: Option<[usize; 3]>,
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
}

#[derive(Deserialize)]
struct Config {
    architectures: Vec<String>,
    model_type: String,
    text_config: TextConfig,
    quantization_config: Quantization,
    loop_settings: Option<LoopSettings>,
    mhc: Option<Mhc>,
}

#[derive(Deserialize)]
struct Quantization {
    quant_method: String,
}

impl TextConfig {
    pub fn q_width(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn linear_v_width(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn conv_width(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim + self.linear_v_width()
    }

    pub fn q8_bytes_per_attention_visit(&self) -> usize {
        2 * self.kv_width() * 34 / 32
    }

    pub fn recurrent_bytes_per_visit(&self) -> usize {
        4 * self.linear_num_value_heads * self.linear_key_head_dim * self.linear_value_head_dim
            + 2 * self.conv_width() * (self.linear_conv_kernel_dim - 1)
    }

    pub(crate) fn validate(&self, architecture: Architecture) -> Result<()> {
        ensure!(
            self.model_type == "qwen3_5_text"
                && self.hidden_act == "silu"
                && !self.attention_bias
                && self.attn_output_gate
                && !self.use_sliding_window
                && self.num_experts.unwrap_or(0) == 0,
            "expected the dense Qwen hybrid decoder with gated attention"
        );
        self.validate_geometry(architecture)
    }

    pub(crate) fn validate_geometry(&self, architecture: Architecture) -> Result<()> {
        ensure!(
            (1..=128).contains(&self.num_hidden_layers)
                && self.num_hidden_layers == self.layer_types.len()
                && self.layer_types.contains(&LayerKind::FullAttention)
                && self.layer_types.contains(&LayerKind::LinearAttention)
                && (128..=16384).contains(&self.hidden_size)
                && (128..=65536).contains(&self.intermediate_size)
                && (128..=262144).contains(&self.vocab_size)
                && (1..=1048576).contains(&self.max_position_embeddings)
                && (self.eos_token_id as usize) < self.vocab_size
                && (1..=128).contains(&self.num_attention_heads)
                && self.num_key_value_heads > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
                && matches!(self.head_dim, 128 | 256)
                && (1..=128).contains(&self.linear_num_value_heads)
                && self.linear_num_key_heads > 0
                && self
                    .linear_num_value_heads
                    .is_multiple_of(self.linear_num_key_heads)
                && matches!(self.linear_key_head_dim, 64 | 128)
                && matches!(self.linear_value_head_dim, 64 | 128)
                && (2..=8).contains(&self.linear_conv_kernel_dim)
                && self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.0,
            "invalid Qwen hybrid geometry"
        );
        let rope = &self.rope_parameters;
        let rotary = rope.partial_rotary_factor * self.head_dim as f64;
        ensure!(
            rope.rope_theta.is_finite()
                && rope.rope_theta > 0.0
                && rotary >= 2.0
                && rotary <= self.head_dim as f64
                && rotary % 2.0 == 0.0,
            "unsupported Qwen hybrid text RoPE"
        );
        match rope.rope_type.as_str() {
            "default" => (),
            "yarn" if architecture == Architecture::SenseNova => {
                rope.yarn_frequencies(self.head_dim, self.max_position_embeddings)?;
            }
            _ => anyhow::bail!("unsupported Qwen hybrid text RoPE"),
        }
        Ok(())
    }
}

impl Rope {
    pub fn mrope_axes(&self, head_dim: usize) -> Result<Vec<u8>> {
        let [t, h, w] = self
            .mrope_section
            .ok_or_else(|| anyhow::anyhow!("missing mRoPE sections"))?;
        let width = (self.partial_rotary_factor * head_dim as f64) as usize / 2;
        ensure!(
            self.mrope_interleaved == Some(true)
                && width <= head_dim / 2
                && [t, h, w].iter().all(|s| (1..=width).contains(s))
                && t + h + w == width
                && h <= (width + 1) / 3
                && w <= width / 3,
            "unsupported interleaved mRoPE sections"
        );
        let mut axes = vec![0; width];
        for axis in [1, 2] {
            let count = if axis == 1 { h } else { w };
            for i in 0..count {
                axes[axis + 3 * i] = axis as u8;
            }
        }
        Ok(axes)
    }

    /// Text positions are identical on all mRoPE axes. Use the checkpoint's
    /// original YaRN training window independently of the requested serving cap.
    pub fn yarn_frequencies(
        &self,
        head_dim: usize,
        max_position_embeddings: usize,
    ) -> Result<(Vec<f32>, f32)> {
        let dim = self.partial_rotary_factor * head_dim as f64;
        let original = self
            .original_max_position_embeddings
            .unwrap_or(max_position_embeddings);
        let factor = if self.original_max_position_embeddings.is_some() {
            max_position_embeddings as f64 / original as f64
        } else {
            self.factor.unwrap_or(1.0)
        };
        let (fast, slow) = (
            self.beta_fast.unwrap_or(32.0),
            self.beta_slow.unwrap_or(1.0),
        );
        let attention = self.attention_factor.unwrap_or(1.0 + 0.1 * factor.ln());
        ensure!(
            self.rope_type == "yarn"
                && (2.0..=head_dim as f64).contains(&dim)
                && dim % 2.0 == 0.0
                && (1..=max_position_embeddings).contains(&original)
                && self.rope_theta.is_finite()
                && self.rope_theta > 1.0
                && factor.is_finite()
                && factor >= 1.0
                && fast.is_finite()
                && fast > slow
                && slow > 0.0
                && (f32::MIN_POSITIVE as f64..=f32::MAX as f64).contains(&attention),
            "invalid YaRN geometry"
        );
        let crossover = |beta: f64| {
            dim * (original as f64 / (std::f64::consts::TAU * beta)).ln()
                / (2.0 * self.rope_theta.ln())
        };
        let (mut lo, mut hi) = (crossover(fast), crossover(slow));
        if self.truncate.unwrap_or(true) {
            lo = lo.floor();
            hi = hi.ceil();
        }
        lo = lo.clamp(0.0, dim - 1.0);
        hi = hi.clamp(lo, dim - 1.0);
        let width = if hi == lo { 0.001 } else { hi - lo };
        let table = (0..(dim as usize / 2))
            .map(|i| {
                let ramp = ((i as f64 - lo) / width).clamp(0.0, 1.0);
                let freq = self.rope_theta.powf(-2.0 * i as f64 / dim);
                (freq * (1.0 - ramp + ramp / factor)) as f32
            })
            .collect();
        Ok((table, attention as f32))
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Architecture {
    Qwen,
    SenseNova,
}

impl Architecture {
    pub fn layout(self) -> &'static str {
        match self {
            Self::Qwen => "qwen_hybrid_exl3_text",
            Self::SenseNova => "sensenova_loop_exl3_text",
        }
    }
}

pub struct TextPack {
    pub architecture: Architecture,
    pub config: TextConfig,
    pub execution: Execution,
    pub weights: WeightArchive,
    pub projections: BTreeMap<String, LinearSpec>,
    pub float_members: BTreeSet<String>,
    pub text_weight_bytes: u64,
    pub packed_embedding: bool,
    deferred: Option<BTreeMap<String, String>>,
}

pub struct MtpLayout {
    pub projections: BTreeMap<String, LinearSpec>,
    pub float_members: BTreeSet<String>,
    pub weight_bytes: u64,
}

fn require_sealed(weights: &WeightArchive, seal: &SnapshotSeal) -> Result<()> {
    for member in weights.files.iter().map(String::as_str).chain([
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ]) {
        ensure!(
            seal.sha256.contains_key(member),
            "unsealed Qwen snapshot member: {member}"
        );
    }
    Ok(())
}

impl TextPack {
    pub fn inspect_mtp(&self) -> Result<MtpLayout> {
        let cfg = &self.config;
        ensure!(
            cfg.mtp_num_hidden_layers == 1 && !cfg.mtp_use_dedicated_embeddings,
            "expected one Qwen MTP layer sharing target embeddings"
        );
        let (h, i, q, kv) = (
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.q_width(),
            cfg.kv_width(),
        );
        let mut projections = BTreeMap::new();
        let mut weight_bytes = 0;
        for (name, input, output) in [
            ("mtp.fc", 2 * h, h),
            ("mtp.layers.0.self_attn.q_proj", h, 2 * q),
            ("mtp.layers.0.self_attn.k_proj", h, kv),
            ("mtp.layers.0.self_attn.v_proj", h, kv),
            ("mtp.layers.0.self_attn.o_proj", q, h),
            ("mtp.layers.0.mlp.gate_proj", h, i),
            ("mtp.layers.0.mlp.up_proj", h, i),
            ("mtp.layers.0.mlp.down_proj", i, h),
        ] {
            let spec = LinearSpec::inspect(&self.weights, name, input, output)?;
            for suffix in ["trellis", "suh", "svh", "mul1", "mcg"] {
                if let Some(tensor) = self.weights.tensors.get(&format!("{name}.{suffix}")) {
                    weight_bytes += tensor.byte_len();
                }
            }
            projections.insert(name.to_owned(), spec);
        }
        let mut float_members = BTreeSet::new();
        for (name, size) in [
            ("mtp.pre_fc_norm_embedding.weight", h),
            ("mtp.pre_fc_norm_hidden.weight", h),
            ("mtp.norm.weight", h),
            ("mtp.layers.0.input_layernorm.weight", h),
            ("mtp.layers.0.post_attention_layernorm.weight", h),
            ("mtp.layers.0.self_attn.q_norm.weight", cfg.head_dim),
            ("mtp.layers.0.self_attn.k_norm.weight", cfg.head_dim),
        ] {
            let tensor = self.weights.tensor(name)?;
            ensure!(
                matches!(tensor.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
                    && tensor.shape == [size],
                "invalid Qwen MTP tensor {name}"
            );
            weight_bytes += tensor.byte_len();
            float_members.insert(name.to_owned());
        }
        Ok(MtpLayout {
            projections,
            float_members,
            weight_bytes,
        })
    }

    pub fn prepare_streaming(dir: &Path, seal: &SnapshotSeal) -> Result<Self> {
        seal.verify_metadata(dir)?;
        let mut pack = Self::open(dir, None)?;
        require_sealed(&pack.weights, seal)?;
        ensure!(
            pack.architecture == Architecture::Qwen,
            "streaming load currently supports Qwen text"
        );
        let digests: BTreeMap<_, _> = seal
            .sha256
            .iter()
            .filter(|(name, _)| name.ends_with(".safetensors"))
            .map(|(name, digest)| (name.clone(), digest.clone()))
            .collect();
        ensure!(
            pack.weights
                .files
                .iter()
                .filter(|name| name.ends_with(".safetensors"))
                .eq(digests.keys()),
            "sealed Qwen weight shards differ from the index"
        );
        pack.deferred = Some(digests);
        Ok(pack)
    }

    pub fn is_streaming(&self) -> bool {
        self.deferred.is_some()
    }

    pub fn stream_weights(
        &self,
        load: impl FnMut(&str, &crate::model::Tensor, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        let seal = self
            .deferred
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no deferred Qwen weight seal"))?;
        self.weights.stream_verified(seal, load)
    }

    pub fn open(dir: &Path, seal: Option<&SnapshotSeal>) -> Result<Self> {
        let weights = WeightArchive::open(dir)?;
        if let Some(seal) = seal {
            require_sealed(&weights, seal)?;
            seal.verify(dir)?;
        }
        let cfg: Config = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        ensure!(
            cfg.quantization_config.quant_method == "exl3",
            "expected hybrid EXL3"
        );
        let architecture = match cfg.model_type.as_str() {
            "qwen3_5" if cfg.architectures == ["Qwen3_5ForConditionalGeneration"] => {
                Architecture::Qwen
            }
            "sensenova_loop" if cfg.architectures == ["SenseNovaLoopForConditionalGeneration"] => {
                Architecture::SenseNova
            }
            _ => anyhow::bail!("not a supported hybrid EXL3 text pack"),
        };
        let config = cfg.text_config;
        config.validate(architecture)?;
        let execution = match architecture {
            Architecture::Qwen => {
                ensure!(
                    cfg.loop_settings.is_none() && cfg.mhc.is_none(),
                    "unexpected Qwen loop"
                );
                Execution::linear(&config.layer_types)
            }
            Architecture::SenseNova => {
                let settings = cfg
                    .loop_settings
                    .ok_or_else(|| anyhow::anyhow!("missing SenseNova loop"))?;
                ensure!(
                    !config.tie_word_embeddings,
                    "SenseNova requires its untied BF16 head"
                );
                Execution::looped(&config.layer_types, &settings, cfg.mhc)?
            }
        };
        let mut projections = BTreeMap::new();
        let mut text_weight_bytes = 0;
        {
            let mut record = |name: String, input, output| -> Result<()> {
                let spec = LinearSpec::inspect(&weights, &name, input, output)?;
                for suffix in ["trellis", "suh", "svh", "mul1", "mcg"] {
                    if let Some(tensor) = weights.tensors.get(&format!("{name}.{suffix}")) {
                        text_weight_bytes += tensor.byte_len();
                    }
                }
                projections.insert(name, spec);
                Ok(())
            };
            if architecture == Architecture::Qwen && !config.tie_word_embeddings {
                record("lm_head".into(), config.hidden_size, config.vocab_size)?;
            }
            for (index, layer) in config.layer_types.iter().enumerate() {
                let prefix = format!("{TEXT}.layers.{index}");
                let (h, i) = (config.hidden_size, config.intermediate_size);
                for (name, from, to) in [
                    ("mlp.gate_proj", h, i),
                    ("mlp.up_proj", h, i),
                    ("mlp.down_proj", i, h),
                ] {
                    record(format!("{prefix}.{name}"), from, to)?;
                }
                let q = config.q_width();
                let kv = config.kv_width();
                let v = config.linear_v_width();
                let linears: &[(&str, usize, usize)] = match layer {
                    LayerKind::FullAttention => &[
                        ("self_attn.q_proj", h, 2 * q),
                        ("self_attn.k_proj", h, kv),
                        ("self_attn.v_proj", h, kv),
                        ("self_attn.o_proj", q, h),
                    ],
                    LayerKind::LinearAttention => &[
                        ("linear_attn.in_proj_qkv", h, config.conv_width()),
                        ("linear_attn.in_proj_z", h, v),
                        ("linear_attn.out_proj", v, h),
                    ],
                };
                for (name, from, to) in linears {
                    record(format!("{prefix}.{name}"), *from, *to)?;
                }
            }
        }
        let h = config.hidden_size;
        let e_prefix = format!("{TEXT}.embed_tokens");
        let packed_embedding = weights
            .tensors
            .contains_key(&format!("{e_prefix}.q8_weight"))
            || weights
                .tensors
                .contains_key(&format!("{e_prefix}.q8_scale"));
        if packed_embedding {
            ensure!(
                architecture == Architecture::SenseNova
                    && !weights.tensors.contains_key(&format!("{e_prefix}.weight")),
                "unexpected packed embedding"
            );
            for (suffix, dtype, shape) in [
                ("q8_weight", Dtype::I8, vec![config.vocab_size, h]),
                ("q8_scale", Dtype::F16, vec![config.vocab_size]),
            ] {
                let name = format!("{e_prefix}.{suffix}");
                weights.require(&name, dtype, &shape)?;
                text_weight_bytes += weights.tensor(&name)?.byte_len();
            }
        }
        let mut float_members = BTreeSet::new();
        let mut float = |name: &str, shape: &[usize]| -> Result<()> {
            let tensor = weights.tensor(name)?;
            ensure!(
                matches!(tensor.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
                    && tensor.shape == shape,
                "invalid Qwen hybrid tensor {name}"
            );
            text_weight_bytes += tensor.byte_len();
            float_members.insert(name.to_owned());
            Ok(())
        };
        if !packed_embedding {
            float(&format!("{e_prefix}.weight"), &[config.vocab_size, h])?;
        }
        if architecture == Architecture::SenseNova {
            weights.require("lm_head.weight", Dtype::Bf16, &[config.vocab_size, h])?;
            float("lm_head.weight", &[config.vocab_size, h])?;
        }
        float(&format!("{TEXT}.norm.weight"), &[h])?;
        for (index, layer) in config.layer_types.iter().enumerate() {
            let prefix = format!("{TEXT}.layers.{index}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                float(&format!("{prefix}.{name}.weight"), &[h])?;
            }
            if let Some(mhc) = execution.mhc().filter(|m| m.contains(index)) {
                let width = mhc.coefficients();
                for branch in ["mhc_attn", "mhc_ffn"] {
                    for (name, shape) in [
                        ("weight", vec![width, mhc.streams * h]),
                        ("bias", vec![width]),
                    ] {
                        let name = format!("{prefix}.{branch}.{name}");
                        weights.require(&name, Dtype::F32, &shape)?;
                        float(&name, &shape)?;
                    }
                }
            }
            match layer {
                LayerKind::FullAttention => {
                    for name in ["q_norm", "k_norm"] {
                        float(
                            &format!("{prefix}.self_attn.{name}.weight"),
                            &[config.head_dim],
                        )?;
                    }
                }
                LayerKind::LinearAttention => {
                    let prefix = format!("{prefix}.linear_attn");
                    let v_heads = config.linear_num_value_heads;
                    for name in ["in_proj_a", "in_proj_b"] {
                        float(&format!("{prefix}.{name}.weight"), &[v_heads, h])?;
                    }
                    for name in ["A_log", "dt_bias"] {
                        float(&format!("{prefix}.{name}"), &[v_heads])?;
                    }
                    float(
                        &format!("{prefix}.norm.weight"),
                        &[config.linear_value_head_dim],
                    )?;
                    float(
                        &format!("{prefix}.conv1d.weight"),
                        &[config.conv_width(), 1, config.linear_conv_kernel_dim],
                    )?;
                }
            }
        }
        Ok(Self {
            architecture,
            config,
            execution,
            weights,
            projections,
            float_members,
            text_weight_bytes,
            packed_embedding,
            deferred: None,
        })
    }
}
