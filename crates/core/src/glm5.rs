//! Header inspection for the GLM5 Next EXL3 text, vision, and draft packs.

pub mod draft;
pub mod placement;
pub mod vision;

use crate::{
    exl3::{Codebook, LinearSpec},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs::File, path::Path};

pub const TEXT: &str = "model.language_model.layers.";
pub const DRAFT_REWIND: usize = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Attention {
    LinearAttention,
    DeepseekSparseAttention,
}

#[derive(Deserialize, Serialize)]
pub struct TextConfig {
    pub model_type: String,
    pub layer_types: Vec<Attention>,
    pub num_hidden_layers: usize,
    pub num_nextn_predict_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub index_topk: usize,
    pub index_head_dim: usize,
    pub index_n_heads: usize,
    pub index_kpool: usize,
    pub index_kpool_compress: bool,
    #[serde(default = "default_index_tail")]
    pub index_kpool_always_select_tail: bool,
    pub indexer_types: Vec<String>,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub n_group: Option<usize>,
    pub topk_group: Option<usize>,
    pub topk_method: String,
    pub norm_topk_prob: bool,
    pub scoring_func: String,
    pub routed_scaling_factor: f32,
    pub moe_intermediate_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub mhc: bool,
    pub intermediate_size: usize,
    pub first_k_dense_replace: usize,
    #[serde(default)]
    pub mlp_layer_types: Vec<String>,
    pub swiglu_limit: f32,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub linear_attn_config: LinearAttention,
}

fn default_index_tail() -> bool {
    true
}

#[derive(Deserialize, Serialize)]
pub struct LinearAttention {
    pub num_heads: usize,
    pub head_dim: usize,
    pub short_conv_kernel_size: usize,
    pub gate_lower_bound: Option<f32>,
}

#[derive(Deserialize)]
struct Config {
    architectures: Vec<String>,
    text_config: TextConfig,
    quantization_config: Quantization,
}

#[derive(Deserialize)]
struct Quantization {
    quant_method: String,
}

#[derive(Serialize)]
pub struct Layer {
    index: usize,
    attention: Attention,
    payload_bytes: u64,
    routed_experts: usize,
    packed_projections: BTreeMap<&'static str, usize>,
}

#[derive(Serialize)]
pub struct Layout {
    text: TextConfig,
    layers: Vec<Layer>,
    payload_bytes: u64,
    draft_payload_bytes: u64,
    separate_draft_file_bytes: Option<u64>,
    non_layer_payload_bytes: u64,
    shards: usize,
}

pub struct Checkpoint {
    pub text: TextConfig,
    pub weights: WeightArchive,
}

impl Checkpoint {
    /// Reads the configuration and indexed headers. It does not verify payload digests.
    pub fn open(dir: &Path) -> Result<Self> {
        let cfg: Config = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        ensure!(
            cfg.architectures == ["Glm5NextForConditionalGeneration"]
                && cfg.quantization_config.quant_method == "exl3"
                && cfg.text_config.model_type == "glm5_next_text",
            "expected a GLM5 Next EXL3 checkpoint"
        );
        let text = cfg.text_config;
        let linear = &text.linear_attn_config;
        ensure!(
            (1..=128).contains(&text.num_hidden_layers)
                && text.layer_types.len() == text.num_hidden_layers
                && (1..=16384).contains(&text.hidden_size)
                && (2..=262144).contains(&text.vocab_size)
                && (1..=65536).contains(&text.moe_intermediate_size)
                && (1..=1024).contains(&text.n_routed_experts)
                && (1..=text.n_routed_experts).contains(&text.num_experts_per_tok)
                && (1..=4).contains(&text.num_nextn_predict_layers)
                && text.max_position_embeddings > 0
                && text.index_topk > 0
                && text.kv_lora_rank > 0
                && text.q_lora_rank > 0
                && text.num_attention_heads > 0
                && text.hc_mult > 0
                && (1..=65_536).contains(&text.intermediate_size)
                && text.first_k_dense_replace <= text.num_hidden_layers
                && (text.mlp_layer_types.is_empty()
                    || (text.mlp_layer_types.len() == text.num_hidden_layers
                        && text
                            .mlp_layer_types
                            .iter()
                            .all(|s| matches!(s.as_str(), "dense" | "sparse"))))
                && text.swiglu_limit.is_finite()
                && text.swiglu_limit >= 0.
                && text.rms_norm_eps.is_finite()
                && text.rms_norm_eps > 0.
                && (1..=128).contains(&linear.num_heads)
                && matches!(linear.head_dim, 64 | 128)
                && (2..=8).contains(&linear.short_conv_kernel_size)
                && linear
                    .gate_lower_bound
                    .is_none_or(|g| g.is_finite() && g < 0.),
            "invalid GLM5 Next geometry"
        );
        let draft_prefix = format!("{TEXT}{}.", text.num_hidden_layers);
        let weights = WeightArchive::open_with_indexed_draft(dir, &draft_prefix)?;
        Ok(Self { text, weights })
    }
}

impl TextConfig {
    pub fn is_dense(&self, layer: usize) -> bool {
        layer < self.num_hidden_layers
            && self
                .mlp_layer_types
                .get(layer)
                .map_or(layer < self.first_k_dense_replace, |m| m == "dense")
    }
}

pub fn inspect(dir: &Path) -> Result<Layout> {
    let Checkpoint { text, weights } = Checkpoint::open(dir)?;
    let separate_draft_file_bytes = match std::fs::symlink_metadata(dir.join("mtp.safetensors")) {
        Ok(meta) => {
            ensure!(
                meta.is_file() && !meta.file_type().is_symlink(),
                "invalid separate GLM5 draft file"
            );
            Some(meta.len())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(err.into()),
    };
    let mut layers = Vec::with_capacity(text.num_hidden_layers);
    let mut draft_payload_bytes = 0;
    let mut non_layer_payload_bytes = 0;
    for (index, attention) in text.layer_types.iter().copied().enumerate() {
        layers.push(layer(&weights, &text, index, attention)?);
    }
    for (name, t) in &weights.tensors {
        if let Some(suffix) = name.strip_prefix(TEXT) {
            let index = suffix
                .split_once('.')
                .context("invalid GLM5 layer tensor name")?
                .0
                .parse::<usize>()
                .context("invalid GLM5 layer index")?;
            ensure!(
                index < text.num_hidden_layers + text.num_nextn_predict_layers,
                "unexpected GLM5 layer {index}"
            );
            if index >= text.num_hidden_layers {
                draft_payload_bytes += t.byte_len();
            }
        } else {
            non_layer_payload_bytes += t.byte_len();
        }
    }
    let payload_bytes = layers.iter().map(|l| l.payload_bytes).sum::<u64>()
        + draft_payload_bytes
        + non_layer_payload_bytes;
    Ok(Layout {
        text,
        layers,
        payload_bytes,
        draft_payload_bytes,
        separate_draft_file_bytes,
        non_layer_payload_bytes,
        shards: weights.files.len(),
    })
}

fn layer(
    weights: &WeightArchive,
    cfg: &TextConfig,
    index: usize,
    attention: Attention,
) -> Result<Layer> {
    let prefix = format!("{TEXT}{index}.");
    let expert_prefix = format!("{prefix}mlp.experts.");
    let mut expert_members = BTreeMap::<usize, u8>::new();
    let mut payload_bytes = 0;
    let mut packed_projections = BTreeMap::new();
    for (name, t) in weights
        .tensors
        .range(prefix.clone()..)
        .take_while(|(name, _)| name.starts_with(&prefix))
    {
        payload_bytes += t.byte_len();
        let Some(matrix) = name.strip_suffix(".trellis") else {
            continue;
        };
        let [i, o, _] = t.shape.as_slice() else {
            anyhow::bail!("invalid GLM5 trellis rank: {name}");
        };
        let (input, output) = (
            i.checked_mul(16).context("EXL3 input overflow")?,
            o.checked_mul(16).context("EXL3 output overflow")?,
        );
        let spec = LinearSpec::inspect(weights, matrix, input, output)?;
        let code = match spec.codebook {
            Codebook::Default => "default",
            Codebook::Mcg => "mcg",
            Codebook::Mul1 => "mul1",
        };
        *packed_projections.entry(code).or_insert(0) += 1;
        if let Some(exp) = matrix.strip_prefix(&expert_prefix) {
            let (n, part) = exp
                .split_once('.')
                .context("invalid GLM5 expert tensor name")?;
            let n: usize = n.parse()?;
            let (bit, k, v) = match part {
                "gate_proj" => (1, cfg.hidden_size, cfg.moe_intermediate_size),
                "up_proj" => (2, cfg.hidden_size, cfg.moe_intermediate_size),
                "down_proj" => (4, cfg.moe_intermediate_size, cfg.hidden_size),
                _ => anyhow::bail!("unsupported GLM5 expert projection {part}"),
            };
            ensure!(
                n < cfg.n_routed_experts && input == k && output == v,
                "invalid GLM5 expert geometry: {name}"
            );
            *expert_members.entry(n).or_default() |= bit;
        }
    }
    ensure!(payload_bytes > 0, "missing GLM5 layer {index}");
    ensure!(
        expert_members.is_empty()
            || (expert_members.len() == cfg.n_routed_experts
                && expert_members.values().all(|bits| *bits == 7)),
        "incomplete GLM5 routed expert bank at layer {index}"
    );
    Ok(Layer {
        index,
        attention,
        payload_bytes,
        routed_experts: expert_members.len(),
        packed_projections,
    })
}
