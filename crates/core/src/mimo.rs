//! Indexed EXL3 layout for MiMo V2 text and its original draft heads.
pub mod vision;

use crate::{
    exl3::LinearSpec,
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs::File, path::Path};

pub const TRUNK: &str = "model.layers.";
pub const DRAFT: &str = "model.mtp.layers.";

#[derive(Deserialize)]
struct Quant {
    quant_method: String,
}

#[derive(Deserialize)]
struct Config {
    architectures: Vec<String>,
    model_type: String,
    quantization_config: Quant,
    hidden_size: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    num_hidden_layers: usize,
    num_nextn_predict_layers: usize,
    intermediate_size: usize,
    moe_intermediate_size: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    n_shared_experts: Option<usize>,
    n_group: Option<usize>,
    topk_group: Option<usize>,
    scoring_func: Option<String>,
    topk_method: Option<String>,
    norm_topk_prob: Option<bool>,
    routed_scaling_factor: Option<f32>,
    hidden_act: Option<String>,
    layernorm_epsilon: Option<f32>,
    rms_norm_eps: Option<f32>,
    moe_layer_freq: Vec<u8>,
    hybrid_layer_pattern: Vec<u8>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    v_head_dim: usize,
    swa_num_attention_heads: usize,
    swa_num_key_value_heads: usize,
    swa_head_dim: usize,
    swa_v_head_dim: usize,
    rope_theta: f64,
    swa_rope_theta: f64,
    partial_rotary_factor: f64,
    sliding_window: usize,
    add_full_attention_sink_bias: bool,
    add_swa_attention_sink_bias: bool,
    attention_value_scale: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Layer {
    pub window: Option<usize>,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub qk_width: usize,
    pub value_width: usize,
    pub stored_v_columns: usize,
    pub rotary_columns: usize,
    pub rope_theta: f64,
    pub attention_sink: bool,
    pub experts: usize,
    pub intermediate_size: usize,
    pub routed_scale_multiplier: f32,
    bytes: u64,
}

#[derive(Serialize)]
pub struct Layout {
    pub hidden_size: usize,
    pub context: usize,
    pub vocab_size: usize,
    pub experts_per_token: usize,
    pub routed_scale: f32,
    pub rms_norm_eps: f32,
    value_scale: f32,
    pub text: Vec<Layer>,
    pub draft: Vec<Layer>,
    packed_lm_head: LinearSpec,
    q8_global_bytes_per_token: usize,
    q8_local_bytes_per_request: usize,
    q8_draft_bytes_per_request: usize,
    indexed_bytes: u64,
    shards: usize,
}

pub struct Checkpoint {
    pub layout: Layout,
    pub weights: WeightArchive,
}

pub fn inspect(dir: &Path) -> Result<Layout> {
    Ok(open_checkpoint(dir)?.layout)
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        open_checkpoint(dir)
    }
}

impl Layout {
    /// The saved MiMo recipe uses just the first MOPD head.
    pub fn first_draft_bytes(&self, state_slots: usize) -> Result<u64> {
        let layer = self.draft.first().context("MiMo pack has no MOPD head")?;
        let window = layer.window.context("MiMo MOPD head has no local window")?;
        let channels = layer.kv_heads * (layer.qk_width + layer.value_width);
        let cache = window * (channels + channels / 16) + 2 * self.hidden_size;
        layer
            .bytes
            .checked_add(
                (cache as u64)
                    .checked_mul(state_slots as u64)
                    .context("MiMo draft state size overflow")?,
            )
            .context("MiMo draft residency overflow")
    }

    /// Trunk tensor payload and the cache allocated by each text layer.
    /// Add edge weights and shared workspaces separately when placing ranks.
    pub fn trunk_bytes(&self, pool_tokens: usize, state_slots: usize) -> Result<Vec<u64>> {
        let page = crate::ampweave::PAGE;
        ensure!(
            (page..=i32::MAX as usize).contains(&pool_tokens)
                && pool_tokens.is_multiple_of(page)
                && (1..=64).contains(&state_slots),
            "invalid MiMo storage geometry"
        );
        self.text
            .iter()
            .map(|layer| {
                let count = layer.kv_heads as u64 * (layer.qk_width + layer.value_width) as u64;
                let positions = layer
                    .window
                    .map_or(pool_tokens, |window| window * state_slots)
                    as u64;
                layer
                    .bytes
                    .checked_add(positions * (count + count / 16))
                    .context("MiMo layer residency overflow")
            })
            .collect()
    }
}

fn open_checkpoint(dir: &Path) -> Result<Checkpoint> {
    let c: Config = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
    let eps = c.layernorm_epsilon.or(c.rms_norm_eps).unwrap_or(1e-6);
    let routed_scale = c.routed_scaling_factor.unwrap_or(1.);
    ensure!(
        c.architectures == ["MiMoV2ForCausalLM"]
            && c.model_type == "mimo_v2"
            && c.quantization_config.quant_method == "exl3"
            && (128..=16384).contains(&c.hidden_size)
            && (256..=262144).contains(&c.vocab_size)
            && c.max_position_embeddings > 0
            && (1..=128).contains(&c.num_hidden_layers)
            && c.num_nextn_predict_layers <= 16
            && c.hybrid_layer_pattern.len() == c.num_hidden_layers
            && c.moe_layer_freq.len() == c.num_hidden_layers
            && c.hybrid_layer_pattern
                .iter()
                .chain(&c.moe_layer_freq)
                .all(|p| *p <= 1)
            && (1..=512).contains(&c.n_routed_experts)
            && (1..=c.n_routed_experts).contains(&c.num_experts_per_tok)
            && c.n_shared_experts.unwrap_or(0) == 0
            && c.n_group.unwrap_or(1) == 1
            && c.topk_group.unwrap_or(1) == 1
            && c.scoring_func.as_deref().unwrap_or("sigmoid") == "sigmoid"
            && c.topk_method.as_deref().unwrap_or("noaux_tc") == "noaux_tc"
            && c.norm_topk_prob.unwrap_or(true)
            && c.hidden_act.as_deref().unwrap_or("silu") == "silu"
            && routed_scale.is_finite()
            && routed_scale > 0.
            && eps.is_finite()
            && eps > 0.
            && (128..=65536).contains(&c.intermediate_size)
            && (128..=16384).contains(&c.moe_intermediate_size)
            && (1..=4096).contains(&c.sliding_window)
            && c.partial_rotary_factor.is_finite()
            && (0.0..=1.0).contains(&c.partial_rotary_factor)
            && c.attention_value_scale.is_finite()
            && c.attention_value_scale > 0.,
        "unsupported MiMo V2 EXL3 checkpoint geometry"
    );
    let w = WeightArchive::open_with_indexed_draft(dir, DRAFT)?;
    floating(
        &w,
        "model.embed_tokens.weight",
        &[c.vocab_size, c.hidden_size],
    )?;
    floating(&w, "model.norm.weight", &[c.hidden_size])?;
    let packed_lm_head = LinearSpec::inspect(&w, "lm_head", c.hidden_size, c.vocab_size)?;
    let text = (0..c.num_hidden_layers)
        .map(|i| inspect_layer(&w, &c, i, false).with_context(|| format!("MiMo text layer {i}")))
        .collect::<Result<Vec<_>>>()?;
    let draft = (0..c.num_nextn_predict_layers)
        .map(|i| inspect_layer(&w, &c, i, true).with_context(|| format!("MiMo draft head {i}")))
        .collect::<Result<Vec<_>>>()?;
    let cache_bytes = |layer: &Layer| {
        let values = layer.kv_heads * (layer.qk_width + layer.value_width);
        values + values / 16
    };
    let q8_global_bytes_per_token = text
        .iter()
        .filter(|layer| layer.window.is_none())
        .map(cache_bytes)
        .sum();
    let local_bytes = |layer: &Layer| cache_bytes(layer) * layer.window.unwrap_or(0);
    let q8_local_bytes_per_request = text.iter().map(local_bytes).sum();
    let q8_draft_bytes_per_request = draft.iter().map(local_bytes).sum();
    let layout = Layout {
        hidden_size: c.hidden_size,
        context: c.max_position_embeddings,
        vocab_size: c.vocab_size,
        experts_per_token: c.num_experts_per_tok,
        routed_scale,
        rms_norm_eps: eps,
        value_scale: c.attention_value_scale,
        text,
        draft,
        packed_lm_head,
        q8_global_bytes_per_token,
        q8_local_bytes_per_request,
        q8_draft_bytes_per_request,
        indexed_bytes: w.tensors.values().map(|t| t.byte_len()).sum(),
        shards: w.files.len(),
    };
    Ok(Checkpoint { layout, weights: w })
}

fn floating(w: &WeightArchive, name: &str, shape: &[usize]) -> Result<()> {
    let tensor = w.tensor(name)?;
    ensure!(
        tensor.shape == shape && matches!(tensor.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32),
        "invalid MiMo floating tensor: {name}"
    );
    Ok(())
}

fn inspect_layer(w: &WeightArchive, c: &Config, i: usize, draft: bool) -> Result<Layer> {
    let sliding = draft || c.hybrid_layer_pattern[i] == 1;
    let (query_heads, kv_heads, qk, value, rope_theta, attention_sink) = if sliding {
        (
            c.swa_num_attention_heads,
            c.swa_num_key_value_heads,
            c.swa_head_dim,
            c.swa_v_head_dim,
            c.swa_rope_theta,
            c.add_swa_attention_sink_bias,
        )
    } else {
        (
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.v_head_dim,
            c.rope_theta,
            c.add_full_attention_sink_bias,
        )
    };
    ensure!(
        (1..=128).contains(&query_heads)
            && (1..=query_heads).contains(&kv_heads)
            && query_heads.is_multiple_of(kv_heads)
            && (32..=512).contains(&qk)
            && (32..=qk).contains(&value)
            && qk.is_multiple_of(32)
            && value.is_multiple_of(32)
            && rope_theta.is_finite()
            && rope_theta > 0.,
        "invalid MiMo attention dimensions"
    );
    let prefix = format!("{}{i}", if draft { DRAFT } else { TRUNK });
    let width = c.hidden_size;
    let linear = |name: &str, input, output| {
        LinearSpec::inspect(w, &format!("{prefix}.{name}"), input, output)
    };
    let norm = |name| floating(w, &format!("{prefix}.{name}.weight"), &[width]);
    norm("input_layernorm")?;
    norm(if draft {
        "pre_mlp_layernorm"
    } else {
        "post_attention_layernorm"
    })?;
    if draft {
        for name in ["enorm", "hnorm", "final_layernorm"] {
            norm(name)?;
        }
        linear("eh_proj", 2 * width, width)?;
    }
    linear("self_attn.q_proj", width, query_heads * qk)?;
    linear("self_attn.k_proj", width, kv_heads * qk)?;
    let stored_v_columns = w
        .tensor(&format!("{prefix}.self_attn.v_proj.svh"))?
        .shape
        .first()
        .copied()
        .context("missing MiMo value dimension")?;
    ensure!(
        stored_v_columns == kv_heads * value || stored_v_columns == kv_heads * qk,
        "unexpected MiMo value padding"
    );
    linear("self_attn.v_proj", width, stored_v_columns)?;
    linear("self_attn.o_proj", query_heads * value, width)?;
    if attention_sink {
        floating(
            w,
            &format!("{prefix}.self_attn.attention_sink_bias"),
            &[query_heads],
        )?;
    }
    let experts = if !draft && c.moe_layer_freq[i] == 1 {
        c.n_routed_experts
    } else {
        0
    };
    if experts > 0 {
        floating(w, &format!("{prefix}.mlp.gate.weight"), &[experts, width])?;
        floating(
            w,
            &format!("{prefix}.mlp.gate.e_score_correction_bias"),
            &[experts],
        )?;
    }
    let inner = if experts != 0 {
        c.moe_intermediate_size
    } else {
        c.intermediate_size
    };
    for expert in 0..experts.max(1) {
        let mlp = if experts > 0 {
            format!("mlp.experts.{expert}")
        } else {
            "mlp".to_owned()
        };
        linear(&format!("{mlp}.gate_proj"), width, inner)?;
        linear(&format!("{mlp}.up_proj"), width, inner)?;
        linear(&format!("{mlp}.down_proj"), inner, width)?;
    }
    let range = format!("{prefix}.");
    let bytes = w
        .tensors
        .range(range.clone()..)
        .take_while(|(key, _)| key.starts_with(&range))
        .map(|(_, t)| t.byte_len())
        .sum();
    Ok(Layer {
        window: sliding.then_some(c.sliding_window),
        query_heads,
        kv_heads,
        qk_width: qk,
        value_width: value,
        stored_v_columns,
        rotary_columns: (qk as f64 * c.partial_rotary_factor) as usize & !1,
        rope_theta,
        attention_sink,
        experts,
        intermediate_size: inner,
        // The last block's EXL3 up projections include the original
        // 1/128 scale to prevent FP16 overflow. Restore it in the mix.
        routed_scale_multiplier: if experts != 0 && c.num_hidden_layers == 48 && i == 47 {
            128.
        } else {
            1.
        },
        bytes,
    })
}
