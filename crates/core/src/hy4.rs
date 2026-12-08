//! Weight and cache geometry for the published HY4 Flash packages.
use crate::{
    ampweave::PAGE,
    deepseek::WindowShape,
    glm5::placement::{self, Budget, Stage},
    model::{Dtype, WeightArchive},
    sha256_file,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{collections::BTreeMap, fs::File, path::Path};

pub mod engram;
pub mod experts;
pub mod index;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Attention {
    DeepseekSparseAttention,
    SlidingAttention,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mlp {
    Dense,
    Sparse,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Text {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub layer_types: Vec<Attention>,
    pub mlp_layer_types: Vec<Mlp>,
    pub num_attention_heads: usize,
    pub swa_num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub swa_qk_nope_head_dim: usize,
    pub swa_qk_rope_head_dim: usize,
    pub swa_v_head_dim: usize,
    pub sliding_window: usize,
    pub compressed_indexer_compress_ratio: usize,
    pub compressed_indexer_group_topk: usize,
    pub compressed_indexer_num_attention_heads: usize,
    pub compressed_indexer_head_dim: usize,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub rms_norm_eps: f32,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub routed_expert_hidden_size: usize,
    pub intermediate_size: usize,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_layer_head_vocab_sizes: BTreeMap<usize, Vec<Vec<u64>>>,
    pub engram_max_ngram_size: usize,
    pub engram_n_head_per_ngram: usize,
    pub engram_n_embed_per_ngram: usize,
    pub engram_pad_id: u32,
    pub engram_seed: u64,
    pub eos_token_id: u32,
    compressed_indexer_key_pooling: String,
    compressed_indexer_skip_fine_select: bool,
    moe_router_use_sigmoid: bool,
    moe_router_enable_expert_bias: bool,
    norm_topk_prob: bool,
    n_shared_experts: usize,
    n_group: usize,
    topk_group: usize,
    gated_mla: bool,
    learnable_sink: bool,
    enable_ihc: bool,
    sandwich_norm: bool,
    pub rope_parameters: BTreeMap<String, Rope>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Rope {
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub mrope_interleaved: bool,
    rope_type: String,
}

#[derive(Deserialize)]
struct Config {
    architectures: Vec<String>,
    model_type: String,
    text_config: Text,
}

#[derive(Deserialize)]
struct FixedReceipt {
    status: String,
    scope: String,
    source_revision: String,
    fixed_index_sha256: String,
    fixed_tensor_count: usize,
    fixed_source_shards: usize,
    fixed_payload_bytes: u64,
}

pub struct Checkpoint {
    pub text: Text,
    pub revision: String,
    pub weights: WeightArchive,
    pub experts: experts::Pack,
    pub engram: engram::Store,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct DraftConfig {
    model_type: String,
    architectures: Vec<String>,
    pub num_hidden_layers: usize,
    pub num_target_layers: usize,
    pub target_num_hidden_layers: usize,
    pub target_hidden_size: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub target_kv_layers: Vec<usize>,
    pub target_index_layer: Vec<usize>,
    pub hidden_size: usize,
    pub max_position_embeddings: usize,
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_parameters: Rope,
    pub target_index_topk: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub routed_expert_hidden_size: usize,
    pub router_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub hidden_correction_intermediate_size: usize,
    sample_from_anchor: bool,
    hidden_act: String,
    gated_mla: bool,
    gating_type: String,
    learnable_sink: bool,
    attn_post_proj_norm: bool,
    draft_mlp_type: String,
    num_shared_experts: usize,
    route_norm: bool,
    sandwich_norm: bool,
    mtp_fusion: String,
    enable_hidden_correction: bool,
    attentive_correction: bool,
    attentive_correction_source_layer: i32,
    attentive_correction_block_keys: bool,
    attentive_correction_block_mode: String,
    attentive_correction_block_kv_in: String,
}

#[derive(Deserialize)]
struct DraftReceipt {
    revision: String,
    sha256: String,
    file: [i64; 5],
}

pub struct Draft {
    pub config: DraftConfig,
    pub revision: String,
    pub weights: WeightArchive,
    pub bytes: u64,
}

pub(super) fn json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    serde_json::from_reader(file).with_context(|| format!("parse {}", path.display()))
}

fn sha(s: &str, size: usize) -> bool {
    s.len() == size
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl Text {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.layer_types.len() == self.num_hidden_layers
                && self.mlp_layer_types.len() == self.num_hidden_layers
                && (1..=128).contains(&self.num_hidden_layers)
                && (128..=16384).contains(&self.hidden_size)
                && (128..=262144).contains(&self.vocab_size)
                && (PAGE..=2097152).contains(&self.max_position_embeddings)
                && (self.eos_token_id as usize) < self.vocab_size
                && (self.engram_pad_id as usize) < self.vocab_size
                && (1..=8).contains(&self.hc_mult)
                && (1..=128).contains(&self.num_attention_heads)
                && (1..=128).contains(&self.swa_num_attention_heads)
                && (32..=1024).contains(&self.kv_lora_rank)
                && self.kv_lora_rank.is_multiple_of(32)
                && (128..=4096).contains(&self.q_lora_rank)
                && [
                    self.qk_nope_head_dim,
                    self.qk_rope_head_dim,
                    self.v_head_dim,
                    self.swa_qk_nope_head_dim,
                    self.swa_qk_rope_head_dim,
                    self.swa_v_head_dim
                ]
                .into_iter()
                .all(|n| (32..=512).contains(&n) && n.is_multiple_of(32))
                && self.qk_rope_head_dim == self.swa_qk_rope_head_dim
                && (64..=32768).contains(&self.sliding_window)
                && (1..=65536).contains(&self.intermediate_size)
                && (128..=8192).contains(&self.routed_expert_hidden_size)
                && (128..=8192).contains(&self.moe_intermediate_size)
                && (8..=1024).contains(&self.n_routed_experts)
                && (1..=32.min(self.n_routed_experts)).contains(&self.num_experts_per_tok),
            "unsupported HY4 text geometry"
        );
        ensure!(
            self.enable_ihc
                && self.gated_mla
                && self.learnable_sink
                && self.sandwich_norm
                && self.n_shared_experts == 1
                && self.n_group == 1
                && self.topk_group == 1
                && self.moe_router_use_sigmoid
                && self.moe_router_enable_expert_bias
                && self.norm_topk_prob
                && self.compressed_indexer_key_pooling == "gated"
                && self.compressed_indexer_skip_fine_select
                && matches!(self.compressed_indexer_compress_ratio, 2 | 4 | 8)
                && (1..=64).contains(&self.compressed_indexer_num_attention_heads)
                && (16..=256).contains(&self.compressed_indexer_head_dim)
                && (1..=2048).contains(&self.compressed_indexer_group_topk)
                && [
                    self.hc_eps,
                    self.hc_magnitude,
                    self.rms_norm_eps,
                    self.swiglu_limit,
                    self.routed_scaling_factor
                ]
                .iter()
                .all(|v| v.is_finite() && *v > 0.),
            "unsupported HY4 attention or expert policy"
        );
        ensure!(
            ["deepseek_sparse_attention", "sliding_attention"]
                .iter()
                .all(|k| {
                    self.rope_parameters.get(*k).is_some_and(|p| {
                        p.rope_type == "default"
                            && p.rope_theta > 0.
                            && p.rope_theta.is_finite()
                            && p.mrope_interleaved
                            && p.mrope_section
                                .iter()
                                .all(|&n| n <= self.qk_rope_head_dim / 2)
                            && p.mrope_section.iter().sum::<usize>() == self.qk_rope_head_dim / 2
                    })
                }),
            "unsupported HY4 rotary parameters"
        );
        ensure!(
            (2..=8).contains(&self.engram_max_ngram_size)
                && (1..=16).contains(&self.engram_n_head_per_ngram)
                && (1..=8192).contains(&self.engram_n_embed_per_ngram)
                && self
                    .engram_n_embed_per_ngram
                    .is_multiple_of(self.engram_n_head_per_ngram)
                && self.engram_layer_ids.len() == self.engram_layer_head_vocab_sizes.len()
                && !self.engram_layer_ids.is_empty()
                && self.engram_layer_ids.windows(2).all(|v| v[0] < v[1]),
            "invalid HY4 Engram geometry"
        );
        for &layer in &self.engram_layer_ids {
            ensure!(
                (1..=self.num_hidden_layers).contains(&layer),
                "HY4 Engram layer outside trunk"
            );
            let orders = self
                .engram_layer_head_vocab_sizes
                .get(&layer)
                .context("missing HY4 Engram hash sizes")?;
            ensure!(
                orders.len() == self.engram_max_ngram_size - 1
                    && orders.iter().all(|heads| {
                        heads.len() == self.engram_n_head_per_ngram
                            && heads.iter().all(|&n| (1..=u32::MAX as u64).contains(&n))
                    }),
                "invalid HY4 Engram hash sizes"
            );
        }
        Ok(())
    }

    pub fn head_shape(&self, attention: Attention) -> (usize, usize, usize, usize) {
        match attention {
            Attention::DeepseekSparseAttention => (
                self.num_attention_heads,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                self.v_head_dim,
            ),
            Attention::SlidingAttention => (
                self.swa_num_attention_heads,
                self.swa_qk_nope_head_dim,
                self.swa_qk_rope_head_dim,
                self.swa_v_head_dim,
            ),
        }
    }

    pub fn rope(&self, attention: Attention) -> Result<&Rope> {
        let key = match attention {
            Attention::SlidingAttention => "sliding_attention",
            Attention::DeepseekSparseAttention => "deepseek_sparse_attention",
        };
        self.rope_parameters
            .get(key)
            .context("missing HY4 rotary parameters")
    }

    /// One latent per key; the rotated component stays in 16-bit words.
    pub fn latent_bytes_per_token(&self) -> usize {
        self.kv_lora_rank + self.kv_lora_rank / 16 + 2 * self.qk_rope_head_dim
    }

    pub fn sparse_bytes_per_page(&self) -> usize {
        PAGE * self.latent_bytes_per_token()
            + PAGE / self.compressed_indexer_compress_ratio * (self.compressed_indexer_head_dim + 4)
    }

    fn check_weights(&self, a: &WeightArchive) -> Result<()> {
        use Dtype::{Bf16, F32};
        let (h, s) = (self.hidden_size, self.hc_mult);
        a.require("model.embed_tokens.weight", Bf16, &[self.vocab_size, h])?;
        a.require("lm_head.weight", Bf16, &[self.vocab_size, h])?;
        a.require("model.norm.weight", Bf16, &[h])?;
        a.require("model.hc_head.hc_head_fn", F32, &[s, s * h])?;
        a.require("model.hc_head.hc_head_base", F32, &[s])?;
        a.require("model.hc_head.hc_head_scale", F32, &[1])?;
        for (i, (&attn, &mlp)) in self
            .layer_types
            .iter()
            .zip(&self.mlp_layer_types)
            .enumerate()
        {
            let prefix = format!("model.layers.{i}");
            let req =
                |name: &str, dt, shape: &[usize]| a.require(&format!("{prefix}.{name}"), dt, shape);
            for dir in ["hc_attn_layer", "hc_mlp_layer"] {
                for (part, shape) in [
                    ("fn", vec![2 * s, s * h]),
                    ("base", vec![2 * s]),
                    ("scale", vec![2]),
                ] {
                    req(&format!("{dir}.hc_pre.hc_{part}"), F32, &shape)?;
                }
            }
            for name in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.post_proj_norm.weight",
            ] {
                req(name, Bf16, &[h])?;
            }
            let (heads, nope, rope, value) = self.head_shape(attn);
            let (q, kv) = (self.q_lora_rank, self.kv_lora_rank);
            req("self_attn.q_a_proj.weight", Bf16, &[q, h])?;
            req("self_attn.q_a_layernorm.weight", Bf16, &[q])?;
            req(
                "self_attn.q_b_proj.weight",
                Bf16,
                &[heads * (nope + rope), q],
            )?;
            req("self_attn.kv_a_proj_with_mqa.weight", Bf16, &[kv + rope, h])?;
            req("self_attn.kv_a_layernorm.weight", Bf16, &[kv])?;
            req(
                "self_attn.kv_b_proj.weight",
                Bf16,
                &[heads * (nope + value), kv],
            )?;
            req("self_attn.learnable_sink_param", F32, &[heads])?;
            req("self_attn.linear_gate.weight", Bf16, &[heads * value, h])?;
            req("self_attn.o_proj.weight", Bf16, &[h, heads * value])?;
            if attn == Attention::DeepseekSparseAttention {
                let d = self.compressed_indexer_head_dim;
                let n = self.compressed_indexer_num_attention_heads;
                let gr = self.compressed_indexer_compress_ratio;
                for (name, dtype, shape) in [
                    ("query_projection.weight", Bf16, vec![n * d, q]),
                    ("head_weight_projection.weight", Bf16, vec![n, h]),
                    ("token_key_projection.weight", Bf16, vec![d, h]),
                    ("token_key_norm.weight", Bf16, vec![d]),
                    ("key_gate_projection.weight", F32, vec![d, d]),
                    ("key_value_projection.weight", F32, vec![d, d]),
                    ("key_norm.weight", F32, vec![d]),
                    ("intra_group_ape", F32, vec![gr, d]),
                ] {
                    req(
                        &format!("self_attn.compressed_indexer.{name}"),
                        dtype,
                        &shape,
                    )?;
                }
            }
            let (inner, branch) = match mlp {
                Mlp::Dense => {
                    req("mlp.post_fc2_norm.weight", Bf16, &[h])?;
                    (self.intermediate_size, "mlp")
                }
                Mlp::Sparse => {
                    let latent = self.routed_expert_hidden_size;
                    req("mlp.combine_output_norm.weight", Bf16, &[h])?;
                    req(
                        "mlp.gate.e_score_correction_bias",
                        F32,
                        &[self.n_routed_experts],
                    )?;
                    req("mlp.gate.weight", Bf16, &[self.n_routed_experts, h])?;
                    req("mlp.routed_expert_down_proj.weight", Bf16, &[latent, h])?;
                    req("mlp.routed_expert_up_proj.weight", Bf16, &[h, latent])?;
                    (self.moe_intermediate_size, "mlp.shared_experts")
                }
            };
            for part in ["gate_proj", "up_proj"] {
                req(&format!("{branch}.{part}.weight"), Bf16, &[inner, h])?;
            }
            req(&format!("{branch}.down_proj.weight"), Bf16, &[h, inner])?;
            if self.engram_layer_ids.contains(&(i + 1)) {
                engram::check_layer(self, a, i)?;
            }
        }
        Ok(())
    }
}

impl Checkpoint {
    pub fn open(fixed: &Path, packed: &Path, tables: &Path) -> Result<Self> {
        let cfg: Config = json(&fixed.join("config.json"))?;
        let pin: FixedReceipt = json(&fixed.join("state.json"))?;
        ensure!(
            cfg.model_type == "hy_v4_flash"
                && cfg.architectures == ["HYV4FlashForConditionalGeneration"]
                && pin.status == "verified_standard_fixed_assets"
                && pin.scope == "common_fixed_assets_only"
                && sha(&pin.source_revision, 40)
                && sha256_file(&fixed.join("model.safetensors.index.json"))?
                    == pin.fixed_index_sha256,
            "HY4 fixed assets do not match their index receipt"
        );
        let text = cfg.text_config;
        text.validate()?;
        let weights = WeightArchive::open(fixed)?;
        ensure!(
            weights.tensors.len() == pin.fixed_tensor_count
                && weights
                    .files
                    .iter()
                    .filter(|name| name.ends_with(".safetensors"))
                    .count()
                    == pin.fixed_source_shards
                && weights.tensors.values().map(|t| t.byte_len()).sum::<u64>()
                    == pin.fixed_payload_bytes,
            "HY4 fixed payload differs from its receipt"
        );
        text.check_weights(&weights)?;
        let experts = experts::Pack::open(
            packed,
            &text,
            &pin.source_revision,
            &sha256_file(&fixed.join("config.json"))?,
        )?;
        let engram = engram::Store::open(tables, &weights, &text, &pin.source_revision)?;
        Ok(Self {
            text,
            revision: pin.source_revision,
            weights,
            experts,
            engram,
        })
    }

    /// Estimate placement without copying the Engram tables onto a GPU.
    pub fn place(
        &self,
        pool: usize,
        slots: usize,
        rewind: usize,
        draft: Option<&Draft>,
        budgets: &[Budget],
    ) -> Result<Vec<Stage>> {
        ensure!(
            (PAGE..=i32::MAX as usize).contains(&pool)
                && pool.is_multiple_of(PAGE)
                && (1..=64).contains(&slots)
                && rewind <= 32
                && !budgets.is_empty(),
            "invalid HY4 placement geometry"
        );
        let t = &self.text;
        let sparse = pool / PAGE * t.sparse_bytes_per_page()
            + slots
                * (t.compressed_indexer_compress_ratio - 1 + rewind)
                * t.compressed_indexer_head_dim
                * 2;
        let sliding = slots * (t.sliding_window + rewind) * t.latent_bytes_per_token();
        self.place_with_cache(sparse, sliding, draft, budgets)
    }

    pub fn place_resident(
        &self,
        pool: usize,
        window: WindowShape,
        budgets: &[Budget],
    ) -> Result<Vec<Stage>> {
        self.place_resident_with_draft(pool, window, None, budgets)
    }

    pub fn place_resident_with_draft(
        &self,
        pool: usize,
        window: WindowShape,
        draft: Option<&Draft>,
        budgets: &[Budget],
    ) -> Result<Vec<Stage>> {
        let t = &self.text;
        ensure!(
            (PAGE..=i32::MAX as usize).contains(&pool)
                && pool.is_multiple_of(PAGE)
                && window.slots() <= 64
                && window.context() <= t.max_position_embeddings
                && window.width() == t.sliding_window.min(window.context())
                && !budgets.is_empty(),
            "invalid HY4 resident cache geometry"
        );
        let sparse = pool / PAGE * t.sparse_bytes_per_page()
            + window.slots()
                * t.compressed_indexer_compress_ratio
                * t.compressed_indexer_head_dim
                * size_of::<u16>();
        let sliding = window.rows() * t.latent_bytes_per_token();
        self.place_with_cache(sparse, sliding, draft, budgets)
    }

    fn place_with_cache(
        &self,
        sparse: usize,
        sliding: usize,
        draft: Option<&Draft>,
        budgets: &[Budget],
    ) -> Result<Vec<Stage>> {
        let t = &self.text;
        let mut layers = t
            .layer_types
            .iter()
            .enumerate()
            .map(|(i, attn)| {
                let root = format!("model.layers.{i}.");
                let fixed = self
                    .weights
                    .tensors
                    .range(root.clone()..)
                    .take_while(|(k, _)| k.starts_with(&root))
                    .map(|(_, w)| w.byte_len())
                    .sum::<u64>();
                fixed
                    + self.experts.layer_bytes(i)
                    + if *attn == Attention::DeepseekSparseAttention {
                        sparse
                    } else {
                        sliding
                    } as u64
            })
            .collect::<Vec<_>>();
        let mut budgets = budgets.to_vec();
        budgets[0].fixed += self.weights.tensor("model.embed_tokens.weight")?.byte_len();
        let output = self
            .weights
            .tensors
            .iter()
            .filter(|(k, _)| {
                k.starts_with("model.hc_head.")
                    || matches!(k.as_str(), "lm_head.weight" | "model.norm.weight")
            })
            .map(|(_, w)| w.byte_len())
            .sum::<u64>();
        budgets.last_mut().context("missing HY4 output rank")?.fixed += output;
        if let Some(draft) = draft {
            draft.place(&mut layers, &mut budgets)?;
        }
        placement::partition(&layers, &budgets).context("place HY4 trunk")
    }
}

impl Draft {
    pub fn open(root: &Path, text: &Text) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let config: DraftConfig = json(&root.join("config.json"))?;
        let receipt: DraftReceipt = json(&root.join("verified-source.json"))?;
        let meta = root.join("model.safetensors").symlink_metadata()?;
        let fingerprint = [
            i64::try_from(meta.dev())?,
            i64::try_from(meta.ino())?,
            i64::try_from(meta.len())?,
            meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
            meta.ctime() * 1_000_000_000 + meta.ctime_nsec(),
        ];
        ensure!(
            meta.is_file() && sha(&receipt.revision, 40) && sha(&receipt.sha256, 64),
            "invalid HY4 DFly2 receipt or file identity"
        );
        if fingerprint != receipt.file {
            ensure!(
                sha256_file(&root.join("model.safetensors"))? == receipt.sha256,
                "HY4 DFly2 weight digest changed"
            );
        }
        ensure!(
            config.model_type == "hy4_angelspec_draft"
                && config.architectures == ["HY4DFlyDraftModel"]
                && (1..=8).contains(&config.num_hidden_layers)
                && config.num_hidden_layers == config.num_target_layers
                && config.target_num_hidden_layers == text.num_hidden_layers
                && config.target_hidden_size == text.hidden_size
                && config.hidden_size == text.hidden_size
                && config.vocab_size == text.vocab_size
                && config.max_position_embeddings == text.max_position_embeddings
                && config.kv_lora_rank == text.kv_lora_rank
                && config.qk_rope_head_dim == text.qk_rope_head_dim
                && config.target_index_topk
                    == text.compressed_indexer_group_topk * text.compressed_indexer_compress_ratio
                && config.rms_norm_eps == text.rms_norm_eps
                && config.rope_parameters.rope_type == "default"
                && config.rope_parameters.mrope_interleaved
                && config.gated_mla
                && config.gating_type == "elementwise"
                && config.learnable_sink
                && config.attn_post_proj_norm
                && !config.sample_from_anchor
                && config.hidden_act == "silu"
                && config.draft_mlp_type == "moe"
                && (1..=512).contains(&config.num_experts)
                && (1..=config.num_experts.min(16)).contains(&config.num_experts_per_tok)
                && (1..=8192).contains(&config.moe_intermediate_size)
                && (1..=8192).contains(&config.routed_expert_hidden_size)
                && config.router_scaling_factor.is_finite()
                && config.router_scaling_factor > 0.
                && config.swiglu_limit.is_finite()
                && config.swiglu_limit > 0.
                && config.num_shared_experts == 1
                && config.route_norm
                && config.sandwich_norm
                && config.mtp_fusion == "slot0"
                && config.enable_hidden_correction
                && (1..=8192).contains(&config.hidden_correction_intermediate_size)
                && config.attentive_correction
                && config.attentive_correction_source_layer == -1
                && config.attentive_correction_block_keys
                && config.attentive_correction_block_mode == "gated"
                && config.attentive_correction_block_kv_in == "hidden_embed"
                && (2..=16).contains(&config.block_size)
                && (config.mask_token_id as usize) < text.vocab_size
                && config.target_kv_layers == config.target_index_layer
                && config.target_kv_layers.len() == config.num_hidden_layers
                && config.target_layer_ids.len() == config.num_hidden_layers
                && config.target_kv_layers.windows(2).all(|s| s[0] < s[1])
                && config.target_kv_layers.last() == Some(&(text.num_hidden_layers - 1))
                && config
                    .target_layer_ids
                    .iter()
                    .zip(&config.target_kv_layers)
                    .all(|(&prev, &at)| {
                        prev.checked_add(1) == Some(at)
                            && text.layer_types.get(at) == Some(&Attention::DeepseekSparseAttention)
                    }),
            "HY4 DFly2 checkpoint does not match the indexed target layers"
        );
        let weights = WeightArchive::open_shard(root, "model.safetensors")?;
        let bytes = weights.tensors.values().map(|w| w.byte_len()).sum();
        let h = text.hidden_size;
        for name in [
            "model.mtp_fusion.enorm.weight",
            "model.mtp_fusion.hnorm.weight",
            "model.mtp_fusion.gate",
            "model.norm.weight",
        ] {
            weights.require(name, Dtype::Bf16, &[h])?;
        }
        weights.require("model.mtp_fusion.eh_proj.weight", Dtype::Bf16, &[h, 2 * h])?;
        for i in 0..config.num_hidden_layers {
            ensure!(
                weights
                    .tensors
                    .contains_key(&format!("model.layers.{i}.self_attn.q_a_proj.weight"))
                    && weights
                        .tensors
                        .contains_key(&format!("model.layers.{i}.mlp.experts.gate_up_proj")),
                "missing HY4 draft attention or experts at block {i}"
            );
        }
        Ok(Self {
            config,
            revision: receipt.revision,
            weights,
            bytes,
        })
    }

    fn place(&self, layers: &mut [u64], budgets: &mut [Budget]) -> Result<()> {
        for (key, tensor) in &self.weights.tensors {
            let n = tensor.byte_len();
            if let Some(key) = key.strip_prefix("model.layers.") {
                let (which, rest) = key.split_once('.').context("invalid HY4 draft layer key")?;
                let index = which.parse::<usize>()?;
                let source = *self
                    .config
                    .target_kv_layers
                    .get(index)
                    .context("unknown HY4 draft layer")?;
                if index + 1 < self.config.num_hidden_layers && rest.starts_with("mlp.") {
                    budgets[0].fixed += n;
                } else {
                    *layers
                        .get_mut(source)
                        .context("missing HY4 draft cache owner")? += n;
                }
            } else if key.starts_with("model.mtp_fusion.") {
                budgets[0].fixed += n;
            } else {
                budgets
                    .last_mut()
                    .context("missing HY4 draft output rank")?
                    .fixed += n;
            }
        }
        Ok(())
    }
}
