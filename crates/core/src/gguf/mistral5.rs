//! Mistral 5 GGUF metadata and layer geometry.
//!
//! This module only describes the public GGUF layout. Execution remains a
//! separate backend because Mistral 5 mixes attention, GDP, DSA and latent
//! MoE blocks.

use super::Archive;
use anyhow::{Context, Result, ensure};
use serde::Serialize;

const ARCH: &str = "mistral5";

/// Maximum slack of each privately growing contiguous KV history.
pub const GROWTH_TOKENS: usize = 16_384;

/// A new plane is allocated and its committed prefix copied before the
/// previous plane can be released. Other histories stay in place.
pub fn next_capacity(current: usize, needed: usize, limit: usize) -> Result<usize> {
    ensure!(
        current > 0 && current <= limit && needed <= limit,
        "Mistral context exhausted"
    );
    Ok(if needed <= current {
        current
    } else {
        needed
            .max(current.saturating_add(current.min(GROWTH_TOKENS)))
            .min(limit)
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CacheMode {
    F32,
    F16,
    Fp8KvFp16Dsa,
}

impl CacheMode {
    pub fn kv_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Fp8KvFp16Dsa => 1,
        }
    }

    pub fn dsa_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Fp8KvFp16Dsa => 2,
        }
    }
}

#[derive(Debug, Serialize, Clone)]
pub struct MemoryPlan {
    pub context_tokens: usize,
    pub prefill_cap: usize,
    pub attention_blocks: usize,
    pub gdp_blocks: usize,
    pub raw_kv_bytes: u64,
    pub dsa_and_recurrent_bytes: u64,
    pub scratch_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Serialize, Clone)]
pub struct TensorInventory {
    pub tensor_count: usize,
    pub required_count: usize,
    pub mxfp4_count: usize,
    pub q2k_count: usize,
}

#[derive(Debug, Serialize, Clone)]
pub struct Config {
    pub variant: String,
    pub hybrid_layer_pattern: String,
    pub block_count: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub context_length: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub wide_residual_count: usize,
    pub wide_residual_max_forget: f32,
    pub gdp_qk_heads: usize,
    pub gdp_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_conv_kernel: usize,
    pub gdp_num_householder: usize,
    pub gdp_decay_lower_bound: f32,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_shared_count: usize,
    pub expert_latent_dim: usize,
    pub expert_intermediate_size: usize,
    pub expert_weight_scale: f32,
    pub router_bias_space: String,
    pub squared_relu_tanh_clamp_scale: f32,
    pub dsa_head_count: usize,
    pub dsa_head_dim: usize,
    pub dsa_top_k: usize,
    pub nextn_predict_layers: usize,
}

impl Archive {
    /// Nano distributions append a second, independently aligned GGUF.
    pub(crate) fn mistral5_vision(&self) -> Result<Archive> {
        use std::io::Cursor;
        use std::os::unix::fs::FileExt;
        let end = self
            .tensors()
            .values()
            .map(|t| t.offset + t.bytes)
            .max()
            .context("empty Mistral text archive")?;
        let base = end
            .checked_next_multiple_of(65536)
            .context("vision offset overflow")?;
        let len = self
            .file
            .metadata()?
            .len()
            .checked_sub(base)
            .context("no embedded Mistral vision archive")?;
        // This encoder has a small tensor directory; never buffer its weight payload.
        let mut header = vec![0; len.min(1 << 20) as usize];
        self.file.read_exact_at(&mut header, base)?;
        let mut index = super::Index::read(Cursor::new(header), len)?;
        for entry in index.metadata.values_mut() {
            entry.offset += base;
        }
        for tensor in index.tensors.values_mut() {
            tensor.offset += base;
        }
        let vision = Archive {
            file: self.file.try_clone()?,
            index,
        };
        ensure!(
            vision.string("general.architecture")?.as_deref() == Some("mistral5-vision"),
            "expected an embedded Mistral 5 vision encoder"
        );
        Ok(vision)
    }

    /// Read and validate the Mistral 5 GGUF metadata without mapping weights.
    pub fn mistral5_config(&self) -> Result<Config> {
        ensure!(
            self.string("general.architecture")?.as_deref() == Some(ARCH),
            "expected a Mistral 5 GGUF"
        );
        let u = |field: &str| -> Result<usize> {
            let key = format!("mistral5.{field}");
            Ok(self
                .unsigned(&key)?
                .with_context(|| format!("missing GGUF metadata {key}"))? as usize)
        };
        let f = |field: &str| -> Result<f32> {
            let key = format!("mistral5.{field}");
            self.float(&key)?
                .with_context(|| format!("missing GGUF metadata {key}"))
        };
        let s = |field: &str| -> Result<String> {
            let key = format!("mistral5.{field}");
            self.string(&key)?
                .with_context(|| format!("missing GGUF metadata {key}"))
        };
        let config = Config {
            variant: s("variant")?,
            hybrid_layer_pattern: s("hybrid_layer_pattern")?,
            block_count: u("block_count")?,
            hidden_size: u("embedding_length")?,
            intermediate_size: u("feed_forward_length")?,
            context_length: u("context_length")?,
            num_attention_heads: u("attention.head_count")?,
            num_key_value_heads: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rms_norm_eps: f("attention.layer_norm_rms_epsilon")?,
            wide_residual_count: u("wide_residual.count")?,
            wide_residual_max_forget: f("wide_residual.max_forget")?,
            gdp_qk_heads: u("gdp.qk_head_count")?,
            gdp_v_heads: u("gdp.v_head_count")?,
            gdp_qk_head_dim: u("gdp.qk_head_dim")?,
            gdp_v_head_dim: u("gdp.v_head_dim")?,
            gdp_conv_kernel: u("gdp.conv_kernel")?,
            gdp_num_householder: u("gdp.num_householder")?,
            gdp_decay_lower_bound: f("gdp.decay_lower_bound")?,
            expert_count: u("expert_count")?,
            expert_used_count: u("expert_used_count")?,
            expert_shared_count: u("expert_shared_count")?,
            expert_latent_dim: u("expert_latent_dim")?,
            expert_intermediate_size: u("expert_feed_forward_length")?,
            expert_weight_scale: f("expert_weight_scale")?,
            router_bias_space: s("router_bias_space")?,
            squared_relu_tanh_clamp_scale: f("squared_relu_tanh_clamp_scale")?,
            dsa_head_count: u("dsa.head_count")?,
            dsa_head_dim: u("dsa.head_dim")?,
            dsa_top_k: u("dsa.top_k")?,
            nextn_predict_layers: u("nextn_predict_layers")?,
        };
        ensure!(
            (1..=256).contains(&config.block_count),
            "invalid Mistral 5 block count"
        );
        ensure!(
            !config.hybrid_layer_pattern.is_empty() && config.hybrid_layer_pattern.len() <= 512,
            "invalid Mistral 5 hybrid layer pattern"
        );
        ensure!(
            config.hidden_size > 0
                && config.intermediate_size > 0
                && config.context_length > 0
                && config.num_attention_heads > 0
                && config.num_key_value_heads > 0
                && config
                    .num_attention_heads
                    .is_multiple_of(config.num_key_value_heads)
                && config.head_dim > 0
                && config.rms_norm_eps.is_finite()
                && config.rms_norm_eps > 0.,
            "invalid Mistral 5 attention geometry"
        );
        ensure!(
            config.wide_residual_max_forget.is_finite()
                && config.wide_residual_max_forget >= 0.
                && config.wide_residual_max_forget <= 1.,
            "invalid Mistral 5 residual retention"
        );
        ensure!(
            config.expert_count > 0
                && config.expert_used_count > 0
                && config.expert_used_count <= config.expert_count
                && config.expert_shared_count <= config.expert_count
                && config.expert_weight_scale.is_finite()
                && config.expert_weight_scale > 0.,
            "invalid Mistral 5 expert geometry"
        );
        Ok(config)
    }

    /// Verify the named tensor contract used by the Mistral 5 execution graph.
    pub fn mistral5_tensor_inventory(&self, config: &Config) -> Result<TensorInventory> {
        let mut required = Vec::new();
        required.extend(
            [
                "token_embd.weight",
                "output_wide_read.weight",
                "output_norm.weight",
                "output.weight",
            ]
            .into_iter()
            .map(String::from),
        );
        let mut block = 0usize;
        let chars: Vec<char> = config.hybrid_layer_pattern.chars().collect();
        let mut pos = 0usize;
        while pos < chars.len() {
            let mixer = chars[pos];
            let ffn = if matches!(mixer, 'M' | '*') && chars.get(pos + 1) == Some(&'E') {
                pos += 1;
                'E'
            } else if mixer == '-' {
                '-'
            } else {
                '\0'
            };
            match mixer {
                'M' | '*' => {
                    required.extend([
                        format!("blk.{block}.attn_read.weight"),
                        format!("blk.{block}.attn_write.weight"),
                        format!("blk.{block}.attn_retain.weight"),
                        format!("blk.{block}.attn_norm.weight"),
                    ]);
                    if mixer == '*' {
                        required.extend([
                            format!("blk.{block}.attn_q.weight"),
                            format!("blk.{block}.attn_k.weight"),
                            format!("blk.{block}.attn_v.weight"),
                            format!("blk.{block}.attn_output.weight"),
                        ]);
                        if config.dsa_head_count > 0 {
                            required.extend([
                                format!("blk.{block}.idx_q_norm.weight"),
                                format!("blk.{block}.idx_q_norm.bias"),
                                format!("blk.{block}.idx_wq_b.weight"),
                                format!("blk.{block}.idx_wk.weight"),
                                format!("blk.{block}.idx_k_norm.weight"),
                                format!("blk.{block}.idx_k_norm.bias"),
                                format!("blk.{block}.idx_weights.weight"),
                            ]);
                        }
                    } else {
                        required.extend([
                            format!("blk.{block}.gdp_q.weight"),
                            format!("blk.{block}.gdp_k.weight"),
                            format!("blk.{block}.gdp_v.weight"),
                            format!("blk.{block}.gdp_decay.weight"),
                            format!("blk.{block}.gdp_beta.weight"),
                            format!("blk.{block}.gdp_gate.weight"),
                            format!("blk.{block}.gdp_out.weight"),
                            format!("blk.{block}.gdp_q_conv.weight"),
                            format!("blk.{block}.gdp_k_conv.weight"),
                            format!("blk.{block}.gdp_v_conv.weight"),
                            format!("blk.{block}.gdp_a_log.weight"),
                            format!("blk.{block}.gdp_dt_bias.weight"),
                            format!("blk.{block}.gdp_o_norm.weight"),
                        ]);
                    }
                }
                '-' => {
                    required.extend([
                        format!("blk.{block}.ffn_read.weight"),
                        format!("blk.{block}.ffn_write.weight"),
                        format!("blk.{block}.ffn_retain.weight"),
                        format!("blk.{block}.ffn_norm.weight"),
                        format!("blk.{block}.ffn_up.weight"),
                        format!("blk.{block}.ffn_down.weight"),
                    ]);
                }
                _ => anyhow::bail!("invalid Mistral 5 hybrid layer pattern at character {pos}"),
            }
            if ffn == 'E' {
                required.extend([
                    format!("blk.{block}.ffn_read.weight"),
                    format!("blk.{block}.ffn_write.weight"),
                    format!("blk.{block}.ffn_retain.weight"),
                    format!("blk.{block}.ffn_norm.weight"),
                    format!("blk.{block}.moe_sc_read.weight"),
                    format!("blk.{block}.moe_sc_norm.weight"),
                    format!("blk.{block}.ffn_gate_inp.weight"),
                    format!("blk.{block}.ffn_exp_probs_b"),
                    format!("blk.{block}.moe_down_proj.weight"),
                    format!("blk.{block}.moe_up_norm.weight"),
                    format!("blk.{block}.moe_up_proj.weight"),
                    format!("blk.{block}.ffn_up_exps.weight"),
                    format!("blk.{block}.ffn_down_exps.weight"),
                    format!("blk.{block}.ffn_up_shexp.weight"),
                    format!("blk.{block}.ffn_down_shexp.weight"),
                ]);
            }
            block += 1;
            pos += 1;
        }
        ensure!(
            block == config.block_count,
            "hybrid pattern block count mismatch"
        );
        if config.nextn_predict_layers > 0 {
            required.extend([
                "mtp.enorm.weight".into(),
                "mtp.hnorm.weight".into(),
                "mtp.eh_proj.weight".into(),
                "mtp.ffn_norm.weight".into(),
                "mtp.shared_head_norm.weight".into(),
            ]);
        }
        let missing = required
            .iter()
            .filter(|name| !self.tensors().contains_key(name.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        ensure!(missing.is_empty(), "missing Mistral 5 tensors: {missing:?}");
        let mxfp4_count = self
            .tensors()
            .values()
            .filter(|tensor| tensor.ty.name() == "MXFP4")
            .count();
        let q2k_count = self
            .tensors()
            .values()
            .filter(|tensor| tensor.ty.name() == "Q2_K")
            .count();
        Ok(TensorInventory {
            tensor_count: self.tensors().len(),
            required_count: required.len(),
            mxfp4_count,
            q2k_count,
        })
    }
}

impl Config {
    /// Budget after loading weights, adapter and prefill workspace. Each
    /// request retains its private history; only the GDP snapshot is copied
    /// when caching a prefix. A fork is charged for a separate full history.
    pub fn shared_pool_tokens(
        &self,
        free: u64,
        reserve: u64,
        context: usize,
        slots: usize,
        mode: CacheMode,
        state_bytes: u64,
    ) -> Result<usize> {
        use crate::{
            ampweave::PAGE,
            scheduler::{InklingPrefixPolicy, MAX_PAGED_KV_TOKENS},
        };
        ensure!(
            (1..=8).contains(&slots) && (1..=self.context_length).contains(&context),
            "invalid Mistral cache geometry"
        );
        let plan = self.memory_plan(context, 512, mode, false)?;
        let kv = (self.num_key_value_heads * self.head_dim) as u64 * mode.kv_bytes()
            + if mode == CacheMode::Fp8KvFp16Dsa {
                2
            } else {
                0
            };
        let index = self.dsa_head_dim.max(1) as u64 * mode.dsa_bytes();
        let stride = plan.attention_blocks as u64 * (2 * kv + index + 4);
        let recurrent = plan.dsa_and_recurrent_bytes
            - plan.attention_blocks as u64
                * context as u64
                * if self.dsa_head_count > 0 { index } else { 0 };
        let states = (slots + InklingPrefixPolicy::EXACT_LIMIT) as u64;
        let fixed = states * state_bytes.max(recurrent)
            + InklingPrefixPolicy::Exact.rings() as u64 * recurrent
            + states * context.min(GROWTH_TOKENS) as u64 * stride
            + context as u64 * kv.max(index).max(4);
        let pages = free.saturating_sub(reserve).saturating_sub(fixed) / (stride * PAGE as u64);
        Ok((pages as usize * PAGE).min(MAX_PAGED_KV_TOKENS))
    }

    /// Estimate runtime memory for the selected cache representation.
    ///
    /// This mirrors the model-geometry accounting and deliberately excludes
    /// model weights, CUDA driver allocations, and any host-side spill tier.
    pub fn memory_plan(
        &self,
        context_tokens: usize,
        requested_prefill: usize,
        mode: CacheMode,
        ssd_streaming: bool,
    ) -> Result<MemoryPlan> {
        ensure!(context_tokens > 0, "context must be positive");
        let requested = if requested_prefill == 0 {
            if ssd_streaming { 4096 } else { 2048 }
        } else {
            requested_prefill
        };
        let route_limit = 65_535usize / self.expert_used_count.max(1);
        let prefill_cap = requested.min(route_limit).min(context_tokens).max(1);
        let attention_blocks = self
            .hybrid_layer_pattern
            .chars()
            .filter(|&c| c == '*')
            .count()
            + usize::from(self.nextn_predict_layers > 0);
        let gdp_blocks = self
            .hybrid_layer_pattern
            .chars()
            .filter(|&c| c == 'M')
            .count();
        ensure!(attention_blocks > 0, "Mistral 5 has no attention blocks");

        let q_dim = self.num_attention_heads as u64 * self.head_dim as u64;
        let kv_dim = self.num_key_value_heads as u64 * self.head_dim as u64;
        let qk_dim = self.gdp_qk_heads as u64 * self.gdp_qk_head_dim as u64;
        let v_dim = self.gdp_v_heads as u64 * self.gdp_v_head_dim as u64;
        let householder = self.gdp_num_householder as u64;
        let latent = self.expert_latent_dim as u64;
        let experts = self.expert_count as u64;
        let top_k = self.expert_used_count as u64;
        let expert_hidden = self.expert_intermediate_size as u64;
        let dense_hidden = self.intermediate_size as u64;
        let max_q = q_dim.max(qk_dim);
        let max_k = kv_dim.max(householder * qk_dim);
        let max_v = kv_dim.max(householder * v_dim);
        let max_o = q_dim.max(v_dim);
        let ff = dense_hidden.max(expert_hidden);
        let max_ff = ff.max(top_k * latent);
        let mixer = max_q + max_k + max_v + qk_dim + householder * (qk_dim + v_dim);
        let work = mixer.max(top_k * expert_hidden);
        let ctx = context_tokens as u64;
        let attention = attention_blocks as u64;
        let raw_kv_bytes = attention * 2 * ctx * kv_dim * mode.kv_bytes()
            + if mode == CacheMode::Fp8KvFp16Dsa {
                attention * 2 * ctx * 2
            } else {
                0
            };
        let dsa_cache = if self.dsa_head_count > 0 {
            attention * ctx * self.dsa_head_dim as u64 * mode.dsa_bytes()
        } else {
            0
        };
        let conv_tail = self.gdp_conv_kernel.saturating_sub(1).max(1) as u64;
        let gdp_state = gdp_blocks as u64
            * (self.gdp_qk_head_dim as u64 * v_dim
                + conv_tail * (qk_dim + householder * qk_dim + householder * v_dim))
            * 4;
        let mut row_f32 = 1
            + self.wide_residual_count as u64 * self.hidden_size as u64
            + 4 * self.hidden_size as u64
            + work
            + (1 + householder) * self.gdp_v_heads as u64
            + 2 * v_dim
            + max_o
            + max_ff
            + experts
            + 4 * top_k
            + 3 * latent;
        if self.dsa_head_count > 0 {
            row_f32 += self.hidden_size as u64
                + self.dsa_head_count as u64 * self.dsa_head_dim as u64
                + self.dsa_head_dim as u64
                + self.dsa_head_count as u64
                + self.dsa_top_k as u64;
        }
        let score_count = (ctx * prefill_cap as u64).min(1 << 28).max(ctx);
        let mut scratch_bytes = (prefill_cap as u64 * row_f32 + 3 * self.hidden_size as u64) * 4;
        if self.dsa_head_count > 0 {
            scratch_bytes += score_count * 4;
        }
        if self.nextn_predict_layers > 0 {
            scratch_bytes += gdp_state
                + (8 * self.hidden_size as u64 + dense_hidden + 2 * self.hidden_size as u64) * 4;
        }
        let dsa_and_recurrent_bytes = dsa_cache + gdp_state;
        Ok(MemoryPlan {
            context_tokens,
            prefill_cap,
            attention_blocks,
            gdp_blocks,
            raw_kv_bytes,
            dsa_and_recurrent_bytes,
            scratch_bytes,
            total_bytes: raw_kv_bytes + dsa_and_recurrent_bytes + scratch_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{CacheMode, Config, Result};

    fn mini() -> Config {
        Config {
            variant: "test".into(),
            hybrid_layer_pattern: "M*M*".into(),
            block_count: 4,
            hidden_size: 128,
            intermediate_size: 256,
            context_length: 4096,
            num_attention_heads: 4,
            num_key_value_heads: 1,
            head_dim: 32,
            rms_norm_eps: 1e-5,
            wide_residual_count: 3,
            wide_residual_max_forget: 0.5,
            gdp_qk_heads: 4,
            gdp_v_heads: 4,
            gdp_qk_head_dim: 16,
            gdp_v_head_dim: 16,
            gdp_conv_kernel: 4,
            gdp_num_householder: 3,
            gdp_decay_lower_bound: -20.,
            expert_count: 16,
            expert_used_count: 4,
            expert_shared_count: 1,
            expert_latent_dim: 64,
            expert_intermediate_size: 128,
            expert_weight_scale: 3.16,
            router_bias_space: "score".into(),
            squared_relu_tanh_clamp_scale: 16.,
            dsa_head_count: 2,
            dsa_head_dim: 16,
            dsa_top_k: 4,
            nextn_predict_layers: 1,
        }
    }

    #[test]
    fn module_keeps_mistral_geometry_explicit() {
        // Execution still has to opt into this geometry separately.
        assert_eq!(super::ARCH, "mistral5");
    }

    #[test]
    fn recurrent_history_counts_each_value_head_once() -> Result<()> {
        let mut c = mini();
        c.hybrid_layer_pattern = "M*".repeat(32);
        c.gdp_qk_heads = 24;
        c.gdp_v_heads = 24;
        c.gdp_qk_head_dim = 128;
        c.gdp_v_head_dim = 64;
        let plan = c.memory_plan(4096, 512, CacheMode::F16, false)?;
        let index = plan.attention_blocks as u64 * 4096 * c.dsa_head_dim as u64 * 2;
        // 32 matrices [24,128,64], plus the Q/K/V convolution histories.
        assert_eq!(plan.dsa_and_recurrent_bytes - index, 31_653_888);
        Ok(())
    }

    #[test]
    fn contiguous_growth_respects_slack_and_context() -> Result<()> {
        let mut capacity = 4096;
        let limit = 500_000;
        for needed in [4097, 8193, 16385, 32769, 320_000, 499_999, limit] {
            capacity = super::next_capacity(capacity, needed, limit)?;
            assert!((needed..=limit).contains(&capacity));
            assert!(capacity - needed < super::GROWTH_TOKENS);
        }
        assert!(super::next_capacity(capacity, limit + 1, limit).is_err());
        Ok(())
    }

    #[test]
    fn shared_pool_reserves_workspace_growth_and_fp8_scales() -> Result<()> {
        let c = mini();
        let fit =
            |slots, mode, reserve| c.shared_pool_tokens(1 << 30, reserve, 4096, slots, mode, 0);
        let f16 = fit(3, CacheMode::F16, 0)?;
        let fp8 = fit(3, CacheMode::Fp8KvFp16Dsa, 0)?;
        assert!(fp8 > f16 && fp8 < 2 * f16);
        assert!(f16.is_multiple_of(256));
        assert!(fit(5, CacheMode::F16, 0)? < f16);
        assert_eq!(fit(3, CacheMode::F16, 1 << 30)?, 0);
        Ok(())
    }

    #[test]
    fn memory_plan_counts_mtp_and_fp8_scales() {
        let config = mini();
        let f16 = config
            .memory_plan(4096, 512, CacheMode::F16, false)
            .unwrap();
        let fp8 = config
            .memory_plan(4096, 512, CacheMode::Fp8KvFp16Dsa, false)
            .unwrap();
        assert_eq!(f16.attention_blocks, 3);
        assert_eq!(f16.gdp_blocks, 2);
        assert_eq!(f16.prefill_cap, 512);
        assert!(fp8.raw_kv_bytes < f16.raw_kv_bytes);
        assert!(fp8.dsa_and_recurrent_bytes <= f16.dsa_and_recurrent_bytes);
    }
}
