//! Mistral 5 GGUF metadata and layer geometry.
//!
//! This module only describes the public GGUF layout. Execution remains a
//! separate backend because Mistral 5 mixes attention, GDP, DSA and latent
//! MoE blocks.

use super::Archive;
use anyhow::{Context, Result, ensure};
use serde::Serialize;

const ARCH: &str = "mistral5";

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
            Ok(self
                .float(&key)?
                .with_context(|| format!("missing GGUF metadata {key}"))?)
        };
        let s = |field: &str| -> Result<String> {
            let key = format!("mistral5.{field}");
            Ok(self
                .string(&key)?
                .with_context(|| format!("missing GGUF metadata {key}"))?)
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
        ensure!((1..=256).contains(&config.block_count), "invalid Mistral 5 block count");
        ensure!(
            !config.hybrid_layer_pattern.is_empty()
                && config.hybrid_layer_pattern.len() <= 512,
            "invalid Mistral 5 hybrid layer pattern"
        );
        ensure!(
            config.hidden_size > 0
                && config.intermediate_size > 0
                && config.context_length > 0
                && config.num_attention_heads > 0
                && config.num_key_value_heads > 0
                && config.num_attention_heads.is_multiple_of(config.num_key_value_heads)
                && config.head_dim > 0
                && config.rms_norm_eps.is_finite()
                && config.rms_norm_eps > 0.,
            "invalid Mistral 5 attention geometry"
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
}

#[cfg(test)]
mod tests {
    #[test]
    fn module_is_explicitly_metadata_only() {
        // The execution backend must opt into this geometry separately.
        assert_eq!(super::ARCH, "mistral5");
    }
}
