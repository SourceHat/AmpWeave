//! Device-owned state for the native Mistral executor.
//!
//! This state is deliberately separate from the legacy Rust reference walk.
//! The executor can move block activations and recurrent state onto one CUDA
//! stream without changing scheduler or HTTP contracts.

use super::{Gpu, mistral5::Weights};
use ampweave_core::gguf::mistral5::CacheMode;
use anyhow::{Result, ensure};
use cudarc::driver::{CudaGraph, CudaSlice};

pub struct GdpState {
    pub recurrent: CudaSlice<f32>,
    pub q_history: CudaSlice<f32>,
    pub k_history: CudaSlice<f32>,
    pub v_history: CudaSlice<f32>,
    pub q_conv: CudaSlice<f32>,
    pub k_conv: CudaSlice<f32>,
    pub v_conv: CudaSlice<f32>,
    pub q: CudaSlice<f32>,
    pub k: CudaSlice<f32>,
    pub v: CudaSlice<f32>,
    pub q_raw: CudaSlice<f32>,
    pub k_raw: CudaSlice<f32>,
    pub v_raw: CudaSlice<f32>,
    pub decay: CudaSlice<f32>,
    pub beta: CudaSlice<f32>,
    pub gate: CudaSlice<f32>,
    pub output: CudaSlice<f32>,
    pub norm_weight: CudaSlice<f32>,
    pub a_log: CudaSlice<f32>,
    pub dt_bias: CudaSlice<f32>,
}

pub struct AttnState {
    pub q: CudaSlice<f32>,
    pub k: CudaSlice<f32>,
    pub v: CudaSlice<f32>,
    pub out: CudaSlice<f32>,
    pub cache_k: CudaSlice<u16>,
    pub cache_v: CudaSlice<u16>,
}

pub struct RequestState {
    pub residual: CudaSlice<f32>,
    pub normalized: CudaSlice<f32>,
    pub f16_input: CudaSlice<u16>,
    pub projection: CudaSlice<f32>,
    pub moe_router: CudaSlice<f32>,
    pub expert_ids: CudaSlice<i32>,
    pub expert_weights: CudaSlice<f32>,
    pub moe_latent: CudaSlice<f32>,
    pub moe_hidden: CudaSlice<f32>,
    pub moe_y: CudaSlice<f32>,
    pub moe_acc: CudaSlice<f32>,
    pub moe_shared_hidden: CudaSlice<f32>,
    pub moe_shared_out: CudaSlice<f32>,
    pub moe_main_out: CudaSlice<f32>,
    pub gdp: Vec<Option<GdpState>>,
    pub attention: Vec<Option<AttnState>>,
    pub graphs: Vec<Option<CudaGraph>>,
    pub position: usize,
    pub cache_mode: CacheMode,
}

impl RequestState {
    pub fn new(gpu: &Gpu, weights: &Weights, context: usize, cache_mode: CacheMode) -> Result<Self> {
        let config = &weights.config;
        let hidden = config.hidden_size;
        let residual = gpu.zeros(hidden * config.wide_residual_count)?;
        let normalized = gpu.zeros(hidden)?;
        let f16_input = gpu.zeros(
            weights
                .blocks
                .iter()
                .flat_map(|b| b.matrices.values())
                .chain(weights.mtp.values())
                .map(|m| m.input())
                .max()
                .unwrap_or(hidden)
                .max(hidden),
        )?;
        let projection = gpu.zeros(
            weights
                .blocks
                .iter()
                .flat_map(|b| b.matrices.values())
                .chain(weights.mtp.values())
                .chain(std::iter::once(&weights.embedding))
                .chain(std::iter::once(&weights.output))
                .chain(
                    weights
                        .blocks
                        .iter()
                        .flat_map(|b| b.expert_up.iter().chain(b.expert_down.iter()))
                        .flat_map(|bank| bank.iter()),
                )
                .map(|m| m.output())
                .max()
                .unwrap_or(hidden),
        )?;
        let moe_router = gpu.zeros(config.expert_count)?;
        let expert_ids = gpu.zeros(config.expert_used_count)?;
        let expert_weights = gpu.zeros(config.expert_used_count)?;
        let moe_latent = gpu.zeros(config.expert_latent_dim)?;
        let moe_hidden = gpu.zeros(
            weights
                .blocks
                .iter()
                .filter_map(|b| b.expert_up.as_ref())
                .flat_map(|bank| bank.iter())
                .map(|m| m.output() * config.expert_used_count)
                .max()
                .unwrap_or(config.expert_intermediate_size),
        )?;
        let moe_y = gpu.zeros(config.expert_latent_dim)?;
        let moe_acc = gpu.zeros(config.expert_latent_dim)?;
        let moe_shared_hidden = gpu.zeros(
            weights
                .blocks
                .iter()
                .filter_map(|b| b.matrices.get("ffn_up_shexp.weight"))
                .map(|m| m.output())
                .max()
                .unwrap_or(config.intermediate_size),
        )?;
        let moe_shared_out = gpu.zeros(hidden)?;
        let moe_main_out = gpu.zeros(hidden)?;
        let mut gdp = Vec::with_capacity(weights.blocks.len());
        let mut attention = Vec::with_capacity(weights.blocks.len());
        for block in &weights.blocks {
            if block.mixer != 'M' {
                gdp.push(None);
            } else {
                let qdim = config.gdp_qk_heads * config.gdp_qk_head_dim;
                let kdim = config.gdp_qk_heads * config.gdp_num_householder * config.gdp_qk_head_dim;
                let vdim = config.gdp_v_heads * config.gdp_num_householder * config.gdp_v_head_dim;
                let history = config.gdp_conv_kernel.saturating_sub(1);
                let block_index = gdp.len();
                let block = &weights.blocks[block_index];
                let dense_control = |name: &str| -> Result<CudaSlice<f32>> {
                    let values = block.matrix(name)?.dense_f32(gpu)?;
                    Ok(gpu.upload(&values)?)
                };
                let vector_control = |name: &str| -> Result<CudaSlice<f32>> {
                    Ok(gpu.upload(block.vector(name)?)?)
                };
                ensure!(context > 0);
                gdp.push(Some(GdpState {
                    recurrent: gpu.zeros(config.gdp_v_heads * config.gdp_qk_head_dim * config.gdp_v_head_dim)?,
                    q_history: gpu.zeros(history * qdim)?,
                    k_history: gpu.zeros(history * kdim)?,
                    v_history: gpu.zeros(history * vdim)?,
                    q_conv: dense_control("gdp_q_conv.weight")?,
                    k_conv: dense_control("gdp_k_conv.weight")?,
                    v_conv: dense_control("gdp_v_conv.weight")?,
                    q: gpu.zeros(qdim)?, k: gpu.zeros(kdim)?, v: gpu.zeros(vdim)?,
                    q_raw: gpu.zeros(qdim)?, k_raw: gpu.zeros(kdim)?, v_raw: gpu.zeros(vdim)?,
                    decay: gpu.zeros(config.gdp_v_heads)?, beta: gpu.zeros(config.gdp_v_heads * config.gdp_num_householder)?,
                    gate: gpu.zeros(config.gdp_v_heads * config.gdp_v_head_dim)?,
                    output: gpu.zeros(config.gdp_v_heads * config.gdp_v_head_dim)?,
                    norm_weight: vector_control("gdp_o_norm.weight")?,
                    a_log: vector_control("gdp_a_log.weight")?, dt_bias: vector_control("gdp_dt_bias.weight")?,
                }));
            }
            if block.mixer == '*' {
                let kv_width = config.num_key_value_heads * config.head_dim;
                attention.push(Some(AttnState {
                    q: gpu.zeros(config.num_attention_heads * config.head_dim)?,
                    k: gpu.zeros(kv_width)?, v: gpu.zeros(kv_width)?,
                    out: gpu.zeros(config.num_attention_heads * config.head_dim)?,
                    cache_k: gpu.zeros(context * kv_width)?, cache_v: gpu.zeros(context * kv_width)?,
                }));
            } else { attention.push(None); }
        }
        Ok(Self {
            residual,
            normalized,
            f16_input,
            projection,
            moe_router,
            expert_ids,
            expert_weights,
            moe_latent,
            moe_hidden,
            moe_y,
            moe_acc,
            moe_shared_hidden,
            moe_shared_out,
            moe_main_out,
            gdp,
            attention,
            graphs: (0..weights.blocks.len()).map(|_| None).collect(),
            position: 0,
            cache_mode,
        })
    }

    pub fn snapshot(&self, gpu: &Gpu, weights: &Weights, context: usize) -> Result<Self> {
        let mut out = Self::new(gpu, weights, context, self.cache_mode)?;
        macro_rules! copy {
            ($name:ident) => { gpu.copy(&self.$name, &mut out.$name)?; };
        }
        copy!(residual);
        copy!(normalized);
        copy!(f16_input);
        copy!(projection);
        copy!(moe_router);
        copy!(expert_ids);
        copy!(expert_weights);
        copy!(moe_latent);
        copy!(moe_hidden);
        copy!(moe_y);
        copy!(moe_acc);
        copy!(moe_shared_hidden);
        copy!(moe_shared_out);
        copy!(moe_main_out);
        out.position = self.position;
        for (source, target) in self.gdp.iter().zip(out.gdp.iter_mut()) {
            let (Some(source), Some(target)) = (source, target.as_mut()) else { continue; };
            macro_rules! copy_gdp {
                ($name:ident) => { gpu.copy(&source.$name, &mut target.$name)?; };
            }
            copy_gdp!(recurrent);
            copy_gdp!(q_history);
            copy_gdp!(k_history);
            copy_gdp!(v_history);
            copy_gdp!(q_conv);
            copy_gdp!(k_conv);
            copy_gdp!(v_conv);
            copy_gdp!(q);
            copy_gdp!(k);
            copy_gdp!(v);
            copy_gdp!(q_raw);
            copy_gdp!(k_raw);
            copy_gdp!(v_raw);
            copy_gdp!(decay);
            copy_gdp!(beta);
            copy_gdp!(gate);
            copy_gdp!(output);
            copy_gdp!(norm_weight);
            copy_gdp!(a_log);
            copy_gdp!(dt_bias);
        }
        for (source, target) in self.attention.iter().zip(out.attention.iter_mut()) {
            let (Some(source), Some(target)) = (source, target.as_mut()) else { continue; };
            macro_rules! copy_attn {
                ($name:ident) => { gpu.copy(&source.$name, &mut target.$name)?; };
            }
            copy_attn!(q);
            copy_attn!(k);
            copy_attn!(v);
            copy_attn!(out);
            copy_attn!(cache_k);
            copy_attn!(cache_v);
        }
        Ok(out)
    }
}
