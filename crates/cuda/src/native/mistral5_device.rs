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

pub struct RequestState {
    pub residual: CudaSlice<f32>,
    pub normalized: CudaSlice<f32>,
    pub f16_input: CudaSlice<u16>,
    pub projection: CudaSlice<f32>,
    pub moe_router: CudaSlice<f32>,
    pub moe_latent: CudaSlice<f32>,
    pub moe_hidden: CudaSlice<f32>,
    pub moe_y: CudaSlice<f32>,
    pub moe_acc: CudaSlice<f32>,
    pub moe_shared_hidden: CudaSlice<f32>,
    pub moe_shared_out: CudaSlice<f32>,
    pub moe_main_out: CudaSlice<f32>,
    pub gdp: Vec<Option<GdpState>>,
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
        let moe_latent = gpu.zeros(config.expert_latent_dim)?;
        let moe_hidden = gpu.zeros(
            weights
                .blocks
                .iter()
                .filter_map(|b| b.expert_up.as_ref())
                .flat_map(|bank| bank.iter())
                .map(|m| m.output())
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
        for block in &weights.blocks {
            if block.mixer != 'M' {
                gdp.push(None);
                continue;
            }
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
                q: gpu.zeros(qdim)?,
                k: gpu.zeros(kdim)?,
                v: gpu.zeros(vdim)?,
                q_raw: gpu.zeros(qdim)?,
                k_raw: gpu.zeros(kdim)?,
                v_raw: gpu.zeros(vdim)?,
                decay: gpu.zeros(config.gdp_v_heads)?,
                beta: gpu.zeros(config.gdp_v_heads * config.gdp_num_householder)?,
                gate: gpu.zeros(config.gdp_v_heads * config.gdp_v_head_dim)?,
                output: gpu.zeros(config.gdp_v_heads * config.gdp_v_head_dim)?,
                norm_weight: vector_control("gdp_o_norm.weight")?,
                a_log: vector_control("gdp_a_log.weight")?,
                dt_bias: vector_control("gdp_dt_bias.weight")?,
            }));
        }
        Ok(Self {
            residual,
            normalized,
            f16_input,
            projection,
            moe_router,
            moe_latent,
            moe_hidden,
            moe_y,
            moe_acc,
            moe_shared_hidden,
            moe_shared_out,
            moe_main_out,
            gdp,
            graphs: (0..weights.blocks.len()).map(|_| None).collect(),
            position: 0,
            cache_mode,
        })
    }
}
