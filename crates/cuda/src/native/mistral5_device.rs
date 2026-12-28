//! Device-owned state for the native Mistral executor.
//!
//! Live requests own append-only attention history. Prefix checkpoints retain
//! their original owner and copy only the recurrent state which changes in place.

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
    pub cache_k: CudaSlice<u8>,
    pub cache_v: CudaSlice<u8>,
    pub idx_key: CudaSlice<u8>,
    pub idx_key_norm: CudaSlice<f32>,
    pub idx_query_norm: CudaSlice<f32>,
    pub idx_query: CudaSlice<f32>,
    pub idx_weights: CudaSlice<f32>,
    pub idx_scores: CudaSlice<f32>,
    pub idx_selected: CudaSlice<i32>,
}

pub struct RequestState {
    /// Persistent token/embedding buffers avoid a device allocation on every
    /// decode step. The scheduler reuses a request state across the whole turn.
    pub token_ids: CudaSlice<i32>,
    pub residual: CudaSlice<f32>,
    pub residual_before_mixer: CudaSlice<f32>,
    pub normalized: CudaSlice<f32>,
    pub f16_input: CudaSlice<u16>,
    pub project_input: CudaSlice<f32>,
    pub q8_scratch: CudaSlice<u8>,
    pub projection: CudaSlice<f32>,
    pub moe_router: CudaSlice<f32>,
    pub expert_ids: CudaSlice<i32>,
    pub expert_weights: CudaSlice<f32>,
    pub moe_latent: CudaSlice<f32>,
    pub moe_hidden: CudaSlice<f32>,
    pub pick_scores: CudaSlice<f32>,
    pub pick_indices: CudaSlice<i32>,
    pub pick_id: CudaSlice<i32>,
    pub moe_acc: CudaSlice<f32>,
    pub moe_shared_hidden: CudaSlice<f32>,
    pub moe_shared_out: CudaSlice<f32>,
    pub moe_main_out: CudaSlice<f32>,
    pub gdp: Vec<Option<GdpState>>,
    pub attention: Vec<Option<AttnState>>,
    pub graphs: Vec<Option<CudaGraph>>,
    pub sand_window: Vec<u32>,
    pub draft_position: usize,
    pub position: usize,
    pub capacity: usize,
    pub cache_mode: CacheMode,
}

pub(super) struct Checkpoint {
    position: usize,
    sand_window: Vec<u32>,
    recurrent: Vec<[CudaSlice<f32>; 4]>,
}

impl RequestState {
    pub fn new(
        gpu: &Gpu,
        weights: &Weights,
        context: usize,
        cache_mode: CacheMode,
    ) -> Result<Self> {
        let config = &weights.config;
        let hidden = config.hidden_size;
        let token_ids = gpu.zeros(1)?;
        let residual = gpu.zeros(hidden * config.wide_residual_count)?;
        let residual_before_mixer = gpu.zeros(hidden * config.wide_residual_count)?;
        let normalized = gpu.zeros(hidden)?;
        let max_input = weights
            .blocks
            .iter()
            .flat_map(|b| b.matrices.values())
            .chain(weights.mtp.iter().flat_map(|b| b.matrices.values()))
            .map(|m| m.input())
            .max()
            .unwrap_or(hidden)
            .max(hidden);
        let f16_input = gpu.zeros(max_input)?;
        let project_input = gpu.zeros(max_input)?;
        let q8_scratch = gpu.zeros::<u8>((max_input / 32 + 1) * 48)?;
        let projection = gpu.zeros(
            weights
                .blocks
                .iter()
                .flat_map(|b| b.matrices.values())
                .chain(weights.mtp.iter().flat_map(|b| b.matrices.values()))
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
                .unwrap_or(config.expert_used_count * config.expert_intermediate_size),
        )?;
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
        for block in weights.blocks.iter().chain(weights.mtp.iter()) {
            if block.mixer != 'M' {
                gdp.push(None);
            } else {
                let qdim = config.gdp_qk_heads * config.gdp_qk_head_dim;
                let kdim =
                    config.gdp_qk_heads * config.gdp_num_householder * config.gdp_qk_head_dim;
                let vdim = config.gdp_v_heads * config.gdp_num_householder * config.gdp_v_head_dim;
                let history = config.gdp_conv_kernel.saturating_sub(1);
                let block_index = gdp.len();
                let block = &weights.blocks[block_index];
                let dense_control = |name: &str| -> Result<CudaSlice<f32>> {
                    let values = block.matrix(name)?.dense_f32(gpu)?;
                    Ok(gpu.upload(&values)?)
                };
                let vector_control =
                    |name: &str| -> Result<CudaSlice<f32>> { Ok(gpu.upload(block.vector(name)?)?) };
                ensure!(context > 0);
                gdp.push(Some(GdpState {
                    recurrent: gpu.zeros(
                        config.gdp_v_heads * config.gdp_qk_head_dim * config.gdp_v_head_dim,
                    )?,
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
            if block.mixer == '*' {
                let kv_width = config.num_key_value_heads * config.head_dim;
                let idx_width = config.dsa_head_dim.max(1);
                let idx_heads = config.dsa_head_count.max(1);
                let kv_stride = kv_width * cache_mode.kv_bytes() as usize
                    + if cache_mode == CacheMode::Fp8KvFp16Dsa {
                        2
                    } else {
                        0
                    };
                let idx_stride = idx_width * cache_mode.dsa_bytes() as usize;
                attention.push(Some(AttnState {
                    q: gpu.zeros(config.num_attention_heads * config.head_dim)?,
                    k: gpu.zeros(kv_width)?,
                    v: gpu.zeros(kv_width)?,
                    out: gpu.zeros(config.num_attention_heads * config.head_dim)?,
                    cache_k: gpu.zeros(context * kv_stride)?,
                    cache_v: gpu.zeros(context * kv_stride)?,
                    idx_key: gpu.zeros(context * idx_stride)?,
                    idx_key_norm: gpu.zeros(idx_width)?,
                    idx_query_norm: gpu.zeros(hidden)?,
                    idx_query: gpu.zeros(idx_heads * idx_width)?,
                    idx_weights: gpu.zeros(idx_heads)?,
                    idx_scores: gpu.zeros(context)?,
                    idx_selected: gpu.zeros(config.dsa_top_k.max(1))?,
                }));
            } else {
                attention.push(None);
            }
        }
        Ok(Self {
            token_ids,
            residual,
            residual_before_mixer,
            normalized,
            f16_input,
            project_input,
            q8_scratch,
            projection,
            moe_router,
            expert_ids,
            expert_weights,
            moe_latent,
            moe_hidden,
            pick_scores: gpu.zeros(32)?,
            pick_indices: gpu.zeros(32)?,
            pick_id: gpu.zeros(1)?,
            moe_acc,
            moe_shared_hidden,
            moe_shared_out,
            moe_main_out,
            gdp,
            attention,
            graphs: (0..weights.blocks.len()).map(|_| None).collect(),
            sand_window: Vec::new(),
            draft_position: 0,
            position: 0,
            capacity: context,
            cache_mode,
        })
    }

    // Attention is outside the static mixer graphs. Grow its history without
    // changing any pointers captured by the GDP/MoE segments.
    pub fn reserve(&mut self, gpu: &Gpu, needed: usize, limit: usize) -> Result<()> {
        ensure!(needed <= limit, "Mistral context exhausted");
        if needed <= self.capacity {
            return Ok(());
        }
        // Keep aggregate allocation close to the scheduler's page budget when
        // several long sessions grow past a power-of-two boundary together.
        let capacity = needed
            .max(self.capacity + self.capacity.min(16384))
            .min(limit);
        for attn in self.attention.iter_mut().flatten() {
            for store in [&mut attn.cache_k, &mut attn.cache_v, &mut attn.idx_key] {
                let stride = store.len() / self.capacity;
                let mut next = gpu.zeros(capacity * stride)?;
                if self.position > 0 {
                    gpu.copy_view(&store.slice(..self.position * stride), &mut next)?;
                }
                *store = next;
            }
            attn.idx_scores = gpu.zeros(capacity)?;
        }
        self.capacity = capacity;
        Ok(())
    }

    pub(super) fn checkpoint(&self) -> Result<Checkpoint> {
        let recurrent = self
            .gdp
            .iter()
            .flatten()
            .map(|state| -> Result<_> {
                Ok([
                    state.recurrent.try_clone()?,
                    state.q_history.try_clone()?,
                    state.k_history.try_clone()?,
                    state.v_history.try_clone()?,
                ])
            })
            .collect::<Result<_>>()?;
        Ok(Checkpoint {
            position: self.position,
            sand_window: self.sand_window.clone(),
            recurrent,
        })
    }

    pub(super) fn fork(
        &self,
        gpu: &Gpu,
        weights: &Weights,
        context: usize,
        saved: &Checkpoint,
    ) -> Result<Self> {
        ensure!(
            saved.position <= self.position && saved.position <= context,
            "stale Mistral prefix"
        );
        let capacity = (saved.position + 1).next_multiple_of(4096).min(context);
        let mut out = Self::new(gpu, weights, capacity, self.cache_mode)?;
        out.position = saved.position;
        out.sand_window.clone_from(&saved.sand_window);
        for ([state, q, k, v], target) in saved.recurrent.iter().zip(out.gdp.iter_mut().flatten()) {
            gpu.copy(state, &mut target.recurrent)?;
            gpu.copy(q, &mut target.q_history)?;
            gpu.copy(k, &mut target.k_history)?;
            gpu.copy(v, &mut target.v_history)?;
        }
        for (source, target) in self.attention.iter().zip(out.attention.iter_mut()) {
            let (Some(source), Some(target)) = (source, target.as_mut()) else {
                continue;
            };
            for (src, dst) in [
                (&source.cache_k, &mut target.cache_k),
                (&source.cache_v, &mut target.cache_v),
                (&source.idx_key, &mut target.idx_key),
            ] {
                let len = saved.position * (src.len() / self.capacity);
                gpu.copy_view(&src.slice(..len), dst)?;
            }
        }
        Ok(out)
    }
}
