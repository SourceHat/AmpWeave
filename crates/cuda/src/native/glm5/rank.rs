//! Resident consecutive transformer layers on one CUDA owner. Only the FP32
//! residual stream crosses a rank boundary, never the attention state.
use super::{
    super::Gpu,
    layer::{Layer, LayerState, Observed, Plan, Workspace},
    recurrent, sparse,
};
use ampweave_core::{
    ampweave::PAGE,
    glm5::{Attention, Checkpoint},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{collections::BTreeMap, ops::Range};

#[derive(Clone, Copy)]
pub struct Limits {
    pub batch_rows: usize,
    pub recurrent_slots: usize,
    pub page_tokens: usize,
    pub cache_precision: sparse::Precision,
    pub packed_projections: bool,
}

#[derive(Clone, Copy)]
pub struct Sequence<'a> {
    pub pages: &'a [u32],
    pub base: usize,
    pub rows: usize,
    pub slot: usize,
    pub reset: bool,
    pub checkpoints: Option<usize>,
}

struct LocalLayer {
    index: usize,
    layer: Layer,
    state: LayerState,
    workspace: usize,
}

pub struct Rank {
    layers: Vec<LocalLayer>,
    workspaces: Vec<Workspace>,
    limits: Limits,
    width: usize,
    sparse: bool,
}

pub struct TracePoint {
    pub layer: usize,
    pub site: &'static str,
    pub width: usize,
    pub values: Vec<f32>,
}

impl Rank {
    pub fn load(gpu: &Gpu, pack: &Checkpoint, range: Range<usize>, limits: Limits) -> Result<Self> {
        ensure!(
            !range.is_empty()
                && range.end <= pack.text.num_hidden_layers
                && (1..=4096).contains(&limits.batch_rows)
                && (1..=32).contains(&limits.recurrent_slots)
                && limits.page_tokens > 0
                && limits.page_tokens.is_multiple_of(PAGE),
            "invalid GLM5 rank limits"
        );
        let mut rank = Self {
            layers: Vec::with_capacity(range.len()),
            workspaces: Vec::new(),
            limits,
            width: pack.text.hc_mult * pack.text.hidden_size,
            sparse: false,
        };
        let mut by_shape = BTreeMap::new();
        for i in range {
            let layer =
                Layer::load(gpu, pack, i).with_context(|| format!("load GLM5 layer {i}"))?;
            rank.sparse |= pack.text.layer_types[i] == Attention::DeepseekSparseAttention;
            let key = layer.workspace_key(limits.batch_rows, limits.packed_projections);
            let workspace = if let Some(&index) = by_shape.get(&key) {
                index
            } else {
                let index = rank.workspaces.len();
                rank.workspaces.push(layer.workspace(
                    gpu,
                    limits.batch_rows,
                    limits.packed_projections,
                )?);
                by_shape.insert(key, index);
                index
            };
            let state = layer.state(
                gpu,
                limits.recurrent_slots,
                limits.page_tokens,
                limits.cache_precision,
            )?;
            rank.layers.push(LocalLayer {
                index: i,
                layer,
                state,
                workspace,
            });
        }
        Ok(rank)
    }

    pub fn workspace_count(&self) -> usize {
        self.workspaces.len()
    }

    pub fn forward(
        &mut self,
        gpu: &Gpu,
        streams: &mut CudaSlice<f32>,
        sequences: &[Sequence<'_>],
    ) -> Result<()> {
        self.forward_observed(gpu, streams, sequences, |_, _, _, _, _| Ok(()))
    }

    fn forward_observed(
        &mut self,
        gpu: &Gpu,
        streams: &mut CudaSlice<f32>,
        sequences: &[Sequence<'_>],
        mut observe: impl FnMut(usize, &'static str, usize, usize, Observed<'_>) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            (1..=32).contains(&sequences.len()),
            "invalid GLM5 rank batch count"
        );
        let mut start = 0usize;
        let mut recurrent = Vec::with_capacity(sequences.len());
        for seq in sequences {
            let end = start
                .checked_add(seq.rows)
                .context("GLM5 rank row overflow")?;
            ensure!(
                seq.rows > 0
                    && seq.slot < self.limits.recurrent_slots
                    && end <= self.limits.batch_rows
                    && end <= streams.len() / self.width,
                "GLM5 rank batch exceeds reserved capacity"
            );
            recurrent.push(recurrent::Sequence {
                rows: start..end,
                slot: seq.slot,
                reset: seq.reset,
                checkpoints: seq.checkpoints,
            });
            start = end;
        }
        let sparse = if self.sparse {
            let slices = sequences
                .iter()
                .map(|s| sparse::Sequence {
                    pages: s.pages,
                    base: s.base,
                    rows: s.rows,
                    slot: s.slot,
                    reset: s.reset,
                })
                .collect::<Vec<_>>();
            Some(sparse::Batch::new(gpu, self.limits.page_tokens, &slices)?)
        } else {
            None
        };
        for local in &mut self.layers {
            let plan = match &local.state {
                LayerState::Recurrent(_) => Plan::Recurrent(&recurrent),
                LayerState::Sparse(_) => {
                    Plan::Sparse(sparse.as_ref().context("GLM5 sparse plan is missing")?)
                }
            };
            local.layer.forward_observed(
                gpu,
                &mut self.workspaces[local.workspace],
                &mut local.state,
                streams,
                plan,
                |site, width, value| observe(local.index, site, start, width, value),
            )?;
        }
        Ok(())
    }

    /// Capture only the final queried row after each layer for a parity probe.
    pub fn trace_last_row(
        &mut self,
        gpu: &Gpu,
        streams: &mut CudaSlice<f32>,
        sequences: &[Sequence<'_>],
    ) -> Result<Vec<(usize, Vec<f32>)>> {
        let mut trace = Vec::with_capacity(self.layers.len());
        self.forward_observed(
            gpu,
            streams,
            sequences,
            |layer, site, rows, width, value| {
                if site == "output"
                    && let Observed::Float(value) = value
                {
                    let last = value.slice((rows - 1) * width..rows * width);
                    trace.push((layer, gpu.stream.clone_dtoh(&last)?));
                }
                Ok(())
            },
        )?;
        Ok(trace)
    }

    /// Capture the active rows of this small operator probe. The caller owns
    /// the trace in memory; the serving path does not use it.
    pub fn trace_rows(
        &mut self,
        gpu: &Gpu,
        streams: &mut CudaSlice<f32>,
        sequences: &[Sequence<'_>],
    ) -> Result<Vec<TracePoint>> {
        ensure!(
            sequences.iter().map(|s| s.rows).sum::<usize>() <= 8,
            "GLM5 probe exceeds eight rows"
        );
        let mut trace = Vec::with_capacity(self.layers.len() * 8);
        self.forward_observed(
            gpu,
            streams,
            sequences,
            |layer, site, rows, width, value| {
                trace.push(TracePoint {
                    layer,
                    site,
                    width,
                    values: match value {
                        Observed::Float(value) => {
                            gpu.stream.clone_dtoh(&value.slice(..rows * width))?
                        }
                        Observed::Half(value) => gpu
                            .stream
                            .clone_dtoh(&value.slice(..rows * width))?
                            .into_iter()
                            .map(|word| half::f16::from_bits(word).to_f32())
                            .collect(),
                    },
                });
                Ok(())
            },
        )?;
        Ok(trace)
    }

    pub fn copy_recurrent(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        for local in &mut self.layers {
            if let LayerState::Recurrent(state) = &mut local.state {
                state.copy_slot(gpu, from, to)?;
            }
        }
        Ok(())
    }

    pub(super) fn restore_prefix(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        for local in &mut self.layers {
            match &mut local.state {
                LayerState::Recurrent(state) => state.copy_slot(gpu, from, to)?,
                // The scheduler only shares full pages. A restored prefix has
                // no unfinished index group, irrespective of the last slot owner.
                LayerState::Sparse(cache) => cache.forget_tail(to)?,
            }
        }
        Ok(())
    }
}
