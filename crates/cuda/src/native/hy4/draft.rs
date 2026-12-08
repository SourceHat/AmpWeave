//! DFly2's attention projections use the target's indexed pages in place.
use super::{AttentionWeights, AttentionWorkspace, DraftSpan, Q8Cache};
use crate::native::Gpu;
use ampweave_core::{hy4::Draft, model::Dtype};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

type Bf = CudaSlice<u16>;

// Short target decode and trial batches use the same BF16 GEMM shape.
pub(super) const VERIFY_ROWS: usize = 16;

mod moe;
pub use super::attention::correction::{CorrectionWorkspace, Corrector};
pub use moe::{BlockMlp, MlpWorkspace};

pub struct BlockAttention {
    attention: AttentionWeights,
    input_norm: Bf,
    hidden: usize,
    max_keys: usize,
    block: usize,
    eps: f32,
}

pub struct BlockWorkspace {
    attention: AttentionWorkspace,
    normalized: Bf,
    rows: usize,
}

impl BlockAttention {
    pub fn load(g: &Gpu, draft: &Draft, block: usize) -> Result<Self> {
        let config = &draft.config;
        ensure!(block < config.num_hidden_layers, "invalid HY4 draft layer");
        let name = format!("model.layers.{block}.input_layernorm.weight");
        draft
            .weights
            .require(&name, Dtype::Bf16, &[config.hidden_size])?;
        Ok(Self {
            attention: AttentionWeights::load_draft(g, &draft.weights, config, block)?,
            input_norm: g.upload(&draft.weights.read_u16(&name)?)?,
            hidden: config.hidden_size,
            max_keys: config.target_index_topk + config.block_size,
            block: config.block_size,
            eps: config.rms_norm_eps,
        })
    }

    pub fn workspace(&self, g: &Gpu, requests: usize) -> Result<BlockWorkspace> {
        ensure!(
            (1..=64).contains(&requests),
            "invalid HY4 draft concurrency"
        );
        let rows = requests * self.block;
        Ok(BlockWorkspace {
            attention: self.attention.workspace(g, rows, self.max_keys)?,
            normalized: unsafe { g.overwritten(rows * self.hidden)? },
            rows,
        })
    }

    pub fn forward(
        &self,
        g: &Gpu,
        w: &mut BlockWorkspace,
        hidden: &mut Bf,
        cache: &Q8Cache,
        spans: &[DraftSpan<'_>],
    ) -> Result<()> {
        let rows = spans.iter().map(|s| s.positions.len()).sum::<usize>();
        ensure!(
            (1..=w.rows).contains(&rows)
                && spans
                    .iter()
                    .all(|s| (1..=self.block).contains(&s.positions.len()))
                && hidden.len() >= rows * self.hidden,
            "invalid HY4 draft attention batch"
        );
        g.norm(
            hidden,
            &self.input_norm,
            &mut w.normalized,
            rows,
            self.eps,
            false,
        )?;
        let branch = self
            .attention
            .project(g, &mut w.attention, &w.normalized, rows)?
            .attend_draft(cache, spans)?;
        g.elementwise(hidden, branch, rows * self.hidden, false, false)
    }
}
