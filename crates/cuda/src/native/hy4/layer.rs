//! A HY4 target block, from the optional Engram residual through both iHC branches.
use super::{
    AttentionWeights, AttentionWorkspace, CompressedCache, CompressedIndexer, DenseMlp,
    DenseWorkspace, Engram, EngramInput, EngramWorkspace, ExpertWorkspace, Experts, IndexWorkspace,
    IndexedSelection, LatentMlp, LatentWorkspace, Mixer, Q8Cache, Site, SlidingCache, StagedIndex,
    StagedSliding, UploadedSliding, Workspace, index::DeferredIndex,
};
use crate::native::Gpu;
use ampweave_core::{
    deepseek::WindowShape,
    hy4::{Attention, Checkpoint, Mlp},
    model::Dtype,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

type Words = CudaSlice<u16>;

#[expect(clippy::large_enum_variant)]
enum FeedForward {
    Dense(DenseMlp),
    Routed { latent: LatentMlp, experts: Experts },
}

struct RoutedWorkspace {
    latent: LatentWorkspace,
    experts: ExpertWorkspace,
}

pub struct DecoderLayer {
    layer: usize,
    context: usize,
    hidden: usize,
    streams: usize,
    window: usize,
    eps: f32,
    attn: AttentionWeights,
    index: Option<CompressedIndexer>,
    mixers: [Mixer; 2],
    norms: [Words; 2],
    engram: Option<Engram>,
    ffn: FeedForward,
}

pub struct DecoderWorkspace {
    rows: usize,
    preserve_lane_math: bool,
    mix: Workspace,
    norm: Words,
    indexed: Option<AttentionWorkspace>,
    sliding: Option<AttentionWorkspace>,
    index: Option<IndexWorkspace>,
    engram: Option<EngramWorkspace>,
    dense: Option<DenseWorkspace>,
    routed: Option<RoutedWorkspace>,
}

impl DecoderWorkspace {
    pub(super) fn set_preserve_lane_math(&mut self, preserve: bool) {
        self.preserve_lane_math = preserve;
    }

    pub(super) fn set_attention_read_geometry(
        &mut self,
        limit: Option<std::num::NonZeroUsize>,
        serial_keys: bool,
        stable_reads: bool,
    ) {
        for workspace in [&mut self.indexed, &mut self.sliding].into_iter().flatten() {
            workspace.set_query_tile_limit(limit);
            workspace.set_serial_key_widths(serial_keys);
            workspace.set_stable_reads(stable_reads);
        }
    }
}

enum Cache {
    Sliding(SlidingCache),
    Indexed { kv: Q8Cache, index: CompressedCache },
}

pub struct DecoderCache {
    layer: usize,
    cache: Cache,
}

#[derive(Clone, Copy)]
pub enum DecoderAttention<'a, 'batch> {
    Sliding(&'batch UploadedSliding<'a, 'batch>),
    Indexed {
        plan: &'batch super::UploadedIndex<'a>,
        state_slots: &'a [usize],
    },
}

#[derive(Clone, Copy)]
pub struct DecoderInput<'a, 'batch> {
    pub attention: DecoderAttention<'a, 'batch>,
    /// Token IDs and lookbehind are available for text chunks. When omitted
    /// (for example a vision-only embedding span), Engram does not run.
    pub tokens: Option<&'a [EngramInput<'a>]>,
}

pub enum StagedLayer<'a, 'w> {
    Sliding(StagedSliding<'a, 'a>),
    Indexed(StagedIndex<'a, 'w>),
}

pub(super) enum DeferredLayer<'a> {
    Sliding(&'a Gpu, StagedSliding<'a, 'a>),
    Indexed(DeferredIndex<'a>),
}

impl<'a> StagedLayer<'a, '_> {
    pub fn commit(self, g: &Gpu, accepted: &[usize]) -> Result<()> {
        match self {
            Self::Sliding(staged) => staged.commit(g, accepted),
            Self::Indexed(staged) => staged.commit(accepted),
        }
    }

    pub(super) fn defer(
        self,
        g: &'a Gpu,
        capture: bool,
    ) -> Result<(DeferredLayer<'a>, Option<IndexedSelection>)> {
        Ok(match self {
            Self::Sliding(staged) => (DeferredLayer::Sliding(g, staged), None),
            Self::Indexed(staged) => {
                let (trial, selection) = staged.defer(capture)?;
                (DeferredLayer::Indexed(trial), selection)
            }
        })
    }
}

impl DeferredLayer<'_> {
    pub(super) fn commit(self, accepted: &[usize]) -> Result<()> {
        match self {
            Self::Sliding(g, state) => {
                g.ctx.bind_to_thread()?;
                state.commit(g, accepted)
            }
            Self::Indexed(state) => state.commit(accepted),
        }
    }
}

impl DecoderLayer {
    pub fn load(g: &Gpu, checkpoint: &Checkpoint, layer: usize) -> Result<Self> {
        let t = &checkpoint.text;
        let archive = &checkpoint.weights;
        let kind = *t
            .layer_types
            .get(layer)
            .context("HY4 layer outside trunk")?;
        let norm = |suffix| -> Result<_> {
            let name = format!("model.layers.{layer}.{suffix}.weight");
            archive.require(&name, Dtype::Bf16, &[t.hidden_size])?;
            g.upload(&archive.read_u16(&name)?)
        };
        let index = (kind == Attention::DeepseekSparseAttention)
            .then(|| CompressedIndexer::load(g, archive, t, layer))
            .transpose()?;
        let engram = checkpoint
            .engram
            .layers
            .contains_key(&layer)
            .then(|| Engram::load(g, checkpoint, layer))
            .transpose()?;
        let ffn = match t
            .mlp_layer_types
            .get(layer)
            .context("missing HY4 MLP kind")?
        {
            Mlp::Dense => FeedForward::Dense(DenseMlp::load(g, archive, t, layer)?),
            Mlp::Sparse => FeedForward::Routed {
                latent: LatentMlp::load(g, archive, t, layer)?,
                experts: Experts::load(g, checkpoint, layer)?,
            },
        };
        Ok(Self {
            layer,
            context: t.max_position_embeddings,
            hidden: t.hidden_size,
            streams: t.hc_mult,
            window: t.sliding_window,
            eps: t.rms_norm_eps,
            attn: AttentionWeights::load(g, archive, t, layer)?,
            index,
            mixers: [
                Mixer::load(g, archive, t, Site::Attention(layer))?,
                Mixer::load(g, archive, t, Site::Mlp(layer))?,
            ],
            norms: [norm("input_layernorm")?, norm("post_attention_layernorm")?],
            engram,
            ffn,
        })
    }

    pub fn workspace(&self, g: &Gpu, rows: usize, keys: usize) -> Result<DecoderWorkspace> {
        Self::shared_workspace(g, std::slice::from_ref(self), rows, keys, keys)
    }

    pub(super) fn shared_workspace(
        g: &Gpu,
        layers: &[Self],
        rows: usize,
        indexed_keys: usize,
        sliding_keys: usize,
    ) -> Result<DecoderWorkspace> {
        let first = layers.first().context("missing HY4 workspace layers")?;
        ensure!(
            layers
                .iter()
                .all(|op| (op.hidden, op.streams) == (first.hidden, first.streams)),
            "incompatible HY4 layers for shared scratch"
        );
        let indexed = layers.iter().find(|op| op.index.is_some());
        let sliding = layers.iter().find(|op| op.index.is_none());
        let dense = layers
            .iter()
            .find_map(|op| match &op.ffn {
                FeedForward::Dense(w) => Some(w.workspace(g, rows)),
                _ => None,
            })
            .transpose()?;
        let routed = layers
            .iter()
            .find_map(|op| match &op.ffn {
                FeedForward::Routed { latent, experts } => Some((latent, experts)),
                _ => None,
            })
            .map(|(latent, experts)| -> Result<_> {
                Ok(RoutedWorkspace {
                    latent: latent.workspace(g, rows)?,
                    experts: experts.workspace(g, rows)?,
                })
            })
            .transpose()?;
        Ok(DecoderWorkspace {
            rows,
            preserve_lane_math: false,
            dense,
            routed,
            mix: first.mixers[0].workspace(g, rows)?,
            norm: unsafe { g.overwritten(rows * first.hidden)? },
            indexed: indexed
                .map(|op| op.attn.workspace(g, rows, indexed_keys))
                .transpose()?,
            sliding: sliding
                .map(|op| op.attn.workspace(g, rows, sliding_keys))
                .transpose()?,
            index: indexed
                .and_then(|op| op.index.as_ref())
                .map(|w| w.workspace(g, rows))
                .transpose()?,
            engram: layers
                .iter()
                .find_map(|op| op.engram.as_ref())
                .map(|w| w.workspace(g, rows))
                .transpose()?,
        })
    }

    pub fn cache(&self, g: &Gpu, pool: usize, window: WindowShape) -> Result<DecoderCache> {
        ensure!(
            window.context() <= self.context && window.width() == self.window.min(window.context()),
            "HY4 decoder cache context or window does not match the model"
        );
        let cache = if let Some(index) = &self.index {
            Cache::Indexed {
                kv: Q8Cache::new(g, pool)?,
                index: index.cache(g, pool, window.slots())?,
            }
        } else {
            Cache::Sliding(SlidingCache::new(g, window)?)
        };
        Ok(DecoderCache {
            layer: self.layer,
            cache,
        })
    }

    /// Execute the layer on a ragged batch. The caller chooses the accepted
    /// prefix only after the target scores are available.
    pub fn stage<'b, 'w>(
        &self,
        g: &'b Gpu,
        w: &'w mut DecoderWorkspace,
        cache: &'b mut DecoderCache,
        streams: &mut Words,
        input: DecoderInput<'b, '_>,
    ) -> Result<StagedLayer<'b, 'w>> {
        self.stage_observed(g, w, cache, streams, input, |_, _, _| Ok(()))
    }

    pub(super) fn stage_observed<'b, 'w>(
        &self,
        g: &'b Gpu,
        w: &'w mut DecoderWorkspace,
        cache: &'b mut DecoderCache,
        streams: &mut Words,
        input: DecoderInput<'b, '_>,
        mut observe: impl FnMut(&'static str, &Words, usize) -> Result<()>,
    ) -> Result<StagedLayer<'b, 'w>> {
        let rows = input.rows()?;
        let residual_width = self.hidden * self.streams;
        ensure!(
            cache.layer == self.layer
                && (1..=w.rows).contains(&rows)
                && rows <= streams.len() / residual_width,
            "HY4 decoder workspace or rows do not match the layer"
        );
        let counts = if w.preserve_lane_math {
            input.lane_rows()
        } else {
            Vec::new()
        };
        let lanes = if counts.len() > 1 {
            counts.as_slice()
        } else {
            &[]
        };
        if let Some(engram) = &self.engram
            && let Some(tokens) = input.tokens
        {
            engram.inject_lanes(
                g,
                w.engram.as_mut().context("missing HY4 Engram workspace")?,
                streams,
                tokens,
                lanes,
            )?;
            observe("engram", streams, residual_width)?;
        }
        g.norm(
            self.mixers[0].mix(g, &mut w.mix, streams, rows)?,
            &self.norms[0],
            &mut w.norm,
            rows,
            self.eps,
            false,
        )?;
        observe("attention_norm", &w.norm, self.hidden)?;
        let scratch = if self.index.is_some() {
            &mut w.indexed
        } else {
            &mut w.sliding
        };
        let projected = self.attn.project_lanes(
            g,
            scratch.as_mut().context("missing HY4 attention scratch")?,
            &w.norm,
            rows,
            lanes,
        )?;
        projected.observe_projections(&mut observe)?;
        let (pending, output) = match (&mut cache.cache, input.attention) {
            (Cache::Sliding(cache), DecoderAttention::Sliding(batch)) => {
                let (stage, output) = cache.stage(batch, projected)?;
                (StagedLayer::Sliding(stage), output)
            }
            (Cache::Indexed { kv, index }, DecoderAttention::Indexed { plan, state_slots }) => {
                let stage = self
                    .index
                    .as_ref()
                    .context("missing HY4 indexer")?
                    .stage_lanes(
                        g,
                        w.index.as_mut().context("missing HY4 index workspace")?,
                        index,
                        plan,
                        state_slots,
                        &w.norm,
                        projected.query_residual(),
                        lanes,
                    )?;
                let output = projected.attend_indexed(kv, stage.selection())?;
                (StagedLayer::Indexed(stage), output)
            }
            _ => anyhow::bail!("wrong attention plan for HY4 decoder layer"),
        };
        observe("attention", output, self.hidden)?;
        self.mixers[0].inject(g, &mut w.mix, streams, output, rows)?;
        observe("attention_residual", streams, residual_width)?;
        g.norm(
            self.mixers[1].mix(g, &mut w.mix, streams, rows)?,
            &self.norms[1],
            &mut w.norm,
            rows,
            self.eps,
            false,
        )?;
        observe("mlp_norm", &w.norm, self.hidden)?;
        let output = match &self.ffn {
            FeedForward::Dense(weights) => weights.forward_lanes(
                g,
                w.dense.as_mut().context("missing HY4 dense scratch")?,
                &w.norm,
                rows,
                lanes,
            )?,
            FeedForward::Routed { latent, experts } => {
                let work = w.routed.as_mut().context("missing HY4 expert scratch")?;
                latent.forward_lanes(g, &mut work.latent, &w.norm, rows, lanes, |r, out| {
                    experts.forward(g, &mut work.experts, r, out)
                })?
            }
        };
        observe("mlp", output, self.hidden)?;
        self.mixers[1].inject(g, &mut w.mix, streams, output, rows)?;
        observe("residual", streams, residual_width)?;
        Ok(pending)
    }
}

impl DecoderCache {
    pub(super) fn kv(&self) -> &Q8Cache {
        match &self.cache {
            Cache::Indexed { kv, .. } => kv,
            Cache::Sliding(state) => state.kv(),
        }
    }

    pub(super) fn indexed_kv(&self) -> Option<&Q8Cache> {
        match &self.cache {
            Cache::Indexed { kv, .. } => Some(kv),
            Cache::Sliding(_) => None,
        }
    }
    pub fn position(&self, slot: usize) -> Option<usize> {
        match &self.cache {
            Cache::Sliding(state) => state.position(slot),
            Cache::Indexed { index, .. } => index.position(slot),
        }
    }

    pub fn reset(&mut self, slot: usize) -> Result<()> {
        match &mut self.cache {
            Cache::Sliding(state) => state.reset(slot),
            Cache::Indexed { index, .. } => index.restore_page_prefix(slot, 0),
        }
    }

    /// Preserve the sliding suffix. The scheduler keeps complete indexed
    /// pages resident and shares those immutable pages with the destination.
    pub fn fork_prefix(&mut self, g: &Gpu, src: usize, dst: usize, tokens: usize) -> Result<()> {
        ensure!(
            src != dst && self.position(src) == Some(tokens),
            "invalid HY4 prefix source"
        );
        match &mut self.cache {
            Cache::Sliding(state) => state.fork(g, src, dst),
            Cache::Indexed { index, .. } => index.restore_page_prefix(dst, tokens),
        }
    }
}

impl DecoderInput<'_, '_> {
    fn lane_rows(self) -> Vec<usize> {
        match self.attention {
            DecoderAttention::Sliding(batch) => {
                batch.plan().sequences().iter().map(|s| s.rows).collect()
            }
            DecoderAttention::Indexed { plan, .. } => plan
                .batch()
                .sequences()
                .iter()
                .map(|s| s.positions.len())
                .collect(),
        }
    }

    fn rows(self) -> Result<usize> {
        let (count, rows) = match self.attention {
            DecoderAttention::Sliding(batch) => {
                let plan = batch.plan();
                (plan.sequences().len(), plan.positions().len())
            }
            DecoderAttention::Indexed { plan, state_slots } => {
                let plan = plan.batch();
                ensure!(
                    state_slots.len() == plan.sequences().len(),
                    "HY4 indexed sequence slots do not match the batch"
                );
                (plan.sequences().len(), plan.rows())
            }
        };
        if let Some(tokens) = self.tokens {
            ensure!(
                tokens.len() == count,
                "HY4 Engram and attention sequences differ"
            );
            for (i, t) in tokens.iter().enumerate() {
                let (start, count) = match self.attention {
                    DecoderAttention::Sliding(batch) => {
                        let s = batch.plan().sequences()[i];
                        (s.start, s.rows)
                    }
                    DecoderAttention::Indexed { plan, .. } => {
                        let s = plan.batch().sequences()[i];
                        (s.start, s.positions.len())
                    }
                };
                ensure!(
                    t.start == start && t.tokens.len() == count,
                    "HY4 Engram rows do not match their attention sequence"
                );
            }
        }
        Ok(rows)
    }
}
