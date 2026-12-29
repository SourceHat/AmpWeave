//! Resident HY4 target stages. Only activations cross a device boundary.
use super::{
    DecoderAttention, DecoderCache, DecoderInput, DecoderLayer, DecoderWorkspace, DraftRecall,
    Embedding, EngramInput, Head, IndexedSelection, PreparedIndex, Q8Cache, SlidingBatch,
    draft::VERIFY_ROWS,
};
use crate::native::{Gpu, glm5::peer};
use ampweave_core::{
    ampweave::PAGE,
    deepseek::{WindowPlan, WindowSequence, WindowShape},
    glm5::placement::{Budget, Stage},
    hy4::{
        Attention, Checkpoint, Draft, DraftConfig,
        index::{IndexedBatch, IndexedSequence},
    },
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet, VecDeque},
    num::NonZeroUsize,
    sync::Arc,
};

mod dfly;
#[cfg(test)]
mod dfly_test;
pub mod diagnostic;

#[derive(Clone, Copy)]
pub struct Settings {
    pub context: usize,
    pub kv_tokens: usize,
    pub state_slots: usize,
    pub batch_rows: usize,
    /// Startup placement allowance for working buffers and allocator overhead.
    pub workspace_bytes: u64,
    pub vram_limit: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Host,
    RequirePeer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    None,
    Last,
    All,
}

pub struct Segment<'a> {
    pub slot: usize,
    pub start: usize,
    pub preceding: &'a [u32],
    pub tokens: &'a [u32],
    pub pages: &'a [u32],
    pub positions: Option<&'a [[u32; 3]]>,
    pub score: Score,
}

struct Rank {
    // The stream and context outlive their own weights and cache.
    layers: Vec<DecoderLayer>,
    caches: Vec<DecoderCache>,
    work: DecoderWorkspace,
    gpu: Gpu,
}

struct DraftAnchor {
    next: usize,
    hidden: CudaSlice<u16>,
    recalls: Vec<DraftRecall>,
}

struct DraftContexts {
    layers: Vec<usize>,
    slots: Vec<Option<Arc<DraftAnchor>>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DecodeReads {
    Grouped,
    SingleQuery,
    SerialGeometry,
}

pub struct Pipeline {
    embed: Embedding,
    head: Head,
    draft: Option<dfly::Runtime>,
    draft_contexts: Option<DraftContexts>,
    ranks: Vec<Rank>,
    plan: Vec<Stage>,
    attention: Vec<Attention>,
    window: WindowShape,
    pool: usize,
    group: usize,
    budget: usize,
    vocab: usize,
    eos: u32,
    model_context: usize,
    lookback: usize,
    transfers: Transfers,
    decode_reads: DecodeReads,
    stable_prefill_reads: bool,
    preserve_prefill_lanes: bool,
}

impl Pipeline {
    pub fn load(
        devices: &[String],
        checkpoint: &Checkpoint,
        settings: Settings,
        transport: Transport,
    ) -> Result<Self> {
        Self::load_drafting(devices, checkpoint, settings, transport, None)
    }

    pub fn load_drafting(
        devices: &[String],
        checkpoint: &Checkpoint,
        settings: Settings,
        transport: Transport,
        draft: Option<(&Draft, usize)>,
    ) -> Result<Self> {
        let t = &checkpoint.text;
        ensure!(
            !devices.is_empty()
                && devices.len() <= t.num_hidden_layers
                && devices.iter().collect::<HashSet<_>>().len() == devices.len()
                && (1..=t.max_position_embeddings).contains(&settings.context)
                && (1..=64).contains(&settings.state_slots)
                && (1..=4096).contains(&settings.batch_rows),
            "invalid HY4 resident settings"
        );
        if let Some((draft, lanes)) = draft {
            ensure!(
                (1..=32).contains(&lanes)
                    && lanes <= settings.state_slots
                    && lanes
                        .checked_mul(draft.config.block_size)
                        .is_some_and(|rows| rows <= settings.batch_rows),
                "HY4 draft lanes do not fit the resident batch"
            );
        }
        let w = t.sliding_window.min(settings.context);
        let window = WindowShape::new(
            w,
            settings.state_slots,
            settings.batch_rows,
            settings.context,
        )?;
        let index_width = (t.compressed_indexer_compress_ratio * t.compressed_indexer_group_topk)
            .min(settings.context);
        let mut devices_open = Vec::with_capacity(devices.len());
        let mut budgets = Vec::with_capacity(devices.len());
        let mut free = Vec::with_capacity(devices.len());
        for id in devices {
            let mut g = Gpu::open_ampweave(id)?;
            g.full_precision_reduction(true)?;
            if draft.is_some() {
                g.set_small_matmul_width(VERIFY_ROWS)?;
            }
            let bytes = g.memory()?.0 as u64;
            free.push(bytes);
            budgets.push(Budget {
                available: settings.vram_limit.map_or(bytes, |cap| bytes.min(cap)),
                fixed: settings.workspace_bytes,
            });
            devices_open.push(g);
        }
        let plan = checkpoint.place_resident_with_draft(
            settings.kv_tokens,
            window,
            draft.map(|(d, _)| d),
            &budgets,
        )?;
        let transfers = Transfers::verify(
            transport,
            &devices_open,
            draft
                .map(|(draft, _)| dfly::links(&draft.config, &plan))
                .transpose()?,
        )?;
        devices_open[0].ctx.bind_to_thread()?;
        let embed = Embedding::load(&devices_open[0], checkpoint)?;
        let last = devices_open.last().unwrap();
        last.ctx.bind_to_thread()?;
        let head = Head::load(last, checkpoint)?;

        let mut ranks = Vec::with_capacity(devices.len());
        for (i, (gpu, range)) in devices_open.into_iter().zip(&plan).enumerate() {
            gpu.ctx.bind_to_thread()?;
            let staging = gpu.staging_scope();
            let layers = range
                .layers
                .clone()
                .map(|layer| {
                    DecoderLayer::load(&gpu, checkpoint, layer)
                        .with_context(|| format!("load HY4 layer {layer} on rank {i}"))
                })
                .collect::<Result<Vec<_>>>()?;
            staging.finish()?;
            let caches = layers
                .iter()
                .map(|layer| layer.cache(&gpu, settings.kv_tokens, window))
                .collect::<Result<Vec<_>>>()?;
            let work =
                DecoderLayer::shared_workspace(&gpu, &layers, settings.batch_rows, index_width, w)?;
            ranks.push(Rank {
                layers,
                caches,
                work,
                gpu,
            });
        }
        let runtime = draft
            .map(|(d, n)| dfly::Runtime::load(&ranks, &plan, d, n))
            .transpose()?;
        for (i, rank) in ranks.iter().enumerate() {
            rank.gpu.ctx.bind_to_thread()?;
            rank.gpu.synchronize()?;
            let used = free[i].saturating_sub(rank.gpu.memory()?.0 as u64);
            ensure!(
                used <= budgets[i].available,
                "HY4 rank {i} residency {used} exceeds its byte budget"
            );
        }
        let mut pipeline = Self {
            embed,
            head,
            draft: runtime,
            ranks,
            plan,
            attention: t.layer_types.clone(),
            window,
            pool: settings.kv_tokens,
            group: t.compressed_indexer_compress_ratio,
            budget: t.compressed_indexer_group_topk,
            vocab: t.vocab_size,
            eos: t.eos_token_id,
            model_context: t.max_position_embeddings,
            lookback: t.engram_max_ngram_size - 1,
            transfers,
            draft_contexts: None,
            stable_prefill_reads: false,
            preserve_prefill_lanes: false,
            // A draft row must use the same read dimensions as ordinary decode.
            decode_reads: if draft.is_some() {
                DecodeReads::SerialGeometry
            } else {
                DecodeReads::Grouped
            },
        };
        if let Some((draft, _)) = draft {
            pipeline.enable_draft_contexts(&draft.config)?;
        }
        Ok(pipeline)
    }

    pub fn draft_depth(&self) -> usize {
        self.draft.as_ref().map_or(0, dfly::Runtime::depth)
    }

    pub fn set_stable_projections(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.set_stable_bf16_matmul(enabled);
        }
    }

    /// Use the same attention accumulation order for solo and packed prefills.
    pub fn set_stable_prefill_reads(&mut self, enabled: bool) {
        self.stable_prefill_reads = enabled;
    }

    /// Reuse packed state while applying ordinary per-request prefill math.
    pub fn set_preserve_prefill_lanes(&mut self, enabled: bool) {
        self.preserve_prefill_lanes = enabled;
    }

    pub(super) fn preserves_prefill_lanes(&self) -> bool {
        self.preserve_prefill_lanes
    }

    /// Keep the score and value GEMM batch count independent of decode width.
    pub fn enable_single_query_decode(&mut self) {
        self.decode_reads = DecodeReads::SingleQuery;
    }

    /// Match both attention GEMM dimensions to independent decode calls.
    pub fn enable_serial_attention_decode(&mut self) {
        self.decode_reads = DecodeReads::SerialGeometry;
    }

    /// Restore the original grouped-read geometry for a comparison.
    pub fn enable_grouped_attention_decode(&mut self) {
        self.decode_reads = DecodeReads::Grouped;
    }

    pub(super) fn propose(
        &mut self,
        requests: &[(usize, usize, u32)],
        width: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let contexts = self
            .draft_contexts
            .as_ref()
            .context("missing HY4 draft anchors")?;
        let anchors = requests
            .iter()
            .map(|&(slot, position, token)| {
                let a = contexts
                    .slots
                    .get(slot)
                    .and_then(Option::as_deref)
                    .filter(|a| a.next == position && self.position(slot) == Some(position))
                    .context("stale HY4 draft anchor")?;
                Ok((a, token))
            })
            .collect::<Result<Vec<_>>>()?;
        self.draft
            .as_mut()
            .context("HY4 drafter is not loaded")?
            .propose(
                &self.ranks,
                &self.embed,
                &self.head,
                &self.transfers,
                &anchors,
                width,
            )
    }

    /// Capture the final hidden row and original index picks for draft stages.
    /// Set this before starting a session so every saved prefix has its anchor.
    pub fn enable_draft_contexts(&mut self, config: &DraftConfig) -> Result<()> {
        ensure!(
            self.draft_contexts.is_none()
                && (0..self.state_slots()).all(|s| self.position(s) == Some(0))
                && !config.target_kv_layers.is_empty()
                && config.target_kv_layers.windows(2).all(|p| p[0] < p[1])
                && config.target_kv_layers.iter().all(|&i| {
                    self.attention.get(i) == Some(&Attention::DeepseekSparseAttention)
                }),
            "HY4 draft contexts require the original indexed cache owners and a fresh session"
        );
        self.draft_contexts = Some(DraftContexts {
            layers: config.target_kv_layers.clone(),
            slots: vec![None; self.state_slots()],
        });
        Ok(())
    }

    pub fn draft_hidden(&self, slot: usize) -> Option<(&Gpu, &CudaSlice<u16>)> {
        Some((&self.ranks.last()?.gpu, &self.draft_anchor(slot)?.hidden))
    }

    pub fn draft_recall(
        &self,
        slot: usize,
        layer: usize,
    ) -> Option<(&Gpu, &Q8Cache, &DraftRecall)> {
        let draft = self.draft_contexts.as_ref()?;
        let i = draft.layers.binary_search(&layer).ok()?;
        let recall = self.draft_anchor(slot)?.recalls.get(i)?;
        let rank = self.plan.iter().position(|p| p.layers.contains(&layer))?;
        let cache = self.ranks[rank]
            .caches
            .get(layer - self.plan[rank].layers.start)?
            .indexed_kv()?;
        Some((&self.ranks[rank].gpu, cache, recall))
    }

    fn draft_anchor(&self, slot: usize) -> Option<&DraftAnchor> {
        let a = self.draft_contexts.as_ref()?.slots.get(slot)?.as_deref()?;
        (self.position(slot)? == a.next).then_some(a)
    }

    pub fn placement(&self) -> &[Stage] {
        &self.plan
    }

    pub fn context(&self) -> usize {
        self.window.context()
    }

    pub fn state_slots(&self) -> usize {
        self.window.slots()
    }

    pub fn lookback(&self) -> usize {
        self.lookback
    }

    pub(super) fn eos(&self) -> u32 {
        self.eos
    }

    pub fn position(&self, slot: usize) -> Option<usize> {
        self.ranks.first()?.caches.first()?.position(slot)
    }

    pub fn reset(&mut self, slot: usize) -> Result<()> {
        ensure!(slot < self.state_slots(), "invalid HY4 reset slot");
        for rank in &mut self.ranks {
            rank.gpu.ctx.bind_to_thread()?;
            for cache in &mut rank.caches {
                cache.reset(slot)?;
            }
        }
        if let Some(draft) = &mut self.draft_contexts {
            draft.slots[slot] = None;
        }
        Ok(())
    }

    /// Restore an aligned retained prefix into an independent slot. The
    /// scheduler already owns its shared page references.
    pub fn fork_prefix(&mut self, source: usize, destination: usize) -> Result<()> {
        let tokens = self.position(source).context("missing HY4 prefix source")?;
        ensure!(
            source != destination
                && destination < self.state_slots()
                && tokens.is_multiple_of(PAGE)
                && self
                    .ranks
                    .iter()
                    .flat_map(|r| &r.caches)
                    .all(|cache| cache.position(source) == Some(tokens)),
            "invalid aligned HY4 prefix"
        );
        for rank in &mut self.ranks {
            rank.gpu.ctx.bind_to_thread()?;
            for cache in &mut rank.caches {
                cache.fork_prefix(&rank.gpu, source, destination, tokens)?;
            }
        }
        if let Some(draft) = &mut self.draft_contexts {
            draft.slots[destination] = draft.slots[source].clone();
        }
        Ok(())
    }

    pub fn forward(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Vec<f32>>> {
        let decode = segments
            .iter()
            .all(|s| s.tokens.len() == 1 && s.score == Score::Last);
        self.forward_rows(segments, decode)
    }

    pub(super) fn forward_prefill(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Vec<f32>>> {
        self.forward_rows(segments, false)
    }

    fn forward_rows(&mut self, segments: &[Segment<'_>], decode: bool) -> Result<Vec<Vec<f32>>> {
        self.verify_output(
            segments,
            128,
            decode,
            Head::score,
            |_| Ok(segments.iter().map(|s| s.tokens.len()).collect()),
            |_, _, _, _, _, _| Ok(()),
        )
    }

    /// Score the requested rows and let the caller settle each staged
    /// segment. Rejection or a callback error cannot publish trial cursors.
    pub fn verify(
        &mut self,
        segments: &[Segment<'_>],
        accepted: impl FnOnce(&[Vec<f32>]) -> Result<Vec<usize>>,
    ) -> Result<Vec<Vec<f32>>> {
        self.verify_output(
            segments,
            128,
            false,
            Head::score,
            accepted,
            |_, _, _, _, _, _| Ok(()),
        )
    }

    pub(super) fn verify_greedy(
        &mut self,
        segments: &[Segment<'_>],
        accepted: impl FnOnce(&[Option<u32>]) -> Result<Vec<usize>>,
    ) -> Result<Vec<Option<u32>>> {
        self.verify_output(
            segments,
            32,
            true,
            Head::greedy,
            accepted,
            |_, _, _, _, _, _| Ok(()),
        )
    }

    pub(super) fn verify_decode(
        &mut self,
        segments: &[Segment<'_>],
        accepted: impl FnOnce(&[Vec<f32>]) -> Result<Vec<usize>>,
    ) -> Result<()> {
        self.verify_output(
            segments,
            32,
            true,
            Head::score,
            accepted,
            |_, _, _, _, _, _| Ok(()),
        )?;
        Ok(())
    }

    fn verify_output<T>(
        &mut self,
        segments: &[Segment<'_>],
        score_chunk: usize,
        decode: bool,
        score: impl Fn(&Head, &Gpu, &CudaSlice<u16>) -> Result<Vec<T>>,
        accepted: impl FnOnce(&[T]) -> Result<Vec<usize>>,
        mut observe: impl FnMut(usize, &'static str, &Gpu, &CudaSlice<u16>, usize, usize) -> Result<()>,
    ) -> Result<Vec<T>> {
        let batch = Prepared::new(
            self.window,
            self.vocab,
            self.model_context,
            self.lookback,
            segments,
        )?;
        let sequences = segments
            .iter()
            .zip(&batch.positions)
            .map(|(s, position)| IndexedSequence {
                start: s.start,
                positions: position,
                pages: s.pages,
            })
            .collect::<Vec<_>>();
        let index = IndexedBatch::new(
            self.pool,
            self.model_context,
            self.group,
            self.budget,
            &sequences,
        )?;
        let recall = self
            .attention
            .contains(&Attention::DeepseekSparseAttention)
            .then(|| PreparedIndex::new(&index))
            .transpose()?;
        let sliding = self
            .attention
            .contains(&Attention::SlidingAttention)
            .then(|| SlidingBatch::new(&batch.window, &batch.positions.concat()))
            .transpose()?;
        let looks = segments
            .iter()
            .map(|s| EngramInput {
                start: s.start,
                preceding: s.preceding,
                tokens: s.tokens,
            })
            .collect::<Vec<_>>();
        let slots = segments.iter().map(|s| s.slot).collect::<Vec<_>>();
        let first = &self.ranks[0].gpu;
        first.ctx.bind_to_thread()?;
        let mut x = self.embed.forward(first, &batch.tokens)?;
        let mut previous = None;
        let mut pending = Vec::with_capacity(self.attention.len());
        let draft_layers = self.draft_contexts.as_ref().map(|d| d.layers.as_slice());
        let mut recalls = Vec::with_capacity(draft_layers.map_or(0, |layers| layers.len()));
        let query_limit =
            (decode && self.decode_reads != DecodeReads::Grouped).then_some(NonZeroUsize::MIN);
        let serial_keys = decode && self.decode_reads == DecodeReads::SerialGeometry;
        let stable_reads = !decode && self.stable_prefill_reads;
        for (rank, plan) in self.ranks.iter_mut().zip(&self.plan) {
            let g = &rank.gpu;
            g.ctx.bind_to_thread()?;
            let index_device = if self.attention[plan.layers.clone()]
                .contains(&Attention::DeepseekSparseAttention)
            {
                Some(
                    recall
                        .as_ref()
                        .context("missing HY4 recall batch")?
                        .upload(g)?,
                )
            } else {
                None
            };
            let window =
                if self.attention[plan.layers.clone()].contains(&Attention::SlidingAttention) {
                    Some(
                        sliding
                            .as_ref()
                            .context("missing HY4 sliding batch")?
                            .upload(g)?,
                    )
                } else {
                    None
                };
            rank.work
                .set_attention_read_geometry(query_limit, serial_keys, stable_reads);
            rank.work
                .set_preserve_lane_math(!decode && self.preserve_prefill_lanes);
            if let Some(source) = previous {
                x = transfer(self.transfers.mode, source, g, &x)?;
            }
            for (layer, (op, cache)) in plan
                .layers
                .clone()
                .zip(rank.layers.iter().zip(&mut rank.caches))
            {
                let attention = match self.attention[layer] {
                    Attention::DeepseekSparseAttention => DecoderAttention::Indexed {
                        plan: index_device.as_ref().context("missing HY4 rank recall")?,
                        state_slots: &slots,
                    },
                    Attention::SlidingAttention => DecoderAttention::Sliding(
                        window.as_ref().context("missing HY4 rank window")?,
                    ),
                };
                let staged = op.stage_observed(
                    g,
                    &mut rank.work,
                    cache,
                    &mut x,
                    DecoderInput {
                        attention,
                        tokens: Some(&looks),
                    },
                    |site, words, width| observe(layer, site, g, words, width, batch.tokens.len()),
                )?;
                let capture = draft_layers.is_some_and(|layers| layers.contains(&layer));
                let (state, selection) = staged.defer(g, capture)?;
                pending.push(state);
                if let Some(selection) = selection {
                    recalls.push((g, selection));
                }
            }
            previous = Some(g);
        }
        let g = previous.context("missing HY4 output rank")?;
        let mut scores = Vec::with_capacity(batch.score_rows.len());
        for rows in batch.score_rows.chunks(score_chunk) {
            let hidden = self.head.collapse(g, &x, batch.tokens.len(), rows)?;
            scores.extend(score(&self.head, g, &hidden)?);
        }
        let kept = accepted(&scores)?;
        ensure!(
            kept.len() == segments.len()
                && segments
                    .iter()
                    .zip(&kept)
                    .all(|(s, &n)| n <= s.tokens.len()),
            "HY4 verifier accepted rows outside its transaction"
        );
        let mut anchors = Vec::new();
        if let Some(layers) = draft_layers {
            ensure!(layers.len() == recalls.len(), "missing HY4 trial recall");
            for (slot, position, row) in accepted_tail_rows(segments, &kept) {
                let hidden = self
                    .head
                    .collapse(g, &x, batch.tokens.len(), &[row as i32])?;
                let recalls = recalls
                    .iter()
                    .map(|(owner, selection): &(&Gpu, IndexedSelection)| {
                        owner.ctx.bind_to_thread()?;
                        selection.retain_row(owner, row)
                    })
                    .collect::<Result<Vec<_>>>()?;
                g.ctx.bind_to_thread()?;
                anchors.push((
                    slot,
                    Arc::new(DraftAnchor {
                        next: position,
                        hidden,
                        recalls,
                    }),
                ));
            }
        }
        for state in pending {
            state.commit(&kept)?;
        }
        if let Some(draft) = &mut self.draft_contexts {
            for (slot, anchor) in anchors {
                draft.slots[slot] = Some(anchor);
            }
        }
        Ok(scores)
    }
}

fn accepted_tail_rows<'a>(
    segments: &'a [Segment<'_>],
    kept: &'a [usize],
) -> impl Iterator<Item = (usize, usize, usize)> + 'a {
    let mut offset = 0;
    segments.iter().zip(kept).filter_map(move |(s, &n)| {
        let first = offset;
        offset += s.tokens.len();
        (n > 0).then(|| (s.slot, s.start + n, first + n - 1))
    })
}

struct Transfers {
    mode: Transport,
    draft_paths: BTreeMap<(usize, usize), Vec<usize>>,
}

impl Transfers {
    fn verify(mode: Transport, ranks: &[Gpu], draft: Option<Vec<(usize, usize)>>) -> Result<Self> {
        let mut draft_paths = BTreeMap::new();
        if mode == Transport::RequirePeer {
            let mut verified = BTreeMap::new();
            let mut edge = |from: usize, to: usize| -> Result<bool> {
                if let Some(&ok) = verified.get(&(from, to)) {
                    return Ok(ok);
                }
                let (source, dest) = (&ranks[from], &ranks[to]);
                let check = (|| {
                    source.ctx.bind_to_thread()?;
                    peer::verify(dest, &peer::sample(source)?)
                })();
                let ok = match check {
                    Ok(()) => true,
                    Err(err) if err.downcast_ref::<peer::Unusable>().is_some() => false,
                    Err(err) => {
                        return Err(err.context(format!("HY4 activation link {from} to {to}")));
                    }
                };
                verified.insert((from, to), ok);
                Ok(ok)
            };
            for to in 1..ranks.len() {
                let from = to - 1;
                ensure!(
                    edge(from, to)?,
                    "HY4 activation link {from} to {to} is unavailable"
                );
            }
            for (from, to) in draft.into_iter().flatten().collect::<BTreeSet<_>>() {
                if from == to {
                    continue;
                }
                let path = peer_path(ranks.len(), from, to, &mut edge)?.with_context(|| {
                    format!("HY4 activation link {from} to {to} has no verified peer route")
                })?;
                if path.len() > 1 {
                    eprintln!("HY4 peer relay {from} to {to} via {} hops", path.len());
                }
                draft_paths.insert((from, to), path);
            }
        }
        Ok(Self { mode, draft_paths })
    }

    fn draft(
        &self,
        ranks: &[Rank],
        mut from: usize,
        to: usize,
        mut words: CudaSlice<u16>,
    ) -> Result<CudaSlice<u16>> {
        let dest = &ranks[to].gpu;
        if from == to {
            dest.ctx.bind_to_thread()?;
            return Ok(words);
        }
        if self.mode == Transport::Host {
            dest.ctx.bind_to_thread()?;
            return transfer(self.mode, &ranks[from].gpu, dest, &words);
        }
        let path = self
            .draft_paths
            .get(&(from, to))
            .context("missing HY4 verified draft route")?;
        for &next in path {
            let dest = &ranks[next].gpu;
            dest.ctx.bind_to_thread()?;
            words = transfer(self.mode, &ranks[from].gpu, dest, &words)?;
            from = next;
        }
        Ok(words)
    }
}

fn peer_path(
    count: usize,
    from: usize,
    to: usize,
    edge: &mut impl FnMut(usize, usize) -> Result<bool>,
) -> Result<Option<Vec<usize>>> {
    if edge(from, to)? {
        return Ok(Some(vec![to]));
    }
    let mut parent = vec![None; count];
    parent[from] = Some(from);
    let mut pending = VecDeque::from([from]);
    while let Some(rank) = pending.pop_front() {
        for next in 0..count {
            if parent[next].is_none() && edge(rank, next)? {
                parent[next] = Some(rank);
                if next == to {
                    let mut path = vec![to];
                    let mut previous = rank;
                    while previous != from {
                        path.push(previous);
                        previous = parent[previous].context("invalid HY4 peer route")?;
                    }
                    path.reverse();
                    return Ok(Some(path));
                }
                pending.push_back(next);
            }
        }
    }
    Ok(None)
}

fn transfer(
    mode: Transport,
    from: &Gpu,
    to: &Gpu,
    input: &CudaSlice<u16>,
) -> Result<CudaSlice<u16>> {
    match mode {
        Transport::Host => to.upload(&from.download(input)?),
        Transport::RequirePeer => {
            let mut target = unsafe { to.overwritten(input.len())? };
            to.synchronize()?;
            peer::copy(to, input, &mut target, input.len())?;
            Ok(target)
        }
    }
}

struct Prepared {
    window: WindowPlan,
    tokens: Vec<u32>,
    positions: Vec<Vec<[u32; 3]>>,
    score_rows: Vec<i32>,
}

impl Prepared {
    fn new(
        shape: WindowShape,
        vocab: usize,
        model_context: usize,
        lookback: usize,
        segments: &[Segment<'_>],
    ) -> Result<Self> {
        let windows = segments
            .iter()
            .map(|s| WindowSequence {
                slot: s.slot,
                start: s.start,
                rows: s.tokens.len(),
            })
            .collect::<Vec<_>>();
        let window = WindowPlan::new(shape, &windows)?;
        let mut tokens = Vec::with_capacity(window.positions().len());
        let mut positions = Vec::with_capacity(windows.len());
        let mut score_rows = Vec::new();
        for s in segments {
            let end = s.start + s.tokens.len();
            ensure!(
                s.tokens.iter().all(|&id| (id as usize) < vocab)
                    && (s.start.min(lookback)..=s.start).contains(&s.preceding.len()),
                "invalid HY4 request token IDs or Engram lookback"
            );
            let at = tokens.len();
            let last = at + s.tokens.len() - 1;
            match s.score {
                Score::None => {}
                Score::Last => score_rows.push(last as i32),
                Score::All => score_rows.extend((at..=last).map(|i| i as i32)),
            }
            tokens.extend_from_slice(s.tokens);
            if let Some(p) = s.positions {
                ensure!(
                    p.len() == s.tokens.len()
                        && p.iter().flatten().all(|&x| (x as usize) < model_context),
                    "invalid HY4 explicit rotary positions"
                );
                positions.push(p.to_vec());
            } else {
                positions.push((s.start..end).map(|p| [p as u32; 3]).collect());
            }
        }
        Ok(Self {
            window,
            tokens,
            positions,
            score_rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafter_prefers_direct_peer_and_relays_only_over_verified_edges() -> Result<()> {
        let mut one_way = |from, to| Ok(matches!((from, to), (0, 1) | (1, 2)));
        assert_eq!(peer_path(3, 0, 1, &mut one_way)?, Some(vec![1]));
        assert_eq!(peer_path(3, 0, 2, &mut one_way)?, Some(vec![1, 2]));
        assert_eq!(peer_path(3, 2, 0, &mut one_way)?, None);
        let mut direct_and_relay = |from, to| Ok(matches!((from, to), (0, 1) | (1, 2) | (0, 2)));
        assert_eq!(peer_path(3, 0, 2, &mut direct_and_relay)?, Some(vec![2]));
        Ok(())
    }

    #[test]
    fn mixed_prefill_scores_only_requested_rows_and_keeps_engram_aligned() -> Result<()> {
        let s = WindowShape::new(512, 4, 12, 4096)?;
        let batch = [
            Segment {
                slot: 2,
                start: 127,
                preceding: &[8, 6],
                tokens: &[2, 7, 3],
                pages: &[1],
                positions: Some(&[[5, 5, 5], [6, 6, 7], [8, 8, 8]]),
                score: Score::Last,
            },
            Segment {
                slot: 0,
                start: 0,
                preceding: &[],
                tokens: &[4, 5],
                pages: &[2],
                positions: None,
                score: Score::None,
            },
            Segment {
                slot: 1,
                start: 1,
                preceding: &[11],
                tokens: &[6, 9],
                pages: &[0],
                positions: None,
                score: Score::All,
            },
        ];
        let plan = Prepared::new(s, 100, 4096, 2, &batch)?;
        assert_eq!(plan.score_rows, [2, 5, 6]);
        assert_eq!(plan.tokens, [2, 7, 3, 4, 5, 6, 9]);
        assert_eq!(plan.positions[0][1], [6, 6, 7]);
        assert_eq!(plan.positions[2], [[1; 3], [2; 3]]);
        assert_eq!(plan.window.positions(), [127, 128, 129, 0, 1, 1, 2]);
        // The rejected sequence must leave its old draft anchor in place.
        assert_eq!(
            accepted_tail_rows(&batch, &[2, 0, 1]).collect::<Vec<_>>(),
            [(2, 129, 1), (1, 2, 5)]
        );
        Ok(())
    }
}
