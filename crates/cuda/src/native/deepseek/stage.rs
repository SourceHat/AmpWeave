use super::{
    Candidates, CompressionCursor, CompressionScratch, Gpu, IndexBatch, IndexCache, IndexOps,
    IndexProjectionScratch, LatentPages, Layer, LayerWorkspace, PackedCompressor, PackedIndexLayer,
    ResidualBatch, SlotSelection, WindowCache,
    host_relay::HostRelays,
    index::{CandidateCopy, CandidateSelection, SelectionCopy},
    mirror,
};
use super::{compressor::CompressionBatch, window::PreparedWindow};
use ampweave_core::{
    deepseek::{
        AttentionLayout, CacheBatch, CachePool, CandidateBlocks, Compression, ExpertLayout,
        ResidualLayout, Rotary, WindowPlan, WindowShape, placement::Dependencies,
    },
    model::WeightArchive,
    transport::Links,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{collections::BTreeMap, ops::Range};

#[cfg(test)]
mod relay_test;

/// A contiguous set of DeepSeek layers and its local or mirrored caches.
pub struct Stage {
    range: Range<usize>,
    layers: Vec<Layer>,
    compressors: BTreeMap<usize, (Compression, PackedCompressor)>,
    index: BTreeMap<usize, PackedIndexLayer>,
    ops: IndexOps,
    index_top: usize,
    candidates: Option<CandidateBlocks>,
    dependencies: Dependencies,
    source_modes: BTreeMap<usize, Compression>,
}

struct Shared {
    latent: LatentPages,
    keys: Option<IndexCache>,
    cursors: Vec<CompressionCursor>,
}

pub struct StageState {
    range: Range<usize>,
    shape: WindowShape,
    pool: CachePool,
    windows: Vec<WindowCache>,
    shared: BTreeMap<usize, Shared>,
}

impl StageState {
    fn check_seed(&self) -> Result<()> {
        ensure!(
            self.pool.tokens() == self.pool.tokens_per_page(),
            "DeepSeek automatic KV sizing requires empty one-page caches"
        );
        Ok(())
    }

    pub(super) fn page_limit(&self, room: u64, ceiling: u64) -> Result<u64> {
        self.check_seed()?;
        let mut strides = Vec::with_capacity(2 * self.shared.len());
        for shared in self.shared.values() {
            strides.push(shared.latent.layout().bytes() as u64);
            if let Some(keys) = &shared.keys {
                strides.push(keys.layout().bytes() as u64);
            }
        }
        Ok(ampweave_core::deepseek::placement::cache_page_limit(
            room, &strides, ceiling,
        ))
    }
}

pub struct StageWorkspace {
    range: Range<usize>,
    layer: LayerWorkspace,
    compression: BTreeMap<usize, CompressionScratch>,
    index: BTreeMap<usize, IndexProjectionScratch>,
}

struct CacheDelta {
    slots: Vec<usize>,
    latent: mirror::Rows,
    keys: Option<mirror::Rows>,
}

/// Owned data from one prompt slice. The mutable host relay and each rank's
/// reusable workspace stay with their owners.
pub(super) struct StagePacket {
    next: usize,
    deltas: BTreeMap<usize, CacheDelta>,
    selections: BTreeMap<usize, SelectionCopy>,
    candidates: BTreeMap<usize, CandidateCopy>,
}

enum LinkTransport<'a> {
    Host,
    Device,
    Routed(&'a Links, &'a mut HostRelays),
}

impl LinkTransport<'_> {
    fn receive(
        &mut self,
        stages: &[(Range<usize>, Dependencies)],
        layer: usize,
        target: usize,
    ) -> Result<mirror::Receive<'_>> {
        Ok(match self {
            Self::Host => mirror::Receive::Host(None),
            Self::Device => mirror::Receive::Device,
            Self::Routed(links, relays) => {
                let source = stages[..target]
                    .iter()
                    .position(|(range, _)| range.contains(&layer))
                    .context("missing DeepSeek relay publisher")?;
                let path = links
                    .get(source, target)
                    .context("unplanned DeepSeek transfer")?;
                mirror::Receive::Routed(path, relays.get_mut(&(source, target)))
            }
        })
    }
}

/// Per-forward state exchanged by successive stages. Cache deltas are
/// mirrored at the original physical addresses; a shared prefix never moves.
pub struct StageLink<'a, 'p> {
    pub(super) verifying: bool,
    cache: &'a CacheBatch<'p>,
    stages: Vec<(Range<usize>, Dependencies)>,
    next: usize,
    transport: LinkTransport<'a>,
    deltas: BTreeMap<usize, CacheDelta>,
    selections: BTreeMap<usize, SelectionCopy>,
    candidates: BTreeMap<usize, CandidateCopy>,
}

impl<'a, 'p> StageLink<'a, 'p> {
    pub(super) fn packet(self) -> StagePacket {
        StagePacket {
            next: self.next,
            deltas: self.deltas,
            selections: self.selections,
            candidates: self.candidates,
        }
    }

    pub(super) fn resume(&mut self, packet: StagePacket, rank: usize) -> Result<()> {
        ensure!(
            self.next == 0 && packet.next == rank,
            "unexpected DeepSeek pipeline rank"
        );
        self.next = packet.next;
        self.deltas = packet.deltas;
        self.selections = packet.selections;
        self.candidates = packet.candidates;
        Ok(())
    }

    pub fn new(
        cache: &'a CacheBatch<'p>,
        attention: &AttentionLayout,
        ranges: &[Range<usize>],
    ) -> Result<Self> {
        Self::build(cache, attention, ranges, LinkTransport::Host)
    }

    pub(super) fn new_routed(
        cache: &'a CacheBatch<'p>,
        attention: &AttentionLayout,
        ranges: &[Range<usize>],
        links: &'a Links,
        relays: &'a mut HostRelays,
    ) -> Result<Self> {
        Self::build(
            cache,
            attention,
            ranges,
            LinkTransport::Routed(links, relays),
        )
    }

    /// Keep packed relays on the owner device. The caller verifies each
    /// transfer edge before constructing this link for separate GPUs.
    pub fn new_device(
        cache: &'a CacheBatch<'p>,
        attention: &AttentionLayout,
        ranges: &[Range<usize>],
    ) -> Result<Self> {
        Self::build(cache, attention, ranges, LinkTransport::Device)
    }

    fn build(
        cache: &'a CacheBatch<'p>,
        attention: &AttentionLayout,
        ranges: &[Range<usize>],
        transport: LinkTransport<'a>,
    ) -> Result<Self> {
        ensure!(
            !ranges.is_empty() && ranges.windows(2).all(|s| s[0].end == s[1].start),
            "DeepSeek stages must be contiguous and in execution order"
        );
        let mut stages = Vec::with_capacity(ranges.len());
        for (rank, range) in ranges.iter().enumerate() {
            let available = ranges[0].start..range.start;
            let deps = attention.dependencies(range.clone())?;
            ensure!(
                deps.caches
                    .iter()
                    .filter(|c| !c.writes)
                    .all(|c| available.contains(&c.owner))
                    && deps.remote_selections.iter().all(|i| available.contains(i))
                    && deps
                        .remote_candidates
                        .is_none_or(|i| available.contains(&i)),
                "DeepSeek rank {rank} has an unavailable publisher"
            );
            stages.push((range.clone(), deps));
        }
        Ok(Self {
            verifying: false,
            cache,
            stages,
            next: 0,
            transport,
            deltas: BTreeMap::new(),
            selections: BTreeMap::new(),
            candidates: BTreeMap::new(),
        })
    }

    pub(super) fn relay_residual(
        &mut self,
        batch: &ResidualBatch,
        source: &Gpu,
        dest: &Gpu,
    ) -> Result<ResidualBatch> {
        match &mut self.transport {
            LinkTransport::Host => batch.transfer(source, dest),
            LinkTransport::Device => batch.transfer_device(dest),
            LinkTransport::Routed(links, relays) => {
                let from = self
                    .next
                    .checked_sub(1)
                    .context("missing DeepSeek source rank")?;
                let link = links
                    .get(from, self.next)
                    .context("unplanned DeepSeek residual")?;
                batch.transfer_routed(source, dest, link, relays.get_mut(&(from, self.next)))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        stage: &Stage,
        gpu: &Gpu,
        work: &mut StageWorkspace,
        state: &mut StageState,
        batch: &mut ResidualBatch,
        vision: Option<&CudaSlice<u8>>,
        before_layer: impl FnMut(usize, &mut ResidualBatch) -> Result<()>,
    ) -> Result<()> {
        self.advance_observed(
            stage,
            gpu,
            work,
            state,
            batch,
            vision,
            before_layer,
            |_, _| Ok(()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn advance_observed(
        &mut self,
        stage: &Stage,
        gpu: &Gpu,
        work: &mut StageWorkspace,
        state: &mut StageState,
        batch: &mut ResidualBatch,
        vision: Option<&CudaSlice<u8>>,
        before_layer: impl FnMut(usize, &mut ResidualBatch) -> Result<()>,
        after_layer: impl FnMut(usize, &ResidualBatch) -> Result<()>,
    ) -> Result<()> {
        let (range, dependencies) = self
            .stages
            .get(self.next)
            .context("all DeepSeek stages already ran")?;
        ensure!(
            &stage.range == range && &stage.dependencies == dependencies,
            "DeepSeek stage does not match the planned rank"
        );
        stage.forward_impl(
            gpu,
            work,
            state,
            batch,
            self.cache,
            vision,
            before_layer,
            after_layer,
            Some(self),
        )?;
        self.next += 1;
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        ensure!(
            self.next == self.stages.len(),
            "DeepSeek stages did not all execute"
        );
        Ok(())
    }

    fn import_caches(&mut self, gpu: &Gpu, stage: &Stage, state: &mut StageState) -> Result<()> {
        for need in stage.dependencies.caches.iter().filter(|c| !c.writes) {
            let source = self
                .deltas
                .get(&need.owner)
                .context("missing DeepSeek cache mirror update")?;
            let target = state
                .shared
                .get_mut(&need.owner)
                .context("missing DeepSeek cache mirror")?;
            let mut receive = self
                .transport
                .receive(&self.stages, need.owner, self.next)?;
            target
                .latent
                .import_rows(gpu, &source.slots, &source.latent, &mut receive)?;
            if let Some(keys) = &mut target.keys {
                keys.import_rows(
                    gpu,
                    &source.slots,
                    source
                        .keys
                        .as_ref()
                        .context("missing DeepSeek mirrored keys")?,
                    &mut receive,
                )?;
            }
        }
        Ok(())
    }

    fn import_selection<'batch>(
        &mut self,
        gpu: &Gpu,
        layer: usize,
        batch: &'batch IndexBatch,
    ) -> Result<SlotSelection<'batch>> {
        let copy = self
            .selections
            .get(&layer)
            .context("missing DeepSeek relayed selection")?;
        let mut receive = self.transport.receive(&self.stages, layer, self.next)?;
        copy.import(gpu, batch, &mut receive)
    }

    fn import_candidates<'batch>(
        &mut self,
        gpu: &Gpu,
        layer: usize,
        batch: &'batch IndexBatch,
    ) -> Result<CandidateSelection<'batch>> {
        let copy = self
            .candidates
            .get(&layer)
            .context("missing DeepSeek relayed candidates")?;
        let mut receive = self.transport.receive(&self.stages, layer, self.next)?;
        copy.import(gpu, batch, &mut receive)
    }

    fn export(
        &mut self,
        gpu: &Gpu,
        stage: &Stage,
        state: &StageState,
        selections: &BTreeMap<usize, SlotSelection<'_>>,
    ) -> Result<()> {
        let downstream = &self.stages[self.next + 1..];
        let device = !matches!(&self.transport, LinkTransport::Host);
        for (&owner, (mode, _)) in &stage.compressors {
            let consumers = || {
                downstream
                    .iter()
                    .flat_map(|(_, deps)| &deps.caches)
                    .filter(|c| c.owner == owner)
            };
            if consumers().next().is_none() {
                continue;
            }
            let mut slots = Vec::new();
            for (seq, r) in self.cache.requests().iter().enumerate() {
                let span = mode.span(r.window.start, r.window.rows)?;
                slots.extend(self.cache.completed_slots(seq, &span)?);
            }
            slots.sort_unstable();
            let shared = &state.shared[&owner];
            let latent = shared.latent.export_rows(gpu, &slots, device)?;
            let keys = if consumers().any(|c| c.index_keys) {
                Some(
                    shared
                        .keys
                        .as_ref()
                        .context("missing DeepSeek owner keys")?
                        .export_rows(gpu, &slots, device)?,
                )
            } else {
                None
            };
            self.deltas.insert(
                owner,
                CacheDelta {
                    slots,
                    latent,
                    keys,
                },
            );
        }
        for (&layer, selected) in selections.iter().filter(|(i, _)| stage.range.contains(i)) {
            if downstream
                .iter()
                .any(|(_, deps)| deps.remote_selections.contains(&layer))
            {
                self.selections.insert(layer, selected.export(gpu, device)?);
            }
            if downstream
                .iter()
                .any(|(_, deps)| deps.remote_candidates == Some(layer))
            {
                let published = selected
                    .candidates()
                    .context("missing DeepSeek published candidate blocks")?;
                self.candidates
                    .insert(layer, published.export(gpu, device)?);
            }
        }
        Ok(())
    }
}

impl Stage {
    pub(super) fn retain_output_groups(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.retain_output_groups(gpu, room)?;
        }
        Ok(())
    }

    pub(super) fn retain_bases(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.retain_bases(gpu, room)?;
        }
        Ok(())
    }

    pub fn load(
        gpu: &Gpu,
        weights: &WeightArchive,
        attention: &AttentionLayout,
        experts: ExpertLayout,
        residual: ResidualLayout,
        rotary: &Rotary,
        range: Range<usize>,
    ) -> Result<Self> {
        Self::load_observed(
            gpu,
            weights,
            attention,
            experts,
            residual,
            rotary,
            range,
            &mut || {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_observed(
        gpu: &Gpu,
        weights: &WeightArchive,
        attention: &AttentionLayout,
        experts: ExpertLayout,
        residual: ResidualLayout,
        rotary: &Rotary,
        range: Range<usize>,
        staged: &mut dyn FnMut(),
    ) -> Result<Self> {
        let dependencies = attention.dependencies(range.clone())?;
        let source_modes = dependencies
            .remote_selections
            .iter()
            .copied()
            .chain(dependencies.remote_candidates)
            .map(|i| {
                Ok((
                    i,
                    attention
                        .layers
                        .get(i)
                        .and_then(|l| l.shared)
                        .context("invalid DeepSeek remote selection owner")?
                        .compression,
                ))
            })
            .collect::<Result<_>>()?;
        let mut layers = Vec::with_capacity(range.len());
        let staging = gpu.staging_scope();
        let mut compressors = BTreeMap::new();
        let mut index = BTreeMap::new();
        for i in range.clone() {
            weights.check_load()?;
            let l = attention.layers[i];
            if l.writes_kv() {
                let mode = l
                    .shared
                    .context("DeepSeek cache owner has no mode")?
                    .compression;
                compressors.insert(
                    i,
                    (mode, PackedCompressor::load(gpu, weights, attention, i)?),
                );
            }
            if l.selects_rows() {
                index.insert(i, PackedIndexLayer::load(gpu, weights, attention, i)?);
            }
            layers.push(Layer::load(
                gpu, weights, attention, experts, residual, rotary, i,
            )?);
            // The stage drains its uploads after staging the complete range.
            staged();
        }
        let stage = Self {
            range,
            layers,
            compressors,
            index,
            ops: IndexOps::new(gpu, rotary)?,
            index_top: attention.index_top,
            candidates: attention.candidates,
            dependencies,
            source_modes,
        };
        staging.finish()?;
        Ok(stage)
    }

    pub fn state(
        &self,
        gpu: &Gpu,
        pool: CachePool,
        rotary: &Rotary,
        shape: WindowShape,
        window_page: usize,
    ) -> Result<StageState> {
        let windows = self
            .layers
            .iter()
            .map(|l| l.attention().window(gpu, shape, window_page, rotary))
            .collect::<Result<_>>()?;
        let mut shared = BTreeMap::new();
        for usage in &self.dependencies.caches {
            let mode = usage.mode;
            let layer = usage.owner;
            let (cursors, keys) = if usage.writes {
                let (_, compressor) = &self.compressors[&layer];
                let cursors = (0..shape.slots())
                    .map(|_| compressor.cursor(gpu, 0))
                    .collect::<Result<_>>()?;
                (
                    cursors,
                    Some(self.index[&layer].cache(gpu, pool.index(mode)?)?),
                )
            } else if usage.index_keys {
                (
                    Vec::new(),
                    Some(IndexCache::mirror(gpu, pool.index(mode)?, mode)?),
                )
            } else {
                (Vec::new(), None)
            };
            shared.insert(
                layer,
                Shared {
                    keys,
                    latent: LatentPages::new(gpu, pool.latent(mode)?, rotary, true)?,
                    cursors,
                },
            );
        }
        Ok(StageState {
            range: self.range.clone(),
            shape,
            pool,
            windows,
            shared,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<StageWorkspace> {
        Ok(StageWorkspace {
            range: self.range.clone(),
            layer: LayerWorkspace::new(gpu, &self.layers, rows)?,
            compression: self
                .compressors
                .iter()
                .map(|(&i, (_, c))| Ok((i, c.scratch(gpu, rows)?)))
                .collect::<Result<_>>()?,
            index: self
                .index
                .iter()
                .map(|(&i, l)| Ok((i, l.scratch(gpu, rows)?)))
                .collect::<Result<_>>()?,
        })
    }

    pub(super) fn grow_empty_cache(
        &self,
        gpu: &Gpu,
        state: &mut StageState,
        pool: CachePool,
    ) -> Result<()> {
        state.check_seed()?;
        ensure!(
            state.range == self.range && state.pool.tokens_per_page() == pool.tokens_per_page(),
            "DeepSeek automatic cache does not match the loaded rank"
        );
        for usage in &self.dependencies.caches {
            let shared = state
                .shared
                .get_mut(&usage.owner)
                .context("missing DeepSeek cache")?;
            shared.latent.grow_empty(gpu, pool.latent(usage.mode)?)?;
            if let Some(keys) = shared.keys.as_mut() {
                keys.grow_empty(gpu, pool.index(usage.mode)?)?;
            }
        }
        state.pool = pool;
        Ok(())
    }

    /// Copy the short retained window. The scheduler retains the shared
    /// compressed pages; a retained prefix ends at a scheduler page boundary.
    pub fn restore_prefix(
        &self,
        gpu: &Gpu,
        s: &mut StageState,
        src: usize,
        dst: usize,
    ) -> Result<()> {
        let position = self.fork_position(s, src, dst)?;
        ensure!(
            position > 0
                && position.is_multiple_of(s.pool.tokens_per_page())
                && self
                    .compressors
                    .values()
                    .all(|(mode, _)| position.is_multiple_of(mode.stride())),
            "DeepSeek prefix is not at a complete cache boundary"
        );
        self.copy_slot(gpu, s, src, dst)
    }

    pub(super) fn commit_verified(
        &self,
        gpu: &Gpu,
        work: &mut StageWorkspace,
        state: &mut StageState,
        plan: &WindowPlan,
        accepted: &[usize],
    ) -> Result<()> {
        let pairs = plan
            .commit(accepted)?
            .into_iter()
            .flat_map(|(src, dst)| [src as i32, dst as i32])
            .collect::<Vec<_>>();
        let copies = (!pairs.is_empty())
            .then(|| gpu.upload(&pairs))
            .transpose()?;
        for window in &mut state.windows {
            window.commit_verified(gpu, plan, accepted, copies.as_ref())?;
        }
        for (&layer, scratch) in &mut work.compression {
            let owner = state
                .shared
                .get_mut(&layer)
                .context("missing verified cache owner")?;
            scratch.commit_verified(gpu, &mut owner.cursors, plan.sequences(), accepted)?;
        }
        Ok(())
    }

    /// Fork an in-flight request for target verification. Physical cache
    /// pages are managed by the caller; the copy includes any unfinished pair.
    pub fn fork_slot(&self, gpu: &Gpu, s: &mut StageState, src: usize, dst: usize) -> Result<()> {
        self.fork_position(s, src, dst)?;
        self.copy_slot(gpu, s, src, dst)
    }

    fn fork_position(&self, s: &StageState, src: usize, dst: usize) -> Result<usize> {
        ensure!(
            s.range == self.range && src != dst && src < s.shape.slots() && dst < s.shape.slots(),
            "invalid DeepSeek checkpoint slot"
        );
        let prefix = s
            .windows
            .first()
            .and_then(|w| w.position(src))
            .context("no DeepSeek checkpoint source")?;
        ensure!(
            s.windows.iter().all(|w| w.position(src) == Some(prefix))
                && self
                    .compressors
                    .keys()
                    .all(|i| s.shared[i].cursors[src].position() == prefix),
            "DeepSeek checkpoint cursors disagree"
        );
        Ok(prefix)
    }

    fn copy_slot(&self, gpu: &Gpu, s: &mut StageState, src: usize, dst: usize) -> Result<()> {
        for i in self.compressors.keys() {
            let cursors = &mut s.shared.get_mut(i).unwrap().cursors;
            let (lo, hi) = cursors.split_at_mut(src.max(dst));
            let (from, to) = if src < dst {
                (&lo[src], &mut hi[0])
            } else {
                (&hi[0], &mut lo[dst])
            };
            to.copy_from(gpu, from)?;
        }
        for w in &mut s.windows {
            w.fork(gpu, src, dst)?;
        }
        Ok(())
    }

    pub fn reset_slot(&self, gpu: &Gpu, s: &mut StageState, slot: usize) -> Result<()> {
        ensure!(
            s.range == self.range && slot < s.shape.slots(),
            "invalid DeepSeek reset slot"
        );
        for (i, (_, comp)) in &self.compressors {
            s.shared.get_mut(i).unwrap().cursors[slot] = comp.cursor(gpu, 0)?;
        }
        for w in &mut s.windows {
            w.reset(slot)?;
        }
        Ok(())
    }

    /// Execute an already admitted batch with no speculative rows. A caller
    /// can inject Engram updates ahead of the relevant layer.
    #[expect(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        gpu: &Gpu,
        w: &mut StageWorkspace,
        s: &mut StageState,
        batch: &mut ResidualBatch,
        cache: &CacheBatch<'_>,
        vision: Option<&CudaSlice<u8>>,
        before_layer: impl FnMut(usize, &mut ResidualBatch) -> Result<()>,
    ) -> Result<()> {
        self.forward_impl(
            gpu,
            w,
            s,
            batch,
            cache,
            vision,
            before_layer,
            |_, _| Ok(()),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_impl(
        &self,
        gpu: &Gpu,
        w: &mut StageWorkspace,
        s: &mut StageState,
        batch: &mut ResidualBatch,
        cache: &CacheBatch<'_>,
        vision: Option<&CudaSlice<u8>>,
        mut before_layer: impl FnMut(usize, &mut ResidualBatch) -> Result<()>,
        mut after_layer: impl FnMut(usize, &ResidualBatch) -> Result<()>,
        mut link: Option<&mut StageLink<'_, '_>>,
    ) -> Result<()> {
        let window_plan = cache.window();
        ensure!(
            s.range == self.range
                && w.range == self.range
                && s.shape == window_plan.shape()
                && s.pool == cache.pool()
                && batch.rows() == window_plan.positions().len(),
            "DeepSeek stage cache, workspace, or batch mismatch"
        );
        if let Some(link) = link.as_deref_mut() {
            link.import_caches(gpu, self, s)?;
        } else {
            ensure!(
                self.dependencies.caches.iter().all(|c| c.writes) && self.source_modes.is_empty(),
                "DeepSeek stage with remote owners requires a stage link"
            );
        }
        let has = |mode| self.dependencies.caches.iter().any(|c| c.mode == mode);
        let index_batch = |mode| {
            has(mode)
                .then(|| IndexBatch::upload(gpu, &cache.index(mode)?))
                .transpose()
        };
        let ratio_one = index_batch(Compression::PerToken)?;
        let ratio_two = index_batch(Compression::GatedPair)?;
        let index_plan = |mode| {
            match mode {
                Compression::PerToken => ratio_one.as_ref(),
                Compression::GatedPair => ratio_two.as_ref(),
            }
            .context("missing DeepSeek index plan")
        };
        let mut selected = BTreeMap::<usize, SlotSelection<'_>>::new();
        let mut remote_candidates = None;
        if let Some(link) = link.as_deref_mut() {
            for &i in &self.dependencies.remote_selections {
                selected.insert(
                    i,
                    link.import_selection(gpu, i, index_plan(self.source_modes[&i])?)?,
                );
            }
            if let Some(i) = self.dependencies.remote_candidates {
                remote_candidates =
                    Some(link.import_candidates(gpu, i, index_plan(self.source_modes[&i])?)?);
            }
        }
        let verifying = link.as_ref().is_some_and(|l| l.verifying);
        let committed = cache
            .requests()
            .iter()
            .map(|r| if verifying { 0 } else { r.window.rows })
            .collect::<Vec<_>>();
        let window_batch = PreparedWindow::upload(gpu, window_plan, &committed)?;
        // Use the same accumulation path at both the separate and packed row counts.
        let batch_compression = cache.requests().len() > 1
            && gpu.stable_fp16_matmul
            && !gpu.use_packed_fp16
            && !gpu.use_fp16_prefetch
            && !gpu.use_fp16_partitions;
        let compression = |mode| {
            ((verifying || batch_compression) && self.compressors.values().any(|(m, _)| *m == mode))
                .then(|| {
                    CompressionBatch::new(cache, mode).map(|mut plan| {
                        plan.defer = verifying;
                        plan
                    })
                })
                .transpose()
        };
        let per_token = compression(Compression::PerToken)?;
        let gated_pair = compression(Compression::GatedPair)?;

        for (l, window) in self.layers.iter().zip(&mut s.windows) {
            let geometry = l.layout();
            let i = geometry.layer;
            before_layer(i, batch)?;
            l.forward(gpu, &mut w.layer, batch, vision, |attn, scratch, hidden| {
                let q = attn.project_prepared(gpu, scratch, &window_batch, hidden)?;
                let Some(layout) = geometry.shared else {
                    return attn.finish(gpu, scratch, &q, window, None, &committed);
                };
                let owner = s
                    .shared
                    .get_mut(&layout.kv_source)
                    .context("missing DeepSeek compressed owner")?;
                if geometry.writes_kv() {
                    let (mode, comp) = &self.compressors[&i];
                    let index = &self.index[&i];
                    let tmp = w
                        .index
                        .get_mut(&i)
                        .context("missing DeepSeek index scratch")?;
                    let comp_tmp = w
                        .compression
                        .get_mut(&i)
                        .context("missing DeepSeek compressor scratch")?;
                    let keys = owner
                        .keys
                        .as_mut()
                        .context("missing DeepSeek owner index keys")?;
                    let plan = match mode {
                        Compression::PerToken => per_token.as_ref(),
                        Compression::GatedPair => gated_pair.as_ref(),
                    };
                    if let Some(plan) = plan {
                        comp.forward_batch(
                            gpu,
                            comp_tmp,
                            &mut owner.cursors,
                            hidden,
                            plan,
                            &mut owner.latent,
                            index,
                            tmp,
                            &self.ops,
                            keys,
                        )?;
                    } else {
                        let mut row = 0;
                        for (n, r) in cache.requests().iter().enumerate() {
                            let cursor = &mut owner.cursors[r.window.slot];
                            ensure!(
                                cursor.position() == r.window.start,
                                "DeepSeek compressor position mismatch"
                            );
                            let span = comp.append_span(
                                gpu,
                                comp_tmp,
                                cursor,
                                hidden,
                                row..row + r.window.rows,
                            )?;
                            let slots = cache.completed_slots(n, &span.span)?;
                            span.publish(
                                gpu,
                                &slots,
                                &mut owner.latent,
                                index,
                                tmp,
                                &self.ops,
                                keys,
                            )?;
                            row += r.window.rows;
                        }
                    }
                }
                if geometry.selects_rows() {
                    let index = &self.index[&i];
                    let tmp = w
                        .index
                        .get_mut(&i)
                        .context("missing DeepSeek index scratch")?;
                    let plan = index_plan(layout.compression)?;
                    let mode = match self.candidates {
                        Some(c) if i == c.source => Candidates::Publish(c),
                        Some(c) if i > c.source => Candidates::Refine(
                            selected
                                .get(&c.source)
                                .and_then(SlotSelection::candidates)
                                .or(remote_candidates.as_ref())
                                .context("missing DeepSeek candidate publication")?,
                        ),
                        _ => Candidates::None,
                    };
                    let keys = owner
                        .keys
                        .as_ref()
                        .context("missing DeepSeek index key mirror")?;
                    let mut result =
                        self.ops
                            .select_slots(gpu, keys, plan, self.index_top, mode, || {
                                let prepare = if verifying {
                                    PackedIndexLayer::prepare_verified
                                } else {
                                    PackedIndexLayer::prepare
                                };
                                prepare(
                                    index,
                                    gpu,
                                    tmp,
                                    &self.ops,
                                    plan,
                                    q.normalized_query(),
                                    hidden,
                                )
                            })?;
                    if verifying && !matches!(mode, Candidates::Refine(_)) {
                        result.restore_visible_order(gpu)?;
                    }
                    selected.insert(i, result);
                }
                let keys = selected
                    .get(&layout.index_source)
                    .context("missing DeepSeek shared selection")?;
                attn.finish(
                    gpu,
                    scratch,
                    &q,
                    window,
                    Some((&owner.latent, keys)),
                    &committed,
                )
            })?;
            after_layer(i, batch)?;
        }
        if let Some(link) = link {
            link.export(gpu, self, s, &selected)?;
        }
        Ok(())
    }
}
