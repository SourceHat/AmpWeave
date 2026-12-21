//! Resident stages for the original DeepSeek text trunk.
use super::{
    DraftFeatures, Engram, EngramScratch, Gpu, Input, Output, ResidualBatch, Stage, StageLink,
    StageState, StageWorkspace, draft,
    host_relay::{HostRelay, HostRelays},
};
use crate::native::glm5::peer;
use ampweave_core::{
    ampweave::PAGE,
    deepseek::{
        AttentionLayout, CacheBatch, CachePool, CacheSequence, DraftLayout, EngramHash,
        EngramQuery, EngramTable, ExpertLayout, ResidualLayout, Rotary, WindowSequence,
        WindowShape, placement::Rank,
    },
    glm5::placement::Budget,
    model::{LoadCancel, WeightArchive},
    scheduler::ScoreRow,
    transport::{Links, Route},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Copy)]
pub struct Settings {
    pub context: usize,
    pub kv_tokens: usize,
    pub state_slots: usize,
    pub batch_rows: usize,
    pub workspace_bytes: u64,
    pub vram_limit: Option<u64>,
}

pub enum LoadProgress {
    Trunk { staged: usize, expected: usize },
    Runtime,
}

/// Host metadata shared by serving setup and CUDA rank loading.
pub struct Checkpoint {
    root: PathBuf,
    weights: WeightArchive,
    attention: AttentionLayout,
    draft: Option<DraftLayout>,
}

impl Checkpoint {
    pub fn open(root: &Path, dspark: bool) -> Result<Self> {
        let root = root.canonicalize()?;
        let attention = AttentionLayout::open(&root)?;
        let weights = WeightArchive::open(&root)?;
        let draft = dspark
            .then(|| DraftLayout::inspect_with_attention(&root, &weights, &attention))
            .transpose()?;
        Ok(Self {
            root,
            weights,
            attention,
            draft,
        })
    }

    pub fn context(&self) -> usize {
        self.attention.context
    }

    pub fn draft_depth(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.depth)
    }

    pub fn with_load_cancel(mut self, cancel: LoadCancel) -> Self {
        self.weights = self.weights.with_load_cancel(cancel);
        self
    }
}

pub struct Segment<'a> {
    pub slot: usize,
    pub position: usize,
    /// The Engram lookback immediately preceding this segment, if any.
    pub preceding: &'a [u32],
    pub tokens: &'a [u32],
    pub pages: &'a [u32],
    pub score: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Transport {
    #[default]
    Host,
    RequirePeer,
    PreferPeer,
}

struct DeviceRank {
    stage: Stage,
    work: StageWorkspace,
    state: StageState,
    engrams: BTreeMap<usize, (Arc<EngramTable>, Engram, EngramScratch)>,
    gpu: Gpu,
}

struct DraftState {
    model: draft::Draft,
    work: draft::Workspace,
}

pub struct Pipeline {
    host_relays: HostRelays,
    input: Input,
    output: Output,
    ranks: Vec<DeviceRank>,
    plan: Vec<Rank>,
    ranges: Vec<Range<usize>>,
    attention: AttentionLayout,
    residual: ResidualLayout,
    hash: EngramHash,
    shape: WindowShape,
    pool: CachePool,
    links: Links,
    draft: Option<DraftState>,
}

impl Pipeline {
    pub fn load(
        devices: &[String],
        model: &Path,
        table_dir: &Path,
        settings: Settings,
    ) -> Result<Self> {
        Self::load_with_transport(devices, model, table_dir, settings, Transport::Host)
    }

    pub fn load_with_transport(
        devices: &[String],
        model: &Path,
        table_dir: &Path,
        settings: Settings,
        transport: Transport,
    ) -> Result<Self> {
        Self::load_prepared(
            devices,
            Checkpoint::open(model, false)?,
            table_dir,
            settings,
            transport,
            None,
        )
    }

    pub fn load_drafting(
        devices: &[String],
        model: &Path,
        table_dir: &Path,
        settings: Settings,
        transport: Transport,
        active: usize,
    ) -> Result<Self> {
        Self::load_prepared(
            devices,
            Checkpoint::open(model, true)?,
            table_dir,
            settings,
            transport,
            Some(active),
        )
    }

    pub fn load_prepared(
        devices: &[String],
        checkpoint: Checkpoint,
        table_dir: &Path,
        settings: Settings,
        transport: Transport,
        draft_requests: Option<usize>,
    ) -> Result<Self> {
        Self::load_prepared_observed(
            devices,
            checkpoint,
            table_dir,
            settings,
            transport,
            draft_requests,
            false,
            &mut |_| {},
        )
    }

    pub fn load_prepared_observed(
        devices: &[String],
        checkpoint: Checkpoint,
        table_dir: &Path,
        settings: Settings,
        transport: Transport,
        draft_requests: Option<usize>,
        auto_kv: bool,
        observe: &mut dyn FnMut(LoadProgress),
    ) -> Result<Self> {
        ensure!(
            !devices.is_empty()
                && devices.iter().collect::<BTreeSet<_>>().len() == devices.len()
                && (1..=4096).contains(&settings.batch_rows),
            "invalid DeepSeek GPU or batch geometry"
        );
        let Checkpoint {
            root,
            weights,
            attention,
            draft: draft_layout,
        } = checkpoint;
        weights.check_load()?;
        ensure!(
            draft_requests.is_some() == draft_layout.is_some(),
            "DeepSeek draft setup does not match the prepared checkpoint"
        );
        if let Some((n, d)) = draft_requests.zip(draft_layout.as_ref()) {
            ensure!(
                (1..=8).contains(&n)
                    && settings.context <= d.context
                    && n * (1 + d.depth) <= settings.batch_rows,
                "DeepSeek draft does not fit the configured batch"
            );
        }
        let model = root.as_path();
        let experts = ExpertLayout::open(model)?;
        let residual = ResidualLayout::open(model)?;
        let rotary = Rotary::open(model)?;
        let hash = EngramHash::open(model)?;
        let mut tables = EngramTable::open(model, table_dir)?
            .into_iter()
            .map(|table| (table.geometry.layer, table))
            .collect::<BTreeMap<_, _>>();
        let minimum_pool = CachePool::new(settings.kv_tokens, PAGE)?;
        let mut pool = if auto_kv {
            CachePool::new(PAGE, PAGE)?
        } else {
            minimum_pool
        };
        let shape = WindowShape::new(
            attention.window,
            settings.state_slots,
            settings.batch_rows,
            settings.context,
        )?;
        let mut gpus = Vec::with_capacity(devices.len());
        let mut budgets = Vec::with_capacity(devices.len());
        let mut initial_free = Vec::with_capacity(devices.len());
        for id in devices {
            weights.check_load()?;
            let mut g = Gpu::open_ampweave(id)?;
            g.full_precision_reduction(true)?;
            g.set_stable_fp16_matmul(true);
            g.deepseek_projection_tiles = true;
            let free = g.memory()?.0 as u64;
            initial_free.push(free);
            budgets.push(Budget {
                available: settings.vram_limit.map_or(free, |n| n.min(free)),
                fixed: settings.workspace_bytes,
            });
            gpus.push(g);
        }
        let capture = draft_layout
            .as_ref()
            .map(|d| {
                d.capture_after()
                    .into_iter()
                    .min()
                    .context("missing DSpark capture layer")
            })
            .transpose()?;
        let plan =
            attention.place_with_capture(&weights, minimum_pool, shape, PAGE, &budgets, capture)?;
        let ranges = plan
            .iter()
            .map(|r| r.stage.layers.clone())
            .collect::<Vec<_>>();
        let mut edges = relay_edges(&attention, &ranges)?;
        if draft_requests.is_some() && gpus.len() > 1 {
            edges.insert((0, gpus.len() - 1));
        }
        let links = Links::new(
            edges
                .into_iter()
                .map(|(from, to)| -> Result<_> {
                    weights.check_load()?;
                    let route = if transport == Transport::Host {
                        Route::Host
                    } else {
                        let pattern = peer::sample(&gpus[from])?;
                        match peer::verify(&gpus[to], &pattern) {
                            Ok(()) => Route::Peer,
                            Err(error)
                                if transport == Transport::PreferPeer
                                    && peer::access_unavailable(&error) =>
                            {
                                Route::HostFallback
                            }
                            Err(error) => {
                                return Err(error).with_context(|| {
                                    format!("DeepSeek peer link rank {from} to rank {to}")
                                });
                            }
                        }
                    };
                    Ok(((from, to), route))
                })
                .collect::<Result<Vec<_>>>()?,
        );
        let expected = attention.layers.len();
        let mut staged = 0;
        observe(LoadProgress::Trunk { staged, expected });
        let mut ranks = Vec::with_capacity(gpus.len());
        for (g, range) in gpus.into_iter().zip(&ranges) {
            weights.check_load()?;
            g.ctx.bind_to_thread()?;
            let stage = Stage::load_observed(
                &g,
                &weights,
                &attention,
                experts,
                residual,
                &rotary,
                range.clone(),
                &mut || {
                    staged += 1;
                    observe(LoadProgress::Trunk { staged, expected });
                },
            )
            .with_context(|| format!("load DeepSeek layers {range:?}"))?;
            weights.check_load()?;
            let work = stage.workspace(&g, settings.batch_rows)?;
            let state = stage.state(&g, pool, &rotary, shape, PAGE)?;
            let mut engrams = BTreeMap::new();
            for layer in range.clone() {
                if let Some(table) = tables.remove(&layer) {
                    let op = Engram::load(&g, model, &weights, layer)?;
                    let scratch = op.scratch(&g, settings.batch_rows)?;
                    engrams.insert(layer, (Arc::new(table), op, scratch));
                }
            }
            g.synchronize()?;
            ranks.push(DeviceRank {
                stage,
                work,
                state,
                engrams,
                gpu: g,
            });
        }
        ensure!(
            tables.is_empty(),
            "DeepSeek Engram layers are outside the trunk"
        );
        weights.check_load()?;
        observe(LoadProgress::Runtime);
        let first = &ranks[0].gpu;
        first.ctx.bind_to_thread()?;
        let input = Input::load(first, &weights, residual)?;
        let last = &ranks.last().unwrap().gpu;
        last.ctx.bind_to_thread()?;
        let staging = last.staging_scope();
        let output = Output::load(last, &weights, residual)?;
        let draft = draft_requests
            .zip(draft_layout)
            .map(|(requests, layout)| -> Result<_> {
                let draft = draft::Draft::load_prepared(
                    last, &weights, layout, &attention, experts, residual, rotary,
                )?;
                let work = draft.workspace_with_slots(last, requests, settings.state_slots)?;
                Ok(DraftState { model: draft, work })
            })
            .transpose()?;
        staging.finish()?;
        last.synchronize()?;
        let mut host_relays = HostRelays::new();
        for ((from, to), link) in links.iter() {
            if !link.route().is_peer()
                && let Some(relay) = HostRelay::available(&ranks[from].gpu, &ranks[to].gpu)?
            {
                host_relays.insert((from, to), relay);
            }
        }
        if auto_kv {
            // Measure the remaining device memory after weights, work buffers,
            // draft and local windows are resident on their actual ranks.
            let mut pages = (i32::MAX as u64) / PAGE as u64;
            for (i, rank) in ranks.iter().enumerate() {
                rank.gpu.ctx.bind_to_thread()?;
                rank.gpu.synchronize()?;
                let free = rank.gpu.memory()?.0 as u64;
                let used = initial_free[i].saturating_sub(free);
                let room = free
                    .min(budgets[i].available.saturating_sub(used))
                    .saturating_sub(settings.workspace_bytes);
                if let Some(fit) = room.checked_div(rank.state.single_page_bytes()?) {
                    pages = pages.min(fit);
                }
            }
            let tokens = pages as usize * PAGE;
            ensure!(
                tokens >= settings.kv_tokens,
                "DeepSeek automatic KV is below its token floor"
            );
            pool = CachePool::new(tokens, PAGE)?;
            for rank in &mut ranks {
                weights.check_load()?;
                rank.gpu.ctx.bind_to_thread()?;
                rank.stage
                    .grow_empty_cache(&rank.gpu, &mut rank.state, pool)?;
                rank.gpu.synchronize()?;
            }
        }
        Ok(Self {
            host_relays,
            input,
            output,
            ranks,
            plan,
            ranges,
            attention,
            residual,
            hash,
            shape,
            pool,
            links,
            draft,
        })
    }

    pub fn placement(&self) -> &[Rank] {
        &self.plan
    }

    pub fn transport_links(&self) -> &Links {
        &self.links
    }

    pub fn context(&self) -> usize {
        self.shape.context()
    }

    pub fn kv_tokens(&self) -> usize {
        self.pool.tokens()
    }

    pub fn state_slots(&self) -> usize {
        self.shape.slots()
    }

    pub fn lookback(&self) -> usize {
        self.hash.lookback()
    }

    pub fn draft_depth(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.model.layout().depth)
    }

    pub fn reset(&mut self, slot: usize) -> Result<()> {
        for rank in &mut self.ranks {
            rank.gpu.ctx.bind_to_thread()?;
            rank.stage.reset_slot(&rank.gpu, &mut rank.state, slot)?;
        }
        if let Some(d) = &mut self.draft {
            d.work.reset_slot(slot)?;
        }
        Ok(())
    }

    pub fn restore_prefix(&mut self, source: usize, destination: usize) -> Result<()> {
        for rank in &mut self.ranks {
            rank.gpu.ctx.bind_to_thread()?;
            rank.stage
                .restore_prefix(&rank.gpu, &mut rank.state, source, destination)?;
        }
        if let Some(d) = &mut self.draft {
            let last = &self.ranks.last().unwrap().gpu;
            d.work.fork_slot(last, source, destination)?;
        }
        Ok(())
    }

    /// The draft context is published separately, after verification.
    pub fn fork_slot(&mut self, source: usize, destination: usize) -> Result<()> {
        for rank in &mut self.ranks {
            rank.gpu.ctx.bind_to_thread()?;
            rank.stage
                .fork_slot(&rank.gpu, &mut rank.state, source, destination)?;
        }
        Ok(())
    }

    /// Return logits only for segments that request a score. Segments are
    /// packed in caller order and can mix prefill with single-token decode.
    pub fn forward(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Vec<f32>>> {
        let rows = score_indices(segments, false)?;
        let residual = self.forward_impl(segments, None)?;
        let last = &self.ranks.last().unwrap().gpu;
        self.output.score(last, &residual, &rows)
    }

    /// Extract selected target rows on the output rank. DSpark needs the tail
    /// of each committed sequence, not a copy of every intermediate layer.
    pub fn forward_with_draft_features(
        &mut self,
        segments: &[Segment<'_>],
        draft: &DraftLayout,
        rows: &[u32],
    ) -> Result<(Vec<Vec<f32>>, CudaSlice<u16>)> {
        let mut capture = self.capture(segments, draft, rows)?;
        let score_rows = score_indices(segments, false)?;
        let residual = self.forward_impl(segments, Some(&mut capture))?;
        let last = &self.ranks.last().unwrap().gpu;
        let logits = self.output.score(last, &residual, &score_rows)?;
        Ok((logits, capture.finish()?))
    }

    fn capture(
        &self,
        segments: &[Segment<'_>],
        draft: &DraftLayout,
        rows: &[u32],
    ) -> Result<DraftFeatures> {
        let layers = draft.capture_after();
        let range = self.ranges.last().context("no DeepSeek output rank")?;
        ensure!(
            layers.iter().all(|i| range.contains(i)),
            "DeepSeek draft layers must be on the output rank"
        );
        let count = segments
            .iter()
            .try_fold(0usize, |n, s| n.checked_add(s.tokens.len()))
            .context("DeepSeek batch row count overflow")?;
        let g = &self.ranks.last().context("no DeepSeek output device")?.gpu;
        g.ctx.bind_to_thread()?;
        DraftFeatures::new(g, self.residual, &layers, rows, count)
    }

    pub(super) fn forward_committed(
        &mut self,
        segments: &[Segment<'_>],
        greedy: bool,
    ) -> Result<Vec<ScoreRow>> {
        let mut capture = if let Some(d) = &self.draft {
            let width = d.model.layout().window;
            let mut offset = 0usize;
            let mut rows = Vec::new();
            for s in segments {
                let end = offset + s.tokens.len();
                rows.extend((offset.max(end.saturating_sub(width))..end).map(|i| i as u32));
                offset = end;
            }
            Some(self.capture(segments, d.model.layout(), &rows)?)
        } else {
            None
        };
        let rows = score_indices(segments, false)?;
        let residual = self.forward_impl(segments, capture.as_mut())?;
        if let Some(capture) = capture {
            let spans = segments.iter().map(segment_span).collect::<Vec<_>>();
            self.commit_features(&spans, &capture.finish()?, None)?;
        }
        let last = &self.ranks.last().unwrap().gpu;
        if greedy {
            Ok(self
                .output
                .greedy(last, &residual, &rows)?
                .into_iter()
                .map(ScoreRow::from_pick)
                .collect())
        } else {
            Ok(self
                .output
                .score(last, &residual, &rows)?
                .into_iter()
                .map(ScoreRow::Logits)
                .collect())
        }
    }

    pub(super) fn propose(
        &mut self,
        slots: &[(usize, usize)],
        anchors: &[u32],
    ) -> Result<Vec<Vec<u32>>> {
        let d = self.draft.as_mut().context("DeepSeek drafting disabled")?;
        let mut block = d.model.prepare_cached(&mut d.work, slots)?;
        let ids = block.block_ids(anchors)?;
        let first = &self.ranks[0].gpu;
        let last = &self.ranks.last().unwrap().gpu;
        first.ctx.bind_to_thread()?;
        let mut hidden = self.input.forward(first, &ids)?;
        if self.ranks.len() > 1 {
            let to = self.ranks.len() - 1;
            let link = self
                .links
                .get(0, to)
                .context("unplanned DeepSeek draft link")?;
            hidden =
                hidden.transfer_routed(first, last, link, self.host_relays.get_mut(&(0, to)))?;
        }
        last.ctx.bind_to_thread()?;
        block.propose_embedded(
            last,
            &self.output,
            anchors,
            hidden,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
    }

    pub(super) fn verify(
        &mut self,
        segments: &[Segment<'_>],
    ) -> Result<(Vec<Option<u32>>, CudaSlice<u16>)> {
        let d = self.draft.as_ref().context("DeepSeek drafting disabled")?;
        let rows = score_indices(segments, true)?;
        ensure!(
            segments
                .iter()
                .all(|s| s.score && s.tokens.len() <= d.model.layout().window),
            "invalid DeepSeek verification span"
        );
        let selected = rows.iter().map(|&i| i as u32).collect::<Vec<_>>();
        let mut capture = self.capture(segments, d.model.layout(), &selected)?;
        let residual = self.forward_impl(segments, Some(&mut capture))?;
        let last = &self.ranks.last().unwrap().gpu;
        let tokens = self.output.greedy(last, &residual, &rows)?;
        Ok((tokens, capture.finish()?))
    }

    pub(super) fn commit_features(
        &mut self,
        spans: &[WindowSequence],
        features: &CudaSlice<u16>,
        selected: Option<&[i32]>,
    ) -> Result<()> {
        let last = &self.ranks.last().unwrap().gpu;
        last.ctx.bind_to_thread()?;
        let d = self.draft.as_mut().context("DeepSeek drafting disabled")?;
        let selected = if let Some(rows) = selected {
            let width = d.model.layout().context_width();
            let mut gathered = unsafe { last.overwritten(rows.len() * width)? };
            last.gather(rows, features, &mut gathered, width)?;
            Some(gathered)
        } else {
            None
        };
        d.model.commit(
            last,
            &mut d.work,
            spans,
            selected.as_ref().unwrap_or(features),
        )
    }

    fn forward_impl(
        &mut self,
        segments: &[Segment<'_>],
        mut capture: Option<&mut DraftFeatures>,
    ) -> Result<ResidualBatch> {
        let requests = segments
            .iter()
            .map(|s| CacheSequence {
                pages: s.pages,
                window: WindowSequence {
                    slot: s.slot,
                    start: s.position,
                    rows: s.tokens.len(),
                },
            })
            .collect::<Vec<_>>();
        let cache = CacheBatch::new(self.shape, self.pool, &requests)?;
        let mut ids = Vec::new();
        for s in segments {
            ensure!(
                s.preceding.len() == s.position.min(self.lookback()),
                "invalid DeepSeek Engram lookback"
            );
            ids.extend_from_slice(s.tokens);
        }
        let history = segments
            .iter()
            .map(|s| s.preceding.iter().copied().map(Some).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let current = segments
            .iter()
            .map(|s| s.tokens.iter().copied().map(Some).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        // Every table address depends only on token history, not hidden states.
        // Start both gathers before the first projection, in consumption order.
        let mut reads = BTreeMap::new();
        for rank in &self.ranks {
            for (&layer, (table, _, _)) in &rank.engrams {
                let queries = history
                    .iter()
                    .zip(&current)
                    .map(|(preceding, tokens)| EngramQuery {
                        hash: &self.hash,
                        preceding,
                        tokens,
                    });
                reads.insert(layer, table.prefetch_fp16(queries)?);
            }
        }
        let first = &self.ranks[0].gpu;
        first.ctx.bind_to_thread()?;
        let mut residual = self.input.forward(first, &ids)?;
        let mut link = StageLink::new_routed(
            &cache,
            &self.attention,
            &self.ranges,
            &self.links,
            &mut self.host_relays,
        )?;
        for index in 0..self.ranks.len() {
            let (earlier, rest) = self.ranks.split_at_mut(index);
            let rank = &mut rest[0];
            let g = &rank.gpu;
            if let Some(source) = earlier.last() {
                residual = link.relay_residual(&residual, &source.gpu, g)?;
            }
            g.ctx.bind_to_thread()?;
            link.advance_observed(
                &rank.stage,
                g,
                &mut rank.work,
                &mut rank.state,
                &mut residual,
                None,
                |layer, block| {
                    if let Some((_, op, work)) = rank.engrams.get_mut(&layer) {
                        let rows = reads
                            .remove(&layer)
                            .context("missing DeepSeek Engram gather")?
                            .finish()?;
                        ensure!(
                            rows.len() == ids.len() * op.layout.wkv.input && ids.len() <= work.rows,
                            "invalid DeepSeek gathered embedding shape"
                        );
                        op.apply_embedding(g, work, &rows, &[], block.stream_values_mut())?;
                    }
                    Ok(())
                },
                |layer, block| {
                    if let Some(capture) = capture.as_deref_mut() {
                        capture.observe(g, layer, block)?;
                    }
                    Ok(())
                },
            )?;
        }
        link.finish()?;
        Ok(residual)
    }
}

pub(super) fn segment_span(s: &Segment<'_>) -> WindowSequence {
    WindowSequence {
        slot: s.slot,
        start: s.position,
        rows: s.tokens.len(),
    }
}

fn score_indices(segments: &[Segment<'_>], all: bool) -> Result<Vec<i32>> {
    let mut offset = 0usize;
    let mut rows = Vec::new();
    for s in segments {
        let end = offset
            .checked_add(s.tokens.len())
            .context("DeepSeek batch overflow")?;
        ensure!(
            !s.tokens.is_empty() && end <= 4096,
            "invalid DeepSeek score span"
        );
        if s.score {
            let start = if all { offset } else { end - 1 };
            rows.extend((start..end).map(|r| r as i32));
        }
        offset = end;
    }
    Ok(rows)
}

fn relay_edges(
    attention: &AttentionLayout,
    ranges: &[Range<usize>],
) -> Result<BTreeSet<(usize, usize)>> {
    let mut edges = BTreeSet::new();
    for (dst, range) in ranges.iter().enumerate().skip(1) {
        edges.insert((dst - 1, dst));
        let deps = attention.dependencies(range.clone())?;
        let owners = deps
            .caches
            .iter()
            .filter(|c| !c.writes)
            .map(|c| c.owner)
            .chain(deps.remote_selections)
            .chain(deps.remote_candidates);
        for layer in owners {
            let src = ranges[..dst]
                .iter()
                .position(|r| r.contains(&layer))
                .context("DeepSeek relay publisher is outside preceding ranks")?;
            edges.insert((src, dst));
        }
    }
    Ok(edges)
}
