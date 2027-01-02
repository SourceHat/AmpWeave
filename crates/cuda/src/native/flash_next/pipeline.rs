//! Contiguous rank placement for the original Flash Next text trunk.
use super::{layer, ple, qsa::Span, residual};
use crate::native::{
    Const, Gpu, PARTITIONED_FP16_BYTES, Ptr,
    exl3::PackedLinear,
    glm5::{
        edge::Embedding,
        linear::{Matrix, Projections},
        peer,
    },
    host_relay::HostRelay,
    inkling_q8::{Encoding, PageTable, ResidentPageTable},
    qwen_hybrid::vision::{Encoder, StoredImage},
    status,
};
use ampweave_core::{
    ampweave::{
        PAGE,
        vision::{ImageInput, ImageRejection},
    },
    flash_next::{DecoderLayout, NgramTable, prefix},
    glm5::placement::{Budget, InsufficientBudget, Stage},
    model::WeightArchive,
    qwen_hybrid::{
        LayerKind, TEXT,
        vision::{ImageSpan, Layout as VisionLayout},
    },
    scheduler::{PageIds, RecurrentPrefixRetention},
    transport::{Links, Route},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DeviceRepr};
use std::{collections::HashMap, ops::Range, path::Path, rc::Rc, sync::Arc};

#[cfg(test)]
mod budget_test;
mod compact;
mod drafting;
#[cfg(test)]
mod head_test;
#[cfg(test)]
mod mixed_draft_test;
mod packing;
#[cfg(test)]
mod page_table_test;
mod proposal_head;
mod score_panels;
pub use crate::native::glm5::moe::DraftExpertPrecision;
use drafting::Runtime as DraftRuntime;
use packing::{Packed, PageChecks};
use proposal_head::Int8Head;
use score_panels::ScorePanels;

unsafe extern "C" {
    fn ampweave_flash_next_vision_expand(
        stream: Ptr,
        values: Const,
        residual: Ptr,
        rows: i32,
        hidden: i32,
        streams: i32,
    ) -> i32;
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub context: usize,
    pub pool: usize,
    pub rows: usize,
    pub slots: usize,
    pub rewind: usize,
    pub cache_encoding: Encoding,
    pub partitioned_projections: bool,
    pub vision: bool,
    pub draft: Option<DraftLimits>,
    pub vram_limit_bytes: Option<u64>,
    pub reserve_bytes: u64,
    /// Allowance for shared workspaces and runtime allocation rounding.
    pub workspace_bytes: u64,
}

#[derive(Clone, Copy)]
struct PrefixLaunch {
    active: usize,
    exact: Option<usize>,
    tune_prefill: bool,
    auto_kv: Option<AutoKv>,
}

#[derive(Clone, Copy)]
pub struct AutoKv {
    pub utilization: f64,
    /// Add serving slots only when the pool can cover this much per slot.
    /// This does not limit the length of any individual request.
    pub tokens_per_slot: Option<usize>,
}

const QWEN4_IDLE_CHUNKS: [usize; 2] = [2048, 1024];
// Upper bound for the extra shared buffers of the tested Qwen4 text geometry.
const QWEN4_EXTRA_BYTES_PER_ROW: u64 = 1 << 20;
const MAX_PAGED_KV_TOKENS: usize = u16::MAX as usize * PAGE;

#[derive(Clone, Copy)]
pub struct DraftLimits {
    pub active_slots: usize,
    pub depth: usize,
    /// Retain an INT8 copy of the dense Qwen4 head for draft proposals only.
    pub int8_head: bool,
    pub expert_precision: DraftExpertPrecision,
}

pub const QWEN4_MAX_DRAFT_DEPTH: u8 = 4;
// Lookup uses the extra PLE and QSA history, independently of neural MTP.
pub const QWEN4_MAX_LOOKUP_DEPTH: u8 = super::prompt_lookup::MAX_LOOKUP_DEPTH;

#[derive(Clone, Copy)]
pub enum Transport {
    Host,
    PreferPeer,
    RequirePeer,
}

#[derive(Clone)]
pub struct Segment<'a> {
    /// Immediately preceding tokens for PLE; only its bounded suffix is read.
    pub preceding: &'a [u32],
    pub tokens: &'a [u32],
    pub position: usize,
    pub slot: usize,
    pub pages: PageIds,
    pub reset: bool,
    pub score: bool,
}

impl Segment<'_> {
    fn end(&self) -> usize {
        self.position + self.tokens.len()
    }
}

struct RankPages(Vec<ResidentPageTable>);

impl RankPages {
    fn new(gpu: &Gpu, limits: Limits) -> Result<Self> {
        let pages = limits.context.div_ceil(PAGE);
        Ok(Self(
            (0..limits.slots)
                .map(|_| ResidentPageTable::new(gpu, pages, limits.pool))
                .collect::<Result<_>>()?,
        ))
    }

    fn stage(&mut self, gpu: &Gpu, jobs: &[Segment<'_>]) -> Result<Vec<Rc<PageTable>>> {
        jobs.iter()
            .map(|job| {
                self.0
                    .get_mut(job.slot)
                    .context("invalid Flash Next page table slot")?
                    .stage(gpu, &job.pages)
            })
            .collect()
    }
}

fn spans<'a>(jobs: &[Segment<'_>], packed: &Packed, pages: &'a [Rc<PageTable>]) -> Vec<Span<'a>> {
    jobs.iter()
        .zip(packed.rows.iter().zip(pages))
        .map(|(job, (rows, pages))| Span {
            rows: rows.clone(),
            position: job.position,
            slot: job.slot,
            reset: job.reset,
            pages,
        })
        .collect()
}

struct PleSite {
    operator: ple::Ple,
    workspace: ple::Workspace,
    histories: Vec<ple::History>,
}

struct Head {
    mixer: residual::Mixer,
    workspace: residual::Workspace,
    head: Vocabulary,
    int8_proposals: Option<Int8Head>,
    compact: Option<compact::Compact>,
    use_int8_proposals: bool,
    selected: CudaSlice<f32>,
    input: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    best: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    winners: CudaSlice<i32>,
    vocabulary: usize,
    panel_rows: usize,
}

enum Vocabulary {
    Packed(PackedLinear, CudaSlice<f32>),
    Dense(Matrix, Projections),
}

type VerificationScores = (Vec<Option<u32>>, ScorePanels);

fn shared_score_tail(greedy: usize, sampled: usize, panel: usize) -> Option<(usize, usize)> {
    let g = greedy % panel;
    let s = sampled % panel;
    (g != 0 && s != 0 && g + s <= panel).then_some((g, s))
}

struct VisionSite {
    encoder: Option<Encoder>,
    merge: usize,
    width: usize,
    max_image_tokens: usize,
    image_token: u32,
    images: HashMap<usize, Vec<StoredImage>>,
}

struct Rank {
    layers: Vec<(usize, layer::Layer, layer::State)>,
    dense: Option<layer::Workspace>,
    indexed: Option<layer::Workspace>,
    embed: Option<Embedding>,
    vision: Option<VisionSite>,
    ple: Option<PleSite>,
    head: Option<Head>,
    draft_embeddings: Option<CudaSlice<u16>>,
    draft: Option<DraftRuntime>,
    pages: RankPages,
    residual: CudaSlice<f32>,
    gpu: Gpu,
}

pub struct Pipeline {
    ranks: Vec<Rank>,
    plan: Vec<Stage>,
    handoffs: Vec<RankLink>,
    draft_handoff: RankLink,
    links: Links,
    layout: Arc<DecoderLayout>,
    limits: Limits,
    input_memory: Vec<u64>,
    page_checks: PageChecks,
}

enum RankLink {
    Peer(peer::Handoff),
    Queued(HostRelay),
    Blocking,
}

impl RankLink {
    fn host(source: &Gpu, dest: &Gpu) -> Result<Self> {
        Ok(
            HostRelay::available(&source.stream, &dest.stream)?
                .map_or(Self::Blocking, Self::Queued),
        )
    }

    fn copy<T: DeviceRepr>(
        &mut self,
        source: &Gpu,
        dest: &Gpu,
        from: &CudaSlice<T>,
        to: &mut CudaSlice<T>,
        words: usize,
    ) -> Result<()> {
        const MIN_QUEUED_BYTES: usize = 128 << 10;
        match self {
            Self::Peer(link) => link.copy(dest, from, to, words),
            Self::Queued(link) if words.saturating_mul(size_of::<T>()) >= MIN_QUEUED_BYTES => {
                link.copy_activation(from, to, words)
            }
            _ => {
                let host = source.download_prefix(from, words)?;
                dest.ctx.bind_to_thread()?;
                Ok(dest.stream.memcpy_htod(&host, &mut to.slice_mut(..words))?)
            }
        }
    }
}

/// Probe-only activation comparison. The worker never serializes these rows.
pub struct Observation {
    pub layer: usize,
    pub residual: Vec<f32>,
    pub experts: Vec<i32>,
}

/// In-memory hand-off used by the sequential text-only diagnostic.
pub enum ProbeOutput {
    Residual(Vec<f32>),
    Scores(Vec<Vec<f32>>),
}

impl Pipeline {
    /// Load the exact serving operators for a prefix of the trunk, for
    /// numerical diagnosis on a single admitted device.
    pub fn load_prefix_probe(
        dir: &Path,
        device: &str,
        limits: Limits,
        layers: usize,
    ) -> Result<Self> {
        Self::load_probe_stage(dir, device, limits, 0..layers)
    }

    /// Load one contiguous slice with the same operators and weight layout as
    /// serving, without holding the other slices resident at the same time.
    pub fn load_probe_stage(
        dir: &Path,
        device: &str,
        limits: Limits,
        layers: Range<usize>,
    ) -> Result<Self> {
        let layout = Arc::new(DecoderLayout::read(dir)?);
        ensure!(
            !layers.is_empty()
                && layers.end <= layout.text.num_hidden_layers
                && (1..=layout.text.max_position_embeddings).contains(&limits.context)
                && limits.context <= limits.pool
                && limits.pool.is_multiple_of(PAGE)
                && (1..=4096).contains(&limits.rows)
                && (1..=64).contains(&limits.slots)
                && !limits.vision
                && limits.draft.is_none(),
            "invalid Flash Next prefix probe geometry"
        );
        let a = layout.open_weights(dir)?;
        let gpu = Gpu::open_ampweave(device)?;
        let free = gpu.memory()?.0 as u64;
        let t = &layout.text;
        let cache_per_layer = limits.pool
            * (t.q8_bytes_per_attention_visit() + layout.index.pooled_bytes_per_token())
            + limits.slots * (layout.index.group - 1 + limits.rewind) * layout.index.width * 2;
        let weights = layout.trunk_weight_bytes(&a)?;
        let mut estimated_bytes = weights[layers.clone()].iter().sum::<u64>()
            + limits.workspace_with_partitions()?
            + (layers.len() * cache_per_layer.max(limits.slots * t.recurrent_bytes_per_visit()))
                as u64;
        if layers.start == 0 {
            estimated_bytes += a.tensor(&format!("{TEXT}.embed_tokens.weight"))?.byte_len();
        }
        if layers.end == t.num_hidden_layers {
            estimated_bytes += a
                .tensors
                .iter()
                .filter(|(k, _)| {
                    k.starts_with("lm_head.")
                        || k.strip_prefix(TEXT)
                            .is_some_and(|name| name.starts_with(".hyper_connection_mixer."))
                })
                .map(|(_, weight)| weight.byte_len())
                .sum::<u64>();
        }
        ensure!(
            estimated_bytes <= limits.budget(free),
            "Flash Next probe stage does not fit the selected device"
        );
        let stage = Stage {
            layers,
            estimated_bytes,
        };
        let rank = Rank::load(gpu, dir, &a, layout.clone(), &stage, limits, None, None)?;
        Ok(Self {
            ranks: vec![rank],
            plan: vec![stage],
            handoffs: Vec::new(),
            draft_handoff: RankLink::Blocking,
            links: Links::default(),
            layout,
            limits,
            input_memory: vec![free],
            page_checks: PageChecks::default(),
        })
    }

    /// Pass activations between sequential diagnostic stages in memory. Only
    /// the first stage embeds tokens, and only the final stage scores them.
    pub fn forward_probe_stage(
        &mut self,
        segments: &[Segment<'_>],
        residual: Option<&[f32]>,
        trace: Option<&mut Vec<Observation>>,
    ) -> Result<ProbeOutput> {
        let packed = self.pack(segments, None)?;
        let [rank] = self.ranks.as_mut_slice() else {
            anyhow::bail!("expected one Flash Next probe stage");
        };
        ensure!(
            !self.limits.vision && self.limits.draft.is_none(),
            "Flash Next staged probe is text-only"
        );
        rank.gpu.ctx.bind_to_thread()?;
        let width = self.layout.text.hidden_size * self.layout.streams;
        let elements = packed.ids.len() * width;
        match residual {
            None => rank.embed(&self.layout, &packed, segments)?,
            Some(src) => {
                ensure!(
                    rank.embed.is_none() && src.len() == elements,
                    "invalid Flash Next diagnostic residual"
                );
                rank.gpu
                    .stream
                    .memcpy_htod(src, &mut rank.residual.slice_mut(..elements))?;
            }
        }
        rank.forward(&self.layout, &packed, segments, &[], trace)?;
        if let Some(head) = rank.head.as_mut() {
            let rows = segments
                .iter()
                .zip(&packed.rows)
                .filter_map(|(s, r)| s.score.then_some(r.end - 1))
                .collect::<Vec<_>>();
            if rows.is_empty() {
                rank.gpu.synchronize()?;
                return Ok(ProbeOutput::Scores(Vec::new()));
            }
            Ok(ProbeOutput::Scores(head.score(
                &rank.gpu,
                &rank.residual,
                &rows,
                width,
            )?))
        } else {
            Ok(ProbeOutput::Residual(
                rank.gpu.download_prefix(&rank.residual, elements)?,
            ))
        }
    }

    pub fn load(
        dir: &Path,
        devices: &[String],
        limits: Limits,
        transport: Transport,
    ) -> Result<Self> {
        let layout = Arc::new(DecoderLayout::read(dir)?);
        Self::load_layout(dir, devices, limits, transport, layout)
    }

    /// Choose the serving quota from the selected GPUs' budget before loading
    /// any weights. Explicit quotas are never reduced.
    pub fn load_for_serving(
        dir: &Path,
        devices: &[String],
        limits: Limits,
        transport: Transport,
        active: usize,
        exact_prefixes: Option<usize>,
    ) -> Result<(Self, RecurrentPrefixRetention)> {
        Self::load_for_serving_tuned(
            dir,
            devices,
            limits,
            transport,
            active,
            exact_prefixes,
            false,
            None,
        )
    }

    /// Select the faster idle prefill workspace when it fits at the existing prefix quota.
    /// With automatic KV sizing, `limits.pool` is the minimum pool and `active` is the slot cap.
    #[expect(clippy::too_many_arguments)]
    pub fn load_for_serving_tuned(
        dir: &Path,
        devices: &[String],
        limits: Limits,
        transport: Transport,
        active: usize,
        exact_prefixes: Option<usize>,
        tune_prefill: bool,
        auto_kv: Option<AutoKv>,
    ) -> Result<(Self, RecurrentPrefixRetention)> {
        Self::load_for_serving_with_vision(
            dir,
            devices,
            limits,
            transport,
            active,
            exact_prefixes,
            tune_prefill,
            auto_kv,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_for_serving_with_vision(
        dir: &Path,
        devices: &[String],
        limits: Limits,
        transport: Transport,
        active: usize,
        exact_prefixes: Option<usize>,
        tune_prefill: bool,
        auto_kv: Option<AutoKv>,
        cpu_vision: bool,
    ) -> Result<(Self, RecurrentPrefixRetention)> {
        let layout = Arc::new(DecoderLayout::read(dir)?);
        let prefixes = PrefixLaunch {
            active,
            exact: exact_prefixes,
            tune_prefill,
            auto_kv,
        };
        let (pipeline, entries) = Self::load_inner(
            dir,
            devices,
            limits,
            transport,
            layout,
            Some(prefixes),
            cpu_vision,
        )?;
        Ok((
            pipeline,
            entries.expect("serving placement chose a prefix quota"),
        ))
    }

    fn load_layout(
        dir: &Path,
        devices: &[String],
        limits: Limits,
        transport: Transport,
        layout: Arc<DecoderLayout>,
    ) -> Result<Self> {
        Self::load_inner(dir, devices, limits, transport, layout, None, false)
            .map(|(model, _)| model)
    }

    fn load_inner(
        dir: &Path,
        devices: &[String],
        mut limits: Limits,
        transport: Transport,
        layout: Arc<DecoderLayout>,
        prefixes: Option<PrefixLaunch>,
        cpu_vision: bool,
    ) -> Result<(Self, Option<RecurrentPrefixRetention>)> {
        if let Some(p) = &prefixes {
            // Use the active geometry for validation; final state slots come from placement.
            limits.slots = prefix::state_slots(
                p.active,
                RecurrentPrefixRetention::exact(p.exact.unwrap_or(0)),
            )?;
        }
        let auto_kv = prefixes.as_ref().and_then(|p| p.auto_kv);
        ensure!(
            (1..=layout.text.max_position_embeddings).contains(&limits.context)
                && (auto_kv.is_some() || limits.context <= limits.pool)
                && (1..=4096).contains(&limits.rows)
                && devices
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len()
                    == devices.len(),
            "invalid Flash Next pipeline geometry"
        );
        if let Some(draft) = limits.draft {
            let (max, slots) = if layout.is_qwen4_moe() {
                (
                    usize::from(QWEN4_MAX_LOOKUP_DEPTH),
                    limits.slots.min(prefix::MAX_STATE_SLOTS),
                )
            } else {
                (2, 8.min(limits.slots))
            };
            ensure!(
                (1..=max).contains(&draft.depth)
                    && draft.depth <= limits.rewind
                    && (1..=slots).contains(&draft.active_slots)
                    && limits.rows > draft.depth,
                "invalid Flash Next draft geometry"
            );
            ensure!(
                (!draft.int8_head && draft.expert_precision == DraftExpertPrecision::Original)
                    || layout.is_qwen4_moe(),
                "INT8 draft paths require native Qwen4 MoE"
            );
        }
        let a = layout.open_weights(dir)?;
        let mixer = (limits.draft.is_some() && !layout.is_qwen4_moe())
            .then(|| ampweave_core::flash_next::open_draft_mixer(dir))
            .transpose()?;
        let mixer = limits.draft.map(|_| mixer.as_ref().unwrap_or(&a));
        let mut vision = limits
            .vision
            .then(|| VisionLayout::inspect_flash_next(dir, &layout.text, &a))
            .transpose()?;
        let gpus = devices
            .iter()
            .map(|uuid| Gpu::open_ampweave(uuid))
            .collect::<Result<Vec<_>>>()?;
        let memory = gpus.iter().map(Gpu::memory).collect::<Result<Vec<_>>>()?;
        if let Some(auto) = auto_kv {
            ensure!(
                layout.is_qwen4_moe() && auto.utilization > 0.0 && auto.utilization <= 1.0,
                "automatic KV sizing requires Qwen4 and a valid GPU memory fraction"
            );
            for &(_, total) in &memory {
                let free_at_cap = total as u64 - (total as f64 * auto.utilization) as u64;
                limits.reserve_bytes = limits.reserve_bytes.max(free_at_cap);
            }
        }
        let input_memory = memory
            .into_iter()
            .map(|(free, _)| free as u64)
            .collect::<Vec<_>>();
        let place = |limits| {
            plan_ranks(
                &layout,
                &a,
                mixer,
                vision
                    .as_ref()
                    .filter(|_| !cpu_vision)
                    .map(|tower| tower.weight_bytes),
                &input_memory,
                limits,
            )
        };
        let (requested_context, minimum_pool) = (limits.context, limits.pool);
        let (plan, entries) = if let Some(p) = prefixes {
            let eligible = p.tune_prefill
                && supports_qwen4_preset(&layout, limits.vision)
                && gpus
                    .iter()
                    .all(|gpu| gpu.compute_capability().is_ok_and(|cap| cap == (8, 0)));
            let (entries, selected, plan) = if let Some(auto) = auto_kv {
                plan_auto_serving(p, auto, eligible, limits, place)?
            } else {
                plan_serving(p, layout.is_qwen4_moe(), eligible, limits, place)?
            };
            limits = selected;
            (plan, Some(entries))
        } else {
            (place(limits)?, None)
        };
        // Size the bulk KV pool after the weights and workspace are resident.
        let load_limits = if auto_kv.is_some() {
            Limits {
                pool: PAGE,
                context: PAGE,
                ..limits
            }
        } else {
            limits
        };
        let mut ranks = Vec::new();
        for (gpu, stage) in gpus.into_iter().zip(&plan) {
            gpu.ctx.bind_to_thread()?;
            ranks.push(Rank::load(
                gpu,
                dir,
                &a,
                layout.clone(),
                stage,
                load_limits,
                vision.take().map(|v| (v, cpu_vision)),
                if stage.layers.end == layout.text.num_hidden_layers {
                    mixer
                } else {
                    None
                },
            )?);
        }
        if auto_kv.is_some() {
            limits.context = requested_context;
            limits.pool = live_kv_pool(&layout, &ranks, &input_memory, limits)?;
            ensure!(
                limits.pool >= minimum_pool,
                "Qwen4 has room for {} KV tokens after loading, below the requested minimum of {minimum_pool}",
                limits.pool,
            );
            limits.context = requested_context.min(limits.pool);
            for (rank, &free_before) in ranks.iter_mut().zip(&input_memory) {
                rank.gpu.ctx.bind_to_thread()?;
                rank.allocate_kv(&layout, limits)?;
                let free_now = rank.gpu.memory()?.0 as u64;
                ensure!(
                    free_now >= free_before.saturating_sub(limits.budget(free_before)),
                    "allocated Qwen4 KV exceeds the configured VRAM budget"
                );
            }
        }
        let mut handoffs = Vec::with_capacity(ranks.len().saturating_sub(1));
        let mut routes = Vec::new();
        for edge in 0..ranks.len().saturating_sub(1) {
            let (left, right) = ranks.split_at_mut(edge + 1);
            let (source, dest) = (&mut left[edge], &mut right[0]);
            if !matches!(transport, Transport::Host) {
                let result = (|| -> Result<_> {
                    peer::verify(&dest.gpu, &peer::sample(&source.gpu)?)?;
                    peer::fill_residual(&source.gpu, &mut source.residual, edge as u32)?;
                    let mut handoff = peer::Handoff::new(&source.gpu, &dest.gpu)?;
                    handoff.copy(
                        &dest.gpu,
                        &source.residual,
                        &mut dest.residual,
                        source.residual.len(),
                    )?;
                    peer::check_residual(&dest.gpu, &dest.residual, edge as u32)?;
                    Ok(handoff)
                })();
                match result {
                    Ok(handoff) => {
                        handoffs.push(RankLink::Peer(handoff));
                        routes.push(((edge, edge + 1), Route::Peer));
                        continue;
                    }
                    Err(error)
                        if matches!(transport, Transport::PreferPeer)
                            && peer::access_unavailable(&error) => {}
                    Err(error) => return Err(error.context("verify Flash Next rank transport")),
                }
            }
            handoffs.push(if layout.is_qwen4_moe() {
                RankLink::host(&source.gpu, &dest.gpu)?
            } else {
                RankLink::Blocking
            });
            routes.push((
                (edge, edge + 1),
                if matches!(transport, Transport::Host) {
                    Route::Host
                } else {
                    Route::HostFallback
                },
            ));
        }
        let draft_handoff = if layout.is_qwen4_moe() && limits.draft.is_some() && ranks.len() > 2 {
            let last = ranks.len() - 1;
            let (source, dest) = (&ranks[0].gpu, &ranks[last].gpu);
            let (link, route) = if matches!(transport, Transport::Host) {
                (RankLink::host(source, dest)?, Route::Host)
            } else {
                match peer::sample(source).and_then(|sample| peer::verify(dest, &sample)) {
                    Ok(()) => (
                        RankLink::Peer(peer::Handoff::new(source, dest)?),
                        Route::Peer,
                    ),
                    Err(error)
                        if matches!(transport, Transport::PreferPeer)
                            && peer::access_unavailable(&error) =>
                    {
                        (RankLink::host(source, dest)?, Route::HostFallback)
                    }
                    Err(error) => {
                        return Err(error.context("verify Flash Next draft embedding edge"));
                    }
                }
            };
            routes.push(((0, last), route));
            link
        } else {
            RankLink::Blocking
        };
        Ok((
            Self {
                ranks,
                plan,
                handoffs,
                draft_handoff,
                links: Links::new(routes),
                layout,
                limits,
                input_memory,
                page_checks: PageChecks::default(),
            },
            entries,
        ))
    }

    pub fn stages(&self) -> &[Stage] {
        &self.plan
    }

    pub fn serving_capacity(
        &self,
        retained: RecurrentPrefixRetention,
    ) -> Result<(usize, usize, usize)> {
        let reserved = prefix::state_slots(1, retained)? - 1;
        Ok((
            self.limits.pool,
            self.limits.context,
            self.limits.slots - reserved,
        ))
    }
    pub fn peer_edges(&self) -> Vec<bool> {
        self.handoffs
            .iter()
            .map(|link| matches!(link, RankLink::Peer(_)))
            .collect()
    }

    pub fn transport_links(&self) -> &Links {
        &self.links
    }

    pub(super) fn prepare_prefill(&mut self, hint: Option<(&[u32], usize)>) {
        if let Some(site) = self.ranks.iter_mut().find_map(|rank| rank.ple.as_mut()) {
            site.operator.prepare_prefill(hint);
        }
    }

    pub(super) fn row_capacity(&self) -> usize {
        self.limits.rows
    }

    pub(super) fn serving_geometry(&self) -> (usize, usize, usize, bool) {
        let lookbehind = self
            .ranks
            .iter()
            .find_map(|r| r.ple.as_ref())
            .map_or(0, |ple| ple.operator.lookbehind());
        (
            self.limits.slots,
            self.limits.context,
            lookbehind,
            self.limits.vision,
        )
    }

    pub fn resident_bytes(&self) -> Result<Vec<u64>> {
        self.ranks
            .iter()
            .zip(&self.input_memory)
            .map(|(rank, start)| Ok(start.saturating_sub(rank.gpu.memory()?.0 as u64)))
            .collect()
    }

    pub fn copy_snapshot(&mut self, from: usize, to: usize) -> Result<()> {
        ensure!(
            from != to && from < self.limits.slots && to < self.limits.slots,
            "invalid Flash Next snapshot slots"
        );
        for rank in &mut self.ranks {
            rank.gpu.ctx.bind_to_thread()?;
            for (_, _, state) in &mut rank.layers {
                state.copy_recurrent_slot(&rank.gpu, from, to)?;
            }
            if let Some(p) = &mut rank.ple {
                let (a, b) = p.histories.split_at_mut(from.max(to));
                let (src, dst) = if from < to {
                    (&a[from], &mut b[0])
                } else {
                    (&b[0], &mut a[to])
                };
                dst.copy_from(&rank.gpu, src)?;
            }
            if let Some(draft) = &mut rank.draft {
                draft.copy_snapshot(&rank.gpu, from, to)?;
            }
        }
        Ok(())
    }

    /// Store image embeddings and their logical coordinates on the input rank.
    /// A restored prefix supplies coordinates only for images already in the cache.
    pub fn prepare_images(&mut self, slot: usize, images: Vec<ImageInput>) -> Result<()> {
        ensure!(slot < self.limits.slots, "invalid Flash Next image slot");
        let input = self
            .ranks
            .first_mut()
            .context("missing Flash Next input rank")?;
        let Some(site) = &mut input.vision else {
            return if images.is_empty() {
                Ok(())
            } else {
                Err(ImageRejection::Unsupported.into())
            };
        };
        input.gpu.ctx.bind_to_thread()?;
        site.images.remove(&slot);
        let mut last = 0;
        let mut stored = Vec::with_capacity(images.len());
        for image in images {
            let end = image
                .first_token
                .checked_add(image.tokens)
                .context("Flash Next image span overflow")?;
            ensure!(
                image.first_token >= last && image.tokens > 0 && end <= self.limits.context,
                "invalid Flash Next image coordinates"
            );
            last = end;
            let free = if site.encoder.is_some() && !image.patches.is_empty() {
                input.gpu.free_for_image()?
            } else {
                input.gpu.memory()?.0
            } as u64;
            let current = self.input_memory[0].saturating_sub(free);
            let available = free.saturating_sub(self.limits.reserve_bytes).min(
                self.limits
                    .vram_limit_bytes
                    .unwrap_or(u64::MAX)
                    .saturating_sub(current),
            );
            let value = if let Some(encoder) = &site.encoder {
                encoder.store(&input.gpu, image, usize::try_from(available)?)?
            } else {
                StoredImage::from_host(
                    &input.gpu,
                    image,
                    site.merge,
                    site.width,
                    available.try_into()?,
                )?
            };
            stored.push(value);
        }
        if !stored.is_empty() {
            site.images.insert(slot, stored);
        }
        Ok(())
    }

    pub fn forward(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Vec<f32>>> {
        self.forward_inner(segments, None)
    }

    pub fn forward_trace(
        &mut self,
        segments: &[Segment<'_>],
        trace: &mut Vec<Observation>,
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_inner(segments, Some(trace))
    }

    pub fn set_full_precision_reduction(&self, enabled: bool) -> Result<()> {
        for rank in &self.ranks {
            rank.gpu.ctx.bind_to_thread()?;
            rank.gpu.full_precision_reduction(enabled)?;
        }
        Ok(())
    }

    /// Whether this loaded text pipeline matches the tested SM80 kernel preset.
    pub fn supports_qwen4_auto_kernels(&self) -> bool {
        supports_qwen4_preset(&self.layout, self.limits.vision)
            && self
                .ranks
                .iter()
                .all(|rank| rank.gpu.compute_capability().is_ok_and(|cap| cap == (8, 0)))
    }

    pub fn recommended_idle_chunk(&self) -> usize {
        QWEN4_IDLE_CHUNKS
            .into_iter()
            .find(|&rows| rows <= self.limits.context && rows <= self.limits.rows)
            .unwrap_or(512)
    }

    pub fn set_stable_matmul(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.set_stable_fp16_matmul(enabled);
        }
    }

    pub(super) fn supports_sampled_scoring(&self) -> bool {
        self.layout.is_qwen4_moe()
    }

    pub(super) fn select_qwen4_recurrent(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.use_qwen4_fast_recurrent = enabled;
        }
    }

    pub(super) fn select_int8_proposals(&mut self, enabled: bool) -> Result<()> {
        let head = self
            .ranks
            .last_mut()
            .and_then(|rank| rank.head.as_mut())
            .context("missing Qwen4 proposal head")?;
        ensure!(
            !enabled || head.int8_proposals.is_some(),
            "INT8 proposal head was not reserved at load"
        );
        head.use_int8_proposals = enabled;
        Ok(())
    }

    pub(super) fn select_partitioned_projections(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.limits.partitioned_projections,
            "Flash Next partition workspace was not reserved at startup"
        );
        for rank in &mut self.ranks {
            rank.gpu.use_fp16_partitions = enabled;
        }
        Ok(())
    }

    pub(super) fn select_prefetched_projections(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.use_fp16_prefetch = enabled;
        }
        let qwen4 = enabled && self.layout.is_qwen4_moe();
        self.select_wide_prefetch(qwen4);
        self.select_wide_prefill(qwen4);
        self.select_batched_head(qwen4);
        self.select_compact_qsa(qwen4);
        self.select_wide_qsa(qwen4);
    }

    pub(super) fn select_wide_prefetch(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.use_fp16_wide_prefetch = enabled;
            rank.gpu.use_sm80_qwen4_prefetch =
                enabled && rank.gpu.compute_capability().is_ok_and(|cc| cc == (8, 0));
        }
    }

    pub(super) fn select_wide_prefill(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.use_fp16_wide_prefill = enabled;
            rank.gpu.use_fp16_tall_prefill =
                enabled && rank.gpu.compute_capability().is_ok_and(|cc| cc == (8, 0));
        }
    }

    pub(super) fn select_batched_head(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            if let Some(head) = &mut rank.head {
                head.panel_rows = if enabled { head.winners.len() } else { 4 };
            }
        }
    }

    pub(super) fn select_compact_qsa(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.use_compact_qsa = enabled;
            rank.gpu.use_paged_qsa =
                enabled && rank.gpu.compute_capability().is_ok_and(|cc| cc == (8, 0));
        }
    }

    pub(super) fn select_wide_qsa(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.use_wide_qsa = enabled;
        }
    }

    pub(super) fn select_pruned_qsa(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.use_pruned_qsa = enabled;
        }
    }

    pub(super) fn select_thin_projections(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.use_fp16_thin = enabled;
        }
    }

    pub(super) fn select_fused_residual_mix(&mut self, enabled: bool) {
        for rank in &mut self.ranks {
            rank.gpu.fuse_flash_next_residual = enabled;
        }
    }

    pub(super) fn select_paired_expert_projections(&mut self, enabled: bool) {
        let qwen4 = self.layout.is_qwen4_moe();
        for rank in &mut self.ranks {
            rank.gpu.select_paired_expert_projections(enabled, qwen4);
        }
    }

    pub(super) fn select_packed_projections(&mut self, enabled: bool) -> Result<()> {
        for rank in &mut self.ranks {
            rank.gpu.set_packed_fp16(enabled)?;
        }
        Ok(())
    }

    pub fn enable_resident_recurrent_qkv(&mut self) -> Result<()> {
        self.cache_recurrent_basis(false)
    }

    pub fn enable_resident_recurrent_output(&mut self) -> Result<()> {
        self.cache_recurrent_basis(true)
    }

    fn cache_recurrent_basis(&mut self, output: bool) -> Result<()> {
        let component = if output { "output" } else { "QKV" };
        let text = &self.layout.text;
        ensure!(
            !self.layout.is_qwen4_moe()
                && self.ranks.len() == 2
                && (text.hidden_size, text.conv_width()) == (2560, 10240)
                && (!output || text.linear_v_width() == 6144)
                && self.ranks.iter().all(|rank| rank.gpu.stable_fp16_matmul
                    && rank.gpu.compute_capability().is_ok_and(|cc| cc == (8, 0))),
            "resident recurrent {component} requires the two-rank Flash Next SM80 layout"
        );
        let counts = self
            .ranks
            .iter()
            .map(|rank| {
                rank.layers
                    .iter()
                    .filter(|(idx, _, _)| text.layer_types[*idx] == LayerKind::LinearAttention)
                    .count()
            })
            .collect::<Vec<_>>();
        ensure!(
            counts.iter().all(|&c| c != 0) && counts.iter().sum::<usize>() == 36,
            "unsupported recurrent {component} layer placement"
        );

        let width = if output {
            text.linear_v_width()
        } else {
            text.conv_width()
        };
        let per_layer = (text.hidden_size * width * std::mem::size_of::<u16>()) as u64;
        for (i, ((rank, count), &initial_free)) in self
            .ranks
            .iter_mut()
            .zip(counts)
            .zip(&self.input_memory)
            .enumerate()
        {
            rank.gpu.ctx.bind_to_thread()?;
            let planned = count as u64 * per_layer;
            let minimum_free = initial_free.saturating_sub(self.limits.budget(initial_free));
            let before = rank.gpu.memory()?.0 as u64;
            ensure!(
                before.saturating_sub(minimum_free) >= planned,
                "resident recurrent {component} would exceed the VRAM budget on rank {i}"
            );
            let mut actual = 0;
            for (_, layer, _) in &mut rank.layers {
                actual += if output {
                    layer.cache_recurrent_output(&rank.gpu)?
                } else {
                    layer.cache_recurrent_qkv(&rank.gpu)?
                };
            }
            rank.gpu.synchronize()?;
            let after = rank.gpu.memory()?.0 as u64;
            ensure!(
                actual == planned && after >= minimum_free,
                "resident recurrent {component} exceeded planned bytes or rank reserve on rank {i}"
            );
            eprintln!(
                "AmpWeave resident recurrent {component}: rank {i}, {count} layers, {actual} bytes; {after} bytes free"
            );
        }
        Ok(())
    }

    fn forward_inner(
        &mut self,
        segments: &[Segment<'_>],
        trace: Option<&mut Vec<Observation>>,
    ) -> Result<Vec<Vec<f32>>> {
        let packed = self.pack(segments, None)?;
        self.trunk(segments, &packed, &[], trace)?;
        if self.limits.draft.is_some() {
            self.teach(segments, &packed, None)?;
        }
        let scores = segments
            .iter()
            .zip(&packed.rows)
            .filter(|(segment, _)| segment.score)
            .map(|(_, range)| range.end - 1)
            .collect::<Vec<_>>();
        if scores.is_empty() {
            self.finish()?;
            return Ok(Vec::new());
        }
        self.logits_at(&scores)
    }

    fn logits_at(&mut self, scores: &[usize]) -> Result<Vec<Vec<f32>>> {
        if scores.is_empty() {
            return Ok(Vec::new());
        }
        let last = self
            .ranks
            .last_mut()
            .context("missing Flash Next output rank")?;
        last.gpu.ctx.bind_to_thread()?;
        last.head
            .as_mut()
            .context("missing Flash Next vocabulary head")?
            .score(
                &last.gpu,
                &last.residual,
                scores,
                self.layout.streams * self.layout.text.hidden_size,
            )
    }

    fn finish(&self) -> Result<()> {
        let rank = self
            .ranks
            .last()
            .context("missing Flash Next output rank")?;
        rank.gpu.ctx.bind_to_thread()?;
        rank.gpu.synchronize()
    }

    fn pack(&mut self, segments: &[Segment<'_>], checked: Option<&Packed>) -> Result<Packed> {
        let mut packed = self.page_checks.pack(self.limits, segments, checked)?;
        packed.coords = self
            .ranks
            .first()
            .and_then(|x| x.vision.as_ref())
            .and_then(|site| site.positions(segments, packed.ids.len()));
        Ok(packed)
    }

    fn trunk(
        &mut self,
        segments: &[Segment<'_>],
        packed: &Packed,
        checkpoints: &[Option<usize>],
        mut trace: Option<&mut Vec<Observation>>,
    ) -> Result<()> {
        let width = self.layout.streams * self.layout.text.hidden_size;
        let rows = packed.ids.len();
        for index in 0..self.ranks.len() {
            let (left, right) = self.ranks.split_at_mut(index);
            let rank = &mut right[0];
            rank.gpu.ctx.bind_to_thread()?;
            if let Some(source) = left.last() {
                self.handoffs[index - 1].copy(
                    &source.gpu,
                    &rank.gpu,
                    &source.residual,
                    &mut rank.residual,
                    rows * width,
                )?;
                self.links
                    .get(index - 1, index)
                    .context("unplanned Flash Next residual transfer")?
                    .record(rows * width * size_of::<f32>());
            } else {
                rank.embed(&self.layout, packed, segments)?;
            }
            rank.forward(
                &self.layout,
                packed,
                segments,
                checkpoints,
                trace.as_deref_mut(),
            )?;
        }
        Ok(())
    }
}

fn supports_qwen4_preset(layout: &DecoderLayout, vision: bool) -> bool {
    let experts = &layout.experts;
    let index = &layout.index;
    layout.is_qwen4_moe()
        && !vision
        && layout.streams == 4
        && (experts.hidden, experts.width, experts.experts, experts.top) == (2048, 512, 256, 8)
        && (index.heads, index.width, index.group, index.blocks) == (4, 128, 4, 512)
}

fn plan_serving(
    prefixes: PrefixLaunch,
    adaptive: bool,
    tune_prefill: bool,
    limits: Limits,
    mut place: impl FnMut(Limits) -> Result<Vec<Stage>>,
) -> Result<(RecurrentPrefixRetention, Limits, Vec<Stage>)> {
    let (entries, (selected, plan)) = prefix::choose(
        prefixes.active,
        prefixes.exact,
        adaptive,
        limits.context,
        |slots| {
            let selected = Limits { slots, ..limits };
            Ok((selected, place(selected)?))
        },
    )?;
    if tune_prefill {
        for rows in QWEN4_IDLE_CHUNKS {
            if rows > selected.rows && rows <= selected.context {
                let workspace_bytes = selected
                    .workspace_bytes
                    .checked_add((rows - selected.rows) as u64 * QWEN4_EXTRA_BYTES_PER_ROW)
                    .context("Qwen4 prefill workspace overflow")?;
                let candidate = Limits {
                    rows,
                    workspace_bytes,
                    ..selected
                };
                if let Ok(plan) = place(candidate) {
                    return Ok((entries, candidate, plan));
                }
            } else if rows <= selected.rows {
                break;
            }
        }
    }
    Ok((entries, selected, plan))
}

fn plan_auto_serving(
    prefixes: PrefixLaunch,
    auto: AutoKv,
    tune_prefill: bool,
    limits: Limits,
    mut place: impl FnMut(Limits) -> Result<Vec<Stage>>,
) -> Result<(RecurrentPrefixRetention, Limits, Vec<Stage>)> {
    let max_pool = MAX_PAGED_KV_TOKENS;
    ensure!(
        (PAGE..=max_pool).contains(&limits.pool) && limits.pool.is_multiple_of(PAGE),
        "automatic KV minimum must be a valid multiple of {PAGE} tokens"
    );
    let at_pool = |pool| Limits {
        pool,
        context: limits.context.min(pool),
        ..limits
    };
    let tiers = ampweave_core::scheduler::kv_slot_thresholds()?;
    let min_active = if let Some(levels) = tiers.as_deref() {
        ampweave_core::scheduler::slots_for_pool(limits.pool, levels).min(prefixes.active)
    } else if auto.tokens_per_slot.is_some() {
        prefixes.active.min(2)
    } else {
        prefixes.active
    };
    let mut chosen = None;
    for active in (min_active..=prefixes.active).rev() {
        let slots = PrefixLaunch { active, ..prefixes };
        let target = auto.tokens_per_slot.unwrap_or(0).min(limits.context);
        let tier_floor = if active > 1
            && let Some(levels) = tiers.as_deref()
        {
            let Some(&minimum) = levels.get(active - 2) else {
                continue;
            };
            minimum
        } else {
            0
        };
        let floor = limits
            .pool
            .max((target * active).max(tier_floor).next_multiple_of(PAGE));
        let mut trial = |pool| {
            let mut candidate = at_pool(pool);
            if let Some(draft) = &mut candidate.draft {
                draft.active_slots = active;
            }
            plan_serving(slots, true, tune_prefill, candidate, &mut place)
        };
        if floor <= max_pool {
            match trial(floor) {
                Ok(plan) => {
                    chosen = Some(plan);
                    break;
                }
                Err(e) if e.is::<InsufficientBudget>() => {}
                Err(e) => return Err(e),
            }
        }
        if active == min_active && floor != limits.pool {
            chosen = Some(trial(limits.pool)?);
        }
    }
    let (retention, mut selected, mut plan) =
        chosen.context("minimum Qwen4 KV pool does not fit the selected GPU budgets")?;

    // Keep the chosen prefix states, draft lanes, and prefill arena while filling the pool.
    let mut low = selected.pool / PAGE;
    let mut high = max_pool / PAGE;
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        let pool = mid * PAGE;
        let candidate = Limits {
            pool,
            context: limits.context.min(pool),
            ..selected
        };
        match place(candidate) {
            Ok(fitting) => {
                low = mid;
                selected = candidate;
                plan = fitting;
            }
            Err(e) if e.is::<InsufficientBudget>() => high = mid - 1,
            Err(e) => return Err(e),
        }
    }
    Ok((retention, selected, plan))
}

fn live_kv_pool(
    layout: &DecoderLayout,
    ranks: &[Rank],
    input_memory: &[u64],
    limits: Limits,
) -> Result<usize> {
    let mut pool = MAX_PAGED_KV_TOKENS;
    for (rank, &free_before) in ranks.iter().zip(input_memory) {
        let visits = rank
            .layers
            .iter()
            .filter(|(i, _, _)| layout.text.layer_types[*i] == LayerKind::FullAttention)
            .count()
            + usize::from(rank.draft.is_some());
        // The fixed arenas are already resident. Leave room within the budget
        // for CUDA's lazy kernels, short-lived buffers, and optional graphs.
        let mut late_bytes = 64 << 20;
        if let Some(site) = &rank.vision {
            // Account for deferred image encoding before filling VRAM with KV.
            // The operator reserve remains unavailable to both allocations.
            late_bytes += site.encoder.as_ref().map_or(
                (site.max_image_tokens * site.width * limits.slots * 2) as u64,
                |encoder| encoder.serving_bytes(limits.slots),
            );
        }
        if ranks.len() == 1
            && supports_qwen4_preset(layout, limits.vision)
            && rank.gpu.compute_capability().is_ok_and(|cc| cc == (8, 0))
        {
            late_bytes += layer::Workspace::decode_graph_budget(rank.layers.len());
        }
        let min_free = free_before.saturating_sub(limits.budget(free_before));
        let free = rank.gpu.memory()?.0 as u64;
        let extra = free.saturating_sub(min_free.saturating_add(late_bytes));
        pool = pool.min(layout.index.live_kv_tokens(
            extra,
            visits,
            layout.text.q8_bytes_per_attention_visit(),
            limits.slots,
            limits.rewind,
            limits.context,
        ));
    }
    Ok(pool)
}

fn plan_ranks(
    layout: &DecoderLayout,
    archive: &WeightArchive,
    mixer: Option<&WeightArchive>,
    vision_bytes: Option<u64>,
    free_memory: &[u64],
    limits: Limits,
) -> Result<Vec<Stage>> {
    let mut fixed = limits.workspace_with_partitions()?;
    if layout.is_qwen4_moe() {
        let gates = super::super::qwen_gdn::Scratch::prompt_gate_words(
            limits.rows,
            layout.text.linear_num_value_heads,
        );
        fixed = fixed
            .checked_add(gates as u64 * size_of::<f32>() as u64)
            .context("Qwen4 prompt gate workspace overflow")?;
    }
    let mut budgets = free_memory
        .iter()
        .map(|&free| Budget {
            available: limits.budget(free),
            fixed,
        })
        .collect::<Vec<_>>();
    if let (Some(first), Some(bytes)) = (budgets.first_mut(), vision_bytes) {
        first.fixed = first
            .fixed
            .checked_add(bytes)
            .context("Flash Next vision budget overflow")?;
    }
    if let Some(mixer) = mixer {
        let last = budgets
            .last_mut()
            .context("missing Flash Next draft device")?;
        last.fixed = last
            .fixed
            .checked_add(drafting::fixed_bytes(layout, archive, mixer, limits)?)
            .context("Flash Next draft budget overflow")?;
    }
    let extra_recurrent = limits.draft.map_or(0, |d| {
        let t = &layout.text;
        d.active_slots
            * (t.recurrent_bytes_per_visit()
                + (d.depth - 1) * (2 * t.conv_width() + 8 * t.linear_num_value_heads))
    });
    layout.place_text_trunk(
        archive,
        limits.pool,
        limits.slots,
        limits.rewind,
        extra_recurrent,
        &budgets,
    )
}

impl Limits {
    /// Size the arena for a prompt, a pure decode batch, or both in one turn.
    /// The verifier consumes one known input plus up to `draft_depth` proposals per decoder.
    pub fn serving_batch_rows(
        idle_chunk: usize,
        mixed_chunk: usize,
        active_slots: usize,
        draft_depth: usize,
        mixed_draft: bool,
    ) -> usize {
        let decode = 1 + draft_depth;
        let mixed_decode = if mixed_draft { decode } else { 1 };
        idle_chunk
            .max(mixed_chunk + active_slots.saturating_sub(1) * mixed_decode)
            .max(active_slots * decode)
    }

    fn workspace_with_partitions(self) -> Result<u64> {
        self.workspace_bytes
            .checked_add(if self.partitioned_projections {
                PARTITIONED_FP16_BYTES
            } else {
                0
            })
            .and_then(|bytes| {
                let tables = self.context.div_ceil(PAGE) as u64;
                bytes.checked_add(tables.checked_mul(self.slots as u64)?.checked_mul(4)?)
            })
            .context("Flash Next workspace budget overflow")
    }

    fn budget(self, free: u64) -> u64 {
        free.saturating_sub(self.reserve_bytes)
            .min(self.vram_limit_bytes.unwrap_or(u64::MAX))
    }
}

impl Rank {
    fn allocate_kv(&mut self, layout: &DecoderLayout, limits: Limits) -> Result<()> {
        for (i, layer, state) in &mut self.layers {
            if layout.text.layer_types[*i] == LayerKind::FullAttention {
                // Keep the one-page seed alive until the new state is ready.
                *state = layer.state_with_encoding(
                    &self.gpu,
                    limits.pool,
                    limits.slots,
                    limits.rewind,
                    limits.cache_encoding,
                )?;
            }
        }
        if let Some(draft) = &mut self.draft {
            draft.allocate_kv(&self.gpu, limits)?;
        }
        self.pages = RankPages::new(&self.gpu, limits)?;
        self.gpu.synchronize()
    }

    #[expect(clippy::too_many_arguments)]
    fn load(
        mut gpu: Gpu,
        dir: &Path,
        a: &WeightArchive,
        layout: Arc<DecoderLayout>,
        stage: &Stage,
        limits: Limits,
        vision: Option<(VisionLayout, bool)>,
        draft_mixer: Option<&WeightArchive>,
    ) -> Result<Self> {
        let before = gpu.memory()?.0 as u64;
        if limits.partitioned_projections {
            gpu.reserve_fp16_partitions()?;
        }
        let staging = gpu.staging_scope();
        let t = &layout.text;
        let width = t.hidden_size * layout.streams;
        let mut layers = Vec::with_capacity(stage.layers.len());
        let (mut dense, mut indexed) = (None, None);
        for i in stage.layers.clone() {
            let l = layer::Layer::load(&gpu, a, layout.clone(), i)
                .with_context(|| format!("load Flash Next layer {i}"))?;
            let state = l.state_for_pipeline(
                &gpu,
                limits.pool,
                limits.slots,
                limits.rewind,
                limits.cache_encoding,
                limits.draft.map(|d| (d.active_slots, d.depth)),
            )?;
            let ws = match t.layer_types[i] {
                LayerKind::LinearAttention => &mut dense,
                LayerKind::FullAttention => &mut indexed,
            };
            if ws.is_none() {
                *ws = Some(l.workspace(&gpu, limits.rows, limits.vision)?);
            }
            layers.push((i, l, state));
        }
        let embed = (stage.layers.start == 0)
            .then(|| {
                Embedding::load_streams(
                    &gpu,
                    a,
                    &format!("{TEXT}.embed_tokens.weight"),
                    t.hidden_size,
                    t.vocab_size,
                    layout.streams,
                )
            })
            .transpose()?;
        let vision = vision
            .map(|(tower, cpu)| -> Result<_> {
                let image_token = tower.special_ids[1];
                Ok(VisionSite {
                    merge: tower.config.spatial_merge_size,
                    width: tower.config.out_hidden_size,
                    max_image_tokens: tower.processor.max_tokens(),
                    encoder: if cpu {
                        None
                    } else {
                        Some(Encoder::load(&gpu, a, tower)?)
                    },
                    image_token,
                    images: HashMap::new(),
                })
            })
            .transpose()?;
        let ple = stage
            .layers
            .contains(&layout.ple_layer)
            .then(|| -> Result<_> {
                let p = ple::Ple::load(
                    &gpu,
                    a,
                    NgramTable::open_with_model(dir, a)?,
                    (
                        t.hidden_size,
                        layout.streams,
                        layout.ple_taps,
                        t.rms_norm_eps,
                    ),
                )?;
                Ok(PleSite {
                    workspace: p.workspace(&gpu, limits.rows)?,
                    histories: (0..limits.slots)
                        .map(|_| p.history_with_rewind(&gpu, limits.rewind))
                        .collect::<Result<_>>()?,
                    operator: p,
                })
            })
            .transpose()?;
        let head = (stage.layers.end == t.num_hidden_layers)
            .then(|| Head::load(&gpu, a, &layout, limits))
            .transpose()?;
        let draft_embeddings = (embed.is_some() && limits.draft.is_some())
            .then(|| gpu.zeros(limits.rows * t.hidden_size))
            .transpose()?;
        let draft = draft_mixer
            .map(|mixer| DraftRuntime::load(&gpu, a, mixer, layout.clone(), limits))
            .transpose()?;
        let pages = RankPages::new(&gpu, limits)?;
        let residual = gpu.zeros(limits.rows * width)?;
        staging.finish()?;
        gpu.synchronize()?;
        let after = gpu.memory()?.0 as u64;
        ensure!(
            after >= limits.reserve_bytes && before.saturating_sub(after) <= limits.budget(before),
            "Flash Next rank exceeds its VRAM budget"
        );
        if stage.layers.start == 0
            && stage.layers.end == t.num_hidden_layers
            && supports_qwen4_preset(&layout, limits.vision)
            && gpu.compute_capability().is_ok_and(|cc| cc == (8, 0))
        {
            let min_free = before.saturating_sub(limits.budget(before));
            for work in [&mut dense, &mut indexed].into_iter().flatten() {
                work.configure_decode_graphs(min_free, t.num_hidden_layers);
            }
        }
        Ok(Self {
            layers,
            dense,
            indexed,
            embed,
            vision,
            ple,
            head,
            draft_embeddings,
            draft,
            pages,
            residual,
            gpu,
        })
    }

    fn forward(
        &mut self,
        l: &DecoderLayout,
        packed: &Packed,
        jobs: &[Segment<'_>],
        checkpoints: &[Option<usize>],
        mut trace: Option<&mut Vec<Observation>>,
    ) -> Result<()> {
        let gpu = &self.gpu;
        let page_tables = self.pages.stage(gpu, jobs)?;
        let spans = spans(jobs, packed, &page_tables);
        let batch = layer::CheckedBatch::new(
            &spans,
            packed.positions.len(),
            l.text.max_position_embeddings,
        )?;
        let positions = gpu.upload(&packed.positions)?;
        let coords = packed
            .coords
            .as_deref()
            .map(|items| gpu.upload(items))
            .transpose()?;
        let width = l.streams * l.text.hidden_size;
        // Only the trunk borrows this buffer; the head scores afterward.
        let mut qsa_scratch = self
            .head
            .as_mut()
            .filter(|_| gpu.use_paged_qsa)
            .map(|head| &mut head.logits);
        for (i, layer, state) in &mut self.layers {
            if *i == l.ple_layer {
                let p = self.ple.as_mut().context("missing Flash Next PLE site")?;
                p.operator.forward_batch(
                    gpu,
                    &mut p.workspace,
                    &mut p.histories,
                    jobs,
                    &mut self.residual,
                )?;
            }
            let w = match l.text.layer_types[*i] {
                LayerKind::LinearAttention => &mut self.dense,
                LayerKind::FullAttention => &mut self.indexed,
            };
            let w = w.as_mut().context("missing Flash Next layer workspace")?;
            layer.forward_trunk(
                gpu,
                w,
                state,
                &mut self.residual,
                &positions,
                coords.as_ref(),
                &batch,
                checkpoints,
                qsa_scratch.as_deref_mut(),
                trace.is_none(),
            )?;
            if let Some(records) = trace.as_deref_mut() {
                let row = positions.len() - 1;
                records.push(Observation {
                    layer: *i,
                    residual: gpu
                        .stream
                        .clone_dtoh(&self.residual.slice(row * width..(row + 1) * width))?,
                    experts: w.expert_ids(gpu, row)?,
                });
            }
        }
        Ok(())
    }

    fn embed(&mut self, l: &DecoderLayout, packed: &Packed, jobs: &[Segment<'_>]) -> Result<()> {
        let gpu = &self.gpu;
        self.embed
            .as_ref()
            .context("missing Flash Next embedding")?
            .expand(gpu, &packed.ids, &mut self.residual)?;
        let Some(site) = &self.vision else {
            return Ok(());
        };
        let h = l.text.hidden_size;
        let width = h * l.streams;
        site.overlays(jobs, packed, |values, from, dest| {
            let from = from * h;
            let to = dest.start * width;
            ensure!(
                from + dest.len() * h <= values.len(),
                "short Flash Next vision output"
            );
            status(
                unsafe {
                    ampweave_flash_next_vision_expand(
                        gpu.raw(),
                        gpu.read(values).wrapping_byte_add(2 * from),
                        gpu.write(&mut self.residual).wrapping_byte_add(4 * to),
                        dest.len().try_into()?,
                        h.try_into()?,
                        l.streams.try_into()?,
                    )
                },
                "expand Flash Next image embeddings",
            )
        })
    }
}

impl VisionSite {
    fn overlays(
        &self,
        jobs: &[Segment<'_>],
        packed: &Packed,
        mut visit: impl FnMut(&CudaSlice<u16>, usize, Range<usize>) -> Result<()>,
    ) -> Result<()> {
        for (job, rows) in jobs.iter().zip(&packed.rows) {
            for img in self.images.get(&job.slot).into_iter().flatten() {
                let span = img.span;
                let lo = span.first.max(job.position);
                let hi = (span.first + span.rows * span.cols).min(job.end());
                if lo >= hi {
                    continue;
                }
                let dest = rows.start + lo - job.position..rows.start + hi - job.position;
                ensure!(
                    packed.ids[dest.clone()]
                        .iter()
                        .all(|&id| id == self.image_token),
                    "Flash Next image span does not match its placeholders"
                );
                visit(
                    img.values
                        .as_ref()
                        .context("missing uncached Flash Next image embedding")?,
                    lo - span.first,
                    dest,
                )?;
            }
        }
        Ok(())
    }

    fn positions(&self, jobs: &[Segment<'_>], rows: usize) -> Option<Vec<i32>> {
        if !jobs.iter().any(|job| self.images.contains_key(&job.slot)) {
            return None;
        }
        let mut coords = Vec::with_capacity(3 * rows);
        for job in jobs {
            let images = self.images.get(&job.slot).map_or(&[][..], Vec::as_slice);
            for pos in job.position..job.end() {
                coords.extend(ImageSpan::positions(images.iter().map(|img| img.span), pos));
            }
        }
        Some(coords)
    }
}

impl Head {
    fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        layout: &DecoderLayout,
        limits: Limits,
    ) -> Result<Self> {
        let t = &layout.text;
        let geometry = (t.hidden_size, layout.streams, t.rms_norm_eps);
        let mixer = residual::Mixer::load(
            gpu,
            archive,
            &format!("{TEXT}.hyper_connection_mixer"),
            geometry,
            false,
        )?;
        let head = if archive.tensors.contains_key("lm_head.weight") {
            let head =
                Matrix::dense_tensor(gpu, archive, "lm_head.weight", t.hidden_size, t.vocab_size)?;
            let work = Projections::new(gpu, &[&head], 4, false)?;
            Vocabulary::Dense(head, work)
        } else {
            let head =
                PackedLinear::load_streamed(gpu, archive, "lm_head", t.hidden_size, t.vocab_size)?;
            ensure!(head.supports_direct(), "unsupported Qwen4 vocabulary pack");
            let partial = gpu.zeros(head.score_workspace(4))?;
            Vocabulary::Packed(head, partial)
        };
        let int8_proposals = limits
            .draft
            .filter(|d| d.int8_head)
            .map(|d| {
                let Vocabulary::Dense(weight, _) = &head else {
                    anyhow::bail!("INT8 proposals require a dense Qwen4 head");
                };
                Int8Head::make(
                    gpu,
                    weight
                        .dense_weights()
                        .context("missing dense Qwen4 head weights")?,
                    t.hidden_size,
                    t.vocab_size,
                    d.active_slots.min(limits.rows).min(Int8Head::MAX_ROWS),
                )
            })
            .transpose()?;
        let rows = if layout.is_qwen4_moe() && matches!(&head, Vocabulary::Dense(..)) {
            let draft_rows = limits.draft.map_or(0, |d| d.active_slots * d.depth);
            (limits.slots + draft_rows)
                .clamp(4, 32)
                .min(limits.rows.max(4))
        } else {
            4
        };
        let compact = layout
            .is_qwen4_moe()
            .then(|| compact::Compact::new(gpu, rows, t.vocab_size))
            .transpose()?;
        Ok(Self {
            workspace: mixer.workspace(gpu, rows)?,
            selected: gpu.zeros(rows * layout.streams * t.hidden_size)?,
            input: gpu.zeros(rows * t.hidden_size)?,
            logits: gpu.zeros(rows * t.vocab_size)?,
            best: gpu.zeros(rows * 32)?,
            indices: gpu.zeros(rows * 32)?,
            winners: gpu.zeros(rows)?,
            vocabulary: t.vocab_size,
            panel_rows: 4,
            mixer,
            head,
            use_int8_proposals: int8_proposals.is_some(),
            int8_proposals,
            compact,
        })
    }

    fn project_trunk(
        &mut self,
        gpu: &Gpu,
        x: &CudaSlice<f32>,
        selected: &[usize],
        width: usize,
    ) -> Result<()> {
        for (i, &row) in selected.iter().enumerate() {
            gpu.stream.memcpy_dtod(
                &x.slice(row * width..(row + 1) * width),
                &mut self.selected.slice_mut(i * width..(i + 1) * width),
            )?;
        }
        self.mixer.mix(
            gpu,
            &mut self.workspace,
            &self.selected,
            &mut self.input,
            selected.len(),
        )?;
        self.project(gpu, selected.len())
    }

    fn project(&mut self, gpu: &Gpu, rows: usize) -> Result<()> {
        match &mut self.head {
            Vocabulary::Packed(head, partial) => {
                head.score_mul1(gpu, &self.input, &mut self.logits, partial, rows)
            }
            Vocabulary::Dense(head, work) => {
                head.float(gpu, work, &self.input, &mut self.logits, rows)
            }
        }
    }

    fn greedy(&mut self, gpu: &Gpu, rows: usize) -> Result<Vec<Option<u32>>> {
        gpu.argmax(
            &self.logits,
            &mut self.best,
            &mut self.indices,
            &mut self.winners,
            (rows, self.vocabulary),
        )
    }

    fn pick(
        &mut self,
        gpu: &Gpu,
        x: &CudaSlice<f32>,
        rows: &[usize],
        width: usize,
    ) -> Result<Vec<Option<u32>>> {
        let mut all = Vec::with_capacity(rows.len());
        for selected in rows.chunks(self.panel_rows) {
            self.project_trunk(gpu, x, selected, width)?;
            all.extend(self.greedy(gpu, selected.len())?);
        }
        Ok(all)
    }

    fn pick_mixed(
        &mut self,
        gpu: &Gpu,
        x: &CudaSlice<u16>,
        rows: usize,
        hidden: usize,
    ) -> Result<Vec<Option<u32>>> {
        let mut all = Vec::with_capacity(rows);
        for start in (0..rows).step_by(self.panel_rows) {
            let size = (rows - start).min(self.panel_rows);
            let source = x.slice(start * hidden..(start + size) * hidden);
            if self.use_int8_proposals {
                let head = self
                    .int8_proposals
                    .as_mut()
                    .context("missing INT8 proposal head")?;
                if head.fused_pick {
                    all.extend(head.pick(
                        gpu,
                        &source,
                        &mut self.logits,
                        &mut self.winners,
                        size,
                    )?);
                    continue;
                }
                head.project(gpu, &source, &mut self.logits, size)?;
            } else {
                gpu.stream
                    .memcpy_dtod(&source, &mut self.input.slice_mut(..size * hidden))?;
                self.project(gpu, size)?;
            }
            all.extend(self.greedy(gpu, size)?);
        }
        Ok(all)
    }

    fn score(
        &mut self,
        gpu: &Gpu,
        x: &CudaSlice<f32>,
        rows: &[usize],
        width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let mut all = Vec::with_capacity(rows.len());
        let v = self.vocabulary;
        self.score_panels(gpu, x, rows, width, |values| {
            if values.len() == v {
                all.push(values);
            } else {
                all.extend(values.chunks_exact(v).map(<[f32]>::to_vec));
            }
        })?;
        Ok(all)
    }

    fn score_panels(
        &mut self,
        gpu: &Gpu,
        x: &CudaSlice<f32>,
        rows: &[usize],
        width: usize,
        mut consume: impl FnMut(Vec<f32>),
    ) -> Result<()> {
        for selected in rows.chunks(self.panel_rows) {
            self.project_trunk(gpu, x, selected, width)?;
            consume(self.download_panel(gpu, 0..selected.len())?);
        }
        Ok(())
    }

    fn download_panel(&self, gpu: &Gpu, rows: Range<usize>) -> Result<Vec<f32>> {
        let v = self.vocabulary;
        gpu.download_view(&self.logits.slice(rows.start * v..rows.end * v))
    }

    fn can_share_scores(&self, gpu: &Gpu) -> bool {
        gpu.stable_fp16_matmul
            && gpu.use_fp16_wide_prefetch
            && self.panel_rows > 4
            && matches!(&self.head, Vocabulary::Dense(..))
    }

    fn score_verification(
        &mut self,
        gpu: &Gpu,
        x: &CudaSlice<f32>,
        greedy: &[usize],
        sampled: &[usize],
        width: usize,
    ) -> Result<VerificationScores> {
        let shared = if self.can_share_scores(gpu) {
            shared_score_tail(greedy.len(), sampled.len(), self.panel_rows)
        } else {
            None
        };
        let (g, s) = shared.unwrap_or((0, 0));
        let (greedy, g_tail) = greedy.split_at(greedy.len() - g);
        let (sampled, s_tail) = sampled.split_at(sampled.len() - s);
        let mut picks = self.pick(gpu, x, greedy, width)?;
        let mut logits = ScorePanels {
            vocabulary: self.vocabulary,
            panels: Vec::new(),
        };
        self.score_panels(gpu, x, sampled, width, |panel| logits.panels.push(panel))?;
        if g + s != 0 {
            let mut rows = Vec::with_capacity(g + s);
            rows.extend_from_slice(g_tail);
            rows.extend_from_slice(s_tail);
            self.project_trunk(gpu, x, &rows, width)?;
            picks.extend(self.greedy(gpu, g)?);
            logits.panels.push(self.download_panel(gpu, g..g + s)?);
        }
        Ok((picks, logits))
    }
}
