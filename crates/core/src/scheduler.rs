use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, VecDeque},
    ops::Deref,
    sync::{Arc, Weak},
    time::Instant,
};

pub type RequestId = u64;

/// Addressable shared capacity of the 256-token paged schedulers.
pub const MAX_PAGED_KV_TOKENS: usize = u16::MAX as usize * crate::ampweave::PAGE;

/// Shared by the pre-allocation planners and the post-load admission gate.
pub fn kv_slot_thresholds() -> Result<Option<Vec<usize>>> {
    let Some(raw) = std::env::var_os("AMPWEAVE_KV_SLOT_THRESHOLDS") else {
        return Ok(None);
    };
    let values = raw
        .to_str()
        .context("non-UTF8 KV thresholds")?
        .split(',')
        .map(|x| x.trim().parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        values.windows(2).all(|w| w[0] <= w[1]) && values.iter().all(|&n| n <= MAX_PAGED_KV_TOKENS),
        "invalid KV slot thresholds"
    );
    Ok(Some(values))
}

pub fn slots_for_pool(tokens: usize, thresholds: &[usize]) -> usize {
    1 + thresholds.partition_point(|&min| tokens >= min)
}

/// Reserve only as many independent states as the resulting pool can admit.
/// Extra states can shrink a pool below a tier boundary, so try in ascending
/// order and retain enough storage for every slot of the final pool.
pub fn size_slot_pool<T>(
    max_slots: usize,
    minimum: usize,
    thresholds: Option<&[usize]>,
    mut plan: impl FnMut(usize) -> Result<(usize, T)>,
) -> Result<(usize, usize, T)> {
    ensure!(max_slots > 0, "empty request slot budget");
    let start = thresholds.map_or(max_slots, |tiers| {
        slots_for_pool(minimum, tiers).min(max_slots)
    });
    for slots in start..=max_slots {
        let (pool, detail) = plan(slots)?;
        if slots == max_slots || thresholds.is_none_or(|tiers| slots_for_pool(pool, tiers) <= slots)
        {
            return Ok((pool, slots, detail));
        }
    }
    unreachable!()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SnapshotKey {
    pub request: RequestId,
    pub tokens: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InklingPrefixPolicy {
    #[default]
    Exact,
    EditedTail,
}

impl InklingPrefixPolicy {
    pub const EXACT_LIMIT: usize = 2;

    pub const fn rings(self) -> usize {
        // One ring is needed while a new snapshot replaces a retained one.
        let retained = self.retention();
        retained.exact + retained.anchors + 1
    }

    const fn retention(self) -> RecurrentPrefixRetention {
        RecurrentPrefixRetention {
            exact: Self::EXACT_LIMIT,
            anchors: match self {
                Self::Exact => 0,
                Self::EditedTail => 1,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentPrefixRetention {
    pub exact: usize,
    pub anchors: usize,
}

impl RecurrentPrefixRetention {
    pub const MIN_ANCHORED_PREFIX: usize = 16_384;
    const EDIT_TOKENS: usize = 4096;

    pub const fn exact(exact: usize) -> Self {
        Self { exact, anchors: 0 }
    }

    fn anchor(self, final_boundary: usize) -> Option<usize> {
        (self.anchors > 0 && final_boundary >= Self::MIN_ANCHORED_PREFIX)
            .then(|| final_boundary - Self::EDIT_TOKENS)
    }

    fn next_boundary(self, prompt: usize, page: usize, at: usize) -> Option<usize> {
        let end = (prompt - 1) / page * page;
        (self.exact != 0 && at < end).then(|| self.anchor(end).filter(|&n| n > at).unwrap_or(end))
    }
}

pub enum ScoreRow {
    Logits(Vec<f32>),
    Greedy(u32),
    Invalid,
}

impl ScoreRow {
    pub fn from_pick(token: Option<u32>) -> Self {
        token.map_or(Self::Invalid, Self::Greedy)
    }
}

pub struct DraftPick {
    pub token: u32,
    pub terminal: bool,
}

pub type DraftVerification = (GenerationRow, usize);

#[derive(Clone, Copy)]
pub struct DraftLane<'a> {
    pub index: usize,
    pub proposals: &'a [u32],
    pub scores: &'a [&'a [f32]],
}

impl DraftLane<'_> {
    pub fn verify(self, mut pick: impl FnMut(&[f32]) -> Option<DraftPick>) -> DraftVerification {
        let mut rows = self.scores.iter();
        GenerationRow::verify_sampled(self.proposals, || pick(rows.next()?))
    }
}

type VerifyTarget<'a> = dyn FnMut(&[DraftLane<'_>]) -> Result<Vec<DraftVerification>> + 'a;

#[derive(Clone, Copy)]
pub struct CompactScoreRow<'a> {
    pub vocabulary: usize,
    pub best: f32,
    pub cutoff: f32,
    /// Alternating token ID and the exact FP32 score bits.
    pub entries: &'a [u32],
}

#[derive(Clone, Copy)]
pub struct CompactDraftLane<'a> {
    pub index: usize,
    pub proposals: &'a [u32],
    pub scores: &'a [CompactScoreRow<'a>],
}

impl CompactDraftLane<'_> {
    pub fn verify(
        self,
        mut pick: impl FnMut(CompactScoreRow<'_>) -> Option<DraftPick>,
    ) -> Option<DraftVerification> {
        let mut rows = self.scores.iter().copied();
        let resolved = GenerationRow::verify_sampled(self.proposals, || pick(rows.next()?));
        (!matches!(&resolved.0, GenerationRow::Single(ScoreRow::Invalid))).then_some(resolved)
    }
}

type VerifyCompact<'a> =
    dyn FnMut(&[CompactDraftLane<'_>]) -> Result<Vec<Option<DraftVerification>>> + 'a;

pub struct CompactDraft<'a> {
    /// One rounded-down logit cutoff per batch item, relative to the row maximum.
    pub cutoffs: &'a [f32],
    /// In input order, possibly called for several disjoint panels of lanes.
    /// Leave the sampling state of each None lane unchanged.
    pub verify: &'a mut VerifyCompact<'a>,
}

/// Resolve each marked sampling lane in input order; rows within a lane are causal.
pub struct SampledDraft<'a> {
    pub lanes: &'a [bool],
    pub verify: &'a mut VerifyTarget<'a>,
    pub compact: Option<CompactDraft<'a>>,
}

pub enum GenerationRow {
    Single(ScoreRow),
    /// One token selected by the request's sampler, with no proposals.
    Sampled(u32),
    /// Accepted proposals followed by one token selected by the target.
    Verified {
        tokens: Vec<u32>,
        proposed: usize,
    },
}

impl GenerationRow {
    /// Each proposal has a target pick, followed by the next target pick.
    /// A nonfinite row on the accepted path invalidates this request's turn.
    pub fn verify_greedy(proposals: &[u32], target: &[Option<u32>]) -> Result<(Self, usize)> {
        ensure!(
            target.len() == proposals.len() + 1,
            "wrong number of target verification rows"
        );
        let accepted = proposals
            .iter()
            .zip(target)
            .take_while(|&(&draft, &pick)| Some(draft) == pick)
            .count();
        Ok(Self::finish_verification(
            proposals,
            accepted,
            target[accepted],
        ))
    }

    /// Use the request's ordinary target sampler. Once a proposal differs,
    /// there are no valid target scores for any of the remaining proposals.
    pub fn verify_sampled(
        proposals: &[u32],
        mut sample: impl FnMut() -> Option<DraftPick>,
    ) -> (Self, usize) {
        if proposals.is_empty() {
            return sample().map_or((Self::Single(ScoreRow::Invalid), 0), |pick| {
                (Self::Sampled(pick.token), 1)
            });
        }
        let mut accepted = 0;
        let next = loop {
            let Some(pick) = sample() else {
                break None;
            };
            if pick.terminal || proposals.get(accepted) != Some(&pick.token) {
                break Some(pick.token);
            }
            accepted += 1;
        };
        Self::finish_verification(proposals, accepted, next)
    }

    fn finish_verification(proposals: &[u32], accepted: usize, next: Option<u32>) -> (Self, usize) {
        let Some(next) = next else {
            return (Self::Single(ScoreRow::Invalid), 0);
        };
        if proposals.is_empty() {
            return (Self::Single(ScoreRow::Greedy(next)), 1);
        }
        let mut tokens = Vec::with_capacity(accepted + 1);
        tokens.extend_from_slice(&proposals[..accepted]);
        tokens.push(next);
        (
            Self::Verified {
                tokens,
                proposed: proposals.len(),
            },
            accepted + 1,
        )
    }
}

pub const MAX_QUEUE: usize = 32;
const KV_BYPASS_LIMIT: u8 = 4;

fn matching_prefix_pages(prompt: &[u32], cached: &[u32], page: usize) -> usize {
    // A block contains only complete pages for both supported page sizes.
    const BLOCK: usize = 1024;
    let matched = prompt
        .chunks_exact(BLOCK)
        .zip(cached.chunks_exact(BLOCK))
        .take_while(|(a, b)| a == b)
        .count()
        * BLOCK;
    matched / page
        + prompt[matched..]
            .chunks_exact(page)
            .zip(cached[matched..].chunks_exact(page))
            .take_while(|(a, b)| a == b)
            .count()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Page {
    index: u32,
    generation: u64,
}

#[derive(Default)]
struct Ownership {
    generation: u64,
    live: u32,
    cached: u32,
}

struct Pool {
    pages: Vec<Ownership>,
    free: Vec<u32>,
    live_pages: usize,
}

pub struct KvPageCounts {
    pub live: usize,
    pub idle_cached: usize,
    pub free: usize,
}

impl Pool {
    fn new(n: usize) -> Self {
        Self {
            pages: (0..n).map(|_| Ownership::default()).collect(),
            free: (0..n as u32).rev().collect(),
            live_pages: 0,
        }
    }

    fn take(&mut self) -> Page {
        let index = self.free.pop().expect("admission reserves all pages");
        let page = &mut self.pages[index as usize];
        assert_eq!(page.live + page.cached, 0);
        page.live = 1;
        self.live_pages += 1;
        page.generation += 1;
        Page {
            index,
            generation: page.generation,
        }
    }

    fn get(&self, page: Page) -> &Ownership {
        let slot = &self.pages[page.index as usize];
        assert_eq!(slot.generation, page.generation);
        slot
    }

    fn can_reserve(&self, needed: usize) -> bool {
        needed <= self.pages.len() - self.live_pages
    }

    fn page_counts(&self) -> KvPageCounts {
        KvPageCounts {
            live: self.live_pages,
            idle_cached: self.pages.len() - self.live_pages - self.free.len(),
            free: self.free.len(),
        }
    }

    fn retain(&mut self, page: Page, cache: bool) {
        self.get(page);
        let entry = &mut self.pages[page.index as usize];
        if cache {
            entry.cached += 1;
        } else {
            if entry.live == 0 {
                self.live_pages += 1;
            }
            entry.live += 1;
        }
    }

    fn release(&mut self, page: Page, cache: bool) {
        self.get(page);
        let entry = &mut self.pages[page.index as usize];
        if cache {
            entry.cached -= 1;
        } else {
            entry.live -= 1;
            if entry.live == 0 {
                self.live_pages -= 1;
            }
        }
        if entry.cached + entry.live == 0 {
            self.free.push(page.index);
        }
    }
}

#[derive(Clone)]
pub struct PromptTokens(Arc<Vec<u32>>);

pub struct WeakPromptTokens(Weak<Vec<u32>>);

impl PromptTokens {
    pub fn downgrade(&self) -> WeakPromptTokens {
        WeakPromptTokens(Arc::downgrade(&self.0))
    }
}

impl WeakPromptTokens {
    pub fn upgrade(&self) -> Option<PromptTokens> {
        self.0.upgrade().map(PromptTokens)
    }
}

impl From<Vec<u32>> for PromptTokens {
    fn from(tokens: Vec<u32>) -> Self {
        // The vector payload drops with the last owner, even if a weak hint remains.
        Self(Arc::new(tokens))
    }
}

impl FromIterator<u32> for PromptTokens {
    fn from_iter<T: IntoIterator<Item = u32>>(iter: T) -> Self {
        iter.into_iter().collect::<Vec<_>>().into()
    }
}

impl Deref for PromptTokens {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        &self.0
    }
}

pub struct Pending {
    pub id: RequestId,
    pub prompt: PromptTokens,
    pub max_output: u32,
    pub scope: [u8; 32],
    pub received: Instant,
}

struct Prefix {
    request: RequestId,
    scope: [u8; 32],
    tokens: PromptTokens,
    pages: Vec<Page>,
    state: Option<SnapshotKey>,
    anchor: bool,
    generated: bool,
}

impl Prefix {
    fn retained(&self, page_size: usize) -> &[u32] {
        &self.tokens[..self.pages.len() * page_size]
    }
}

struct Queued {
    request: Pending,
    elastic: bool,
    bypasses: u8,
    prefix_match: Option<PrefixMatch>,
    live_prefix_matches: BTreeMap<RequestId, LivePrefixMatch>,
}

struct PrefixMatch {
    revision: u64,
    hits: Vec<(usize, usize)>,
}

struct LivePrefixMatch {
    source: WeakPromptTokens,
    pages: usize,
}

enum AdmissionWait {
    Kv,
    Prefix {
        checkpoint: SnapshotKey,
        private_pages: usize,
    },
}

struct Slot {
    request: Pending,
    pages: Vec<Page>,
    page_ids: PageIds,
    cursor: usize,
    last_prefill: u64,
    prefill_us_per_row: u64,
    next: Option<u32>,
    generated: u32,
    awaiting_logits: bool,
    cancelled: bool,
    committed_output: Vec<u32>,
}

impl Slot {
    fn needs_decode_page(&self, page_size: usize) -> bool {
        self.next.is_some() && self.cursor / page_size >= self.pages.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    Context,
    Pool,
    Queue,
    Shutdown,
    Duplicate,
}

#[derive(Debug)]
pub struct Admission {
    pub id: RequestId,
    pub cached_tokens: usize,
    pub restore_state: Option<SnapshotKey>,
}

/// An immutable view of the page IDs visible to one work item.
#[derive(Clone, Default)]
pub struct PageIds {
    buffer: Arc<Vec<u32>>,
    len: usize,
}

impl PageIds {
    /// Retain a shorter visible span without copying its page IDs.
    pub fn prefix(&self, len: usize) -> Option<Self> {
        (len <= self.len).then(|| Self {
            buffer: self.buffer.clone(),
            len,
        })
    }

    fn push(&mut self, id: u32) {
        debug_assert_eq!(self.len, self.buffer.len());
        Arc::make_mut(&mut self.buffer).push(id);
        self.len += 1;
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.buffer[..self.len]
    }

    /// True for an equal or shorter view of the same immutable page buffer.
    pub fn is_prefix_view_of(&self, other: &Self) -> bool {
        self.len <= other.len && Arc::ptr_eq(&self.buffer, &other.buffer)
    }

    pub fn common_prefix_len(&self, other: &Self) -> usize {
        let n = self.len.min(other.len);
        if Arc::ptr_eq(&self.buffer, &other.buffer) || self[..n] == other[..n] {
            n
        } else {
            self.iter()
                .zip(other.iter())
                .take_while(|(a, b)| a == b)
                .count()
        }
    }
}

impl From<Vec<u32>> for PageIds {
    fn from(ids: Vec<u32>) -> Self {
        let len = ids.len();
        Self {
            buffer: Arc::new(ids),
            len,
        }
    }
}

impl FromIterator<u32> for PageIds {
    fn from_iter<I: IntoIterator<Item = u32>>(ids: I) -> Self {
        ids.into_iter().collect::<Vec<_>>().into()
    }
}

impl Deref for PageIds {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

impl std::fmt::Debug for PageIds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

#[derive(Clone, Debug)]
pub struct Work {
    pub id: RequestId,
    pub start_pos: usize,
    pub tokens: Vec<u32>,
    pub pages: PageIds,
    pub logits: bool,
    pub prefill: bool,
    pub save_state: bool,
}

impl Work {
    pub fn snapshot_key(&self) -> Option<SnapshotKey> {
        self.save_state.then(|| SnapshotKey {
            request: self.id,
            tokens: self.start_pos + self.tokens.len(),
        })
    }
}

pub struct Turn {
    pub admitted: Vec<Admission>,
    pub kv_exhausted: Option<RequestId>,
    pub batch: Option<Batch>,
}

#[derive(Debug)]
pub struct Batch {
    pub epoch: u64,
    pub items: Vec<Work>,
}

pub struct Scheduler {
    page_size: usize,
    slots: usize,
    context: usize,
    idle_chunk: usize,
    max_idle_chunk: usize,
    mixed_chunk: usize,
    flexible_mixed_chunk: bool,
    parallel_prefill: bool,
    mixed_timing: Option<MixedTiming>,
    pool: Pool,
    // Contiguous histories cannot alias another request's KV. An idle
    // checkpoint pins its source allocation, including the decoded tail.
    private_histories: Option<BTreeMap<RequestId, Vec<Page>>>,
    waiting: VecDeque<Queued>,
    live: BTreeMap<RequestId, Slot>,
    prefixes: VecDeque<Prefix>,
    prefix_revision: u64,
    in_flight: Option<u64>,
    epoch: u64,
    draining: bool,
    hybrid: bool,
    prefix_retention: RecurrentPrefixRetention,
    inflight_prefix_reuse: bool,
    generated_prefixes: bool,
}

struct MixedTiming {
    target_us: u64,
    decode_us: [u64; 9],
}

impl MixedTiming {
    fn decode_estimate(&self, width: usize) -> u64 {
        if width == 0 {
            return 0;
        }
        let measured = self.decode_us.get(width).copied().unwrap_or(0);
        if measured == 0 {
            self.target_us / 4
        } else {
            measured
        }
    }
}

impl Scheduler {
    pub fn new(page_size: usize, kv_tokens: usize, slots: usize, context: usize) -> Result<Self> {
        Self::with_limits(page_size, kv_tokens, slots, context, 32768, 4, false)
    }

    pub fn new_inkling(
        kv_tokens: usize,
        slots: usize,
        context: usize,
        model_limit: usize,
    ) -> Result<Self> {
        Self::new_inkling_with_prefix_policy(
            kv_tokens,
            slots,
            context,
            model_limit,
            InklingPrefixPolicy::Exact,
        )
    }

    pub fn new_inkling_with_prefix_policy(
        kv_tokens: usize,
        slots: usize,
        context: usize,
        model_limit: usize,
        policy: InklingPrefixPolicy,
    ) -> Result<Self> {
        let mut out = Self::with_limits(256, kv_tokens, slots, context, model_limit, 8, true)?;
        out.prefix_retention = policy.retention();
        Ok(out)
    }

    pub fn new_qwen_hybrid(
        kv_tokens: usize,
        slots: usize,
        context: usize,
        model_limit: usize,
    ) -> Result<Self> {
        Self::new_paged_recurrent(kv_tokens, slots, context, model_limit)
    }

    pub fn new_paged_recurrent(
        kv_tokens: usize,
        slots: usize,
        context: usize,
        model_limit: usize,
    ) -> Result<Self> {
        let mut scheduler = Self::new_paged_recurrent_with_prefixes(
            kv_tokens,
            slots,
            context,
            model_limit,
            InklingPrefixPolicy::EXACT_LIMIT,
        )?;
        // Long contexts use an edited-tail anchor; shorter ones need two exact
        // snapshots so a follow-up can reuse both its input and generated turn.
        scheduler.prefix_retention = if context > RecurrentPrefixRetention::MIN_ANCHORED_PREFIX {
            RecurrentPrefixRetention {
                exact: 1,
                anchors: 1,
            }
        } else {
            RecurrentPrefixRetention::exact(InklingPrefixPolicy::EXACT_LIMIT)
        };
        Ok(scheduler)
    }

    pub fn new_paged_recurrent_with_prefixes(
        kv_tokens: usize,
        slots: usize,
        context: usize,
        model_limit: usize,
        prefix_entries: usize,
    ) -> Result<Self> {
        Self::paged_recurrent(kv_tokens, slots, context, model_limit, prefix_entries, 8)
    }

    pub fn new_mistral5(
        kv_tokens: usize,
        slots: usize,
        context: usize,
        model_limit: usize,
    ) -> Result<Self> {
        let mut out = Self::new_paged_recurrent(kv_tokens, slots, context, model_limit)?;
        out.private_histories = Some(BTreeMap::new());
        Ok(out)
    }

    pub fn new_qwen4(
        kv_tokens: usize,
        slots: usize,
        context: usize,
        model_limit: usize,
    ) -> Result<Self> {
        let mut out = Self::paged_recurrent(
            kv_tokens,
            slots,
            context,
            model_limit,
            InklingPrefixPolicy::EXACT_LIMIT,
            crate::flash_next::prefix::MAX_STATE_SLOTS,
        )?;
        out.inflight_prefix_reuse = true;
        out.flexible_mixed_chunk = true;
        Ok(out)
    }

    fn paged_recurrent(
        kv_tokens: usize,
        slots: usize,
        context: usize,
        model_limit: usize,
        prefix_entries: usize,
        slot_limit: usize,
    ) -> Result<Self> {
        let mut out = Self::with_limits(
            256,
            kv_tokens,
            slots,
            context,
            model_limit,
            slot_limit,
            true,
        )?;
        out.max_idle_chunk = 4096;
        out.prefix_retention = RecurrentPrefixRetention::exact(prefix_entries);
        Ok(out)
    }

    fn with_limits(
        page_size: usize,
        kv_tokens: usize,
        slots: usize,
        context: usize,
        context_limit: usize,
        slot_limit: usize,
        hybrid: bool,
    ) -> Result<Self> {
        let page_limit = if hybrid { u16::MAX as usize } else { 4096 };
        ensure!(
            matches!(page_size, 16 | 256)
                && kv_tokens > 0
                && kv_tokens.is_multiple_of(page_size)
                && kv_tokens / page_size <= page_limit
                && (1..=slot_limit).contains(&slots)
                && (1..=context_limit).contains(&context)
                && context <= kv_tokens,
            "invalid scheduler budget"
        );
        Ok(Self {
            page_size,
            slots,
            context,
            idle_chunk: 512,
            max_idle_chunk: 1024,
            mixed_chunk: 256,
            flexible_mixed_chunk: false,
            parallel_prefill: false,
            mixed_timing: None,
            pool: Pool::new(kv_tokens / page_size),
            private_histories: None,
            live: BTreeMap::new(),
            waiting: VecDeque::new(),
            prefixes: VecDeque::new(),
            prefix_revision: 0,
            in_flight: None,
            epoch: 0,
            draining: false,
            hybrid,
            prefix_retention: InklingPrefixPolicy::Exact.retention(),
            inflight_prefix_reuse: false,
            generated_prefixes: false,
        })
    }

    pub fn set_chunks(&mut self, idle: usize, mixed: usize) -> Result<()> {
        let standard = [128, 256, 512, 896, 1024];
        let supported_mixed = if self.flexible_mixed_chunk {
            (1..=1024).contains(&mixed)
        } else {
            standard.contains(&mixed) || self.hybrid && matches!(mixed, 32 | 64)
        };
        ensure!(
            idle <= self.max_idle_chunk
                && (standard.contains(&idle) || matches!(idle, 2048 | 4096) || idle == 1)
                && supported_mixed,
            "unsupported prefill chunk"
        );
        self.idle_chunk = idle;
        self.mixed_chunk = mixed;
        Ok(())
    }

    pub fn configure_recurrent_prefixes(
        &mut self,
        retention: RecurrentPrefixRetention,
    ) -> Result<()> {
        ensure!(
            self.hybrid && self.epoch == 0 && self.live.is_empty() && self.waiting.is_empty(),
            "configure recurrent prefixes before accepting requests"
        );
        ensure!(
            retention.exact != 0 || retention.anchors == 0,
            "edited checkpoints require retained exact prefixes"
        );
        self.prefix_retention = retention;
        Ok(())
    }

    /// Share the configured row budget across prefill lanes in a packed forward.
    /// The backend needs a staging slot for each simultaneous prefix snapshot.
    pub fn set_parallel_prefill(&mut self, enabled: bool) {
        self.parallel_prefill = enabled;
    }

    /// Let queued requests reuse a matching recurrent checkpoint once it is saved.
    pub fn set_inflight_prefix_reuse(&mut self, enabled: bool) {
        self.inflight_prefix_reuse = enabled && self.hybrid;
    }

    pub fn set_mixed_prefill_target_ms(&mut self, target_ms: Option<u64>) -> Result<()> {
        self.mixed_timing = target_ms
            .map(|ms| {
                ensure!(
                    self.hybrid && ms > 0,
                    "a positive mixed prefill target requires Inkling"
                );
                let target_us = ms
                    .checked_mul(1000)
                    .context("mixed prefill target overflow")?;
                Ok(MixedTiming {
                    target_us,
                    decode_us: [0; 9],
                })
            })
            .transpose()?;
        Ok(())
    }

    pub fn observe_forward(&mut self, batch: &Batch, elapsed_us: u64) {
        let Some(timing) = self.mixed_timing.as_mut() else {
            return;
        };
        let width = batch.items.iter().filter(|work| !work.prefill).count();
        let prefill = batch.items.iter().filter(|work| work.prefill);
        let rows = prefill
            .clone()
            .map(|work| work.tokens.len() as u64)
            .sum::<u64>();
        if rows > 0 {
            // Keep charging prefill for at least half of a mixed sample.
            let decode = timing.decode_estimate(width).min(elapsed_us / 2);
            let estimate = (elapsed_us - decode).div_ceil(rows).max(1);
            for work in prefill {
                if let Some(slot) = self.live.get_mut(&work.id) {
                    slot.prefill_us_per_row = estimate;
                }
            }
        } else if width > 0
            && let Some(sample) = timing.decode_us.get_mut(width)
        {
            *sample = elapsed_us.max(1);
        }
    }

    fn mixed_rows(&self, slot: &Slot, width: usize) -> usize {
        let Some(timing) = &self.mixed_timing else {
            return self.mixed_chunk;
        };
        let available = timing
            .target_us
            .saturating_sub(timing.decode_estimate(width));
        let rows = available.checked_div(slot.prefill_us_per_row).unwrap_or(32);
        [1024, 896, 512, 256, 128, 64, 32]
            .into_iter()
            .find(|&size| size <= self.mixed_chunk && size as u64 <= rows)
            .unwrap_or(self.mixed_chunk.min(32))
    }

    pub fn submit(&mut self, req: Pending) -> std::result::Result<(), Reject> {
        self.submit_with_reservation(req, false)
    }

    pub fn submit_elastic(&mut self, req: Pending) -> std::result::Result<(), Reject> {
        self.submit_with_reservation(req, true)
    }

    fn submit_with_reservation(
        &mut self,
        req: Pending,
        elastic: bool,
    ) -> std::result::Result<(), Reject> {
        if self.draining {
            return Err(Reject::Shutdown);
        }
        let (p, o) = (req.prompt.len(), req.max_output as usize);
        let total = p.checked_add(o).ok_or(Reject::Context)?;
        if p == 0 || o == 0 || total > self.context {
            return Err(Reject::Context);
        }
        if total.div_ceil(self.page_size) > self.pool.pages.len() {
            return Err(Reject::Pool);
        }
        if self.waiting.len() >= MAX_QUEUE {
            return Err(Reject::Queue);
        }
        if self.live.contains_key(&req.id) || self.waiting.iter().any(|q| q.request.id == req.id) {
            return Err(Reject::Duplicate);
        }
        self.waiting.push_back(Queued {
            request: req,
            elastic,
            bypasses: 0,
            prefix_match: None,
            live_prefix_matches: BTreeMap::new(),
        });
        Ok(())
    }

    pub fn count(&self) -> (usize, usize, usize) {
        (self.waiting.len(), self.live.len(), self.pool.free.len())
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Each threshold admits one additional request, up to the number of
    /// resident state slots. Apply before accepting work, after sizing KV.
    pub fn apply_slot_thresholds(&mut self, thresholds: &[usize]) {
        let tokens = self.pool.free.len() * self.page_size;
        let allowed = slots_for_pool(tokens, thresholds);
        self.slots = self.slots.min(allowed);
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn kv_page_counts(&self) -> KvPageCounts {
        self.pool.page_counts()
    }

    pub fn kv_page_size_tokens(&self) -> usize {
        self.page_size
    }

    pub fn uses_recurrent_state(&self) -> bool {
        self.hybrid
    }

    pub fn set_generated_prefixes(&mut self, enabled: bool) {
        self.generated_prefixes = enabled;
    }

    pub fn generated_prefixes(&self) -> bool {
        self.generated_prefixes
    }

    /// Borrow the original prompt of a live request.
    pub fn live_prompt(&self, id: RequestId) -> Option<&[u32]> {
        self.live_prompt_tokens(id).map(|prompt| &**prompt)
    }

    pub fn live_prompt_tokens(&self, id: RequestId) -> Option<&PromptTokens> {
        self.live.get(&id).map(|slot| &slot.request.prompt)
    }

    pub fn decode_lookahead(&self, item: &Work, depth: usize) -> usize {
        if item.prefill || !item.logits || item.tokens.len() != 1 {
            return 0;
        }
        let Some(slot) = self.live.get(&item.id) else {
            return 0;
        };
        // Verification can use the already-owned tail of this page. Reserve
        // one output position for the final target token after the proposals.
        let output = (slot.request.max_output - slot.generated).saturating_sub(1);
        let tail = self.page_size - 1 - item.start_pos % self.page_size;
        depth.min(output as usize).min(tail)
    }

    /// Predict the next idle prompt chunk, including the needed preceding tokens.
    pub fn prefill_lookahead(&self, item: &Work, preceding: usize) -> Option<(&[u32], usize)> {
        let slot = self.live.get(&item.id)?;
        if !item.prefill || item.logits || item.start_pos != slot.cursor {
            return None;
        }
        let at = item.start_pos + item.tokens.len();
        let length = slot.request.prompt.len();
        if at >= length {
            return None;
        }
        let mut end = (at + self.idle_chunk).min(length);
        if let Some(boundary) = self.next_snapshot_boundary(slot, at) {
            end = end.min(boundary);
        }
        Some((
            &slot.request.prompt[at.saturating_sub(preceding)..end],
            end - at,
        ))
    }

    pub fn state_owners(&self) -> (Vec<RequestId>, Vec<SnapshotKey>) {
        (
            self.live.keys().copied().collect(),
            self.prefixes.iter().filter_map(|p| p.state).collect(),
        )
    }

    // Private-history decoders copy pages on restore. Compare their retained
    // input instead. This only ranks victims; it never authorizes a restore.
    fn same_branch(&self, shorter: &Prefix, longer: &Prefix) -> bool {
        shorter.scope == longer.scope
            && if self.private_histories.is_some() {
                longer
                    .retained(self.page_size)
                    .starts_with(shorter.retained(self.page_size))
            } else {
                longer.pages.starts_with(&shorter.pages)
            }
    }

    // Prefer a redundant checkpoint to another conversation's only state.
    fn prefix_victim(&self, incoming: &Prefix, oldest: usize) -> usize {
        self.prefixes
            .iter()
            .position(|old| {
                old.anchor == incoming.anchor
                    && !old.generated
                    && std::iter::once(incoming).chain(&self.prefixes).any(|new| {
                        new.anchor == old.anchor
                            && !new.generated
                            && new.pages.len() > old.pages.len()
                            && self.same_branch(old, new)
                    })
            })
            .unwrap_or(oldest)
    }

    fn touch_prefix(&mut self, index: usize) {
        let hit = &self.prefixes[index];
        // A short follow-up can hit the exact state without creating a new
        // edit anchor. Keep its nearest retained ancestor hot as well.
        let anchor =
            if self.hybrid && self.prefix_retention.anchors > 0 && !hit.anchor && !hit.generated {
                self.prefixes
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.anchor && self.same_branch(p, hit))
                    .max_by_key(|(_, p)| p.pages.len())
                    .map(|(i, _)| i)
            } else {
                None
            };
        if index + 1 == self.prefixes.len() && anchor.is_none_or(|i| i + 1 == index) {
            return;
        }
        let prefix = self.prefixes.remove(index).expect("prefix exists");
        if let Some(i) = anchor {
            let i = if i > index { i - 1 } else { i };
            let anchor = self.prefixes.remove(i).expect("anchor exists");
            self.prefixes.push_back(anchor);
        }
        self.prefixes.push_back(prefix);
        self.prefix_revision = self.prefix_revision.wrapping_add(1);
    }

    fn remove_prefix(&mut self, index: usize) {
        let prefix = self.prefixes.remove(index).expect("prefix exists");
        for page in prefix.pages {
            self.pool.release(page, true);
        }
        if let Some(histories) = &mut self.private_histories
            && !self.prefixes.iter().any(|p| p.request == prefix.request)
            && let Some(pages) = histories.remove(&prefix.request)
        {
            for page in pages {
                self.pool.release(page, true);
            }
        }
        self.prefix_revision = self.prefix_revision.wrapping_add(1);
    }

    fn push_prefix(&mut self, prefix: Prefix) {
        for &page in &prefix.pages {
            self.pool.retain(page, true);
        }
        self.prefixes.push_back(prefix);
        self.prefix_revision = self.prefix_revision.wrapping_add(1);
    }

    /// Publish only complete pages of committed output. For recurrent models
    /// the caller must first save the live state at this same cursor.
    pub fn cache_decoded_prefix(
        &mut self,
        id: RequestId,
        snapshot: impl FnOnce(SnapshotKey, &[RequestId], &[SnapshotKey]) -> Result<()>,
    ) -> Result<()> {
        if !self.generated_prefixes || (self.hybrid && self.prefix_retention.exact == 0) {
            return Ok(());
        }
        ensure!(self.in_flight.is_none(), "cannot cache in-flight decode");
        let slot = self
            .live
            .get(&id)
            .context("missing decode prefix request")?;
        let pos = slot.cursor;
        if !slot.awaiting_logits
            || !pos.is_multiple_of(self.page_size)
            || slot.committed_output.len() < self.page_size
        {
            return Ok(());
        }
        let req = &slot.request;
        ensure!(
            req.prompt.len() + slot.committed_output.len() == pos,
            "decode prefix does not match the committed cursor"
        );
        if self.prefixes.iter().any(|p| {
            let saved = p.retained(self.page_size);
            p.scope == req.scope
                && saved.len() == pos
                && saved.starts_with(&req.prompt)
                && saved[req.prompt.len()..] == slot.committed_output
        }) {
            return Ok(());
        }
        let victim = self
            .prefixes
            .iter()
            .position(|p| p.generated && p.request == id);
        let victim = if victim.is_none()
            && self.hybrid
            && self.prefixes.iter().filter(|p| !p.anchor).count() >= self.prefix_retention.exact
        {
            // Preserve the best reusable input prefix for alternate answers.
            let input = &req.prompt[..req.prompt.len() - 1];
            let protect = self
                .prefixes
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    !p.anchor
                        && p.scope == req.scope
                        && input.starts_with(p.retained(self.page_size))
                })
                .max_by_key(|(i, p)| (p.pages.len(), *i))
                .map(|(i, _)| i);
            let Some((i, _)) = self
                .prefixes
                .iter()
                .enumerate()
                .filter(|(i, p)| {
                    !p.anchor && Some(*i) != protect && Arc::strong_count(&p.tokens.0) == 1
                })
                .min_by_key(|(i, p)| (!p.generated, *i))
            else {
                return Ok(());
            };
            Some(i)
        } else if victim.is_none() && !self.hybrid && self.prefixes.len() >= self.pool.pages.len() {
            Some(0)
        } else {
            victim
        };
        let state = self.hybrid.then_some(SnapshotKey {
            request: id,
            tokens: pos,
        });
        let mut tokens = Vec::with_capacity(pos);
        tokens.extend_from_slice(&req.prompt);
        tokens.extend_from_slice(&slot.committed_output);
        let prefix = Prefix {
            request: id,
            scope: req.scope,
            tokens: tokens.into(),
            pages: slot.pages[..pos / self.page_size].to_vec(),
            state,
            anchor: false,
            generated: true,
        };
        if let Some(key) = state {
            let (live, retained) = self.state_owners();
            snapshot(key, &live, &retained)?;
        }
        if let Some(i) = victim {
            self.remove_prefix(i);
        }
        self.push_prefix(prefix);
        Ok(())
    }

    pub fn discard_request_prefixes(&mut self, request: RequestId) {
        while let Some(i) = self
            .prefixes
            .iter()
            .position(|prefix| prefix.request == request)
        {
            self.remove_prefix(i);
        }
    }

    fn evict_idle_tail(&mut self, needed: usize) -> bool {
        if self.hybrid {
            // A local state snapshot is valid only at its original boundary.
            if let Some(i) = self
                .prefixes
                .iter()
                .position(|p| p.pages.iter().any(|&page| self.pool.get(page).live == 0))
            {
                self.remove_prefix(i);
                return true;
            }
            return false;
        }
        let Some(index) = self.prefixes.iter().position(|item| {
            item.pages
                .last()
                .is_some_and(|&p| self.pool.get(p).live == 0)
        }) else {
            return false;
        };
        let prefix = &mut self.prefixes[index];
        // A live request may own the head while the suffix is safe to reclaim.
        while self.pool.free.len() < needed {
            let Some(&page) = prefix.pages.last() else {
                break;
            };
            if self.pool.get(page).live != 0 {
                break;
            }
            prefix.pages.pop();
            self.pool.release(page, true);
        }
        if prefix.pages.is_empty() {
            self.prefixes.remove(index);
        } else if prefix.tokens.len() / 2 > prefix.pages.len() * self.page_size {
            prefix.tokens = prefix.retained(self.page_size).to_vec().into();
        }
        self.prefix_revision = self.prefix_revision.wrapping_add(1);
        true
    }

    fn preparing_prefix(
        &mut self,
        queue_index: usize,
        cached: usize,
        shared_needed: usize,
        paused: &[RequestId],
        checkpoints: &BTreeMap<RequestId, usize>,
    ) -> Option<SnapshotKey> {
        if !self.inflight_prefix_reuse || self.prefix_retention.exact == 0 {
            return None;
        }
        let queued = &mut self.waiting[queue_index];
        let request = &queued.request;
        let prompt = &request.prompt[..request.prompt.len() - 1];
        let probes = &mut queued.live_prefix_matches;
        probes.retain(|id, _| self.live.contains_key(id));
        self.live.values().find_map(|slot| {
            let source = &slot.request;
            if slot.cancelled
                || source.scope != request.scope
                || slot.cursor < cached
                || paused.contains(&source.id)
                || prompt.first() != source.prompt.first()
            {
                return None;
            }
            let scheduled = self.prefix_retention.next_boundary(
                source.prompt.len(),
                self.page_size,
                slot.cursor,
            )?;
            if scheduled / self.page_size < shared_needed {
                return None;
            }
            // Compare each pair of immutable prompts once, even if the next cut changes.
            let probe = || LivePrefixMatch {
                source: source.prompt.downgrade(),
                pages: matching_prefix_pages(
                    prompt,
                    &source.prompt[..source.prompt.len() - 1],
                    self.page_size,
                ),
            };
            let seen = probes.entry(source.id).or_insert_with(&probe);
            if seen.source.0.as_ptr() != Arc::as_ptr(&source.prompt.0) {
                *seen = probe();
            }
            let common = seen.pages * self.page_size;
            // Later waiters can join the first planned cut without changing its reservation.
            let tokens = checkpoints
                .get(&source.id)
                .copied()
                .unwrap_or(scheduled.min(common));
            (tokens > slot.cursor && tokens <= common && tokens / self.page_size >= shared_needed)
                .then_some(SnapshotKey {
                    request: source.id,
                    tokens,
                })
        })
    }

    fn try_admit(
        &mut self,
        queue_index: usize,
        paused: &[RequestId],
        held_pages: usize,
        checkpoints: &BTreeMap<RequestId, usize>,
    ) -> Result<Admission, AdmissionWait> {
        let queued = &mut self.waiting[queue_index];
        let req = &queued.request;
        let output_reserve = if queued.elastic {
            1
        } else {
            req.max_output as usize
        };
        let total = (req.prompt.len() + output_reserve).div_ceil(self.page_size);
        let available = (self.pool.pages.len() - self.pool.live_pages).saturating_sub(held_pages);
        let shared_needed = total.saturating_sub(available);
        let private = self.private_histories.is_some();
        if private && shared_needed != 0 {
            return Err(AdmissionWait::Kv);
        }
        // The last prompt token must run to produce the first output logits.
        let prompt = &req.prompt[..req.prompt.len() - 1];
        let first = req.prompt[0];
        let candidates = self
            .prefixes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.scope == req.scope && p.tokens.first() == Some(&first))
            .filter_map(|(index, p)| {
                let retained = p.retained(self.page_size);
                if self.hybrid {
                    // Recurrent state can only restore at the saved boundary.
                    prompt
                        .starts_with(retained)
                        .then_some((p.pages.len(), index))
                } else {
                    let n = matching_prefix_pages(prompt, retained, self.page_size);
                    (n > 0).then_some((n, index))
                }
            });
        let fits = |&(n, index): &(usize, usize)| {
            shared_needed == 0
                || (n >= shared_needed
                    && self.prefixes[index].pages[..n]
                        .iter()
                        .filter(|&&p| self.pool.get(p).live != 0)
                        .count()
                        >= shared_needed)
        };
        let hit = if self.hybrid {
            // Cache token matches only: current live ownership can make a
            // shorter snapshot fit where the longest match would block.
            if queued
                .prefix_match
                .as_ref()
                .is_none_or(|probe| probe.revision != self.prefix_revision)
            {
                queued.prefix_match = Some(PrefixMatch {
                    revision: self.prefix_revision,
                    hits: candidates.collect(),
                });
            }
            queued
                .prefix_match
                .as_ref()
                .expect("refreshed prefix matches")
                .hits
                .iter()
                .copied()
                .filter(fits)
                .max()
        } else {
            candidates.filter(fits).max()
        };
        let cached = hit.map_or(0, |(n, _)| n * self.page_size);
        if !private
            && let Some(checkpoint) =
                self.preparing_prefix(queue_index, cached, shared_needed, paused, checkpoints)
        {
            return Err(AdmissionWait::Prefix {
                checkpoint,
                private_pages: total - checkpoint.tokens / self.page_size,
            });
        }
        if hit.is_none() && !self.pool.can_reserve(total + held_pages) {
            return Err(AdmissionWait::Kv);
        }
        let restore_state = hit.and_then(|(_, index)| self.prefixes[index].state);
        let reused = hit
            .filter(|_| !private)
            .map_or(&[][..], |(n, index)| &self.prefixes[index].pages[..n]);
        let mut pages = reused.to_vec();
        for &page in &pages {
            self.pool.retain(page, false);
        }
        let needed = total - pages.len();
        if let Some((_, index)) = hit {
            self.touch_prefix(index);
        }
        while self.pool.free.len() < needed && self.evict_idle_tail(needed) {}
        if self.pool.free.len() < needed {
            for page in pages {
                self.pool.release(page, false);
            }
            return Err(AdmissionWait::Kv);
        }
        let cached_tokens = cached;
        pages.extend((0..needed).map(|_| self.pool.take()));
        let page_ids = pages.iter().map(|page| page.index).collect();
        let request = self
            .waiting
            .remove(queue_index)
            .expect("queued request exists")
            .request;
        let id = request.id;
        self.live.insert(
            id,
            Slot {
                request,
                pages,
                page_ids,
                cursor: cached_tokens,
                last_prefill: self.epoch,
                prefill_us_per_row: 0,
                next: None,
                generated: 0,
                awaiting_logits: false,
                cancelled: false,
                committed_output: Vec::new(),
            },
        );
        Ok(Admission {
            id,
            cached_tokens,
            restore_state,
        })
    }

    fn admit(&mut self, paused: &[RequestId]) -> (Vec<Admission>, BTreeMap<RequestId, usize>) {
        let mut admitted = Vec::new();
        let mut checkpoints = BTreeMap::new();
        while self.live.len() < self.slots {
            checkpoints.clear();
            let mut selected = None;
            let mut kv_waiters = Vec::new();
            // Keep a slot and the private suffix pages available for each earlier waiter.
            let mut open_slots = self.slots - self.live.len();
            let mut held_pages = 0;
            for index in 0..self.waiting.len() {
                match self.try_admit(index, paused, held_pages, &checkpoints) {
                    Ok(admission) => {
                        for earlier in kv_waiters {
                            self.waiting[earlier].bypasses += 1;
                        }
                        selected = Some(admission);
                        break;
                    }
                    Err(AdmissionWait::Prefix {
                        checkpoint,
                        private_pages,
                    }) => {
                        checkpoints.insert(checkpoint.request, checkpoint.tokens);
                        held_pages += private_pages;
                        open_slots -= 1;
                        if open_slots == 0 {
                            break;
                        }
                    }
                    Err(AdmissionWait::Kv) => {
                        if !self.hybrid || self.waiting[index].bypasses >= KV_BYPASS_LIMIT {
                            break;
                        }
                        kv_waiters.push(index);
                    }
                }
            }
            let Some(admission) = selected else {
                break;
            };
            admitted.push(admission);
        }
        if self.private_histories.is_some() {
            // Another reservation in this same turn can evict a fork's
            // source before the backend runs. Refill into its private pages
            // rather than retaining an uncharged source during the copy.
            for admission in &mut admitted {
                if let Some(key) = admission.restore_state
                    && !self.prefixes.iter().any(|p| p.state == Some(key))
                {
                    admission.cached_tokens = 0;
                    admission.restore_state = None;
                    self.live.get_mut(&admission.id).unwrap().cursor = 0;
                }
            }
        }
        (admitted, checkpoints)
    }

    fn next_snapshot_boundary(&self, slot: &Slot, at: usize) -> Option<usize> {
        self.hybrid.then_some(())?;
        self.prefix_retention
            .next_boundary(slot.request.prompt.len(), self.page_size, at)
    }

    pub fn next_turn(&mut self) -> Result<Turn> {
        self.next_turn_except(&[])
    }

    fn reserve_decode_pages(&mut self, paused: &[RequestId]) -> bool {
        let waiting = self
            .live
            .values()
            .filter(|s| s.needs_decode_page(self.page_size) && !paused.contains(&s.request.id))
            .map(|s| s.request.id)
            .collect::<Vec<_>>();
        for id in waiting {
            while self.pool.free.is_empty() && self.evict_idle_tail(1) {}
            if self.pool.free.is_empty() {
                return false;
            }
            let slot = self.live.get_mut(&id).expect("live decode row");
            let page = self.pool.take();
            slot.page_ids.push(page.index);
            slot.pages.push(page);
        }
        true
    }

    pub fn next_turn_except(&mut self, paused: &[RequestId]) -> Result<Turn> {
        ensure!(
            self.in_flight.is_none(),
            "previous CUDA batch has not completed"
        );
        let mut kv_exhausted = None;
        let mut decode_ready = self.reserve_decode_pages(paused);
        if !decode_ready
            && self
                .live
                .values()
                .all(|s| s.needs_decode_page(self.page_size))
        {
            // No live request can release a page by making progress. Keep the oldest one moving.
            kv_exhausted = self
                .live
                .values()
                .filter(|s| !paused.contains(&s.request.id))
                .max_by_key(|s| (s.request.received, s.request.id))
                .map(|s| s.request.id);
            if let Some(id) = kv_exhausted {
                self.finish(id);
                decode_ready = self.reserve_decode_pages(paused);
            }
        }
        let (admitted, checkpoints) = if decode_ready && kv_exhausted.is_none() {
            self.admit(paused)
        } else {
            (vec![], BTreeMap::new())
        };
        let boundary = |slot: &Slot| {
            checkpoints
                .get(&slot.request.id)
                .copied()
                .or_else(|| self.next_snapshot_boundary(slot, slot.cursor))
        };
        let make = |slot: &Slot, tokens: Vec<u32>, prefill: bool| {
            let end = slot.cursor + tokens.len();
            Work {
                id: slot.request.id,
                start_pos: slot.cursor,
                tokens,
                logits: !prefill || end == slot.request.prompt.len(),
                prefill,
                save_state: prefill && boundary(slot) == Some(end),
                pages: slot
                    .page_ids
                    .prefix(end.div_ceil(self.page_size))
                    .expect("work uses reserved KV pages"),
            }
        };
        let prefill_order = |slot: &Slot| {
            let rank = if !self.hybrid {
                (0, 0)
            } else if self.epoch - slot.last_prefill >= self.slots as u64 {
                // A sustained stream of short requests must not stall a long prefill.
                (0, slot.last_prefill)
            } else {
                (1, (slot.request.prompt.len() - slot.cursor) as u64)
            };
            (rank, slot.request.received, slot.request.id)
        };
        let mut items = self
            .live
            .values()
            .filter(|req| {
                !paused.contains(&req.request.id) && !req.needs_decode_page(self.page_size)
            })
            .filter_map(|req| req.next.map(|t| make(req, vec![t], false)))
            .collect::<Vec<_>>();
        let eligible = self
            .live
            .values()
            .filter(|s| s.cursor < s.request.prompt.len() && !paused.contains(&s.request.id));
        let decode_width = items.len();
        let chunk_for = |slot| {
            if decode_width == 0 {
                self.idle_chunk
            } else {
                self.mixed_rows(slot, decode_width)
            }
        };
        let work_for = |slot: &Slot, chunk: usize| {
            let mut end = (slot.cursor + chunk).min(slot.request.prompt.len());
            if let Some(cut) = boundary(slot) {
                end = end.min(cut);
            }
            make(slot, slot.request.prompt[slot.cursor..end].to_vec(), true)
        };
        if self.parallel_prefill {
            let mut prefills = eligible.collect::<Vec<_>>();
            prefills.sort_unstable_by_key(|slot| prefill_order(slot));
            if let Some(&first) = prefills.first() {
                let mut budget = chunk_for(first);
                let lanes = prefills.len();
                for (i, slot) in prefills.into_iter().enumerate() {
                    if budget == 0 {
                        break;
                    }
                    let work = work_for(slot, budget.div_ceil(lanes - i));
                    budget -= work.tokens.len();
                    items.push(work);
                }
            }
        } else if let Some(slot) = eligible.min_by_key(|slot| prefill_order(slot)) {
            items.push(work_for(slot, chunk_for(slot)));
        }
        if items.is_empty() {
            return Ok(Turn {
                admitted,
                kv_exhausted,
                batch: None,
            });
        }
        self.epoch = self.epoch.checked_add(1).context("batch epoch overflow")?;
        self.in_flight = Some(self.epoch);
        Ok(Turn {
            admitted,
            kv_exhausted,
            batch: Some(Batch {
                epoch: self.epoch,
                items,
            }),
        })
    }

    /// The caller must have completed the entire batch on the owner stream.
    pub fn completed(&mut self, batch: Batch) -> Result<Vec<RequestId>> {
        ensure!(
            self.in_flight == Some(batch.epoch),
            "wrong CUDA completion epoch"
        );
        self.in_flight = None;
        let mut retire = Vec::new();
        let mut prefixes = Vec::new();
        for item in batch.items {
            let slot = self
                .live
                .get_mut(&item.id)
                .context("unknown completed request")?;
            ensure!(slot.cursor == item.start_pos, "completion cursor mismatch");
            if slot.cancelled {
                // A dispatched tile can already have grown the backing.
                if self.private_histories.is_some() {
                    slot.cursor += item.tokens.len();
                }
                retire.push(item.id);
                continue;
            }
            slot.cursor += item.tokens.len();
            if item.prefill {
                slot.last_prefill = batch.epoch;
            } else if self.generated_prefixes {
                slot.committed_output.extend_from_slice(&item.tokens);
            }
            slot.next = None;
            slot.awaiting_logits = item.logits;
            let state = item.snapshot_key();
            if state.is_some() || (!self.hybrid && item.prefill && item.logits) {
                let n = slot.cursor / self.page_size;
                if n > 0 {
                    let final_boundary =
                        (slot.request.prompt.len() - 1) / self.page_size * self.page_size;
                    prefixes.push(Prefix {
                        request: item.id,
                        scope: slot.request.scope,
                        tokens: slot.request.prompt.clone(),
                        pages: slot.pages[..n].to_vec(),
                        state,
                        anchor: state.is_some()
                            && self.prefix_retention.anchor(final_boundary) == Some(slot.cursor),
                        generated: false,
                    });
                }
            }
        }
        for p in prefixes {
            if let Some(i) = self.prefixes.iter().position(|old| {
                old.scope == p.scope && old.retained(self.page_size) == p.retained(self.page_size)
            }) {
                if p.anchor && !self.prefixes[i].anchor {
                    continue;
                }
                self.remove_prefix(i);
            }
            if self.hybrid {
                // Edit checkpoints and exact prefixes have separate quotas.
                let limit = if p.anchor {
                    self.prefix_retention.anchors
                } else {
                    self.prefix_retention.exact
                };
                if limit == 0 {
                    continue;
                }
                let mut same_kind = self
                    .prefixes
                    .iter()
                    .enumerate()
                    .filter(|(_, old)| old.anchor == p.anchor);
                if let Some((i, _)) = same_kind.next()
                    && 1 + same_kind.count() >= limit
                {
                    self.remove_prefix(self.prefix_victim(&p, i));
                }
            } else {
                while self.prefixes.len() >= self.pool.pages.len() {
                    self.remove_prefix(0);
                }
            }
            self.push_prefix(p);
        }
        for &id in &retire {
            self.finish(id);
        }
        // A disconnected request that did not have work in this batch can also retire now.
        let others = self
            .live
            .values()
            .filter(|s| s.cancelled)
            .map(|s| s.request.id)
            .collect::<Vec<_>>();
        for id in others {
            self.finish(id);
            retire.push(id);
        }
        Ok(retire)
    }

    pub fn next_token(&mut self, id: RequestId, token: u32) -> Result<()> {
        self.next_token_after(id, token, 1)
    }

    pub fn next_token_after(&mut self, id: RequestId, token: u32, count: usize) -> Result<()> {
        ensure!(
            self.in_flight.is_none(),
            "cannot update a request while CUDA is using it"
        );
        let slot = self.live.get_mut(&id).context("unknown decoding request")?;
        let generated = slot
            .generated
            .checked_add(count.try_into()?)
            .context("output count overflow")?;
        ensure!(
            count > 0
                && slot.awaiting_logits
                && generated < slot.request.max_output
                && slot.cursor == slot.request.prompt.len() + generated as usize - 1,
            "request is not awaiting a further decode step"
        );
        slot.generated = generated;
        slot.awaiting_logits = false;
        slot.next = Some(token);
        Ok(())
    }

    pub fn finish(&mut self, id: RequestId) {
        if let Some(slot) = self.live.get_mut(&id)
            && self.in_flight.is_some()
        {
            slot.cancelled = true;
            return;
        }
        if let Some(slot) = self.live.remove(&id) {
            if let Some(histories) = &mut self.private_histories
                && self.prefixes.iter().any(|p| p.request == id)
            {
                let used = &slot.pages[..slot.cursor.div_ceil(self.page_size)];
                for &page in used {
                    self.pool.retain(page, true);
                }
                histories.insert(id, used.to_vec());
            }
            for page in slot.pages {
                self.pool.release(page, false);
            }
        } else if let Some(index) = self.waiting.iter().position(|q| q.request.id == id) {
            self.waiting.remove(index);
        }
    }

    pub fn shutdown(&mut self) -> Vec<RequestId> {
        self.draining = true;
        self.waiting.drain(..).map(|q| q.request.id).collect()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn measured_capacity_selects_states_before_admission() -> anyhow::Result<()> {
        const BLOCK: usize = 524_288;
        let tiers = [
            BLOCK,
            2 * BLOCK,
            3 * BLOCK,
            4 * BLOCK + 1,
            5 * BLOCK + 1,
            6 * BLOCK + 1,
            7 * BLOCK + 1,
        ];
        for n in 1..=7 {
            let boundary = n * BLOCK;
            for (pool, expected) in [
                (boundary - 256, n),
                (boundary, if n <= 3 { n + 1 } else { n }),
                (boundary + 256, n + 1),
            ] {
                let mut scheduler = Scheduler::new_inkling(pool, 8, 393_216, 1_048_576)?;
                scheduler.apply_slot_thresholds(&tiers);
                assert_eq!(scheduler.slots(), expected, "pool={pool}");
            }
            assert_eq!(slots_for_pool(tiers[n - 1] - 1, &tiers), n);
            assert_eq!(slots_for_pool(tiers[n - 1], &tiers), n + 1);
        }
        let mut limited = Scheduler::new_inkling(4 * BLOCK, 2, BLOCK, BLOCK)?;
        limited.apply_slot_thresholds(&tiers);
        assert_eq!(limited.slots(), 2);
        let fit = |slots| Ok((1_900_000 - 100_000 * slots, ()));
        // The 3-slot pool could admit four; four states leave room for three.
        let (pool, states, _) = super::size_slot_pool(5, 500_000, Some(&tiers), fit)?;
        assert_eq!(
            (pool, states, super::slots_for_pool(pool, &tiers)),
            (1_500_000, 4, 3)
        );
        assert_eq!(super::size_slot_pool(5, 500_000, None, fit)?.1, 5);
        Ok(())
    }

    use super::*;
    use std::time::Duration;

    #[test]
    fn prefill_lookahead_uses_the_same_page_boundary_as_the_next_work() -> Result<()> {
        let mut s = Scheduler::new_paged_recurrent(2048, 2, 2048, 2048)?;
        s.set_chunks(512, 128)?;
        let prompt: Vec<u32> = (0..900).collect();
        s.submit(Pending {
            id: 3,
            prompt: prompt.clone().into(),
            max_output: 8,
            scope: [0; 32],
            received: Instant::now(),
        })
        .map_err(|e| anyhow::anyhow!("prefill lookahead rejected: {e:?}"))?;
        let first = s.next_turn()?.batch.context("first prefill")?;
        assert_eq!(first.items[0].tokens.len(), 512);
        assert_eq!(
            s.prefill_lookahead(&first.items[0], 4),
            Some((&prompt[508..768], 256))
        );
        s.completed(first)?;
        let second = s.next_turn()?.batch.context("snapshot prefill")?;
        assert_eq!(second.items[0].tokens, prompt[512..768]);
        assert!(second.items[0].save_state);
        assert_eq!(
            s.prefill_lookahead(&second.items[0], 4),
            Some((&prompt[764..900], 132))
        );
        s.completed(second)?;
        let last = s.next_turn()?.batch.context("last prefill")?;
        assert_eq!(last.items[0].tokens, prompt[768..]);
        assert!(last.items[0].logits);
        assert!(s.prefill_lookahead(&last.items[0], 4).is_none());
        Ok(())
    }

    #[test]
    fn sampled_verification_stops_drawing_on_rejection_or_eos() {
        let draft = [10, 11];
        for (token, terminal, expected) in [
            (42, false, vec![10, 42]),
            (11, true, vec![10, 11]),
            (11, false, vec![10, 11, 99]),
        ] {
            let target = [10, token, 99];
            let mut calls = 0;
            let (row, committed) = GenerationRow::verify_sampled(&draft, || {
                let pick = DraftPick {
                    token: target[calls],
                    terminal: calls == 1 && terminal,
                };
                calls += 1;
                Some(pick)
            });
            assert_eq!(calls, expected.len());
            assert_eq!(committed, expected.len());
            assert!(
                matches!(row, GenerationRow::Verified { tokens, proposed: 2 } if tokens == expected)
            );
        }
    }

    #[test]
    fn greedy_verification_uses_only_the_causal_picks() -> Result<()> {
        let draft = [10, 11, 12];
        for (target, expected) in [
            ([Some(77), None, None, None], &[77][..]),
            ([Some(10), Some(11), Some(42), None], &[10, 11, 42][..]),
            (
                [Some(10), Some(11), Some(12), Some(99)],
                &[10, 11, 12, 99][..],
            ),
        ] {
            let (row, count) = GenerationRow::verify_greedy(&draft, &target)?;
            assert_eq!(count, expected.len());
            assert!(
                matches!(row, GenerationRow::Verified { tokens, proposed: 3 } if tokens == expected)
            );
        }
        for target in [
            [None, Some(11), Some(12), Some(99)],
            [Some(10), None, Some(12), Some(99)],
            [Some(10), Some(11), Some(12), None],
        ] {
            assert!(matches!(
                GenerationRow::verify_greedy(&draft, &target)?,
                (GenerationRow::Single(ScoreRow::Invalid), 0)
            ));
        }
        assert!(matches!(
            GenerationRow::verify_greedy(&[], &[Some(45)])?,
            (GenerationRow::Single(ScoreRow::Greedy(45)), 1)
        ));
        assert!(matches!(
            GenerationRow::verify_greedy(&[], &[None])?,
            (GenerationRow::Single(ScoreRow::Invalid), 0)
        ));
        assert!(GenerationRow::verify_greedy(&draft, &[None]).is_err());
        Ok(())
    }

    #[test]
    fn decode_page_views_stay_valid_across_page_growth() -> Result<()> {
        let at = Instant::now();
        for elastic in [false, true] {
            let mut scheduler = Scheduler::new(16, 64, 1, 64)?;
            let req = request(1, 31, 33, 1, at);
            scheduler.submit_with_reservation(req, elastic).unwrap();
            let prefill = scheduler.next_turn()?.batch.unwrap();
            let initial = prefill.items[0].pages.clone();
            assert_eq!(initial.len(), 2);
            assert_eq!(scheduler.live[&1].pages.len(), if elastic { 2 } else { 4 });
            scheduler.completed(prefill)?;

            scheduler.next_token(1, 7)?;
            let inside = scheduler.next_turn()?.batch.unwrap();
            assert_eq!(inside.items[0].pages.as_ptr(), initial.as_ptr());
            assert_eq!(inside.items[0].pages.as_slice(), initial.as_slice());
            scheduler.completed(inside)?;

            scheduler.next_token(1, 8)?;
            let growth = scheduler.next_turn()?.batch.unwrap();
            let new = &growth.items[0].pages;
            assert_eq!(new.len(), 3);
            assert_eq!(new.as_ptr() == initial.as_ptr(), !elastic);
            assert_eq!(&new[..2], initial.as_slice());
            assert_eq!(new.common_prefix_len(&initial), 2);
            assert!(!initial.contains(&new[2]));
            scheduler.completed(growth)?;
            scheduler.finish(1);
            assert_eq!(scheduler.kv_page_counts().live, 0);
        }
        Ok(())
    }

    #[test]
    fn page_view_comparison_finds_changed_suffix_after_slot_reuse() {
        let former: PageIds = vec![7, 12, 9, 3].into();
        let different: PageIds = vec![7, 12, 6, 3].into();
        assert_eq!(former.common_prefix_len(&different), 2);
        assert_eq!(former.common_prefix_len(&different.prefix(1).unwrap()), 1);
        assert_eq!(former.common_prefix_len(&former.prefix(3).unwrap()), 3);
        assert!(former.prefix(3).unwrap().prefix(4).is_none());
        assert_eq!(former.common_prefix_len(&PageIds::default()), 0);
    }

    #[test]
    fn elastic_requests_grow_past_256_tokens_together() -> Result<()> {
        let at = Instant::now();
        let mut scheduler = Scheduler::new(16, 768, 2, 512)?;
        for id in [1, 2] {
            scheduler
                .submit_elastic(request(id, 16, 496, id as u8, at))
                .unwrap();
        }
        let mut turn = scheduler.next_turn()?;
        assert_eq!(turn.admitted.len(), 2);
        assert_eq!(scheduler.kv_page_counts().live, 4);
        let mut generated = [0; 2];
        while let Some(batch) = turn.batch {
            let winners = batch
                .items
                .iter()
                .filter(|w| w.logits)
                .map(|w| w.id)
                .collect::<Vec<_>>();
            scheduler.completed(batch)?;
            for id in winners {
                generated[id as usize - 1] += 1;
                if generated[id as usize - 1] == 300 {
                    scheduler.finish(id);
                } else {
                    scheduler.next_token_after(id, 1, 1)?;
                }
            }
            turn = scheduler.next_turn()?;
        }
        assert_eq!(generated, [300; 2]);
        assert_eq!(scheduler.kv_page_counts().live, 0);
        Ok(())
    }

    #[test]
    fn decode_waits_for_a_peer_to_release_pages() -> Result<()> {
        let at = Instant::now();
        let mut scheduler = Scheduler::new(16, 64, 2, 64)?;
        scheduler.submit_elastic(request(1, 15, 49, 1, at)).unwrap();
        scheduler.submit(request(2, 31, 3, 2, at)).unwrap();
        let mut generated = [0; 2];
        let mut waited = false;
        for _ in 0..12 {
            let turn = scheduler.next_turn()?;
            assert_eq!(turn.kv_exhausted, None);
            let Some(batch) = turn.batch else { break };
            waited |= batch.items.iter().all(|w| w.id == 2) && generated[0] == 2;
            let ids = batch
                .items
                .iter()
                .filter(|w| w.logits)
                .map(|w| w.id)
                .collect::<Vec<_>>();
            scheduler.completed(batch)?;
            for id in ids {
                generated[id as usize - 1] += 1;
                if generated[id as usize - 1] == [6, 3][id as usize - 1] {
                    scheduler.finish(id);
                } else {
                    scheduler.next_token_after(id, 1, 1)?;
                }
            }
        }
        assert!(waited);
        assert_eq!(generated, [6, 3]);
        Ok(())
    }

    #[test]
    fn full_pool_ends_one_request_only_when_no_live_decode_can_advance() -> Result<()> {
        let at = Instant::now();
        let mut scheduler = Scheduler::new(16, 64, 2, 64)?;
        for id in [1, 2] {
            scheduler
                .submit_elastic(request(id, 31, 33, id as u8, at))
                .unwrap();
        }
        for _ in 0..3 {
            let turn = scheduler.next_turn()?;
            assert_eq!(turn.kv_exhausted, None);
            let batch = turn.batch.context("missing batch before pool fills")?;
            let ids = batch
                .items
                .iter()
                .filter(|w| w.logits)
                .map(|w| w.id)
                .collect::<Vec<_>>();
            scheduler.completed(batch)?;
            for id in ids {
                scheduler.next_token_after(id, 1, 1)?;
            }
        }
        let turn = scheduler.next_turn()?;
        assert_eq!(turn.kv_exhausted, Some(2));
        let batch = turn.batch.context("older request should resume")?;
        assert_eq!(batch.items.len(), 1);
        assert_eq!(batch.items[0].id, 1);
        assert_eq!(batch.items[0].pages.len(), 3);
        Ok(())
    }

    #[test]
    fn prefix_comparison_never_reuses_a_partial_or_different_page() {
        let prompt: Vec<u32> = (0..2304).collect();
        for page in [16, 256] {
            assert_eq!(matching_prefix_pages(&[], &prompt, page), 0);
            assert_eq!(
                matching_prefix_pages(&prompt[..1025], &prompt, page),
                1024 / page
            );
            for i in [0, page - 1, page, page + 1, 1023, 1024, 1025] {
                let mut cached = prompt.clone();
                cached[i] = u32::MAX;
                assert_eq!(matching_prefix_pages(&prompt, &cached, page), i / page);
            }
        }
    }

    fn request(id: RequestId, n: usize, output: u32, scope: u8, at: Instant) -> Pending {
        Pending {
            id,
            prompt: (0..n as u32).collect(),
            max_output: output,
            scope: [scope; 32],
            received: at,
        }
    }

    #[test]
    fn prompt_buffer_lives_until_its_retained_prefix_is_evicted() -> Result<()> {
        let now = Instant::now();
        let mut scheduler = Scheduler::new(16, 128, 2, 128)?;
        let original = request(1, 65, 1, 1, now);
        let hint = original.prompt.downgrade();
        let original_ptr = original.prompt.as_ptr();
        scheduler.submit(original).unwrap();
        let batch = scheduler.next_turn()?.batch.unwrap();
        scheduler.completed(batch)?;
        scheduler.finish(1);
        assert_eq!(hint.upgrade().unwrap().as_ptr(), original_ptr);

        // Trimming most of the saved prefix compacts the token buffer.
        assert!(scheduler.evict_idle_tail(7));
        assert!(hint.upgrade().is_none());
        let compacted = &scheduler.prefixes[0];
        assert_eq!(compacted.retained(16), &(0..16).collect::<Vec<_>>());
        scheduler.submit(request(2, 65, 1, 1, now)).unwrap();
        assert_eq!(scheduler.next_turn()?.admitted[0].cached_tokens, 16);
        Ok(())
    }

    fn snapshot(request: RequestId, tokens: usize) -> SnapshotKey {
        SnapshotKey { request, tokens }
    }

    #[test]
    fn mistral5_forks_charge_private_pages_and_can_queue() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_mistral5(1536, 3, 1024, 1024)?;
        s.submit(request(1, 513, 1, 1, now)).unwrap();
        let first = s.next_turn()?.batch.unwrap();
        assert!(first.items[0].save_state);
        s.completed(first)?;
        for id in [2, 3] {
            s.submit(request(id, 513, 1, 1, now)).unwrap();
        }
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted.len(), 1);
        assert_eq!(turn.admitted[0].restore_state, Some(snapshot(1, 512)));
        assert_eq!(s.count(), (1, 2, 0));
        let a = &s.live[&1].pages;
        assert!(s.live[&2].pages.iter().all(|p| !a.contains(p)));
        s.completed(turn.batch.unwrap())?;
        s.finish(2);
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].id, 3);
        assert_eq!(turn.admitted[0].restore_state, Some(snapshot(1, 512)));
        Ok(())
    }

    #[test]
    fn mistral5_eviction_in_same_turn_recomputes_without_stale_restore() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_mistral5(1536, 2, 1536, 1536)?;
        s.submit(request(1, 513, 1023, 1, now)).unwrap();
        finish_prefill(&mut s, 1)?;
        // Keep the committed partial tail, but free unconsumed output reservations.
        assert_eq!(s.kv_page_counts().idle_cached, 3);
        for id in [2, 3] {
            s.submit(request(id, 513, 1, 1, now)).unwrap();
        }
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted.len(), 2);
        assert!(
            turn.admitted
                .iter()
                .all(|a| a.restore_state.is_none() && a.cached_tokens == 0)
        );
        assert_eq!(turn.batch.unwrap().items[0].start_pos, 0);
        assert_eq!(s.kv_page_counts().idle_cached, 0);
        assert_eq!(s.count(), (0, 2, 0));
        Ok(())
    }

    #[test]
    fn mistral5_cancelled_growth_keeps_tail_until_last_snapshot_eviction() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_mistral5(32_768, 2, 32_768, 32_768)?;
        s.set_chunks(4096, 256)?;
        s.submit(request(1, 16_385, 4096, 1, now)).unwrap();
        for _ in 0..4 {
            let batch = s.next_turn()?.batch.unwrap();
            s.completed(batch)?;
        }
        assert_eq!(s.state_owners().1.len(), 2);
        let batch = s.next_turn()?.batch.unwrap();
        s.finish(1);
        s.completed(batch)?;
        assert_eq!(s.kv_page_counts().idle_cached, 65);
        s.remove_prefix(1);
        assert_eq!(s.kv_page_counts().idle_cached, 65);
        s.remove_prefix(0);
        assert_eq!(s.count(), (0, 0, 128));
        Ok(())
    }

    #[test]
    fn inkling_prefixes_restore_only_a_saved_boundary() -> Result<()> {
        let now = Instant::now();
        let mut model = Scheduler::new_inkling(1_048_576, 2, 524_288, 1_048_576)?;
        model.submit(request(1, 600, 4, 1, now)).unwrap();
        let first = model.next_turn()?.batch.unwrap();
        assert_eq!(first.items[0].tokens.len(), 512);
        assert!(first.items[0].save_state);
        model.completed(first)?;
        let last = model.next_turn()?.batch.unwrap();
        assert!(last.items[0].logits);
        assert!(!last.items[0].save_state);
        model.completed(last)?;
        model.finish(1);
        model.submit(request(2, 650, 4, 1, now)).unwrap();
        let r = model.next_turn()?;
        assert_eq!(r.admitted[0].cached_tokens, 512);
        assert_eq!(r.admitted[0].restore_state, Some(snapshot(1, 512)));
        model.completed(r.batch.unwrap())?;
        model.finish(2);
        let mut partial = request(3, 650, 4, 1, now);
        Arc::make_mut(&mut partial.prompt.0)[260] = 99999;
        model.submit(partial).unwrap();
        let r = model.next_turn()?;
        assert_eq!(r.admitted[0].cached_tokens, 0);
        assert_eq!(r.admitted[0].restore_state, None);
        Ok(())
    }

    fn finish_prefill(s: &mut Scheduler, id: RequestId) -> Result<Vec<SnapshotKey>> {
        let mut checkpoints = Vec::new();
        loop {
            let batch = s.next_turn()?.batch.unwrap();
            assert_eq!(batch.items.len(), 1);
            assert_eq!(batch.items[0].id, id);
            checkpoints.extend(batch.items[0].snapshot_key());
            let done = batch.items[0].logits;
            s.completed(batch)?;
            if done {
                s.finish(id);
                return Ok(checkpoints);
            }
        }
    }

    #[test]
    fn recurrent_families_keep_an_independent_conversation() -> Result<()> {
        let now = Instant::now();
        for mut s in [
            Scheduler::new_paged_recurrent(131072, 2, 32768, 32768)?,
            Scheduler::new_mistral5(131072, 2, 32768, 32768)?,
            Scheduler::new_inkling(131072, 2, 32768, 32768)?,
            Scheduler::new_qwen_hybrid(131072, 2, 32768, 32768)?,
        ] {
            s.configure_recurrent_prefixes(RecurrentPrefixRetention::exact(2))?;
            for (id, len, scope) in [(1, 8193, 1), (2, 4097, 2), (3, 6145, 2), (4, 8193, 2)] {
                s.submit(request(id, len, 1, scope, now)).unwrap();
                finish_prefill(&mut s, id)?;
            }
            s.submit(request(5, 8300, 1, 1, now)).unwrap();
            let turn = s.next_turn()?;
            assert_eq!(turn.admitted[0].restore_state, Some(snapshot(1, 8192)));
        }
        Ok(())
    }

    #[test]
    fn qwen4_busy_thread_does_not_displace_a_long_conversation() -> Result<()> {
        let now = Instant::now();
        for slots in [2usize, 4] {
            for edit in [false, true] {
                let mut s = Scheduler::new_qwen4(1_947_136, slots, 524_288, 1_048_576)?;
                s.configure_recurrent_prefixes(RecurrentPrefixRetention {
                    exact: slots,
                    anchors: slots,
                })?;
                s.set_chunks(4096, 256)?;
                s.submit(request(1, 192_125, 1, 1, now)).unwrap();
                finish_prefill(&mut s, 1)?;
                // Other turns share one rapidly growing prompt on this same worker.
                for turn in 0..(slots + 3) {
                    let id = turn as u64 + 2;
                    s.submit(request(id, 98_405 + turn * 6_144, 1, 2, now))
                        .unwrap();
                    finish_prefill(&mut s, id)?;
                }
                let mut reply = request(20, 193_211, 1, 1, now);
                if edit {
                    Arc::make_mut(&mut reply.prompt.0)[191_500] = u32::MAX;
                }
                s.submit(reply).unwrap();
                let turn = s.next_turn()?;
                let expected = if edit { 192_000 - 4_096 } else { 192_000 };
                assert_eq!(
                    turn.admitted[0].cached_tokens, expected,
                    "slots={slots} edit={edit}"
                );
                assert_eq!(turn.admitted[0].restore_state, Some(snapshot(1, expected)));
                assert!(s.state_owners().1.len() <= 2 * slots);
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_exact_hit_protects_its_edit_anchor_across_a_new_sibling() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_qwen4(691_456, 2, 524_288, 1_048_576)?;
        s.configure_recurrent_prefixes(RecurrentPrefixRetention {
            exact: 2,
            anchors: 2,
        })?;
        s.set_chunks(4096, 256)?;
        s.submit(request(1, 192_049, 1, 1, now)).unwrap();
        finish_prefill(&mut s, 1)?;
        for scope in [2, 3] {
            for i in 0..5 {
                let id = 10 * scope as u64 + i;
                s.submit(request(id, 17_438 + 4608 * i as usize, 1, scope, now))
                    .unwrap();
                finish_prefill(&mut s, id)?;
            }
            let mut follow = request(100 + scope as u64, 192_177, 1, 1, now);
            if scope == 3 {
                Arc::make_mut(&mut follow.prompt.0)[191_457] = u32::MAX;
            }
            s.submit(follow).unwrap();
            let turn = s.next_turn()?;
            let n = if scope == 2 { 192_000 } else { 187_904 };
            assert_eq!(turn.admitted[0].restore_state, Some(snapshot(1, n)));
            s.completed(turn.batch.unwrap())?;
            s.finish(100 + scope as u64);
        }
        Ok(())
    }

    #[test]
    fn qwen4_same_scope_fork_survives_short_sibling_and_real_page_pressure() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_qwen4(32_768, 2, 32_768, 32_768)?;
        s.configure_recurrent_prefixes(RecurrentPrefixRetention {
            exact: 2,
            anchors: 2,
        })?;
        s.set_chunks(1024, 256)?;
        s.submit(request(1, 24_630, 1, 1, now)).unwrap();
        finish_prefill(&mut s, 1)?;
        for id in 2..=7 {
            let mut short = request(id, 512 * id as usize + 1, 1, 1, now);
            Arc::make_mut(&mut short.prompt.0)[44] = 123_456;
            s.submit(short).unwrap();
            finish_prefill(&mut s, id)?;
        }
        let mut fork = request(8, 24_640, 1, 1, now);
        Arc::make_mut(&mut fork.prompt.0)[23_000] = 777;
        s.submit(fork).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].restore_state, Some(snapshot(1, 20_480)));
        assert_eq!(turn.admitted[0].cached_tokens, 20_480);
        s.completed(turn.batch.unwrap())?;
        finish_prefill(&mut s, 8)?;
        // A distinct scope needs almost the whole pool: reclaim even the
        // protected chain rather than stalling admission or reusing stale pages.
        s.submit(request(9, 32_767, 1, 2, now)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].cached_tokens, 0);
        assert_eq!(s.kv_page_counts().live, 128);
        assert!(s.state_owners().1.is_empty());
        s.completed(turn.batch.unwrap())?;
        finish_prefill(&mut s, 9)?;
        s.submit(request(10, 24_640, 1, 1, now)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].restore_state, None);
        assert_eq!(turn.admitted[0].cached_tokens, 0);
        Ok(())
    }

    #[test]
    fn recurrent_prefix_capacity_prevents_four_session_thrash() -> Result<()> {
        let now = Instant::now();
        for (capacity, expected_hits) in [(0, 0), (2, 0), (4, 4)] {
            let mut s =
                Scheduler::new_paged_recurrent_with_prefixes(65_536, 4, 16_384, 16_384, capacity)?;
            for i in 0..4u8 {
                let id = u64::from(i);
                s.submit(request(id, 8193, 1, i, now)).unwrap();
                let checkpoints = finish_prefill(&mut s, id)?;
                assert_eq!(checkpoints.len(), usize::from(capacity != 0));
            }
            let mut hits = 0;
            for i in 0..4u8 {
                let id = u64::from(i) + 10;
                s.submit(request(id, 8209, 1, i, now)).unwrap();
                let turn = s.next_turn()?;
                let admission = &turn.admitted[0];
                assert_eq!(admission.id, id);
                if admission.cached_tokens > 0 {
                    assert_eq!(admission.cached_tokens, 8192);
                    assert_eq!(admission.restore_state, Some(snapshot(u64::from(i), 8192)));
                    hits += 1;
                }
                let batch = turn.batch.unwrap();
                let done = batch.items[0].logits;
                s.completed(batch)?;
                if done {
                    s.finish(id);
                } else {
                    finish_prefill(&mut s, id)?;
                }
            }
            assert_eq!(hits, expected_hits);
            assert_eq!(s.state_owners().1.len(), capacity);
        }
        Ok(())
    }

    #[test]
    fn four_conversations_reuse_their_own_prefix_after_tail_edits() -> Result<()> {
        let now = Instant::now();
        let tokens = 49_200;
        let exact = 49_152;
        let anchor = 45_056;
        for anchors in [0, 4] {
            let mut s = Scheduler::new_paged_recurrent(262_144, 4, 65_536, 65_536)?;
            s.configure_recurrent_prefixes(RecurrentPrefixRetention { exact: 4, anchors })?;
            s.set_chunks(1024, 256)?;
            for i in 0..4u8 {
                let id = u64::from(i);
                s.submit(request(id, tokens, 1, i, now)).unwrap();
                let saved = finish_prefill(&mut s, id)?;
                let expected = if anchors == 0 {
                    vec![snapshot(id, exact)]
                } else {
                    vec![snapshot(id, anchor), snapshot(id, exact)]
                };
                assert_eq!(saved, expected);
            }
            assert_eq!(s.state_owners().1.len(), 4 + anchors);
            // The earlier checkpoints must not replace any of the exact hits.
            s.submit(request(8, tokens + 4, 1, 0, now)).unwrap();
            let repeat = s.next_turn()?;
            assert_eq!(repeat.admitted[0].restore_state, Some(snapshot(0, exact)));
            s.completed(repeat.batch.unwrap())?;
            s.finish(8);

            for i in 0..4u8 {
                let mut edited = request(u64::from(i) + 10, tokens, 1, i, now);
                Arc::make_mut(&mut edited.prompt.0)[47_000] = u32::MAX;
                s.submit(edited).unwrap();
            }
            let turn = s.next_turn()?;
            assert_eq!(turn.admitted.len(), 4);
            for (i, admission) in turn.admitted.iter().enumerate() {
                let expected = (anchors != 0).then_some(snapshot(i as u64, anchor));
                assert_eq!(admission.restore_state, expected);
                assert_eq!(
                    admission.cached_tokens,
                    expected.map_or(0, |key| key.tokens)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn one_exact_prefix_and_one_anchor_reuse_a_glm_tail_edit() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_paged_recurrent(262_144, 4, 65_536, 65_536)?;
        assert_eq!(
            s.prefix_retention,
            RecurrentPrefixRetention {
                exact: 1,
                anchors: 1,
            }
        );
        s.set_chunks(1024, 256)?;

        let tokens = 49_200;
        let anchor = 45_056;
        let exact = 49_152;
        s.submit(request(1, tokens, 1, 1, now)).unwrap();
        assert_eq!(
            finish_prefill(&mut s, 1)?,
            [snapshot(1, anchor), snapshot(1, exact)]
        );

        let mut edited = request(2, tokens, 1, 1, now);
        Arc::make_mut(&mut edited.prompt.0)[47_000] = u32::MAX;
        s.submit(edited).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].cached_tokens, anchor);
        assert_eq!(turn.admitted[0].restore_state, Some(snapshot(1, anchor)));
        Ok(())
    }

    #[test]
    fn short_recurrent_context_keeps_two_exact_prefixes() -> Result<()> {
        let s = Scheduler::new_paged_recurrent(16_384, 2, 8192, 8192)?;
        assert_eq!(
            s.prefix_retention,
            RecurrentPrefixRetention::exact(InklingPrefixPolicy::EXACT_LIMIT)
        );
        Ok(())
    }

    #[test]
    fn edited_tail_reuses_an_earlier_state_and_keeps_the_exact_hit() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_inkling_with_prefix_policy(
            1_048_576,
            2,
            524_288,
            524_288,
            InklingPrefixPolicy::EditedTail,
        )?;
        s.set_chunks(1024, 256)?;
        let anchor = snapshot(1, 470_784);
        let exact = snapshot(1, 474_880);
        s.submit(request(1, 475_000, 4, 1, now)).unwrap();
        assert_eq!(finish_prefill(&mut s, 1)?, [anchor, exact]);

        s.submit(request(2, 475_000, 4, 1, now)).unwrap();
        let repeat = s.next_turn()?;
        assert_eq!(repeat.admitted[0].cached_tokens, exact.tokens);
        assert_eq!(repeat.admitted[0].restore_state, Some(exact));
        s.completed(repeat.batch.unwrap())?;
        s.finish(2);

        let mut edited = request(3, 475_000, 4, 1, now);
        Arc::make_mut(&mut edited.prompt.0)[473_000] = u32::MAX;
        s.submit(edited).unwrap();
        let branch = s.next_turn()?;
        assert_eq!(branch.admitted[0].cached_tokens, anchor.tokens);
        assert_eq!(branch.admitted[0].restore_state, Some(anchor));
        let first = branch.batch.unwrap();
        assert_eq!(first.items[0].start_pos, anchor.tokens);
        assert_eq!(s.kv_page_counts().live, 1856);
        Ok(())
    }

    #[test]
    fn edit_checkpoint_does_not_displace_two_independent_exact_snapshots() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_inkling_with_prefix_policy(
            1_048_576,
            2,
            524_288,
            524_288,
            InklingPrefixPolicy::EditedTail,
        )?;
        s.set_chunks(1024, 256)?;
        for id in 1..=2 {
            s.submit(request(id, 475_000, 4, id as u8, now)).unwrap();
            finish_prefill(&mut s, id)?;
        }
        assert_eq!(
            s.state_owners().1,
            [
                snapshot(1, 474_880),
                snapshot(2, 470_784),
                snapshot(2, 474_880)
            ]
        );
        for id in 3..=4 {
            s.submit(request(id, 475_000, 4, (id - 2) as u8, now))
                .unwrap();
        }
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted.len(), 2);
        for (i, admission) in turn.admitted.iter().enumerate() {
            assert_eq!(admission.id, i as u64 + 3);
            assert_eq!(admission.cached_tokens, 474_880);
            assert_eq!(
                admission.restore_state,
                Some(snapshot(i as u64 + 1, 474_880))
            );
        }
        assert_eq!(s.kv_page_counts().live, 3712);
        Ok(())
    }

    #[test]
    fn waiting_inkling_request_can_use_a_prefix_saved_after_its_first_lookup() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_inkling(1280, 2, 1024, 1024)?;
        s.set_chunks(256, 256)?;
        s.submit(request(1, 513, 1, 1, now)).unwrap();
        let first = s.next_turn()?.batch.unwrap();
        assert!(!first.items[0].save_state);
        s.completed(first)?;

        s.submit(request(2, 769, 1, 1, now)).unwrap();
        let blocked = s.next_turn()?;
        assert!(blocked.admitted.is_empty());
        let snapshot_batch = blocked.batch.unwrap();
        assert!(snapshot_batch.items[0].save_state);
        s.completed(snapshot_batch)?;

        let next = s.next_turn()?;
        assert_eq!(next.admitted.len(), 1);
        let admission = &next.admitted[0];
        assert_eq!((admission.id, admission.cached_tokens), (2, 512));
        assert_eq!(admission.restore_state, Some(snapshot(1, 512)));
        assert_eq!(s.kv_page_counts().live, 5);
        Ok(())
    }

    #[test]
    fn evicting_a_prefix_clears_a_waiting_match_before_slot_reuse() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_inkling(1280, 2, 1024, 1024)?;
        s.submit(request(1, 513, 1, 1, now)).unwrap();
        for _ in 0..2 {
            let batch = s.next_turn()?.batch.unwrap();
            s.completed(batch)?;
        }
        s.finish(1);
        s.submit(request(2, 513, 1, 2, now)).unwrap();
        let batch = s.next_turn()?.batch.unwrap();
        s.completed(batch)?;

        s.submit(request(3, 769, 1, 1, now)).unwrap();
        let blocked = s.next_turn()?;
        assert!(blocked.admitted.is_empty());
        s.completed(blocked.batch.unwrap())?;
        assert!(s.evict_idle_tail(1));
        s.finish(2);

        // The remaining prefix has the same tokens but belongs to scope 2.
        let next = s.next_turn()?;
        assert_eq!(next.admitted.len(), 1);
        let admission = &next.admitted[0];
        assert_eq!((admission.id, admission.cached_tokens), (3, 0));
        assert_eq!(admission.restore_state, None);
        Ok(())
    }

    #[test]
    fn admission_can_use_a_shorter_live_prefix_when_the_longest_cannot_fit() -> Result<()> {
        let now = Instant::now();
        for hybrid in [false, true] {
            let page = if hybrid { 256 } else { 16 };
            let mut s = if hybrid {
                let mut s = Scheduler::new_inkling(5 * page, 2, 4 * page, 4 * page)?;
                s.set_chunks(page, page)?;
                s
            } else {
                Scheduler::new(page, 5 * page, 2, 4 * page)?
            };
            s.submit(request(1, 2 * page + 1, 1, 1, now)).unwrap();
            s.submit(request(2, page + 1, 1, 1, now)).unwrap();
            // They are admitted together with private pages before either
            // request publishes a prefix.
            let mut done = [false; 2];
            while !done.into_iter().all(|x| x) {
                let batch = s.next_turn()?.batch.context("missing prefill")?;
                let item = &batch.items[0];
                let id = item.id;
                let logits = item.logits;
                s.completed(batch)?;
                if logits {
                    done[id as usize - 1] = true;
                    if id == 1 {
                        s.finish(id);
                    }
                }
            }
            let live_page = s.live[&2].pages[0];
            let longest = s.prefixes.iter().find(|p| p.request == 1).unwrap();
            assert_eq!(longest.pages.len(), 2);
            assert_ne!(longest.pages[0], live_page);
            assert_eq!(s.pool.live_pages, 2);

            s.submit(request(3, 3 * page + 1, 1, 1, now)).unwrap();
            let next = s.next_turn()?;
            assert_eq!(next.admitted.len(), 1);
            let entry = &next.admitted[0];
            assert_eq!((entry.id, entry.cached_tokens), (3, page));
            assert_eq!(entry.restore_state, hybrid.then_some(snapshot(2, page)));
            assert_eq!(s.live[&3].pages[0], live_page);
            assert_eq!(s.pool.live_pages, 5);
        }
        Ok(())
    }

    #[test]
    #[ignore = "CPU timing of repeated blocked admission probes"]
    fn long_inkling_waiting_lookup_benchmark() -> Result<()> {
        use std::hint::black_box;

        let now = Instant::now();
        let mut s = Scheduler::new_inkling(950_272, 2, 524_288, 524_288)?;
        s.set_chunks(1024, 256)?;
        s.submit(request(1, 475_000, 1, 1, now)).unwrap();
        loop {
            let batch = s.next_turn()?.batch.unwrap();
            let done = batch.items[0].logits;
            s.completed(batch)?;
            if done {
                break;
            }
        }
        s.finish(1);
        s.submit(request(2, 475_000, 1, 2, now)).unwrap();
        let batch = s.next_turn()?.batch.unwrap();
        s.completed(batch)?;
        s.submit(request(3, 475_000, 32_768, 1, now)).unwrap();

        let mut sample = |force_lookup| {
            const PROBES: usize = 2048;
            let start = Instant::now();
            let checkpoints = BTreeMap::new();
            for _ in 0..PROBES {
                if force_lookup {
                    s.waiting[0].prefix_match = None;
                }
                assert!(
                    black_box(&mut s)
                        .try_admit(0, &[], 0, &checkpoints)
                        .is_err()
                );
            }
            start.elapsed().as_secs_f64() * 1e6 / PROBES as f64
        };
        sample(true);
        sample(false);
        let timings: Vec<_> = (0..6)
            .map(|_| [sample(true), sample(false), sample(true)])
            .collect();
        println!("{{\"prompt_tokens\":475000,\"samples_us\":{timings:?}}}");
        Ok(())
    }

    #[test]
    fn inkling_short_request_gets_logits_during_a_475k_prefill() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_inkling(1_048_576, 2, 524_288, 1_048_576)?;
        s.set_chunks(512, 64)?;
        s.submit(request(1, 475_000, 16, 1, now)).unwrap();
        let mut visited = 0;
        let mut prefilled_pages = PageIds::default();
        while visited < 474_112 {
            let batch = s.next_turn()?.batch.unwrap();
            let long = &batch.items[0];
            assert_eq!(
                (long.id, long.start_pos, long.tokens.len()),
                (1, visited, 512)
            );
            visited += long.tokens.len();
            prefilled_pages = long.pages.clone();
            s.completed(batch)?;
        }

        let later = now + Duration::from_millis(1);
        s.submit(request(2, 192, 16, 2, later)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].id, 2);
        let short = turn.batch.unwrap();
        assert_eq!(
            short.items[0].id, 2,
            "the admitted short prompt should prefill now"
        );
        assert!(short.items[0].prefill && short.items[0].logits);
        s.completed(short)?;
        s.next_token(2, 42)?;

        let mixed = s.next_turn()?.batch.unwrap();
        let [decode, prefill] = mixed.items.as_slice() else {
            anyhow::bail!("expected simultaneous decode and prefill");
        };
        assert_eq!(decode.id, 2);
        assert!(!decode.prefill);
        assert_eq!(
            (prefill.id, prefill.start_pos, prefill.tokens.len()),
            (1, 474_112, 64)
        );
        assert_eq!(
            &prefill.pages[..prefilled_pages.len()],
            prefilled_pages.as_slice()
        );
        s.completed(mixed)?;
        s.finish(2);
        let idle = s.next_turn()?.batch.unwrap();
        assert_eq!(idle.items.len(), 1);
        let long = &idle.items[0];
        assert_eq!(
            (long.id, long.start_pos, long.tokens.len()),
            (1, 474_176, 512)
        );
        Ok(())
    }

    #[test]
    fn packed_prefill_finishes_a_four_prompt_wave_and_restores_its_retained_prefixes() -> Result<()>
    {
        let now = Instant::now();
        let mut s = Scheduler::new_paged_recurrent_with_prefixes(8192, 4, 4096, 4096, 2)?;
        s.set_chunks(256, 128)?;
        s.set_parallel_prefill(true);
        for id in 1..=4 {
            s.submit(request(id, 257, 4, id as u8, now)).unwrap();
        }
        for turn in 0..4 {
            let batch = s.next_turn()?.batch.context("missing packed prefill")?;
            assert_eq!(batch.items.len(), 4);
            assert!(batch.items.iter().all(|w| w.start_pos == turn * 64
                && w.tokens.len() == 64
                && w.prefill
                && !w.logits
                && w.save_state == (turn == 3)));
            s.completed(batch)?;
        }
        let (_, keys) = s.state_owners();
        assert_eq!(keys, [snapshot(3, 256), snapshot(4, 256)]);
        let tail = s.next_turn()?.batch.context("missing prefill tail")?;
        assert_eq!(tail.items.len(), 4);
        assert!(
            tail.items
                .iter()
                .all(|w| w.start_pos == 256 && w.tokens == [256] && w.logits)
        );
        // Cancellation keeps in-flight state owned until the packed device turn completes.
        s.finish(2);
        assert!(s.state_owners().0.contains(&2));
        assert_eq!(s.completed(tail)?, [2]);
        for id in [1, 3, 4] {
            s.finish(id);
        }
        s.submit(request(5, 260, 4, 4, now)).unwrap();
        let restored = s.next_turn()?;
        assert_eq!(restored.admitted[0].cached_tokens, 256);
        assert_eq!(restored.admitted[0].restore_state, Some(snapshot(4, 256)));
        let tail = restored.batch.context("missing restored tail")?;
        assert_eq!(tail.items[0].tokens, [256, 257, 258, 259]);
        Ok(())
    }

    #[test]
    fn packed_prefill_spares_the_decode_turn_and_respects_its_mixed_budget() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_paged_recurrent(8192, 4, 4096, 4096)?;
        s.set_chunks(256, 128)?;
        s.set_parallel_prefill(true);
        s.submit(request(1, 135, 4, 1, now)).unwrap();
        let first = s.next_turn()?.batch.context("missing first request")?;
        assert!(first.items[0].logits);
        s.completed(first)?;
        s.next_token(1, 201)?;
        for id in 2..=4 {
            s.submit(request(id, 650, 4, id as u8, now)).unwrap();
        }
        let turn = s.next_turn()?.batch.context("missing mixed turn")?;
        let (decode, prefill) = turn.items.split_first().context("missing decode row")?;
        assert_eq!(
            (decode.id, decode.prefill, decode.tokens.as_slice()),
            (1, false, &[201][..])
        );
        assert_eq!(prefill.iter().map(|w| w.id).collect::<Vec<_>>(), [2, 3, 4]);
        assert!(prefill.iter().all(|w| w.prefill && !w.tokens.is_empty()));
        assert_eq!(prefill.iter().map(|w| w.tokens.len()).sum::<usize>(), 128);
        Ok(())
    }

    #[test]
    fn mixed_timing_learns_all_advertised_decode_widths() -> Result<()> {
        let mut scheduler = Scheduler::new_inkling(65_536, 8, 65_536, 65_536)?;
        scheduler.set_mixed_prefill_target_ms(Some(100))?;
        let mut batch = Batch {
            epoch: 1,
            items: Vec::new(),
        };
        for id in 1..=8 {
            batch.items.push(Work {
                id,
                start_pos: 1,
                tokens: vec![42],
                pages: vec![0].into(),
                logits: true,
                prefill: false,
                save_state: false,
            });
            scheduler.observe_forward(&batch, 1000 * id);
        }
        let timing = scheduler.mixed_timing.unwrap();
        for width in 1..=8 {
            assert_eq!(timing.decode_estimate(width), 1000 * width as u64);
        }
        Ok(())
    }

    #[test]
    fn mixed_prefill_target_adapts_to_forward_time_without_blocking_either_request() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_inkling(65_536, 2, 65_536, 65_536)?;
        s.set_chunks(512, 256)?;
        s.set_mixed_prefill_target_ms(Some(200))?;
        s.submit(request(1, 32_768, 16, 1, now)).unwrap();
        let first = s.next_turn()?.batch.unwrap();
        assert_eq!(first.items[0].tokens.len(), 512);
        s.observe_forward(&first, 2_048_000);
        s.completed(first)?;

        s.submit(request(2, 192, 16, 2, now)).unwrap();
        let short = s.next_turn()?.batch.unwrap();
        assert_eq!((short.items[0].id, short.items[0].logits), (2, true));
        s.completed(short)?;

        s.next_token(2, 41)?;
        let mixed = s.next_turn()?.batch.unwrap();
        assert_eq!((mixed.items[0].id, mixed.items[1].tokens.len()), (2, 32));
        s.observe_forward(&mixed, 82_000);
        s.completed(mixed)?;

        s.next_token(2, 42)?;
        let mixed = s.next_turn()?.batch.unwrap();
        assert_eq!((mixed.items[0].id, mixed.items[1].tokens.len()), (2, 64));
        s.completed(mixed)?;

        s.next_token(2, 43)?;
        let pure = s.next_turn_except(&[1])?.batch.unwrap();
        assert_eq!(pure.items.len(), 1);
        s.observe_forward(&pure, 250_000);
        s.completed(pure)?;
        s.next_token(2, 44)?;
        let mixed = s.next_turn()?.batch.unwrap();
        assert_eq!((mixed.items[0].id, mixed.items[1].tokens.len()), (2, 32));
        s.completed(mixed)?;

        s.finish(2);
        let idle = s.next_turn()?.batch.unwrap();
        assert_eq!(
            (idle.items[0].start_pos, idle.items[0].tokens.len()),
            (640, 512)
        );
        Ok(())
    }

    #[test]
    fn sustained_short_arrivals_do_not_starve_inkling_prefill() -> Result<()> {
        let slots = 4;
        let now = Instant::now();
        let mut s = Scheduler::new_inkling(65_536, slots, 65_536, 65_536)?;
        s.submit(request(1, 32_768, 16, 1, now)).unwrap();
        let first = s.next_turn()?.batch.unwrap();
        s.completed(first)?;

        let mut next = 2;
        let mut skipped = 0;
        let mut short_completed = 0;
        let mut long_chunks = 0;
        for _ in 0..24 {
            let (queued, active, _) = s.count();
            for _ in queued + active..slots {
                s.submit(request(next, 128, 1, 2, now)).unwrap();
                next += 1;
            }
            let batch = s.next_turn()?.batch.unwrap();
            assert_eq!(batch.items.len(), 1);
            let id = batch.items[0].id;
            s.completed(batch)?;
            if id == 1 {
                long_chunks += 1;
                skipped = 0;
            } else {
                s.finish(id);
                short_completed += 1;
                skipped += 1;
                assert!(skipped <= slots, "the long prefill stopped getting turns");
            }
        }
        assert!(short_completed >= 16 && long_chunks >= 4);
        Ok(())
    }

    #[test]
    fn qwen_hybrid_accepts_a_2048_row_idle_batch() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_qwen_hybrid(8192, 2, 8192, 8192)?;
        s.set_chunks(2048, 256)?;
        s.submit(request(1, 4097, 16, 1, now)).unwrap();
        let batch = s.next_turn()?.batch.unwrap();
        assert_eq!(batch.items[0].tokens.len(), 2048);
        Ok(())
    }

    #[test]
    fn qwen4_custom_mixed_chunk_keeps_decode_live_and_saves_the_prefix() -> Result<()> {
        let mut s = Scheduler::new_qwen4(4096, 2, 2048, 2048)?;
        s.set_chunks(512, 192)?;
        let now = Instant::now();
        s.submit(request(1, 33, 16, 1, now)).unwrap();
        let start = s.next_turn()?.batch.unwrap();
        assert!(start.items[0].logits);
        s.completed(start)?;
        s.next_token(1, 20)?;
        s.submit(request(2, 1025, 16, 2, now)).unwrap();
        let mut cursor = 0;
        for rows in [192, 192, 192, 192, 192, 64, 1] {
            let batch = s.next_turn()?.batch.unwrap();
            let [decode, prefill] = batch.items.as_slice() else {
                panic!("expected mixed work");
            };
            assert_eq!((decode.id, decode.prefill, prefill.id), (1, false, 2));
            assert_eq!((prefill.start_pos, prefill.tokens.len()), (cursor, rows));
            cursor += rows;
            assert_eq!(
                prefill.snapshot_key(),
                (cursor == 1024).then_some(snapshot(2, 1024))
            );
            assert_eq!(prefill.logits, cursor == 1025);
            s.completed(batch)?;
            s.next_token(1, 20)?;
        }
        let (_, saved) = s.state_owners();
        assert!(saved.contains(&snapshot(2, 1024)));
        Ok(())
    }

    #[test]
    fn qwen4_custom_mixed_chunk_respects_the_existing_row_budget() -> Result<()> {
        let mut qwen4 = Scheduler::new_qwen4(4096, 2, 2048, 2048)?;
        for chunk in [1, 97, 192, 224, 1024] {
            qwen4.set_chunks(512, chunk)?;
        }
        for chunk in [0, 1025] {
            assert!(qwen4.set_chunks(512, chunk).is_err());
        }
        let mut other = Scheduler::new_paged_recurrent(4096, 2, 2048, 2048)?;
        assert!(other.set_chunks(512, 192).is_err());

        qwen4.set_chunks(512, 15)?;
        qwen4.set_mixed_prefill_target_ms(Some(1))?;
        let now = Instant::now();
        qwen4.submit(request(1, 33, 16, 1, now)).unwrap();
        let batch = qwen4.next_turn()?.batch.unwrap();
        qwen4.completed(batch)?;
        qwen4.next_token(1, 20)?;
        qwen4.submit(request(2, 400, 16, 2, now)).unwrap();
        let batch = qwen4.next_turn()?.batch.unwrap();
        assert_eq!(batch.items[1].tokens.len(), 15);
        Ok(())
    }

    #[test]
    fn overlapping_qwen4_prompts_share_the_checkpoint_and_keep_private_suffixes() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_qwen4(8192, 3, 4096, 4096)?;
        let first = request(1, 1025, 4, 1, now);
        let mut second = request(2, 1026, 4, 1, now);
        second.prompt = first.prompt[..1024]
            .iter()
            .copied()
            .chain([40, 41])
            .collect();
        s.submit(first).unwrap();
        s.submit(second).unwrap();
        s.submit(request(3, 257, 4, 2, now)).unwrap();

        let turn = s.next_turn()?;
        assert_eq!(
            turn.admitted.iter().map(|a| a.id).collect::<Vec<_>>(),
            [1, 3]
        );
        let unrelated = turn.batch.unwrap();
        assert_eq!(unrelated.items[0].id, 3);
        s.completed(unrelated)?;
        let tail = s.next_turn()?.batch.unwrap();
        assert_eq!(tail.items[0].id, 3);
        assert!(tail.items[0].logits);
        s.completed(tail)?;
        s.finish(3);
        for end in [512, 1024] {
            let turn = s.next_turn()?;
            assert!(turn.admitted.is_empty());
            let batch = turn.batch.unwrap();
            assert_eq!(batch.items[0].id, 1);
            assert_eq!(
                batch.items[0].snapshot_key(),
                (end == 1024).then_some(snapshot(1, end))
            );
            s.completed(batch)?;
        }
        let turn = s.next_turn()?;
        let [follower] = turn.admitted.as_slice() else {
            panic!("missing follower")
        };
        assert_eq!((follower.id, follower.cached_tokens), (2, 1024));
        assert_eq!(follower.restore_state, Some(snapshot(1, 1024)));
        assert_eq!(s.live[&1].pages[..4], s.live[&2].pages[..4]);
        assert_ne!(s.live[&1].pages[4], s.live[&2].pages[4]);
        Ok(())
    }

    #[test]
    fn waiting_qwen4_follower_can_proceed_if_its_source_cannot() -> Result<()> {
        for cancelled in [false, true] {
            let now = Instant::now();
            let mut s = Scheduler::new_qwen4(8192, 2, 4096, 4096)?;
            for id in 1..=3 {
                s.submit(request(id, 1025, 4, 1, now)).unwrap();
            }
            let first = s.next_turn()?;
            assert_eq!(first.admitted.len(), 1);
            assert_eq!(first.admitted[0].id, 1);
            let batch = first.batch.unwrap();
            if cancelled {
                s.finish(1);
            }
            s.completed(batch)?;
            let turn = s.next_turn_except(if cancelled { &[] } else { &[1] })?;
            assert_eq!(turn.admitted.len(), 1);
            assert_eq!(
                (turn.admitted[0].id, turn.admitted[0].cached_tokens),
                (2, 0)
            );
            assert_eq!(turn.batch.unwrap().items[0].id, 2);
        }
        Ok(())
    }

    #[test]
    fn divergent_qwen4_prompts_save_the_last_shared_page() -> Result<()> {
        let now = Instant::now();
        for cancel in [false, true] {
            let mut s = Scheduler::new_qwen4(8192, 2, 4096, 4096)?;
            s.configure_recurrent_prefixes(RecurrentPrefixRetention::exact(1))?;
            let first = request(1, 1537, 4, 1, now);
            let mut second = request(2, 1537, 4, 1, now);
            second.prompt = first.prompt[..768]
                .iter()
                .copied()
                .chain(10_000..10_769)
                .collect();
            s.submit(first).unwrap();
            s.submit(second).unwrap();
            let start = s.next_turn()?;
            assert_eq!(start.admitted.len(), 1);
            assert_eq!(start.admitted[0].id, 1);
            let batch = start.batch.unwrap();
            assert_eq!(batch.items[0].tokens.len(), 512);
            assert_eq!(batch.items[0].snapshot_key(), None);
            s.completed(batch)?;
            if cancel {
                s.finish(2);
            }
            let split = s.next_turn()?.batch.unwrap();
            if cancel {
                assert_eq!(split.items[0].tokens.len(), 512);
                assert_eq!(split.items[0].snapshot_key(), None);
                continue;
            }
            assert_eq!(split.items[0].tokens.len(), 256);
            assert_eq!(split.items[0].snapshot_key(), Some(snapshot(1, 768)));
            s.completed(split)?;
            let resumed = s.next_turn()?;
            assert_eq!(resumed.admitted.len(), 1);
            assert_eq!(resumed.admitted[0].cached_tokens, 768);
            assert_eq!(resumed.admitted[0].restore_state, Some(snapshot(1, 768)));
            assert_eq!(s.live[&1].pages[..3], s.live[&2].pages[..3]);
            assert_ne!(s.live[&1].pages[3], s.live[&2].pages[3]);
        }
        Ok(())
    }

    #[test]
    fn waiting_qwen4_follower_keeps_room_for_its_private_pages() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_qwen4(1280, 3, 1024, 1024)?;
        s.submit(request(1, 513, 1, 1, now)).unwrap();
        s.submit(request(2, 513, 1, 1, now)).unwrap();
        s.submit(request(3, 257, 1, 2, now)).unwrap();
        let start = s.next_turn()?;
        assert_eq!(start.admitted.len(), 1);
        assert_eq!(start.admitted[0].id, 1);
        s.completed(start.batch.unwrap())?;
        let followers = s.next_turn()?;
        assert_eq!(followers.admitted.len(), 1);
        assert_eq!(
            (
                followers.admitted[0].id,
                followers.admitted[0].cached_tokens
            ),
            (2, 512)
        );
        assert_eq!(s.kv_page_counts().live, 4);
        Ok(())
    }

    #[test]
    fn qwen_prefill_still_takes_the_first_arrival() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 8192, 2, 8192)?;
        assert!(s.set_chunks(1, 128).is_ok());
        assert!(s.set_chunks(512, 64).is_err());
        assert!(s.set_chunks(2048, 256).is_err());
        assert!(s.set_mixed_prefill_target_ms(Some(200)).is_err());
        s.submit(request(1, 4096, 16, 1, now)).unwrap();
        let first = s.next_turn()?.batch.unwrap();
        s.completed(first)?;
        let later = now + Duration::from_millis(1);
        s.submit(request(2, 192, 16, 2, later)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].id, 2);
        assert_eq!(turn.batch.unwrap().items[0].id, 1);
        Ok(())
    }

    #[test]
    fn reservation_pressure_counts_physical_pages_once() {
        let mut pool = Pool::new(3);
        let shared = pool.take();
        let exclusive = pool.take();
        pool.retain(shared, true);
        pool.retain(shared, true);
        pool.retain(shared, false);

        let KvPageCounts {
            live,
            idle_cached,
            free,
        } = pool.page_counts();
        assert_eq!((live, idle_cached, free), (2, 0, 1));
        assert!(!pool.can_reserve(2));
        pool.release(shared, false);
        assert!(!pool.can_reserve(2));

        pool.release(shared, false);
        let KvPageCounts {
            live,
            idle_cached,
            free,
        } = pool.page_counts();
        assert_eq!((live, idle_cached, free), (1, 1, 1));
        assert!(pool.can_reserve(2));
        assert!(!pool.can_reserve(3));

        pool.retain(shared, false);
        assert!(!pool.can_reserve(2));
        pool.release(shared, true);
        pool.release(shared, true);
        assert_eq!(pool.page_counts().live, 2);
        pool.release(shared, false);
        pool.release(exclusive, false);
        assert_eq!(pool.page_counts().free, 3);
        assert!(pool.can_reserve(3));
    }

    #[test]
    fn cancellation_never_frees_an_in_flight_page() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 64, 1, 64)?;
        s.submit(request(1, 31, 1, 0, now)).unwrap();
        let b = s.next_turn()?.batch.unwrap();
        s.finish(1);
        assert_eq!(s.count(), (0, 1, 2));
        assert!(s.next_turn().is_err());
        assert_eq!(s.completed(b)?, [1]);
        assert_eq!(s.count(), (0, 0, 4));
        Ok(())
    }

    #[test]
    fn reuses_complete_pages_and_separates_auth_namespaces() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 128, 2, 64)?;
        s.submit(request(1, 33, 4, 0, now)).unwrap();
        let b = s.next_turn()?.batch.unwrap();
        let old = b.items[0].pages.clone();
        s.completed(b)?;
        s.next_token(1, 5)?;
        s.submit(request(2, 33, 4, 0, now)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].cached_tokens, 32);
        let b = turn.batch.unwrap();
        assert_eq!(b.items.len(), 2);
        assert_eq!(&b.items[1].pages[..2], &old[..2]);
        assert_ne!(b.items[1].pages[2], old[2]);
        s.completed(b)?;
        s.finish(1);
        s.finish(2);
        s.submit(request(3, 33, 4, 1, now)).unwrap();
        assert_eq!(s.next_turn()?.admitted[0].cached_tokens, 0);
        Ok(())
    }

    #[test]
    fn enforces_context_slots_and_evicts_idle_pages() -> Result<()> {
        let at = Instant::now();
        let mut s = Scheduler::new(16, 64, 2, 64)?;
        assert_eq!(s.submit(request(0, 64, 1, 0, at)), Err(Reject::Context));
        s.submit(request(1, 49, 1, 0, at)).unwrap();
        s.submit(request(2, 16, 1, 1, at)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted.len(), 1);
        s.completed(turn.batch.unwrap())?;
        s.finish(1);
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].id, 2);
        assert_eq!(s.count(), (0, 1, 0));
        assert_eq!(s.prefixes[0].pages.len(), 2);
        s.completed(turn.batch.unwrap())?;
        s.finish(2);
        s.submit(request(4, 16, 2, 0, at - Duration::from_secs(60)))
            .unwrap();
        assert_eq!(s.next_turn()?.admitted[0].id, 4);
        Ok(())
    }

    #[test]
    fn reclaims_an_idle_tail_while_reusing_the_prefix_head() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 112, 2, 112)?;
        s.submit(request(1, 96, 1, 0, now)).unwrap();
        let batch = s.next_turn()?.batch.unwrap();
        let original = batch.items[0].pages.clone();
        s.completed(batch)?;
        s.finish(1);

        let mut branch = request(2, 48, 1, 0, now);
        branch.prompt = (0..16).chain(1000..1032).collect();
        s.submit(branch).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].cached_tokens, 16);
        let batch = turn.batch.unwrap();
        assert_eq!(batch.items[0].pages[0], original[0]);
        assert!(
            batch.items[0].pages[1..]
                .iter()
                .all(|page| !original[..4].contains(page))
        );
        s.completed(batch)?;
        s.finish(2);

        s.submit(request(3, 65, 1, 0, now)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].cached_tokens, 64);
        assert_eq!(&turn.batch.unwrap().items[0].pages[..4], &original[..4]);
        Ok(())
    }

    #[test]
    fn a_request_that_cannot_fit_does_not_evict_a_returning_prefix() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 128, 2, 128)?;
        s.submit(request(1, 32, 1, 0, now)).unwrap();
        let primer = s.next_turn()?.batch.unwrap();
        s.completed(primer)?;
        s.finish(1);

        s.submit(request(2, 64, 1, 1, now)).unwrap();
        let active = s.next_turn()?.batch.unwrap();
        s.completed(active)?;
        s.submit(request(3, 64, 1, 2, now)).unwrap();
        let blocked = s.next_turn()?;
        assert!(blocked.admitted.is_empty() && blocked.batch.is_none());
        s.finish(3);

        s.submit(request(4, 33, 1, 0, now)).unwrap();
        let returning = s.next_turn()?;
        assert_eq!(returning.admitted[0].cached_tokens, 32);
        Ok(())
    }

    #[test]
    fn inkling_admits_a_fitting_request_behind_a_blocked_head() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_inkling(2048, 2, 2048, 2048)?;
        s.submit(request(1, 1280, 1, 1, now)).unwrap();
        let first = s.next_turn()?.batch.unwrap();
        s.completed(first)?;

        s.submit(request(2, 768, 1, 2, now)).unwrap();
        s.submit(request(3, 192, 1, 3, now)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted.iter().map(|a| a.id).collect::<Vec<_>>(), [3]);
        assert_eq!(s.count(), (1, 2, 1));
        assert_eq!(s.kv_page_counts().live, 7);
        s.completed(turn.batch.unwrap())?;
        s.finish(3);
        s.finish(1);
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].id, 2);
        Ok(())
    }

    #[test]
    fn inkling_backfill_is_bounded_until_the_older_request_fits() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_inkling(2048, 2, 2048, 2048)?;
        s.submit(request(1, 1280, 1, 1, now)).unwrap();
        let first = s.next_turn()?.batch.unwrap();
        s.completed(first)?;
        s.submit(request(2, 768, 1, 2, now)).unwrap();
        for id in 3..=6 {
            s.submit(request(id, 192, 1, 3, now)).unwrap();
            let turn = s.next_turn()?;
            assert_eq!(turn.admitted[0].id, id);
            s.completed(turn.batch.unwrap())?;
            s.finish(id);
        }
        s.submit(request(7, 192, 1, 3, now)).unwrap();
        let turn = s.next_turn()?;
        assert!(turn.admitted.is_empty());
        s.completed(turn.batch.unwrap())?;
        s.finish(1);
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].id, 2);
        Ok(())
    }

    #[test]
    fn inkling_backfill_counts_live_shared_prefix_pages_once() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new_inkling(2048, 2, 2048, 2048)?;
        s.submit(request(1, 513, 1, 1, now)).unwrap();
        for _ in 0..2 {
            let batch = s.next_turn()?.batch.unwrap();
            s.completed(batch)?;
        }
        s.finish(1);

        s.submit(request(2, 1280, 1, 1, now)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].cached_tokens, 512);
        s.completed(turn.batch.unwrap())?;
        s.submit(request(3, 768, 1, 2, now)).unwrap();
        s.submit(request(4, 513, 1, 1, now)).unwrap();
        let turn = s.next_turn()?;
        assert_eq!(turn.admitted[0].id, 4);
        assert_eq!(turn.admitted[0].cached_tokens, 512);
        assert_eq!(turn.admitted[0].restore_state, Some(snapshot(1, 512)));
        assert_eq!(s.kv_page_counts().live, 7);
        Ok(())
    }

    #[test]
    fn qwen_admission_remains_fifo_with_a_blocked_head() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 128, 2, 128)?;
        s.submit(request(1, 95, 1, 1, now)).unwrap();
        let first = s.next_turn()?.batch.unwrap();
        s.completed(first)?;
        s.submit(request(2, 63, 1, 2, now)).unwrap();
        s.submit(request(3, 8, 1, 3, now)).unwrap();
        assert!(s.next_turn()?.admitted.is_empty());
        assert_eq!(s.count(), (2, 1, 2));
        Ok(())
    }
}
