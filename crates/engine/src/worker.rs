use crate::{
    protocol::{
        InklingDelta, InklingStream, Options, QwenThinking, StopFilter, ToolStream,
        recover_model_tools,
    },
    sampling::{Sampler, compact_cutoff},
    verification,
};
use ampweave_core::{
    ampweave::vision::{ImageInput, ImageRejection},
    chat::{ChatTokenizer, TextDecoder, ToolCall},
    model::LoadCancel,
    scheduler::{
        Batch, CompactDraft, CompactDraftLane, DraftLane, DraftPick, DraftVerification,
        GenerationRow, KvPageCounts, Pending, PromptTokens, Reject, RequestId, SampledDraft,
        Scheduler, ScoreRow, SnapshotKey,
    },
};
use anyhow::{Context, Result, ensure};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    future::{Future, poll_fn},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{
            AtomicBool, AtomicU8, AtomicU64,
            Ordering::{AcqRel, Acquire, Relaxed, Release},
        },
    },
    task::{Context as TaskContext, Poll, ready},
    time::Instant,
};
use tokio::sync::{mpsc, oneshot};

type DecodePrefixCapture<B> = fn(&mut B, SnapshotKey) -> Result<()>;
type SampledScore<B> =
    fn(&mut B, &Batch, &[usize], SampledDraft<'_>) -> Result<Vec<(RequestId, GenerationRow)>>;

pub trait Forward {
    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>>;

    fn prepare_prefill(&mut self, _batch: &Batch, _scheduler: &Scheduler) {}

    /// Queue optional host work before the request's first prefill chunk.
    fn prepare_prompt(&mut self, _id: RequestId, _prompt: &PromptTokens) {}

    fn prepare_draft(&mut self, _batch: &Batch, _scheduler: &Scheduler, _limits: &[usize]) {}

    fn take_prompt_lookup_proposals(&mut self) -> u64 {
        0
    }

    fn take_generated_lookup_proposals(&mut self) -> u64 {
        0
    }

    fn schedule(
        &mut self,
        _live: &[RequestId],
        _restore: &[(RequestId, SnapshotKey)],
        _retained: &[SnapshotKey],
    ) -> Result<()> {
        Ok(())
    }

    fn prepare_images(&mut self, _id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        if !images.is_empty() {
            return Err(ImageRejection::Unsupported.into());
        }
        Ok(())
    }

    fn uses_image_positions(&self) -> bool {
        false
    }

    /// Save the state at the most recent committed decode cursor.
    fn decode_prefix_capture(&self) -> Option<DecodePrefixCapture<Self>>
    where
        Self: Sized,
    {
        None
    }

    fn score(&mut self, batch: &Batch, _greedy_only: bool) -> Result<Vec<(RequestId, ScoreRow)>> {
        Ok(self
            .forward(batch)?
            .into_iter()
            .map(|(id, logits)| (id, ScoreRow::Logits(logits)))
            .collect())
    }

    fn draft_depth(&self) -> usize {
        0
    }

    /// Draft eligible decode rows alongside prefill and sampled rows.
    fn mixed_draft(&self) -> bool {
        false
    }

    /// Give a decode-only verifier turns between long prefill chunks.
    fn interleave_draft(&self) -> bool {
        false
    }

    /// An optional sampler callback for target rows and rows verifying proposals.
    fn sampled_score(&self) -> Option<SampledScore<Self>>
    where
        Self: Sized,
    {
        None
    }

    fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy_only: bool,
        _limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        Ok(self
            .score(batch, greedy_only)?
            .into_iter()
            .map(|(id, row)| (id, GenerationRow::Single(row)))
            .collect())
    }

    fn used_wide_prefill(&self) -> bool {
        false
    }

    fn used_resident_prefill(&self) -> bool {
        false
    }
}

#[cfg(feature = "native")]
impl Forward for ampweave_cuda::native::inkling::InklingRunner {
    fn draft_depth(&self) -> usize {
        self.draft_depth()
    }

    fn prepare_prompt(&mut self, id: RequestId, prompt: &PromptTokens) {
        self.prepare_prompt(id, prompt);
    }

    fn prepare_draft(&mut self, batch: &Batch, scheduler: &Scheduler, limits: &[usize]) {
        self.prepare_draft(batch, scheduler, limits);
    }

    fn take_prompt_lookup_proposals(&mut self) -> u64 {
        self.take_prompt_lookup_proposals()
    }

    fn sampled_score(&self) -> Option<SampledScore<Self>> {
        (self.draft_depth() != 0).then_some(|model, batch, limits, sampling| {
            model.score_lookup(batch, false, limits, Some(sampling))
        })
    }

    fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.score_lookup(batch, greedy, limits, None)
    }

    fn decode_prefix_capture(&self) -> Option<DecodePrefixCapture<Self>> {
        Some(Self::snapshot)
    }

    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        let result = self.forward(batch)?;
        for item in &batch.items {
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
        }
        Ok(result)
    }

    fn score(&mut self, batch: &Batch, greedy_only: bool) -> Result<Vec<(RequestId, ScoreRow)>> {
        let results = self.score(batch, greedy_only)?;
        for item in &batch.items {
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
        }
        Ok(results)
    }

    fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.schedule(live, restore, retained)
    }

    fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        self.prepare_images(id, images)
    }
}

#[cfg(feature = "native")]
impl Forward for ampweave_cuda::runner::Eager {
    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.forward(batch)
    }

    fn score(&mut self, batch: &Batch, greedy_only: bool) -> Result<Vec<(RequestId, ScoreRow)>> {
        self.score(batch, greedy_only)
    }

    fn used_wide_prefill(&self) -> bool {
        self.used_wide_prefill()
    }

    fn used_resident_prefill(&self) -> bool {
        self.used_resident_prefill()
    }
}

#[cfg(feature = "native")]
impl Forward for ampweave_cuda::native::qwen_hybrid::Runner {
    fn decode_prefix_capture(&self) -> Option<DecodePrefixCapture<Self>> {
        Some(Self::snapshot)
    }

    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        let result = self.forward(batch)?;
        for item in &batch.items {
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
        }
        Ok(result)
    }

    fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.schedule(live, restore, retained)
    }

    fn draft_depth(&self) -> usize {
        self.draft_depth()
    }

    fn mixed_draft(&self) -> bool {
        self.mixed_draft()
    }

    fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        self.prepare_images(id, images)
    }

    fn uses_image_positions(&self) -> bool {
        self.uses_image_positions()
    }

    fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy_only: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        let result = self.score_draft_mixed(batch, greedy_only, limits)?;
        for item in &batch.items {
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
        }
        Ok(result)
    }
}

#[cfg(feature = "native")]
impl Forward for ampweave_cuda::native::mimo::serving::Serving {
    fn decode_prefix_capture(&self) -> Option<DecodePrefixCapture<Self>> {
        Some(Self::snapshot)
    }

    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.forward(batch)
    }

    fn draft_depth(&self) -> usize {
        self.draft_depth()
    }

    fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        ampweave_cuda::native::mimo::serving::Serving::prepare_images(self, id, images)
    }

    fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy_only: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate(batch, greedy_only, limits)
    }

    fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.schedule(live, restore, retained)
    }
}

#[cfg(feature = "native")]
impl Forward for ampweave_cuda::native::flash_next::serving::Serving {
    fn prepare_prompt(&mut self, id: RequestId, prompt: &PromptTokens) {
        self.prepare_prompt(id, prompt);
    }

    fn prepare_prefill(&mut self, batch: &Batch, scheduler: &Scheduler) {
        self.prepare_prefill(batch, scheduler);
    }

    fn prepare_draft(&mut self, batch: &Batch, scheduler: &Scheduler, limits: &[usize]) {
        self.prepare_draft(batch, scheduler, limits);
    }

    fn take_prompt_lookup_proposals(&mut self) -> u64 {
        self.take_prompt_lookup_proposals()
    }

    fn take_generated_lookup_proposals(&mut self) -> u64 {
        self.take_generated_lookup_proposals()
    }

    fn decode_prefix_capture(&self) -> Option<DecodePrefixCapture<Self>> {
        Some(Self::snapshot)
    }

    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.forward(batch)
    }

    fn draft_depth(&self) -> usize {
        self.draft_depth()
    }

    fn mixed_draft(&self) -> bool {
        self.mixed_draft()
    }

    fn sampled_score(&self) -> Option<SampledScore<Self>> {
        self.supports_sampled_scoring()
            .then_some(|model, batch, limits, sampling| {
                model.generate_with_sampling(batch, false, limits, Some(sampling))
            })
    }

    fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        self.prepare_images(id, images)
    }

    fn uses_image_positions(&self) -> bool {
        self.uses_image_positions()
    }

    fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy_only: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate(batch, greedy_only, limits)
    }

    fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.schedule(live, restore, retained)
    }
}

#[cfg(feature = "native")]
impl Forward for ampweave_cuda::native::hy4::serving::Serving {
    fn sampled_score(&self) -> Option<SampledScore<Self>> {
        (self.draft_depth() != 0).then_some(|model, batch, limits, sampling| {
            model.generate_sampled(batch, limits, sampling)
        })
    }

    fn decode_prefix_capture(&self) -> Option<DecodePrefixCapture<Self>> {
        Some(Self::snapshot)
    }

    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.forward(batch)
    }

    fn draft_depth(&self) -> usize {
        self.draft_depth()
    }

    fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate(batch, greedy, limits)
    }

    fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.schedule(live, restore, retained)
    }
}

#[cfg(feature = "native")]
impl Forward for ampweave_cuda::native::deepseek::serving::Serving {
    fn interleave_draft(&self) -> bool {
        self.draft_depth() > 0
    }

    fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        self.prepare_images(id, images)
    }

    fn uses_image_positions(&self) -> bool {
        // Engram lookback must also mask image rows in a restored prefix.
        true
    }

    fn prepare_prompt(&mut self, id: RequestId, prompt: &PromptTokens) {
        self.prepare_prompt(id, prompt);
    }

    fn prepare_draft(&mut self, batch: &Batch, scheduler: &Scheduler, limits: &[usize]) {
        self.prepare_draft(batch, scheduler, limits);
    }

    fn take_prompt_lookup_proposals(&mut self) -> u64 {
        self.take_prompt_lookup_proposals()
    }

    fn take_generated_lookup_proposals(&mut self) -> u64 {
        self.take_generated_lookup_proposals()
    }

    fn sampled_score(&self) -> Option<SampledScore<Self>> {
        self.supports_sampled_scoring()
            .then_some(|model, batch, limits, sampling| {
                model.generate_with_sampling(batch, false, limits, Some(sampling))
            })
    }

    fn decode_prefix_capture(&self) -> Option<DecodePrefixCapture<Self>> {
        Some(Self::snapshot)
    }

    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.forward(batch)
    }

    fn draft_depth(&self) -> usize {
        self.draft_depth()
    }

    fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy_only: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate(batch, greedy_only, limits)
    }

    fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.schedule(live, restore, retained)
    }
}

#[cfg(feature = "native")]
impl Forward for ampweave_cuda::native::glm5::runner::Runner {
    fn sampled_score(&self) -> Option<SampledScore<Self>> {
        (self.draft_depth() != 0).then_some(Self::score_sampled)
    }

    fn decode_prefix_capture(&self) -> Option<DecodePrefixCapture<Self>> {
        Some(Self::snapshot)
    }

    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.forward(batch)
    }

    fn draft_depth(&self) -> usize {
        self.draft_depth()
    }

    fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        self.prepare_images(id, images)
    }

    fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy_only: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.score_draft(batch, greedy_only, limits)
    }

    fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.schedule(live, restore, retained)
    }
}

#[cfg(feature = "native")]
impl Forward for ampweave_cuda::native::mistral5::Runner {
    fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        self.prepare_images(id, images)
    }

    fn sampled_score(&self) -> Option<SampledScore<Self>> {
        (self.draft_depth() != 0).then_some(Self::score_sampled)
    }

    fn draft_depth(&self) -> usize {
        self.draft_depth()
    }

    fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy_only: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.score_with_draft(batch, greedy_only, limits)
    }

    fn score(&mut self, batch: &Batch, greedy_only: bool) -> Result<Vec<(RequestId, ScoreRow)>> {
        self.score(batch, greedy_only)
    }

    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.forward(batch)
    }

    fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.schedule(live, restore, retained)
    }
}

pub enum Command {
    Submit(Box<Submission>),
    OutputReady,
    Shutdown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    Scheduler(Reject),
    Image(ImageRejection),
}

pub type AdmissionReply = std::result::Result<(), AdmissionError>;

#[derive(Clone, Copy)]
pub(crate) enum LengthLimit {
    Client,
    Context,
    Pool,
}

/// Choices share host buffers and one reservation until the decoder consumes
/// them. Dropped or rejected submissions release their charge automatically.
#[derive(Clone, Default)]
pub struct QueuedImages(Option<Arc<ImagePayload>>);

struct ImagePayload {
    images: Vec<ImageInput>,
    _reservation: Option<tokio::sync::OwnedSemaphorePermit>,
}

impl QueuedImages {
    pub fn new(
        images: Vec<ImageInput>,
        reservation: Option<tokio::sync::OwnedSemaphorePermit>,
    ) -> Self {
        Self((!images.is_empty()).then(|| {
            Arc::new(ImagePayload {
                images,
                _reservation: reservation,
            })
        }))
    }

    fn take(&mut self) -> Vec<ImageInput> {
        let Some(batch) = self.0.take() else {
            return Vec::new();
        };
        match Arc::try_unwrap(batch) {
            Ok(payload) => payload.images,
            Err(batch) => batch.images.clone(),
        }
    }
}

pub struct Submission {
    pub pending: Pending,
    pub elastic_output: bool,
    pub(crate) length_limit: LengthLimit,
    pub queued_at: Instant,
    pub options: Arc<Options>,
    pub(crate) stop: StopFilter,
    pub(crate) choice: u32,
    pub(crate) prefilled: Option<oneshot::Sender<()>>,
    pub admitted: oneshot::Sender<AdmissionReply>,
    pub output: Output,
    pub images: QueuedImages,
}

pub enum Frame {
    Text(String),
    Reasoning(String),
    Done(Done),
    Failure,
}

struct OutputWake {
    armed: AtomicBool,
    commands: mpsc::WeakSender<Command>,
}

impl OutputWake {
    fn notify(&self) {
        if self.armed.swap(false, AcqRel) {
            self.wake_owner();
        }
    }

    fn wake_owner(&self) {
        if let Some(commands) = self.commands.upgrade() {
            // If the command queue is full, its existing commands will wake the owner.
            let _ = commands.try_send(Command::OutputReady);
        }
    }
}

pub struct Output {
    tx: mpsc::Sender<Frame>,
    terminal: oneshot::Sender<VecDeque<Frame>>,
    wake: Arc<OutputWake>,
    pending: VecDeque<Frame>,
}

pub(crate) struct OutputReader {
    rx: mpsc::Receiver<Frame>,
    terminal: Option<oneshot::Receiver<VecDeque<Frame>>>,
    tail: VecDeque<Frame>,
    wake: Arc<OutputWake>,
}

pub(crate) fn output_channel(
    commands: &mpsc::Sender<Command>,
    capacity: usize,
) -> (Output, OutputReader) {
    let (tx, rx) = mpsc::channel(capacity);
    let (terminal, handoff) = oneshot::channel();
    let wake = Arc::new(OutputWake {
        armed: AtomicBool::new(false),
        commands: commands.downgrade(),
    });
    (
        Output {
            tx,
            terminal,
            wake: wake.clone(),
            pending: VecDeque::new(),
        },
        OutputReader {
            rx,
            terminal: Some(handoff),
            tail: VecDeque::new(),
            wake,
        },
    )
}

enum Delivery {
    Ready,
    Paused,
    Closed,
}

impl Output {
    pub(crate) fn send(&mut self, frame: Frame) -> bool {
        if !self.pending.is_empty() {
            self.pending.push_back(frame);
            return !self.tx.is_closed();
        }
        match self.tx.try_send(frame) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(frame)) => {
                self.pending.push_back(frame);
                true
            }
            Err(mpsc::error::TrySendError::Closed(_)) => false,
        }
    }

    fn flush(&mut self) -> Delivery {
        if self.tx.is_closed() {
            return Delivery::Closed;
        }
        if self.pending.is_empty() {
            return Delivery::Ready;
        }
        while let Some(frame) = self.pending.pop_front() {
            // Arm before trying the send so a concurrent read cannot lose the wakeup.
            self.wake.armed.store(true, Release);
            match self.tx.try_send(frame) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(frame)) => {
                    self.pending.push_front(frame);
                    return Delivery::Paused;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => return Delivery::Closed,
            }
        }
        self.wake.armed.store(false, Release);
        Delivery::Ready
    }

    fn finish(self) -> bool {
        // Only the overflow from the last generation step remains here.
        // Transfer it to the reader so network delivery cannot retain KV pages.
        self.pending.is_empty() || self.terminal.send(self.pending).is_ok()
    }
}

impl OutputReader {
    pub(crate) async fn recv(&mut self) -> Option<Frame> {
        poll_fn(|cx| self.poll_recv(cx)).await
    }

    pub(crate) fn poll_recv(&mut self, cx: &mut TaskContext<'_>) -> Poll<Option<Frame>> {
        if let Some(frame) = self.tail.pop_front() {
            return Poll::Ready(Some(frame));
        }
        if let Some(frame) = ready!(self.rx.poll_recv(cx)) {
            self.wake.notify();
            return Poll::Ready(Some(frame));
        }
        if let Some(terminal) = &mut self.terminal {
            self.tail = ready!(Pin::new(terminal).poll(cx)).unwrap_or_default();
            self.terminal = None;
        }
        Poll::Ready(self.tail.pop_front())
    }
}

impl Drop for OutputReader {
    fn drop(&mut self) {
        let owner_has_output = !self.rx.is_closed();
        self.rx.close();
        if owner_has_output {
            // A queued request can disappear while every active stream is paused.
            self.wake.wake_owner();
        }
    }
}

impl From<InklingDelta> for Frame {
    fn from(delta: InklingDelta) -> Self {
        match delta {
            InklingDelta::Text(text) => Self::Text(text),
            InklingDelta::Reasoning(text) => Self::Reasoning(text),
        }
    }
}

pub struct Done {
    pub reason: &'static str,
    pub tools: Vec<ToolCall>,
    pub prompt: usize,
    pub completion: u32,
    pub cached: usize,
    pub times: Times,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Times {
    pub queue_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_prefill_wait_ms: Option<f64>,
    pub prefill_wait_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

#[derive(Default)]
pub(crate) struct ForwardMetrics {
    pub(crate) batches: AtomicU64,
    pub(crate) us: AtomicU64,
}

#[derive(Default)]
pub struct Metrics {
    phase: AtomicU8,
    startup: Mutex<StartupProgress>,
    transport_links: Mutex<ampweave_core::transport::Links>,
    load_cancel: LoadCancel,
    slots: AtomicU8,
    context: AtomicU64,
    pub requests: AtomicU64,
    pub completed: AtomicU64,
    pub failed: AtomicU64,
    pub queued: AtomicU64,
    pub active: AtomicU64,
    pub tokenization_us: AtomicU64,
    pub(crate) tokenization_cache_hits: AtomicU64,
    pub(crate) tokenization_prefix_tokens: AtomicU64,
    pub queue_us: AtomicU64,
    pub prefill_wait_us: AtomicU64,
    pub prefill_us: AtomicU64,
    pub decode_us: AtomicU64,
    pub delivery_events: AtomicU64,
    pub delivery_wait_us: AtomicU64,
    pub cached: AtomicU64,
    pub computed: AtomicU64,
    pub generated: AtomicU64,
    pub encoded_images: AtomicU64,
    pub(crate) cpu_vision_images: AtomicU64,
    pub(crate) cpu_vision_us: AtomicU64,
    pub(crate) cpu_vision_failures: AtomicU64,
    pub draft_proposal_budget: AtomicU64,
    pub draft_proposed: AtomicU64,
    pub prompt_lookup_proposed: AtomicU64,
    pub generated_lookup_proposed: AtomicU64,
    pub draft_accepted: AtomicU64,
    pub draft_rounds: AtomicU64,
    length_stops: [AtomicU64; 3],
    draft_depth: AtomicU64,
    kv_pages: AtomicU64,
    pub(crate) wide_prefill_batches: AtomicU64,
    pub(crate) resident_prefill_batches: AtomicU64,
    pub(crate) forward: [[ForwardMetrics; 9]; 2],
}

#[repr(u8)]
enum Phase {
    Starting,
    Serving,
    Stopped,
}

#[derive(Clone, Copy)]
pub enum StartupStage {
    Preparing,
    Weights,
    Runtime,
    Warmup,
}

impl StartupStage {
    fn label(self) -> &'static str {
        match self {
            Self::Preparing => "preparing",
            Self::Weights => "loading_weights",
            Self::Runtime => "setting_up_runtime",
            Self::Warmup => "warmup",
        }
    }
}

#[derive(Clone, Copy, Serialize)]
pub(crate) struct StartupLayers {
    pub staged: usize,
    pub expected: usize,
}

struct StartupProgress {
    stage: StartupStage,
    layers: Option<StartupLayers>,
    updated: Instant,
}

impl Default for StartupProgress {
    fn default() -> Self {
        Self {
            stage: StartupStage::Preparing,
            layers: None,
            updated: Instant::now(),
        }
    }
}

#[derive(Serialize)]
pub(crate) struct StartupSnapshot {
    pub stage: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers: Option<StartupLayers>,
    pub seconds_since_progress: u64,
}

pub(crate) enum Lifecycle {
    Starting(StartupSnapshot),
    Serving,
    Stopped,
}

struct Serving<'a>(&'a Metrics);

impl Drop for Serving<'_> {
    fn drop(&mut self) {
        self.0.stop_serving();
    }
}

#[cfg(test)]
#[test]
fn startup_cannot_publish_readiness_after_stop() {
    let metrics = Metrics::default();
    let cancel = metrics.load_cancel();
    metrics.stop_serving();
    assert!(metrics.begin_serving().is_none());
    assert!(!metrics.ready());
    metrics.report_startup(StartupStage::Warmup, None);
    assert!(matches!(metrics.lifecycle(), Lifecycle::Stopped));
    assert!(cancel.check().is_ok());
    metrics.request_shutdown();
    assert!(cancel.check().is_err());
}

impl Metrics {
    pub fn set_transport_links(&self, links: &ampweave_core::transport::Links) {
        *self.transport_links.lock().expect("transport metrics lock") = links.clone();
    }

    pub(crate) fn transport_links(&self) -> ampweave_core::transport::Links {
        self.transport_links
            .lock()
            .expect("transport metrics lock")
            .clone()
    }

    pub(crate) fn length_stops(&self) -> [(&'static str, u64); 3] {
        [
            ("client_budget", LengthLimit::Client),
            ("context_window", LengthLimit::Context),
            ("kv_pool", LengthLimit::Pool),
        ]
        .map(|(name, cause)| (name, self.length_stops[cause as usize].load(Relaxed)))
    }

    pub(crate) fn ready(&self) -> bool {
        self.phase.load(Acquire) == Phase::Serving as u8
    }

    /// Update the phase and, when available, the staged and planned layer counts.
    pub fn report_startup(&self, stage: StartupStage, layers: Option<(usize, usize)>) {
        if self.phase.load(Acquire) != Phase::Starting as u8 {
            return;
        }
        let mut state = self.startup.lock().unwrap();
        state.stage = stage;
        if let Some((staged, expected)) = layers {
            state.layers = Some(StartupLayers { staged, expected });
        }
        state.updated = Instant::now();
    }

    pub(crate) fn lifecycle(&self) -> Lifecycle {
        let phase = self.phase.load(Acquire);
        if phase == Phase::Serving as u8 {
            return Lifecycle::Serving;
        }
        if phase == Phase::Stopped as u8 {
            return Lifecycle::Stopped;
        }
        let state = self.startup.lock().unwrap();
        Lifecycle::Starting(StartupSnapshot {
            stage: state.stage.label(),
            layers: state.layers,
            seconds_since_progress: state.updated.elapsed().as_secs(),
        })
    }

    pub(crate) fn slots(&self) -> usize {
        usize::from(self.slots.load(Relaxed)).max(1)
    }

    pub(crate) fn context_limit(&self, configured: usize) -> usize {
        match self.context.load(Relaxed) as usize {
            0 => configured,
            context => context.min(configured),
        }
    }

    pub(crate) fn draft_depth(&self) -> usize {
        self.draft_depth.load(Acquire) as usize
    }

    pub fn stop_serving(&self) {
        self.phase.store(Phase::Stopped as u8, Release);
    }

    pub fn load_cancel(&self) -> LoadCancel {
        self.load_cancel.clone()
    }

    pub fn request_shutdown(&self) {
        self.stop_serving();
        self.load_cancel.cancel();
    }

    fn begin_serving(&self) -> Option<Serving<'_>> {
        self.phase
            .compare_exchange(Phase::Starting as u8, Phase::Serving as u8, AcqRel, Acquire)
            .ok()
            .map(|_| Serving(self))
    }

    fn record_kv_pages(&self, pages: KvPageCounts, page_size: usize) {
        // Counts and geometry are read from the same snapshot.
        let word = (pages.live as u64)
            | ((pages.idle_cached as u64) << 16)
            | ((pages.free as u64) << 32)
            | ((page_size as u64) << 48);
        self.kv_pages.store(word, Relaxed);
    }

    pub(crate) fn kv_pages(&self) -> (u64, [(&'static str, u64); 3]) {
        let word = self.kv_pages.load(Relaxed);
        (
            word >> 48,
            [
                ("live", word & 0xffff),
                ("idle_cached", (word >> 16) & 0xffff),
                ("free", (word >> 32) & 0xffff),
            ],
        )
    }

    fn record_forward(&self, batch: &Batch, us: u64) {
        let mut width = 0;
        let mut prompt_tokens = 0;
        for item in &batch.items {
            if item.prefill {
                prompt_tokens += item.tokens.len() as u64;
            } else {
                width += 1;
            }
        }
        if prompt_tokens != 0 {
            self.computed.fetch_add(prompt_tokens, Relaxed);
        }
        let prefill = width != batch.items.len();
        if let Some(metric) = self.forward[usize::from(prefill)].get(width) {
            metric.batches.fetch_add(1, Relaxed);
            metric.us.fetch_add(us, Relaxed);
        }
    }
}

enum ToolOutput {
    Buffered(String),
    Streaming(ToolStream),
    Inkling(InklingStream),
}

struct Running<'a> {
    admitted: Option<oneshot::Sender<AdmissionReply>>,
    output: Output,
    seen: Instant,
    prefill_ready_at: Option<Instant>,
    prompt: usize,
    cached: usize,
    decoder: TextDecoder<'a>,
    rng: ChaCha8Rng,
    stop: StopFilter,
    thinking: Option<QwenThinking>,
    tool_output: Option<ToolOutput>,
    images: QueuedImages,
    options: Arc<Options>,
    prefilled: Option<oneshot::Sender<()>>,
    length_limit: LengthLimit,
    generated: u32,
    timing: Times,
}

impl<'a> Running<'a> {
    fn sample(&mut self, sampler: &mut Sampler, scores: &[f32]) -> Option<u32> {
        sampler
            .sample_with_top_k(
                scores,
                self.options.temperature,
                self.options.top_p,
                self.options.top_k,
                &mut self.rng,
            )
            .ok()
    }

    fn new(chat: &'a ChatTokenizer, req: Submission) -> (Pending, Self) {
        let options = req.options;
        let mut rng =
            ChaCha8Rng::seed_from_u64(options.seed.map_or_else(rand::random, |n| n as u64));
        if req.choice != 0 {
            rng.set_stream(u64::from(req.choice));
        }
        let (stop, tool_output) = if chat.is_inkling() {
            let direct_text = options.tools.is_empty()
                && req.images.0.is_none()
                && chat
                    .id("<|message_model|>")
                    .zip(chat.id("<|content_text|>"))
                    .is_some_and(|(model, text)| req.pending.prompt.ends_with(&[model, text]));
            (
                StopFilter::default(),
                Some(ToolOutput::Inkling(InklingStream::new(
                    req.stop,
                    direct_text,
                ))),
            )
        } else {
            (
                req.stop,
                (!options.tools.is_empty()).then(|| {
                    if options.stream {
                        ToolOutput::Streaming(ToolStream::new(options.tool_dialect))
                    } else {
                        ToolOutput::Buffered(String::new())
                    }
                }),
            )
        };
        let state = Self {
            admitted: Some(req.admitted),
            output: req.output,
            seen: req.queued_at,
            prefill_ready_at: None,
            prompt: req.pending.prompt.len(),
            cached: 0,
            decoder: chat.decoder(),
            rng,
            stop,
            thinking: if options.qwen_effort.is_some() {
                Some(QwenThinking::new(options.tool_dialect))
            } else if chat.is_mistral5()
                && options.tool_dialect == crate::protocol::ToolDialect::Mistral5
            {
                Some(QwenThinking::detect_mistral())
            } else {
                None
            },
            tool_output,
            images: req.images,
            options,
            prefilled: req.prefilled,
            length_limit: req.length_limit,
            generated: 0,
            timing: Times::default(),
        };
        (req.pending, state)
    }

    fn send_text(&mut self, text: String) -> bool {
        if text.is_empty() {
            return true;
        }
        let visible = match &mut self.tool_output {
            Some(ToolOutput::Buffered(buf)) => {
                buf.push_str(&text);
                return true;
            }
            Some(ToolOutput::Streaming(stream)) => stream.push(&text),
            Some(ToolOutput::Inkling(_)) => unreachable!("route decoded Inkling pieces first"),
            None => text,
        };
        visible.is_empty() || self.output.send(Frame::Text(visible))
    }

    fn send_decoded(&mut self, piece: &str) -> (bool, bool) {
        if let Some(ToolOutput::Inkling(stream)) = &mut self.tool_output {
            let sent = stream.push(piece, |delta| self.output.send(delta.into()));
            return (stream.stopped(), !sent);
        }
        if let Some(thinking) = &mut self.thinking {
            let (reasoning, visible) = thinking.push(piece);
            if !reasoning.is_empty() && !self.output.send(Frame::Reasoning(reasoning)) {
                return (false, true);
            }
            if let Some(visible) = visible {
                self.thinking = None;
                let (text, stopped) = self.stop.push(&visible);
                return (stopped, !self.send_text(text));
            }
            return (false, false);
        }
        let (text, stopped) = self.stop.push(piece);
        (stopped, !self.send_text(text))
    }

    fn emit_token(&mut self, token: u32, eos: &[u32]) -> Result<(bool, bool)> {
        self.generated += 1;
        let end = eos.contains(&token);
        let disconnected = self.output.tx.is_closed();
        if !end
            && !disconnected
            && let Some(piece) = self.decoder.step(token)?
        {
            let result = self.send_decoded(&piece);
            if result.0 {
                // The stop cuts off everything after it, including held bytes.
                let _ = self.decoder.finish();
            }
            return Ok(result);
        }
        Ok((end, disconnected))
    }

    fn done(
        &mut self,
        id: RequestId,
        limit: Option<LengthLimit>,
        metrics: &Metrics,
    ) -> Result<bool> {
        let mut reason = if limit.is_some() { "length" } else { "stop" };
        if let Some(tail) = self.decoder.finish() {
            let (stopped, disconnected) = self.send_decoded(tail);
            if disconnected {
                return Ok(false);
            }
            if stopped {
                reason = "stop";
            }
        }
        if let Some(thinking) = self.thinking.take() {
            let tail = thinking.finish();
            if !tail.is_empty() && !self.output.send(Frame::Reasoning(tail)) {
                return Ok(false);
            }
        }
        let rest = self.stop.finish();
        if !self.send_text(rest) {
            return Ok(false);
        }
        let mut tools = vec![];
        if let Some(output) = self.tool_output.take() {
            let (visible, calls) = match output {
                ToolOutput::Buffered(text) => {
                    recover_model_tools(&text, &self.options.tools, id, self.options.tool_dialect)
                }
                ToolOutput::Streaming(stream) => {
                    stream.finish(&self.options.tools, id, self.options.tool_dialect)?
                }
                ToolOutput::Inkling(stream) => {
                    let (tail, calls, stopped) =
                        stream.finish(&self.options.tools, id, reason == "length")?;
                    for delta in tail {
                        if !self.output.send(delta.into()) {
                            return Ok(false);
                        }
                    }
                    if stopped {
                        reason = "stop";
                    }
                    (String::new(), calls)
                }
            };
            if !self.send_text(visible) {
                return Ok(false);
            }
            if !calls.is_empty() {
                reason = "tool_calls";
                tools = calls;
                if !self.options.parallel_tool_calls {
                    tools.truncate(1);
                }
            }
        }
        if reason == "length"
            && let Some(cause) = limit
        {
            metrics.length_stops[cause as usize].fetch_add(1, Relaxed);
        }
        Ok(self.output.send(Frame::Done(Done {
            reason,
            tools,
            prompt: self.prompt,
            completion: self.generated,
            cached: self.cached,
            times: std::mem::take(&mut self.timing),
        })))
    }
}

fn accept<'a>(
    command: Command,
    chat: &'a ChatTokenizer,
    sched: &mut Scheduler,
    requests: &mut BTreeMap<RequestId, Running<'a>>,
    draining: &mut bool,
) {
    match command {
        Command::Submit(req) => {
            let elastic_output = req.elastic_output;
            let (pending, mut state) = Running::new(chat, *req);
            let id = pending.id;
            let result = if elastic_output {
                sched.submit_elastic(pending)
            } else {
                sched.submit(pending)
            };
            match result {
                Ok(()) => {
                    requests.insert(id, state);
                }
                Err(e) => {
                    let _ = state
                        .admitted
                        .take()
                        .unwrap()
                        .send(Err(AdmissionError::Scheduler(e)));
                }
            }
        }
        Command::OutputReady => {}
        Command::Shutdown => {
            *draining = true;
            sched.shutdown();
            for (id, mut req) in std::mem::take(requests) {
                sched.finish(id);
                if let Some(ack) = req.admitted {
                    let _ = ack.send(Err(AdmissionError::Scheduler(Reject::Shutdown)));
                } else {
                    req.output.send(Frame::Failure);
                    req.output.finish();
                }
            }
        }
    }
}

fn record_completion(metrics: &Metrics, complete: bool) {
    let count = if complete {
        &metrics.completed
    } else {
        &metrics.failed
    };
    count.fetch_add(1, Relaxed);
}

enum ChosenTokens {
    Single(u32),
    Verified(Vec<u32>),
}

impl ChosenTokens {
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Single(token) => std::slice::from_ref(token),
            Self::Verified(tokens) => tokens,
        }
    }
}

pub fn run(
    mut backend: impl Forward,
    chat: &ChatTokenizer,
    eos: &[u32],
    mut scheduler: Scheduler,
    mut commands: mpsc::Receiver<Command>,
    metrics: Arc<Metrics>,
) -> Result<()> {
    if let Some(thresholds) = ampweave_core::scheduler::kv_slot_thresholds()? {
        scheduler.apply_slot_thresholds(&thresholds);
    }
    metrics
        .draft_depth
        .store(backend.draft_depth() as u64, Release);
    metrics.slots.store(scheduler.slots() as u8, Relaxed);
    metrics.context.store(scheduler.context() as u64, Relaxed);
    let page_size = scheduler.kv_page_size_tokens();
    metrics.record_kv_pages(scheduler.kv_page_counts(), page_size);
    let Some(_serving) = metrics.begin_serving() else {
        return Ok(());
    };
    let recurrent = scheduler.uses_recurrent_state();
    let capture = backend.decode_prefix_capture();
    let sampled_score = backend.sampled_score();
    let interleave = backend.interleave_draft();
    let mut decode_credit_us = 0u64;
    let generated_prefixes = scheduler.generated_prefixes()
        || std::env::var_os("AMPWEAVE_CACHE_GENERATED_PREFIXES").is_some_and(|value| value == "1");
    scheduler.set_generated_prefixes(generated_prefixes && (!recurrent || capture.is_some()));
    let mut requests = BTreeMap::new();
    let mut sampler = Sampler::default();
    let mut compact_sampler = Sampler::default();
    let mut chosen = Vec::with_capacity(scheduler.slots());
    let mut draining = false;
    loop {
        for _ in 0..64 {
            match commands.try_recv() {
                Ok(command) => accept(command, chat, &mut scheduler, &mut requests, &mut draining),
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    accept(
                        Command::Shutdown,
                        chat,
                        &mut scheduler,
                        &mut requests,
                        &mut draining,
                    );
                    break;
                }
            }
        }
        let mut paused = Vec::new();
        requests.retain(|id, state| {
            let abandoned = if state.admitted.as_ref().is_some_and(|tx| tx.is_closed()) {
                true
            } else {
                match state.output.flush() {
                    Delivery::Ready => false,
                    Delivery::Closed => true,
                    Delivery::Paused => {
                        paused.push(*id);
                        false
                    }
                }
            };
            if abandoned {
                scheduler.finish(*id);
                record_completion(&metrics, false);
            }
            !abandoned
        });
        let turn = scheduler.next_turn_except(&paused)?;
        if recurrent {
            let restore = turn
                .admitted
                .iter()
                .filter_map(|a| a.restore_state.map(|id| (a.id, id)))
                .collect::<Vec<_>>();
            let (live, retained) = scheduler.state_owners();
            backend.schedule(&live, &restore, &retained)?;
        }
        if let Some(id) = turn.kv_exhausted {
            let mut state = requests.remove(&id).context("missing KV-limited request")?;
            let complete = state
                .done(id, Some(LengthLimit::Pool), &metrics)
                .unwrap_or_else(|_| {
                    state.output.send(Frame::Failure);
                    false
                });
            record_completion(&metrics, state.output.finish() && complete);
        }
        let mut rejected = Vec::new();
        for admission in turn.admitted {
            let id = admission.id;
            let state = requests.get_mut(&id).context("missing admitted request")?;
            let ack = state.admitted.take().context("missing admission reply")?;
            let accepted = if ack.is_closed() {
                false
            } else {
                let mut encoded = 0;
                let keep_metadata = backend.uses_image_positions();
                let mut images = state.images.take();
                images.retain_mut(|image| {
                    if image.first_token + image.tokens > admission.cached_tokens {
                        // An image that straddles the boundary still needs a full encode.
                        encoded += 1;
                        true
                    } else if keep_metadata {
                        image.patches = Vec::new();
                        image.embeddings = None;
                        true
                    } else {
                        false
                    }
                });
                let prepared = if images.is_empty() {
                    Ok(())
                } else {
                    backend.prepare_images(id, images)
                };
                match prepared {
                    Ok(()) => {
                        if encoded != 0 {
                            metrics.encoded_images.fetch_add(encoded, Relaxed);
                        }
                        let admitted_at = Instant::now();
                        state.timing.queue_ms = admitted_at
                            .saturating_duration_since(state.seen)
                            .as_secs_f64()
                            * 1000.;
                        state.prefill_ready_at = Some(admitted_at);
                        state.cached = admission.cached_tokens;
                        if ack.send(Ok(())).is_ok() {
                            metrics
                                .queue_us
                                .fetch_add((state.timing.queue_ms * 1000.) as u64, Relaxed);
                            metrics.cached.fetch_add(state.cached as u64, Relaxed);
                            if state.options.speculative_decoding
                                && state.options.max_output > 2
                                && (state.options.temperature == 0. || sampled_score.is_some())
                                && let Some(prompt) = scheduler.live_prompt_tokens(id)
                            {
                                backend.prepare_prompt(id, prompt);
                            }
                            true
                        } else {
                            false
                        }
                    }
                    Err(error) => {
                        // Other backend errors still invalidate the worker.
                        let reason = error.downcast::<ImageRejection>()?;
                        let _ = ack.send(Err(AdmissionError::Image(reason)));
                        false
                    }
                }
            };
            if !accepted {
                scheduler.finish(id);
                requests.remove(&id);
                rejected.push(id);
                record_completion(&metrics, false);
            }
        }
        let (queued, active, _) = scheduler.count();
        metrics.queued.store(queued as u64, Relaxed);
        metrics.active.store(active as u64, Relaxed);
        metrics.record_kv_pages(scheduler.kv_page_counts(), page_size);
        let Some(mut batch) = turn.batch else {
            if draining {
                return Ok(());
            }
            match commands.blocking_recv() {
                Some(command) => {
                    accept(command, chat, &mut scheduler, &mut requests, &mut draining)
                }
                None => accept(
                    Command::Shutdown,
                    chat,
                    &mut scheduler,
                    &mut requests,
                    &mut draining,
                ),
            }
            continue;
        };
        if !rejected.is_empty() {
            batch.items.retain(|item| !rejected.contains(&item.id));
            if batch.items.is_empty() {
                scheduler.completed(batch)?;
                continue;
            }
        }
        // DSpark cannot verify a batch containing prompt rows. With a long
        // prompt continuously present this used to suppress every draft.
        // Finish the last prompt chunk immediately so its first token
        // can join the next verified batch.
        let mixed = interleave
            && batch.items.iter().any(|w| w.prefill && !w.logits)
            && (sampled_score.is_some()
                || batch.items.iter().filter(|w| !w.prefill).all(|w| {
                    requests
                        .get(&w.id)
                        .is_some_and(|r| r.options.temperature == 0.)
                }))
            && batch.items.iter().any(|w| {
                !w.prefill
                    && requests
                        .get(&w.id)
                        .is_some_and(|r| r.options.speculative_decoding)
                    && scheduler.decode_lookahead(w, 1) > 0
            });
        let defer_prompt = mixed && decode_credit_us > 0;
        if defer_prompt {
            batch.items.retain(|w| !w.prefill);
        }
        let start = Instant::now();
        backend.prepare_prefill(&batch, &scheduler);
        let greedy_only = batch.items.iter().filter(|w| w.logits).all(|w| {
            requests
                .get(&w.id)
                .is_some_and(|r| r.options.temperature == 0.)
        });
        let draft_depth = backend.draft_depth();
        let mixed_draft = backend.mixed_draft();
        let limits = if draft_depth > 0
            && (mixed_draft
                || ((greedy_only || sampled_score.is_some())
                    && batch.items.iter().all(|w| !w.prefill)))
        {
            batch
                .items
                .iter()
                .map(|w| {
                    if requests.get(&w.id).is_some_and(|r| {
                        r.options.speculative_decoding
                            && if r.options.temperature == 0. {
                                greedy_only || mixed_draft
                            } else {
                                sampled_score.is_some()
                            }
                    }) {
                        scheduler.decode_lookahead(w, draft_depth)
                    } else {
                        0
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        backend.prepare_draft(&batch, &scheduler, &limits);
        let score = if let Some(score) = sampled_score
            && !greedy_only
        {
            let lanes = batch
                .items
                .iter()
                .map(|w| {
                    w.logits
                        && requests
                            .get(&w.id)
                            .is_some_and(|r| r.options.temperature != 0.)
                })
                .collect::<Vec<_>>();
            let compact_states = batch
                .items
                .iter()
                .zip(&lanes)
                .map(|(work, &sampled)| {
                    if !sampled {
                        return None;
                    }
                    let state = requests.get(&work.id)?;
                    Some(verification::CompactState {
                        temperature: state.options.temperature,
                        top_p: state.options.top_p,
                        top_k: state.options.top_k,
                        rng: state.rng.clone(),
                    })
                })
                .collect::<Vec<_>>();
            let cutoffs = compact_states
                .iter()
                .map(|state| {
                    state
                        .as_ref()
                        .map_or(f32::NAN, |s| compact_cutoff(s.temperature))
                })
                .collect::<Vec<_>>();
            let mut compact_updates = Vec::new();
            let mut compact = |lanes: &[CompactDraftLane<'_>]| {
                let (results, updates) =
                    verification::verify_compact(&mut compact_sampler, lanes, &compact_states, eos);
                compact_updates.extend(updates);
                Ok(results)
            };
            let mut verify = |drafts: &[DraftLane<'_>]| -> Result<Vec<DraftVerification>> {
                let id_for = |i: usize| {
                    batch
                        .items
                        .get(i)
                        .map(|w| w.id)
                        .context("unknown draft lane")
                };
                if let Some(pool) = verification::pool_for(drafts) {
                    let mut tasks = drafts
                        .iter()
                        .map(|&lane| {
                            let id = id_for(lane.index)?;
                            let state = requests.get(&id).context("unknown draft request")?;
                            Ok(verification::Task {
                                lane,
                                temperature: state.options.temperature,
                                top_p: state.options.top_p,
                                top_k: state.options.top_k,
                                rng: state.rng.clone(),
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let resolved = verification::finish(pool, &mut tasks, eos);
                    for task in tasks {
                        let id = id_for(task.lane.index)?;
                        requests.get_mut(&id).context("unknown draft request")?.rng = task.rng;
                    }
                    return Ok(resolved);
                }
                drafts
                    .iter()
                    .map(|&lane| {
                        let id = id_for(lane.index)?;
                        let state = requests.get_mut(&id).context("unknown draft request")?;
                        Ok(lane.verify(|scores| {
                            let token = state.sample(&mut sampler, scores)?;
                            Some(DraftPick {
                                token,
                                terminal: eos.contains(&token),
                            })
                        }))
                    })
                    .collect()
            };
            let result = score(
                &mut backend,
                &batch,
                &limits,
                SampledDraft {
                    lanes: &lanes,
                    verify: &mut verify,
                    compact: Some(CompactDraft {
                        cutoffs: &cutoffs,
                        verify: &mut compact,
                    }),
                },
            );
            if result.is_ok() {
                for (index, rng) in compact_updates {
                    let id = batch.items[index].id;
                    requests
                        .get_mut(&id)
                        .context("missing compact verification request")?
                        .rng = rng;
                }
            }
            result
        } else {
            backend.score_with_draft(&batch, greedy_only, &limits)
        };
        let result = match score {
            Ok(output) => output,
            Err(error) => {
                for (_, mut r) in requests {
                    if let Some(ack) = r.admitted {
                        let _ = ack.send(Err(AdmissionError::Scheduler(Reject::Shutdown)));
                    } else {
                        r.output.send(Frame::Failure);
                        r.output.finish();
                    }
                }
                return Err(error);
            }
        };
        let finished = Instant::now();
        let elapsed = finished.saturating_duration_since(start);
        let n = batch.items.iter().filter(|w| w.logits).count();
        ensure!(
            result.len() == n,
            "execution returned the wrong number of logits"
        );
        let us = elapsed.as_micros() as u64;
        // Spend at most one mixed forward's worth of time on verification
        // before serving another prompt chunk. Never bank idle time.
        decode_credit_us = if defer_prompt {
            decode_credit_us.saturating_sub(us.max(1))
        } else if mixed {
            us.clamp(1, 500_000)
        } else {
            0
        };
        metrics.record_forward(&batch, us);
        let proposal_budget = limits.iter().sum::<usize>();
        if proposal_budget != 0 {
            metrics
                .draft_proposal_budget
                .fetch_add(proposal_budget as u64, Relaxed);
        }
        let lookup = backend.take_prompt_lookup_proposals();
        if lookup != 0 {
            metrics.prompt_lookup_proposed.fetch_add(lookup, Relaxed);
        }
        let generated = backend.take_generated_lookup_proposals();
        if generated != 0 {
            metrics
                .generated_lookup_proposed
                .fetch_add(generated, Relaxed);
        }
        scheduler.observe_forward(&batch, us);
        if backend.used_wide_prefill() {
            metrics.wide_prefill_batches.fetch_add(1, Relaxed);
        }
        if backend.used_resident_prefill() {
            metrics.resident_prefill_batches.fetch_add(1, Relaxed);
        }
        for work in &batch.items {
            let state = requests.get_mut(&work.id).context("missing live request")?;
            if work.prefill {
                if let Some(ready_at) = state.prefill_ready_at {
                    let waited = start.saturating_duration_since(ready_at);
                    let wait_ms = waited.as_secs_f64() * 1000.;
                    state.timing.first_prefill_wait_ms.get_or_insert(wait_ms);
                    state.timing.prefill_wait_ms += wait_ms;
                    metrics
                        .prefill_wait_us
                        .fetch_add(waited.as_micros() as u64, Relaxed);
                }
                // The final prefill chunk produces logits; it won't wait for another chunk.
                state.prefill_ready_at = (!work.logits).then_some(finished);
                state.timing.prefill_ms += elapsed.as_secs_f64() * 1000.;
                metrics.prefill_us.fetch_add(us, Relaxed);
            } else {
                state.timing.decode_ms += elapsed.as_secs_f64() * 1000.;
                metrics.decode_us.fetch_add(us, Relaxed);
            }
        }
        for (id, row) in &result {
            if let GenerationRow::Verified { tokens, proposed } = row {
                let index = batch
                    .items
                    .iter()
                    .position(|w| w.id == *id)
                    .context("unknown verified draft request")?;
                ensure!(
                    *proposed > 0
                        && limits.get(index).is_some_and(|limit| *proposed <= *limit)
                        && !tokens.is_empty()
                        && tokens.len() - 1 <= *proposed,
                    "invalid verified draft output"
                );
                let accepted = tokens.len() - 1;
                batch.items[index].tokens.extend(&tokens[..accepted]);
                metrics.draft_rounds.fetch_add(1, Relaxed);
                metrics.draft_proposed.fetch_add(*proposed as u64, Relaxed);
                metrics.draft_accepted.fetch_add(accepted as u64, Relaxed);
            }
        }
        for (id, row) in result {
            let state = requests.get_mut(&id).context("unknown logit row")?;
            let tokens = match row {
                GenerationRow::Single(ScoreRow::Logits(values)) => state
                    .sample(&mut sampler, &values)
                    .map(ChosenTokens::Single),
                GenerationRow::Single(ScoreRow::Greedy(token)) => {
                    ensure!(
                        state.options.temperature == 0.,
                        "device sampling returned a greedy token for a sampled request"
                    );
                    Some(ChosenTokens::Single(token))
                }
                GenerationRow::Single(ScoreRow::Invalid) => None,
                GenerationRow::Sampled(token) => Some(ChosenTokens::Single(token)),
                GenerationRow::Verified { tokens, .. } => Some(ChosenTokens::Verified(tokens)),
            };
            if let Some(tokens) = tokens {
                chosen.push((id, tokens));
            } else {
                // Cancel before completed() can publish a prefix from this row.
                scheduler.discard_request_prefixes(id);
                scheduler.finish(id);
                let mut state = requests.remove(&id).context("unknown failed request")?;
                state.output.send(Frame::Failure);
                state.output.finish();
                record_completion(&metrics, false);
            }
        }
        scheduler.completed(batch)?;
        for (id, tokens) in chosen.drain(..) {
            let state = requests.get_mut(&id).context("unknown logit row")?;
            let generated_before = state.generated;
            let step = (|| {
                let tokens = tokens.as_slice();
                for (i, &token) in tokens.iter().enumerate() {
                    let (stop, disconnected) = state.emit_token(token, eos)?;
                    if stop
                        || disconnected
                        || state.generated == state.options.max_output
                        || i + 1 == tokens.len()
                    {
                        return Ok((token, stop, disconnected, i + 1));
                    }
                }
                anyhow::bail!("empty generation block")
            })();
            // completed() has published the prefix before the first token can open other choices.
            if let Some(prefilled) = state.prefilled.take()
                && step
                    .as_ref()
                    .is_ok_and(|(_, _, disconnected, _)| !*disconnected)
            {
                let _ = prefilled.send(());
            }
            metrics
                .generated
                .fetch_add(u64::from(state.generated - generated_before), Relaxed);
            let complete = match step {
                Ok((token, stop, disconnected, count)) => {
                    if !disconnected && scheduler.generated_prefixes() {
                        scheduler.cache_decoded_prefix(id, |key, live, retained| {
                            backend.schedule(live, &[], retained)?;
                            capture.context("backend cannot save recurrent decode state")?(
                                &mut backend,
                                key,
                            )
                        })?;
                    }
                    if !stop && !disconnected && state.generated < state.options.max_output {
                        scheduler.next_token_after(id, token, count)?;
                        continue;
                    }
                    !disconnected
                        && match state.done(id, (!stop).then_some(state.length_limit), &metrics) {
                            Ok(ok) => ok,
                            Err(_) => {
                                state.output.send(Frame::Failure);
                                false
                            }
                        }
                }
                Err(_) => {
                    scheduler.discard_request_prefixes(id);
                    state.output.send(Frame::Failure);
                    false
                }
            };
            scheduler.finish(id);
            let state = requests.remove(&id).context("missing completed request")?;
            record_completion(&metrics, state.output.finish() && complete);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{fs, thread::JoinHandle, time::Duration};
    use tokio::time::{sleep, timeout};

    struct Repeating;

    impl Forward for Repeating {
        fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
            Ok(batch
                .items
                .iter()
                .filter(|work| work.logits)
                .map(|work| (work.id, vec![0., 0., 1.]))
                .collect())
        }
    }

    #[tokio::test]
    async fn terminal_output_flushes_unfinished_utf8_unless_a_text_stop_cut_it_off() -> Result<()> {
        let dir = tempfile::tempdir()?;
        fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_vec(&json!({
                "model":{"type":"WordLevel","vocab":{"eos":0,"prefixSTOP\u{00f0}":1},"unk_token":"eos"},
                "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
            }))?,
        )?;
        fs::write(
            dir.path().join("tokenizer_config.json"),
            br#"{"chat_template":"{{ messages[-1].content }}"}"#,
        )?;
        let tokenizer = ChatTokenizer::load(dir.path())?;
        let (commands, _rx) = mpsc::channel(1);
        for (stop, eos, expected_text, expected_reason) in [
            (None, false, "prefixSTOP\u{fffd}", "length"),
            (None, true, "prefixSTOP\u{fffd}", "stop"),
            (Some("STOP"), false, "prefix", "stop"),
        ] {
            let request: crate::protocol::CompletionRequest = serde_json::from_value(json!({
                "model":"fixture","prompt":"fixture","stop":stop,"max_tokens":if eos { 2 } else { 1 }
            }))?;
            let (_, mut options) = request.checked()?;
            let stop_filter = StopFilter::new(std::mem::take(&mut options.stops));
            let (output, mut reader) = output_channel(&commands, 4);
            let (admitted, _ack) = oneshot::channel();
            let (_, mut state) = Running::new(
                &tokenizer,
                Submission {
                    pending: pending(1, 1, options.max_output),
                    elastic_output: false,
                    length_limit: LengthLimit::Client,
                    queued_at: Instant::now(),
                    options: Arc::new(options),
                    stop: stop_filter,
                    choice: 0,
                    prefilled: None,
                    admitted,
                    output,
                    images: QueuedImages::default(),
                },
            );
            assert_eq!(state.emit_token(1, &[0])?, (stop.is_some(), false));
            if eos {
                assert_eq!(state.emit_token(0, &[0])?, (true, false));
            }
            let limit = (!eos && stop.is_none()).then_some(LengthLimit::Client);
            assert!(state.done(1, limit, &Metrics::default())?);
            assert!(state.output.finish());
            let mut text = String::new();
            let mut reason = None;
            while let Some(frame) = reader.recv().await {
                match frame {
                    Frame::Text(piece) => text.push_str(&piece),
                    Frame::Done(done) => reason = Some(done.reason),
                    _ => anyhow::bail!("unexpected generated frame"),
                }
            }
            assert_eq!(text, expected_text);
            assert_eq!(reason, Some(expected_reason));
        }
        Ok(())
    }

    fn pending(id: RequestId, prompt_tokens: usize, max_output: u32) -> Pending {
        Pending {
            id,
            prompt: vec![1; prompt_tokens].into(),
            max_output,
            scope: [0; 32],
            received: Instant::now(),
        }
    }

    #[test]
    fn mixed_and_decode_forward_metrics_include_full_width() {
        let metrics = Metrics::default();
        let mut batch = Batch {
            epoch: 0,
            items: vec![],
        };
        for id in 1..=8 {
            batch.items.push(ampweave_core::scheduler::Work {
                id,
                start_pos: 1,
                tokens: vec![42],
                pages: vec![0].into(),
                logits: true,
                prefill: false,
                save_state: false,
            });
            metrics.record_forward(&batch, id * 100);
            batch.items.last_mut().unwrap().prefill = true;
            metrics.record_forward(&batch, id * 200);
            batch.items.last_mut().unwrap().prefill = false;
        }
        for n in 1..=8 {
            assert_eq!(metrics.forward[0][n].us.load(Relaxed), n as u64 * 100);
            assert_eq!(metrics.forward[1][n - 1].us.load(Relaxed), n as u64 * 200);
        }
        assert_eq!(metrics.computed.load(Relaxed), 8);
    }

    async fn enqueue(
        commands: &mpsc::Sender<Command>,
        pending: Pending,
        frames: usize,
        images: Vec<ImageInput>,
    ) -> Result<(OutputReader, oneshot::Receiver<AdmissionReply>)> {
        enqueue_temperature(commands, pending, frames, images, 0., true).await
    }

    async fn enqueue_temperature(
        commands: &mpsc::Sender<Command>,
        pending: Pending,
        frames: usize,
        images: Vec<ImageInput>,
        temperature: f64,
        speculative_decoding: bool,
    ) -> Result<(OutputReader, oneshot::Receiver<AdmissionReply>)> {
        let (output, reader) = output_channel(commands, frames);
        let (admitted, ack) = oneshot::channel();
        let max_output = pending.max_output;
        commands
            .send(Command::Submit(Box::new(Submission {
                pending,
                elastic_output: false,
                length_limit: LengthLimit::Client,
                queued_at: Instant::now(),
                options: Arc::new(Options {
                    max_output,
                    choices: std::num::NonZeroU32::MIN,
                    temperature,
                    top_p: 1.,
                    top_k: None,
                    seed: Some(1),
                    speculative_decoding,
                    stops: vec![],
                    tools: vec![],
                    parallel_tool_calls: true,
                    prefer_tool: false,
                    stream: true,
                    usage: true,
                    cache_salt: None,
                    tool_dialect: crate::protocol::ToolDialect::Json,
                    hy4: None,
                    qwen_effort: None,
                    output_format: crate::protocol::OutputFormat::Text,
                }),
                stop: StopFilter::default(),
                choice: 0,
                prefilled: None,
                admitted,
                output,
                images: QueuedImages::new(images, None),
            })))
            .await
            .ok()
            .context("submit to owner")?;
        Ok((reader, ack))
    }

    #[tokio::test]
    async fn greedy_draft_continues_during_sampled_prefill_and_decode() -> Result<()> {
        struct Mixed {
            first: Option<oneshot::Sender<()>>,
            resume: std::sync::mpsc::Receiver<()>,
            seen: Arc<AtomicBool>,
        }
        impl Forward for Mixed {
            fn forward(&mut self, _: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
                anyhow::bail!("expected scheduled generation")
            }

            fn draft_depth(&self) -> usize {
                2
            }

            fn mixed_draft(&self) -> bool {
                true
            }

            fn score_with_draft(
                &mut self,
                batch: &Batch,
                greedy_only: bool,
                limits: &[usize],
            ) -> Result<Vec<(RequestId, GenerationRow)>> {
                if let Some(first) = self.first.take() {
                    let _ = first.send(());
                    self.resume.recv_timeout(Duration::from_secs(3))?;
                }
                let mixed = batch.items.iter().any(|w| w.id == 2);
                if mixed {
                    ensure!(!greedy_only);
                }
                batch
                    .items
                    .iter()
                    .zip(limits)
                    .filter(|(w, _)| w.logits)
                    .map(|(w, &depth)| {
                        if w.id == 2 {
                            ensure!(depth == 0);
                        }
                        if mixed && w.id == 1 && !w.prefill && w.start_pos == 1 {
                            ensure!(depth == 2);
                            self.seen.store(true, Relaxed);
                        }
                        let row = if depth > 0 {
                            GenerationRow::Verified {
                                tokens: vec![2; 1 + depth],
                                proposed: depth,
                            }
                        } else {
                            GenerationRow::Single(ScoreRow::Logits(vec![-1000., -1000., 0.]))
                        };
                        Ok((w.id, row))
                    })
                    .collect()
            }
        }
        let (enter, waiting) = oneshot::channel();
        let (resume, first) = std::sync::mpsc::channel();
        let seen = Arc::new(AtomicBool::new(false));
        let Fixture {
            commands,
            observed,
            owner,
        } = fixture(
            Mixed {
                first: Some(enter),
                resume: first,
                seen: seen.clone(),
            },
            false,
        )?;
        let greedy = submit(&commands, 1, 8, 16).await?;
        timeout(Duration::from_secs(3), waiting).await??;
        let (sampled, accepted) =
            enqueue_temperature(&commands, pending(2, 4, 8), 16, vec![], 0.8, true).await?;
        resume.send(())?;
        ensure!(timeout(Duration::from_secs(3), accepted).await??.is_ok());
        let (greedy_done, sample_done) =
            tokio::join!(expect_text(greedy, 8), expect_text(sampled, 8));
        greedy_done?;
        sample_done?;
        assert!(seen.load(Relaxed));
        assert!(observed.draft_accepted.load(Relaxed) >= 2);
        assert!(
            observed.draft_proposal_budget.load(Relaxed) >= observed.draft_proposed.load(Relaxed)
        );
        commands.send(Command::Shutdown).await?;
        owner.join().expect("worker panicked")?;
        Ok(())
    }

    #[tokio::test]
    async fn decode_only_verifier_interleaves_without_delaying_first_logits() -> Result<()> {
        struct Verifier {
            first: Option<oneshot::Sender<()>>,
            resume: std::sync::mpsc::Receiver<()>,
            prompt_rows: usize,
            prompt_len: usize,
            drafted_during_prefill: Arc<AtomicBool>,
        }
        impl Forward for Verifier {
            fn forward(&mut self, _: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
                anyhow::bail!("expected scheduled generation")
            }

            fn draft_depth(&self) -> usize {
                5
            }

            fn interleave_draft(&self) -> bool {
                true
            }

            fn score_with_draft(
                &mut self,
                batch: &Batch,
                _: bool,
                limits: &[usize],
            ) -> Result<Vec<(RequestId, GenerationRow)>> {
                if let Some(first) = self.first.take() {
                    let _ = first.send(());
                    self.resume.recv_timeout(Duration::from_secs(3))?;
                }
                let mut result = Vec::new();
                for (index, work) in batch.items.iter().enumerate() {
                    if work.prefill {
                        ensure!(limits.is_empty());
                        if work.id == 2 {
                            ensure!(self.prompt_rows == work.start_pos);
                            self.prompt_rows += work.tokens.len();
                        }
                    }
                    if work.logits {
                        let n = limits.get(index).copied().unwrap_or(0);
                        if work.id == 1 && n > 0 && (1..self.prompt_len).contains(&self.prompt_rows)
                        {
                            self.drafted_during_prefill.store(true, Relaxed);
                        }
                        let row = if n > 0 {
                            GenerationRow::Verified {
                                tokens: vec![2; n + 1],
                                proposed: n,
                            }
                        } else {
                            GenerationRow::Single(ScoreRow::from_pick(Some(2)))
                        };
                        result.push((work.id, row));
                    }
                }
                Ok(result)
            }
        }
        // At 257 tokens the second chunk can immediately return the first
        // token. A longer prompt must still give the verifier a turn.
        for (prompt_len, enabled, expect_interleave) in
            [(900, true, true), (900, false, false), (257, true, false)]
        {
            let (entered, waiting) = oneshot::channel();
            let (resume, start) = std::sync::mpsc::channel();
            let seen = Arc::new(AtomicBool::new(false));
            let Fixture {
                commands, owner, ..
            } = fixture(
                Verifier {
                    first: Some(entered),
                    resume: start,
                    prompt_rows: 0,
                    prompt_len,
                    drafted_during_prefill: seen.clone(),
                },
                true,
            )?;
            let (decode, ack) =
                enqueue_temperature(&commands, pending(1, 1, 24), 32, vec![], 0., enabled).await?;
            ensure!(ack.await?.is_ok());
            timeout(Duration::from_secs(3), waiting).await??;
            let (prompt, ack) = enqueue(&commands, pending(2, prompt_len, 2), 4, vec![]).await?;
            resume.send(())?;
            ensure!(timeout(Duration::from_secs(3), ack).await??.is_ok());
            let (a, b) = tokio::join!(expect_text(decode, 24), expect_text(prompt, 2));
            a?;
            b?;
            commands.send(Command::Shutdown).await?;
            owner.join().expect("worker panicked")?;
            assert_eq!(seen.load(Relaxed), expect_interleave);
        }
        Ok(())
    }

    #[tokio::test]
    async fn sampled_worker_uses_draft_and_honors_request_opt_out() -> Result<()> {
        const SCORES: [f32; 3] = [-1000., -1000., 0.];
        struct Sampled;
        impl Forward for Sampled {
            fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
                Ok(batch
                    .items
                    .iter()
                    .filter(|item| item.logits)
                    .map(|item| (item.id, SCORES.to_vec()))
                    .collect())
            }

            fn draft_depth(&self) -> usize {
                2
            }

            fn sampled_score(&self) -> Option<SampledScore<Self>> {
                Some(|_, batch, depths, sampling| {
                    let scores = [&SCORES as &[f32]; 3];
                    let proposals = [2; 2];
                    let drafts = batch
                        .items
                        .iter()
                        .enumerate()
                        .filter(|&(i, item)| item.logits && sampling.lanes[i])
                        .map(|(index, _)| {
                            let depth = depths.get(index).copied().unwrap_or(0);
                            DraftLane {
                                index,
                                proposals: &proposals[..depth],
                                scores: &scores[..=depth],
                            }
                        })
                        .collect::<Vec<_>>();
                    let mut verified = (sampling.verify)(&drafts)?.into_iter();
                    batch
                        .items
                        .iter()
                        .enumerate()
                        .filter(|(_, item)| item.logits)
                        .map(|(i, item)| {
                            let row = if sampling.lanes[i] {
                                verified.next().context("missing resolved fixture lane")?.0
                            } else {
                                GenerationRow::Single(ScoreRow::Logits(SCORES.to_vec()))
                            };
                            Ok((item.id, row))
                        })
                        .collect()
                })
            }
        }
        let Fixture {
            commands,
            observed,
            owner,
        } = fixture(Sampled, false)?;
        let (mut budget, mut accepted) = (0, 0);
        for (id, enabled) in [(1, true), (2, false)] {
            let (read, ack) =
                enqueue_temperature(&commands, pending(id, 1, 8), 16, vec![], 0.8, enabled).await?;
            ensure!(timeout(Duration::from_secs(3), ack).await??.is_ok());
            expect_text(read, 8).await?;
            let proposed_acceptances = observed.draft_accepted.load(Relaxed);
            let proposal_budget = observed.draft_proposal_budget.load(Relaxed);
            assert_eq!(proposed_acceptances > accepted, enabled);
            assert_eq!(proposal_budget > budget, enabled);
            budget = proposal_budget;
            accepted = proposed_acceptances;
        }
        commands.send(Command::Shutdown).await?;
        owner.join().expect("worker panicked")?;
        Ok(())
    }

    #[tokio::test]
    async fn prompt_preparation_respects_drafting_and_output_budget() -> Result<()> {
        struct ObservePreparation(std::sync::mpsc::Sender<RequestId>);
        impl Forward for ObservePreparation {
            fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
                Repeating.forward(batch)
            }

            fn prepare_prompt(&mut self, id: RequestId, _: &PromptTokens) {
                self.0.send(id).expect("preparation observer");
            }
        }
        let (send, receive) = std::sync::mpsc::channel();
        let Fixture {
            commands, owner, ..
        } = fixture(ObservePreparation(send), false)?;
        for (id, enabled, output) in [(1, true, 4), (2, false, 4), (3, true, 1), (4, true, 2)] {
            let (reader, ack) =
                enqueue_temperature(&commands, pending(id, 1, output), 8, vec![], 0., enabled)
                    .await?;
            ensure!(timeout(Duration::from_secs(3), ack).await??.is_ok());
            expect_text(reader, output).await?;
        }
        commands.send(Command::Shutdown).await?;
        owner.join().expect("worker panicked")?;
        assert_eq!(receive.try_iter().collect::<Vec<_>>(), [1]);
        Ok(())
    }

    async fn submit(
        commands: &mpsc::Sender<Command>,
        id: RequestId,
        max_output: u32,
        frames: usize,
    ) -> Result<OutputReader> {
        let (reader, ack) = enqueue(commands, pending(id, 1, max_output), frames, vec![]).await?;
        ensure!(timeout(Duration::from_secs(3), ack).await??.is_ok());
        Ok(reader)
    }

    async fn paused(reader: &OutputReader) -> Result<()> {
        timeout(Duration::from_secs(3), async {
            while !reader.wake.armed.load(Acquire) {
                sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .context("the output queue should fill")
    }

    async fn expect_text(mut reader: OutputReader, tokens: u32) -> Result<Done> {
        timeout(Duration::from_secs(3), async {
            let mut text = String::new();
            while let Some(frame) = reader.recv().await {
                match frame {
                    Frame::Text(part) => text.push_str(&part),
                    Frame::Done(done) => {
                        ensure!(done.completion == tokens && done.reason == "length");
                        ensure!(text == vec!["answer"; tokens as usize].join(" "));
                        return Ok(done);
                    }
                    _ => anyhow::bail!("unexpected output frame"),
                }
            }
            anyhow::bail!("stream ended without completion")
        })
        .await?
    }

    struct Fixture {
        commands: mpsc::Sender<Command>,
        observed: Arc<Metrics>,
        owner: JoinHandle<Result<()>>,
    }

    fn fixture(backend: impl Forward + Send + 'static, inkling: bool) -> Result<Fixture> {
        let fixture = tempfile::tempdir()?;
        fs::write(
            fixture.path().join("tokenizer.json"),
            serde_json::to_vec(&json!({
                "version":"1.0","truncation":null,"padding":null,"added_tokens":[],
                "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
                "model":{"type":"WordLevel","vocab":{"[UNK]":0,"prompt":1,"answer":2},"unk_token":"[UNK]"}
            }))?,
        )?;
        fs::write(
            fixture.path().join("tokenizer_config.json"),
            br#"{"chat_template":"{{ messages[-1].content }}"}"#,
        )?;
        let (tokenizer, scheduler) = if inkling {
            fs::write(
                fixture.path().join("config.json"),
                br#"{
                    "model_type":"inkling2_loop","eos_token_id":0,
                    "text_config":{
                        "model_max_length":1024,"num_hidden_layers":1,"hidden_size":64,
                        "intermediate_size":32,"n_routed_experts":1,"num_experts_per_tok":1,
                        "num_key_value_heads":1,"num_attention_heads":1,"head_dim":64,
                        "swa_num_key_value_heads":1,"swa_num_attention_heads":1,"swa_head_dim":64,
                        "sliding_window_size":128,"sconv_kernel_size":2,"local_layer_ids":[],
                        "loop_config":{"core_start":0,"core_end":1,"num_passes":1,"gate_rank":1},
                        "mlp_gate_softcap":1.0,"mlp_up_softcap":1.0,"route_scale":1.0,
                        "rms_norm_eps":0.00001,"d_rel":32,"rel_extent":16,
                        "qk_l2_clip_threshold":1.0,"rel_l2_clip_threshold":1.0,
                        "log_scaling_alpha":0.0,"log_scaling_n_floor":1.0,
                        "n_layers_per_attn_res_block":1,"vocab_size":3,"unpadded_vocab_size":3,
                        "final_logit_softcapping":1.0
                    }
                }"#,
            )?;
            (
                ChatTokenizer::load_inkling(fixture.path())?,
                Scheduler::new_inkling(4096, 2, 1024, 1024)?,
            )
        } else {
            (
                ChatTokenizer::load(fixture.path())?,
                Scheduler::new(16, 128, 2, 64)?,
            )
        };
        let (commands, waiting) = mpsc::channel(4);
        let metrics = Arc::new(Metrics::default());
        let observed = metrics.clone();
        let owner =
            std::thread::spawn(move || run(backend, &tokenizer, &[], scheduler, waiting, metrics));
        Ok(Fixture {
            commands,
            observed,
            owner,
        })
    }

    #[tokio::test]
    async fn a_stalled_response_keeps_its_frames_and_allows_a_peer_to_finish() -> Result<()> {
        let Fixture {
            commands,
            observed,
            owner,
        } = fixture(Repeating, false)?;
        let stalled = submit(&commands, 1, 8, 1).await?;
        paused(&stalled).await?;
        expect_text(submit(&commands, 2, 4, 8).await?, 4).await?;
        expect_text(stalled, 8).await?;

        // Dropping the only paused reader wakes an idle owner and releases its slot.
        let abandoned = submit(&commands, 3, 8, 1).await?;
        paused(&abandoned).await?;
        drop(abandoned);
        timeout(Duration::from_secs(3), async {
            while observed.active.load(Relaxed) != 0 || observed.failed.load(Relaxed) == 0 {
                sleep(Duration::from_millis(1)).await;
            }
        })
        .await?;
        assert_eq!(observed.completed.load(Relaxed), 2);
        assert_eq!(observed.failed.load(Relaxed), 1);
        commands
            .send(Command::Shutdown)
            .await
            .ok()
            .context("shutdown")?;
        owner.join().expect("worker thread panicked")?;
        Ok(())
    }

    #[tokio::test]
    async fn finished_responses_release_slots_before_terminal_frames_are_read() -> Result<()> {
        let Fixture {
            commands,
            observed,
            owner,
        } = fixture(Repeating, false)?;
        // A one-frame channel holds text but leaves the terminal frame on the owner.
        let first = submit(&commands, 1, 1, 1).await?;
        let second = submit(&commands, 2, 1, 1).await?;
        expect_text(submit(&commands, 3, 4, 8).await?, 4).await?;
        expect_text(first, 1).await?;
        expect_text(second, 1).await?;
        commands
            .send(Command::Shutdown)
            .await
            .ok()
            .context("shutdown")?;
        owner.join().expect("worker thread panicked")?;
        assert_eq!(observed.completed.load(Relaxed), 3);
        Ok(())
    }

    #[tokio::test]
    async fn a_consumed_terminal_frame_remains_delivered_after_reader_drop() {
        let (commands, _) = mpsc::channel(1);
        let (mut output, mut reader) = output_channel(&commands, 1);
        assert!(output.send(Frame::Failure));
        assert!(matches!(reader.recv().await, Some(Frame::Failure)));
        drop(reader);
        assert!(output.finish());
    }

    #[tokio::test]
    async fn dropping_a_queued_request_wakes_an_owner_with_only_paused_streams() -> Result<()> {
        let Fixture {
            commands,
            observed,
            owner,
        } = fixture(Repeating, false)?;
        let first = submit(&commands, 1, 8, 1).await?;
        paused(&first).await?;
        let second = submit(&commands, 2, 8, 1).await?;
        paused(&second).await?;
        let mut queued = pending(3, 1, 1);
        queued.received -= Duration::from_secs(60);
        let (waiting, ack) = enqueue(&commands, queued, 1, vec![]).await?;
        timeout(Duration::from_secs(3), async {
            while observed.queued.load(Relaxed) != 1 {
                sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .context("request should be queued behind the paused streams")?;
        drop(ack);
        drop(waiting);
        timeout(Duration::from_secs(3), async {
            while observed.queued.load(Relaxed) != 0 {
                sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .context("queued cancellation should wake the owner")?;
        assert_eq!(observed.active.load(Relaxed), 2);
        assert_eq!(observed.failed.load(Relaxed), 1);
        expect_text(first, 8).await?;
        expect_text(second, 8).await?;
        commands
            .send(Command::Shutdown)
            .await
            .ok()
            .context("shutdown")?;
        owner.join().expect("worker thread panicked")?;
        Ok(())
    }

    #[tokio::test]
    async fn invalid_inkling_row_releases_its_request_and_prefix_only() -> Result<()> {
        check_invalid_row(true, 600, 512, true, false).await
    }

    #[tokio::test]
    async fn invalid_dense_row_releases_its_request_and_prefix_only() -> Result<()> {
        check_invalid_row(false, 49, 48, true, false).await?;
        check_invalid_row(false, 49, 48, false, false).await
    }

    #[tokio::test]
    async fn invalid_device_pick_releases_its_request_and_prefix_only() -> Result<()> {
        check_invalid_row(true, 600, 512, true, true).await?;
        check_invalid_row(false, 49, 48, false, true).await
    }

    async fn check_invalid_row(
        inkling: bool,
        prompt: usize,
        cached: usize,
        fail_in_prefill: bool,
        device: bool,
    ) -> Result<()> {
        struct FaultyRow {
            prefill: bool,
            device: bool,
        }

        impl Forward for FaultyRow {
            fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
                Repeating.forward(batch)
            }

            fn score(&mut self, batch: &Batch, greedy: bool) -> Result<Vec<(RequestId, ScoreRow)>> {
                let fail = batch
                    .items
                    .iter()
                    .any(|work| work.id == 3 && work.prefill == self.prefill);
                Ok(self
                    .forward(batch)?
                    .into_iter()
                    .map(|(id, mut scores)| {
                        let invalid = fail && id == 3;
                        let row = if self.device && greedy {
                            ScoreRow::from_pick((!invalid).then_some(2))
                        } else {
                            if invalid {
                                scores[0] = f32::NAN;
                            }
                            ScoreRow::Logits(scores)
                        };
                        (id, row)
                    })
                    .collect())
            }
        }

        async fn long(
            commands: &mpsc::Sender<Command>,
            id: RequestId,
            scope: u8,
            prompt: usize,
        ) -> Result<OutputReader> {
            let mut request = pending(id, prompt, 2);
            request.scope = [scope; 32];
            let (reply, ack) = enqueue(commands, request, 8, vec![]).await?;
            assert_eq!(timeout(Duration::from_secs(3), ack).await??, Ok(()));
            Ok(reply)
        }

        let Fixture {
            commands,
            observed,
            owner,
        } = fixture(
            FaultyRow {
                prefill: fail_in_prefill,
                device,
            },
            inkling,
        )?;
        assert_eq!(
            expect_text(long(&commands, 1, 0, prompt).await?, 2)
                .await?
                .cached,
            0
        );
        let peer = submit(&commands, 2, 8, 1).await?;
        paused(&peer).await?;

        let mut bad = long(&commands, 3, 1, prompt).await?;
        if !fail_in_prefill {
            assert!(matches!(
                timeout(Duration::from_secs(3), bad.recv()).await?,
                Some(Frame::Text(text)) if text == "answer"
            ));
        }
        assert!(matches!(
            timeout(Duration::from_secs(3), bad.recv()).await?,
            Some(Frame::Failure)
        ));
        assert!(timeout(Duration::from_secs(3), bad.recv()).await?.is_none());
        assert!(observed.ready());

        assert_eq!(
            expect_text(long(&commands, 4, 1, prompt).await?, 2)
                .await?
                .cached,
            0
        );
        assert_eq!(
            expect_text(long(&commands, 5, 0, prompt).await?, 2)
                .await?
                .cached,
            cached
        );
        expect_text(peer, 8).await?;
        assert_eq!(observed.failed.load(Relaxed), 1);
        commands
            .send(Command::Shutdown)
            .await
            .ok()
            .context("shutdown")?;
        owner.join().expect("worker thread panicked")?;
        Ok(())
    }

    #[tokio::test]
    async fn recoverable_image_failure_releases_only_its_request() -> Result<()> {
        struct ImageFaults;

        impl Forward for ImageFaults {
            fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
                ensure!(batch.items.iter().all(|work| matches!(work.id, 1 | 3)));
                Repeating.forward(batch)
            }

            fn prepare_images(&mut self, id: RequestId, _: Vec<ImageInput>) -> Result<()> {
                match id {
                    2 => Err(ImageRejection::DeviceMemory.into()),
                    _ => anyhow::bail!("fixture fatal CUDA error"),
                }
            }
        }

        let Fixture {
            commands,
            observed,
            owner,
        } = fixture(ImageFaults, false)?;
        let image = || {
            vec![ImageInput {
                embeddings: None,
                patches: vec![0; 3],
                patch_rows: 1,
                patch_cols: 1,
                first_token: 0,
                tokens: 1,
                digest: [0; 32],
            }]
        };
        let text = submit(&commands, 1, 8, 1).await?;
        paused(&text).await?;
        let (mut output, rejected) = enqueue(&commands, pending(2, 1, 4), 8, image()).await?;
        assert_eq!(
            timeout(Duration::from_secs(3), rejected).await??,
            Err(AdmissionError::Image(ImageRejection::DeviceMemory))
        );
        assert!(
            timeout(Duration::from_secs(3), output.recv())
                .await?
                .is_none()
        );
        assert!(observed.ready());
        expect_text(submit(&commands, 3, 4, 8).await?, 4).await?;
        expect_text(text, 8).await?;

        let (_output, fatal) = enqueue(&commands, pending(4, 1, 4), 8, image()).await?;
        assert!(timeout(Duration::from_secs(3), fatal).await?.is_err());
        let error = owner.join().expect("worker thread panicked").unwrap_err();
        assert_eq!(error.to_string(), "fixture fatal CUDA error");
        assert!(!observed.ready());
        Ok(())
    }

    #[tokio::test]
    async fn restored_prefix_skips_only_images_fully_inside_it() -> Result<()> {
        type ImageSpans = Vec<(usize, usize, usize)>;
        struct ObserveImages(std::sync::mpsc::Sender<(RequestId, ImageSpans)>);

        impl Forward for ObserveImages {
            fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
                Repeating.forward(batch)
            }

            fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
                let spans = images
                    .into_iter()
                    .map(|i| (i.first_token, i.tokens, i.patches.len()))
                    .collect();
                self.0.send((id, spans))?;
                Ok(())
            }
        }

        let (observe, prepared) = std::sync::mpsc::channel();
        let Fixture {
            commands,
            observed,
            owner,
        } = fixture(ObserveImages(observe), true)?;
        for (id, scope, length, spans, cached) in [
            (1, 0, 600, [(32, 2), (511, 3)], 0),
            (2, 0, 650, [(32, 2), (511, 3)], 512),
            (3, 1, 600, [(32, 2), (509, 3)], 0),
            (4, 1, 600, [(32, 2), (509, 3)], 512),
        ] {
            let images = spans
                .into_iter()
                .map(|(first_token, tokens)| ImageInput {
                    embeddings: None,
                    patches: vec![0; tokens * 3],
                    patch_rows: 1,
                    patch_cols: tokens,
                    first_token,
                    tokens,
                    digest: [scope; 32],
                })
                .collect();
            let mut request = pending(id, length, 2);
            request.scope = [scope; 32];
            let (reader, ack) = enqueue(&commands, request, 8, images).await?;
            assert_eq!(timeout(Duration::from_secs(3), ack).await??, Ok(()));
            assert_eq!(expect_text(reader, 2).await?.cached, cached);
        }
        commands
            .send(Command::Shutdown)
            .await
            .ok()
            .context("shutdown")?;
        owner.join().expect("worker thread panicked")?;
        assert_eq!(
            prepared.try_iter().collect::<Vec<_>>(),
            [
                (1, vec![(32, 2, 6), (511, 3, 9)]),
                (2, vec![(511, 3, 9)]),
                (3, vec![(32, 2, 6), (509, 3, 9)]),
            ]
        );
        assert_eq!(observed.encoded_images.load(Relaxed), 5);
        Ok(())
    }
}
