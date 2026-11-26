use crate::protocol::{Options, StopFilter, parse_tools};
use anyhow::{Context, Result, ensure};
use meshify_core::{
    chat::{ChatTokenizer, QwenDecodeStream, ToolCall},
    scheduler::{Batch, KvPageCounts, Pending, Reject, RequestId, Scheduler, ScoreRow},
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};
use tokio::sync::{mpsc, oneshot};

pub trait Forward {
    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>>;

    fn score(&mut self, batch: &Batch, _greedy_only: bool) -> Result<Vec<(RequestId, ScoreRow)>> {
        Ok(self
            .forward(batch)?
            .into_iter()
            .map(|(id, logits)| (id, ScoreRow::Logits(logits)))
            .collect())
    }

    fn used_wide_prefill(&self) -> bool {
        false
    }
}

#[cfg(feature = "native")]
impl Forward for meshify_cuda::runner::Eager {
    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.forward(batch)
    }

    fn score(&mut self, batch: &Batch, greedy_only: bool) -> Result<Vec<(RequestId, ScoreRow)>> {
        self.score(batch, greedy_only)
    }

    fn used_wide_prefill(&self) -> bool {
        self.used_wide_prefill()
    }
}

pub enum Command {
    Submit(Box<Submission>),
    Shutdown,
}

pub struct Submission {
    pub pending: Pending,
    pub queued_at: Instant,
    pub options: Options,
    pub admitted: oneshot::Sender<std::result::Result<(), Reject>>,
    pub output: mpsc::Sender<Frame>,
}

pub enum Frame {
    Text(String),
    Done(Done),
    Failure,
}

pub struct Done {
    pub reason: &'static str,
    pub tools: Vec<ToolCall>,
    pub prompt: usize,
    pub completion: u32,
    pub cached: usize,
    pub times: Times,
}

#[derive(Debug, Default, Serialize)]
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
    pub ready: AtomicBool,
    pub requests: AtomicU64,
    pub completed: AtomicU64,
    pub failed: AtomicU64,
    pub queued: AtomicU64,
    pub active: AtomicU64,
    pub tokenization_us: AtomicU64,
    pub queue_us: AtomicU64,
    pub prefill_wait_us: AtomicU64,
    pub prefill_us: AtomicU64,
    pub decode_us: AtomicU64,
    pub delivery_events: AtomicU64,
    pub delivery_wait_us: AtomicU64,
    pub cached: AtomicU64,
    pub computed: AtomicU64,
    kv_pages: AtomicU64,
    pub(crate) wide_prefill_batches: AtomicU64,
    pub(crate) forward: [[ForwardMetrics; 5]; 2],
}

impl Metrics {
    fn record_kv_pages(&self, pages: KvPageCounts) {
        // The scheduler allows at most 4096 pages. Store all three counts in one snapshot.
        let word =
            (pages.live as u64) | ((pages.idle_cached as u64) << 16) | ((pages.free as u64) << 32);
        self.kv_pages.store(word, Relaxed);
    }

    pub(crate) fn kv_pages(&self) -> [(&'static str, u64); 3] {
        let word = self.kv_pages.load(Relaxed);
        [
            ("live", word & 0xffff),
            ("idle_cached", (word >> 16) & 0xffff),
            ("free", word >> 32),
        ]
    }

    fn record_forward(&self, batch: &Batch, us: u64) {
        let width = batch.items.iter().filter(|item| !item.prefill).count();
        let prefill = width != batch.items.len();
        if let Some(metric) = self.forward[usize::from(prefill)].get(width) {
            metric.batches.fetch_add(1, Relaxed);
            metric.us.fetch_add(us, Relaxed);
        }
    }
}

struct Running<'a> {
    admitted: Option<oneshot::Sender<std::result::Result<(), Reject>>>,
    output: mpsc::Sender<Frame>,
    seen: Instant,
    prefill_ready_at: Option<Instant>,
    prompt: usize,
    cached: usize,
    decoder: QwenDecodeStream<'a>,
    rng: ChaCha8Rng,
    stop: StopFilter,
    tool_output: Option<String>,
    options: Options,
    generated: u32,
    timing: Times,
}

impl<'a> Running<'a> {
    fn new(chat: &'a ChatTokenizer, req: Submission) -> (Pending, Self) {
        let mut options = req.options;
        let rng = ChaCha8Rng::seed_from_u64(options.seed.map_or_else(rand::random, |n| n as u64));
        let stop = StopFilter::new(std::mem::take(&mut options.stops));
        let tool_output = (!options.tools.is_empty()).then(String::new);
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
            tool_output,
            options,
            generated: 0,
            timing: Times::default(),
        };
        (req.pending, state)
    }

    fn send_text(&mut self, text: String) -> bool {
        if text.is_empty() {
            return true;
        }
        if let Some(buf) = &mut self.tool_output {
            buf.push_str(&text);
            return true;
        }
        self.output.try_send(Frame::Text(text)).is_ok()
    }

    fn done(mut self, id: RequestId, mut reason: &'static str) -> Result<bool> {
        let rest = self.stop.finish();
        if !self.send_text(rest) {
            return Ok(false);
        }
        let mut tools = vec![];
        if let Some(text) = self.tool_output.take() {
            let (visible, calls) = parse_tools(&text, &self.options.tools, id)?;
            if !self.send_text(visible) {
                return Ok(false);
            }
            if !calls.is_empty() {
                reason = "tool_calls";
                tools = calls;
            }
        }
        Ok(self
            .output
            .try_send(Frame::Done(Done {
                reason,
                tools,
                prompt: self.prompt,
                completion: self.generated,
                cached: self.cached,
                times: self.timing,
            }))
            .is_ok())
    }
}

fn sample(values: &[f32], options: &Options, rng: &mut ChaCha8Rng) -> Result<u32> {
    ensure!(
        !values.is_empty() && values.iter().all(|v| v.is_finite()),
        "invalid logits"
    );
    let best = values
        .iter()
        .enumerate()
        .reduce(|a, b| if a.1 >= b.1 { a } else { b })
        .unwrap();
    if options.temperature == 0. {
        return Ok(best.0.try_into()?);
    }
    let mut order = (0..values.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    let weights = order
        .iter()
        .map(|&i| ((values[i] - *best.1) as f64 / options.temperature).exp())
        .collect::<Vec<_>>();
    let target = weights.iter().sum::<f64>() * options.top_p;
    let mut keep = 0.;
    let mut span = 0;
    for &w in &weights {
        keep += w;
        span += 1;
        if keep >= target {
            break;
        }
    }
    let mut point = rng.random::<f64>() * keep;
    for (&i, w) in order[..span].iter().zip(weights) {
        point -= w;
        if point < 0. {
            return Ok(i.try_into()?);
        }
    }
    Ok(order[span - 1].try_into()?)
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
            let (pending, mut state) = Running::new(chat, *req);
            let id = pending.id;
            match sched.submit(pending) {
                Ok(()) => {
                    requests.insert(id, state);
                }
                Err(e) => {
                    let _ = state.admitted.take().unwrap().send(Err(e));
                }
            }
        }
        Command::Shutdown => {
            *draining = true;
            sched.shutdown();
            for (id, req) in std::mem::take(requests) {
                sched.finish(id);
                if let Some(ack) = req.admitted {
                    let _ = ack.send(Err(Reject::Shutdown));
                } else {
                    let _ = req.output.try_send(Frame::Failure);
                }
            }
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
    let mut requests = BTreeMap::new();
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
        let closed = requests
            .iter()
            .filter(|(_, state)| {
                state.output.is_closed() || state.admitted.as_ref().is_some_and(|tx| tx.is_closed())
            })
            .map(|(&id, _)| id)
            .collect::<Vec<_>>();
        for id in closed {
            scheduler.finish(id);
            requests.remove(&id);
            metrics.failed.fetch_add(1, Relaxed);
        }
        let turn = scheduler.next_turn(Instant::now())?;
        for id in turn.expired {
            let state = requests.remove(&id).context("missing expired request")?;
            let _ = state.admitted.unwrap().send(Err(Reject::Queue));
            metrics.failed.fetch_add(1, Relaxed);
        }
        for admission in turn.admitted {
            let state = requests
                .get_mut(&admission.id)
                .context("missing admitted request")?;
            let admitted_at = Instant::now();
            state.timing.queue_ms = admitted_at
                .saturating_duration_since(state.seen)
                .as_secs_f64()
                * 1000.;
            state.prefill_ready_at = Some(admitted_at);
            state.cached = admission.cached_tokens;
            metrics
                .queue_us
                .fetch_add((state.timing.queue_ms * 1000.) as u64, Relaxed);
            metrics.cached.fetch_add(state.cached as u64, Relaxed);
            metrics
                .computed
                .fetch_add((state.prompt - state.cached) as u64, Relaxed);
            let _ = state.admitted.take().unwrap().send(Ok(()));
        }
        let (queued, active, _) = scheduler.count();
        metrics.queued.store(queued as u64, Relaxed);
        metrics.active.store(active as u64, Relaxed);
        metrics.record_kv_pages(scheduler.kv_page_counts());
        let Some(batch) = turn.batch else {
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
        let start = Instant::now();
        let greedy_only = batch.items.iter().filter(|w| w.logits).all(|w| {
            requests
                .get(&w.id)
                .is_some_and(|r| r.options.temperature == 0.)
        });
        let result = match backend.score(&batch, greedy_only) {
            Ok(output) => output,
            Err(error) => {
                for (_, r) in requests {
                    if let Some(ack) = r.admitted {
                        let _ = ack.send(Err(Reject::Shutdown));
                    } else {
                        let _ = r.output.try_send(Frame::Failure);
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
        metrics.record_forward(&batch, us);
        if backend.used_wide_prefill() {
            metrics.wide_prefill_batches.fetch_add(1, Relaxed);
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
        scheduler.completed(batch)?;
        for (id, row) in result {
            let state = requests.get_mut(&id).context("unknown logit row")?;
            let token = match row {
                ScoreRow::Logits(values) => sample(&values, &state.options, &mut state.rng)?,
                ScoreRow::Greedy(token) => {
                    ensure!(
                        state.options.temperature == 0.,
                        "device sampling returned a greedy token for a sampled request"
                    );
                    token
                }
            };
            state.generated += 1;
            let mut stop = eos.contains(&token);
            let mut disconnected = state.output.is_closed();
            if !stop
                && !disconnected
                && let Some(piece) = state
                    .decoder
                    .step(token)
                    .map_err(|_| anyhow::anyhow!("decode token failed"))?
            {
                let (text, ended) = state.stop.push(&piece);
                stop = ended;
                disconnected = !state.send_text(text);
            }
            if disconnected || stop || state.generated >= state.options.max_output {
                scheduler.finish(id);
                let state = requests.remove(&id).unwrap();
                let tx = state.output.clone();
                let complete = !disconnected
                    && match state.done(id, if stop { "stop" } else { "length" }) {
                        Ok(ok) => ok,
                        Err(_) => {
                            let _ = tx.try_send(Frame::Failure);
                            false
                        }
                    };
                if complete {
                    metrics.completed.fetch_add(1, Relaxed);
                } else {
                    metrics.failed.fetch_add(1, Relaxed);
                }
            } else {
                scheduler.next_token(id, token)?;
            }
        }
    }
}
