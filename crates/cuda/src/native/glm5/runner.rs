//! Paged text inference with a resident, consecutive layer range per GPU.
use super::{
    super::Gpu,
    edge::{Embedding, Output, OutputWorkspace},
    mtp::{Lesson, Mtp},
    peer::{self, DraftLink, Embeddings},
    rank::{Limits, Rank, Sequence},
    sparse::{self, Precision},
    vision::{self, Encoder},
};
use ampweave_core::{
    ampweave::{
        PAGE,
        vision::{ImageInput, ImageRejection},
    },
    glm5::{Checkpoint, DRAFT_REWIND, draft, placement},
    scheduler::{
        Batch, DraftLane, GenerationRow, InklingPrefixPolicy, PageIds, RequestId, SampledDraft,
        ScoreRow, SnapshotKey, Work,
    },
    transport::{Link, Links, Route},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
};

const PREFIX_SLOTS: usize = InklingPrefixPolicy::Exact.rings();

pub struct Settings {
    pub context: usize,
    pub pool: usize,
    pub slots: usize,
    pub rows: usize,
    pub vram_limit: Option<u64>,
    pub transport: Transport,
    pub draft_snapshot: Option<PathBuf>,
    pub vision: Option<Arc<ampweave_core::glm5::vision::Layout>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    Host,
    P2p,
    Auto,
}

#[derive(Serialize)]
pub struct Residency {
    pub placement: placement::Stage,
    pub available_bytes: u64,
    pub resident_bytes: u64,
    pub peer_outgoing: bool,
}

type Reply<T> = mpsc::Sender<Result<T>>;

enum Value {
    Tokens(Vec<u32>),
    Residual(Vec<f32>),
    Peer(Arc<CudaSlice<f32>>),
    Scores(Vec<ScoreRow>),
}

struct Segment {
    id: RequestId,
    pages: PageIds,
    start: usize,
    len: usize,
    slot: usize,
    checkpoint: Option<usize>,
}

struct EmbedRows {
    id: RequestId,
    position: usize,
    offset: usize,
    len: usize,
}

struct StoredImage {
    positions: Range<usize>,
    values: CudaSlice<u16>,
}

impl StoredImage {
    fn intersection(&self, first: usize, len: usize) -> Option<(Range<usize>, usize)> {
        let start = self.positions.start.max(first);
        let end = self.positions.end.min(first + len);
        (start < end).then(|| {
            (
                start - self.positions.start..end - self.positions.start,
                start - first,
            )
        })
    }
}

struct Turn {
    segments: Vec<Segment>,
    selected: Vec<u32>,
    rows: usize,
    greedy: bool,
}

enum Command {
    Load {
        checkpoint: Arc<Checkpoint>,
        stage: placement::Stage,
        limits: Limits,
        budget: u64,
        scores: usize,
        first: bool,
        last: bool,
        transport: Transport,
        draft_snapshot: Option<PathBuf>,
        vision: Option<Arc<ampweave_core::glm5::vision::Layout>>,
        done: Reply<Residency>,
    },
    Run(Value, Arc<Turn>, Reply<Value>),
    CopyPrefix(usize, usize, Reply<()>),
    Rewind(Vec<(usize, usize)>, Reply<()>),
    Embed(Vec<u32>, Vec<EmbedRows>, bool, Reply<Embeddings>),
    Images(RequestId, Vec<ImageInput>, Reply<()>),
    RetainImages(BTreeSet<RequestId>, Reply<()>),
    Propose(Vec<Segment>, Embeddings, Reply<Vec<Option<u32>>>),
    Teach(Vec<Lesson>, Embeddings, Reply<()>),
    PeerSample(Reply<CudaSlice<f32>>),
    VerifyPeer(CudaSlice<f32>, Reply<()>),
    ResidualSample(u32, Reply<Arc<CudaSlice<f32>>>),
    VerifyResidual(Arc<CudaSlice<f32>>, u32, Reply<()>),
    UseHost(Reply<()>),
    SetLinks(Option<Link>, Option<Link>, Reply<()>),
}

struct Owner {
    tx: Option<mpsc::Sender<Command>>,
    join: Option<JoinHandle<()>>,
    free: u64,
}

impl Owner {
    fn open(uuid: &str, small_matmul_width: usize) -> Result<Self> {
        let uuid = uuid.to_owned();
        let (tx, rx) = mpsc::channel();
        let (ready, opened) = mpsc::channel();
        let join = thread::Builder::new()
            .name("ampweave-glm5-stage".into())
            .spawn(move || {
                let gpu = match (|| -> Result<_> {
                    let mut gpu = Gpu::open_ampweave(&uuid)?;
                    gpu.full_precision_reduction(true)?;
                    gpu.set_small_matmul_width(small_matmul_width)?;
                    let free = gpu.memory()?.0 as u64;
                    Ok((gpu, free))
                })() {
                    Ok((gpu, free)) if ready.send(Ok(free)).is_ok() => gpu,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                    _ => return,
                };
                let mut model: Option<Stage> = None;
                for command in rx {
                    match command {
                        Command::Load {
                            checkpoint,
                            stage,
                            limits,
                            budget,
                            scores,
                            first,
                            last,
                            transport,
                            draft_snapshot,
                            vision,
                            done,
                        } => {
                            let result = Stage::load(
                                &gpu,
                                &checkpoint,
                                stage,
                                limits,
                                budget,
                                scores,
                                first,
                                last,
                                transport,
                                draft_snapshot.as_deref(),
                                vision.as_deref(),
                            );
                            let result = result.map(|(loaded, report)| {
                                model = Some(loaded);
                                report
                            });
                            let _ = done.send(result);
                        }
                        Command::Run(input, turn, done) => {
                            let _ = done.send(
                                model
                                    .as_mut()
                                    .context("GLM5 stage was not loaded")
                                    .and_then(|model| model.run(&gpu, input, &turn)),
                            );
                        }
                        Command::CopyPrefix(from, to, done) => {
                            let _ = done.send(
                                model
                                    .as_mut()
                                    .context("GLM5 stage was not loaded")
                                    .and_then(|model| model.copy_prefix(&gpu, from, to)),
                            );
                        }
                        Command::Rewind(slots, done) => {
                            let result = (|| {
                                let rank = &mut model.as_mut().context("missing GLM5 stage")?.rank;
                                for (from, to) in slots {
                                    rank.copy_recurrent(&gpu, from, to)?;
                                }
                                gpu.synchronize()
                            })();
                            let _ = done.send(result);
                        }
                        Command::Embed(ids, spans, direct, done) => {
                            let _ = done.send(
                                model
                                    .as_mut()
                                    .context("missing GLM5 stage")
                                    .and_then(|model| model.embed(&gpu, &ids, &spans, direct)),
                            );
                        }
                        Command::Images(id, images, done) => {
                            let _ = done.send(
                                model
                                    .as_mut()
                                    .context("missing GLM5 stage")
                                    .and_then(|model| model.images(&gpu, id, images)),
                            );
                        }
                        Command::RetainImages(live, done) => {
                            let _ = done.send(
                                model
                                    .as_mut()
                                    .context("missing GLM5 stage")
                                    .map(|model| model.images.retain(|id, _| live.contains(id))),
                            );
                        }
                        Command::Propose(segments, embeddings, done) => {
                            let result = model
                                .as_mut()
                                .context("missing GLM5 stage")
                                .and_then(|model| model.propose(&gpu, &segments, &embeddings));
                            drop(embeddings);
                            let _ = done.send(result);
                        }
                        Command::Teach(lessons, embeddings, done) => {
                            let result = model
                                .as_mut()
                                .context("missing GLM5 stage")
                                .and_then(|model| model.teach(&gpu, &lessons, &embeddings));
                            drop(embeddings);
                            let _ = done.send(result);
                        }
                        Command::SetLinks(incoming, draft, done) => {
                            let _ = done.send(model.as_mut().context("missing GLM5 stage").map(
                                |stage| {
                                    stage.incoming = incoming;
                                    stage.draft_link.route = draft;
                                },
                            ));
                        }
                        Command::PeerSample(done) => {
                            let _ = done.send(peer::sample(&gpu));
                        }
                        Command::VerifyPeer(remote, done) => {
                            let _ = done.send(peer::verify(&gpu, &remote));
                        }
                        Command::ResidualSample(edge, done) => {
                            let result = (|| {
                                let stage = model.as_mut().context("missing GLM5 stage")?;
                                let buffer = Arc::get_mut(&mut stage.residual)
                                    .context("GLM5 residual is still in use")?;
                                peer::fill_residual(&gpu, buffer, edge)?;
                                Ok(stage.residual.clone())
                            })();
                            let _ = done.send(result);
                        }
                        Command::VerifyResidual(source, edge, done) => {
                            let result = (|| {
                                let stage = model.as_mut().context("missing GLM5 stage")?;
                                let destination = Arc::get_mut(&mut stage.residual)
                                    .context("GLM5 residual is still in use")?;
                                peer::verify_residual(&gpu, &source, destination, edge)
                            })();
                            drop(source);
                            let _ = done.send(result);
                        }
                        Command::UseHost(done) => {
                            let _ = done.send(
                                model
                                    .as_mut()
                                    .context("missing GLM5 stage")
                                    .map(|stage| stage.transport = Transport::Host),
                            );
                        }
                    }
                }
            })?;
        let mut out = Self {
            tx: Some(tx),
            join: Some(join),
            free: 0,
        };
        out.free = opened
            .recv()
            .context("GLM5 GPU owner exited on startup")??;
        Ok(out)
    }

    fn ask<T>(&self, make: impl FnOnce(Reply<T>) -> Command) -> Result<mpsc::Receiver<Result<T>>> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .as_ref()
            .context("GLM5 GPU owner is closed")?
            .send(make(tx))
            .ok()
            .context("GLM5 GPU owner exited")?;
        Ok(rx)
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn verify_owners(owners: &[Owner], allow_host: bool) -> Result<Vec<bool>> {
    owners
        .windows(2)
        .enumerate()
        .map(|(i, pair)| {
            verify_edge(&pair[0], &pair[1], allow_host)
                .with_context(|| format!("verify GLM5 peer edge {i} to {}", i + 1))
        })
        .collect()
}

fn verify_edge(source: &Owner, dest: &Owner, allow_host: bool) -> Result<bool> {
    let sample = source
        .ask(Command::PeerSample)?
        .recv()
        .context("GLM5 source owner exited during peer probe")??;
    match dest
        .ask(|done| Command::VerifyPeer(sample, done))?
        .recv()
        .context("GLM5 destination owner exited during peer probe")?
    {
        Ok(()) => Ok(true),
        Err(e) if allow_host && peer::access_unavailable(&e) => Ok(false),
        Err(e) => Err(e),
    }
}

fn verify_resident_owners(owners: &[Owner], verified: &mut [bool], allow_host: bool) -> Result<()> {
    for (i, pair) in owners.windows(2).enumerate() {
        if !verified[i] {
            continue;
        }
        let edge = u32::try_from(i + 1)?;
        let sample = pair[0]
            .ask(|done| Command::ResidualSample(edge, done))?
            .recv()
            .context("GLM5 source owner exited during resident peer check")??;
        let check = pair[1]
            .ask(|done| Command::VerifyResidual(sample, edge, done))?
            .recv()
            .context("GLM5 destination owner exited during resident peer check")?;
        match check {
            Ok(()) => (),
            Err(e) if allow_host && peer::access_unavailable(&e) => {
                pair[0]
                    .ask(Command::UseHost)?
                    .recv()
                    .context("GLM5 source owner exited during fallback")??;
                verified[i] = false;
            }
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("verify GLM5 resident peer edge {i} to {}", i + 1));
            }
        }
    }
    Ok(())
}

/// Check peer transfer without loading a checkpoint.
pub fn verify_peers(devices: &[String]) -> Result<()> {
    ensure!(
        devices.len() >= 2 && devices.iter().collect::<BTreeSet<_>>().len() == devices.len(),
        "GLM5 peer probe requires distinct GPU UUIDs"
    );
    let owners = devices
        .iter()
        .map(|uuid| Owner::open(uuid, 0))
        .collect::<Result<Vec<_>>>()?;
    verify_owners(&owners, false).map(|_| ())
}

struct Head {
    output: Output,
    workspace: OutputWorkspace,
    logits: CudaSlice<f32>,
    vocab: usize,
    greedy_scores: CudaSlice<f32>,
    greedy_indices: CudaSlice<i32>,
    winners: CudaSlice<i32>,
}

impl Head {
    fn greedy(&mut self, gpu: &Gpu, rows: usize) -> Result<Vec<Option<u32>>> {
        gpu.argmax(
            &self.logits,
            &mut self.greedy_scores,
            &mut self.greedy_indices,
            &mut self.winners,
            (rows, self.vocab),
        )
    }
}

struct Stage {
    rank: Rank,
    embedding: Option<Embedding>,
    lookup: Option<Arc<CudaSlice<u16>>>,
    head: Option<Head>,
    draft: Option<Mtp>,
    vision: Option<Encoder>,
    images: BTreeMap<RequestId, Vec<StoredImage>>,
    image_budget: usize,
    residual: Arc<CudaSlice<f32>>,
    width: usize,
    transport: Transport,
    incoming: Option<Link>,
    draft_link: DraftLink,
}

impl Stage {
    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Gpu,
        pack: &Checkpoint,
        plan: placement::Stage,
        limits: Limits,
        cap: u64,
        scores: usize,
        first: bool,
        last: bool,
        transport: Transport,
        draft_snapshot: Option<&Path>,
        vision_layout: Option<&ampweave_core::glm5::vision::Layout>,
    ) -> Result<(Self, Residency)> {
        let before = gpu.memory()?.0 as u64;
        ensure!(
            plan.estimated_bytes <= before.min(cap),
            "selected GPU no longer fits the GLM5 layer range"
        );
        let width = pack.text.hc_mult * pack.text.hidden_size;
        let vocab = pack.text.vocab_size;
        let staging = gpu.staging_scope();
        let rank = Rank::load(gpu, pack, plan.layers.clone(), limits)?;
        let embedding = first.then(|| Embedding::load(gpu, pack)).transpose()?;
        let lookup = (first && draft_snapshot.is_some())
            .then(|| gpu.zeros(limits.batch_rows * pack.text.hidden_size))
            .transpose()?;
        let head = last
            .then(|| -> Result<_> {
                let output = Output::load(gpu, pack)?;
                let workspace = output.workspace(gpu, scores)?;
                Ok(Head {
                    output,
                    workspace,
                    logits: gpu.zeros(scores * vocab)?,
                    vocab,
                    greedy_scores: gpu.zeros(scores * 32)?,
                    greedy_indices: gpu.zeros(scores * 32)?,
                    winners: gpu.zeros(scores)?,
                })
            })
            .transpose()?;
        let draft = match (head.as_ref(), draft_snapshot) {
            (Some(head), Some(dir)) => Some(Mtp::load(
                gpu,
                &draft::Pack::open(dir, pack)?,
                &head.output,
                limits.page_tokens,
                limits.batch_rows,
                limits.recurrent_slots,
            )?),
            _ => None,
        };
        let vision = vision_layout
            .filter(|layout| !layout.host_encoder)
            .map(|layout| Encoder::load(gpu, pack, layout))
            .transpose()?;
        let residual = Arc::new(gpu.zeros(limits.batch_rows * width)?);
        staging.finish()?;
        gpu.synchronize()?;
        let resident_bytes = before.saturating_sub(gpu.memory()?.0 as u64);
        ensure!(
            resident_bytes <= cap,
            "GLM5 stage allocated {resident_bytes} bytes; GPU budget is {cap} bytes"
        );
        Ok((
            Self {
                rank,
                embedding,
                lookup: lookup.map(Arc::new),
                head,
                draft,
                vision,
                images: BTreeMap::new(),
                image_budget: cap.saturating_sub(resident_bytes).try_into()?,
                residual,
                width,
                transport,
                incoming: None,
                draft_link: DraftLink::default(),
            },
            Residency {
                placement: plan,
                available_bytes: cap,
                resident_bytes,
                peer_outgoing: transport == Transport::P2p,
            },
        ))
    }

    fn run(&mut self, gpu: &Gpu, input: Value, turn: &Turn) -> Result<Value> {
        let elements = turn.rows * self.width;
        let residual = Arc::get_mut(&mut self.residual)
            .context("GLM5 previous peer transfer is still live")?;
        match input {
            Value::Tokens(ids) => {
                let embedding = self.embedding.as_ref().context("missing GLM5 embedding")?;
                embedding.expand(gpu, &ids, residual)?;
                let h = embedding.hidden_size();
                let mut offset = 0;
                for segment in &turn.segments {
                    if let Some(images) = self.images.get(&segment.id) {
                        for image in images {
                            if let Some((from, to)) = image.intersection(segment.start, segment.len)
                            {
                                let source = gpu
                                    .read(&image.values)
                                    .wrapping_byte_add(2 * from.start * h);
                                let dest = gpu
                                    .write(residual)
                                    .wrapping_byte_add(4 * (offset + to) * self.width);
                                vision::expand(gpu, source, dest, from.len(), h, self.width / h)?;
                            }
                        }
                    }
                    offset += segment.len;
                }
            }
            Value::Residual(carry) => {
                let link = self
                    .incoming
                    .as_ref()
                    .context("missing GLM5 residual route")?;
                ensure!(
                    carry.len() == elements && !link.route().is_peer(),
                    "wrong GLM5 residual transfer width"
                );
                gpu.stream.memcpy_htod(&carry, residual)?;
                link.record(elements * size_of::<f32>());
            }
            Value::Peer(carry) => {
                let link = self
                    .incoming
                    .as_ref()
                    .context("missing GLM5 residual route")?;
                ensure!(link.route().is_peer(), "unexpected GLM5 peer residual");
                peer::copy(gpu, &carry, residual, elements)?;
                link.record(elements * size_of::<f32>());
            }
            Value::Scores(_) => anyhow::bail!("scores reached another GLM5 stage"),
        }
        let sequences = turn
            .segments
            .iter()
            .map(|s| Sequence {
                pages: &s.pages,
                base: s.start,
                rows: s.len,
                slot: s.slot,
                reset: s.start == 0,
                checkpoints: s.checkpoint,
            })
            .collect::<Vec<_>>();
        self.rank.forward(gpu, residual, &sequences)?;
        if let Some(head) = &mut self.head {
            if turn.selected.is_empty() {
                gpu.synchronize()?;
                return Ok(Value::Scores(Vec::new()));
            }
            head.output.score(
                gpu,
                &mut head.workspace,
                residual,
                &turn.selected,
                &mut head.logits,
            )?;
            let rows = turn.selected.len();
            return Ok(Value::Scores(if turn.greedy {
                head.greedy(gpu, rows)?
                    .into_iter()
                    .map(ScoreRow::from_pick)
                    .collect()
            } else {
                gpu.download_prefix(&head.logits, rows * head.vocab)?
                    .chunks_exact(head.vocab)
                    .map(|row| ScoreRow::Logits(row.to_vec()))
                    .collect()
            }));
        }
        match self.transport {
            Transport::Host => Ok(Value::Residual(gpu.download_prefix(residual, elements)?)),
            Transport::P2p => {
                gpu.synchronize()?;
                Ok(Value::Peer(self.residual.clone()))
            }
            Transport::Auto => anyhow::bail!("unresolved GLM5 transport"),
        }
    }

    fn copy_prefix(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        self.rank.restore_prefix(gpu, from, to)?;
        if let Some(draft) = &mut self.draft {
            draft.restore(gpu, from, to)?;
        }
        gpu.synchronize()
    }

    fn embed(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        spans: &[EmbedRows],
        direct: bool,
    ) -> Result<Embeddings> {
        let shared = self
            .lookup
            .as_mut()
            .context("GLM5 draft embedding workspace is missing")?;
        let lookup = Arc::get_mut(shared).context("GLM5 draft embeddings still exported")?;
        let embedding = self.embedding.as_ref().context("missing GLM5 embedding")?;
        embedding.lookup(gpu, ids, lookup)?;
        let h = embedding.hidden_size();
        for span in spans {
            if let Some(images) = self.images.get(&span.id) {
                for image in images {
                    if let Some((from, to)) = image.intersection(span.position, span.len) {
                        let begin = (span.offset + to) * h;
                        gpu.stream.memcpy_dtod(
                            &image.values.slice(from.start * h..from.end * h),
                            &mut lookup.slice_mut(begin..begin + from.len() * h),
                        )?;
                    }
                }
            }
        }
        let words = ids.len() * h;
        if direct {
            Ok(Embeddings::Peer(shared.clone(), words))
        } else {
            Ok(Embeddings::Host(gpu.download_prefix(lookup, words)?))
        }
    }

    fn images(&mut self, gpu: &Gpu, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        ensure!(
            !self.images.contains_key(&id),
            "duplicate GLM5 image request"
        );
        let mut used = self
            .images
            .values()
            .flatten()
            .map(|image| 2 * image.values.len())
            .sum::<usize>();
        let mut stored = Vec::with_capacity(images.len());
        for image in images {
            let available = self.image_budget.saturating_sub(used);
            let values = if let Some(encoder) = self.vision.as_ref() {
                encoder.encode(gpu, &image, available)?
            } else {
                let host = image.embeddings.ok_or(ImageRejection::Unsupported)?;
                let width = self
                    .embedding
                    .as_ref()
                    .context("vision on a non-input stage")?
                    .hidden_size();
                ensure!(
                    image.patches.is_empty() && host.len() == image.tokens * width,
                    "invalid GLM5 host image span"
                );
                if host.len() * 2 > available.min(gpu.memory()?.0) {
                    return Err(ImageRejection::DeviceMemory.into());
                }
                gpu.upload(&host)?
            };
            used += 2 * values.len();
            stored.push(StoredImage {
                positions: image.first_token..image.first_token + image.tokens,
                values,
            });
        }
        gpu.synchronize()?;
        self.images.insert(id, stored);
        Ok(())
    }

    fn propose(
        &mut self,
        gpu: &Gpu,
        segments: &[Segment],
        embeddings: &Embeddings,
    ) -> Result<Vec<Option<u32>>> {
        let draft = self.draft.as_mut().context("GLM5 draft is missing")?;
        let head = self.head.as_mut().context("GLM5 head is missing")?;
        let sequences = segments
            .iter()
            .map(|s| sparse::Sequence {
                pages: &s.pages,
                base: s.start,
                rows: 1,
                slot: s.slot,
                reset: false,
            })
            .collect::<Vec<_>>();
        let normalized = draft.propose(gpu, &sequences, embeddings, &mut self.draft_link)?;
        head.output.score_normalized(
            gpu,
            &mut head.workspace,
            normalized,
            &mut head.logits,
            segments.len(),
        )?;
        head.greedy(gpu, segments.len())
    }

    fn teach(&mut self, gpu: &Gpu, lessons: &[Lesson], embeddings: &Embeddings) -> Result<()> {
        let draft = self.draft.as_mut().context("GLM5 draft is missing")?;
        let head = self.head.as_ref().context("GLM5 head is missing")?;
        draft.teach(
            gpu,
            &head.output,
            &self.residual,
            lessons,
            embeddings,
            &mut self.draft_link,
        )?;
        gpu.synchronize()
    }
}

pub struct Runner {
    owners: Vec<Owner>,
    active: BTreeMap<RequestId, (usize, usize)>,
    saved: BTreeMap<SnapshotKey, usize>,
    settings: Settings,
    links: Links,
    pub residency: Vec<Residency>,
}

impl Runner {
    pub fn load(devices: &[String], pack: Checkpoint, settings: Settings) -> Result<Self> {
        Self::load_with_pool_sizing(devices, pack, settings, false)
    }

    pub fn load_with_pool_sizing(
        devices: &[String],
        pack: Checkpoint,
        mut settings: Settings,
        auto_kv: bool,
    ) -> Result<Self> {
        // Target-only decode and verification use the same tile at every
        // allowed decode batch size. Allow two rows per request.
        let width = if settings.slots <= 4 { 8 } else { 16 };
        settings.rows = settings.rows.max(width);
        Self::load_planned(devices, pack, settings, width, auto_kv)
    }

    pub fn kv_tokens(&self) -> usize {
        self.settings.pool
    }

    /// Run a shape-parity comparison without altering the serving defaults.
    pub fn load_with_small_matmul_width(
        devices: &[String],
        pack: Checkpoint,
        settings: Settings,
        small_matmul_width: usize,
    ) -> Result<Self> {
        Self::load_planned(devices, pack, settings, small_matmul_width, false)
    }

    fn load_planned(
        devices: &[String],
        pack: Checkpoint,
        mut settings: Settings,
        small_matmul_width: usize,
        auto_kv: bool,
    ) -> Result<Self> {
        let text = &pack.text;
        ensure!(
            !devices.is_empty()
                && devices.len() <= text.num_hidden_layers
                && devices.iter().collect::<BTreeSet<_>>().len() == devices.len()
                && (1..=4096).contains(&settings.rows)
                && small_matmul_width <= settings.rows
                && (1..=8).contains(&settings.slots)
                && (1..=8).contains(&text.hc_mult)
                && (1..=text.max_position_embeddings).contains(&settings.context)
                && settings.context <= settings.pool,
            "invalid GLM5 serving limits"
        );
        let mut limits = Limits {
            batch_rows: settings.rows,
            page_tokens: settings.pool,
            recurrent_slots: settings.slots
                + PREFIX_SLOTS
                + settings.slots * usize::from(settings.draft_snapshot.is_some()),
            cache_precision: Precision::Q8,
            packed_projections: false,
        };
        let draft_bytes = settings
            .draft_snapshot
            .as_ref()
            .map(|dir| -> Result<u64> {
                let draft = draft::Pack::open(dir, &pack)?;
                let index = text.index_head_dim as u64;
                let group = text.index_kpool as u64;
                let cache =
                    limits.recurrent_slots as u64 * (group + DRAFT_REWIND as u64 - 1) * 4 * index;
                Ok(draft.payload_bytes()
                    + cache
                    + (256 << 20)
                    + 256 * text.hidden_size as u64 * settings.rows as u64)
            })
            .transpose()?
            .unwrap_or(0);
        let mut owners = Vec::new();
        for uuid in devices {
            owners.push(Owner::open(uuid, small_matmul_width)?);
        }
        let allow_host = settings.transport == Transport::Auto;
        let mut verified = if settings.transport == Transport::Host {
            vec![false; owners.len() - 1]
        } else {
            verify_owners(&owners, allow_host)?
        };
        let capacities = owners
            .iter()
            .enumerate()
            .map(|(i, owner)| {
                let available = owner.free.min(settings.vram_limit.unwrap_or(u64::MAX));
                let last = i + 1 == devices.len();
                let mut fixed = working_reserve(&pack, settings.rows, i == 0, last)?;
                if i == 0
                    && let Some(vision) = &settings.vision
                {
                    if !vision.host_encoder {
                        fixed += vision.indexed_bytes;
                    }
                    fixed += (vision.processor.max_tokens() * text.hidden_size * settings.slots * 2)
                        as u64;
                }
                if last {
                    fixed += draft_bytes;
                }
                Ok(placement::Budget { available, fixed })
            })
            .collect::<Result<Vec<_>>>()?;
        let states = |slots: usize| {
            PREFIX_SLOTS + slots * (1 + usize::from(settings.draft_snapshot.is_some()))
        };
        let trial = |pool: usize, slots: usize| -> Result<_> {
            let trunk = placement::estimate_trunk(&pack, pool, states(slots), true)?;
            let mut budgets = capacities.clone();
            if let Some(vision) = &settings.vision {
                budgets[0].fixed -= (vision.processor.max_tokens()
                    * text.hidden_size
                    * (settings.slots - slots)
                    * 2) as u64;
            }
            if settings.draft_snapshot.is_some() {
                // The MTP head owns its own sparse cache on the last rank.
                let rank = text.kv_lora_rank as u64;
                let cache = pool as u64 * (rank + rank / 16)
                    + (pool / text.index_kpool) as u64 * 2 * text.index_head_dim as u64;
                let unused = (limits.recurrent_slots - states(slots)) as u64
                    * (text.index_kpool as u64 + DRAFT_REWIND as u64 - 1)
                    * 4
                    * text.index_head_dim as u64;
                let last = budgets.last_mut().unwrap();
                last.fixed = last.fixed - unused + cache;
            }
            placement::partition(&trunk, &budgets)
        };
        let (pool, slots, plan) = if auto_kv {
            let tiers = ampweave_core::scheduler::kv_slot_thresholds()?;
            ampweave_core::scheduler::size_slot_pool(
                settings.slots,
                settings.pool,
                tiers.as_deref(),
                |slots| placement::largest_pool(settings.pool, |pool| trial(pool, slots)),
            )?
        } else {
            (
                settings.pool,
                settings.slots,
                trial(settings.pool, settings.slots)?,
            )
        };
        limits.recurrent_slots = states(slots);
        settings.slots = slots;
        settings.pool = pool;
        limits.page_tokens = pool;
        let pack = Arc::new(pack);
        let completions = owners
            .iter()
            .zip(plan)
            .zip(capacities)
            .enumerate()
            .map(|(i, ((owner, stage), cap))| {
                owner.ask(|done| Command::Load {
                    checkpoint: pack.clone(),
                    stage,
                    limits,
                    budget: cap.available,
                    scores: settings.slots * (1 + usize::from(settings.draft_snapshot.is_some())),
                    first: i == 0,
                    last: i + 1 == devices.len(),
                    transport: if verified.get(i) == Some(&true) {
                        Transport::P2p
                    } else {
                        Transport::Host
                    },
                    draft_snapshot: settings.draft_snapshot.clone(),
                    vision: if i == 0 {
                        settings.vision.clone()
                    } else {
                        None
                    },
                    done,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut residency = completions
            .into_iter()
            .enumerate()
            .map(|(i, done)| {
                done.recv()
                    .context("GLM5 owner exited during load")?
                    .with_context(|| format!("load GLM5 stage {i}"))
            })
            .collect::<Result<Vec<_>>>()?;
        if settings.transport != Transport::Host {
            verify_resident_owners(&owners, &mut verified, allow_host)?;
            for (stage, &peer) in residency.iter_mut().zip(&verified) {
                stage.peer_outgoing = peer;
            }
        }
        let route = |direct| {
            if direct {
                Route::Peer
            } else if allow_host {
                Route::HostFallback
            } else {
                Route::Host
            }
        };
        let last = owners.len() - 1;
        let mut routes = verified
            .into_iter()
            .enumerate()
            .map(|(src, direct)| ((src, src + 1), route(direct)))
            .collect::<BTreeMap<_, _>>();
        if last > 1 && settings.draft_snapshot.is_some() {
            let direct = settings.transport != Transport::Host
                && verify_edge(&owners[0], &owners[last], allow_host)
                    .context("verify GLM5 draft embedding edge")?;
            routes.insert((0, last), route(direct));
        }
        let links = Links::new(routes);
        for (index, owner) in owners.iter().enumerate() {
            owner
                .ask(|done| {
                    Command::SetLinks(
                        index
                            .checked_sub(1)
                            .and_then(|src| links.get(src, index))
                            .cloned(),
                        if index == last && settings.draft_snapshot.is_some() {
                            links.get(0, index).cloned()
                        } else {
                            None
                        },
                        done,
                    )
                })?
                .recv()
                .context("GLM5 owner exited while binding routes")??;
        }
        Ok(Self {
            owners,
            active: BTreeMap::new(),
            saved: BTreeMap::new(),
            settings,
            links,
            residency,
        })
    }

    pub fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        let before = self.active.len();
        self.active.retain(|id, _| live.contains(id));
        if self.settings.vision.is_some() && self.active.len() != before {
            self.owners[0]
                .ask(|done| Command::RetainImages(live.iter().copied().collect(), done))?
                .recv()
                .context("GLM5 image owner exited during slot release")??;
        }
        for &id in live {
            if !self.active.contains_key(&id) {
                let slot = (0..self.settings.slots)
                    .find(|i| !self.active.values().any(|&(slot, _)| slot == *i))
                    .context("no GLM5 recurrent slot")?;
                self.active.insert(id, (slot, 0));
            }
        }
        for &(id, key) in restore {
            let from = *self.saved.get(&key).context("missing GLM5 prefix state")?;
            let &(to, cursor) = self.active.get(&id).context("missing GLM5 request")?;
            ensure!(cursor == 0, "GLM5 restore requires a new slot");
            self.copy(from, to)?;
            self.active.insert(id, (to, key.tokens));
        }
        self.saved.retain(|key, _| retained.contains(key));
        Ok(())
    }

    fn copy(&self, from: usize, to: usize) -> Result<()> {
        let replies = self
            .owners
            .iter()
            .map(|owner| owner.ask(|done| Command::CopyPrefix(from, to, done)))
            .collect::<Result<Vec<_>>>()?;
        for reply in replies {
            reply
                .recv()
                .context("GLM5 owner exited during state copy")??;
        }
        Ok(())
    }

    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<()> {
        let &(from, cursor) = self
            .active
            .get(&key.request)
            .context("missing GLM5 snapshot owner")?;
        ensure!(
            key.tokens > 0 && key.tokens == cursor && cursor.is_multiple_of(PAGE),
            "invalid GLM5 prefix boundary"
        );
        let to = (self.settings.slots..self.settings.slots + PREFIX_SLOTS)
            .find(|i| !self.saved.values().any(|n| n == i))
            .context("no GLM5 saved state slot")?;
        self.copy(from, to)?;
        self.saved.insert(key, to);
        Ok(())
    }

    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.score_draft(batch, false, &[])?
            .into_iter()
            .map(|(id, row)| match row {
                GenerationRow::Single(ScoreRow::Logits(logits)) => Ok((id, logits)),
                _ => anyhow::bail!("GLM5 returned a token for an unsampled forward"),
            })
            .collect()
    }

    pub fn draft_depth(&self) -> usize {
        usize::from(self.settings.draft_snapshot.is_some())
    }

    pub fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        if images.is_empty() {
            return Ok(());
        }
        ensure!(
            self.active.contains_key(&id),
            "image upload needs an admitted GLM5 slot"
        );
        self.owners[0]
            .ask(|done| Command::Images(id, images, done))?
            .recv()
            .context("GLM5 image owner exited during encode")?
    }

    pub fn transport_links(&self) -> &Links {
        &self.links
    }

    fn embed(&self, ids: Vec<u32>, spans: Vec<EmbedRows>) -> Result<Embeddings> {
        if ids.is_empty() {
            return Ok(Embeddings::Host(Vec::new()));
        }
        let direct = self
            .links
            .get(0, self.owners.len() - 1)
            .is_some_and(|link| link.route().is_peer());
        self.owners[0]
            .ask(|done| Command::Embed(ids, spans, direct, done))?
            .recv()
            .context("GLM5 embedding owner exited")?
    }

    pub fn score_draft(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        ensure!(
            limits.is_empty()
                || (greedy && self.draft_depth() == 1 && limits.len() == batch.items.len()),
            "invalid GLM5 draft limits"
        );
        if batch.items.len() <= 1 || batch.items.iter().all(|item| !item.prefill) {
            return self.score_turn(&batch.items, greedy, limits, None);
        }
        // Do not change the decode tile, or a request's prompt projections,
        // just because another request reaches prefill on this scheduler turn.
        let mut answers = Vec::new();
        let mut offset = 0;
        for items in batch
            .items
            .chunk_by(|left, right| !left.prefill && !right.prefill)
        {
            let end = offset + items.len();
            let depths = limits.get(offset..end).unwrap_or(&[]);
            answers.extend(self.score_turn(items, greedy, depths, None)?);
            offset = end;
        }
        Ok(answers)
    }

    pub fn score_sampled(
        &mut self,
        batch: &Batch,
        limits: &[usize],
        sampling: SampledDraft<'_>,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        if !limits.iter().any(|&limit| limit > 0) {
            return self.score_draft(batch, false, &[]);
        }
        ensure!(
            self.draft_depth() == 1
                && limits.len() == batch.items.len()
                && sampling.lanes.len() == limits.len()
                && batch.items.iter().all(|w| !w.prefill)
                && limits
                    .iter()
                    .zip(sampling.lanes)
                    .all(|(&n, &lane)| n == 0 || (n == 1 && lane)),
            "invalid sampled GLM5 draft limits"
        );
        self.score_turn(&batch.items, false, limits, Some(sampling))
    }

    fn score_turn(
        &mut self,
        items: &[Work],
        greedy: bool,
        limits: &[usize],
        mut sampling: Option<SampledDraft<'_>>,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        let mut proposal_segments = Vec::new();
        let mut proposal_inputs = Vec::new();
        let mut proposal_items = Vec::new();
        for (index, item) in items.iter().enumerate() {
            let &(slot, cursor) = self
                .active
                .get(&item.id)
                .context("no GLM5 state for scheduled request")?;
            let len = item.tokens.len();
            ensure!(
                cursor == item.start_pos
                    && len > 0
                    && cursor
                        .checked_add(len)
                        .is_some_and(|n| n <= self.settings.context),
                "GLM5 work is out of sequence"
            );
            if limits.get(index) == Some(&1) {
                ensure!(
                    item.logits
                        && !item.prefill
                        && !item.save_state
                        && len == 1
                        && cursor > 0
                        && cursor + 1 < self.settings.context
                        && (cursor + 1).div_ceil(PAGE) == (cursor + 2).div_ceil(PAGE),
                    "GLM5 proposal exceeds its owned page or decode capacity"
                );
                proposal_items.push(index);
                proposal_inputs.push(item.tokens[0]);
                proposal_segments.push(Segment {
                    id: item.id,
                    pages: item.pages.clone(),
                    start: cursor,
                    len,
                    slot,
                    checkpoint: None,
                });
            }
        }
        let last = self.owners.last().context("missing GLM5 output stage")?;
        let mut proposals = vec![None; items.len()];
        if !proposal_items.is_empty() {
            // Proposals are made for generated tokens, past the input images.
            let embeddings = self.embed(proposal_inputs, Vec::new())?;
            let picked = last
                .ask(|done| Command::Propose(proposal_segments, embeddings, done))?
                .recv()
                .context("GLM5 owner exited during MTP proposal")??;
            ensure!(
                picked.len() == proposal_items.len(),
                "wrong GLM5 proposal count"
            );
            for (i, token) in proposal_items.into_iter().zip(picked) {
                proposals[i] = token;
            }
        }

        let mut tokens = Vec::new();
        let mut segments = Vec::with_capacity(items.len());
        let mut selected = Vec::new();
        let backup = self.settings.slots + PREFIX_SLOTS;
        for (item, &proposal) in items.iter().zip(&proposals) {
            let (slot, cursor) = self.active[&item.id];
            tokens.extend_from_slice(&item.tokens);
            if item.logits {
                selected.push((tokens.len() - 1).try_into()?);
            }
            if let Some(token) = proposal {
                tokens.push(token);
                selected.push((tokens.len() - 1).try_into()?);
            }
            segments.push(Segment {
                id: item.id,
                pages: item.pages.clone(),
                start: cursor,
                len: item.tokens.len() + usize::from(proposal.is_some()),
                slot,
                checkpoint: proposal.map(|_| backup + slot),
            });
        }
        ensure!(
            (1..=self.settings.rows).contains(&tokens.len()),
            "GLM5 scheduled batch exceeds row capacity"
        );
        let turn = Arc::new(Turn {
            rows: tokens.len(),
            segments,
            selected,
            greedy,
        });
        let mut value = Value::Tokens(tokens);
        for owner in &self.owners {
            let reply = owner.ask(|done| Command::Run(value, turn.clone(), done))?;
            value = reply.recv().context("GLM5 owner exited during forward")??;
        }
        let Value::Scores(scores) = value else {
            anyhow::bail!("GLM5 has no output stage")
        };
        ensure!(
            turn.selected.len() == scores.len(),
            "GLM5 returned the wrong number of score rows"
        );
        let mut scores = scores.into_iter();
        let mut output = Vec::new();
        let mut rewind = Vec::new();
        let mut lessons = Vec::new();
        let mut teach_ids = Vec::new();
        let mut teach_spans = Vec::new();
        let mut row = 0;
        let mut committed = Vec::with_capacity(items.len());
        for (index, ((item, seg), proposal)) in
            items.iter().zip(&turn.segments).zip(proposals).enumerate()
        {
            let mut count = item.tokens.len();
            if item.logits {
                let target = scores.next().context("missing GLM5 score")?;
                let generation = if let Some(proposal) = proposal {
                    let pick = |row| match row {
                        ScoreRow::Greedy(id) => Ok(Some(id)),
                        ScoreRow::Invalid => Ok(None),
                        ScoreRow::Logits(_) => {
                            anyhow::bail!("GLM5 draft requires greedy target results")
                        }
                    };
                    let next = scores.next().context("missing GLM5 verification score")?;
                    let (generation, used) = if let Some(sampling) = &mut sampling {
                        let (ScoreRow::Logits(first), ScoreRow::Logits(bonus)) = (target, next)
                        else {
                            anyhow::bail!("missing GLM5 target distributions");
                        };
                        // The request sampler consumes the bonus row only on a match.
                        (sampling.verify)(&[DraftLane {
                            index,
                            proposals: &[proposal],
                            scores: &[&first, &bonus],
                        }])?
                        .pop()
                        .context("missing GLM5 sample result")?
                    } else {
                        GenerationRow::verify_greedy(&[proposal], &[pick(target)?, pick(next)?])?
                    };
                    count = used;
                    if count == 1 {
                        // Sparse KV is addressed by logical length and will overwrite
                        // the rejected tail; only the recurrent state must rewind.
                        rewind.push((backup + seg.slot, seg.slot));
                    }
                    generation
                } else {
                    if matches!(target, ScoreRow::Invalid) {
                        count = 0;
                    }
                    GenerationRow::Single(target)
                };
                output.push((item.id, generation));
            }
            if count != 0 && self.draft_depth() != 0 {
                let skip = usize::from(proposal.is_some());
                if self.settings.vision.is_some() && item.prefill {
                    teach_spans.push(EmbedRows {
                        id: item.id,
                        position: seg.start + skip,
                        offset: teach_ids.len(),
                        len: count - skip,
                    });
                }
                teach_ids.extend_from_slice(&item.tokens[skip..]);
                if count > item.tokens.len() {
                    teach_ids.push(proposal.context("missing accepted GLM5 proposal")?);
                }
                lessons.push(Lesson {
                    rows: row..row + count,
                    position: seg.start,
                    slot: seg.slot,
                    pages: seg.pages.clone(),
                    skip,
                });
            }
            committed.push(count);
            row += seg.len;
        }
        if !rewind.is_empty() {
            let acknowledgements = self
                .owners
                .iter()
                .map(|owner| owner.ask(|done| Command::Rewind(rewind.clone(), done)))
                .collect::<Result<Vec<_>>>()?;
            for ack in acknowledgements {
                ack.recv().context("GLM5 owner exited during rewind")??;
            }
        }
        if !lessons.is_empty() {
            let embeddings = self.embed(teach_ids, teach_spans)?;
            last.ask(|done| Command::Teach(lessons, embeddings, done))?
                .recv()
                .context("GLM5 owner exited during draft teaching")??;
        }
        for (item, count) in items.iter().zip(committed) {
            if count == 0 {
                continue;
            }
            self.active
                .get_mut(&item.id)
                .context("missing GLM5 request after forward")?
                .1 += count;
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
        }
        Ok(output)
    }

    pub fn warmup(&mut self, token: u32) -> Result<()> {
        self.schedule(&[0], &[], &[])?;
        self.forward(&Batch {
            epoch: 0,
            items: vec![Work {
                id: 0,
                start_pos: 0,
                tokens: vec![token],
                pages: vec![0].into(),
                logits: true,
                prefill: true,
                save_state: false,
            }],
        })?;
        self.schedule(&[], &[], &[])
    }
}

// Placement allowance for shared projection/attention/expert workspaces.
// Actual residency is measured after allocation, including allocator rounding.
fn working_reserve(pack: &Checkpoint, rows: usize, first: bool, last: bool) -> Result<u64> {
    let t = &pack.text;
    let widths = t.hidden_size as u64 * (t.hc_mult as u64 + 8) * 4
        + 8 * t.num_attention_heads as u64 * t.kv_lora_rank as u64
        + 12 * t.num_experts_per_tok as u64 * t.hidden_size as u64;
    let mut bytes = (1536 << 20) + widths * rows as u64;
    let tied_head = last
        && t.tie_word_embeddings
        && !pack.weights.tensors.contains_key("lm_head.weight")
        && !pack.weights.tensors.contains_key("lm_head.trellis");
    if first {
        bytes += 2 * t.hidden_size as u64 * t.vocab_size as u64;
    }
    if tied_head {
        bytes += 2 * t.hidden_size as u64 * t.vocab_size as u64;
    }
    if last {
        bytes += 4 * t.hidden_size as u64;
        bytes += pack
            .weights
            .tensors
            .range("lm_head.".to_string()..)
            .take_while(|(name, _)| name.starts_with("lm_head."))
            .map(|(_, weight)| weight.byte_len())
            .sum::<u64>();
        bytes += 16 * t.vocab_size as u64 * 8;
    }
    Ok(bytes)
}
