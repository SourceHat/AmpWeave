//! A MiMo layer range with the checkpoint's input and output projections.
use super::{
    Checkpoint, Gpu,
    draft::{Lesson, Resident},
    rank::{Limits, Rank},
    vision,
};
use crate::native::glm5::{
    edge::{Embedding, Output, OutputWorkspace},
    peer::{self, DraftLink, Embeddings},
};
use ampweave_core::{
    ampweave::vision::{ImageInput, ImageRejection},
    glm5::placement::{self, Budget},
    mimo::vision::Layout,
    scheduler::{GenerationRow, ScoreRow},
    transport::Link,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{collections::BTreeMap, ops::Range, sync::Arc};

const INPUT: &str = "model.embed_tokens.weight";
const NORM: &str = "model.norm.weight";

/// The caller supplies per-device budgets, including workspace bytes.
/// Embedding and vocabulary weights are charged only to their owner rank.
pub fn plan(
    pack: &Checkpoint,
    limits: Limits,
    devices: &[Budget],
) -> Result<Vec<placement::Stage>> {
    plan_with_vision(pack, limits, devices, None)
}

pub(super) fn plan_with_vision(
    pack: &Checkpoint,
    limits: Limits,
    devices: &[Budget],
    vision: Option<&Layout>,
) -> Result<Vec<placement::Stage>> {
    ensure!(
        !devices.is_empty(),
        "MiMo needs at least one selected device"
    );
    let mut devices = devices.to_vec();
    let input = pack.weights.tensor(INPUT)?.byte_len();
    let head = pack
        .weights
        .tensors
        .range("lm_head.".to_owned()..)
        .take_while(|(name, _)| name.starts_with("lm_head."))
        .map(|(_, t)| t.byte_len())
        .sum::<u64>();
    let draft = if limits.draft {
        pack.layout.first_draft_bytes(limits.state_slots)?
    } else {
        0
    };
    let last = devices.len() - 1;
    devices[0].fixed = devices[0]
        .fixed
        .checked_add(input)
        .and_then(|n| {
            n.checked_add(
                vision
                    .filter(|l| !l.host_encoder)
                    .map_or(0, |l| l.weight_bytes),
            )
        })
        .context("MiMo input budget overflow")?;
    devices[last].fixed = devices[last]
        .fixed
        .checked_add(head + 4 * pack.layout.hidden_size as u64)
        .and_then(|b| b.checked_add(draft))
        .context("MiMo output budget overflow")?;
    placement::partition(
        &pack
            .layout
            .trunk_bytes(limits.pool_tokens, limits.state_slots)?,
        &devices,
    )
    .context("place MiMo trunk")
}

pub enum Value {
    Tokens(Vec<u32>),
    Residual(Vec<f32>),
    PeerResidual(Arc<CudaSlice<f32>>),
    Score(GenerationRow),
    Done,
}

#[derive(Clone)]
pub struct Work {
    pub slot: usize,
    pub base: usize,
    pub rows: usize,
    pub pages: Vec<u32>,
    pub logits: bool,
}

pub(super) struct Turn {
    pub work: Work,
    pub greedy: bool,
    pub proposal: Option<u32>,
    pub embeddings: Embeddings,
}

struct Head {
    output: Output,
    workspace: OutputWorkspace,
    logits: CudaSlice<f32>,
    vocab: usize,
    greedy_scores: CudaSlice<f32>,
    greedy_indices: CudaSlice<i32>,
    winners: CudaSlice<i32>,
    draft: Option<Resident>,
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

pub struct Stage {
    rank: Rank,
    embedding: Option<Embedding>,
    lookup: Option<Arc<CudaSlice<u16>>>,
    head: Option<Head>,
    vision: Option<vision::Encoder>,
    host_vision: bool,
    images: BTreeMap<usize, Vec<StoredImage>>,
    pub(super) image_budget: usize,
    residual: Arc<CudaSlice<f32>>,
    pub(super) incoming: Option<Link>,
    pub(super) outgoing: Option<Link>,
    pub(super) draft_link: DraftLink,
    residual_handoff: Option<peer::Handoff>,
    hidden: usize,
    gpu: Gpu,
}

struct StoredImage {
    span: Range<usize>,
    values: CudaSlice<u16>,
}

impl StoredImage {
    fn overlap(&self, base: usize, rows: usize) -> Option<(Range<usize>, usize)> {
        let from = self.span.start.max(base);
        let to = self.span.end.min(base + rows);
        (from < to).then(|| (from - self.span.start..to - self.span.start, from - base))
    }
}

impl Stage {
    /// Load only the layers assigned to this CUDA context, plus its edge if any.
    pub(super) fn load(
        gpu: Gpu,
        pack: &Checkpoint,
        layers: Range<usize>,
        limits: Limits,
        vision: Option<&Layout>,
    ) -> Result<Self> {
        let l = &pack.layout;
        let first = layers.start == 0;
        let last = layers.end == l.text.len();
        let staging = gpu.staging_scope();
        let rank = Rank::load(&gpu, pack, layers, limits)?;
        let embedding = first
            .then(|| {
                Embedding::load_single_stream(
                    &gpu,
                    &pack.weights,
                    INPUT,
                    l.hidden_size,
                    l.vocab_size,
                )
            })
            .transpose()?;
        let head = last
            .then(|| {
                let output = Output::load_single_stream(
                    &gpu,
                    &pack.weights,
                    NORM,
                    l.hidden_size,
                    l.vocab_size,
                    l.rms_norm_eps,
                )?;
                let rows = 1 + usize::from(limits.draft);
                let workspace = output.workspace(&gpu, rows)?;
                let logits = gpu.zeros(l.vocab_size * rows)?;
                let draft = limits
                    .draft
                    .then(|| Resident::load(&gpu, pack, &output, limits))
                    .transpose()?;
                Ok::<_, anyhow::Error>(Head {
                    output,
                    workspace,
                    logits,
                    vocab: l.vocab_size,
                    greedy_scores: gpu.zeros(rows * 32)?,
                    greedy_indices: gpu.zeros(rows * 32)?,
                    winners: gpu.zeros(rows)?,
                    draft,
                })
            })
            .transpose()?;
        let lookup = (first && limits.draft)
            .then(|| gpu.zeros(limits.rows * l.hidden_size))
            .transpose()?;
        let residual = gpu.zeros(limits.rows * l.hidden_size)?;
        let host_vision = vision.is_some_and(|layout| layout.host_encoder);
        let vision = vision
            .filter(|layout| !layout.host_encoder)
            .map(|layout| vision::Encoder::load(&gpu, pack, layout))
            .transpose()?;
        staging.finish()?;
        gpu.synchronize()?;
        Ok(Self {
            gpu,
            rank,
            residual: Arc::new(residual),
            embedding,
            lookup: lookup.map(Arc::new),
            head,
            vision,
            host_vision,
            images: BTreeMap::new(),
            image_budget: 0,
            hidden: l.hidden_size,
            incoming: None,
            outgoing: None,
            draft_link: DraftLink::default(),
            residual_handoff: None,
        })
    }

    pub fn free_bytes(&self) -> Result<u64> {
        Ok(self.gpu.memory()?.0 as u64)
    }

    pub(super) fn forward(&mut self, value: Value, turn: &Turn) -> Result<Value> {
        let g = &self.gpu;
        let work = &turn.work;
        let n = work
            .rows
            .checked_mul(self.hidden)
            .context("MiMo residual overflow")?;
        ensure!(
            n > 0 && n <= self.residual.len(),
            "MiMo transfer exceeds the arena"
        );
        let residual = Arc::get_mut(&mut self.residual).context("MiMo residual still exported")?;
        match value {
            Value::Tokens(ids) if ids.len() == work.rows => {
                self.embedding
                    .as_ref()
                    .context("MiMo input stage is missing")?
                    .expand(g, &ids, residual)?;
                if let Some(images) = self.images.get(&work.slot) {
                    let h = self.hidden;
                    for img in images {
                        if let Some((from, at)) = img.overlap(work.base, work.rows) {
                            vision::expand(
                                g,
                                g.read(&img.values).wrapping_byte_add(2 * from.start * h),
                                g.write(residual).wrapping_byte_add(4 * at * h),
                                from.len(),
                                h,
                            )?;
                        }
                    }
                }
            }
            Value::Residual(data) if self.embedding.is_none() && data.len() == n => {
                let link = self
                    .incoming
                    .as_ref()
                    .context("missing MiMo residual link")?;
                ensure!(!link.route().is_peer(), "unexpected MiMo host residual");
                g.stream.memcpy_htod(&data, residual)?;
                link.record(n * size_of::<f32>());
            }
            Value::PeerResidual(data) if self.embedding.is_none() => {
                let link = self
                    .incoming
                    .as_ref()
                    .context("missing MiMo residual link")?;
                ensure!(link.route().is_peer(), "unexpected MiMo peer residual");
                peer::handoff(&mut self.residual_handoff, data.stream(), g)?
                    .copy(g, &data, residual, n)?;
                link.record(n * size_of::<f32>());
            }
            _ => anyhow::bail!("unexpected MiMo rank input"),
        }
        self.rank
            .forward(g, residual, work.slot, work.base, work.rows, &work.pages)?;
        if let Some(h) = &mut self.head {
            let mut committed = work.rows;
            let out = if work.logits {
                let score_rows = 1 + usize::from(turn.proposal.is_some());
                let select = ((work.rows - score_rows)..work.rows)
                    .map(u32::try_from)
                    .collect::<Result<Vec<_>, _>>()?;
                h.output
                    .score(g, &mut h.workspace, residual, &select, &mut h.logits)?;
                let row = if turn.greedy {
                    let ids = h.greedy(g, score_rows)?;
                    let (row, used) = GenerationRow::verify_greedy(turn.proposal.as_slice(), &ids)?;
                    // A rejected tail is outside the next query's history.
                    committed = if turn.proposal.is_some() || used == 0 {
                        used
                    } else {
                        work.rows
                    };
                    row
                } else {
                    GenerationRow::Single(ScoreRow::Logits(g.download_prefix(&h.logits, h.vocab)?))
                };
                Value::Score(row)
            } else {
                Value::Done
            };
            if committed != 0
                && let Some(draft) = &mut h.draft
            {
                let skip = usize::from(turn.proposal.is_some());
                draft.teach(
                    g,
                    &h.output,
                    residual,
                    Lesson {
                        slot: work.slot,
                        base: work.base,
                        committed,
                        skip,
                        embeddings: &turn.embeddings,
                    },
                    &mut self.draft_link,
                )?;
            }
            g.synchronize()?;
            Ok(out)
        } else if self
            .outgoing
            .as_ref()
            .context("missing MiMo output link")?
            .route()
            .is_peer()
        {
            Ok(Value::PeerResidual(self.residual.clone()))
        } else {
            Ok(Value::Residual(g.download_prefix(residual, n)?))
        }
    }

    pub(super) fn embed(
        &mut self,
        ids: &[u32],
        slot: usize,
        base: usize,
        direct: bool,
    ) -> Result<Embeddings> {
        let table = self
            .embedding
            .as_ref()
            .context("MiMo input stage is missing")?;
        let shared = self.lookup.as_mut().context("MiMo draft is disabled")?;
        let lookup = Arc::get_mut(shared).context("MiMo embeddings still exported")?;
        table.lookup(&self.gpu, ids, lookup)?;
        if let Some(images) = self.images.get(&slot) {
            let h = self.hidden;
            for img in images {
                if let Some((from, at)) = img.overlap(base, ids.len()) {
                    self.gpu.stream.memcpy_dtod(
                        &img.values.slice(from.start * h..from.end * h),
                        &mut lookup.slice_mut(at * h..(at + from.len()) * h),
                    )?;
                }
            }
        }
        let words = ids.len() * self.hidden;
        if direct {
            Ok(Embeddings::Peer(shared.clone(), words))
        } else {
            Ok(Embeddings::Host(self.gpu.download_prefix(lookup, words)?))
        }
    }

    pub(super) fn prepare_images(&mut self, slot: usize, images: Vec<ImageInput>) -> Result<()> {
        ensure!(
            !self.images.contains_key(&slot),
            "duplicate MiMo image slot"
        );
        let mut used: usize = self
            .images
            .values()
            .flatten()
            .map(|i| 2 * i.values.len())
            .sum();
        let mut prepared = Vec::with_capacity(images.len());
        for image in images {
            let budget = self.image_budget.saturating_sub(used);
            let values = if self.host_vision {
                let host = image.embeddings.ok_or(ImageRejection::Unsupported)?;
                ensure!(
                    image.patches.is_empty()
                        && image.tokens > 0
                        && image.tokens.checked_mul(self.hidden) == Some(host.len()),
                    "invalid MiMo host image span"
                );
                if host.len() * 2 > budget.min(self.gpu.memory()?.0) {
                    return Err(ImageRejection::DeviceMemory.into());
                }
                self.gpu.upload(&host)?
            } else {
                self.vision
                    .as_ref()
                    .ok_or(ImageRejection::Unsupported)?
                    .encode(&self.gpu, &image, budget)?
            };
            used += 2 * values.len();
            prepared.push(StoredImage {
                span: image.first_token
                    ..image
                        .first_token
                        .checked_add(image.tokens)
                        .context("MiMo image span overflow")?,
                values,
            });
        }
        self.images.insert(slot, prepared);
        Ok(())
    }

    pub(super) fn release_images(&mut self, slots: &[usize]) {
        for slot in slots {
            self.images.remove(slot);
        }
    }

    pub(super) fn propose(
        &mut self,
        slot: usize,
        base: usize,
        embedding: &Embeddings,
    ) -> Result<Option<u32>> {
        let head = self.head.as_mut().context("MiMo output stage is missing")?;
        let draft = head.draft.as_mut().context("MiMo draft is disabled")?;
        let hidden = draft.propose(&self.gpu, slot, base, embedding, &mut self.draft_link)?;
        head.output.score_normalized(
            &self.gpu,
            &mut head.workspace,
            hidden,
            &mut head.logits,
            1,
        )?;
        Ok(head.greedy(&self.gpu, 1)?[0])
    }

    pub fn copy_local_state(&mut self, from: usize, to: usize) -> Result<()> {
        self.rank.copy_local_state(&self.gpu, from, to)?;
        if let Some(draft) = self.head.as_mut().and_then(|h| h.draft.as_mut()) {
            draft.copy_state(&self.gpu, from, to)?;
        }
        self.gpu.synchronize()
    }
}
