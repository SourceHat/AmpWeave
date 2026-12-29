//! Keep HY4's GPU window lease and Engram lookbehind aligned with the scheduler.
use super::{
    draft::VERIFY_ROWS,
    pipeline::{Pipeline, Score, Segment},
};
use ampweave_core::{
    ampweave::PAGE,
    scheduler::{
        Batch, DraftLane, GenerationRow, InklingPrefixPolicy, RequestId, SampledDraft, ScoreRow,
        SnapshotKey, Work,
    },
};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

#[derive(Clone)]
struct Lease {
    slot: usize,
    position: usize,
    tail: Vec<u32>,
}

impl Lease {
    fn advance(&mut self, new: &[u32], keep: usize) {
        self.position += new.len();
        let tail = &new[new.len().saturating_sub(keep)..];
        self.tail
            .drain(..self.tail.len().saturating_sub(keep - tail.len()));
        self.tail.extend_from_slice(tail);
    }

    fn segment<'a>(&'a self, item: &'a Work, score: Score) -> Result<Segment<'a>> {
        ensure!(
            item.start_pos == self.position,
            "HY4 batch changed its committed position"
        );
        Ok(Segment {
            slot: self.slot,
            start: self.position,
            preceding: &self.tail,
            tokens: &item.tokens,
            pages: &item.pages,
            positions: None,
            score,
        })
    }
}

pub struct Serving {
    model: Pipeline,
    active: usize,
    live: BTreeMap<RequestId, Lease>,
    saved: BTreeMap<SnapshotKey, Lease>,
}

impl Serving {
    pub const fn state_slots(active: usize) -> usize {
        active + InklingPrefixPolicy::Exact.rings()
    }

    pub const fn state_slots_with_parallel_prefill(active: usize) -> usize {
        // A packed batch can stage one new snapshot per prefill lane.
        Self::state_slots(active) + active.saturating_sub(1)
    }

    pub fn new(model: Pipeline, active: usize) -> Result<Self> {
        ensure!(
            active > 0
                && (model.state_slots() == Self::state_slots(active)
                    || model.state_slots() == Self::state_slots_with_parallel_prefill(active)),
            "HY4 requested concurrency does not match its state allocation"
        );
        Ok(Self {
            model,
            active,
            live: BTreeMap::new(),
            saved: BTreeMap::new(),
        })
    }

    pub fn warmup(&mut self, token: u32) -> Result<()> {
        let rows = self.model.forward(&[Segment {
            slot: 0,
            start: 0,
            preceding: &[],
            tokens: &[token],
            pages: &[0],
            positions: None,
            score: Score::Last,
        }])?;
        self.model.reset(0)?;
        ensure!(
            rows.len() == 1 && !rows[0].is_empty() && rows[0].iter().all(|s| s.is_finite()),
            "invalid HY4 warmup scores"
        );
        Ok(())
    }

    pub fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.live.retain(|id, _| live.contains(id));
        for &id in live {
            if self.live.contains_key(&id) {
                continue;
            }
            let slot = (0..self.active)
                .find(|&i| self.live.values().all(|s| s.slot != i))
                .context("no HY4 active window slot")?;
            self.model.reset(slot)?;
            self.live.insert(
                id,
                Lease {
                    slot,
                    position: 0,
                    tail: Vec::new(),
                },
            );
        }
        for &(id, key) in restore {
            let source = self.saved.get(&key).context("missing HY4 snapshot")?;
            let live = self
                .live
                .get_mut(&id)
                .context("missing HY4 restore request")?;
            ensure!(
                source.position == key.tokens && live.position == 0,
                "invalid HY4 snapshot restore"
            );
            self.model.fork_prefix(source.slot, live.slot)?;
            live.position = source.position;
            live.tail.clone_from(&source.tail);
        }
        self.saved.retain(|key, _| retained.contains(key));
        Ok(())
    }

    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<()> {
        let current = self
            .live
            .get(&key.request)
            .context("missing HY4 snapshot request")?;
        ensure!(
            key.tokens > 0 && key.tokens.is_multiple_of(PAGE) && current.position == key.tokens,
            "HY4 snapshot must end at the current page boundary"
        );
        let slot = (self.active..self.model.state_slots())
            .find(|&i| self.saved.values().all(|s| s.slot != i))
            .context("no HY4 saved prefix slot")?;
        self.model.fork_prefix(current.slot, slot)?;
        self.saved.insert(
            key,
            Lease {
                slot,
                position: current.position,
                tail: current.tail.clone(),
            },
        );
        Ok(())
    }

    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        let items = &batch.items;
        if (self.draft_depth() != 0 || self.model.preserves_prefill_lanes())
            && items.iter().any(|item| item.prefill)
            && items.iter().any(|item| !item.prefill)
        {
            // An arriving prompt must not change the target geometry of ongoing decode.
            let mut scores = self.forward_items(items.iter().filter(|item| !item.prefill))?;
            scores.extend(self.forward_items(items.iter().filter(|item| item.prefill))?);
            return Ok(scores);
        }
        self.forward_items(items.iter())
    }

    fn forward_items<'a>(
        &mut self,
        items: impl Iterator<Item = &'a Work> + Clone,
    ) -> Result<Vec<(RequestId, Vec<f32>)>> {
        let segments = items
            .clone()
            .map(|item| {
                let current = self
                    .live
                    .get(&item.id)
                    .context("missing HY4 request state")?;
                current.segment(
                    item,
                    if item.logits {
                        Score::Last
                    } else {
                        Score::None
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let prefill =
            self.model.preserves_prefill_lanes() && items.clone().all(|item| item.prefill);
        let mut logits = if prefill {
            self.model.forward_prefill(&segments)?
        } else {
            self.model.forward(&segments)?
        }
        .into_iter();
        let mut scores = Vec::new();
        for item in items {
            self.live
                .get_mut(&item.id)
                .context("missing HY4 request at commit")?
                .advance(&item.tokens, self.model.lookback());
            if item.logits {
                scores.push((item.id, logits.next().context("missing HY4 score row")?));
            }
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
        }
        ensure!(logits.next().is_none(), "excess HY4 score rows");
        Ok(scores)
    }

    pub fn draft_depth(&self) -> usize {
        self.model.draft_depth()
    }

    pub fn generate(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate_inner(batch, greedy, limits, None)
    }

    pub fn generate_sampled(
        &mut self,
        batch: &Batch,
        limits: &[usize],
        sampling: SampledDraft<'_>,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate_inner(batch, false, limits, Some(sampling))
    }

    fn generate_inner(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
        sampling: Option<SampledDraft<'_>>,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        let depth = self.draft_depth();
        ensure!(
            limits.is_empty()
                || ((greedy || sampling.is_some())
                    && depth > 0
                    && limits.len() == batch.items.len()
                    && limits.iter().all(|&n| n <= depth)),
            "invalid HY4 draft limits"
        );
        if limits.iter().all(|&n| n == 0) {
            return self.generate_target(batch);
        }
        let drafting = limits.iter().filter(|&&n| n > 0).count();
        let row_cap = VERIFY_ROWS.saturating_sub(batch.items.len()) / drafting;
        if row_cap == 0 {
            return self.generate_target(batch);
        }
        let context = self.model.context();
        let base = batch
            .items
            .iter()
            .map(|item| {
                ensure!(
                    !item.prefill && !item.save_state && item.logits && item.tokens.len() == 1,
                    "HY4 draft verification requires an active decode row"
                );
                self.live
                    .get(&item.id)
                    .context("missing HY4 draft request state")?
                    .segment(item, Score::All)
            })
            .collect::<Result<Vec<_>>>()?;
        let limits = base
            .iter()
            .zip(limits)
            .map(|(s, &n)| {
                ensure!(
                    (s.start + 1 + n).div_ceil(PAGE) == s.pages.len(),
                    "HY4 draft verification leaves the request's private cache page"
                );
                Ok(n.min(row_cap).min(context.saturating_sub(s.start + 1)))
            })
            .collect::<Result<Vec<_>>>()?;
        let width = limits.iter().copied().max().unwrap_or(0) + 1;
        let requests = base
            .iter()
            .zip(&limits)
            .filter_map(|(s, &n)| {
                (n > 0 && s.start + width <= context).then_some((s.slot, s.start, s.tokens[0]))
            })
            .collect::<Vec<_>>();
        if requests.is_empty() {
            return self.generate_target(batch);
        }
        let mut drafts = self.model.propose(&requests, width)?.into_iter();
        let eos = self.model.eos();
        let input = base
            .iter()
            .zip(&limits)
            .map(|(s, &n)| {
                let mut ids = s.tokens.to_vec();
                if n > 0 && s.start + width <= context {
                    let proposal = drafts.next().context("missing HY4 draft result")?;
                    ensure!(proposal.len() < width, "wrong HY4 draft result width");
                    ids.extend(proposal.into_iter().take(n).take_while(|&t| t != eos));
                }
                Ok(ids)
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(drafts.next().is_none(), "excess HY4 draft results");
        let segments = base
            .iter()
            .zip(&input)
            .map(|(s, tokens)| Segment {
                tokens,
                slot: s.slot,
                start: s.start,
                preceding: s.preceding,
                pages: s.pages,
                positions: s.positions,
                score: s.score,
            })
            .collect::<Vec<_>>();
        let mut output = Vec::with_capacity(segments.len());
        let mut committed = Vec::new();
        if let Some(sampling) = sampling {
            self.model.verify_decode(&segments, |logits| {
                let mut rows = logits.iter();
                for (index, (item, ids)) in batch.items.iter().zip(&input).enumerate() {
                    let target = rows.next().context("missing HY4 target distribution")?;
                    if ids.len() == 1 {
                        output.push((
                            item.id,
                            GenerationRow::Single(ScoreRow::Logits(target.clone())),
                        ));
                        committed.push(1);
                        continue;
                    }
                    ensure!(
                        sampling.lanes.get(index) == Some(&true),
                        "unexpected HY4 draft lane"
                    );
                    let scores = std::iter::once(target.as_slice())
                        .chain(rows.by_ref().take(ids.len() - 1).map(Vec::as_slice))
                        .collect::<Vec<_>>();
                    ensure!(scores.len() == ids.len(), "short HY4 verification batch");
                    let (choice, kept) = (sampling.verify)(&[DraftLane {
                        index,
                        proposals: &ids[1..],
                        scores: &scores,
                    }])?
                    .pop()
                    .context("missing HY4 sampled result")?;
                    output.push((item.id, choice));
                    committed.push(kept);
                }
                ensure!(rows.next().is_none(), "excess HY4 verification rows");
                Ok(committed.clone())
            })?;
        } else {
            self.model.verify_greedy(&segments, |winners| {
                let mut offset = 0;
                for (item, ids) in batch.items.iter().zip(&input) {
                    let end = offset + ids.len();
                    let predicted = winners
                        .get(offset..end)
                        .context("missing HY4 target picks")?;
                    let (choice, kept) = GenerationRow::verify_greedy(&ids[1..], predicted)?;
                    output.push((item.id, choice));
                    committed.push(kept);
                    offset = end;
                }
                ensure!(offset == winners.len(), "excess HY4 target picks");
                Ok(committed.clone())
            })?;
        }
        for ((item, ids), n) in batch.items.iter().zip(&input).zip(committed) {
            if n == 0 {
                continue;
            }
            self.live
                .get_mut(&item.id)
                .context("missing HY4 request at verification")?
                .advance(&ids[..n], self.model.lookback());
        }
        Ok(output)
    }

    fn generate_target(&mut self, batch: &Batch) -> Result<Vec<(RequestId, GenerationRow)>> {
        Ok(self
            .forward(batch)?
            .into_iter()
            .map(|(id, scores)| (id, GenerationRow::Single(ScoreRow::Logits(scores))))
            .collect())
    }
}
