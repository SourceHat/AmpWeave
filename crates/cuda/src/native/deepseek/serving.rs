//! Scheduler integration for DeepSeek's resident target and Engram lookback.
mod copy;
use super::pipeline::{Pipeline, Segment, segment_span};
use ampweave_core::{
    ampweave::{PAGE, vision::ImageInput},
    scheduler::{
        Batch, GenerationRow, InklingPrefixPolicy, PromptTokens, RequestId, SampledDraft,
        Scheduler, ScoreRow, SnapshotKey, Work,
    },
};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

#[derive(Clone, Default)]
struct History {
    position: usize,
    tail: Vec<u32>,
}

impl History {
    fn commit(&mut self, tokens: &[u32], lookback: usize) {
        self.position += tokens.len();
        let suffix = &tokens[tokens.len().saturating_sub(lookback)..];
        let previous = lookback - suffix.len();
        self.tail.drain(..self.tail.len().saturating_sub(previous));
        self.tail.extend_from_slice(suffix);
    }
}

struct State {
    slot: usize,
    history: History,
}

impl State {
    fn segment<'a>(&'a self, item: &'a Work, context: usize) -> Result<Segment<'a>> {
        let end = item
            .start_pos
            .checked_add(item.tokens.len())
            .context("DeepSeek batch position overflow")?;
        ensure!(
            item.start_pos == self.history.position
                && !item.tokens.is_empty()
                && end <= context
                && item.pages.len() == end.div_ceil(PAGE),
            "DeepSeek batch does not match the request state"
        );
        Ok(Segment {
            slot: self.slot,
            position: self.history.position,
            preceding: &self.history.tail,
            tokens: &item.tokens,
            pages: &item.pages,
            score: item.logits,
        })
    }
}

pub struct Serving {
    pipeline: Pipeline,
    copies: Option<copy::Copies>,
    sampled_draft: bool,
    active: usize,
    live: BTreeMap<RequestId, State>,
    saved: BTreeMap<SnapshotKey, State>,
}

impl Serving {
    pub const fn state_slots(active: usize) -> usize {
        active + InklingPrefixPolicy::Exact.rings()
    }

    pub const fn state_slots_with_draft(active: usize) -> usize {
        // Verification keeps rejected rows in staging, so it needs no backup rings.
        Self::state_slots(active)
    }

    pub fn new(pipeline: Pipeline, active: usize) -> Result<Self> {
        let slots = Self::state_slots(active);
        ensure!(
            (1..=8).contains(&active) && pipeline.state_slots() == slots,
            "DeepSeek allocation does not match the scheduler's state slots"
        );
        Ok(Self {
            pipeline,
            copies: None,
            sampled_draft: false,
            active,
            live: BTreeMap::new(),
            saved: BTreeMap::new(),
        })
    }

    pub fn warmup(&mut self, id: u32) -> Result<()> {
        let scores = self.pipeline.forward(&[Segment {
            slot: 0,
            position: 0,
            preceding: &[],
            tokens: &[id],
            pages: &[0],
            score: true,
        }])?;
        self.pipeline.reset(0)?;
        ensure!(
            scores.len() == 1 && !scores[0].is_empty() && scores[0].iter().all(|s| s.is_finite()),
            "DeepSeek warmup returned invalid logits"
        );
        Ok(())
    }

    pub fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        let request = self.live.get(&id).context("missing DeepSeek image slot")?;
        self.pipeline
            .set_images(request.slot, request.history.position, images)
    }

    pub fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.live.retain(|id, _| live.contains(id));
        if let Some(copies) = self.copies.as_mut() {
            copies.retain(live);
        }
        for &id in live {
            if self.live.contains_key(&id) {
                continue;
            }
            let slot = (0..self.active)
                .find(|&slot| !self.live.values().any(|s| s.slot == slot))
                .context("no DeepSeek active window slot")?;
            self.pipeline.reset(slot)?;
            self.live.insert(
                id,
                State {
                    slot,
                    history: History::default(),
                },
            );
        }
        for &(id, key) in restore {
            let snapshot = self
                .saved
                .get(&key)
                .context("missing DeepSeek prefix snapshot")?;
            let request = self
                .live
                .get_mut(&id)
                .context("missing DeepSeek restore request")?;
            ensure!(
                request.history.position == 0 && snapshot.history.position == key.tokens,
                "invalid DeepSeek prefix restore"
            );
            self.pipeline.restore_prefix(snapshot.slot, request.slot)?;
            request.history.clone_from(&snapshot.history);
        }
        self.saved.retain(|key, _| retained.contains(key));
        Ok(())
    }

    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<()> {
        let state = self
            .live
            .get(&key.request)
            .context("missing DeepSeek snapshot request")?;
        ensure!(
            state.history.position == key.tokens
                && key.tokens > 0
                && key.tokens.is_multiple_of(PAGE),
            "unaligned DeepSeek snapshot"
        );
        let dest = (self.active..Self::state_slots(self.active))
            .find(|&slot| !self.saved.values().any(|s| s.slot == slot))
            .context("no DeepSeek prefix slot")?;
        self.pipeline.restore_prefix(state.slot, dest)?;
        self.saved.insert(
            key,
            State {
                slot: dest,
                history: state.history.clone(),
            },
        );
        Ok(())
    }

    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.forward_scored(batch, false)?
            .into_iter()
            .map(|(id, score)| match score {
                ScoreRow::Logits(row) => Ok((id, row)),
                _ => anyhow::bail!("DeepSeek returned an unexpected generation row"),
            })
            .collect()
    }

    pub fn draft_depth(&self) -> usize {
        // Copy hits are shorter. A miss still returns the full DSpark block
        // before we truncate it to the request's page and output limits.
        self.pipeline.draft_depth()
    }

    pub fn enable_copy_drafts(&mut self) -> Result<()> {
        ensure!(
            self.active == 1 && self.pipeline.draft_depth() == 5,
            "DeepSeek copy proposals need a single DSpark5 slot"
        );
        self.copies = Some(copy::Copies::new()?);
        Ok(())
    }

    pub fn prepare_prompt(&mut self, id: RequestId, prompt: &PromptTokens) {
        if let Some(copies) = self.copies.as_mut() {
            copies.prepare(id, prompt);
        }
    }

    pub fn prepare_draft(&mut self, batch: &Batch, scheduler: &Scheduler, limits: &[usize]) {
        if let Some(copies) = self.copies.as_mut() {
            copies.propose(batch, scheduler, limits);
        }
    }

    pub fn take_prompt_lookup_proposals(&mut self) -> u64 {
        self.copies
            .as_mut()
            .map_or(0, |c| std::mem::take(&mut c.prompt_count))
    }

    pub fn take_generated_lookup_proposals(&mut self) -> u64 {
        self.copies
            .as_mut()
            .map_or(0, |c| std::mem::take(&mut c.generated_count))
    }

    pub fn enable_sampled_draft(&mut self, enable: bool) {
        self.sampled_draft = enable;
    }

    pub fn supports_sampled_scoring(&self) -> bool {
        self.sampled_draft && self.draft_depth() != 0
    }

    fn forward_scored(
        &mut self,
        batch: &Batch,
        greedy: bool,
    ) -> Result<Vec<(RequestId, ScoreRow)>> {
        // Compressed FP8 cache pages stay shared. Only the rolling windows and
        // the last tokens needed by Engram are copied at a prefix boundary.
        let context = self.pipeline.context();
        let jobs = batch
            .items
            .iter()
            .map(|item| {
                self.live
                    .get(&item.id)
                    .context("missing DeepSeek request state")?
                    .segment(item, context)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut rows = self.pipeline.forward_committed(&jobs, greedy)?.into_iter();
        let lookback = self.pipeline.lookback();
        let mut scored = Vec::new();
        for item in &batch.items {
            let score = item
                .logits
                .then(|| rows.next().context("missing DeepSeek logits row"))
                .transpose()?;
            if let Some(score) = score {
                let invalid = matches!(score, ScoreRow::Invalid);
                scored.push((item.id, score));
                if invalid {
                    continue;
                }
            }
            self.live
                .get_mut(&item.id)
                .context("missing DeepSeek request at commit")?
                .history
                .commit(&item.tokens, lookback);
            if !item.prefill
                && let Some(copies) = self.copies.as_mut()
            {
                copies.commit(item.id, &item.tokens);
            }
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
        }
        ensure!(rows.next().is_none(), "excess DeepSeek logits rows");
        Ok(scored)
    }

    fn generate_single(
        &mut self,
        batch: &Batch,
        greedy: bool,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        Ok(self
            .forward_scored(batch, greedy)?
            .into_iter()
            .map(|(id, row)| (id, GenerationRow::Single(row)))
            .collect())
    }

    pub fn generate(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate_with_sampling(batch, greedy, limits, None)
    }

    pub fn generate_with_sampling(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
        sampling: Option<SampledDraft<'_>>,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        let depth = self.draft_depth();
        ensure!(
            limits.is_empty()
                || ((greedy || (self.supports_sampled_scoring() && sampling.is_some()))
                    && depth > 0
                    && limits.len() == batch.items.len()
                    && limits.iter().all(|&n| n <= depth)),
            "invalid DeepSeek draft limits"
        );
        if limits.iter().all(|&n| n == 0) {
            return self.generate_single(batch, greedy);
        }
        let context = self.pipeline.context();
        let base = batch
            .items
            .iter()
            .map(|item| {
                ensure!(
                    !item.prefill && !item.save_state && item.logits && item.tokens.len() == 1,
                    "DeepSeek speculation requires a decode batch"
                );
                self.live
                    .get(&item.id)
                    .context("missing DeepSeek decode state")?
                    .segment(item, context)
            })
            .collect::<Result<Vec<_>>>()?;
        let limits = base
            .iter()
            .zip(limits)
            .map(|(s, &n)| {
                ensure!(
                    (s.position + 1 + n).div_ceil(PAGE) == s.pages.len()
                        && s.position + 1 + n <= context,
                    "DeepSeek speculative verification leaves the private cache page"
                );
                Ok(if s.position + self.pipeline.draft_depth() <= context {
                    n
                } else {
                    0
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (slots, anchors): (Vec<_>, Vec<_>) = base
            .iter()
            .zip(&limits)
            .filter_map(|(s, &n)| (n > 0).then_some(((s.slot, s.position), s.tokens[0])))
            .unzip();
        if slots.is_empty() {
            return self.generate_single(batch, greedy);
        }
        // Copy drafting is single-slot. The target still scores all the
        // candidates and only its accepted prefix enters either history.
        let hint = self.copies.as_mut().and_then(|c| c.take(batch, limits[0]));
        let mut proposals = if let Some(hint) = hint {
            vec![hint.tokens(limits[0]).to_vec()]
        } else {
            self.pipeline.propose(&slots, &anchors)?
        }
        .into_iter();
        let mut input = Vec::with_capacity(base.len());
        for (s, &n) in base.iter().zip(&limits) {
            let mut ids = s.tokens.to_vec();
            if n > 0 {
                let draft = proposals.next().context("missing DeepSeek proposal")?;
                ensure!(draft.len() <= depth, "invalid DeepSeek proposal length");
                ids.extend(draft.into_iter().take(n));
            }
            input.push(ids);
        }
        ensure!(proposals.next().is_none(), "excess DeepSeek proposals");
        let verification = base
            .iter()
            .zip(&input)
            .map(|(s, tokens)| Segment { tokens, ..*s })
            .collect::<Vec<_>>();
        let (verified, features) = self.pipeline.verify(&verification, sampling)?;
        ensure!(
            verified.len() == base.len(),
            "wrong DeepSeek verification count"
        );
        let mut committed = Vec::new();
        let mut selected = Vec::new();
        let mut offset = 0usize;
        let mut output = Vec::with_capacity(base.len());
        let mut lengths = Vec::with_capacity(base.len());
        for ((item, s), (row, used)) in batch.items.iter().zip(&verification).zip(verified) {
            let end = offset + s.tokens.len();
            ensure!(
                used <= s.tokens.len(),
                "invalid DeepSeek verification length"
            );
            output.push((item.id, row));
            lengths.push(used);
            if used != 0 {
                let mut span = segment_span(s);
                span.rows = used;
                committed.push(span);
                selected.extend((offset..offset + used).map(|r| r as i32));
            }
            offset = end;
        }
        // Each layer still has its staged causal rows. Rejected compressed keys
        // remain outside the visible cursor on each request's private page.
        self.pipeline.commit_verification(&verification, &lengths)?;
        if !committed.is_empty() {
            let pick = (selected.len() != offset).then_some(selected.as_slice());
            self.pipeline.commit_features(&committed, &features, pick)?;
        }
        let lookback = self.pipeline.lookback();
        for ((item, ids), used) in batch.items.iter().zip(&input).zip(lengths) {
            if used == 0 {
                continue;
            }
            self.live
                .get_mut(&item.id)
                .context("missing DeepSeek commit request")?
                .history
                .commit(&ids[..used], lookback);
            if let Some(copies) = self.copies.as_mut() {
                copies.commit(item.id, &ids[..used]);
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independently_restored_branches_use_full_ngram_history() -> Result<()> {
        let slots = [10, 11, 12];
        let mut initial = History::default();
        initial.commit(&[10], 3);
        initial.commit(&[11, 12], 3);
        let mut a = State {
            slot: 0,
            history: initial.clone(),
        };
        let b = State {
            slot: 1,
            history: initial,
        };
        let work = |id, token| Work {
            id,
            start_pos: 3,
            tokens: vec![token],
            pages: vec![0].into(),
            logits: true,
            prefill: false,
            save_state: false,
        };
        let (left, right) = (work(0, 13), work(1, 14));
        let segment = a.segment(&left, 32)?;
        assert_eq!(segment.preceding, slots);
        a.history.commit(&left.tokens, 3);
        assert_eq!(a.history.tail, [11, 12, 13]);
        let segment = b.segment(&right, 32)?;
        assert_eq!(segment.preceding, slots);
        assert!(a.segment(&left, 32).is_err());
        Ok(())
    }
}
