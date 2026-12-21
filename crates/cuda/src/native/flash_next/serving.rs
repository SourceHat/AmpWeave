use super::{
    pipeline::{Pipeline, Segment},
    prompt_lookup::{self, Generated, Hint, Index, IndexHandle, IndexWorker},
};
use ampweave_core::{
    ampweave::{PAGE, vision::ImageInput},
    scheduler::{
        Batch, GenerationRow, InklingPrefixPolicy, PromptTokens, RecurrentPrefixRetention,
        RequestId, SampledDraft, Scheduler, ScoreRow, SnapshotKey,
    },
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

struct State {
    slot: usize,
    cursor: usize,
    prefix: Vec<u32>,
    reset: bool,
    prompt_index: Option<IndexHandle>,
    generated: Option<Generated>,
}

impl State {
    fn prepare_lookup(&mut self, worker: &IndexWorker, prompt: &PromptTokens, context: usize) {
        if self.prompt_index.is_none() && prompt.len() > prompt_lookup::HISTORY + 1 {
            self.prompt_index = worker.submit(prompt, context);
        }
    }

    fn commit(&mut self, ids: &[u32], accepted: &[u32], lookbehind: usize) {
        self.cursor += ids.len() + accepted.len();
        let keep = lookbehind.min(self.cursor);
        let mut tail = accepted
            .iter()
            .rev()
            .chain(ids.iter().rev())
            .chain(self.prefix.iter().rev())
            .take(keep)
            .copied()
            .collect::<Vec<_>>();
        tail.reverse();
        self.prefix = tail;
        self.reset = false;
    }
}

struct Snapshot {
    slot: usize,
    prefix: Vec<u32>,
}

#[derive(Default)]
struct LookupProposals {
    prompt: u64,
    generated: u64,
}

struct PromptDrafts {
    mtp_depth: usize,
    short_mtp_depth: Option<usize>,
    lookup_depth: usize,
    use_generated: bool,
    index_worker: Option<IndexWorker>,
    epoch: Option<u64>,
    hints: Vec<Hint>,
    proposed: LookupProposals,
}

impl PromptDrafts {
    fn neural_depth(&self, batch: &Batch) -> usize {
        match (self.short_mtp_depth, batch.items.as_slice()) {
            (Some(depth), [work]) if !work.prefill && work.start_pos < 8192 => depth,
            _ => self.mtp_depth,
        }
    }

    fn history(&self) -> usize {
        if self.lookup_depth > prompt_lookup::WIDE_DEPTH {
            prompt_lookup::LONG_HISTORY
        } else if self.lookup_depth > self.mtp_depth {
            prompt_lookup::WIDE_HISTORY
        } else {
            prompt_lookup::HISTORY
        }
    }

    fn apply(&mut self, batch: &Batch, depths: &mut [usize]) -> &[Hint] {
        let neural = self.neural_depth(batch);
        let hints = if self.epoch.take() == Some(batch.epoch) {
            self.hints.as_slice()
        } else {
            &[]
        };
        for (i, depth) in depths.iter_mut().enumerate() {
            let hinted = hints.get(i).map_or(0, |hint| hint.tokens(*depth).len());
            *depth = if hinted == 0 {
                (*depth).min(neural)
            } else {
                hinted
            };
        }
        hints
    }
}

fn fit_draft_depths(depths: &mut [usize], mut room: usize, epoch: u64) {
    if depths.iter().sum::<usize>() <= room {
        return;
    }
    let requested = depths.to_vec();
    depths.fill(0);
    let first = (epoch % depths.len() as u64) as usize;
    // Favor one proposal per eligible lane before assigning a second row.
    for step in 0..requested.iter().copied().max().unwrap_or(0) {
        for slot in (first..depths.len()).chain(0..first) {
            if room == 0 {
                return;
            }
            if requested[slot] > step {
                depths[slot] += 1;
                room -= 1;
            }
        }
    }
}

pub struct Serving {
    pipeline: Pipeline,
    active_slots: usize,
    state_slots: usize,
    context: usize,
    lookbehind: usize,
    vision: bool,
    mixed_draft: bool,
    prompt_drafts: Option<PromptDrafts>,
    live: BTreeMap<RequestId, State>,
    saved: BTreeMap<SnapshotKey, Snapshot>,
}

impl Serving {
    pub fn state_slots(active: usize) -> usize {
        active + InklingPrefixPolicy::Exact.rings()
    }

    pub fn new(pipeline: Pipeline, active_slots: usize) -> Result<Self> {
        Self::new_with_prefixes(pipeline, active_slots, InklingPrefixPolicy::EXACT_LIMIT)
    }

    pub fn state_slots_with_prefixes(active: usize, prefix_entries: usize) -> Result<usize> {
        ampweave_core::flash_next::prefix::state_slots(
            active,
            RecurrentPrefixRetention::exact(prefix_entries),
        )
    }

    pub fn new_with_prefixes(
        pipeline: Pipeline,
        active_slots: usize,
        prefix_entries: usize,
    ) -> Result<Self> {
        Self::new_with_retention(
            pipeline,
            active_slots,
            RecurrentPrefixRetention::exact(prefix_entries),
        )
    }

    pub fn new_with_retention(
        pipeline: Pipeline,
        active_slots: usize,
        retained: RecurrentPrefixRetention,
    ) -> Result<Self> {
        let (slots, context, lookbehind, vision) = pipeline.serving_geometry();
        ensure!(
            ampweave_core::flash_next::prefix::state_slots(active_slots, retained)? == slots,
            "invalid Flash Next serving slots"
        );
        Ok(Self {
            pipeline,
            active_slots,
            state_slots: slots,
            context,
            lookbehind,
            vision,
            mixed_draft: false,
            prompt_drafts: None,
            live: BTreeMap::new(),
            saved: BTreeMap::new(),
        })
    }

    pub fn draft_depth(&self) -> usize {
        self.pipeline.draft_depth()
    }

    pub fn mixed_draft(&self) -> bool {
        self.mixed_draft
    }

    pub fn prepare_prefill(&mut self, batch: &Batch, scheduler: &Scheduler) {
        // A solitary prompt is likely to keep the same chunk geometry.
        let hint = match batch.items.as_slice() {
            [item] => scheduler.prefill_lookahead(item, self.lookbehind),
            _ => None,
        };
        self.pipeline.prepare_prefill(hint);
    }

    pub fn supports_sampled_scoring(&self) -> bool {
        self.pipeline.supports_sampled_scoring()
    }

    pub fn enable_prompt_lookup(
        &mut self,
        mtp_depth: usize,
        lookup_depth: usize,
        use_generated: bool,
    ) -> Result<()> {
        let capacity = self.pipeline.draft_depth();
        ensure!(
            (1..=capacity).contains(&mtp_depth) && (1..=capacity).contains(&lookup_depth),
            "prompt lookup and MTP depths must fit the allocated verification capacity"
        );
        for state in self.live.values_mut() {
            state.prompt_index = None;
        }
        self.prompt_drafts = Some(PromptDrafts {
            mtp_depth,
            short_mtp_depth: None,
            lookup_depth,
            use_generated,
            index_worker: IndexWorker::new(self.active_slots).ok(),
            hints: Vec::new(),
            epoch: None,
            proposed: LookupProposals::default(),
        });
        Ok(())
    }

    pub fn set_short_mtp_depth(&mut self, depth: usize) -> Result<()> {
        let plan = self
            .prompt_drafts
            .as_mut()
            .context("short MTP requires prompt lookup")?;
        ensure!(
            (1..=plan
                .lookup_depth
                .min(usize::from(super::pipeline::QWEN4_MAX_DRAFT_DEPTH)))
                .contains(&depth),
            "short MTP depth exceeds verification capacity"
        );
        plan.short_mtp_depth = Some(depth);
        Ok(())
    }

    pub fn prepare_prompt(&mut self, id: RequestId, prompt: &PromptTokens) {
        if let Some(plan) = &self.prompt_drafts
            && let Some(worker) = &plan.index_worker
            && let Some(state) = self.live.get_mut(&id)
        {
            state.prepare_lookup(worker, prompt, plan.history() + 1);
        }
    }

    pub fn prepare_draft(&mut self, batch: &Batch, scheduler: &Scheduler, depths: &[usize]) {
        let Some(plan) = self.prompt_drafts.as_mut() else {
            return;
        };
        plan.epoch = None;
        plan.hints.clear();
        if depths.iter().all(|&depth| depth == 0) {
            return;
        }
        let live = &mut self.live;
        let (mtp, lookup, use_generated) = (
            plan.neural_depth(batch),
            plan.lookup_depth,
            plan.use_generated,
        );
        let context = plan.history() + 1;
        let worker = plan.index_worker.as_ref();
        plan.hints
            .extend(batch.items.iter().zip(depths).map(|(work, &depth)| {
                let [known] = work.tokens.as_slice() else {
                    return Hint::default();
                };
                if depth == 0 || work.prefill {
                    return Hint::default();
                }
                let Some(state) = live.get_mut(&work.id) else {
                    return Hint::default();
                };
                let depth = depth.min(lookup);
                let hint = scheduler
                    .live_prompt_tokens(work.id)
                    .filter(|prompt| prompt.len() > prompt_lookup::HISTORY + 1)
                    .map_or_else(Hint::default, |prompt| {
                        if let Some(worker) = worker {
                            state.prepare_lookup(worker, prompt, context);
                        } else {
                            // Keep lookup available if the host cannot start a helper thread.
                            state.prompt_index.get_or_insert_with(|| {
                                Arc::new(OnceLock::from(Index::new(prompt, context)))
                            });
                        }
                        state
                            .prompt_index
                            .as_deref()
                            .and_then(OnceLock::get)
                            .map_or_else(Hint::default, |index| {
                                index.propose(prompt, &state.prefix, *known, depth, mtp)
                            })
                    });
                if use_generated
                    && hint.tokens(depth).is_empty()
                    && let Some(history) = &state.generated
                {
                    // Generated templates diverge at field and identifier
                    // boundaries more often than verbatim prompt copies.
                    return history.propose(&state.prefix, *known, depth.min(32), mtp);
                }
                hint
            }));
        if plan
            .hints
            .iter()
            .zip(depths)
            .any(|(hint, &depth)| !hint.tokens(depth).is_empty())
        {
            plan.epoch = Some(batch.epoch);
        }
    }

    pub fn take_prompt_lookup_proposals(&mut self) -> u64 {
        self.prompt_drafts
            .as_mut()
            .map_or(0, |plan| std::mem::take(&mut plan.proposed.prompt))
    }

    pub fn take_generated_lookup_proposals(&mut self) -> u64 {
        self.prompt_drafts
            .as_mut()
            .map_or(0, |plan| std::mem::take(&mut plan.proposed.generated))
    }

    pub fn select_mixed_draft(&mut self, enabled: bool) {
        self.mixed_draft = enabled;
    }

    /// Compare proposal heads without changing the verifier or evicting its state.
    #[doc(hidden)]
    pub fn select_int8_proposals(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty(),
            "cannot change proposals with live requests"
        );
        self.pipeline.select_int8_proposals(enabled)
    }

    /// Change the expert bank between complete benchmark replays.
    #[doc(hidden)]
    pub fn select_int8_draft_experts(&mut self, on: bool) -> Result<()> {
        ensure!(
            self.live.is_empty(),
            "cannot change draft experts with live requests"
        );
        self.pipeline.select_int8_draft_experts(on)
    }

    /// Compare the recurrent dispatch and rewind paths between replays.
    #[doc(hidden)]
    pub fn select_qwen4_recurrent(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Qwen4 recurrent dispatch with retained state"
        );
        self.pipeline.select_qwen4_recurrent(enabled);
        Ok(())
    }

    /// Select between fixed projection kernels for an in-process comparison.
    /// Only change this when there are no live requests or retained prefixes.
    pub fn select_partitioned_projections(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Flash Next projections with retained state"
        );
        self.pipeline.select_partitioned_projections(enabled)
    }

    pub fn select_prefetched_projections(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Flash Next projections with retained state"
        );
        self.pipeline.select_prefetched_projections(enabled);
        Ok(())
    }

    /// Compare the wide prefetch kernel independently of narrow projections.
    pub fn select_wide_prefetch(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Qwen4 projections with retained state"
        );
        self.pipeline.select_wide_prefetch(enabled);
        Ok(())
    }

    /// Compare prompt projection tiles while holding decode kernels fixed.
    pub fn select_wide_prefill(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Qwen4 projections with retained state"
        );
        self.pipeline.select_wide_prefill(enabled);
        Ok(())
    }

    /// Compare how many output rows share one vocabulary projection.
    pub fn select_batched_head(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Qwen4 projections with retained state"
        );
        self.pipeline.select_batched_head(enabled);
        Ok(())
    }

    pub fn select_compact_qsa(&mut self, enabled: bool) -> Result<()> {
        // The selector does not change the contents of a saved prefix.
        ensure!(
            self.live.is_empty(),
            "cannot change Qwen4 index selection with live requests"
        );
        self.pipeline.select_compact_qsa(enabled);
        Ok(())
    }

    pub fn select_wide_qsa(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty(),
            "cannot change Qwen4 index selection with live requests"
        );
        self.pipeline.select_wide_qsa(enabled);
        Ok(())
    }

    pub fn select_pruned_qsa(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty(),
            "cannot change Qwen4 index selection with live requests"
        );
        self.pipeline.select_pruned_qsa(enabled);
        Ok(())
    }

    pub fn select_thin_projections(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Flash Next projections with retained state"
        );
        self.pipeline.select_thin_projections(enabled);
        Ok(())
    }

    pub fn select_fused_residual_mix(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Flash Next residual mixing with retained state"
        );
        self.pipeline.select_fused_residual_mix(enabled);
        Ok(())
    }

    pub fn select_paired_expert_projections(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Flash Next expert projections with retained state"
        );
        self.pipeline.select_paired_expert_projections(enabled);
        Ok(())
    }

    pub fn select_packed_projections(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            self.live.is_empty() && self.saved.is_empty(),
            "cannot change Flash Next projections with retained state"
        );
        self.pipeline.select_packed_projections(enabled)
    }

    pub fn uses_image_positions(&self) -> bool {
        self.vision
    }

    pub fn warmup(&mut self, token: u32) -> Result<()> {
        let rows = self.pipeline.forward(&[Segment {
            preceding: &[],
            tokens: &[token],
            position: 0,
            slot: 0,
            pages: vec![0].into(),
            reset: true,
            score: true,
        }])?;
        ensure!(
            rows.len() == 1 && !rows[0].is_empty() && rows[0].iter().all(|x| x.is_finite()),
            "Flash Next warmup returned invalid scores"
        );
        Ok(())
    }

    pub fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        for (&id, state) in &self.live {
            if self.vision && !live.contains(&id) {
                self.pipeline.prepare_images(state.slot, Vec::new())?;
            }
        }
        self.live.retain(|id, _| live.contains(id));
        for &id in live {
            if self.live.contains_key(&id) {
                continue;
            }
            let slot = (0..self.active_slots)
                .find(|&slot| !self.live.values().any(|j| j.slot == slot))
                .context("no Flash Next request state slot")?;
            self.live.insert(
                id,
                State {
                    slot,
                    cursor: 0,
                    prefix: Vec::new(),
                    reset: true,
                    prompt_index: None,
                    generated: None,
                },
            );
        }
        for &(id, key) in restore {
            let snapshot = self
                .saved
                .get(&key)
                .context("missing Flash Next prefix state")?;
            let state = self
                .live
                .get_mut(&id)
                .context("missing Flash Next request state")?;
            ensure!(
                state.reset
                    && state.cursor == 0
                    && key.tokens > 0
                    && key.tokens.is_multiple_of(PAGE),
                "invalid Flash Next prefix restore"
            );
            self.pipeline.copy_snapshot(snapshot.slot, state.slot)?;
            state.cursor = key.tokens;
            state.prefix.clone_from(&snapshot.prefix);
        }
        self.saved.retain(|key, _| retained.contains(key));
        Ok(())
    }

    pub fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        let slot = self
            .live
            .get(&id)
            .context("missing Flash Next image request")?
            .slot;
        self.pipeline.prepare_images(slot, images)
    }

    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<()> {
        let state = self
            .live
            .get(&key.request)
            .context("missing Flash Next snapshot state")?;
        ensure!(
            key.tokens == state.cursor && key.tokens.is_multiple_of(PAGE),
            "unaligned Flash Next snapshot"
        );
        let to = (self.active_slots..self.state_slots)
            .find(|&slot| !self.saved.values().any(|j| j.slot == slot))
            .context("no Flash Next prefix snapshot slot")?;
        self.pipeline.copy_snapshot(state.slot, to)?;
        self.saved.insert(
            key,
            Snapshot {
                slot: to,
                prefix: state.prefix.clone(),
            },
        );
        Ok(())
    }

    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.generate(batch, false, &[])?
            .into_iter()
            .map(|(id, row)| match row {
                GenerationRow::Single(ScoreRow::Logits(values)) => Ok((id, values)),
                _ => anyhow::bail!("unexpected Flash Next score type"),
            })
            .collect()
    }

    pub fn generate(
        &mut self,
        batch: &Batch,
        greedy: bool,
        depths: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate_with_sampling(batch, greedy, depths, None)
    }

    pub fn generate_with_sampling(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
        sampling: Option<SampledDraft<'_>>,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        ensure!(
            limits.is_empty() || limits.len() == batch.items.len(),
            "invalid Flash Next serving depths"
        );
        let segments = batch
            .items
            .iter()
            .map(|work| {
                let state = self
                    .live
                    .get(&work.id)
                    .context("missing Flash Next request state")?;
                let end = work
                    .start_pos
                    .checked_add(work.tokens.len())
                    .context("Flash Next context overflow")?;
                ensure!(
                    state.cursor == work.start_pos
                        && !work.tokens.is_empty()
                        && end <= self.context,
                    "Flash Next work is out of sequence"
                );
                Ok(Segment {
                    preceding: &state.prefix,
                    tokens: &work.tokens,
                    position: state.cursor,
                    slot: state.slot,
                    pages: work
                        .pages
                        .prefix(end.div_ceil(PAGE))
                        .context("missing Flash Next pages")?,
                    reset: state.reset,
                    score: work.logits,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut depths = limits
            .iter()
            .zip(&segments)
            .map(|(&n, job)| n.min(self.context - job.position - job.tokens.len()))
            .collect::<Vec<_>>();
        let hints: &[Hint] = self
            .prompt_drafts
            .as_mut()
            .map_or(&[], |plan| plan.apply(batch, &mut depths));
        fit_draft_depths(
            &mut depths,
            self.pipeline
                .row_capacity()
                .saturating_sub(segments.iter().map(|s| s.tokens.len()).sum()),
            batch.epoch,
        );
        let mut proposed = LookupProposals::default();
        for (hint, &depth) in hints.iter().zip(&depths) {
            let count = if hint.is_generated() {
                &mut proposed.generated
            } else {
                &mut proposed.prompt
            };
            *count += hint.tokens(depth).len() as u64;
        }
        let mut scores = self
            .pipeline
            .generate_with_hints(&segments, greedy, &depths, sampling, hints)?
            .into_iter();
        if let Some(plan) = self.prompt_drafts.as_mut() {
            plan.proposed = proposed;
            plan.hints.clear();
        }
        let lookbehind = self
            .prompt_drafts
            .as_ref()
            .map_or(self.lookbehind, |plan| self.lookbehind.max(plan.history()));
        let use_generated = self
            .prompt_drafts
            .as_ref()
            .is_some_and(|plan| plan.use_generated);
        let mut out = Vec::new();
        for (index, item) in batch.items.iter().enumerate() {
            let row = item
                .logits
                .then(|| scores.next().context("missing Flash Next generation row"))
                .transpose()?;
            if let Some(row @ GenerationRow::Single(ScoreRow::Invalid)) = row {
                out.push((item.id, row));
                continue;
            }
            let accepted = match &row {
                Some(GenerationRow::Verified { tokens, .. }) => &tokens[..tokens.len() - 1],
                _ => &[],
            };
            let state = self
                .live
                .get_mut(&item.id)
                .context("missing Flash Next commit state")?;
            if use_generated
                && !item.prefill
                && (state.generated.is_some() || limits.get(index).is_some_and(|&depth| depth > 0))
            {
                // The bonus token enters history with the next committed row.
                state
                    .generated
                    .get_or_insert_with(Generated::new)
                    .record(item.tokens.iter().chain(accepted).copied());
            }
            state.commit(&item.tokens, accepted, lookbehind);
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
            if let Some(row) = row {
                out.push((item.id, row));
            }
        }
        ensure!(scores.next().is_none(), "excess Flash Next generation rows");
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafting_uses_only_spare_rows_and_rotates_the_first_lane() {
        for (room, epoch, expected) in [
            (0, 0, [0, 0, 0, 0]),
            (1, 1, [0, 0, 1, 0]),
            (2, 3, [1, 0, 0, 1]),
            (4, 0, [2, 0, 1, 1]),
            (5, 0, [2, 0, 2, 1]),
        ] {
            let mut depths = [2, 0, 2, 1];
            fit_draft_depths(&mut depths, room, epoch);
            assert_eq!(depths, expected);
        }
    }

    #[test]
    fn prefix_tail_carries_only_committed_tokens_across_batches() {
        let mut state = State {
            slot: 0,
            cursor: 0,
            prefix: Vec::new(),
            reset: true,
            prompt_index: None,
            generated: None,
        };
        state.commit(&[1, 2, 3, 4], &[], 2);
        assert_eq!(
            (state.cursor, state.prefix.as_slice(), state.reset),
            (4, &[3, 4][..], false)
        );
        state.commit(&[5], &[6], 2);
        assert_eq!((state.cursor, state.prefix.as_slice()), (6, &[5, 6][..]));
        state.commit(&[7], &[], 2);
        assert_eq!((state.cursor, state.prefix.as_slice()), (7, &[6, 7][..]));
    }
}
