//! Verify a matching prompt continuation inside the existing page and row budget.
use super::{
    super::prompt_lookup::{HISTORY, IndexHandle, IndexWorker},
    InklingRunner,
};
use ampweave_core::scheduler::{
    Batch, DraftLane, GenerationRow, PromptTokens, RequestId, SampledDraft, Scheduler, ScoreRow,
};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

struct History {
    index: IndexHandle,
    tail: Vec<u32>,
}

impl History {
    fn commit(&mut self, ids: &[u32]) {
        self.tail.extend_from_slice(ids);
        self.tail.drain(..self.tail.len().saturating_sub(HISTORY));
    }
}

#[derive(Default)]
pub(super) struct Lookup {
    depth: usize,
    worker: Option<IndexWorker>,
    histories: BTreeMap<RequestId, History>,
    draft: Option<(u64, usize, Vec<u32>)>,
    proposed: u64,
}

impl Lookup {
    pub(super) fn retain(&mut self, live: &[RequestId]) {
        self.histories.retain(|id, _| live.contains(id));
    }
}

impl InklingRunner {
    pub fn enable_prompt_lookup(&mut self, depth: usize) -> Result<()> {
        ensure!(
            (1..=8).contains(&depth),
            "Inkling lookup depth must be 1 to 8"
        );
        self.lookup.worker = Some(IndexWorker::new(self.slots)?);
        self.lookup.depth = depth;
        Ok(())
    }

    pub fn draft_depth(&self) -> usize {
        self.lookup.depth
    }

    pub fn take_prompt_lookup_proposals(&mut self) -> u64 {
        std::mem::take(&mut self.lookup.proposed)
    }

    pub fn prepare_prompt(&mut self, id: RequestId, prompt: &PromptTokens) {
        if prompt.len() > HISTORY + 1
            && let Some(worker) = &self.lookup.worker
            && let Some(index) = worker.submit(prompt, HISTORY + 1)
        {
            self.lookup.histories.insert(
                id,
                History {
                    index,
                    tail: Vec::new(),
                },
            );
        }
    }

    pub fn prepare_draft(&mut self, batch: &Batch, scheduler: &Scheduler, limits: &[usize]) {
        self.lookup.draft = None;
        if self.lookup.histories.is_empty() {
            return;
        }
        // The spare snapshot ring can protect one speculative lane at a time.
        let count = batch.items.len();
        for offset in 0..count {
            let i = (batch.epoch as usize + offset) % count;
            let item = &batch.items[i];
            if item.prefill {
                continue;
            }
            let Some(history) = self.lookup.histories.get_mut(&item.id) else {
                continue;
            };
            let room = limits
                .get(i)
                .copied()
                .unwrap_or(0)
                .min(self.max_rows.saturating_sub(count));
            if room > 0
                && self.lookup.draft.is_none()
                && let Some(index) = history.index.get()
                && let Some(prompt) = scheduler.live_prompt(item.id)
            {
                let hint = index.propose(prompt, &history.tail, item.tokens[0], room, room);
                let tokens = hint.tokens(room);
                if !tokens.is_empty() {
                    self.lookup.draft = Some((batch.epoch, i, tokens.to_vec()));
                }
            }
            history.commit(&item.tokens);
        }
    }

    pub fn score_lookup(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
        mut sampling: Option<SampledDraft<'_>>,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        let free_ring = (self.slots..self.slots + self.prefix_rings)
            .find(|s| !self.snapshots.values().any(|v| v == s));
        let draft = self.lookup.draft.take().filter(|(epoch, i, proposed)| {
            *epoch == batch.epoch && limits.get(*i).is_some_and(|limit| proposed.len() <= *limit)
        });
        let (Some(backup), Some((_, lane, proposed))) = (free_ring, draft) else {
            let result = self.score(batch, greedy)?;
            for item in &batch.items {
                if let Some(key) = item.snapshot_key() {
                    self.snapshot(key)?;
                }
            }
            return Ok(result
                .into_iter()
                .map(|(id, row)| (id, GenerationRow::Single(row)))
                .collect());
        };
        let item = &batch.items[lane];
        ensure!(
            batch
                .items
                .iter()
                .all(|w| !w.prefill && w.logits && !w.save_state && w.tokens.len() == 1),
            "prompt lookup requires a decode-only batch"
        );
        let slot = self.active[&item.id];
        self.copy_state(slot, backup)?;
        let mut panel = Batch {
            epoch: batch.epoch,
            items: batch.items.clone(),
        };
        panel.items[lane].tokens.extend_from_slice(&proposed);
        let (_, logits) = self.evaluate_rows(&panel, None, Some(item.id))?;
        let raw = logits.context("missing Inkling lookup logits")?;
        let host = self.gpu.download(raw.float()?)?;
        let mut scores = host
            .chunks_exact(self.t.vocab_size)
            .map(|row| self.softcap(row));
        let mut result = Vec::with_capacity(batch.items.len());
        let mut committed = 0;
        for (i, work) in batch.items.iter().enumerate() {
            if i != lane {
                let row = scores.next().context("missing Inkling target row")?;
                result.push((work.id, GenerationRow::Single(ScoreRow::Logits(row))));
                continue;
            }
            let rows: Vec<_> = scores.by_ref().take(proposed.len() + 1).collect();
            ensure!(
                rows.len() == proposed.len() + 1,
                "missing Inkling verifier rows"
            );
            let (generation, used) = if let Some(sampler) = sampling.as_mut() {
                ensure!(sampler.lanes.get(i) == Some(&true));
                let refs = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
                (sampler.verify)(&[DraftLane {
                    index: i,
                    proposals: &proposed,
                    scores: &refs,
                }])?
                .pop()
                .context("missing Inkling verification")?
            } else {
                ensure!(greedy);
                let picks = rows
                    .iter()
                    .map(|row| {
                        if row.iter().any(|x| !x.is_finite()) {
                            return None;
                        }
                        row.iter()
                            .enumerate()
                            .reduce(|best, x| if x.1 > best.1 { x } else { best })
                            .map(|(token, _)| token as u32)
                    })
                    .collect::<Vec<_>>();
                GenerationRow::verify_greedy(&proposed, &picks)?
            };
            committed = used;
            result.push((item.id, generation));
        }
        ensure!(scores.next().is_none());
        self.lookup.proposed += proposed.len() as u64;
        if committed > 0 {
            let tokens = &panel.items[lane].tokens[..committed];
            if committed <= proposed.len() {
                // Rewind convolution and local sliding KV. Global KV is paged:
                // the rejected suffix stays beyond the committed cursor.
                self.copy_state(backup, slot)?;
                let mut replay = item.clone();
                replay.tokens = tokens.to_vec();
                replay.logits = false;
                self.evaluate(
                    &Batch {
                        epoch: batch.epoch,
                        items: vec![replay],
                    },
                    None,
                )?;
            }
            self.lookup
                .histories
                .get_mut(&item.id)
                .context("missing lookup history")?
                .commit(&tokens[1..]);
        }
        Ok(result)
    }
}
