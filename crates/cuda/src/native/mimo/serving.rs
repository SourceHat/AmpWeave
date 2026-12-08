//! Bind scheduler requests and paired global/local prefix state to a MiMo pipeline.
use super::{runner::Runner, stage::Work};
use ampweave_core::{
    ampweave::{PAGE, vision::ImageInput},
    scheduler::{Batch, GenerationRow, InklingPrefixPolicy, RequestId, ScoreRow, SnapshotKey},
};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

const PREFIX_SLOTS: usize = InklingPrefixPolicy::Exact.rings();

pub struct Serving {
    runner: Runner,
    slots: usize,
    context: usize,
    live: BTreeMap<RequestId, (usize, usize)>,
    saved: BTreeMap<SnapshotKey, usize>,
}

impl Serving {
    pub fn state_slots(slots: usize) -> usize {
        slots + PREFIX_SLOTS
    }

    pub fn new(runner: Runner, slots: usize, context: usize) -> Self {
        Self {
            runner,
            slots,
            context,
            live: BTreeMap::new(),
            saved: BTreeMap::new(),
        }
    }

    pub fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.runner.release_images(
            self.live
                .iter()
                .filter_map(|(id, &(slot, _))| (!live.contains(id)).then_some(slot))
                .collect(),
        )?;
        self.live.retain(|id, _| live.contains(id));
        for &id in live {
            if !self.live.contains_key(&id) {
                let slot = (0..self.slots)
                    .find(|i| !self.live.values().any(|&(slot, _)| slot == *i))
                    .context("no MiMo live state slot")?;
                self.live.insert(id, (slot, 0));
            }
        }
        for &(id, key) in restore {
            let from = *self.saved.get(&key).context("missing MiMo prefix state")?;
            let &(to, cursor) = self.live.get(&id).context("missing MiMo request state")?;
            ensure!(cursor == 0, "MiMo prefix restore requires a new request");
            self.runner.copy_local_state(from, to)?;
            self.live.insert(id, (to, key.tokens));
        }
        self.saved.retain(|key, _| retained.contains(key));
        Ok(())
    }

    pub fn prepare_images(&self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        let &(slot, _) = self.live.get(&id).context("missing MiMo image request")?;
        self.runner.prepare_images(slot, images)
    }

    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.generate(batch, false, &[])?
            .into_iter()
            .map(|(id, row)| match row {
                GenerationRow::Single(ScoreRow::Logits(row)) => Ok((id, row)),
                _ => anyhow::bail!("MiMo returned an unexpected generation row"),
            })
            .collect()
    }

    pub fn draft_depth(&self) -> usize {
        self.runner.draft_depth()
    }

    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<()> {
        let &(slot, cursor) = self
            .live
            .get(&key.request)
            .context("unknown MiMo snapshot owner")?;
        ensure!(
            cursor == key.tokens && cursor > 0 && cursor.is_multiple_of(PAGE),
            "unaligned MiMo snapshot"
        );
        let to = (self.slots..Self::state_slots(self.slots))
            .find(|i| !self.saved.values().any(|used| used == i))
            .context("no MiMo prefix state slot")?;
        self.runner.copy_local_state(slot, to)?;
        self.saved.insert(key, to);
        Ok(())
    }

    pub fn generate(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        ensure!(
            limits.is_empty()
                || (greedy && self.draft_depth() == 1 && limits.len() == batch.items.len()),
            "invalid MiMo draft limits"
        );
        let mut scores = Vec::new();
        for (i, item) in batch.items.iter().enumerate() {
            let &(slot, base) = self.live.get(&item.id).context("unknown MiMo request")?;
            let rows = item.tokens.len();
            let end = base.checked_add(rows).context("MiMo position overflow")?;
            ensure!(
                base == item.start_pos && rows != 0 && end <= self.context,
                "MiMo work is out of sequence"
            );
            let verify = limits.get(i) == Some(&1);
            if verify {
                ensure!(
                    !item.prefill
                        && !item.save_state
                        && end < self.context
                        && end.div_ceil(PAGE) == (end + 1).div_ceil(PAGE),
                    "MiMo cannot speculate across a cache boundary"
                );
            }
            let pages = item
                .pages
                .get(..end.div_ceil(PAGE))
                .context("MiMo request lacks owned pages")?
                .to_vec();
            let work = Work {
                slot,
                base,
                rows,
                pages,
                logits: item.logits,
            };
            let mut committed = end;
            if let Some(row) = self.runner.generate(&item.tokens, &work, greedy, verify)? {
                if matches!(row, GenerationRow::Single(ScoreRow::Invalid)) {
                    scores.push((item.id, row));
                    continue;
                }
                if let GenerationRow::Verified { tokens, .. } = &row {
                    committed += tokens.len() - 1;
                }
                scores.push((item.id, row));
            }
            self.live.insert(item.id, (slot, committed));
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
        }
        Ok(scores)
    }

    pub fn warmup(&self, token: u32) -> Result<()> {
        let work = Work {
            slot: 0,
            base: 0,
            rows: 1,
            pages: vec![0],
            logits: true,
        };
        let row = self
            .runner
            .forward(&[token], &work)?
            .context("MiMo warmup returned no scores")?;
        ensure!(
            !row.is_empty() && row.iter().all(|x| x.is_finite()),
            "MiMo warmup returned invalid scores"
        );
        Ok(())
    }
}
