use anyhow::{Context, Result, ensure};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowShape {
    width: usize,
    slots: usize,
    batch: usize,
    context: usize,
    ring_rows: usize,
}

impl WindowShape {
    pub fn new(width: usize, slots: usize, batch: usize, context: usize) -> Result<Self> {
        let ring_rows = width
            .checked_mul(slots)
            .context("DeepSeek window pool overflow")?;
        ensure!(
            width > 0
                && width <= context
                && context <= u32::MAX as usize
                && slots > 0
                && batch > 0
                && ring_rows
                    .checked_add(batch)
                    .is_some_and(|x| x <= i32::MAX as usize),
            "invalid DeepSeek rolling window shape"
        );
        Ok(Self {
            width,
            slots,
            batch,
            context,
            ring_rows,
        })
    }

    pub fn width(self) -> usize {
        self.width
    }
    pub fn slots(self) -> usize {
        self.slots
    }
    pub fn context(self) -> usize {
        self.context
    }
    pub fn rows(self) -> usize {
        self.ring_rows + self.batch
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowSequence {
    pub slot: usize,
    pub start: usize,
    pub rows: usize,
}

pub struct WindowPlan {
    shape: WindowShape,
    sequences: Vec<WindowSequence>,
    offsets: Vec<usize>,
    positions: Vec<u32>,
}

impl WindowPlan {
    pub fn new(shape: WindowShape, requests: &[WindowSequence]) -> Result<Self> {
        let mut used = BTreeSet::new();
        let mut offsets = vec![0];
        let mut positions = Vec::new();
        for seq in requests {
            let end = seq
                .start
                .checked_add(seq.rows)
                .context("DeepSeek window positions overflow")?;
            let offset = positions
                .len()
                .checked_add(seq.rows)
                .context("DeepSeek window batch overflow")?;
            ensure!(
                seq.slot < shape.slots
                    && seq.rows > 0
                    && end <= shape.context
                    && offset <= shape.batch
                    && used.insert(seq.slot),
                "invalid or repeated DeepSeek window request"
            );
            positions.extend((seq.start..end).map(|p| p as u32));
            offsets.push(offset);
        }
        ensure!(!positions.is_empty(), "empty DeepSeek window plan");
        Ok(Self {
            shape,
            sequences: requests.to_vec(),
            offsets,
            positions,
        })
    }

    pub fn shape(&self) -> WindowShape {
        self.shape
    }
    pub fn positions(&self) -> &[u32] {
        &self.positions
    }
    pub fn sequences(&self) -> &[WindowSequence] {
        &self.sequences
    }

    pub fn staging_slot(&self, row: usize) -> Option<usize> {
        (row < self.positions.len())
            .then_some(self.shape.ring_rows)
            .map(|base| base + row)
    }

    /// A new key stays in staging until every query in the batch has used it.
    /// Old keys keep their original ring slots during the whole forward pass.
    pub fn visible(&self, row: usize) -> Option<impl Iterator<Item = usize> + '_> {
        let &token = self.positions.get(row)?;
        let request = self.offsets.partition_point(|&at| at <= row) - 1;
        let seq = self.sequences[request];
        let width = self.shape.width;
        let end = token as usize + 1;
        let stage = self.shape.ring_rows + self.offsets[request];
        Some((end.saturating_sub(width)..end).map(move |p| {
            if p < seq.start {
                seq.slot * width + p % width
            } else {
                stage + p - seq.start
            }
        }))
    }

    /// Unlike the causal target window, a DSpark block uses the full
    /// preceding window plus its own temporary keys for every query.
    pub fn visible_block(&self, request: usize) -> Option<impl Iterator<Item = usize>> {
        let seq = *self.sequences.get(request)?;
        let width = self.shape.width;
        let stage = self.shape.ring_rows + self.offsets[request];
        Some(
            (seq.start.saturating_sub(width)..seq.start)
                .map(move |p| seq.slot * width + p % width)
                .chain(stage..stage + seq.rows),
        )
    }

    /// Return (staged source, ring destination) for the newest retained keys.
    /// Speculative rows after each accepted count never advance the ring.
    pub fn commit(&self, accepted: &[usize]) -> Result<Vec<(usize, usize)>> {
        ensure!(
            accepted.len() == self.sequences.len(),
            "invalid DeepSeek window commit"
        );
        let width = self.shape.width;
        let mut copies = Vec::new();
        for (i, (&n, seq)) in accepted.iter().zip(&self.sequences).enumerate() {
            ensure!(n <= seq.rows, "accepted more DeepSeek rows than staged");
            for r in n.saturating_sub(width)..n {
                let src = self.shape.ring_rows + self.offsets[i] + r;
                let dst = seq.slot * width + (seq.start + r) % width;
                copies.push((src, dst));
            }
        }
        Ok(copies)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_prefill_preserves_old_rows_until_all_queries_finish() -> Result<()> {
        let shape = WindowShape::new(4, 2, 12, 100)?;
        let plan = WindowPlan::new(
            shape,
            &[
                WindowSequence {
                    slot: 1,
                    start: 7,
                    rows: 7,
                },
                WindowSequence {
                    slot: 0,
                    start: 15,
                    rows: 3,
                },
            ],
        )?;
        let slots = |i| plan.visible(i).map(|r| r.collect::<Vec<_>>()).unwrap();
        assert_eq!(slots(0), [4, 5, 6, 8]);
        assert_eq!(slots(3), [8, 9, 10, 11]);
        assert_eq!(slots(6), [11, 12, 13, 14]);
        assert_eq!(slots(7), [0, 1, 2, 15]);
        assert_eq!(slots(9), [2, 15, 16, 17]);
        let block = |i| plan.visible_block(i).unwrap().collect::<Vec<_>>();
        assert_eq!(block(0), [7, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]);
        assert_eq!(block(1), [3, 0, 1, 2, 15, 16, 17]);
        assert!(plan.visible_block(2).is_none());
        assert_eq!(
            plan.commit(&[7, 3])?,
            [
                (11, 6),
                (12, 7),
                (13, 4),
                (14, 5),
                (15, 3),
                (16, 0),
                (17, 1)
            ]
        );
        assert_eq!(plan.commit(&[2, 0])?, [(8, 7), (9, 4)]);
        assert!(plan.commit(&[8, 0]).is_err());
        Ok(())
    }

    #[test]
    fn invalid_slots_and_context_do_not_publish_a_plan() -> Result<()> {
        let s = WindowShape::new(4, 1, 4, 16)?;
        let one = WindowSequence {
            slot: 0,
            start: 10,
            rows: 1,
        };
        assert!(WindowPlan::new(s, &[one, one]).is_err());
        assert!(WindowPlan::new(s, &[WindowSequence { start: 16, ..one }]).is_err());
        assert!(WindowPlan::new(s, &[WindowSequence { rows: 5, ..one }]).is_err());
        Ok(())
    }
}
