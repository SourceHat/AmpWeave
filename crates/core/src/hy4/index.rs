//! Map HY4's compressed recall to the scheduler's physical KV pages.
use crate::{
    ampweave::PAGE,
    deepseek::{Compression, Fp8IndexPages, IndexPlan, IndexSequence},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
};

#[derive(Clone, Copy)]
pub struct IndexedSequence<'a> {
    pub start: usize,
    pub positions: &'a [[u32; 3]],
    pub pages: &'a [u32],
}

pub struct IndexedBatch<'a> {
    capacity: usize,
    group: usize,
    budget: usize,
    sequences: &'a [IndexedSequence<'a>],
    offsets: Vec<usize>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct GroupWrite {
    pub slot: usize,
    pub first_token: usize,
    /// If nonzero, the first rows come from the sequence's retained partial group.
    pub prior_rows: usize,
    pub new_rows: Range<usize>,
}

pub struct DeviceRecall {
    pub pages: Vec<u32>,
    /// (Page-table base, logical token, scoring-row ordinal or -1).
    pub queries: Vec<[i32; 3]>,
    pub score_plan: Option<IndexPlan>,
    pub score_rows: Vec<i32>,
    pub keys: usize,
    /// The rounded key width this query would use in an independent call.
    pub row_keys: Vec<i32>,
}

impl<'a> IndexedBatch<'a> {
    pub fn new(
        capacity: usize,
        context: usize,
        group: usize,
        budget: usize,
        sequences: &'a [IndexedSequence<'a>],
    ) -> Result<Self> {
        ensure!(
            (PAGE..=i32::MAX as usize).contains(&capacity)
                && capacity.is_multiple_of(PAGE)
                && matches!(group, 2 | 4 | 8)
                && (1..=2048).contains(&budget)
                && !sequences.is_empty(),
            "invalid HY4 indexed cache geometry"
        );
        let mut offsets = vec![0usize];
        let mut owners = HashMap::<u32, (usize, usize, bool)>::new();
        for (seq, r) in sequences.iter().enumerate() {
            let end = r
                .start
                .checked_add(r.positions.len())
                .context("HY4 indexed range overflow")?;
            ensure!(
                end <= context
                    && !r.positions.is_empty()
                    && r.positions
                        .iter()
                        .flatten()
                        .all(|&p| (p as usize) < context)
                    && r.pages.len() >= end.div_ceil(PAGE),
                "invalid HY4 indexed sequence"
            );
            let write_page = r.start / PAGE;
            for (p, &page) in r.pages[..end.div_ceil(PAGE)].iter().enumerate() {
                ensure!(
                    (page as usize) < capacity / PAGE,
                    "HY4 indexed page out of bounds"
                );
                let writable = p >= write_page;
                if let Some(&(owner, logical, other_write)) = owners.get(&page) {
                    ensure!(
                        owner != seq && logical == p && !writable && !other_write,
                        "HY4 indexed requests overlap a writable page"
                    );
                } else {
                    owners.insert(page, (seq, p, writable));
                }
            }
            offsets.push(
                offsets[seq]
                    .checked_add(r.positions.len())
                    .context("HY4 indexed batch overflow")?,
            );
        }
        Ok(Self {
            capacity,
            group,
            budget,
            sequences,
            offsets,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn rows(&self) -> usize {
        *self.offsets.last().expect("initial offset")
    }

    pub fn sequences(&self) -> &'a [IndexedSequence<'a>] {
        self.sequences
    }

    pub fn group(&self) -> usize {
        self.group
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    pub fn index_pages(&self) -> Result<Fp8IndexPages> {
        Fp8IndexPages::new(self.capacity / PAGE, PAGE / self.group)
    }

    pub fn device_recall(&self) -> Result<DeviceRecall> {
        let limit = self.group * self.budget;
        let mut pages = Vec::new();
        let mut queries = Vec::with_capacity(self.rows());
        let mut row_keys = Vec::with_capacity(self.rows());
        let mut score_rows = Vec::new();
        let mut group_positions = Vec::with_capacity(self.sequences.len());
        let mut used_tables = Vec::with_capacity(self.sequences.len());
        let mut keys = 0;
        for r in self.sequences {
            let end = r.start + r.positions.len();
            let table = i32::try_from(pages.len())?;
            let used = &r.pages[..end.div_ceil(PAGE)];
            keys = keys.max(end.min(limit));
            pages.extend_from_slice(used);
            used_tables.push(used);
            let mut groups = Vec::new();
            for token in r.start..end {
                row_keys.push((token + 1).min(limit).next_multiple_of(16).try_into()?);
                let score = if token >= limit && self.budget > 1 {
                    let row = i32::try_from(score_rows.len())?;
                    score_rows.push(i32::try_from(queries.len())?);
                    // The shared scorer counts positions inclusively; HY4
                    // scores completed groups before its own group.
                    groups.push(token / self.group - 1);
                    row
                } else {
                    -1
                };
                queries.push([table, i32::try_from(token)?, score]);
            }
            group_positions.push(groups);
        }
        let score_plan = if score_rows.is_empty() {
            None
        } else {
            let layout = self.index_pages()?;
            let seq = used_tables
                .iter()
                .zip(&group_positions)
                .map(|(pages, positions)| IndexSequence { pages, positions })
                .collect::<Vec<_>>();
            Some(IndexPlan::new(
                layout,
                Compression::PerToken,
                layout.slots(),
                &seq,
            )?)
        };
        Ok(DeviceRecall {
            pages,
            queries,
            score_plan,
            score_rows,
            keys: keys.next_multiple_of(16),
            row_keys,
        })
    }

    fn query(&self, row: usize) -> Result<(&IndexedSequence<'_>, usize)> {
        ensure!(row < self.rows(), "missing HY4 indexed query");
        let seq = self.offsets.partition_point(|&offset| offset <= row) - 1;
        let r = &self.sequences[seq];
        Ok((r, r.start + row - self.offsets[seq]))
    }

    fn resolve(r: &IndexedSequence<'_>, token: usize) -> usize {
        r.pages[token / PAGE] as usize * PAGE + token % PAGE
    }

    pub fn token_slots(&self) -> impl Iterator<Item = usize> + '_ {
        self.sequences
            .iter()
            .flat_map(|r| (r.start..r.start + r.positions.len()).map(|t| Self::resolve(r, t)))
    }

    pub fn completed_groups(&self, seq: usize) -> Result<Vec<GroupWrite>> {
        let r = self
            .sequences
            .get(seq)
            .context("missing HY4 indexed sequence")?;
        let group = self.group;
        let end = r.start + r.positions.len();
        let offset = self.offsets[seq];
        Ok((r.start / group..end / group)
            .map(|g| {
                let first = g * group;
                let append = first.max(r.start);
                GroupWrite {
                    slot: Self::resolve(r, first) / group,
                    first_token: first,
                    prior_rows: append - first,
                    new_rows: offset + (append - r.start)..offset + (first + group - r.start),
                }
            })
            .collect())
    }

    /// For short queries no index scoring is needed. Otherwise score only
    /// groups that completed before the current group.
    pub fn score_width(&self, row: usize) -> Result<usize> {
        let (_, token) = self.query(row)?;
        Ok(if token < self.group * self.budget {
            0
        } else {
            token / self.group
        })
    }

    pub fn selected_slots(&self, row: usize, previous_groups: &[u32]) -> Result<Vec<usize>> {
        let (r, token) = self.query(row)?;
        let end = token + 1;
        let group = self.group;
        if end <= group * self.budget {
            ensure!(
                previous_groups.is_empty(),
                "short HY4 input does not use index winners"
            );
            return Ok((0..end).map(|t| Self::resolve(r, t)).collect());
        }
        ensure!(
            previous_groups.len() == self.budget - 1,
            "HY4 recall result has the wrong group count"
        );
        let current = token / group;
        let mut used = HashSet::with_capacity(previous_groups.len());
        let mut slots = Vec::with_capacity(self.budget * group);
        for &p in previous_groups {
            let p = p as usize;
            ensure!(
                p < current && used.insert(p),
                "HY4 recall picked an invalid or repeated group"
            );
            slots.extend((p * group..(p + 1) * group).map(|t| Self::resolve(r, t)));
        }
        slots.extend((current * group..end).map(|t| Self::resolve(r, t)));
        Ok(slots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_a_page_only_closes_completed_groups() -> Result<()> {
        let sequences = [
            IndexedSequence {
                start: 254,
                positions: &[[0; 3]; 7],
                pages: &[2, 0],
            },
            IndexedSequence {
                start: 0,
                positions: &[[0; 3]; 3],
                pages: &[1],
            },
        ];
        let plan = IndexedBatch::new(PAGE * 3, 1024, 4, 64, &sequences)?;
        assert_eq!(
            plan.token_slots().collect::<Vec<_>>(),
            [766, 767, 0, 1, 2, 3, 4, 256, 257, 258]
        );
        assert_eq!(
            plan.completed_groups(0)?,
            [
                GroupWrite {
                    slot: 191,
                    first_token: 252,
                    prior_rows: 2,
                    new_rows: 0..2
                },
                GroupWrite {
                    slot: 0,
                    first_token: 256,
                    prior_rows: 0,
                    new_rows: 2..6
                },
            ]
        );
        assert!(plan.completed_groups(1)?.is_empty());
        assert_eq!(plan.score_width(1)?, 0);
        assert_eq!(plan.selected_slots(1, &[])?.len(), 256);
        assert_eq!(plan.score_width(2)?, 64);
        let picks = (1..64).rev().collect::<Vec<_>>();
        let slots = plan.selected_slots(2, &picks)?;
        assert_eq!(slots.len(), 253);
        assert_eq!(&slots[..4], &[764, 765, 766, 767]);
        assert_eq!(slots.last(), Some(&0));
        assert!(plan.selected_slots(2, &[0; 63]).is_err());
        assert!(
            plan.selected_slots(2, &(2..65).collect::<Vec<_>>())
                .is_err()
        );
        assert_eq!(plan.selected_slots(9, &[])?, [256, 257, 258]);
        let device = plan.device_recall()?;
        assert_eq!(device.pages, [2, 0, 1]);
        assert_eq!(device.score_rows, [2, 3, 4, 5, 6]);
        assert_eq!(device.queries[2], [0, 256, 0]);
        assert_eq!(device.queries[9], [2, 2, -1]);
        assert_eq!(device.keys, 256);
        assert_eq!(device.score_plan.unwrap().max_visible(), 65);
        Ok(())
    }

    #[test]
    fn decode_geometry_uses_each_queries_own_causal_key_width() -> Result<()> {
        let sequences = [
            IndexedSequence {
                start: 77,
                positions: &[[77; 3]; 6],
                pages: &[0],
            },
            IndexedSequence {
                start: 15,
                positions: &[[15; 3]; 2],
                pages: &[1],
            },
        ];
        let recall = IndexedBatch::new(2 * PAGE, 1024, 4, 64, &sequences)?.device_recall()?;
        assert_eq!(recall.keys, 96);
        assert_eq!(recall.row_keys, [80, 80, 80, 96, 96, 96, 16, 32]);
        Ok(())
    }

    #[test]
    fn only_complete_read_only_pages_can_be_shared() -> Result<()> {
        let a = IndexedSequence {
            start: PAGE,
            positions: &[[1; 3]],
            pages: &[2, 0],
        };
        let b = IndexedSequence {
            pages: &[2, 1],
            ..a
        };
        assert!(IndexedBatch::new(3 * PAGE, 1024, 4, 64, &[a, b]).is_ok());
        assert!(IndexedBatch::new(3 * PAGE, 1024, 4, 64, &[a, a]).is_err());
        let overlap = IndexedSequence {
            start: PAGE - 1,
            ..b
        };
        assert!(IndexedBatch::new(3 * PAGE, 1024, 4, 64, &[a, overlap]).is_err());
        Ok(())
    }
}
