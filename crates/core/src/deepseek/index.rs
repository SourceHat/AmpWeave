use super::Compression;
use anyhow::{Context, Result, ensure};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fp8IndexPages {
    page_count: usize,
    rows: usize,
    stride: usize,
}

impl Fp8IndexPages {
    pub const HEAD: usize = 128;
    const SCALE: usize = size_of::<f32>();

    pub fn new(page_count: usize, rows_per_page: usize) -> Result<Self> {
        ensure!(
            page_count > 0
                && rows_per_page > 0
                && page_count
                    .checked_mul(rows_per_page)
                    .is_some_and(|n| n <= i32::MAX as usize),
            "invalid DeepSeek index cache geometry"
        );
        let stride = rows_per_page
            .checked_mul(Self::HEAD + Self::SCALE)
            .and_then(|n| n.checked_next_multiple_of(128))
            .context("DeepSeek index page overflow")?;
        ensure!(
            stride.checked_mul(page_count).is_some(),
            "DeepSeek index pool overflow"
        );
        Ok(Self {
            page_count,
            rows: rows_per_page,
            stride,
        })
    }

    pub fn page_count(self) -> usize {
        self.page_count
    }
    pub fn rows_per_page(self) -> usize {
        self.rows
    }
    pub fn page_bytes(self) -> usize {
        self.stride
    }
    pub fn slots(self) -> usize {
        self.page_count * self.rows
    }
    pub fn bytes(self) -> usize {
        self.page_count * self.stride
    }
}

pub struct IndexSequence<'a> {
    /// Logical page order, with physical page numbers in the shared pool.
    pub pages: &'a [u32],
    /// Original token positions for the score rows in this batch.
    pub positions: &'a [usize],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexRow {
    pub table: i32,
    pub visible: i32,
}

#[derive(Clone)]
pub struct IndexPlan(Arc<Plan>);

struct Plan {
    pages: Fp8IndexPages,
    mode: Compression,
    table: Vec<u32>,
    rows: Vec<IndexRow>,
    positions: Vec<u32>,
    maximum: usize,
    scorer: OnceLock<ScorerPlan>,
}

struct ScorerPlan {
    rows: Vec<i32>,
    shared: Vec<i32>,
}

impl IndexPlan {
    pub fn new(
        pages: Fp8IndexPages,
        mode: Compression,
        context: usize,
        sequences: &[IndexSequence<'_>],
    ) -> Result<Self> {
        Self::from_sequences(
            pages,
            mode,
            context,
            sequences
                .iter()
                .map(|s| (s.pages, s.positions.iter().copied())),
        )
    }

    pub(super) fn from_sequences<'a, P: ExactSizeIterator<Item = usize>>(
        pages: Fp8IndexPages,
        mode: Compression,
        context: usize,
        sequences: impl IntoIterator<Item = (&'a [u32], P)>,
    ) -> Result<Self> {
        ensure!(
            (1..=u32::MAX as usize).contains(&context),
            "invalid DeepSeek index context"
        );
        let mut plan = Plan {
            pages,
            mode,
            table: Vec::new(),
            rows: Vec::new(),
            positions: Vec::new(),
            maximum: 0,
            scorer: OnceLock::new(),
        };
        for (sequence_pages, positions) in sequences {
            if positions.len() == 0 {
                continue;
            }
            let table = i32::try_from(plan.table.len())?;
            let mut max_visible = 0;
            for position in positions {
                ensure!(
                    position < context,
                    "DeepSeek index position exceeds context"
                );
                let visible = (position + 1) / mode.stride();
                ensure!(
                    visible <= pages.slots(),
                    "DeepSeek visible span exceeds the index pool"
                );
                max_visible = max_visible.max(visible);
                plan.rows.push(IndexRow {
                    table,
                    visible: visible as i32,
                });
                plan.positions.push(position as u32);
            }
            let used = max_visible.div_ceil(pages.rows_per_page());
            ensure!(
                sequence_pages.len() >= used,
                "missing DeepSeek index pages for a visible row"
            );
            ensure!(
                sequence_pages[..used]
                    .iter()
                    .all(|&p| (p as usize) < pages.page_count()),
                "physical DeepSeek index page outside the pool"
            );
            plan.table.extend_from_slice(&sequence_pages[..used]);
            if used == 0 {
                // CUDA never dereferences this slot. Still give each sequence a valid base.
                plan.table.push(0);
            }
            plan.maximum = plan.maximum.max(max_visible);
        }
        ensure!(!plan.rows.is_empty(), "empty DeepSeek index batch");
        Ok(Self(Arc::new(plan)))
    }

    pub fn pages(&self) -> Fp8IndexPages {
        self.0.pages
    }
    pub fn mode(&self) -> Compression {
        self.0.mode
    }
    pub fn rows(&self) -> &[IndexRow] {
        &self.0.rows
    }
    pub fn page_table(&self) -> &[u32] {
        &self.0.table
    }
    pub fn positions(&self) -> &[u32] {
        &self.0.positions
    }
    pub fn max_visible(&self) -> usize {
        self.0.maximum
    }

    pub fn packed_rows(&self) -> &[i32] {
        &self.scorer().rows
    }

    /// Common physical prefix with the preceding row, in logical keys.
    /// Rows using the same table need no limit.
    pub fn shared_prefix_keys(&self) -> &[i32] {
        &self.scorer().shared
    }

    fn scorer(&self) -> &ScorerPlan {
        self.0.scorer.get_or_init(|| ScorerPlan {
            rows: self
                .0
                .rows
                .iter()
                .flat_map(|r| [r.table, r.visible])
                .collect(),
            shared: self.0.shared_prefix_keys(),
        })
    }
}

impl Plan {
    fn shared_prefix_keys(&self) -> Vec<i32> {
        let mut shared = vec![i32::MAX; self.rows.len()];
        let mut previous = None::<&[u32]>;
        let mut row = 0;
        while let Some(first) = self.rows.get(row) {
            let next = row + self.rows[row..].partition_point(|r| r.table == first.table);
            let end = self
                .rows
                .get(next)
                .map_or(self.table.len(), |r| r.table as usize);
            let pages = &self.table[first.table as usize..end];
            if let Some(previous) = previous {
                let identical = previous
                    .iter()
                    .zip(pages)
                    .take_while(|(a, b)| a == b)
                    .count();
                shared[row] = (identical * self.pages.rows_per_page()) as i32;
            }
            previous = Some(pages);
            row = next;
        }
        shared
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_pairs_and_prefix_pages_stay_request_local() -> Result<()> {
        let pages = Fp8IndexPages::new(8, 32)?;
        let zipped = IndexPlan::new(
            pages,
            Compression::GatedPair,
            512,
            &[
                IndexSequence {
                    pages: &[6, 2, 5],
                    positions: &[0, 1, 62, 63, 64, 65],
                },
                IndexSequence {
                    pages: &[6, 4],
                    positions: &[65],
                },
            ],
        )?;
        assert_eq!(zipped.page_table(), &[6, 2, 6, 4]);
        assert_eq!(
            zipped.rows().iter().map(|x| x.visible).collect::<Vec<_>>(),
            [0, 1, 31, 32, 32, 33, 33]
        );
        assert_eq!(zipped.rows()[6].table, 2);
        assert_eq!(&zipped.shared_prefix_keys()[5..], &[i32::MAX, 32]);
        assert_eq!(zipped.max_visible(), 33);
        assert_eq!(pages.page_bytes(), 4224);
        assert!(
            IndexPlan::new(
                pages,
                Compression::GatedPair,
                512,
                &[IndexSequence {
                    pages: &[6],
                    positions: &[65]
                }]
            )
            .is_err()
        );
        assert!(
            IndexPlan::new(
                pages,
                Compression::GatedPair,
                512,
                &[IndexSequence {
                    pages: &[6, 8],
                    positions: &[65]
                }]
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn sharing_stops_at_the_first_different_or_missing_page() -> Result<()> {
        let pages = Fp8IndexPages::new(9, 64)?;
        let plan = IndexPlan::new(
            pages,
            Compression::PerToken,
            512,
            &[
                IndexSequence {
                    pages: &[5, 7, 0],
                    positions: &[190, 191],
                },
                IndexSequence {
                    pages: &[5, 7, 8],
                    positions: &[189, 191],
                },
                IndexSequence {
                    pages: &[5, 7, 8],
                    positions: &[126, 127],
                },
                IndexSequence {
                    pages: &[6, 7, 8],
                    positions: &[191],
                },
            ],
        )?;
        assert_eq!(
            plan.shared_prefix_keys(),
            [i32::MAX, i32::MAX, 128, i32::MAX, 128, i32::MAX, 0]
        );
        Ok(())
    }
}
