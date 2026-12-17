use super::{
    CompressedSpan, Compression, Fp8IndexPages, Fp8MlaPages, IndexPlan, WindowPlan, WindowSequence,
    WindowShape,
};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, mem, sync::OnceLock};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CachePool {
    pages: usize,
    tokens_per_page: usize,
}

impl CachePool {
    pub fn new(tokens: usize, tokens_per_page: usize) -> Result<Self> {
        ensure!(
            tokens_per_page > 0
                && tokens_per_page.is_multiple_of(2)
                && tokens >= tokens_per_page
                && tokens.is_multiple_of(tokens_per_page),
            "invalid DeepSeek physical KV pool"
        );
        let pool = Self {
            pages: tokens / tokens_per_page,
            tokens_per_page,
        };
        // Both layouts must address the same slots, with their own byte pitches.
        pool.index(Compression::PerToken)?;
        pool.latent(Compression::PerToken)?;
        Ok(pool)
    }

    pub fn index(self, compression: Compression) -> Result<Fp8IndexPages> {
        Fp8IndexPages::new(self.pages, self.tokens_per_page / compression.stride())
    }

    pub fn tokens_per_page(self) -> usize {
        self.tokens_per_page
    }

    pub fn tokens(self) -> usize {
        self.pages * self.tokens_per_page
    }

    pub fn latent(self, compression: Compression) -> Result<Fp8MlaPages> {
        Fp8MlaPages::new(self.pages, self.tokens_per_page / compression.stride())
    }
}

#[derive(Clone, Copy)]
pub struct CacheSequence<'a> {
    pub window: WindowSequence,
    /// Physical scheduler pages in logical order. Only complete prefix
    /// pages may be shared; each sequence owns its writable page tails.
    pub pages: &'a [u32],
}

pub struct CacheBatch<'a> {
    windows: WindowPlan,
    pool: CachePool,
    requests: &'a [CacheSequence<'a>],
    index: [OnceLock<IndexPlan>; 2],
}

fn validate_pages(
    page_tokens: usize,
    requests: &[CacheSequence<'_>],
    mut record: impl FnMut(u32, u32) -> Option<u32>,
) -> Result<()> {
    const WRITING: u32 = u32::MAX;
    // WindowPlan guarantees distinct request slots. A repeated physical page
    // is legal only if every use is read-only at the same logical position.
    for r in requests {
        let needed = (r.window.start + r.window.rows).div_ceil(page_tokens);
        let pages = r
            .pages
            .get(..needed)
            .context("DeepSeek request pages do not cover its tokens")?;
        let read_only = r.window.start / page_tokens;
        for (logical, &physical) in pages.iter().enumerate() {
            let owner = if logical < read_only {
                logical as u32 + 1
            } else {
                WRITING
            };
            let previous =
                record(physical, owner).context("physical DeepSeek page outside the pool")?;
            ensure!(
                previous == 0 || (owner != WRITING && previous == owner),
                "DeepSeek cache pages alias committed positions or live writes"
            );
        }
    }
    Ok(())
}

impl<'a> CacheBatch<'a> {
    pub fn new(
        shape: WindowShape,
        pool: CachePool,
        requests: &'a [CacheSequence<'a>],
    ) -> Result<Self> {
        let windows = requests.iter().map(|s| s.window).collect::<Vec<_>>();
        let windows = WindowPlan::new(shape, &windows)?;
        let page_tokens = pool.tokens_per_page;
        let referenced = requests.iter().fold(0usize, |count, r| {
            count.saturating_add((r.window.start + r.window.rows).div_ceil(page_tokens))
        });
        // Avoid clearing one entry per pool page for batches with little history.
        if pool.pages <= referenced.saturating_mul(4) {
            let mut owners = vec![0; pool.pages];
            validate_pages(page_tokens, requests, |physical, owner| {
                Some(mem::replace(owners.get_mut(physical as usize)?, owner))
            })?;
        } else {
            let mut owners = HashMap::with_capacity(referenced);
            validate_pages(page_tokens, requests, |physical, owner| {
                ((physical as usize) < pool.pages)
                    .then(|| owners.insert(physical, owner).unwrap_or(0))
            })?;
        }
        Ok(Self {
            windows,
            pool,
            requests,
            index: Default::default(),
        })
    }

    pub fn window(&self) -> &WindowPlan {
        &self.windows
    }

    pub fn pool(&self) -> CachePool {
        self.pool
    }

    pub fn requests(&self) -> &[CacheSequence<'a>] {
        self.requests
    }

    pub fn index(&self, compression: Compression) -> Result<IndexPlan> {
        let slot = match compression {
            Compression::PerToken => 0,
            Compression::GatedPair => 1,
        };
        let cache = &self.index[slot];
        if let Some(plan) = cache.get() {
            return Ok(plan.clone());
        }
        let sequences = self
            .requests
            .iter()
            .map(|r| (r.pages, r.window.start..r.window.start + r.window.rows));
        let plan = IndexPlan::from_sequences(
            self.pool.index(compression)?,
            compression,
            self.windows.shape().context(),
            sequences,
        )?;
        Ok(cache.get_or_init(|| plan).clone())
    }

    pub fn completed_slots(&self, sequence: usize, span: &CompressedSpan) -> Result<Vec<usize>> {
        let seq = self
            .requests
            .get(sequence)
            .context("missing DeepSeek compression sequence")?;
        let mode = match span.stride {
            1 => Compression::PerToken,
            2 => Compression::GatedPair,
            _ => anyhow::bail!("unknown DeepSeek compression stride"),
        };
        ensure!(
            span == &mode.span(seq.window.start, seq.window.rows)?,
            "DeepSeek completed rows do not belong to this request span"
        );
        let page_rows = self.pool.tokens_per_page / mode.stride();
        Ok(span
            .rows
            .clone()
            .map(|row| seq.pages[row / page_rows] as usize * page_rows + row % page_rows)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forks_share_aligned_pages_and_close_odd_pairs_on_the_same_slots_as_indexing() -> Result<()> {
        let pool = CachePool::new(8 * 32, 32)?;
        let requests = [
            CacheSequence {
                window: WindowSequence {
                    slot: 0,
                    start: 33,
                    rows: 3,
                },
                pages: &[6, 1],
            },
            CacheSequence {
                window: WindowSequence {
                    slot: 1,
                    start: 32,
                    rows: 3,
                },
                pages: &[6, 4],
            },
        ];
        let batch = CacheBatch::new(WindowShape::new(16, 2, 8, 128)?, pool, &requests)?;
        let mode = Compression::GatedPair;
        let index = batch.index(mode)?;
        let reuse = batch.index(mode)?;
        assert!(std::ptr::eq(index.page_table(), reuse.page_table()));
        assert!(std::ptr::eq(index.packed_rows(), reuse.packed_rows()));
        assert!(std::ptr::eq(
            index.shared_prefix_keys(),
            reuse.shared_prefix_keys()
        ));
        assert_eq!(
            index.packed_rows(),
            &[0, 17, 0, 17, 0, 18, 2, 16, 2, 17, 2, 17]
        );
        let slots = |seq| batch.completed_slots(seq, &mode.span(requests[seq].window.start, 3)?);
        assert_eq!(index.positions(), &[33, 34, 35, 32, 33, 34]);
        assert_eq!(index.page_table(), &[6, 1, 6, 4]);
        assert_eq!(
            index.rows().iter().map(|r| r.visible).collect::<Vec<_>>(),
            [17, 17, 18, 16, 17, 17]
        );
        assert_eq!(slots(0)?, [16, 17]);
        assert_eq!(slots(1)?, [64]);
        assert_eq!(pool.index(mode)?.rows_per_page(), 16);
        assert_eq!(pool.latent(mode)?.rows_per_page(), 16);
        Ok(())
    }

    #[test]
    fn validates_shared_prefixes_and_writes_in_both_lookup_paths() -> Result<()> {
        let shape = WindowShape::new(16, 2, 8, 128)?;
        fn seq(slot: usize, start: usize, pages: &[u32]) -> CacheSequence<'_> {
            CacheSequence {
                window: WindowSequence {
                    slot,
                    start,
                    rows: 1,
                },
                pages,
            }
        }
        for capacity in [4, 128] {
            let pool = CachePool::new(capacity * 32, 32)?;
            let outside = [capacity as u32];
            let valid =
                |sequences: &[CacheSequence<'_>]| CacheBatch::new(shape, pool, sequences).is_ok();
            assert!(valid(&[seq(0, 32, &[1, 2]), seq(1, 32, &[1, 3])]));
            assert!(!valid(&[seq(0, 0, &[1]), seq(1, 0, &[1])]));
            assert!(!valid(&[seq(0, 0, &[1]), seq(1, 32, &[1, 3])]));
            assert!(!valid(&[seq(1, 32, &[1, 3]), seq(0, 0, &[1])]));
            assert!(!valid(&[seq(0, 32, &[1, 1])]));
            assert!(!valid(&[seq(0, 32, &[1])]));
            assert!(!valid(&[seq(0, 0, &outside)]));
            assert!(!valid(&[seq(0, 64, &[1, 2, 3]), seq(1, 64, &[2, 1, 0])]));
        }
        Ok(())
    }
}
