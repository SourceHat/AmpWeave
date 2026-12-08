use super::{Const, Gpu, Ptr, status};
use ampweave_core::ampweave::PAGE;
use anyhow::Result;
use cudarc::driver::{CudaSlice, CudaView};
use std::ops::Range;

#[cfg(test)]
mod device_test;

unsafe extern "C" {
    fn ampweave_glm5_gather_pools(
        stream: Ptr,
        pooled: Const,
        pages: Const,
        output: Ptr,
        first: i32,
        count: i32,
        width: i32,
        group: i32,
    ) -> i32;
}

#[derive(Default)]
pub(super) struct PageRuns {
    runs: Vec<(usize, u32)>,
    len: usize,
}

impl PageRuns {
    pub(super) fn new(pages: &[u32]) -> Self {
        let mut runs = Self::default();
        runs.stage(pages, 0);
        runs
    }

    pub(super) fn stage(&mut self, pages: &[u32], keep: usize) {
        self.runs
            .truncate(self.runs.partition_point(|&(at, _)| at < keep));
        for (i, &page) in pages.iter().enumerate().skip(keep) {
            if i == 0 || page.checked_sub(1) != Some(pages[i - 1]) {
                self.runs.push((i, page));
            }
        }
        self.len = pages.len();
    }

    /// Translate a logical pool span to FP16 words in one physical run.
    pub(super) fn pooled_words(
        &self,
        first: usize,
        count: usize,
        group: usize,
        width: usize,
    ) -> Option<Range<usize>> {
        let pools_per_page = PAGE / group;
        let page = first / pools_per_page;
        let last = first.checked_add(count.checked_sub(1)?)? / pools_per_page;
        let after = self.runs.partition_point(|&(at, _)| at <= page);
        let &(at, physical) = self.runs.get(after.checked_sub(1)?)?;
        if last >= self.runs.get(after).map_or(self.len, |&(at, _)| at) {
            return None;
        }
        let start =
            ((physical as usize + page - at) * pools_per_page + first % pools_per_page) * width;
        // Match the alignment of the existing CUDA scratch allocation.
        start
            .is_multiple_of(128)
            .then(|| start..start + count * width)
    }

    pub(super) fn keys<'a>(
        &self,
        gpu: &Gpu,
        pool: &'a CudaSlice<u16>,
        pages: Const,
        scratch: &'a mut CudaSlice<u16>,
        logical: Range<usize>,
        (group, width): (usize, usize),
    ) -> Result<CudaView<'a, u16>> {
        let count = logical.len();
        if let Some(words) = self.pooled_words(logical.start, count, group, width) {
            return Ok(pool.slice(words));
        }
        status(
            unsafe {
                ampweave_glm5_gather_pools(
                    gpu.raw(),
                    gpu.read(pool),
                    pages,
                    gpu.write(scratch),
                    logical.start.try_into()?,
                    count.try_into()?,
                    width.try_into()?,
                    group.try_into()?,
                )
            },
            "gather pooled attention keys",
        )?;
        Ok(scratch.slice(..count * width))
    }
}

#[cfg(test)]
#[test]
fn pool_runs_follow_growth_fragmentation_and_reuse() {
    let group = 4;
    let per_page = PAGE / group;
    let width = 128;
    let mut runs = PageRuns::new(&[21, 22, 23, 7, 8, 9]);
    let at = |page, offset| (page * per_page + offset) * width;
    assert_eq!(
        runs.pooled_words(3, 2 * per_page, group, width),
        Some(at(21, 3)..at(23, 3))
    );
    assert_eq!(
        runs.pooled_words(2 * per_page + 3, per_page, group, width),
        None
    );
    assert_eq!(
        runs.pooled_words(3 * per_page, 3 * per_page, group, width),
        Some(at(7, 0)..at(10, 0))
    );
    assert_eq!(runs.pooled_words(6 * per_page, 1, group, width), None);
    runs.stage(&[21, 22], 2);
    assert_eq!(runs.pooled_words(2 * per_page, 1, group, width), None);
    runs.stage(&[21, 22, 23, 24, 42, 41], 2);
    assert_eq!(
        runs.pooled_words(3 * per_page, per_page, group, width),
        Some(at(24, 0)..at(25, 0))
    );
    assert_eq!(
        runs.pooled_words(4 * per_page, 2 * per_page, group, width),
        None
    );
    runs.stage(&[8, 9, 10], 0);
    assert_eq!(
        runs.pooled_words(0, 3 * per_page, group, width),
        Some(at(8, 0)..at(11, 0))
    );
    assert_eq!(runs.pooled_words(0, 0, group, width), None);
}
