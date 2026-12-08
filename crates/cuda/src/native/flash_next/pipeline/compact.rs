use super::{Const, Gpu, Ptr, status};
use ampweave_core::scheduler::CompactScoreRow;
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_compact_scores(
        stream: Ptr,
        input: Const,
        source: Const,
        cutoffs: Const,
        partial: Ptr,
        output: Ptr,
        rows: i32,
        vocab: i32,
        cap: i32,
    ) -> i32;
}

const CHUNK: usize = 2048;
const CAPACITY: usize = 4096;

pub(super) struct Compact {
    maximum: CudaSlice<f32>,
    output: CudaSlice<u32>,
    cutoffs: CudaSlice<f32>,
    source: CudaSlice<i32>,
    rows: usize,
    vocabulary: usize,
    capacity: usize,
}

impl Compact {
    pub(super) fn new(gpu: &Gpu, rows: usize, vocabulary: usize) -> Result<Self> {
        let capacity = CAPACITY.min(vocabulary.div_ceil(8));
        Ok(Self {
            maximum: gpu.zeros(rows * vocabulary.div_ceil(CHUNK))?,
            output: gpu.zeros(rows * (2 + 2 * capacity))?,
            cutoffs: gpu.zeros(rows)?,
            source: gpu.zeros(rows)?,
            rows,
            vocabulary,
            capacity,
        })
    }

    fn stride(&self) -> usize {
        2 + 2 * self.capacity
    }

    pub(super) fn download(
        &mut self,
        gpu: &Gpu,
        input: &CudaSlice<f32>,
        projected: usize,
        source: &[i32],
        cutoffs: &[f32],
    ) -> Result<Vec<u32>> {
        let rows = cutoffs.len();
        ensure!(
            rows <= self.rows
                && rows > 0
                && rows == source.len()
                && projected <= input.len() / self.vocabulary
                && source.iter().all(|&i| i >= 0 && (i as usize) < projected),
            "invalid compact score row selection"
        );
        let source = if source.iter().copied().eq(0..rows as i32) {
            std::ptr::null()
        } else {
            gpu.upload_view(source, &mut self.source.slice_mut(..rows))?;
            gpu.read(&self.source)
        };
        gpu.upload_view(cutoffs, &mut self.cutoffs.slice_mut(..rows))?;
        status(
            unsafe {
                ampweave_compact_scores(
                    gpu.raw(),
                    gpu.read(input),
                    source,
                    gpu.read(&self.cutoffs),
                    gpu.write(&mut self.maximum),
                    gpu.write(&mut self.output),
                    rows as i32,
                    self.vocabulary as i32,
                    self.capacity as i32,
                )
            },
            "compact Qwen4 verification scores",
        )?;
        gpu.download_prefix(&self.output, rows * self.stride())
    }

    pub(super) fn views<'a>(
        &self,
        data: &'a [u32],
        cutoffs: &[f32],
    ) -> impl Iterator<Item = CompactScoreRow<'a>> {
        let v = self.vocabulary;
        let cap = self.capacity;
        data.chunks_exact(self.stride())
            .zip(cutoffs.iter().copied())
            .map(move |(row, cutoff)| {
                // An overflow row can still be skipped after an earlier draw rejects the draft.
                let n = row[1] as usize;
                let entries = if n <= cap { &row[2..2 + 2 * n] } else { &[] };
                CompactScoreRow {
                    vocabulary: v,
                    best: f32::from_bits(row[0]),
                    cutoff,
                    entries,
                }
            })
    }
}
