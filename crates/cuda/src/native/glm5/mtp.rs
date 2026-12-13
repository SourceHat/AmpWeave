//! One-token MTP with a device-resident carry and its own sparse Q8 cache.
use super::{
    super::Gpu,
    draft::{Block, Workspace},
    edge::{HiddenWorkspace, Output},
    peer::{DraftLink, Embeddings},
    sparse::{Batch, Cache, Precision, Sequence},
};
use ampweave_core::{ampweave::PAGE, glm5::draft::Pack, scheduler::PageIds};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::ops::Range;

pub(super) struct Lesson {
    pub rows: Range<usize>,
    pub position: usize,
    pub slot: usize,
    pub pages: PageIds,
    /// The first input already entered draft KV during the proposal pass.
    pub skip: usize,
}

pub(super) struct Mtp {
    model: Block,
    work: Workspace,
    hidden: HiddenWorkspace,
    cache: Cache,
    carry: Vec<CudaSlice<u16>>,
    shifted: CudaSlice<u16>,
    embedding: CudaSlice<u16>,
    width: usize,
    pool: usize,
}

impl Mtp {
    pub fn load(
        gpu: &Gpu,
        pack: &Pack<'_>,
        output: &Output,
        pool: usize,
        rows: usize,
        slots: usize,
    ) -> Result<Self> {
        let width = pack.text().hidden_size;
        let model = Block::load(gpu, pack)?;
        Ok(Self {
            work: model.workspace(gpu, rows)?,
            cache: model.cache(gpu, pool, slots, Precision::Q8)?,
            hidden: output.hidden_workspace(gpu, rows)?,
            carry: (0..slots)
                .map(|_| gpu.zeros(width))
                .collect::<Result<_>>()?,
            shifted: gpu.zeros(rows * width)?,
            embedding: gpu.zeros(rows * width)?,
            model,
            width,
            pool,
        })
    }

    pub fn restore(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        ensure!(
            from != to && from.max(to) < self.carry.len(),
            "invalid GLM5 draft slot copy"
        );
        let (left, right) = self.carry.split_at_mut(from.max(to));
        if from < to {
            gpu.copy(&left[from], &mut right[0])?;
        } else {
            gpu.copy(&right[0], &mut left[to])?;
        }
        self.cache.forget_tail(to)
    }

    pub fn propose(
        &mut self,
        gpu: &Gpu,
        sequences: &[Sequence<'_>],
        embeddings: &Embeddings,
        link: &mut DraftLink,
    ) -> Result<&CudaSlice<u16>> {
        let batch = Batch::new(gpu, self.pool, sequences)?;
        ensure!(
            sequences.iter().all(|s| s.rows == 1 && s.base > 0)
                && embeddings.len() == batch.rows() * self.width,
            "invalid GLM5 MTP proposal batch"
        );
        let w = self.width;
        link.copy(gpu, embeddings, &mut self.embedding, batch.rows() * w)?;
        for (i, seq) in sequences.iter().enumerate() {
            let carry = self
                .carry
                .get(seq.slot)
                .context("invalid GLM5 draft slot")?;
            gpu.stream
                .memcpy_dtod(carry, &mut self.shifted.slice_mut(i * w..(i + 1) * w))?;
        }
        self.model.forward(
            gpu,
            &mut self.work,
            &mut self.cache,
            &self.embedding,
            &self.shifted,
            &batch,
        )
    }

    pub fn teach(
        &mut self,
        gpu: &Gpu,
        output: &Output,
        residual: &CudaSlice<f32>,
        lessons: &[Lesson],
        embeddings: &Embeddings,
        link: &mut DraftLink,
    ) -> Result<()> {
        let select = lessons
            .iter()
            .flat_map(|s| s.rows.clone())
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let target = output.normalize_rows(gpu, &mut self.hidden, residual, &select)?;
        let w = self.width;
        let mut target_row = 0;
        let mut draft_row = 0;
        let mut sequences = Vec::with_capacity(lessons.len());
        for s in lessons {
            let n = s.rows.len();
            ensure!(
                n > 0 && s.skip <= 1 && s.skip <= n,
                "invalid GLM5 draft lesson"
            );
            let next = target_row + n;
            let carry = self
                .carry
                .get_mut(s.slot)
                .context("invalid GLM5 draft slot")?;
            let count = n - s.skip;
            if count > 0 {
                let mut first = self.shifted.slice_mut(draft_row * w..(draft_row + 1) * w);
                if s.skip != 0 {
                    // The proposed input used the old carry. Its successor
                    // uses the freshly verified target hidden state.
                    gpu.stream.memcpy_dtod(
                        &target.slice(target_row * w..(target_row + 1) * w),
                        &mut first,
                    )?;
                } else if s.position == 0 {
                    gpu.stream.memset_zeros(&mut first)?;
                } else {
                    gpu.stream.memcpy_dtod(carry, &mut first)?;
                }
                if count > 1 {
                    let previous = (target_row + s.skip) * w..(next - 1) * w;
                    let destinations = (draft_row + 1) * w..(draft_row + count) * w;
                    gpu.stream.memcpy_dtod(
                        &target.slice(previous),
                        &mut self.shifted.slice_mut(destinations),
                    )?;
                }
                let position = s.position + s.skip;
                let pages = (s.position + n).div_ceil(PAGE);
                sequences.push(Sequence {
                    pages: s
                        .pages
                        .get(..pages)
                        .context("GLM5 draft page span is too short")?,
                    base: position,
                    rows: count,
                    slot: s.slot,
                    reset: position == 0,
                });
            }
            gpu.stream
                .memcpy_dtod(&target.slice((next - 1) * w..next * w), carry)?;
            target_row = next;
            draft_row += count;
        }
        ensure!(
            embeddings.len() == draft_row * w,
            "wrong GLM5 draft embedding span"
        );
        if draft_row > 0 {
            let batch = Batch::new(gpu, self.pool, &sequences)?;
            link.copy(gpu, embeddings, &mut self.embedding, draft_row * w)?;
            self.model.cache_only(
                gpu,
                &mut self.work,
                &mut self.cache,
                &self.embedding,
                &self.shifted,
                &batch,
            )?;
        }
        Ok(())
    }
}
