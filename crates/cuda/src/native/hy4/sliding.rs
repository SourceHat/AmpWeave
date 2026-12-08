//! Lease each HY4 request a sliding Q8 ring and stage rows outside that ring.
use super::{AttentionBatch, Projected, Q8Cache, attention::UploadedAttention};
use crate::native::Gpu;
use ampweave_core::deepseek::{WindowPlan, WindowShape};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

#[cfg(test)]
mod tests;

pub struct SlidingCache {
    shape: WindowShape,
    next: Vec<usize>,
    pool: Q8Cache,
}

/// The host selection for all sliding layers in a forward batch.
pub struct SlidingBatch<'plan> {
    plan: &'plan WindowPlan,
    attention: AttentionBatch,
}

pub struct UploadedSliding<'plan, 'host> {
    plan: &'plan WindowPlan,
    attention: UploadedAttention<'host>,
}

impl<'plan> SlidingBatch<'plan> {
    pub fn new(plan: &'plan WindowPlan, positions: &[[u32; 3]]) -> Result<Self> {
        Ok(Self {
            plan,
            attention: AttentionBatch::window(plan, positions)?,
        })
    }

    pub fn upload(&self, g: &Gpu) -> Result<UploadedSliding<'plan, '_>> {
        Ok(UploadedSliding {
            plan: self.plan,
            attention: self.attention.upload(g)?,
        })
    }
}

impl<'plan> UploadedSliding<'plan, '_> {
    pub(super) fn plan(&self) -> &'plan WindowPlan {
        self.plan
    }
}

pub struct StagedSliding<'a, 'plan> {
    cache: &'a mut SlidingCache,
    plan: &'plan WindowPlan,
}

impl SlidingCache {
    pub fn new(g: &Gpu, shape: WindowShape) -> Result<Self> {
        Ok(Self {
            shape,
            next: vec![0; shape.slots()],
            pool: Q8Cache::new(g, shape.rows())?,
        })
    }

    pub fn position(&self, slot: usize) -> Option<usize> {
        self.next.get(slot).copied()
    }

    pub(super) fn kv(&self) -> &Q8Cache {
        &self.pool
    }

    pub fn reset(&mut self, slot: usize) -> Result<()> {
        *self
            .next
            .get_mut(slot)
            .context("missing HY4 sliding slot")? = 0;
        Ok(())
    }

    /// Copy the committed suffix when restoring a retained prefix into a new slot.
    pub fn fork(&mut self, g: &Gpu, source: usize, destination: usize) -> Result<()> {
        ensure!(
            source != destination && destination < self.shape.slots(),
            "invalid HY4 sliding fork"
        );
        let n = self
            .position(source)
            .context("missing HY4 sliding source")?;
        let width = self.shape.width();
        let pairs = (n.saturating_sub(width)..n)
            .map(|t| {
                let at = t % width;
                (source * width + at, destination * width + at)
            })
            .collect::<Vec<_>>();
        self.pool.copy_rows(g, &pairs)?;
        self.next[destination] = n;
        Ok(())
    }

    pub fn stage<'a, 'plan, 'w>(
        &'a mut self,
        batch: &UploadedSliding<'plan, '_>,
        projected: Projected<'_, 'w>,
    ) -> Result<(StagedSliding<'a, 'plan>, &'w CudaSlice<u16>)> {
        let plan = batch.plan;
        ensure!(
            plan.shape() == self.shape
                && plan
                    .sequences()
                    .iter()
                    .all(|s| self.next[s.slot] == s.start),
            "stale HY4 sliding positions"
        );
        let output = projected.attend_uploaded(&mut self.pool, &batch.attention)?;
        Ok((StagedSliding { cache: self, plan }, output))
    }
}

impl StagedSliding<'_, '_> {
    /// Dropping the staged result preserves the committed ring and cursor.
    pub fn commit(self, g: &Gpu, accepted: &[usize]) -> Result<()> {
        let pairs = self.plan.commit(accepted)?;
        self.cache.pool.copy_rows(g, &pairs)?;
        for (r, &count) in self.plan.sequences().iter().zip(accepted) {
            self.cache.next[r.slot] = r.start + count;
        }
        Ok(())
    }
}
