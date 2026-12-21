use super::{CacheWrite, LatentPages, SlotSelection, SparseKey, latent_pages::EncodedWindow};
use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::deepseek::{Fp8MlaPages, Rotary, WindowPlan, WindowShape};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

#[cfg(test)]
mod verify;

unsafe extern "C" {
    fn ampweave_deepseek_prepare_window(
        stream: Ptr,
        positions: Const,
        groups: Const,
        slots: Ptr,
        indices: Ptr,
        rows: i32,
        window: u32,
        staging: i32,
        stride: i32,
    ) -> i32;
}

/// The rolling-window layout is identical for all target layers on a rank.
pub(super) struct PreparedWindow<'batch> {
    plan: &'batch WindowPlan,
    accepted: &'batch [usize],
    positions: CudaSlice<u32>,
    slots: CudaSlice<i32>,
    indices: CudaSlice<i32>,
    width: usize,
    stride: usize,
    copies: Option<CudaSlice<i32>>,
}

impl<'batch> PreparedWindow<'batch> {
    pub(super) fn upload(
        gpu: &Gpu,
        plan: &'batch WindowPlan,
        accepted: &'batch [usize],
    ) -> Result<Self> {
        let rows = plan.positions().len();
        let window = plan.shape().width();
        let staging = plan.staging_slot(0).context("empty DeepSeek window plan")?;
        let mut groups = Vec::with_capacity(rows * 2);
        let (mut first, mut width) = (0, 0);
        for s in plan.sequences() {
            // Each query needs its request's ring base and first packed row.
            groups.extend(
                std::iter::repeat_n([(s.slot * window) as u32, first as u32], s.rows).flatten(),
            );
            first += s.rows;
            width = width.max((s.start + s.rows).min(window));
        }
        ensure!(width <= 8192, "too many DeepSeek window keys");
        let stride = width.next_multiple_of(8);
        let mut slots = unsafe { gpu.overwritten(rows)? };
        let mut indices = unsafe {
            gpu.overwritten(
                rows.checked_mul(stride)
                    .context("DeepSeek window size overflow")?,
            )?
        };
        let copies = plan.commit(accepted)?;
        let copies = (!copies.is_empty())
            .then(|| {
                let words = copies
                    .into_iter()
                    .flat_map(|(src, dst)| [src as i32, dst as i32])
                    .collect::<Vec<_>>();
                gpu.upload(&words)
            })
            .transpose()?;
        let groups = gpu.upload(&groups)?;
        let positions = gpu.upload(plan.positions())?;
        status(
            unsafe {
                ampweave_deepseek_prepare_window(
                    gpu.raw(),
                    gpu.read(&positions),
                    gpu.read(&groups),
                    gpu.write(&mut slots),
                    gpu.write(&mut indices),
                    rows.try_into()?,
                    window.try_into()?,
                    staging.try_into()?,
                    stride.try_into()?,
                )
            },
            "prepare DeepSeek rolling-window batch",
        )?;
        Ok(Self {
            plan,
            accepted,
            positions,
            slots,
            indices,
            width,
            stride,
            copies,
        })
    }

    pub(super) fn plan(&self) -> &WindowPlan {
        self.plan
    }

    pub(super) fn positions(&self) -> &CudaSlice<u32> {
        &self.positions
    }

    fn encoded(&self) -> EncodedWindow<'_> {
        EncodedWindow {
            slots: &self.indices,
            width: self.width,
            stride: self.stride,
            verification: self.verification_positions(),
        }
    }

    fn verification_positions(&self) -> Option<&[u32]> {
        self.accepted
            .iter()
            .all(|&n| n == 0)
            .then_some(self.plan.positions())
    }
}

pub struct WindowCache {
    shape: WindowShape,
    next: Vec<usize>,
    pages: LatentPages,
}

pub struct StagedWindow<'cache, 'batch> {
    cache: &'cache mut WindowCache,
    plan: &'batch WindowPlan,
    prepared: Option<&'batch PreparedWindow<'batch>>,
}

impl WindowCache {
    /// The verification forward leaves the original ring intact and the
    /// proposed rows in staging. One copy plan is shared across all layers.
    pub(super) fn commit_verified(
        &mut self,
        gpu: &Gpu,
        plan: &WindowPlan,
        accepted: &[usize],
        copies: Option<&CudaSlice<i32>>,
    ) -> Result<()> {
        ensure!(
            self.shape == plan.shape()
                && plan.sequences().len() == accepted.len()
                && plan
                    .sequences()
                    .iter()
                    .zip(accepted)
                    .all(|(s, &n)| self.position(s.slot) == Some(s.start) && n <= s.rows),
            "stale DeepSeek verifier window"
        );
        if let Some(pairs) = copies {
            self.pages.copy_uploaded(gpu, pairs)?;
        }
        for (s, &n) in plan.sequences().iter().zip(accepted) {
            self.next[s.slot] = s.start + n;
        }
        Ok(())
    }

    pub fn new(
        gpu: &Gpu,
        shape: WindowShape,
        page: usize,
        rotary: &Rotary,
        use_compressed_rope: bool,
    ) -> Result<Self> {
        ensure!(
            page > 0 && shape.context() <= rotary.context(),
            "invalid DeepSeek window cache"
        );
        let layout = Fp8MlaPages::new(shape.rows().div_ceil(page), page)?;
        Ok(Self {
            shape,
            next: vec![0; shape.slots()],
            pages: LatentPages::new(gpu, layout, rotary, use_compressed_rope)?,
        })
    }

    pub fn position(&self, slot: usize) -> Option<usize> {
        self.next.get(slot).copied()
    }

    pub fn reset(&mut self, slot: usize) -> Result<()> {
        *self
            .next
            .get_mut(slot)
            .context("invalid DeepSeek window slot")? = 0;
        Ok(())
    }

    /// Clone the committed suffix of a live prefix to a separate request slot.
    pub fn fork(&mut self, gpu: &Gpu, src: usize, dst: usize) -> Result<()> {
        ensure!(
            src != dst && dst < self.shape.slots(),
            "invalid DeepSeek window fork destination"
        );
        let n = self
            .position(src)
            .context("invalid DeepSeek window fork source")?;
        let w = self.shape.width();
        let copies = (n.saturating_sub(w)..n)
            .map(|p| (src * w + p % w, dst * w + p % w))
            .collect::<Vec<_>>();
        self.pages.copy_rows(gpu, &copies)?;
        self.next[dst] = n;
        Ok(())
    }

    pub fn stage<'cache, 'batch>(
        &'cache mut self,
        gpu: &Gpu,
        plan: &'batch WindowPlan,
        normalized: &CudaSlice<u16>,
    ) -> Result<StagedWindow<'cache, 'batch>> {
        self.stage_inner(gpu, plan, None, normalized)
    }

    pub(super) fn stage_prepared<'cache, 'batch>(
        &'cache mut self,
        gpu: &Gpu,
        prepared: &'batch PreparedWindow<'batch>,
        normalized: &CudaSlice<u16>,
    ) -> Result<StagedWindow<'cache, 'batch>> {
        self.stage_inner(gpu, prepared.plan, Some(prepared), normalized)
    }

    fn stage_inner<'cache, 'batch>(
        &'cache mut self,
        gpu: &Gpu,
        plan: &'batch WindowPlan,
        prepared: Option<&'batch PreparedWindow<'batch>>,
        normalized: &CudaSlice<u16>,
    ) -> Result<StagedWindow<'cache, 'batch>> {
        ensure!(
            plan.shape() == self.shape
                && plan
                    .sequences()
                    .iter()
                    .all(|s| self.next[s.slot] == s.start),
            "DeepSeek window plan no longer matches its committed positions"
        );
        if let Some(batch) = prepared {
            self.pages
                .insert_uploaded(gpu, normalized, &batch.slots, &batch.positions)?;
        } else {
            let writes = plan
                .positions()
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    Some(CacheWrite {
                        slot: plan.staging_slot(i).expect("in-bounds window row"),
                        position: p as usize,
                    })
                })
                .collect::<Vec<_>>();
            self.pages.insert(gpu, normalized, &writes)?;
        }
        Ok(StagedWindow {
            cache: self,
            plan,
            prepared,
        })
    }
}

impl StagedWindow<'_, '_> {
    pub fn attend(
        &self,
        gpu: &Gpu,
        q: &CudaSlice<u16>,
        compressed: Option<(&LatentPages, &SlotSelection<'_>)>,
        sinks: &CudaSlice<f32>,
        scale: f32,
    ) -> Result<CudaSlice<u16>> {
        let window = &self.cache.pages;
        if let Some(batch) = self.prepared {
            return if let Some((long, selected)) = compressed {
                window.attend_indexed_uploaded(
                    gpu,
                    long,
                    q,
                    Some(batch.encoded()),
                    selected,
                    sinks,
                    scale,
                )
            } else {
                window.attend_encoded(
                    gpu,
                    None,
                    q,
                    &batch.indices,
                    batch.stride,
                    sinks,
                    scale,
                    batch.verification_positions(),
                )
            };
        }
        let rows = self.plan.positions().len();
        let visible = (0..rows).map(|row| self.plan.visible(row).expect("in-bounds window row"));
        if let Some((long, selected)) = compressed {
            let window_slots = visible
                .map(|slots| slots.collect::<Vec<_>>())
                .collect::<Vec<_>>();
            let slices = window_slots.iter().map(Vec::as_slice).collect::<Vec<_>>();
            window.attend_indexed(gpu, long, q, &slices, selected, sinks, scale)
        } else {
            let window_slots = visible
                .map(|slots| slots.map(SparseKey::Window).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            let slices = window_slots.iter().map(Vec::as_slice).collect::<Vec<_>>();
            window.attend(gpu, None, q, &slices, sinks, scale)
        }
    }

    /// Publish only the accepted prefix. Dropping a staged batch leaves the
    /// committed ring and request positions intact.
    pub fn commit(self, gpu: &Gpu, accepted: &[usize]) -> Result<()> {
        if let Some(batch) = self.prepared.filter(|batch| batch.accepted == accepted) {
            if let Some(copies) = &batch.copies {
                self.cache.pages.copy_uploaded(gpu, copies)?;
            }
        } else {
            let copies = self.plan.commit(accepted)?;
            self.cache.pages.copy_rows(gpu, &copies)?;
        }
        for (s, &n) in self.plan.sequences().iter().zip(accepted) {
            self.cache.next[s.slot] = s.start + n;
        }
        Ok(())
    }
}
