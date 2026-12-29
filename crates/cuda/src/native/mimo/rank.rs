//! Keep a contiguous layer range, global pages, and local state on one GPU.
use super::{Cache, Checkpoint, Gpu, Layer, Sequence, Workspace};
use crate::native::inkling_q8::PageTable;
use ampweave_core::ampweave::PAGE;
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{collections::BTreeMap, ops::Range};

#[derive(Clone, Copy)]
pub struct Limits {
    pub rows: usize,
    /// Live slots plus reserved local snapshots and speculative rollback slots.
    pub state_slots: usize,
    pub pool_tokens: usize,
    pub packed_decode: bool,
    pub draft: bool,
}

#[expect(clippy::large_enum_variant)]
enum CacheSet {
    Global(Cache),
    Local(Vec<Cache>),
}

struct Resident {
    layer: Layer,
    cache: CacheSet,
    workspace: usize,
}

pub struct Rank {
    limits: Limits,
    hidden: usize,
    context: usize,
    work: Vec<Workspace>,
    trunk: Vec<Resident>,
}

impl Rank {
    pub fn load(
        gpu: &Gpu,
        pack: &Checkpoint,
        layers: Range<usize>,
        limits: Limits,
    ) -> Result<Self> {
        let layout = &pack.layout;
        ensure!(
            !layers.is_empty()
                && layers.end <= layout.text.len()
                && (1..=4096).contains(&limits.rows)
                && (1..=64).contains(&limits.state_slots)
                && (PAGE..=i32::MAX as usize).contains(&limits.pool_tokens)
                && limits.pool_tokens.is_multiple_of(PAGE),
            "invalid MiMo rank geometry"
        );
        let mut work = Vec::new();
        let mut slots = BTreeMap::new();
        let mut trunk = Vec::with_capacity(layers.len());
        for i in layers {
            let shape = &layout.text[i];
            let layer =
                Layer::load(gpu, pack, i).with_context(|| format!("load MiMo layer {i}"))?;
            let key = (
                shape.query_heads,
                shape.kv_heads,
                shape.stored_v_columns,
                shape.experts,
                shape.intermediate_size,
            );
            let workspace = if let Some(&slot) = slots.get(&key) {
                slot
            } else {
                let slot = work.len();
                work.push(layer.workspace(gpu, limits.rows, limits.packed_decode)?);
                slots.insert(key, slot);
                slot
            };
            let cache = if shape.window.is_some() {
                CacheSet::Local(
                    (0..limits.state_slots)
                        .map(|_| layer.cache(gpu, limits.pool_tokens))
                        .collect::<Result<Vec<_>>>()?,
                )
            } else {
                CacheSet::Global(layer.cache(gpu, limits.pool_tokens)?)
            };
            trunk.push(Resident {
                layer,
                cache,
                workspace,
            });
        }
        Ok(Self {
            limits,
            hidden: layout.hidden_size,
            context: layout.context.min(limits.pool_tokens),
            work,
            trunk,
        })
    }

    pub fn forward(
        &mut self,
        gpu: &Gpu,
        residual: &mut CudaSlice<f32>,
        slot: usize,
        base: usize,
        rows: usize,
        pages: &[u32],
    ) -> Result<()> {
        ensure!(
            slot < self.limits.state_slots
                && (1..=self.limits.rows).contains(&rows)
                && rows <= residual.len() / self.hidden
                && base.checked_add(rows).is_some_and(|end| {
                    end <= self.context && pages.len() == end.div_ceil(PAGE)
                }),
            "invalid MiMo rank sequence"
        );
        let table = if self
            .trunk
            .iter()
            .any(|l| matches!(l.cache, CacheSet::Global(_)))
        {
            Some(PageTable::new(gpu, pages, self.limits.pool_tokens)?)
        } else {
            None
        };
        for resident in &mut self.trunk {
            let (cache, pages) = match &mut resident.cache {
                CacheSet::Global(cache) => (cache, table.as_ref()),
                CacheSet::Local(slots) => (&mut slots[slot], None),
            };
            resident.layer.forward(
                gpu,
                &mut self.work[resident.workspace],
                cache,
                Sequence {
                    base,
                    rows: 0..rows,
                    pages,
                },
                residual,
            )?;
        }
        Ok(())
    }

    /// Global prefix pages are owned by the scheduler. Only the local ring is
    /// copied when saving a prefix or rolling a speculative turn back.
    pub fn copy_local_state(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        ensure!(
            from < self.limits.state_slots && to < self.limits.state_slots && from != to,
            "invalid MiMo local snapshot slots"
        );
        for resident in &mut self.trunk {
            if let CacheSet::Local(states) = &mut resident.cache {
                let (left, right) = states.split_at_mut(from.max(to));
                let (source, target) = if from < to {
                    (&left[from], &mut right[0])
                } else {
                    (&right[0], &mut left[to])
                };
                target.copy_window_from(gpu, source)?;
            }
        }
        Ok(())
    }
}
