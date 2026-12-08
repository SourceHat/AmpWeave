use super::{Limits, Segment};
use ampweave_core::{ampweave::PAGE, scheduler::PageIds};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, HashSet},
    mem,
    ops::Range,
    rc::Rc,
};

#[cfg(test)]
mod tests;

pub(super) struct Packed {
    pub(super) ids: Vec<u32>,
    pub(super) positions: Vec<i32>,
    pub(super) coords: Option<Vec<i32>>,
    pub(super) rows: Vec<Range<usize>>,
    pub(super) checked: Rc<CheckedPages>,
}

pub(super) struct CheckedPages {
    pages: Vec<PageAccess>,
    capacity: usize,
}

#[derive(Default)]
pub(super) struct PageChecks(Option<Rc<CheckedPages>>);

impl PageChecks {
    pub(super) fn pack(
        &mut self,
        limits: Limits,
        segments: &[Segment<'_>],
        parent: Option<&Packed>,
    ) -> Result<Packed> {
        let previous = parent.map(|p| &p.checked).or(self.0.as_ref());
        let packed = Packed::new(limits, segments, previous)?;
        if parent.is_none() {
            self.0 = Some(Rc::clone(&packed.checked));
        }
        Ok(packed)
    }
}

struct PageAccess {
    slot: usize,
    first_write: usize,
    ids: PageIds,
}

type Owner = (usize, bool);

fn validate_pages(
    pages: &[PageAccess],
    mut record: impl FnMut(u32, Owner) -> Result<Option<Owner>>,
) -> Result<()> {
    for p in pages {
        for (logical, &physical) in p.ids.iter().enumerate() {
            let writable = logical >= p.first_write;
            if let Some((slot, other_write)) = record(physical, (p.slot, writable))? {
                ensure!(
                    slot != p.slot && !writable && !other_write,
                    "aliased Flash Next page"
                );
            }
        }
    }
    Ok(())
}

impl Packed {
    pub(super) fn new(
        limits: Limits,
        segments: &[Segment<'_>],
        checked: Option<&Rc<CheckedPages>>,
    ) -> Result<Self> {
        let (mut ids, mut positions) = (Vec::new(), Vec::new());
        let mut rows = Vec::with_capacity(segments.len());
        let mut slots = HashSet::with_capacity(segments.len());
        let capacity = limits.pool / PAGE;
        let mut reuse = checked.filter(|previous| previous.capacity <= capacity);
        for job in segments {
            let end = job
                .position
                .checked_add(job.tokens.len())
                .context("Flash Next position overflow")?;
            ensure!(
                !job.tokens.is_empty()
                    && end <= limits.context
                    && job.slot < limits.slots
                    && job.tokens.len() <= limits.rows - ids.len()
                    && job.preceding.len() <= job.position
                    && slots.insert(job.slot)
                    && job.pages.len() == end.div_ceil(PAGE)
                    && (!job.reset || job.position.is_multiple_of(PAGE)),
                "invalid Flash Next pipeline segment"
            );
            let start = ids.len();
            ids.extend_from_slice(job.tokens);
            positions.extend((job.position..end).map(|p| p as i32));
            rows.push(start..ids.len());
            reuse = reuse.filter(|previous| previous.covers(job));
        }
        ensure!(!ids.is_empty(), "empty Flash Next forward batch");
        let checked = match reuse {
            Some(previous) => Rc::clone(previous),
            None => Rc::new(CheckedPages::new(segments, capacity)?),
        };
        Ok(Self {
            ids,
            positions,
            rows,
            coords: None,
            checked,
        })
    }
}

impl CheckedPages {
    fn new(segments: &[Segment<'_>], capacity: usize) -> Result<Self> {
        let mut check = Self {
            pages: segments
                .iter()
                .map(|job| PageAccess {
                    slot: job.slot,
                    first_write: job.position / PAGE,
                    ids: job.pages.clone(),
                })
                .collect(),
            capacity,
        };
        check.validate()?;
        check.pages.sort_unstable_by_key(|p| p.slot);
        Ok(check)
    }

    fn covers(&self, job: &Segment<'_>) -> bool {
        let Ok(index) = self.pages.binary_search_by_key(&job.slot, |p| p.slot) else {
            return false;
        };
        let old = &self.pages[index];
        // A shorter view of the same immutable IDs and a later write start
        // cannot introduce a new alias, even when other slots retire.
        job.position / PAGE >= old.first_write && job.pages.is_prefix_view_of(&old.ids)
    }

    fn validate(&self) -> Result<()> {
        let capacity = self.capacity;
        let referenced = self
            .pages
            .iter()
            .fold(0usize, |n, p| n.saturating_add(p.ids.len()));
        // Near the context limit, direct indexing costs less than hashing.
        // With short prompts, avoid initializing an entry for every KV page.
        if capacity <= referenced.saturating_mul(4) {
            let mut owners = vec![None; capacity];
            validate_pages(&self.pages, |physical, owner| {
                Ok(mem::replace(
                    owners
                        .get_mut(physical as usize)
                        .context("Flash Next page outside the KV pool")?,
                    Some(owner),
                ))
            })
        } else {
            let mut owners = HashMap::with_capacity(referenced);
            validate_pages(&self.pages, |physical, owner| {
                ensure!(
                    (physical as usize) < capacity,
                    "Flash Next page outside the KV pool"
                );
                Ok(owners.insert(physical, owner))
            })
        }
    }
}
