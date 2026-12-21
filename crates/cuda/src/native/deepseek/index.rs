use super::{CacheWrite, mirror::Receive};
use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::deepseek::{CandidateBlocks, Compression, Fp8IndexPages, IndexPlan, Rotary};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use std::{collections::BTreeSet, ops::Deref, ptr};

const HEAD: usize = Fp8IndexPages::HEAD;
#[cfg(test)]
mod output_test;
#[cfg(test)]
mod shared_prefix_test;
#[cfg(test)]
mod visible_test;

const SCRATCH_BUDGET: usize = 32 << 20;

#[repr(C)]
struct CacheView {
    values: Const,
    stride: usize,
    page: i32,
}

#[repr(C)]
struct Score {
    cache: CacheView,
    decoded_fp8: Const,
    queries: Const,
    weights: Const,
    pages: Const,
    plan: Const,
    candidates: Const,
    heads: i32,
    pitch: i32,
    candidate_count: i32,
    block: i32,
}

#[repr(C)]
struct Selection {
    ranks: Ptr,
    sorted: Ptr,
    blocks: Ptr,
    sort: Ptr,
    sort_bytes: usize,
    top_rows: Ptr,
    top_slots: Ptr,
    top_scores: Ptr,
    top_blocks: Ptr,
    rows: i32,
    width: i32,
    output: i32,
    block_output: i32,
    tile_rows: i32,
}

#[repr(C)]
#[derive(Default)]
struct IndexWorkspace {
    sorted_ranks: usize,
    sort_bytes: usize,
}

#[repr(C)]
struct VisibleSelection {
    plan: Const,
    pages: Const,
    logical: Ptr,
    slots: Ptr,
    candidates: Ptr,
    rows: i32,
    top: i32,
    page: i32,
    block: i32,
    block_top: i32,
}

unsafe extern "C" {
    fn ampweave_deepseek_index_visible(stream: Ptr, selection: &VisibleSelection) -> i32;
    fn ampweave_deepseek_index_insert(
        stream: Ptr,
        keys: Const,
        gamma: Const,
        frequency: Const,
        slots: Const,
        positions: Const,
        pages: Ptr,
        rows: i32,
        page: i32,
        stride: usize,
        eps: f32,
    ) -> i32;
    fn ampweave_deepseek_index_query(
        stream: Ptr,
        query: Const,
        weights: Const,
        positions: Const,
        frequency: Const,
        lut: Const,
        decoded: Ptr,
        folded: Ptr,
        rows: i32,
        heads: i32,
        pitch: i32,
        scale: f32,
        head_scale: f32,
    ) -> i32;
    fn ampweave_deepseek_index_workspace(
        stream: Ptr,
        rows: i32,
        width: i32,
        blocks: i32,
        top: i32,
        position_order: bool,
        workspace: &mut IndexWorkspace,
    ) -> i32;
    fn ampweave_deepseek_index_select(
        stream: Ptr,
        score: &Score,
        selection: &Selection,
        host_plan: *const i32,
        shared_prefixes: *const i32,
    ) -> i32;
}

pub struct IndexOps {
    frequency: CudaSlice<f32>,
    ranker: IndexRanker,
    context: usize,
}

pub(in crate::native) struct IndexRanker {
    decode: CudaSlice<u16>,
}

pub struct IndexCache {
    geometry: Fp8IndexPages,
    mode: Compression,
    bytes: CudaSlice<u8>,
    norm: Option<(CudaSlice<u16>, f32)>,
}

pub struct IndexBatch {
    geometry: Fp8IndexPages,
    mode: Compression,
    rows: usize,
    width: usize,
    table: CudaSlice<u32>,
    plan: CudaSlice<i32>,
    host: IndexPlan,
    positions: CudaSlice<u32>,
}

pub struct IndexQueries<'batch> {
    batch: &'batch IndexBatch,
    heads: usize,
    pitch: usize,
    words: CudaSlice<u16>,
    weights: CudaSlice<f32>,
}

pub struct CandidateSelection<'batch> {
    batch: &'batch IndexBatch,
    ids: CudaSlice<i32>,
    size: usize,
    count: usize,
}

#[derive(Clone, Copy)]
pub enum Candidates<'a, 'batch> {
    None,
    Publish(CandidateBlocks),
    Refine(&'a CandidateSelection<'batch>),
}

pub struct IndexResult<'batch> {
    selection: SlotSelection<'batch>,
    logical: CudaSlice<i32>,
    scores: Option<CudaSlice<f32>>,
}

/// Physical rows consumed by DeepSeek attention. Logical IDs are diagnostic.
pub struct SlotSelection<'batch> {
    batch: &'batch IndexBatch,
    top: usize,
    slots: CudaSlice<i32>,
    candidates: Option<CandidateSelection<'batch>>,
}

#[derive(Clone, Copy)]
enum Output {
    Diagnostic { scores: bool },
    Slots,
    Logical,
}

impl Output {
    fn keeps_scores(self) -> bool {
        matches!(self, Self::Diagnostic { scores: true })
    }
}

struct Ranked<'batch> {
    logical: Option<CudaSlice<i32>>,
    slots: Option<CudaSlice<i32>>,
    scores: Option<CudaSlice<f32>>,
    candidates: Option<CandidateSelection<'batch>>,
}

impl<'batch> Ranked<'batch> {
    fn allocate(
        gpu: &Gpu,
        batch: &'batch IndexBatch,
        top: usize,
        output: Output,
        (block, count): (usize, usize),
    ) -> Result<Self> {
        let words = batch
            .rows
            .checked_mul(top)
            .context("DeepSeek selection size overflow")?;
        let logical = (!matches!(output, Output::Slots))
            .then(|| unsafe { gpu.overwritten(words) })
            .transpose()?;
        let slots = (!matches!(output, Output::Logical))
            .then(|| unsafe { gpu.overwritten(words) })
            .transpose()?;
        let scores = output
            .keeps_scores()
            .then(|| unsafe { gpu.overwritten(words) })
            .transpose()?;
        let candidates = (count != 0)
            .then(|| -> Result<_> {
                let n = batch
                    .rows
                    .checked_mul(count)
                    .context("DeepSeek block span overflow")?;
                Ok(CandidateSelection {
                    batch,
                    ids: unsafe { gpu.overwritten(n)? },
                    size: block,
                    count,
                })
            })
            .transpose()?;
        Ok(Self {
            logical,
            slots,
            scores,
            candidates,
        })
    }

    fn take_slots(
        &mut self,
        batch: &'batch IndexBatch,
        top: usize,
    ) -> Result<SlotSelection<'batch>> {
        Ok(SlotSelection {
            batch,
            top,
            slots: self.slots.take().context("missing DeepSeek slot output")?,
            candidates: self.candidates.take(),
        })
    }
}

pub(super) struct SelectionCopy {
    top: usize,
    slots: super::mirror::Payload<i32>,
}

pub(super) struct CandidateCopy {
    ids: super::mirror::Payload<i32>,
    size: usize,
    count: usize,
}

fn lut_e4m3(code: u8) -> u16 {
    let exponent = i32::from((code >> 3) & 15);
    let fraction = f32::from(code & 7);
    let value = match exponent {
        0 => fraction / 512.,
        15 if fraction == 7. => f32::NAN,
        _ => (1. + fraction / 8.) * 2.0f32.powi(exponent - 7),
    };
    bf16::from_f32(if code & 128 != 0 { -value } else { value }).to_bits()
}

impl IndexCache {
    pub fn new(
        gpu: &Gpu,
        geometry: Fp8IndexPages,
        mode: Compression,
        norm: &[u16],
        eps: f32,
    ) -> Result<Self> {
        ensure!(
            norm.len() == HEAD
                && eps.is_finite()
                && eps > 0.
                && norm.iter().all(|&x| bf16::from_bits(x).is_finite()),
            "invalid DeepSeek index normalization"
        );
        Ok(Self {
            geometry,
            mode,
            bytes: gpu.zeros(geometry.bytes())?,
            norm: Some((gpu.upload(norm)?, eps)),
        })
    }

    pub(in crate::native) fn mirror(
        gpu: &Gpu,
        geometry: Fp8IndexPages,
        mode: Compression,
    ) -> Result<Self> {
        Ok(Self {
            geometry,
            mode,
            bytes: gpu.zeros(geometry.bytes())?,
            norm: None,
        })
    }

    pub(super) fn export_rows(
        &self,
        gpu: &Gpu,
        slots: &[usize],
        direct: bool,
    ) -> Result<super::mirror::Rows> {
        super::mirror::Geometry::index(self.geometry).export(gpu, &self.bytes, slots, direct)
    }

    pub(super) fn import_rows(
        &mut self,
        gpu: &Gpu,
        slots: &[usize],
        rows: &super::mirror::Rows,
        receive: &mut Receive<'_>,
    ) -> Result<()> {
        ensure!(
            self.norm.is_none(),
            "cannot import over DeepSeek cache owner"
        );
        super::mirror::Geometry::index(self.geometry).import(
            gpu,
            &mut self.bytes,
            slots,
            rows,
            receive,
        )
    }

    pub fn bytes(&self) -> &CudaSlice<u8> {
        &self.bytes
    }

    pub(in crate::native) fn bytes_mut(&mut self) -> &mut CudaSlice<u8> {
        &mut self.bytes
    }
    pub fn layout(&self) -> Fp8IndexPages {
        self.geometry
    }

    pub(super) fn grow_empty(&mut self, gpu: &Gpu, layout: Fp8IndexPages) -> Result<()> {
        ensure!(
            layout.rows_per_page() == self.geometry.rows_per_page()
                && layout.bytes() >= self.geometry.bytes(),
            "invalid DeepSeek index cache growth"
        );
        self.bytes = gpu.zeros(layout.bytes())?;
        self.geometry = layout;
        Ok(())
    }
}

impl IndexBatch {
    pub fn upload(gpu: &Gpu, plan: &IndexPlan) -> Result<Self> {
        let rows = plan.rows().len();
        Ok(Self {
            geometry: plan.pages(),
            mode: plan.mode(),
            rows,
            width: plan.max_visible(),
            table: gpu.upload(plan.page_table())?,
            plan: gpu.upload(plan.packed_rows())?,
            host: plan.clone(),
            positions: gpu.upload(plan.positions())?,
        })
    }

    fn check_selection(&self, cache: &IndexCache, top: usize) -> Result<()> {
        ensure!(
            self.geometry == cache.geometry && self.mode == cache.mode,
            "DeepSeek index batch and cache layouts differ"
        );
        ensure!(
            (1..=8192).contains(&top),
            "unsupported DeepSeek index selection width"
        );
        Ok(())
    }
}

impl IndexQueries<'_> {
    /// Exactly decoded FP8 codes, before multiplying the per-head scale.
    pub fn words(&self) -> &CudaSlice<u16> {
        &self.words
    }
    pub fn folded_weights(&self) -> &CudaSlice<f32> {
        &self.weights
    }
    pub fn head_stride(&self) -> usize {
        self.pitch
    }
}

impl<'a> IndexQueries<'a> {
    pub(in crate::native) fn from_device(
        batch: &'a IndexBatch,
        heads: usize,
        words: CudaSlice<u16>,
        weights: CudaSlice<f32>,
    ) -> Result<Self> {
        ensure!((1..=128).contains(&heads), "invalid FP8 index query heads");
        let pitch = heads.next_multiple_of(16);
        ensure!(
            batch.rows.checked_mul(pitch * HEAD) == Some(words.len())
                && batch.rows.checked_mul(heads) == Some(weights.len()),
            "FP8 index query buffers do not match the scoring batch"
        );
        Ok(Self {
            batch,
            heads,
            pitch,
            words,
            weights,
        })
    }
}

impl CandidateSelection<'_> {
    pub fn indices(&self) -> &CudaSlice<i32> {
        &self.ids
    }

    pub(super) fn export(&self, gpu: &Gpu, direct: bool) -> Result<CandidateCopy> {
        Ok(CandidateCopy {
            ids: super::mirror::Payload::capture(gpu, &self.ids, direct)?,
            size: self.size,
            count: self.count,
        })
    }
}

impl CandidateCopy {
    pub fn import<'batch>(
        &self,
        gpu: &Gpu,
        batch: &'batch IndexBatch,
        receive: &mut Receive<'_>,
    ) -> Result<CandidateSelection<'batch>> {
        ensure!(
            self.ids.len() == batch.rows * self.count,
            "DeepSeek relayed candidate shape changed"
        );
        Ok(CandidateSelection {
            batch,
            ids: self.ids.import(gpu, receive)?,
            size: self.size,
            count: self.count,
        })
    }
}

impl IndexResult<'_> {
    pub fn logical(&self) -> &CudaSlice<i32> {
        &self.logical
    }
    pub fn scores(&self) -> Option<&CudaSlice<f32>> {
        self.scores.as_ref()
    }
}

impl<'batch> Deref for IndexResult<'batch> {
    type Target = SlotSelection<'batch>;

    fn deref(&self) -> &Self::Target {
        &self.selection
    }
}

impl<'batch> SlotSelection<'batch> {
    pub fn slots(&self) -> &CudaSlice<i32> {
        &self.slots
    }
    pub fn candidates(&self) -> Option<&CandidateSelection<'batch>> {
        self.candidates.as_ref()
    }
    pub fn rows(&self) -> usize {
        self.batch.rows
    }
    pub fn top(&self) -> usize {
        self.top
    }

    /// A one-row decode enumerates visible keys in position order until
    /// ranking is necessary. Keep that order if only later rows need top-k.
    pub(super) fn restore_visible_order(&mut self, gpu: &Gpu) -> Result<()> {
        let batch = self.batch;
        if batch.width <= self.top {
            return Ok(());
        }
        for (i, row) in batch.host.rows().iter().enumerate() {
            if row.visible as usize > self.top {
                continue;
            }
            let (block, count, candidates) = if let Some(c) = &mut self.candidates {
                (
                    c.size,
                    c.count,
                    gpu.write(&mut c.ids)
                        .wrapping_byte_add(i * c.count * size_of::<i32>()),
                )
            } else {
                (1, 0, ptr::null_mut())
            };
            let selection = VisibleSelection {
                plan: gpu
                    .read(&batch.plan)
                    .wrapping_byte_add(i * 2 * size_of::<i32>()),
                pages: gpu.read(&batch.table),
                logical: ptr::null_mut(),
                slots: gpu
                    .write(&mut self.slots)
                    .wrapping_byte_add(i * self.top * size_of::<i32>()),
                candidates,
                rows: 1,
                top: self.top.try_into()?,
                page: batch.geometry.rows_per_page().try_into()?,
                block: block.try_into()?,
                block_top: count.try_into()?,
            };
            status(
                unsafe { ampweave_deepseek_index_visible(gpu.raw(), &selection) },
                "restore DeepSeek visible-key order",
            )?;
        }
        Ok(())
    }
    pub(super) fn layout(&self) -> Fp8IndexPages {
        self.batch.geometry
    }
    pub(super) fn matches(&self, mode: Compression, positions: &[u32]) -> bool {
        self.batch.mode == mode && self.batch.host.positions() == positions
    }

    pub(super) fn export(&self, gpu: &Gpu, direct: bool) -> Result<SelectionCopy> {
        Ok(SelectionCopy {
            top: self.top,
            slots: super::mirror::Payload::capture(gpu, &self.slots, direct)?,
        })
    }
}

impl SelectionCopy {
    pub fn import<'batch>(
        &self,
        gpu: &Gpu,
        batch: &'batch IndexBatch,
        receive: &mut Receive<'_>,
    ) -> Result<SlotSelection<'batch>> {
        ensure!(
            batch.rows.checked_mul(self.top) == Some(self.slots.len()),
            "DeepSeek relayed selection shape changed"
        );
        Ok(SlotSelection {
            batch,
            top: self.top,
            slots: self.slots.import(gpu, receive)?,
            candidates: None,
        })
    }
}

impl IndexOps {
    pub fn new(gpu: &Gpu, rotary: &Rotary) -> Result<Self> {
        Ok(Self {
            frequency: gpu.upload(rotary.inv_freq(true))?,
            ranker: IndexRanker::new(gpu)?,
            context: rotary.context(),
        })
    }

    /// Insert original pre-RoPE index projections with normalization and quantization.
    /// Destinations already refer to completed compressed groups.
    pub fn insert(
        &self,
        gpu: &Gpu,
        cache: &mut IndexCache,
        k_pre: &CudaSlice<u16>,
        writes: &[Option<CacheWrite>],
    ) -> Result<()> {
        ensure!(
            writes.len().checked_mul(HEAD) == Some(k_pre.len()),
            "invalid DeepSeek key input"
        );
        if writes.is_empty() {
            return Ok(());
        }
        let (gamma, eps) = cache
            .norm
            .as_ref()
            .context("cannot publish into a mirrored DeepSeek index")?;
        let mut used = BTreeSet::new();
        let mut slots = Vec::with_capacity(writes.len());
        let mut positions = Vec::with_capacity(writes.len());
        for write in writes {
            if let Some(write) = write {
                ensure!(
                    write.slot < cache.geometry.slots()
                        && write
                            .position
                            .checked_add(cache.mode.stride())
                            .is_some_and(|end| end <= self.context)
                        && write.position.is_multiple_of(cache.mode.stride())
                        && used.insert(write.slot),
                    "invalid or duplicate DeepSeek index key slot"
                );
                slots.push(write.slot as i32);
                positions.push(write.position as u32);
            } else {
                slots.push(-1);
                positions.push(0);
            }
        }
        let slots = gpu.upload(&slots)?;
        let positions = gpu.upload(&positions)?;
        status(
            unsafe {
                ampweave_deepseek_index_insert(
                    gpu.raw(),
                    gpu.read(k_pre),
                    gpu.read(gamma),
                    gpu.read(&self.frequency),
                    gpu.read(&slots),
                    gpu.read(&positions),
                    gpu.write(&mut cache.bytes),
                    writes.len().try_into()?,
                    cache.geometry.rows_per_page().try_into()?,
                    cache.geometry.page_bytes(),
                    *eps,
                )
            },
            "DeepSeek FP8 index cache insert",
        )
    }

    pub fn prepare<'batch>(
        &self,
        gpu: &Gpu,
        batch: &'batch IndexBatch,
        x: &CudaSlice<u16>,
        weights: &CudaSlice<f32>,
        heads: usize,
    ) -> Result<IndexQueries<'batch>> {
        ensure!(
            (1..=128).contains(&heads)
                && batch.rows.checked_mul(heads) == Some(weights.len())
                && weights.len().checked_mul(HEAD) == Some(x.len()),
            "invalid DeepSeek indexer query shape"
        );
        ensure!(
            batch
                .host
                .positions()
                .iter()
                .all(|&p| (p as usize) < self.context),
            "DeepSeek index query position exceeds its rotary context"
        );
        let pitch = heads.next_multiple_of(16);
        ensure!(
            batch.rows <= i32::MAX as usize / pitch,
            "DeepSeek index query grid is too large"
        );
        let mut words = unsafe { gpu.overwritten(batch.rows * pitch * HEAD)? };
        let mut folded = unsafe { gpu.overwritten(weights.len())? };
        status(
            unsafe {
                ampweave_deepseek_index_query(
                    gpu.raw(),
                    gpu.read(x),
                    gpu.read(weights),
                    gpu.read(&batch.positions),
                    gpu.read(&self.frequency),
                    gpu.read(self.ranker.decode()),
                    gpu.write(&mut words),
                    gpu.write(&mut folded),
                    batch.rows.try_into()?,
                    heads.try_into()?,
                    pitch.try_into()?,
                    (HEAD as f32).sqrt().recip(),
                    (heads as f32).sqrt().recip(),
                )
            },
            "DeepSeek FP8 index queries",
        )?;
        IndexQueries::from_device(batch, heads, words, folded)
    }

    pub fn select<'batch>(
        &self,
        gpu: &Gpu,
        cache: &IndexCache,
        q: &IndexQueries<'batch>,
        top: usize,
        mode: Candidates<'_, 'batch>,
        keep_scores: bool,
    ) -> Result<IndexResult<'batch>> {
        self.ranker.select(gpu, cache, q, top, mode, keep_scores)
    }

    pub(super) fn select_slots<'batch>(
        &self,
        gpu: &Gpu,
        cache: &IndexCache,
        batch: &'batch IndexBatch,
        top: usize,
        mode: Candidates<'_, 'batch>,
        prepare: impl FnOnce() -> Result<IndexQueries<'batch>>,
    ) -> Result<SlotSelection<'batch>> {
        if let Some(mut ranked) =
            IndexRanker::try_visible(gpu, cache, batch, top, mode, Output::Slots)?
        {
            return ranked.take_slots(batch, top);
        }
        self.ranker.select_slots(gpu, cache, &prepare()?, top, mode)
    }
}

fn candidate_geometry(spec: CandidateBlocks) -> Result<(usize, usize)> {
    ensure!(
        (1..=8192).contains(&spec.top)
            && (1..=128).contains(&spec.size)
            && spec.size.is_power_of_two(),
        "invalid DeepSeek candidate block geometry"
    );
    Ok((spec.size, spec.top))
}

impl IndexRanker {
    pub(in crate::native) fn new(gpu: &Gpu) -> Result<Self> {
        let lookup = std::array::from_fn::<_, 256, _>(|i| lut_e4m3(i as u8));
        Ok(Self {
            decode: gpu.upload(&lookup)?,
        })
    }

    pub(in crate::native) fn decode(&self) -> &CudaSlice<u16> {
        &self.decode
    }

    /// Score just the visible keys (or the published candidate blocks), then
    /// keep logical indices and the corresponding physical slots on the device.
    pub(in crate::native) fn select<'batch>(
        &self,
        gpu: &Gpu,
        cache: &IndexCache,
        q: &IndexQueries<'batch>,
        top: usize,
        mode: Candidates<'_, 'batch>,
        keep_scores: bool,
    ) -> Result<IndexResult<'batch>> {
        self.select_with_prefixes(
            gpu,
            cache,
            q,
            top,
            mode,
            keep_scores,
            Some(q.batch.host.shared_prefix_keys()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_with_prefixes<'batch>(
        &self,
        gpu: &Gpu,
        cache: &IndexCache,
        q: &IndexQueries<'batch>,
        top: usize,
        mode: Candidates<'_, 'batch>,
        keep_scores: bool,
        shared_prefixes: Option<&[i32]>,
    ) -> Result<IndexResult<'batch>> {
        let mut ranked = self.select_outputs(
            gpu,
            cache,
            q,
            top,
            mode,
            Output::Diagnostic {
                scores: keep_scores,
            },
            shared_prefixes,
        )?;
        Ok(IndexResult {
            selection: ranked.take_slots(q.batch, top)?,
            logical: ranked.logical.context("missing DeepSeek logical output")?,
            scores: ranked.scores,
        })
    }

    fn select_slots<'batch>(
        &self,
        gpu: &Gpu,
        cache: &IndexCache,
        q: &IndexQueries<'batch>,
        top: usize,
        mode: Candidates<'_, 'batch>,
    ) -> Result<SlotSelection<'batch>> {
        self.select_outputs(
            gpu,
            cache,
            q,
            top,
            mode,
            Output::Slots,
            Some(q.batch.host.shared_prefix_keys()),
        )?
        .take_slots(q.batch, top)
    }

    pub(in crate::native) fn select_logical(
        &self,
        gpu: &Gpu,
        cache: &IndexCache,
        q: &IndexQueries<'_>,
        top: usize,
    ) -> Result<CudaSlice<i32>> {
        self.select_outputs(
            gpu,
            cache,
            q,
            top,
            Candidates::None,
            Output::Logical,
            Some(q.batch.host.shared_prefix_keys()),
        )?
        .logical
        .context("missing HY4 logical output")
    }

    fn try_visible<'batch>(
        gpu: &Gpu,
        cache: &IndexCache,
        batch: &'batch IndexBatch,
        top: usize,
        mode: Candidates<'_, 'batch>,
        output: Output,
    ) -> Result<Option<Ranked<'batch>>> {
        if batch.width > top || output.keeps_scores() {
            return Ok(None);
        }
        let (block, count) = match mode {
            Candidates::None => (1, 0),
            Candidates::Publish(spec) => candidate_geometry(spec)?,
            Candidates::Refine(_) => return Ok(None),
        };
        batch.check_selection(cache, top)?;
        let mut result = Ranked::allocate(gpu, batch, top, output, (block, count))?;
        let selection = VisibleSelection {
            plan: gpu.read(&batch.plan),
            pages: gpu.read(&batch.table),
            logical: result
                .logical
                .as_mut()
                .map_or(ptr::null_mut(), |v| gpu.write(v)),
            slots: result
                .slots
                .as_mut()
                .map_or(ptr::null_mut(), |v| gpu.write(v)),
            candidates: result
                .candidates
                .as_mut()
                .map_or(ptr::null_mut(), |v| gpu.write(&mut v.ids)),
            rows: batch.rows.try_into()?,
            top: top.try_into()?,
            page: batch.geometry.rows_per_page().try_into()?,
            block: block.try_into()?,
            block_top: count.try_into()?,
        };
        status(
            unsafe { ampweave_deepseek_index_visible(gpu.raw(), &selection) },
            "enumerate DeepSeek visible index keys",
        )?;
        Ok(Some(result))
    }

    #[allow(clippy::too_many_arguments)]
    fn select_outputs<'batch>(
        &self,
        gpu: &Gpu,
        cache: &IndexCache,
        q: &IndexQueries<'batch>,
        top: usize,
        mode: Candidates<'_, 'batch>,
        output: Output,
        shared_prefixes: Option<&[i32]>,
    ) -> Result<Ranked<'batch>> {
        let batch = q.batch;
        if let Some(result) = Self::try_visible(gpu, cache, batch, top, mode, output)? {
            return Ok(result);
        }
        batch.check_selection(cache, top)?;
        let (blocks, block_output, candidates) = match mode {
            Candidates::None => (1, 0, None),
            Candidates::Publish(spec) => {
                let (size, count) = candidate_geometry(spec)?;
                (size, count, None)
            }
            Candidates::Refine(list) => {
                ensure!(
                    ptr::eq(batch, list.batch),
                    "DeepSeek candidates belong to a different batch"
                );
                (list.size, 0, Some(list))
            }
        };
        let width = match candidates {
            None => batch.width.max(1),
            Some(list) => list.count.min(batch.width.div_ceil(blocks)).max(1) * blocks,
        };
        ensure!(
            width <= i32::MAX as usize - 128,
            "DeepSeek index width exceeds the GPU counter"
        );
        let width_i32: i32 = width.try_into()?;
        let tile = (SCRATCH_BUDGET / (16 * width)).clamp(1, 8).min(batch.rows);
        let block_width = if block_output == 0 {
            0
        } else {
            width.div_ceil(blocks)
        };
        let mut scratch = IndexWorkspace::default();
        let top_i32 = top.try_into()?;
        for count in [tile, batch.rows % tile].into_iter().filter(|&n| n > 0) {
            let mut sized = IndexWorkspace::default();
            status(
                unsafe {
                    ampweave_deepseek_index_workspace(
                        gpu.raw(),
                        count.try_into()?,
                        width_i32,
                        block_width.try_into()?,
                        top_i32,
                        candidates.is_none(),
                        &mut sized,
                    )
                },
                "DeepSeek top-k workspace sizing",
            )?;
            scratch.sorted_ranks = scratch.sorted_ranks.max(sized.sorted_ranks);
            scratch.sort_bytes = scratch.sort_bytes.max(sized.sort_bytes);
        }
        let mut ranks: CudaSlice<u64> = unsafe { gpu.overwritten(tile * width)? };
        let mut sorted: CudaSlice<u64> = unsafe { gpu.overwritten(scratch.sorted_ranks)? };
        let mut block_ranks: CudaSlice<u64> =
            unsafe { gpu.overwritten((tile * block_width).max(1))? };
        let mut sort: CudaSlice<u8> = unsafe { gpu.overwritten(scratch.sort_bytes)? };
        let mut result = Ranked::allocate(gpu, batch, top, output, (blocks, block_output))?;
        let a = Score {
            cache: CacheView {
                values: gpu.read(&cache.bytes),
                stride: cache.geometry.page_bytes(),
                page: cache.geometry.rows_per_page().try_into()?,
            },
            decoded_fp8: gpu.read(&self.decode),
            queries: gpu.read(&q.words),
            weights: gpu.read(&q.weights),
            pages: gpu.read(&batch.table),
            plan: gpu.read(&batch.plan),
            candidates: candidates.map_or(ptr::null(), |c| gpu.read(&c.ids)),
            heads: q.heads.try_into()?,
            pitch: q.pitch.try_into()?,
            candidate_count: candidates.map_or(0, |c| c.count as i32),
            block: blocks.try_into()?,
        };
        let s = Selection {
            ranks: gpu.write(&mut ranks),
            sorted: gpu.write(&mut sorted),
            blocks: gpu.write(&mut block_ranks),
            sort: gpu.write(&mut sort),
            sort_bytes: scratch.sort_bytes,
            top_rows: result
                .logical
                .as_mut()
                .map_or(ptr::null_mut(), |x| gpu.write(x)),
            top_slots: result
                .slots
                .as_mut()
                .map_or(ptr::null_mut(), |x| gpu.write(x)),
            top_scores: result
                .scores
                .as_mut()
                .map_or(ptr::null_mut(), |x| gpu.write(x)),
            top_blocks: result
                .candidates
                .as_mut()
                .map_or(ptr::null_mut(), |x| gpu.write(&mut x.ids)),
            rows: batch.rows.try_into()?,
            width: width_i32,
            output: top_i32,
            block_output: block_output.try_into()?,
            tile_rows: tile.try_into()?,
        };
        status(
            // The launcher reads the immutable host metadata while choosing the scorer.
            unsafe {
                ampweave_deepseek_index_select(
                    gpu.raw(),
                    &a,
                    &s,
                    batch.host.packed_rows().as_ptr(),
                    shared_prefixes.map_or(ptr::null(), |p| p.as_ptr()),
                )
            },
            "DeepSeek FP8 index top-k",
        )?;
        Ok(result)
    }
}
