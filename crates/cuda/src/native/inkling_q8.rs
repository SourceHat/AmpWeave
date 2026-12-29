use super::{
    Const, Gpu, Ptr,
    flash_next::qsa::{SLAB, Selection, Span, WIDE_SLAB},
    status,
};
use ampweave_core::{ampweave::PAGE, scheduler::PageIds};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaView, CudaViewMut};
use std::{ops::Range, rc::Rc};

const HEAD: usize = 128;
const GROUP: usize = 32;
const MAX_SPLITS: usize = 256;
const WINDOW_PARTITION: usize = 128;
const QSA_SPLITS: usize = 32;
pub(in crate::native) const QSA_HALF_WINDOW_ROWS: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OrderedStripe {
    pub rows: usize,
    pub splits: usize,
    pub keys: usize,
}

pub(super) fn ordered_stripe(
    base: usize,
    remaining: usize,
    window: usize,
    workspace: usize,
) -> Result<OrderedStripe> {
    let (keys, limit, local_splits) = if window != 0 {
        // Include the union of a 32-query tile and an unaligned first key.
        let splits = (window + 31 + WINDOW_PARTITION - 1).div_ceil(WINDOW_PARTITION);
        (WINDOW_PARTITION, remaining, splits)
    } else {
        let visible = base + 1;
        let target = visible.div_ceil(16).next_power_of_two().clamp(64, 4096);
        let keys = target.max(visible.div_ceil(MAX_SPLITS).next_power_of_two());
        let through = keys * if keys < 4096 { 16 } else { MAX_SPLITS };
        let limit = remaining.min(through - base);
        (keys, limit, 0)
    };
    let splits = |rows: usize| {
        if window == 0 {
            (base + rows).div_ceil(keys)
        } else {
            local_splits
        }
    };
    let first = splits(1);
    ensure!(
        limit > 0 && first > 0 && first <= workspace && first <= MAX_SPLITS,
        "ordered Q8 scratch is too small"
    );
    let (mut lo, mut hi) = (1, limit.min(workspace / first));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if mid <= workspace / splits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Ok(OrderedStripe {
        rows: lo,
        splits: splits(lo),
        keys,
    })
}

fn reduction_pairs(bytes: usize, heads: usize) -> usize {
    bytes / (heads * (HEAD + 2) * size_of::<f32>())
}

pub(super) fn decode_splits(gpu: &Gpu, kv_heads: usize, length: usize) -> usize {
    if length < 128 {
        return 1;
    }
    // One CTA per KV head underfills the device for single-token attention.
    let occupancy = gpu.sm_count.div_ceil(kv_heads).next_power_of_two().min(16);
    let long = length.div_ceil(4096).next_power_of_two().min(MAX_SPLITS);
    occupancy
        .max(long)
        .min(length.div_ceil(32).next_power_of_two())
}

#[repr(C)]
struct Rows {
    key: Ptr,
    value: Ptr,
    key_scale: Ptr,
    value_scale: Ptr,
}

#[repr(C)]
struct Shape {
    rows: i32,
    q_heads: i32,
    kv_heads: i32,
    base: i32,
    window: i32,
    relative_extent: i32,
    splits: i32,
    position: Const,
}

unsafe extern "C" {
    fn ampweave_qsa_reuse_pools(
        stream: Ptr,
        query: Const,
        cache: *const Rows,
        pages: Const,
        winners: Const,
        blocks: i32,
        output: Ptr,
        partial: Ptr,
        maxima: Ptr,
        denom: Ptr,
        shape: *const Shape,
        scratch: Ptr,
        bytes: usize,
    ) -> i32;
    fn ampweave_qsa_decode_half_window(
        stream: Ptr,
        cache: *const Rows,
        pages: Const,
        scratch: Ptr,
        first: i32,
        rows: i32,
    ) -> i32;
    fn ampweave_qsa_paged_half_window(
        stream: Ptr,
        query: Const,
        cache: *const Rows,
        pages: Const,
        winners: Const,
        blocks: i32,
        group: i32,
        output: Ptr,
        partial: Ptr,
        maxima: Ptr,
        denom: Ptr,
        shape: *const Shape,
        scratch: Const,
        first: i32,
        rows: i32,
    ) -> i32;
    fn ampweave_qsa_paged_q8(
        stream: Ptr,
        query: Const,
        cache: *const Rows,
        pages: Const,
        winners: Const,
        blocks: i32,
        group: i32,
        output: Ptr,
        partial: Ptr,
        maxima: Ptr,
        denom: Ptr,
        shape: *const Shape,
        rotated: i32,
        fixed_order: i32,
    ) -> i32;
    fn ampweave_prefill_q8_256(
        stream: Ptr,
        query: Const,
        cache: *const Rows,
        pages: Const,
        output: Ptr,
        workspace: Ptr,
        bytes: usize,
        rows: i32,
        q_heads: i32,
        kv_heads: i32,
        base: i32,
    ) -> i32;
    fn ampweave_inkling_q8_pack(
        stream: Ptr,
        key: Const,
        value: Const,
        pending: *const Rows,
        rows: i32,
        kv_heads: i32,
    ) -> i32;
    fn ampweave_inkling_q8_attention_partitioned(
        stream: Ptr,
        query: Const,
        relative: Const,
        sink: Const,
        old: *const Rows,
        pending: *const Rows,
        pages: Const,
        output: Ptr,
        partial: Ptr,
        maxima: Ptr,
        denom: Ptr,
        shape: *const Shape,
        partition_keys: i32,
    ) -> i32;
    fn ampweave_inkling_q8_commit(
        stream: Ptr,
        old: *const Rows,
        pending: *const Rows,
        pages: Const,
        rows: i32,
        kv_heads: i32,
        base: i32,
        window: i32,
        position: Const,
    ) -> i32;
    fn ampweave_paged_q8(
        stream: Ptr,
        query: Const,
        key: Const,
        value: Const,
        old: *const Rows,
        pending: *const Rows,
        pages: Const,
        output: Ptr,
        partial: Ptr,
        maxima: Ptr,
        denom: Ptr,
        shape: *const Shape,
        head_dim: i32,
        decode_splits: *const i32,
    ) -> i32;
    fn ampweave_append_paged_q8(
        stream: Ptr,
        key: Const,
        value: Const,
        old: *const Rows,
        pending: *const Rows,
        pages: Const,
        rows: i32,
        kv_heads: i32,
        base: i32,
        head_dim: i32,
        rotated: i32,
    ) -> i32;
    fn ampweave_sensenova_paged_q6(
        stream: Ptr,
        query: Const,
        key: Const,
        value: Const,
        cache: *const Rows,
        pages: Const,
        output: Ptr,
        partial: Ptr,
        maxima: Ptr,
        denom: Ptr,
        shape: *const Shape,
    ) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Direct,
    // An unsigned midpoint code after a normalized Hadamard transform.
    // QSA consumes and produces FP16 when using this encoding.
    Rotated,
}

pub struct Q8 {
    capacity: usize,
    heads: usize,
    head_dim: usize,
    encoding: Encoding,
    key: CudaSlice<i8>,
    value: CudaSlice<i8>,
    key_scale: CudaSlice<u16>,
    value_scale: CudaSlice<u16>,
}

impl Q8 {
    pub fn new(gpu: &Gpu, heads: usize, capacity: usize) -> Result<Self> {
        Self::with_head_dim(gpu, heads, HEAD, capacity)
    }

    pub fn with_head_dim(
        gpu: &Gpu,
        heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<Self> {
        Self::with_encoding(gpu, heads, head_dim, capacity, Encoding::Direct)
    }

    pub fn with_encoding(
        gpu: &Gpu,
        heads: usize,
        head_dim: usize,
        capacity: usize,
        encoding: Encoding,
    ) -> Result<Self> {
        ensure!(
            (1..=64).contains(&heads)
                && matches!(head_dim, 128 | 256)
                && (encoding == Encoding::Direct || head_dim == 256)
                && capacity > 0,
            "invalid Q8 cache shape"
        );
        let len = capacity
            .checked_mul(heads * head_dim)
            .context("Q8 cache size overflow")?;
        Ok(Self {
            capacity,
            heads,
            head_dim,
            encoding,
            key: gpu.zeros(len)?,
            value: gpu.zeros(len)?,
            key_scale: gpu.zeros(len / GROUP)?,
            value_scale: gpu.zeros(len / GROUP)?,
        })
    }

    pub(super) fn encoding(&self) -> Encoding {
        self.encoding
    }

    fn raw(&mut self, gpu: &Gpu, start: usize) -> Rows {
        let offset = start * self.heads * self.head_dim;
        Rows {
            key: gpu.write(&mut self.key).wrapping_byte_add(offset),
            value: gpu.write(&mut self.value).wrapping_byte_add(offset),
            key_scale: gpu
                .write(&mut self.key_scale)
                .wrapping_byte_add(offset / GROUP * 2),
            value_scale: gpu
                .write(&mut self.value_scale)
                .wrapping_byte_add(offset / GROUP * 2),
        }
    }

    pub fn copy_ring(&mut self, gpu: &Gpu, from: usize, to: usize, rows: usize) -> Result<()> {
        ensure!(
            (from..from + rows).end <= self.capacity
                && (to..to + rows).end <= self.capacity
                && (from + rows <= to || to + rows <= from),
            "invalid Q8 ring copy"
        );
        let width = self.heads * self.head_dim;
        fn copy<T: cudarc::driver::DeviceRepr>(
            gpu: &Gpu,
            slice: &mut CudaSlice<T>,
            from: usize,
            to: usize,
            len: usize,
        ) -> Result<()> {
            // The slices are proven disjoint; both copies are ordered on the owner stream.
            let pivot = from.max(to);
            let (mut low, mut high) = slice.split_at_mut(pivot);
            if from < to {
                gpu.stream
                    .memcpy_dtod(&low.slice(from..from + len), &mut high.slice_mut(..len))?;
            } else {
                gpu.stream
                    .memcpy_dtod(&high.slice(..len), &mut low.slice_mut(to..to + len))?;
            }
            Ok(())
        }
        for buf in [&mut self.key, &mut self.value] {
            copy(gpu, buf, from * width, to * width, rows * width)?;
        }
        for buf in [&mut self.key_scale, &mut self.value_scale] {
            copy(
                gpu,
                buf,
                from * width / GROUP,
                to * width / GROUP,
                rows * width / GROUP,
            )?;
        }
        Ok(())
    }
}

pub(super) struct Q6 {
    capacity: usize,
    key: CudaSlice<u32>,
    value: CudaSlice<u32>,
    key_scale: CudaSlice<u16>,
    value_scale: CudaSlice<u16>,
}

impl Q6 {
    pub(super) const QUERY_HEADS: usize = 16;
    pub(super) const KV_HEADS: usize = 4;
    pub(super) const HEAD_DIM: usize = 256;
    const KV_GROUPS: usize = Self::KV_HEADS * Self::HEAD_DIM / GROUP;
    const WORDS: usize = 6;
    pub(super) const BYTES_PER_TOKEN: usize =
        2 * Self::KV_GROUPS * (Self::WORDS * size_of::<u32>() + size_of::<u16>());

    pub(super) fn new(gpu: &Gpu, capacity: usize) -> Result<Self> {
        ensure!(
            (PAGE..=2_097_152).contains(&capacity) && capacity.is_multiple_of(PAGE),
            "invalid SenseNova Q6 cache capacity"
        );
        let groups = capacity * Self::KV_GROUPS;
        Ok(Self {
            capacity,
            key: gpu.zeros(groups * Self::WORDS)?,
            value: gpu.zeros(groups * Self::WORDS)?,
            key_scale: gpu.zeros(groups)?,
            value_scale: gpu.zeros(groups)?,
        })
    }

    fn raw(&mut self, gpu: &Gpu) -> Rows {
        Rows {
            key: gpu.write(&mut self.key),
            value: gpu.write(&mut self.value),
            key_scale: gpu.write(&mut self.key_scale),
            value_scale: gpu.write(&mut self.value_scale),
        }
    }
}

pub struct PageTable {
    ids: CudaSlice<u32>,
    len: usize,
    pub(super) runs: super::page_runs::PageRuns,
    pub(super) capacity: usize,
}

impl PageTable {
    pub fn new(gpu: &Gpu, ids: &[u32], capacity: usize) -> Result<Self> {
        ensure!(
            !ids.is_empty()
                && capacity.is_multiple_of(PAGE)
                && capacity <= i32::MAX as usize
                && ids.iter().all(|&p| (p as usize) < capacity / PAGE),
            "Q8 page table points outside the cache"
        );
        Ok(Self {
            ids: gpu.upload(ids)?,
            len: ids.len(),
            runs: super::page_runs::PageRuns::new(ids),
            capacity,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub fn device_view(&self) -> CudaView<'_, u32> {
        self.ids.slice(..self.len)
    }
}

/// One reusable device page table for a request slot on the owner stream.
pub struct ResidentPageTable {
    table: Rc<PageTable>,
    staged: PageIds,
}

impl ResidentPageTable {
    pub fn new(gpu: &Gpu, pages: usize, capacity: usize) -> Result<Self> {
        ensure!(
            capacity.is_multiple_of(PAGE)
                && capacity <= i32::MAX as usize
                && (1..=capacity / PAGE).contains(&pages),
            "invalid resident Q8 page table capacity"
        );
        Ok(Self {
            table: Rc::new(PageTable {
                ids: gpu.zeros(pages)?,
                len: 0,
                runs: super::page_runs::PageRuns::default(),
                capacity,
            }),
            staged: PageIds::default(),
        })
    }

    pub fn stage(&mut self, gpu: &Gpu, ids: &PageIds) -> Result<Rc<PageTable>> {
        ensure!(
            !ids.is_empty() && ids.len() <= self.table.ids.len(),
            "invalid resident Q8 page table length"
        );
        if std::ptr::eq(self.staged.as_slice(), ids.as_slice()) {
            return Ok(Rc::clone(&self.table));
        }
        let keep = self.staged.common_prefix_len(ids);
        if keep == ids.len() && keep == self.staged.len() {
            self.staged = ids.clone();
            return Ok(Rc::clone(&self.table));
        }
        let Some(table) = Rc::get_mut(&mut self.table) else {
            // A draft plan may still hold the older logical view.
            return Ok(Rc::new(PageTable::new(gpu, ids, self.table.capacity)?));
        };
        let changed = &ids[keep..];
        ensure!(
            changed
                .iter()
                .all(|&id| (id as usize) < table.capacity / PAGE),
            "Q8 page table points outside the cache"
        );
        if !changed.is_empty() {
            gpu.upload_view(changed, &mut table.ids.slice_mut(keep..ids.len()))?;
        }
        table.len = ids.len();
        table.runs.stage(ids, keep);
        self.staged = ids.clone();
        Ok(Rc::clone(&self.table))
    }
}

pub struct AttentionScratch {
    pending: Q8,
    partial: CudaSlice<f32>,
    maxima: CudaSlice<f32>,
    denom: CudaSlice<f32>,
    ordered: bool,
    fixed_paged_decode: bool,
}

pub(in crate::native) struct QsaHalfWindow<'a> {
    scratch: CudaViewMut<'a, u8>,
    first: i32,
    rows: i32,
}

pub(in crate::native) struct QsaReduction<'a> {
    buffer: CudaViewMut<'a, u8>,
    rows: usize,
}

impl<'a> QsaReduction<'a> {
    fn borrow(buffer: CudaViewMut<'a, u8>, heads: usize, dim: usize) -> Option<Self> {
        let capacity = buffer.len() / (size_of::<f32>() * QSA_SPLITS * heads * (dim + 2));
        let rows = [WIDE_SLAB, 64, 32].into_iter().find(|&n| n <= capacity)?;
        Some(Self { buffer, rows })
    }

    pub(in crate::native) fn rows(&self) -> usize {
        self.rows
    }

    fn pointers(&mut self, gpu: &Gpu, heads: usize, dim: usize) -> (Ptr, Ptr, Ptr) {
        let plane = self.rows * QSA_SPLITS * heads * size_of::<f32>();
        let partial = gpu.write(&mut self.buffer);
        (
            partial,
            partial.wrapping_byte_add(plane * dim),
            partial.wrapping_byte_add(plane * (dim + 1)),
        )
    }
}

impl AttentionScratch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_paged_q6(
        &mut self,
        gpu: &Gpu,
        cache: &mut Q6,
        query: &CudaSlice<u16>,
        key: &CudaSlice<u16>,
        value: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        token_rows: Range<usize>,
        base: usize,
        pages: &PageTable,
    ) -> Result<()> {
        let rows = token_rows.len();
        let end = base.checked_add(rows).context("Q6 position overflow")?;
        let q_width = Q6::QUERY_HEADS * Q6::HEAD_DIM;
        let kv_width = Q6::KV_HEADS * Q6::HEAD_DIM;
        ensure!(
            (1..=self.pending.capacity).contains(&rows)
                && token_rows.end <= query.len().min(output.len()) / q_width
                && token_rows.end <= key.len().min(value.len()) / kv_width
                && cache.capacity == pages.capacity
                && end <= cache.capacity
                && end.div_ceil(PAGE) <= pages.len(),
            "invalid SenseNova Q6 attention spans"
        );
        let available = (self.maxima.len().min(self.denom.len()))
            .min(self.partial.len() / Q6::HEAD_DIM)
            / (rows * Q6::QUERY_HEADS);
        let splits = if rows <= 4 {
            decode_splits(gpu, Q6::KV_HEADS, end).min(available.max(1))
        } else {
            1
        };
        let shape = Shape {
            rows: rows.try_into()?,
            q_heads: Q6::QUERY_HEADS as i32,
            kv_heads: Q6::KV_HEADS as i32,
            base: base.try_into()?,
            window: 0,
            relative_extent: 0,
            splits: splits.try_into()?,
            position: std::ptr::null(),
        };
        let q_offset = token_rows.start * q_width * size_of::<u16>();
        let kv_offset = token_rows.start * kv_width * size_of::<u16>();
        let packed = cache.raw(gpu);
        status(
            unsafe {
                ampweave_sensenova_paged_q6(
                    gpu.raw(),
                    gpu.read(query).wrapping_byte_add(q_offset),
                    gpu.read(key).wrapping_byte_add(kv_offset),
                    gpu.read(value).wrapping_byte_add(kv_offset),
                    &packed,
                    gpu.read_view(&pages.device_view()),
                    gpu.write(output).wrapping_byte_add(q_offset),
                    gpu.write(&mut self.partial),
                    gpu.write(&mut self.maxima),
                    gpu.write(&mut self.denom),
                    &shape,
                )
            },
            "SenseNova paged Q6 attention",
        )
    }

    pub(super) fn set_ordered(&mut self, ordered: bool) {
        self.ordered = ordered;
    }

    pub(super) fn ordered(&self) -> bool {
        self.ordered
    }

    /// Reduce each short verification row with its singleton decode geometry.
    pub fn set_fixed_paged_decode(&mut self, enabled: bool) {
        self.fixed_paged_decode = enabled;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_paged(
        &mut self,
        gpu: &Gpu,
        old: &mut Q8,
        key: &CudaSlice<u16>,
        value: &CudaSlice<u16>,
        rows: Range<usize>,
        base: usize,
        pages: &PageTable,
    ) -> Result<()> {
        let width = old.heads * old.head_dim;
        let end = base
            .checked_add(rows.len())
            .context("Q8 append position overflow")?;
        ensure!(
            !rows.is_empty()
                && rows.len() <= self.pending.capacity
                && old.heads == self.pending.heads
                && old.head_dim == self.pending.head_dim
                && rows.end <= key.len().min(value.len()) / width
                && old.capacity == pages.capacity
                && end.div_ceil(PAGE) <= pages.len(),
            "invalid paged Q8 append spans"
        );
        let offset = rows.start * width * 2;
        let cache = old.raw(gpu, 0);
        let pending = self.pending.raw(gpu, 0);
        status(
            unsafe {
                ampweave_append_paged_q8(
                    gpu.raw(),
                    gpu.read(key).wrapping_byte_add(offset),
                    gpu.read(value).wrapping_byte_add(offset),
                    &cache,
                    &pending,
                    gpu.read_view(&pages.device_view()),
                    rows.len().try_into()?,
                    old.heads.try_into()?,
                    base.try_into()?,
                    old.head_dim.try_into()?,
                    i32::from(old.encoding == Encoding::Rotated),
                )
            },
            "append paged Q8 cache",
        )
    }

    pub fn new(gpu: &Gpu, q_heads: usize, kv_heads: usize, chunk: usize) -> Result<Self> {
        Self::with_head_dim(gpu, q_heads, kv_heads, HEAD, chunk)
    }

    pub fn with_head_dim(
        gpu: &Gpu,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        chunk: usize,
    ) -> Result<Self> {
        ensure!(
            kv_heads > 0
                && q_heads >= kv_heads
                && q_heads.is_multiple_of(kv_heads)
                && q_heads / kv_heads <= if head_dim == 256 { 16 } else { 8 }
                && (1..=4096).contains(&chunk),
            "invalid Q8 attention tile geometry"
        );
        let reduce = MAX_SPLITS * 2 * q_heads;
        Ok(Self {
            pending: Q8::with_head_dim(gpu, kv_heads, head_dim, chunk)?,
            partial: gpu.zeros(reduce * head_dim)?,
            maxima: gpu.zeros(reduce)?,
            denom: gpu.zeros(reduce)?,
            ordered: false,
            fixed_paged_decode: false,
        })
    }

    pub(in crate::native) fn prepare_qsa_prefill<'a>(
        &self,
        gpu: &Gpu,
        cache: &mut Q8,
        span: &Span<'_>,
        q_heads: usize,
        scratch: &'a mut CudaSlice<u8>,
    ) -> Result<(Option<QsaHalfWindow<'a>>, Option<QsaReduction<'a>>)> {
        if !gpu.use_sm80_qwen4_prefetch
            || !gpu.stable_fp16_matmul
            || cache.encoding != Encoding::Rotated
            || (q_heads, cache.heads, cache.head_dim) != (16, 2, 256)
            || span.rows.len() <= SLAB
        {
            return Ok((None, None));
        }
        let end = span.position + span.rows.len();
        let bytes_per_row = 4 * cache.heads * cache.head_dim;
        let rows = end
            .min(scratch.len() / bytes_per_row)
            .min(QSA_HALF_WINDOW_ROWS);
        // Keep the existing window coverage. The reductions borrow only its unused tail.
        let rows = if span.rows.len() >= 128 && rows * 2 >= end {
            rows
        } else {
            0
        };
        let (decoded, remaining) = scratch.split_at_mut(rows * bytes_per_row);
        let reduction = QsaReduction::borrow(remaining, q_heads, cache.head_dim);
        if rows == 0 {
            return Ok((None, reduction));
        }
        let mut window = QsaHalfWindow {
            scratch: decoded,
            first: (end - rows).try_into()?,
            rows: rows.try_into()?,
        };
        let cache = cache.raw(gpu, 0);
        status(
            unsafe {
                ampweave_qsa_decode_half_window(
                    gpu.raw(),
                    &cache,
                    gpu.read_view(&span.pages.device_view()),
                    gpu.write(&mut window.scratch),
                    window.first,
                    window.rows,
                )
            },
            "decode temporary QSA K/V window",
        )?;
        Ok((Some(window), reduction))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::native) fn attend_reused_pools(
        &mut self,
        gpu: &Gpu,
        cache: &mut Q8,
        query: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        q_heads: usize,
        selection: &Selection<'_>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<bool> {
        let rows = selection.rows.len();
        if !(16..=128).contains(&rows)
            || selection.group != 4
            || selection.blocks != 512
            || (q_heads, cache.heads, cache.head_dim, cache.encoding)
                != (16, 2, 256, Encoding::Rotated)
            || !gpu.use_sm80_qwen4_prefetch
            || !gpu.stable_fp16_matmul
            || scratch.len() < 4 << 20
        {
            return Ok(false);
        }
        let shape = Shape {
            rows: rows.try_into()?,
            q_heads: 16,
            kv_heads: 2,
            base: selection.base.try_into()?,
            window: 0,
            relative_extent: 0,
            splits: 32,
            position: std::ptr::null(),
        };
        let shift = 2 * selection.rows.start * 16 * 256;
        let cache = cache.raw(gpu, 0);
        let bytes = scratch.len();
        status(
            unsafe {
                ampweave_qsa_reuse_pools(
                    gpu.raw(),
                    gpu.read(query).wrapping_byte_add(shift),
                    &cache,
                    gpu.read_view(&selection.pages.device_view()),
                    gpu.read_view(&selection.winners),
                    selection.blocks.try_into()?,
                    gpu.write(output).wrapping_byte_add(shift),
                    gpu.write(&mut self.partial),
                    gpu.write(&mut self.maxima),
                    gpu.write(&mut self.denom),
                    &shape,
                    gpu.write(scratch),
                    bytes,
                )
            },
            "reuse selected QSA pools",
        )?;
        Ok(true)
    }

    /// Attend directly to pooled selections, reusing the predecoded window when available.
    #[allow(clippy::too_many_arguments)]
    /// Run selected-pool Q8 attention without optional serving scratch.
    pub fn attend_selected_pools(
        &mut self,
        gpu: &Gpu,
        cache: &mut Q8,
        query: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        q_heads: usize,
        selection: &Selection<'_>,
    ) -> Result<()> {
        self.attend_selected(gpu, cache, query, output, q_heads, selection, None, None)
    }

    #[expect(clippy::too_many_arguments)]
    pub(in crate::native) fn attend_selected(
        &mut self,
        gpu: &Gpu,
        cache: &mut Q8,
        query: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        q_heads: usize,
        selection: &Selection<'_>,
        window: Option<&QsaHalfWindow<'_>>,
        reduction: Option<&mut QsaReduction<'_>>,
    ) -> Result<()> {
        let rows = selection.rows.len();
        let kv_heads = cache.heads;
        let d = cache.head_dim;
        let end = selection.base + rows;
        ensure!(
            d == 256
                && rows > 0
                && cache.capacity == selection.pages.capacity
                && cache.heads == self.pending.heads
                && d == self.pending.head_dim
                && q_heads.is_multiple_of(kv_heads)
                && (1..=16).contains(&(q_heads / kv_heads))
                && selection.rows.end <= query.len().min(output.len()) / (q_heads * d)
                && end.div_ceil(PAGE) <= selection.pages.len(),
            "invalid QSA attention geometry"
        );
        let space = reduction
            .as_ref()
            .map_or(self.maxima.len(), |r| r.rows() * QSA_SPLITS * q_heads)
            / (q_heads * rows);
        let fixed_order = gpu.stable_fp16_matmul;
        let splits = if fixed_order {
            // Pass a cap independent of the slab width. CUDA derives the
            // split count for each query from its own visible keys.
            ensure!(
                space >= QSA_SPLITS,
                "fixed-order QSA split workspace is too small"
            );
            QSA_SPLITS
        } else {
            let selected = end.min(selection.blocks * selection.group + selection.group - 1);
            let occupancy = gpu
                .sm_count
                .div_ceil(rows * kv_heads)
                .next_power_of_two()
                .min(32);
            occupancy.min(selected.div_ceil(64)).min(space).max(1)
        };
        let shift = 2 * selection.rows.start * q_heads * d;
        let rotated = i32::from(cache.encoding == Encoding::Rotated);
        let cache = cache.raw(gpu, 0);
        let shape = Shape {
            rows: rows.try_into()?,
            q_heads: q_heads.try_into()?,
            kv_heads: kv_heads.try_into()?,
            base: selection.base.try_into()?,
            window: 0,
            relative_extent: 0,
            splits: splits.try_into()?,
            position: std::ptr::null(),
        };
        let query = gpu.read(query).wrapping_byte_add(shift);
        let output = gpu.write(output).wrapping_byte_add(shift);
        let pages = gpu.read_view(&selection.pages.device_view());
        let winners = gpu.read_view(&selection.winners);
        let (blocks, group) = (selection.blocks.try_into()?, selection.group.try_into()?);
        let (partial, maxima, denom) = match reduction {
            Some(r) => r.pointers(gpu, q_heads, d),
            None => (
                gpu.write(&mut self.partial),
                gpu.write(&mut self.maxima),
                gpu.write(&mut self.denom),
            ),
        };
        let code = unsafe {
            if let Some(window) = window {
                ampweave_qsa_paged_half_window(
                    gpu.raw(),
                    query,
                    &cache,
                    pages,
                    winners,
                    blocks,
                    group,
                    output,
                    partial,
                    maxima,
                    denom,
                    &shape,
                    gpu.read_view(&window.scratch),
                    window.first,
                    window.rows,
                )
            } else {
                ampweave_qsa_paged_q8(
                    gpu.raw(),
                    query,
                    &cache,
                    pages,
                    winners,
                    blocks,
                    group,
                    output,
                    partial,
                    maxima,
                    denom,
                    &shape,
                    rotated,
                    i32::from(fixed_order),
                )
            }
        };
        status(code, "Flash Next sparse Q8 attention")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        gpu: &Gpu,
        old: &mut Q8,
        query: &CudaSlice<u16>,
        key: &CudaSlice<u16>,
        value: &CudaSlice<u16>,
        relative: &CudaSlice<u16>,
        sink: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        token_rows: Range<usize>,
        base: usize,
        q_heads: usize,
        relative_extent: usize,
        window_and_offset: Option<(usize, usize)>,
        pages: &CudaSlice<u32>,
        replay: Option<(&CudaSlice<i32>, usize)>,
    ) -> Result<()> {
        self.forward_with_workspace(
            gpu,
            old,
            query,
            key,
            value,
            relative,
            sink,
            output,
            token_rows,
            base,
            q_heads,
            relative_extent,
            window_and_offset,
            pages,
            replay,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_workspace(
        &mut self,
        gpu: &Gpu,
        old: &mut Q8,
        query: &CudaSlice<u16>,
        key: &CudaSlice<u16>,
        value: &CudaSlice<u16>,
        relative: &CudaSlice<u16>,
        sink: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        token_rows: Range<usize>,
        base: usize,
        q_heads: usize,
        relative_extent: usize,
        window_and_offset: Option<(usize, usize)>,
        pages: &CudaSlice<u32>,
        replay: Option<(&CudaSlice<i32>, usize)>,
        shared: Option<&mut CudaSlice<u8>>,
    ) -> Result<()> {
        let end = token_rows.end;
        let rows = token_rows.len();
        let kv_heads = old.heads;
        ensure!(
            rows > 0
                && rows <= self.pending.capacity
                && kv_heads == self.pending.heads
                && old.head_dim == HEAD
                && old.encoding == Encoding::Direct
                && self.pending.head_dim == HEAD
                && q_heads >= kv_heads
                && end * q_heads * HEAD <= query.len().min(output.len())
                && end * kv_heads * HEAD <= key.len().min(value.len())
                && end * q_heads * relative_extent <= relative.len()
                && end * q_heads <= sink.len(),
            "invalid Inkling Q8 input shape"
        );
        let (window, offset) = window_and_offset.unwrap_or((0, 0));
        let table = if window == 0 {
            ensure!(
                (base + rows).div_ceil(PAGE) <= pages.len(),
                "global page table is too short"
            );
            gpu.read(pages)
        } else {
            ensure!(offset + window <= old.capacity, "local ring outside cache");
            std::ptr::null()
        };
        let legacy_splits = if let Some((position, splits)) = replay {
            ensure!(
                rows == 1 && end <= position.len(),
                "invalid replay attention rows"
            );
            splits
        } else if rows == 1 {
            let visible = if window == 0 {
                base + 1
            } else {
                (base + 1).min(window)
            };
            decode_splits(gpu, kv_heads, visible)
        } else if rows <= 2 && window == 0 {
            (base + rows).div_ceil(4096).clamp(1, MAX_SPLITS)
        } else {
            1
        };
        ensure!(
            self.ordered
                || legacy_splits == 1
                || legacy_splits * rows * q_heads * HEAD <= self.partial.len(),
            "attention split workspace too small"
        );
        let scratch = self.pending.raw(gpu, 0);
        let cache = old.raw(gpu, offset);
        let (width, qwidth) = (kv_heads * HEAD, q_heads * HEAD);
        let own_pairs = self.partial.len() / qwidth;
        let mut shared = shared.filter(|buf| {
            self.ordered && rows > 1 && reduction_pairs(buf.len(), q_heads) > own_pairs
        });
        let pairs = shared
            .as_ref()
            .map_or(own_pairs, |buf| reduction_pairs(buf.len(), q_heads));
        let mut token = token_rows.start;
        while token < end {
            let base = base + (token - token_rows.start);
            let OrderedStripe { rows, splits, keys } = if self.ordered {
                let plan = ordered_stripe(base, end - token, window, pairs)?;
                ensure!(
                    replay.is_none_or(|(_, captured)| captured == plan.splits),
                    "ordered Q8 replay geometry changed"
                );
                plan
            } else {
                OrderedStripe {
                    rows,
                    splits: legacy_splits,
                    keys: 0,
                }
            };
            let shape = Shape {
                rows: rows.try_into()?,
                q_heads: q_heads.try_into()?,
                kv_heads: kv_heads.try_into()?,
                base: base.try_into()?,
                window: window.try_into()?,
                relative_extent: relative_extent.try_into()?,
                splits: splits.try_into()?,
                position: replay.map_or(std::ptr::null(), |(pos, _)| {
                    gpu.read(pos)
                        .wrapping_byte_add(token * std::mem::size_of::<i32>())
                }),
            };
            status(
                unsafe {
                    ampweave_inkling_q8_pack(
                        gpu.raw(),
                        gpu.read(key).wrapping_byte_add(token * width * 2),
                        gpu.read(value).wrapping_byte_add(token * width * 2),
                        &scratch,
                        shape.rows,
                        shape.kv_heads,
                    )
                },
                "pack Inkling Q8 rows",
            )?;
            let (partial, maxima, denom) = if let Some(buf) = shared.as_deref_mut() {
                // The expert and attention phases use the same owner stream.
                let ptr = gpu.write(buf);
                let stats_bytes = pairs * q_heads * size_of::<f32>();
                let maxima = ptr.wrapping_byte_add(stats_bytes * HEAD);
                (ptr, maxima, maxima.wrapping_byte_add(stats_bytes))
            } else {
                (
                    gpu.write(&mut self.partial),
                    gpu.write(&mut self.maxima),
                    gpu.write(&mut self.denom),
                )
            };
            status(
                unsafe {
                    ampweave_inkling_q8_attention_partitioned(
                        gpu.raw(),
                        gpu.read(query).wrapping_byte_add(token * qwidth * 2),
                        gpu.read(relative)
                            .wrapping_byte_add(token * q_heads * relative_extent * 2),
                        gpu.read(sink).wrapping_byte_add(token * q_heads * 2),
                        &cache,
                        &scratch,
                        table,
                        gpu.write(output).wrapping_byte_add(token * qwidth * 2),
                        partial,
                        maxima,
                        denom,
                        &shape,
                        keys.try_into()?,
                    )
                },
                "Inkling Q8 attention",
            )?;
            status(
                unsafe {
                    ampweave_inkling_q8_commit(
                        gpu.raw(),
                        &cache,
                        &scratch,
                        table,
                        shape.rows,
                        shape.kv_heads,
                        shape.base,
                        shape.window,
                        shape.position,
                    )
                },
                "commit Inkling Q8 rows",
            )?;
            token += rows;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_flash_prefill(
        &mut self,
        gpu: &Gpu,
        cache: &mut Q8,
        query: &CudaSlice<u16>,
        key: &CudaSlice<u16>,
        value: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        token_rows: Range<usize>,
        base: usize,
        q_heads: usize,
        pages: &PageTable,
        workspace: &mut CudaSlice<u16>,
    ) -> Result<bool> {
        let rows = token_rows.len();
        let d = 256;
        let kv = cache.heads;
        if cache.encoding != Encoding::Direct || cache.head_dim != d || rows < 32 {
            return Ok(false);
        }
        ensure!(
            (1..=128).contains(&q_heads)
                && q_heads.is_multiple_of(kv)
                && token_rows.end <= query.len().min(output.len()) / (q_heads * d),
            "invalid flash Q8 prefill spans"
        );
        let row_heads = rows * q_heads;
        let fixed = 6 * row_heads * d + 8 * row_heads.next_multiple_of(32);
        let bytes = workspace.len() * 2;
        if bytes < fixed + 4 * rows * kv * d {
            return Ok(false);
        }
        self.append_paged(gpu, cache, key, value, token_rows.clone(), base, pages)?;
        let shift = token_rows.start * q_heads * d * 2;
        let q8 = cache.raw(gpu, 0);
        status(
            unsafe {
                ampweave_prefill_q8_256(
                    gpu.raw(),
                    gpu.read(query).wrapping_byte_add(shift),
                    &q8,
                    gpu.read_view(&pages.device_view()),
                    gpu.write(output).wrapping_byte_add(shift),
                    gpu.write(workspace),
                    bytes,
                    rows.try_into()?,
                    q_heads.try_into()?,
                    kv.try_into()?,
                    base.try_into()?,
                )
            },
            "segmented Q8 prefill",
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged(
        &mut self,
        gpu: &Gpu,
        old: &mut Q8,
        query: &CudaSlice<u16>,
        key: &CudaSlice<u16>,
        value: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        token_rows: Range<usize>,
        base: usize,
        q_heads: usize,
        pages: &PageTable,
    ) -> Result<()> {
        let rows = token_rows.len();
        let d = old.head_dim;
        let kv_heads = old.heads;
        ensure!(
            rows > 0
                && rows <= self.pending.capacity
                && d == self.pending.head_dim
                && old.encoding == Encoding::Direct
                && kv_heads == self.pending.heads
                && q_heads.is_multiple_of(kv_heads)
                && (1..=8).contains(&(q_heads / kv_heads))
                && token_rows.end <= query.len().min(output.len()) / (q_heads * d)
                && token_rows.end <= key.len().min(value.len()) / (kv_heads * d)
                && old.capacity == pages.capacity,
            "invalid Q8 paged attention spans"
        );
        let end = base.checked_add(rows).context("Q8 position overflow")?;
        ensure!(
            end.div_ceil(PAGE) <= pages.len(),
            "Q8 page table is too short"
        );
        let mut per_row = [0i32; 4];
        let fixed = self.fixed_paged_decode && (2..=4).contains(&rows);
        let splits = if fixed {
            for (r, split) in per_row[..rows].iter_mut().enumerate() {
                *split = decode_splits(gpu, kv_heads, base + r + 1) as i32;
            }
            per_row.into_iter().max().unwrap() as usize
        } else if rows == 1 {
            decode_splits(gpu, kv_heads, end)
        } else if rows == 2 || (d == 256 && rows <= 4) {
            // Draft verification also needs enough CTAs to read a long prefix in parallel.
            let available = self.maxima.len() / (rows * q_heads);
            end.div_ceil(4096).clamp(1, available.clamp(1, MAX_SPLITS))
        } else {
            1
        };
        if fixed
            && (splits * rows * q_heads > self.maxima.len()
                || splits * rows * q_heads * d > self.partial.len())
        {
            for (r, at) in token_rows.enumerate() {
                self.forward_paged(
                    gpu,
                    old,
                    query,
                    key,
                    value,
                    output,
                    at..at + 1,
                    base + r,
                    q_heads,
                    pages,
                )?;
            }
            return Ok(());
        }
        ensure!(
            splits == 1
                || (splits * rows * q_heads <= self.maxima.len()
                    && splits * rows * q_heads * d <= self.partial.len()),
            "Q8 split workspace is too small"
        );
        let qi = token_rows.start * q_heads * d * 2;
        let vi = token_rows.start * kv_heads * d * 2;
        let cache = old.raw(gpu, 0);
        let pending = self.pending.raw(gpu, 0);
        let shape = Shape {
            rows: rows.try_into()?,
            q_heads: q_heads.try_into()?,
            kv_heads: kv_heads.try_into()?,
            base: base.try_into()?,
            window: 0,
            relative_extent: 0,
            splits: splits.try_into()?,
            position: std::ptr::null(),
        };
        status(
            unsafe {
                ampweave_paged_q8(
                    gpu.raw(),
                    gpu.read(query).wrapping_byte_add(qi),
                    gpu.read(key).wrapping_byte_add(vi),
                    gpu.read(value).wrapping_byte_add(vi),
                    &cache,
                    &pending,
                    gpu.read_view(&pages.device_view()),
                    gpu.write(output).wrapping_byte_add(qi),
                    gpu.write(&mut self.partial),
                    gpu.write(&mut self.maxima),
                    gpu.write(&mut self.denom),
                    &shape,
                    d.try_into()?,
                    if fixed {
                        per_row.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                )
            },
            "paged Q8 attention",
        )
    }
}

#[cfg(test)]
mod geometry;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_stripes_cover_positions_within_the_same_scratch() -> Result<()> {
        for (window, mut base, rows) in [
            (0, 960, 512),
            (0, 2_030, 512),
            (0, 473_503, 1024),
            (0, 1_048_560, 128),
            (1024, 17, 256),
            (1024, 1022, 256),
        ] {
            let end = base + rows;
            while base < end {
                let stripe = ordered_stripe(base, end - base, window, 512)?;
                assert!(stripe.rows > 0 && stripe.rows * stripe.splits <= 512);
                let last_row = base + stripe.rows - 1;
                for pos in base..=last_row {
                    let one = ordered_stripe(pos, 1, window, 512)?;
                    assert_eq!(stripe.keys, one.keys);
                    assert!(one.splits <= stripe.splits);
                }
                if stripe.rows < end - base {
                    let next = ordered_stripe(last_row + 1, 1, window, 512)?;
                    assert!(next.keys != stripe.keys || (stripe.rows + 1) * next.splits > 512);
                }
                base = last_row + 1;
            }
        }
        Ok(())
    }
    use half::{bf16, f16};

    #[test]
    #[ignore = "requires one admitted CUDA device"]
    fn sensenova_q6_paged_attention_preserves_causal_restore() -> Result<()> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let gpu = Gpu::open_ampweave(&uuid)?;
        let (qh, kvh, d) = (Q6::QUERY_HEADS, Q6::KV_HEADS, Q6::HEAD_DIM);
        let cold = PAGE + 2;
        let rows = cold + 2;
        let capacity = PAGE * 3;
        let pages = PageTable::new(&gpu, &[2, 0, 1], capacity)?;
        let mut cache = Q6::new(&gpu, capacity)?;
        let mut scratch = AttentionScratch::with_head_dim(&gpu, qh, kvh, d, cold)?;
        let key_value = |row: usize, h: usize| ((row * 3 + h) % 11) as f64 / 4. - 1.25;
        let value = |row: usize, h: usize| ((row * 7 + h * 2) % 17) as f64 / 4. - 2.;
        let query_value = |row: usize, h: usize| ((row + h * 3) % 8 + 1) as f64 / 2.;
        let f16_bits = |x| f16::from_f64(x).to_bits();
        let mut q = vec![0_u16; rows * qh * d];
        let mut k = vec![0_u16; rows * kvh * d];
        let mut v = vec![0_u16; rows * kvh * d];
        for r in 0..rows {
            for h in 0..qh {
                q[(r * qh + h) * d] = f16_bits(query_value(r, h));
            }
            for h in 0..kvh {
                let at = (r * kvh + h) * d;
                k[at] = f16_bits(key_value(r, h));
                v[at] = f16_bits(value(r, h));
                v[at + 32] = f16_bits(value(r, h) / 2.);
            }
        }
        let (q, k, v) = (gpu.upload(&q)?, gpu.upload(&k)?, gpu.upload(&v)?);
        let mut result = gpu.zeros::<u16>(rows * qh * d)?;
        scratch.forward_paged_q6(
            &gpu,
            &mut cache,
            &q,
            &k,
            &v,
            &mut result,
            0..cold,
            0,
            &pages,
        )?;
        for r in cold..rows {
            scratch.forward_paged_q6(
                &gpu,
                &mut cache,
                &q,
                &k,
                &v,
                &mut result,
                r..r + 1,
                r,
                &pages,
            )?;
        }
        let actual = gpu.download_prefix(&result, rows * qh * d)?;
        // A pulse produces 32 equal rotated coefficients. Undoing the rotation
        // gives one value at the same index, with midpoint and FP16 scale rounding.
        let norm = 1. / 32_f64.sqrt();
        let decoded = |x: f64| {
            let scale = f16::from_f64(x.abs() * norm).to_f64();
            f16::from_f64(31.5 * x.signum() * scale * norm).to_f64()
        };
        let mut worst = 0_f64;
        for r in 0..rows {
            for h in 0..qh {
                let kh = h / (qh / kvh);
                let (mut mass, mut first, mut second) = (0., 0., 0.);
                for t in 0..=r {
                    let weight = (query_value(r, h) * decoded(key_value(t, kh)) / 16.).exp();
                    mass += weight;
                    first += weight * decoded(value(t, kh));
                    second += weight * decoded(value(t, kh) / 2.);
                }
                for j in 0..d {
                    let target = match j {
                        0 => first / mass,
                        32 => second / mass,
                        _ => 0.,
                    };
                    let actual = f16::from_bits(actual[(r * qh + h) * d + j]).to_f64();
                    ensure!(actual.is_finite(), "non-finite Q6 attention");
                    worst = worst.max((actual - target).abs());
                }
            }
        }
        ensure!(
            worst < 0.004,
            "Q6 causal parity failed: max absolute error {worst}"
        );
        println!("Q6 max absolute error {worst}, {} values", rows * qh * d);
        Ok(())
    }

    fn fixture(len: usize, salt: u32, encoding: Encoding) -> Vec<u16> {
        (0..len)
            .map(|i| {
                let bits = (i as u32).wrapping_mul(0x9e37_79b9) ^ salt;
                let bits = (bits ^ (bits >> 15)).wrapping_mul(0x7feb_352d);
                let value = (f32::from(bits as u8) - 127.5) / 96.;
                match encoding {
                    Encoding::Direct => bf16::from_f32(value).to_bits(),
                    Encoding::Rotated => f16::from_f32(value).to_bits(),
                }
            })
            .collect()
    }

    #[test]
    #[ignore = "requires one admitted CUDA device"]
    fn fixed_paged_decode_matches_single_rows_at_split_edges() -> Result<()> {
        use std::{fs::OpenOptions, io::Write};

        let run = || -> Result<_> {
            let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
            ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
            let gpu = Gpu::open_ampweave(&uuid)?;
            let capacity = 65_536 + PAGE;
            let pages = PageTable::new(
                &gpu,
                &(0..(capacity / PAGE) as u32).rev().collect::<Vec<_>>(),
                capacity,
            )?;
            let mut rows = 0;
            let mut matched = 0;
            let mut legacy_differences = 0;
            for (d, qh, kvh) in [(128, 16, 4), (256, 16, 4), (256, 24, 4)] {
                let words = |n, salt| gpu.upload(&fixture(n, salt, Encoding::Direct));
                let prefix_k = words(PAGE * kvh * d, 771)?;
                let prefix_v = words(PAGE * kvh * d, 933)?;
                let q = words(6 * qh * d, 123)?;
                let k = words(6 * kvh * d, 248)?;
                let v = words(6 * kvh * d, 665)?;
                let mut scratch = AttentionScratch::with_head_dim(&gpu, qh, kvh, d, PAGE)?;
                let mut scalar = Q8::with_head_dim(&gpu, kvh, d, capacity)?;
                let mut packed = Q8::with_head_dim(&gpu, kvh, d, capacity)?;
                for base in (0..capacity).step_by(PAGE) {
                    for cache in [&mut scalar, &mut packed] {
                        scratch.append_paged(
                            &gpu,
                            cache,
                            &prefix_k,
                            &prefix_v,
                            0..PAGE,
                            base,
                            &pages,
                        )?;
                    }
                }
                for (base, count) in [(0, 2), (126, 4), (254, 3), (511, 2), (4094, 4), (65_534, 4)]
                {
                    let mut reference = gpu.zeros(6 * qh * d)?;
                    let mut candidate = gpu.zeros(6 * qh * d)?;
                    let mut legacy = gpu.zeros(6 * qh * d)?;
                    for i in 0..count {
                        scratch.forward_paged(
                            &gpu,
                            &mut scalar,
                            &q,
                            &k,
                            &v,
                            &mut reference,
                            2 + i..3 + i,
                            base + i,
                            qh,
                            &pages,
                        )?;
                    }
                    scratch.set_fixed_paged_decode(true);
                    scratch.forward_paged(
                        &gpu,
                        &mut packed,
                        &q,
                        &k,
                        &v,
                        &mut candidate,
                        2..2 + count,
                        base,
                        qh,
                        &pages,
                    )?;
                    scratch.set_fixed_paged_decode(false);
                    scratch.forward_paged(
                        &gpu,
                        &mut packed,
                        &q,
                        &k,
                        &v,
                        &mut legacy,
                        2..2 + count,
                        base,
                        qh,
                        &pages,
                    )?;
                    let expected = gpu.download(&reference)?;
                    let actual = gpu.download(&candidate)?;
                    ensure!(expected == actual && actual.iter().any(|&word| word != 0));
                    rows += count;
                    matched += count * qh * d;
                    legacy_differences += expected
                        .iter()
                        .zip(gpu.download(&legacy)?)
                        .filter(|(a, b)| **a != *b)
                        .count();
                }
            }
            ensure!(legacy_differences > 0);
            Ok(
                serde_json::json!({"passed":true,"rows":rows,"matched_words":matched,
                                  "legacy_different_words":legacy_differences}),
            )
        };
        let result = run().unwrap_or_else(|error| serde_json::json!({
            "passed":false,
            "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
            "native_status":error.chain().find_map(|e| {
                e.to_string().rsplit_once(" returned native status ")?.1.parse::<i32>().ok()
            }),
        }));
        let path = std::env::var_os("AMPWEAVE_Q8_DECODE_REPORT").context("report")?;
        let mut out = OpenOptions::new().write(true).create_new(true).open(path)?;
        serde_json::to_writer_pretty(&mut out, &result)?;
        writeln!(out)?;
        ensure!(
            result["passed"] == true,
            "fixed paged Q8 decode parity failed"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires one admitted CUDA device"]
    fn fixed_qsa_keeps_each_row_exact_across_split_boundaries() -> Result<()> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let mut gpu = Gpu::open_ampweave(&uuid)?;
        let (qh, kvh, d, width, blocks, group) = (24, 2, 256, 16, 512, 4);
        let capacity = PAGE * 9;
        let ids = (0..(capacity / PAGE) as u32).rev().collect::<Vec<_>>();
        let pages = PageTable::new(&gpu, &ids, capacity)?;
        let selected = (0..width)
            .flat_map(|_| (0..blocks as u64).rev().map(|id| u64::from(u32::MAX) - id))
            .collect::<Vec<_>>();
        let winners = gpu.upload(&selected)?;
        let mut scratch = AttentionScratch::with_head_dim(&gpu, qh, kvh, d, capacity)?;
        let mut uneven = 0;
        for encoding in [Encoding::Direct, Encoding::Rotated] {
            let mut cache = Q8::with_encoding(&gpu, kvh, d, capacity, encoding)?;
            let keys = gpu.upload(&fixture(capacity * kvh * d, 453_941, encoding))?;
            let values = gpu.upload(&fixture(capacity * kvh * d, 82_291, encoding))?;
            scratch.append_paged(&gpu, &mut cache, &keys, &values, 0..capacity, 0, &pages)?;
            let queries = gpu.upload(&fixture(width * qh * d, 219_401, encoding))?;
            for base in [0, 63, 127, 511, 2043] {
                let mut slab = gpu.zeros(width * qh * d)?;
                let mut single = gpu.zeros(width * qh * d)?;
                let selection = |base, rows| Selection {
                    winners: winners.slice(..),
                    blocks,
                    group,
                    rows,
                    base,
                    pages: &pages,
                };
                for fixed in [false, true] {
                    gpu.set_stable_fp16_matmul(fixed);
                    scratch.attend_selected(
                        &gpu,
                        &mut cache,
                        &queries,
                        &mut slab,
                        qh,
                        &selection(base, 0..width),
                        None,
                        None,
                    )?;
                    for row in 0..width {
                        scratch.attend_selected(
                            &gpu,
                            &mut cache,
                            &queries,
                            &mut single,
                            qh,
                            &selection(base + row, row..row + 1),
                            None,
                            None,
                        )?;
                    }
                    let a = gpu.download(&slab)?;
                    let b = gpu.download(&single)?;
                    let differences = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                    if fixed {
                        ensure!(
                            differences == 0,
                            "{differences} changed QSA outputs at {base}"
                        );
                    } else {
                        uneven += differences;
                    }
                }
            }
        }
        println!("original reduction changed {uneven} values");
        Ok(())
    }
}
