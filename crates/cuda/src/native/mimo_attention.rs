//! MiMo's 192-wide query/key and compact 128-wide value attention.
mod block;
pub use block::{Block, BlockWorkspace};

use super::{
    Const, Gpu, Ptr,
    inkling_q8::{PageTable, decode_splits},
    status,
};
use ampweave_core::ampweave::PAGE;
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{ops::Range, ptr};

pub const KEY: usize = 192;
pub const VALUE: usize = 128;
const SCALE_GROUP: usize = 32;
const MAX_SPLITS: usize = 256;
const DECODE_ROWS: usize = 4;

#[repr(C)]
struct DeviceCache {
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
    fn ampweave_mimo_pack_q8(
        stream: Ptr,
        key: Const,
        value: Const,
        pending: *const DeviceCache,
        rows: i32,
        heads: i32,
        value_stride: i32,
    ) -> i32;
    fn ampweave_mimo_flash_q8(
        stream: Ptr,
        query: Const,
        cache: *const DeviceCache,
        pending: *const DeviceCache,
        pages: Const,
        output: Ptr,
        scratch: Ptr,
        bytes: usize,
        rows: i32,
        query_heads: i32,
        kv_heads: i32,
        base: i32,
    ) -> i32;
    fn ampweave_mimo_begin_q8(
        stream: Ptr,
        query: Const,
        key: Const,
        value: Const,
        sink: Const,
        cache: *const DeviceCache,
        pending: *const DeviceCache,
        pages: Const,
        output: Ptr,
        partial: Ptr,
        maxima: Ptr,
        denom: Ptr,
        shape: *const Shape,
        value_stride: i32,
    ) -> i32;
    fn ampweave_mimo_commit_q8(
        stream: Ptr,
        cache: *const DeviceCache,
        pending: *const DeviceCache,
        pages: Const,
        rows: i32,
        heads: i32,
        base: i32,
        window: i32,
    ) -> i32;
}

struct Storage {
    key: CudaSlice<i8>,
    value: CudaSlice<i8>,
    key_scale: CudaSlice<u16>,
    value_scale: CudaSlice<u16>,
}

impl Storage {
    fn new(gpu: &Gpu, heads: usize, slots: usize) -> Result<Self> {
        let key = slots
            .checked_mul(heads * KEY)
            .context("MiMo Q8 allocation overflow")?;
        let value = slots
            .checked_mul(heads * VALUE)
            .context("MiMo Q8 allocation overflow")?;
        Ok(Self {
            key: gpu.zeros(key)?,
            value: gpu.zeros(value)?,
            key_scale: gpu.zeros(key / SCALE_GROUP)?,
            value_scale: gpu.zeros(value / SCALE_GROUP)?,
        })
    }

    fn device(&mut self, gpu: &Gpu) -> DeviceCache {
        DeviceCache {
            key: gpu.write(&mut self.key),
            value: gpu.write(&mut self.value),
            key_scale: gpu.write(&mut self.key_scale),
            value_scale: gpu.write(&mut self.value_scale),
        }
    }
}

pub struct Cache {
    storage: Storage,
    heads: usize,
    capacity: usize,
    local: bool,
}

impl Cache {
    pub(crate) fn copy_window_from(&mut self, gpu: &Gpu, source: &Self) -> Result<()> {
        ensure!(
            self.local
                && source.local
                && self.heads == source.heads
                && self.capacity == source.capacity,
            "MiMo local snapshot shape mismatch"
        );
        gpu.copy(&source.storage.key, &mut self.storage.key)?;
        gpu.copy(&source.storage.value, &mut self.storage.value)?;
        gpu.copy(&source.storage.key_scale, &mut self.storage.key_scale)?;
        gpu.copy(&source.storage.value_scale, &mut self.storage.value_scale)
    }

    pub fn paged(gpu: &Gpu, heads: usize, tokens: usize) -> Result<Self> {
        ensure!(
            tokens > 0 && tokens.is_multiple_of(PAGE),
            "unaligned MiMo Q8 pool"
        );
        Self::new(gpu, heads, tokens, false)
    }

    pub fn window(gpu: &Gpu, heads: usize, tokens: usize) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&tokens),
            "invalid MiMo attention window"
        );
        Self::new(gpu, heads, tokens, true)
    }

    fn new(gpu: &Gpu, heads: usize, capacity: usize, local: bool) -> Result<Self> {
        ensure!((1..=64).contains(&heads), "invalid MiMo KV heads");
        Ok(Self {
            storage: Storage::new(gpu, heads, capacity)?,
            heads,
            capacity,
            local,
        })
    }
}

pub struct Attention {
    staging: Storage,
    rows: usize,
    q_heads: usize,
    kv_heads: usize,
    partial: CudaSlice<f32>,
    maxima: CudaSlice<f32>,
    denom: CudaSlice<f32>,
}

pub struct Inputs<'a> {
    /// FP16 query and key already include MiMo's partial rotary positions.
    pub query: &'a CudaSlice<u16>,
    pub key: &'a CudaSlice<u16>,
    pub value: &'a CudaSlice<u16>,
    /// Some EXL3 packs append zeros to every value head.
    pub value_stride: usize,
    /// Optional one learned logit per query head.
    pub sink: Option<&'a CudaSlice<u16>>,
}

pub struct Sequence<'a> {
    pub base: usize,
    pub rows: Range<usize>,
    pub pages: Option<&'a PageTable>,
}

impl Attention {
    pub fn new(gpu: &Gpu, q_heads: usize, kv_heads: usize, rows: usize) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&rows)
                && (1..=128).contains(&q_heads)
                && (1..=64).contains(&kv_heads)
                && q_heads.is_multiple_of(kv_heads),
            "invalid MiMo attention dimensions"
        );
        let splits = MAX_SPLITS * rows.min(DECODE_ROWS) * q_heads;
        Ok(Self {
            staging: Storage::new(gpu, kv_heads, rows)?,
            rows,
            q_heads,
            kv_heads,
            partial: gpu.zeros(splits * VALUE)?,
            maxima: gpu.zeros(splits)?,
            denom: gpu.zeros(splits)?,
        })
    }

    pub fn begin<'a>(
        &'a mut self,
        gpu: &'a Gpu,
        cache: &'a mut Cache,
        input: Inputs<'_>,
        seq: Sequence<'a>,
        output: &mut CudaSlice<u16>,
    ) -> Result<Pending<'a>> {
        self.begin_with_workspace(gpu, cache, input, seq, output, None)
    }

    /// Try segmented tensor-core prefill while the projection workspace is idle.
    pub fn begin_with_workspace<'a>(
        &'a mut self,
        gpu: &'a Gpu,
        cache: &'a mut Cache,
        input: Inputs<'_>,
        seq: Sequence<'a>,
        output: &mut CudaSlice<u16>,
        workspace: Option<&mut CudaSlice<u16>>,
    ) -> Result<Pending<'a>> {
        let rows = seq.rows.len();
        let end = seq
            .base
            .checked_add(rows)
            .context("MiMo sequence position overflow")?;
        let (q, kv) = (self.q_heads, self.kv_heads);
        ensure!(
            rows > 0
                && rows <= self.rows
                && cache.heads == kv
                && end <= 2_097_152
                && matches!(input.value_stride, VALUE | KEY)
                && seq.rows.end <= input.query.len() / (q * KEY)
                && seq.rows.end <= input.key.len() / (kv * KEY)
                && seq.rows.end <= input.value.len() / (kv * input.value_stride)
                && seq.rows.end <= output.len() / (q * VALUE)
                && input.sink.is_none_or(|x| x.len() == q),
            "invalid MiMo attention buffer spans"
        );
        let window = if cache.local { cache.capacity } else { 0 };
        ensure!(
            cache.local == seq.pages.is_none(),
            "MiMo cache and address mode differ"
        );
        if let Some(pages) = seq.pages {
            ensure!(
                pages.capacity == cache.capacity && end.div_ceil(PAGE) <= pages.len(),
                "MiMo page table is too short"
            );
        }
        let length = if window == 0 {
            end
        } else {
            end.min(window + rows - 1)
        };
        let splits = if rows <= DECODE_ROWS {
            decode_splits(gpu, kv, length)
        } else {
            1
        };
        let shape = Shape {
            rows: rows.try_into()?,
            q_heads: q.try_into()?,
            kv_heads: kv.try_into()?,
            base: seq.base.try_into()?,
            window: window.try_into()?,
            relative_extent: 0,
            splits: splits.try_into()?,
            position: ptr::null(),
        };
        let first = seq.rows.start * 2;
        let current = cache.storage.device(gpu);
        let pending = self.staging.device(gpu);
        let query = gpu.read(input.query).wrapping_byte_add(first * q * KEY);
        let key = gpu.read(input.key).wrapping_byte_add(first * kv * KEY);
        let value = gpu
            .read(input.value)
            .wrapping_byte_add(first * kv * input.value_stride);
        let out = gpu.write(output).wrapping_byte_add(first * q * VALUE);
        let pages = seq
            .pages
            .map_or(ptr::null(), |t| gpu.read_view(&t.device_view()));
        let need = rows * q * VALUE * 6
            + (rows * q).next_multiple_of(32) * 8
            + rows * kv * (KEY + VALUE) * 2;
        let flash = workspace.filter(|scratch| {
            window == 0 && rows >= 32 && input.sink.is_none() && scratch.len() * 2 >= need
        });
        let used_flash = flash.is_some();
        if let Some(scratch) = flash {
            status(
                unsafe {
                    ampweave_mimo_pack_q8(
                        gpu.raw(),
                        key,
                        value,
                        &pending,
                        shape.rows,
                        shape.kv_heads,
                        input.value_stride.try_into()?,
                    )
                },
                "pack MiMo prefix Q8",
            )?;
            let bytes = scratch.len() * 2;
            status(
                unsafe {
                    ampweave_mimo_flash_q8(
                        gpu.raw(),
                        query,
                        &current,
                        &pending,
                        pages,
                        out,
                        gpu.write(scratch),
                        bytes,
                        shape.rows,
                        shape.q_heads,
                        shape.kv_heads,
                        shape.base,
                    )
                },
                "segmented MiMo Q8 prefill",
            )?;
        } else {
            status(
                unsafe {
                    ampweave_mimo_begin_q8(
                        gpu.raw(),
                        query,
                        key,
                        value,
                        input.sink.map_or(ptr::null(), |x| gpu.read(x)),
                        &current,
                        &pending,
                        pages,
                        out,
                        gpu.write(&mut self.partial),
                        gpu.write(&mut self.maxima),
                        gpu.write(&mut self.denom),
                        &shape,
                        input.value_stride.try_into()?,
                    )
                },
                "native MiMo Q8 attention",
            )?;
        }
        Ok(Pending {
            gpu,
            cache,
            staging: &mut self.staging,
            shape,
            pages: seq.pages,
            used_flash,
        })
    }
}

/// Staged K/V is visible to the current queries. It enters the persistent
/// cache only on commit, so the verifier can discard unaccepted rows.
pub struct Pending<'a> {
    gpu: &'a Gpu,
    cache: &'a mut Cache,
    staging: &'a mut Storage,
    shape: Shape,
    pages: Option<&'a PageTable>,
    used_flash: bool,
}

impl Pending<'_> {
    pub fn used_flash(&self) -> bool {
        self.used_flash
    }

    pub fn commit(self, rows: usize) -> Result<()> {
        ensure!(
            rows <= self.shape.rows as usize,
            "MiMo commit exceeds staged rows"
        );
        if rows == 0 {
            return Ok(());
        }
        let target = self.cache.storage.device(self.gpu);
        let pending = self.staging.device(self.gpu);
        status(
            unsafe {
                ampweave_mimo_commit_q8(
                    self.gpu.raw(),
                    &target,
                    &pending,
                    self.pages
                        .map_or(ptr::null(), |t| self.gpu.read_view(&t.device_view())),
                    rows.try_into()?,
                    self.shape.kv_heads,
                    self.shape.base,
                    self.shape.window,
                )
            },
            "commit MiMo Q8 cache",
        )
    }
}
