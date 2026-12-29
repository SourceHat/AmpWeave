use super::{SlotSelection, mirror::Receive};
use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::deepseek::{Fp8MlaPages, Rotary};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::collections::BTreeSet;

#[cfg(test)]
mod split_test;

#[repr(C)]
struct Pool {
    data: Const,
    stride: usize,
    rows: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Selection {
    window: Const,
    compressed: Const,
    window_count: i32,
    window_stride: i32,
    compressed_count: i32,
}

unsafe extern "C" {
    fn ampweave_deepseek_pages_write(
        stream: Ptr,
        latent: Const,
        slots: Const,
        positions: Const,
        inv_freq: Const,
        pages: Ptr,
        n: i32,
        rows: i32,
        stride: usize,
    ) -> i32;
    fn ampweave_deepseek_pages_gather(
        stream: Ptr,
        pages: Const,
        slots: Const,
        result: Ptr,
        n: i32,
        rows: i32,
        stride: usize,
    ) -> i32;
    fn ampweave_deepseek_pages_copy(
        stream: Ptr,
        pages: Ptr,
        pairs: Const,
        n: i32,
        rows: i32,
        stride: usize,
    ) -> i32;
    fn ampweave_deepseek_sparse_mla(
        stream: Ptr,
        blas: Ptr,
        window: *const Pool,
        compressed: *const Pool,
        query: Const,
        indices: &Selection,
        sink: Const,
        out: Ptr,
        latents: Ptr,
        scores: Ptr,
        weights: Ptr,
        rows: i32,
        heads: i32,
        keys: i32,
        tile: i32,
        scale: f32,
    ) -> i32;
}

#[derive(Clone, Copy)]
pub struct CacheWrite {
    pub slot: usize,
    /// Original token position; use the first token of a pooled group.
    pub position: usize,
}

#[derive(Clone, Copy)]
pub enum SparseKey {
    Window(usize),
    Compressed(usize),
}

pub(super) struct EncodedWindow<'a> {
    pub slots: &'a CudaSlice<i32>,
    pub width: usize,
    pub stride: usize,
    pub verification: Option<&'a [u32]>,
}

pub struct LatentPages {
    layout: Fp8MlaPages,
    data: CudaSlice<u8>,
    frequency: CudaSlice<f32>,
    context: usize,
}

impl LatentPages {
    fn pool(&self, gpu: &Gpu) -> Pool {
        Pool {
            data: gpu.read(&self.data),
            stride: self.layout.page_bytes(),
            rows: self.layout.rows_per_page() as i32,
        }
    }

    pub fn new(gpu: &Gpu, layout: Fp8MlaPages, rotary: &Rotary, compressed: bool) -> Result<Self> {
        Ok(Self {
            layout,
            data: gpu.zeros(layout.bytes())?,
            frequency: gpu.upload(rotary.inv_freq(compressed))?,
            context: rotary.context(),
        })
    }

    pub fn bytes(&self) -> &CudaSlice<u8> {
        &self.data
    }
    pub fn layout(&self) -> Fp8MlaPages {
        self.layout
    }

    pub(super) fn grow_empty(&mut self, gpu: &Gpu, layout: Fp8MlaPages) -> Result<()> {
        ensure!(
            layout.rows_per_page() == self.layout.rows_per_page()
                && layout.bytes() >= self.layout.bytes(),
            "invalid DeepSeek latent cache growth"
        );
        self.data = gpu.zeros(layout.bytes())?;
        self.layout = layout;
        Ok(())
    }

    pub(super) fn export_rows(
        &self,
        gpu: &Gpu,
        slots: &[usize],
        direct: bool,
    ) -> Result<super::mirror::Rows> {
        super::mirror::Geometry::latent(self.layout).export(gpu, &self.data, slots, direct)
    }

    pub(super) fn import_rows(
        &mut self,
        gpu: &Gpu,
        slots: &[usize],
        rows: &super::mirror::Rows,
        receive: &mut Receive<'_>,
    ) -> Result<()> {
        super::mirror::Geometry::latent(self.layout).import(
            gpu,
            &mut self.data,
            slots,
            rows,
            receive,
        )
    }

    pub(super) fn copy_rows(&mut self, gpu: &Gpu, copies: &[(usize, usize)]) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let mut dsts = BTreeSet::new();
        let mut pairs = Vec::with_capacity(copies.len() * 2);
        for &(src, dst) in copies {
            ensure!(
                src < self.layout.slots() && dst < self.layout.slots() && dsts.insert(dst),
                "invalid DeepSeek FP8 row destination"
            );
            pairs.extend([src as i32, dst as i32]);
        }
        ensure!(
            !copies.iter().any(|(src, _)| dsts.contains(src)),
            "DeepSeek FP8 row copies overlap"
        );
        self.copy_uploaded(gpu, &gpu.upload(&pairs)?)
    }

    pub(super) fn copy_uploaded(&mut self, gpu: &Gpu, pairs: &CudaSlice<i32>) -> Result<()> {
        status(
            unsafe {
                ampweave_deepseek_pages_copy(
                    gpu.raw(),
                    gpu.write(&mut self.data),
                    gpu.read(pairs),
                    (pairs.len() / 2).try_into()?,
                    self.layout.rows_per_page().try_into()?,
                    self.layout.page_bytes(),
                )
            },
            "copy DeepSeek FP8 rows",
        )
    }

    /// Store BF16 latents at scheduler-selected slots without a dense cache copy.
    pub fn insert(
        &mut self,
        gpu: &Gpu,
        latent: &CudaSlice<u16>,
        rows: &[Option<CacheWrite>],
    ) -> Result<()> {
        ensure!(
            rows.len().checked_mul(Fp8MlaPages::HEAD) == Some(latent.len()),
            "invalid DeepSeek latent batch geometry"
        );
        if rows.is_empty() {
            return Ok(());
        }
        let mut occupied = BTreeSet::new();
        let mut slots = Vec::with_capacity(rows.len());
        let mut positions = Vec::with_capacity(rows.len());
        for row in rows {
            if let Some(row) = row {
                ensure!(
                    row.slot < self.layout.slots()
                        && row.position < self.context
                        && occupied.insert(row.slot),
                    "invalid or duplicate DeepSeek cache destination"
                );
                slots.push(row.slot as i32);
                positions.push(row.position as u32);
            } else {
                slots.push(-1);
                positions.push(0);
            }
        }
        let slots = gpu.upload(&slots)?;
        let positions = gpu.upload(&positions)?;
        self.insert_uploaded(gpu, latent, &slots, &positions)
    }

    pub(super) fn insert_uploaded(
        &mut self,
        gpu: &Gpu,
        latent: &CudaSlice<u16>,
        slots: &CudaSlice<i32>,
        positions: &CudaSlice<u32>,
    ) -> Result<()> {
        ensure!(
            slots.len() == positions.len()
                && slots.len().checked_mul(Fp8MlaPages::HEAD) == Some(latent.len()),
            "invalid DeepSeek latent batch geometry"
        );
        status(
            unsafe {
                ampweave_deepseek_pages_write(
                    gpu.raw(),
                    gpu.read(latent),
                    gpu.read(slots),
                    gpu.read(positions),
                    gpu.read(&self.frequency),
                    gpu.write(&mut self.data),
                    slots.len().try_into()?,
                    self.layout.rows_per_page().try_into()?,
                    self.layout.page_bytes(),
                )
            },
            "DeepSeek paged FP8 latent write",
        )
    }

    /// Decode the sparse rows in order, including repeated indices.
    pub fn gather(&self, gpu: &Gpu, slots: &[usize]) -> Result<CudaSlice<u16>> {
        ensure!(
            !slots.is_empty() && slots.iter().all(|&s| s < self.layout.slots()),
            "invalid DeepSeek latent selection"
        );
        let words = slots
            .len()
            .checked_mul(Fp8MlaPages::HEAD)
            .ok_or_else(|| anyhow::anyhow!("DeepSeek selection overflow"))?;
        let slots = gpu.upload(&slots.iter().map(|&s| s as i32).collect::<Vec<_>>())?;
        let mut out = unsafe { gpu.overwritten(words)? };
        status(
            unsafe {
                ampweave_deepseek_pages_gather(
                    gpu.raw(),
                    gpu.read(&self.data),
                    gpu.read(&slots),
                    gpu.write(&mut out),
                    slots.len().try_into()?,
                    self.layout.rows_per_page().try_into()?,
                    self.layout.page_bytes(),
                )
            },
            "DeepSeek paged FP8 latent gather",
        )?;
        Ok(out)
    }

    /// Sparse MLA over the selected window and compressed cache rows.
    /// Query/output are BF16 in row, head, channel order. Queries already
    /// include RoPE; the caller applies inverse RoPE to the output projection.
    pub fn attend(
        &self,
        gpu: &Gpu,
        compressed: Option<&Self>,
        query: &CudaSlice<u16>,
        selection: &[&[SparseKey]],
        sinks: &CudaSlice<f32>,
        scale: f32,
    ) -> Result<CudaSlice<u16>> {
        let rows = selection.len();
        ensure!(rows > 0, "empty DeepSeek sparse attention batch");
        let maximum = selection.iter().map(|x| x.len()).max().unwrap_or_default();
        ensure!(maximum <= 8192, "too many DeepSeek sparse keys per query");
        let keys = maximum.max(1).next_multiple_of(8);
        let mut packed = Vec::with_capacity(rows * keys);
        for list in selection {
            for &key in *list {
                let value = match key {
                    SparseKey::Window(slot) => {
                        ensure!(slot < self.layout.slots(), "invalid DeepSeek window slot");
                        slot as i32
                    }
                    SparseKey::Compressed(slot) => {
                        ensure!(
                            compressed.is_some_and(|c| slot < c.layout.slots()),
                            "invalid DeepSeek compressed slot"
                        );
                        -1 - slot as i32
                    }
                };
                packed.push(value);
            }
            packed.resize(packed.len() + keys - list.len(), i32::MIN);
        }
        let indices = gpu.upload(&packed)?;
        self.attend_encoded(gpu, compressed, query, &indices, keys, sinks, scale, None)
    }

    /// Keep sparse indexer results device-resident as they enter MLA.
    #[expect(clippy::too_many_arguments)]
    pub fn attend_indexed(
        &self,
        gpu: &Gpu,
        compressed: &Self,
        query: &CudaSlice<u16>,
        window: &[&[usize]],
        selected: &SlotSelection<'_>,
        sinks: &CudaSlice<f32>,
        scale: f32,
    ) -> Result<CudaSlice<u16>> {
        let rows = selected.rows();
        ensure!(
            window.len() == rows,
            "DeepSeek selected rows do not match the window batch"
        );
        let window_width = window.iter().map(|w| w.len()).max().unwrap_or_default();
        ensure!(window_width <= 8192, "too many DeepSeek window keys");
        let window = if window_width == 0 {
            None
        } else {
            let mut values = Vec::with_capacity(rows * window_width);
            for list in window {
                for &slot in *list {
                    ensure!(slot < self.layout.slots(), "invalid DeepSeek window slot");
                    values.push(slot as i32);
                }
                values.resize(values.len() + window_width - list.len(), -1);
            }
            Some(gpu.upload(&values)?)
        };
        self.attend_indexed_uploaded(
            gpu,
            compressed,
            query,
            window.as_ref().map(|slots| EncodedWindow {
                slots,
                width: window_width,
                stride: window_width,
                verification: None,
            }),
            selected,
            sinks,
            scale,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn attend_indexed_uploaded(
        &self,
        gpu: &Gpu,
        compressed: &Self,
        query: &CudaSlice<u16>,
        window: Option<EncodedWindow<'_>>,
        selected: &SlotSelection<'_>,
        sinks: &CudaSlice<f32>,
        scale: f32,
    ) -> Result<CudaSlice<u16>> {
        let rows = selected.rows();
        ensure!(
            compressed.layout.slots() == selected.layout().slots()
                && compressed.layout.rows_per_page() == selected.layout().rows_per_page(),
            "DeepSeek selected rows do not match the compressed attention pages"
        );
        let verification = window.as_ref().and_then(|w| w.verification);
        let (window_slots, window_width, window_stride) = if let Some(w) = window {
            ensure!(
                w.width <= w.stride && rows.checked_mul(w.stride) == Some(w.slots.len()),
                "DeepSeek selected rows do not match the window batch"
            );
            (gpu.read(w.slots), w.width, w.stride)
        } else {
            (std::ptr::null(), 0, 0)
        };
        let keys = window_width
            .checked_add(selected.top())
            .filter(|&x| x <= 8192)
            .ok_or_else(|| anyhow::anyhow!("too many DeepSeek sparse keys"))?
            .next_multiple_of(8);
        let selection = Selection {
            window: window_slots,
            compressed: gpu.read(selected.slots()),
            window_count: window_width.try_into()?,
            window_stride: window_stride.try_into()?,
            compressed_count: selected.top().try_into()?,
        };
        self.attend_selection(
            gpu,
            Some(compressed),
            query,
            &selection,
            (rows, keys),
            sinks,
            scale,
            verification,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_encoded(
        &self,
        gpu: &Gpu,
        compressed: Option<&Self>,
        query: &CudaSlice<u16>,
        indices: &CudaSlice<i32>,
        keys: usize,
        sinks: &CudaSlice<f32>,
        scale: f32,
        verification: Option<&[u32]>,
    ) -> Result<CudaSlice<u16>> {
        ensure!(
            keys > 0 && indices.len().is_multiple_of(keys),
            "invalid DeepSeek packed selection span"
        );
        let selection = Selection {
            window: gpu.read(indices),
            compressed: std::ptr::null(),
            window_count: keys.try_into()?,
            window_stride: keys.try_into()?,
            compressed_count: 0,
        };
        self.attend_selection(
            gpu,
            compressed,
            query,
            &selection,
            (indices.len() / keys, keys),
            sinks,
            scale,
            verification,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_selection(
        &self,
        gpu: &Gpu,
        compressed: Option<&Self>,
        query: &CudaSlice<u16>,
        indices: &Selection,
        (rows, keys): (usize, usize),
        sinks: &CudaSlice<f32>,
        scale: f32,
        verification: Option<&[u32]>,
    ) -> Result<CudaSlice<u16>> {
        let heads = sinks.len();
        let width = Fp8MlaPages::HEAD;
        ensure!(
            rows > 0
                && (1..=128).contains(&heads)
                && rows.checked_mul(heads * width) == Some(query.len())
                && scale.is_finite()
                && scale > 0.,
            "invalid DeepSeek sparse attention query"
        );
        ensure!(
            verification.is_none_or(|positions| positions.len() == rows),
            "invalid verification positions"
        );
        // With a full 128-token tail and 512 indexed keys, every row has the
        // same offsets and SM80 uses the single-query accumulation order.
        let verification = verification.filter(|positions| {
            !(heads == 64
                && rows <= 8
                && indices.window_count == 128
                && indices.compressed_count == 512
                && positions.iter().all(|&pos| pos >= 127))
        });
        let query_workspace = keys * (width * 2 + heads * 6);
        let tile = if verification.is_some() {
            1
        } else {
            ((32 << 20) / query_workspace).clamp(1, 32).min(rows)
        };
        let mut latent: CudaSlice<u16> = unsafe { gpu.overwritten(tile * keys * width)? };
        let mut scores: CudaSlice<f32> = unsafe { gpu.overwritten(tile * keys * heads)? };
        let mut weights: CudaSlice<u16> = unsafe { gpu.overwritten(tile * keys * heads)? };
        let mut out = unsafe { gpu.overwritten(query.len())? };
        let empty = Pool {
            data: std::ptr::null(),
            stride: 0,
            rows: 0,
        };
        let compressed = compressed.map_or(empty, |cache| cache.pool(gpu));
        // A one-query cuBLAS call can round differently from strided batches.
        // Short windows must also place the compressed keys immediately after
        // the visible tail, just as a single target step does.
        let mut launch =
            |indices: &Selection, start: usize, count: usize, keys: usize| -> Result<()> {
                let offset = start * heads * width * size_of::<u16>();
                status(
                    unsafe {
                        ampweave_deepseek_sparse_mla(
                            gpu.raw(),
                            gpu.blas,
                            &self.pool(gpu),
                            &compressed,
                            gpu.read(query).wrapping_byte_add(offset),
                            indices,
                            gpu.read(sinks),
                            gpu.write(&mut out).wrapping_byte_add(offset),
                            gpu.write(&mut latent),
                            gpu.write(&mut scores),
                            gpu.write(&mut weights),
                            count.try_into()?,
                            heads.try_into()?,
                            keys.try_into()?,
                            tile.try_into()?,
                            scale,
                        )
                    },
                    "DeepSeek paged sparse attention",
                )
            };
        if let Some(positions) = verification {
            for (i, &pos) in positions.iter().enumerate() {
                let mut row = *indices;
                let visible = (pos as usize + 1).min(row.window_count as usize);
                let cols = (visible + row.compressed_count as usize).next_multiple_of(8);
                ensure!(cols > 0 && cols <= keys, "invalid verification window");
                row.window = row
                    .window
                    .wrapping_byte_add(i * row.window_stride as usize * size_of::<i32>());
                if row.compressed.is_null() {
                    row.window_count = cols.try_into()?;
                    row.window_stride = row.window_count;
                } else {
                    row.window_count = visible.try_into()?;
                    row.compressed = row
                        .compressed
                        .wrapping_byte_add(i * row.compressed_count as usize * size_of::<i32>());
                }
                launch(&row, i, 1, cols)?;
            }
        } else {
            launch(indices, 0, rows, keys)?;
        }
        Ok(out)
    }
}
