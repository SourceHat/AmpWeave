use crate::check_released;
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{
    CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, ValidAsZeroBits,
    result, sys,
};
use std::{collections::HashSet, ffi::c_void, marker::PhantomData, rc::Rc, sync::Arc};

type Ptr = *mut c_void;
type Const = *const c_void;

#[repr(C)]
struct Paged {
    q: Const,
    k: Const,
    v: Const,
    o: Ptr,
    q_indptr: *mut i32,
    page_indptr: *mut i32,
    pages: *mut i32,
    tails: *mut i32,
    request_indices: *mut i32,
    qo_tile_indices: *mut i32,
    kv_tile_indices: *mut i32,
    o_indptr: *mut i32,
    kv_chunk_size: *mut i32,
    sequences: i32,
    tiles: i32,
    query_heads: i32,
    kv_heads: i32,
    page_size: i32,
    fp16: i32,
}

unsafe extern "C" {
    fn meshify_marlin_repack(stream: Ptr, w: *const u32, out: *mut u32, k: i32, n: i32) -> i32;
    fn meshify_marlin_bf16(
        stream: Ptr,
        a: Const,
        w: Const,
        s: Const,
        z: Const,
        o: Ptr,
        reduce: Ptr,
        locks: *mut i32,
        m: i32,
        k: i32,
        n: i32,
        sms: i32,
        shared: i32,
    ) -> i32;
    fn meshify_paged_attention(stream: Ptr, p: *const Paged) -> i32;
    fn meshify_paged_exl3_wide_prefill(stream: Ptr, p: *const Paged) -> i32;
    fn meshify_exl3_reconstruct(
        stream: Ptr,
        packed: *const u16,
        su: *const u16,
        sv: *const u16,
        w: *mut u16,
        k: i32,
        n: i32,
        bits: i32,
        codebook: i32,
    ) -> i32;
    fn meshify_exl3_rotated_prefix(
        stream: Ptr,
        packed: *const u16,
        w: *mut u16,
        k: i32,
        n: i32,
        codebook: i32,
    ) -> i32;
    fn meshify_exl3_gemv_blocks_per_sm(blocks: *mut i32) -> i32;
    fn meshify_exl3_gemv(
        stream: Ptr,
        x: *const u16,
        packed: *const u16,
        su: *const u16,
        sv: *const u16,
        out: *mut u16,
        rotated: *mut u16,
        k: i32,
        n: i32,
        max_blocks: i32,
    ) -> i32;
    fn meshify_exl3_mlp_dot(
        stream: Ptr,
        x: *const u16,
        packed: *const u16,
        su: *const u16,
        sv: *const u16,
        out: *mut u16,
        partial: *mut f32,
        k: i32,
        n: i32,
    ) -> i32;
    fn meshify_exl3_mlp_rows(
        stream: Ptr,
        x: *const u16,
        packed: *const u16,
        su: *const u16,
        sv: *const u16,
        out: *mut u16,
        partial: *mut f32,
        m: i32,
        k: i32,
        n: i32,
    ) -> i32;
    fn meshify_exl3_resident_mlp(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        partial: Ptr,
        m: i32,
        k: i32,
        n: i32,
    ) -> i32;
    fn meshify_blas_create(stream: Ptr, out: *mut Ptr) -> i32;
    fn meshify_blas_destroy(blas: Ptr) -> i32;
    fn meshify_blas_full_reduce(blas: Ptr, enabled: i32) -> i32;
    fn meshify_gemm(
        blas: Ptr,
        a: Const,
        w: Const,
        o: Ptr,
        m: i32,
        k: i32,
        n: i32,
        fp16: i32,
        transpose_weight: i32,
        float_output: i32,
    ) -> i32;
    fn meshify_awq_dequant(
        stream: Ptr,
        w: *const u32,
        z: *const u32,
        s: *const u16,
        out: *mut u16,
        k: i32,
        n: i32,
        fp16_scale: i32,
    ) -> i32;
    fn meshify_gather(
        stream: Ptr,
        ids: *const i32,
        x: *const u16,
        o: *mut u16,
        rows: i32,
        width: i32,
    ) -> i32;
    fn meshify_append(
        stream: Ptr,
        x: *const u16,
        pages: *mut u16,
        ids: *const i32,
        rows: i32,
        width: i32,
    ) -> i32;
    fn meshify_norm(
        stream: Ptr,
        x: *const u16,
        weight: *const u16,
        out: *mut u16,
        rows: i32,
        width: i32,
        eps: f32,
        fp16: i32,
    ) -> i32;
    fn meshify_qk_norm_rope(
        stream: Ptr,
        x: *mut u16,
        weight: *const u16,
        pos: *const i32,
        rows: i32,
        heads: i32,
        eps: f32,
        theta: f32,
        fp16: i32,
    ) -> i32;
    fn meshify_elementwise(
        stream: Ptr,
        a: *mut u16,
        b: *const u16,
        n: usize,
        silu: i32,
        fp16: i32,
    ) -> i32;
    fn meshify_greedy(
        stream: Ptr,
        logits: *const f32,
        scores: *mut f32,
        indices: *mut i32,
        winners: *mut i32,
        rows: i32,
        vocab: i32,
    ) -> i32;
}

fn status(result: i32, name: &str) -> Result<()> {
    ensure!(result == 0, "{name} returned native status {result}");
    Ok(())
}

fn uuid_text(uuid: sys::CUuuid) -> String {
    let mut s = String::from("GPU-");
    for (i, byte) in uuid.bytes.into_iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            s.push('-');
        }
        use std::fmt::Write;
        write!(&mut s, "{:02x}", byte as u8).unwrap();
    }
    s
}

// Keep one context, stream and cuBLAS handle on their creating thread.
pub struct Gpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: Ptr,
    pub sm_count: usize,
    shared_mem_per_block: i32,
    _thread: PhantomData<Rc<()>>,
}

impl Gpu {
    pub fn open_released(uuid: &str) -> Result<Self> {
        check_released(uuid)?;
        let mut ordinal = None;
        for i in 0..CudaContext::device_count()? {
            let dev = result::device::get(i)?;
            if uuid_text(result::device::get_uuid(dev)?) == uuid {
                ordinal = Some(i as usize);
                break;
            }
        }
        let ctx = CudaContext::new(ordinal.context("GPU UUID is not visible to CUDA")?)?;
        ensure!(uuid_text(ctx.uuid()?) == uuid, "CUDA UUID mismatch");
        let sm_count = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?
            .try_into()?;
        let shared_mem_per_block = ctx.attribute(
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )?;
        // All transfers, kernels and frees use the one private stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let mut blas = std::ptr::null_mut();
        status(
            unsafe { meshify_blas_create(stream.cu_stream().cast(), &mut blas) },
            "create cuBLAS",
        )?;
        Ok(Self {
            ctx,
            stream,
            blas,
            sm_count,
            shared_mem_per_block,
            _thread: PhantomData,
        })
    }

    fn raw(&self) -> Ptr {
        self.stream.cu_stream().cast()
    }

    fn read<T>(&self, slice: &CudaSlice<T>) -> Const {
        slice.device_ptr(&self.stream).0 as Const
    }

    fn write<T>(&self, slice: &mut CudaSlice<T>) -> Ptr {
        slice.device_ptr_mut(&self.stream).0 as Ptr
    }

    pub fn memory(&self) -> Result<(usize, usize)> {
        Ok(self.ctx.mem_get_info()?)
    }

    pub(crate) fn compute_capability(&self) -> Result<(i32, i32)> {
        Ok((
            self.ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            self.ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ))
    }

    pub(crate) fn supports_exl3_mlp_residency(&self) -> Result<bool> {
        Ok(self.sm_count == 74 && self.compute_capability()? == (8, 0))
    }

    pub fn synchronize(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }

    pub(crate) fn elapsed_ms(&self, run: impl FnOnce() -> Result<()>) -> Result<f64> {
        let flags = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
        let start = self.stream.record_event(flags)?;
        run()?;
        let end = self.stream.record_event(flags)?;
        end.synchronize()?;
        Ok(f64::from(start.elapsed_ms(&end)?))
    }

    pub(crate) fn copy<T: DeviceRepr>(
        &self,
        src: &CudaSlice<T>,
        dst: &mut CudaSlice<T>,
    ) -> Result<()> {
        ensure!(
            dst.len() >= src.len(),
            "device copy destination is too short"
        );
        Ok(self.stream.memcpy_dtod(src, dst)?)
    }

    pub fn upload<T: DeviceRepr>(&self, values: &[T]) -> Result<CudaSlice<T>> {
        Ok(self.stream.clone_htod(values)?)
    }

    pub fn download<T: DeviceRepr>(&self, slice: &CudaSlice<T>) -> Result<Vec<T>> {
        Ok(self.stream.clone_dtoh(slice)?)
    }

    pub(crate) fn download_prefix<T: DeviceRepr>(
        &self,
        slice: &CudaSlice<T>,
        count: usize,
    ) -> Result<Vec<T>> {
        ensure!(count <= slice.len(), "download prefix exceeds CUDA buffer");
        Ok(self.stream.clone_dtoh(&slice.slice(..count))?)
    }

    pub(crate) fn argmax(
        &self,
        logits: &CudaSlice<f32>,
        scores: &mut CudaSlice<f32>,
        indices: &mut CudaSlice<i32>,
        winners: &mut CudaSlice<i32>,
        (rows, vocab): (usize, usize),
    ) -> Result<Vec<u32>> {
        ensure!(
            (1..=4).contains(&rows)
                && (2..=262144).contains(&vocab)
                && logits.len() >= rows * vocab
                && scores.len() >= rows * 32
                && indices.len() >= rows * 32
                && winners.len() >= rows,
            "invalid argmax buffers"
        );
        status(
            unsafe {
                meshify_greedy(
                    self.raw(),
                    self.read(logits).cast(),
                    self.write(scores).cast(),
                    self.write(indices).cast(),
                    self.write(winners).cast(),
                    rows.try_into()?,
                    vocab.try_into()?,
                )
            },
            "device greedy argmax",
        )?;
        self.download_prefix(winners, rows)?
            .into_iter()
            .map(|id| {
                ensure!(id >= 0 && (id as usize) < vocab, "non-finite device logits");
                Ok(id as u32)
            })
            .collect()
    }

    pub fn zeros<T: DeviceRepr + ValidAsZeroBits>(&self, len: usize) -> Result<CudaSlice<T>> {
        ensure!(
            len > 0 && len <= usize::MAX / std::mem::size_of::<T>(),
            "CUDA buffer size overflow"
        );
        Ok(self.stream.alloc_zeros(len)?)
    }

    pub(crate) fn gather(
        &self,
        ids: &[i32],
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        width: usize,
    ) -> Result<()> {
        ensure!(
            width > 0
                && !ids.is_empty()
                && out.len() >= ids.len() * width
                && ids
                    .iter()
                    .all(|&i| i >= 0 && (i as usize) < x.len() / width),
            "invalid gather indices"
        );
        let rows = self.upload(ids)?;
        status(
            unsafe {
                meshify_gather(
                    self.raw(),
                    self.read(&rows).cast(),
                    self.read(x).cast(),
                    self.write(out).cast(),
                    ids.len().try_into()?,
                    width.try_into()?,
                )
            },
            "gather",
        )
    }

    pub(crate) fn append(
        &self,
        p: &PagePlan,
        g: &GpuPagePlan,
        x: &CudaSlice<u16>,
        kv: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let width = p.dims.kv_heads * 128;
        ensure!(
            std::ptr::eq(p, g.owner)
                && x.len() >= p.rows * width
                && kv.len() >= p.dims.page_capacity * p.dims.page_size * width,
            "invalid append buffers"
        );
        status(
            unsafe {
                meshify_append(
                    self.raw(),
                    self.read(x).cast(),
                    self.write(kv).cast(),
                    self.read(&g.write_rows).cast(),
                    p.rows.try_into()?,
                    width.try_into()?,
                )
            },
            "append KV",
        )
    }

    pub(crate) fn norm(
        &self,
        x: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        rows: usize,
        eps: f32,
        fp16: bool,
    ) -> Result<()> {
        let width = w.len();
        ensure!(
            rows > 0 && width > 0 && x.len() >= rows * width && out.len() >= rows * width,
            "invalid RMSNorm buffers"
        );
        status(
            unsafe {
                meshify_norm(
                    self.raw(),
                    self.read(x).cast(),
                    self.read(w).cast(),
                    self.write(out).cast(),
                    rows.try_into()?,
                    width.try_into()?,
                    eps,
                    fp16 as i32,
                )
            },
            "RMSNorm",
        )
    }

    pub(crate) fn head_norm_rope(
        &self,
        x: &mut CudaSlice<u16>,
        w: &CudaSlice<u16>,
        pos: &CudaSlice<i32>,
        (heads, eps, theta, fp16): (usize, f32, f32, bool),
    ) -> Result<()> {
        ensure!(
            heads > 0 && !pos.is_empty() && w.len() == 128 && x.len() >= pos.len() * heads * 128,
            "invalid Q/K norm buffers"
        );
        status(
            unsafe {
                meshify_qk_norm_rope(
                    self.raw(),
                    self.write(x).cast(),
                    self.read(w).cast(),
                    self.read(pos).cast(),
                    pos.len().try_into()?,
                    heads.try_into()?,
                    eps,
                    theta,
                    fp16 as i32,
                )
            },
            "Q/K RMSNorm and RoPE",
        )
    }

    pub(crate) fn elementwise(
        &self,
        a: &mut CudaSlice<u16>,
        b: &CudaSlice<u16>,
        n: usize,
        silu: bool,
        fp16: bool,
    ) -> Result<()> {
        ensure!(
            n > 0 && a.len() >= n && b.len() >= n,
            "invalid elementwise buffers"
        );
        status(
            unsafe {
                meshify_elementwise(
                    self.raw(),
                    self.write(a).cast(),
                    self.read(b).cast(),
                    n,
                    silu as i32,
                    fp16 as i32,
                )
            },
            "residual or gated MLP",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm<T: DeviceRepr>(
        &self,
        a: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        out: &mut CudaSlice<T>,
        (m, k, n): (usize, usize, usize),
        fp16: bool,
        transpose: bool,
    ) -> Result<()> {
        ensure!(
            matches!(std::mem::size_of::<T>(), 2 | 4),
            "invalid GEMM output dtype"
        );
        spans((m, k, n), a.len(), w.len(), out.len())?;
        status(
            unsafe {
                meshify_gemm(
                    self.blas,
                    self.read(a),
                    self.read(w),
                    self.write(out),
                    m.try_into()?,
                    k.try_into()?,
                    n.try_into()?,
                    fp16 as i32,
                    transpose as i32,
                    (std::mem::size_of::<T>() == 4) as i32,
                )
            },
            "cuBLAS GEMM",
        )
    }

    pub fn full_precision_reduction(&self, enabled: bool) -> Result<()> {
        status(
            unsafe { meshify_blas_full_reduce(self.blas, enabled as i32) },
            "cuBLAS math mode",
        )
    }

    pub fn dequant_awq(
        &self,
        w: &CudaSlice<u32>,
        z: &CudaSlice<u32>,
        s: &CudaSlice<u16>,
        dense: &mut CudaSlice<u16>,
        (k, n): (usize, usize),
        fp16_scale: bool,
    ) -> Result<()> {
        check_awq(k, n, w.len(), z.len(), s.len())?;
        ensure!(dense.len() >= k * n, "AWQ scratch is too short");
        status(
            unsafe {
                meshify_awq_dequant(
                    self.raw(),
                    self.read(w).cast(),
                    self.read(z).cast(),
                    self.read(s).cast(),
                    self.write(dense).cast(),
                    k.try_into()?,
                    n.try_into()?,
                    fp16_scale as i32,
                )
            },
            "AWQ eager dequantization",
        )
    }

    pub fn marlin_repack(&self, w: &CudaSlice<u32>, k: usize, n: usize) -> Result<CudaSlice<u32>> {
        ensure!(
            k > 0
                && n > 0
                && k.is_multiple_of(128)
                && n.is_multiple_of(64)
                && w.len().checked_mul(8) == k.checked_mul(n),
            "invalid Marlin repack layout"
        );
        let mut out = self.zeros(w.len())?;
        status(
            unsafe {
                meshify_marlin_repack(
                    self.raw(),
                    self.read(w).cast(),
                    self.write(&mut out).cast(),
                    k.try_into()?,
                    n.try_into()?,
                )
            },
            "Marlin AWQ repack",
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn marlin<T: DeviceRepr>(
        &self,
        a: &CudaSlice<u16>,
        w: &CudaSlice<u32>,
        z: &CudaSlice<u32>,
        s: &CudaSlice<u16>,
        out: &mut CudaSlice<T>,
        reduce: &mut CudaSlice<f32>,
        locks: &mut CudaSlice<i32>,
        (m, k, n): (usize, usize, usize),
    ) -> Result<()> {
        check_awq(k, n, w.len(), z.len(), s.len())?;
        let w_elements = w.len().checked_mul(8).context("packed size overflow")?;
        spans((m, k, n), a.len(), w_elements, out.len())?;
        ensure!(
            m <= 1028
                && std::mem::size_of::<T>() == 2
                && locks.len() >= self.sm_count
                && reduce.len() >= self.sm_count * m.clamp(16, 64).div_ceil(16) * 16 * 256,
            "Marlin requires BF16 output, checked rows, and per-SM workspace"
        );
        status(
            unsafe {
                meshify_marlin_bf16(
                    self.raw(),
                    self.read(a),
                    self.read(w),
                    self.read(s),
                    self.read(z),
                    self.write(out),
                    self.write(reduce),
                    self.write(locks).cast(),
                    m.try_into()?,
                    k.try_into()?,
                    n.try_into()?,
                    self.sm_count.try_into()?,
                    self.shared_mem_per_block,
                )
            },
            "Marlin BF16 projection",
        )
    }

    pub fn exl3_reconstruct(
        &self,
        packed: &CudaSlice<u16>,
        su: &CudaSlice<u16>,
        sv: &CudaSlice<u16>,
        dense: &mut CudaSlice<u16>,
        (k, n, bits): (usize, usize, usize),
    ) -> Result<()> {
        check_exl3(k, n, bits, packed.len())?;
        ensure!(
            su.len() == k && sv.len() == n && dense.len() >= k * n,
            "EXL3 scratch or scale shape mismatch"
        );
        status(
            unsafe {
                meshify_exl3_reconstruct(
                    self.raw(),
                    self.read(packed).cast(),
                    self.read(su).cast(),
                    self.read(sv).cast(),
                    self.write(dense).cast(),
                    k.try_into()?,
                    n.try_into()?,
                    bits.try_into()?,
                    0,
                )
            },
            "EXL3 original-basis reconstruction",
        )
    }

    pub(crate) fn exl3_gemv_grid_limit(&self) -> Result<i32> {
        use sys::CUdevice_attribute::*;
        let major = self
            .ctx
            .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = self
            .ctx
            .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        ensure!(
            (major, minor) == (8, 0)
                && self.ctx.attribute(CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH)? == 1,
            "EXL3 attention GEMV requires an SM80 GPU with cooperative launch support"
        );
        let mut blocks = 0;
        status(
            unsafe { meshify_exl3_gemv_blocks_per_sm(&mut blocks) },
            "EXL3 cooperative GEMV occupancy",
        )?;
        ensure!(blocks > 0, "EXL3 cooperative GEMV has no resident blocks");
        let sms = i32::try_from(self.sm_count)?;
        blocks.checked_mul(sms).context("EXL3 grid limit overflow")
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exl3_gemv(
        &self,
        x: &CudaSlice<u16>,
        packed: &CudaSlice<u16>,
        su: &CudaSlice<u16>,
        sv: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        rotated: &mut CudaSlice<u16>,
        (k, n): (usize, usize),
        max_blocks: i32,
    ) -> Result<()> {
        check_exl3(k, n, 4, packed.len())?;
        ensure!(
            x.len() >= k
                && su.len() == k
                && sv.len() == n
                && out.len() >= n
                && rotated.len() >= k
                && max_blocks > 0,
            "EXL3 GEMV buffer shape mismatch"
        );
        status(
            unsafe {
                meshify_exl3_gemv(
                    self.raw(),
                    self.read(x).cast(),
                    self.read(packed).cast(),
                    self.read(su).cast(),
                    self.read(sv).cast(),
                    self.write(out).cast(),
                    self.write(rotated).cast(),
                    k.try_into()?,
                    n.try_into()?,
                    max_blocks,
                )
            },
            "EXL3 attention GEMV",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exl3_mlp_dot(
        &self,
        x: &CudaSlice<u16>,
        packed: &CudaSlice<u16>,
        su: &CudaSlice<u16>,
        sv: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        partial: &mut CudaSlice<f32>,
        (k, n): (usize, usize),
    ) -> Result<()> {
        check_exl3(k, n, 4, packed.len())?;
        ensure!(
            x.len() >= k
                && su.len() == k
                && sv.len() == n
                && out.len() >= n
                && partial.len() >= (k / 128) * n,
            "EXL3 MLP dot buffer shape mismatch"
        );
        status(
            unsafe {
                meshify_exl3_mlp_dot(
                    self.raw(),
                    self.read(x).cast(),
                    self.read(packed).cast(),
                    self.read(su).cast(),
                    self.read(sv).cast(),
                    self.write(out).cast(),
                    self.write(partial).cast(),
                    k.try_into()?,
                    n.try_into()?,
                )
            },
            "EXL3 original-basis MLP dot",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exl3_mlp_rows(
        &self,
        x: &CudaSlice<u16>,
        packed: &CudaSlice<u16>,
        su: &CudaSlice<u16>,
        sv: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        partial: &mut CudaSlice<f32>,
        (m, k, n): (usize, usize, usize),
    ) -> Result<()> {
        check_exl3(k, n, 4, packed.len())?;
        ensure!(
            (2..=4).contains(&m)
                && x.len() >= m * k
                && su.len() == k
                && sv.len() == n
                && out.len() >= m * n
                && partial.len() >= m * (k / 128) * n,
            "EXL3 concurrent dot buffer shape mismatch"
        );
        status(
            unsafe {
                meshify_exl3_mlp_rows(
                    self.raw(),
                    self.read(x).cast(),
                    self.read(packed).cast(),
                    self.read(su).cast(),
                    self.read(sv).cast(),
                    self.write(out).cast(),
                    self.write(partial).cast(),
                    m.try_into()?,
                    k.try_into()?,
                    n.try_into()?,
                )
            },
            "EXL3 concurrent MLP dot",
        )
    }

    pub(crate) fn exl3_resident_mlp(
        &self,
        x: &CudaSlice<u16>,
        weights: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        partial: &mut CudaSlice<f32>,
        (m, k, n): (usize, usize, usize),
    ) -> Result<()> {
        spans((m, k, n), x.len(), weights.len(), out.len())?;
        ensure!(
            (1..=4).contains(&m)
                && k.is_multiple_of(128)
                && n.is_multiple_of(128)
                && partial.len() >= m * (k / 128) * n,
            "invalid EXL3 resident MLP buffers"
        );
        status(
            unsafe {
                meshify_exl3_resident_mlp(
                    self.raw(),
                    self.read(x),
                    self.read(weights),
                    self.write(out),
                    self.write(partial),
                    m.try_into()?,
                    k.try_into()?,
                    n.try_into()?,
                )
            },
            "EXL3 resident MLP dot",
        )
    }

    pub fn exl3_rotated_prefix(
        &self,
        packed: &CudaSlice<u16>,
        k: usize,
        n: usize,
    ) -> Result<Vec<u16>> {
        check_exl3(k, n, 4, packed.len())?;
        let mut rotated = self.zeros(k * 128)?;
        status(
            unsafe {
                meshify_exl3_rotated_prefix(
                    self.raw(),
                    self.read(packed).cast(),
                    self.write(&mut rotated).cast(),
                    k.try_into()?,
                    n.try_into()?,
                    0,
                )
            },
            "EXL3 rotated-basis reference",
        )?;
        self.download(&rotated)
    }

    pub fn paged_attention(
        &self,
        gpu: &GpuPagePlan,
        q: &CudaSlice<u16>,
        k: &CudaSlice<u16>,
        v: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        fp16: bool,
    ) -> Result<()> {
        let plan = gpu.owner;
        let plan_dims = &plan.dims;
        let q_len = plan.rows * plan_dims.q_heads * 128;
        let kv_len = plan_dims.page_capacity * plan_dims.page_size * plan_dims.kv_heads * 128;
        ensure!(
            q.len() >= q_len && out.len() >= q_len && k.len() >= kv_len && v.len() >= kv_len,
            "attention buffers do not match checked page plan"
        );
        let param = Paged {
            q: self.read(q),
            k: self.read(k),
            v: self.read(v),
            o: self.write(out),
            q_indptr: self.read(&gpu.q_indptr).cast_mut().cast(),
            page_indptr: self.read(&gpu.page_indptr).cast_mut().cast(),
            pages: self.read(&gpu.pages).cast_mut().cast(),
            tails: self.read(&gpu.tails).cast_mut().cast(),
            request_indices: self.read(&gpu.request_indices).cast_mut().cast(),
            qo_tile_indices: self.read(&gpu.qo_tile_indices).cast_mut().cast(),
            kv_tile_indices: self.read(&gpu.kv_tile_indices).cast_mut().cast(),
            o_indptr: self.read(&gpu.q_indptr).cast_mut().cast(),
            kv_chunk_size: self.read(&gpu.kv_chunk_size).cast_mut().cast(),
            sequences: plan.tails.len().try_into()?,
            tiles: plan.tile_seq.len().try_into()?,
            query_heads: plan_dims.q_heads.try_into()?,
            kv_heads: plan_dims.kv_heads.try_into()?,
            page_size: plan_dims.page_size.try_into()?,
            fp16: fp16 as i32,
        };
        let launch = if plan.uses_wide_prefill() {
            meshify_paged_exl3_wide_prefill
        } else {
            meshify_paged_attention
        };
        status(
            unsafe { launch(self.raw(), &param) },
            "FlashInfer paged causal attention",
        )
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let _ = self.stream.synchronize();
        unsafe {
            meshify_blas_destroy(self.blas);
        }
    }
}

fn spans((m, k, n): (usize, usize, usize), a: usize, w: usize, o: usize) -> Result<()> {
    ensure!(
        [m, k, n]
            .into_iter()
            .all(|d| d > 0 && d <= i32::MAX as usize)
            && a >= m * k
            && w >= k * n
            && o >= m * n,
        "matrix buffer is too short"
    );
    Ok(())
}

fn check_awq(k: usize, n: usize, w: usize, z: usize, s: usize) -> Result<()> {
    spans(
        (1, k, n),
        k,
        w.checked_mul(8).context("packed size overflow")?,
        n,
    )?;
    ensure!(
        k.is_multiple_of(128)
            && n.is_multiple_of(64)
            && w == k * n / 8
            && z == k / 128 * (n / 8)
            && s == k / 128 * n,
        "AWQ weight does not match matrix geometry"
    );
    Ok(())
}

fn check_exl3(k: usize, n: usize, bits: usize, packed: usize) -> Result<()> {
    ensure!(
        k > 0
            && n > 0
            && k.is_multiple_of(128)
            && n.is_multiple_of(128)
            && matches!(bits, 4 | 6)
            && k.checked_mul(n).and_then(|v| (v / 16).checked_mul(bits)) == Some(packed),
        "EXL3 packed shape mismatch"
    );
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub struct PageDims {
    pub page_size: usize,
    pub page_capacity: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
}

pub struct Sequence<'a> {
    pub pages: &'a [u32],
    pub kv_len: usize,
    pub q_len: usize,
}

pub struct PagePlan {
    dims: PageDims,
    wide_prefill: bool,
    pub rows: usize,
    q_indptr: Vec<i32>,
    page_indptr: Vec<i32>,
    pages: Vec<i32>,
    tails: Vec<i32>,
    tile_seq: Vec<i32>,
    qo_tile_indices: Vec<i32>,
    pub write_rows: Vec<i32>,
}

impl PagePlan {
    pub fn new(dims: PageDims, seqs: &[Sequence<'_>]) -> Result<Self> {
        Self::with_wide_prefill(dims, seqs, false)
    }

    pub(crate) fn with_wide_prefill(
        dims: PageDims,
        seqs: &[Sequence<'_>],
        enabled: bool,
    ) -> Result<Self> {
        ensure!(
            matches!(dims.page_size, 16 | 256)
                && (1..=4096).contains(&dims.page_capacity)
                && dims.kv_heads > 0
                && (1..=128).contains(&dims.q_heads)
                && dims.q_heads.is_multiple_of(dims.kv_heads)
                && (1..=4).contains(&seqs.len()),
            "invalid paged attention geometry"
        );
        let wide = if enabled
            && dims.page_size == 256
            && (dims.q_heads, dims.kv_heads) == (40, 8)
            && seqs.len() == 3
            && seqs.iter().all(|seq| seq.kv_len <= 8192)
            && seqs.iter().filter(|seq| seq.q_len == 1).count() == 2
        {
            seqs.iter().position(|seq| seq.q_len == 256)
        } else {
            None
        };
        let mut plan = Self {
            dims,
            wide_prefill: wide.is_some(),
            rows: 0,
            q_indptr: vec![0],
            page_indptr: vec![0],
            pages: vec![],
            tails: vec![],
            tile_seq: vec![],
            qo_tile_indices: vec![],
            write_rows: vec![],
        };
        let mut writes = HashSet::new();
        let mut readers = Vec::new();
        for (i, seq) in seqs.iter().enumerate() {
            ensure!(
                seq.q_len > 0
                    && seq.q_len <= seq.kv_len
                    && seq.q_len <= 1024
                    && seq.kv_len <= 32768
                    && seq.pages.len() == seq.kv_len.div_ceil(dims.page_size)
                    && seq.pages.iter().all(|&p| (p as usize) < dims.page_capacity)
                    && seq.pages.iter().collect::<HashSet<_>>().len() == seq.pages.len(),
                "invalid paged attention sequence"
            );
            plan.rows += seq.q_len;
            plan.q_indptr.push(plan.rows.try_into()?);
            plan.pages.extend(seq.pages.iter().map(|&n| n as i32));
            plan.page_indptr.push(plan.pages.len().try_into()?);
            plan.tails
                .push(((seq.kv_len - 1) % dims.page_size + 1).try_into()?);
            if wide.is_none() {
                for tile in 0..(seq.q_len * (dims.q_heads / dims.kv_heads)).div_ceil(16) {
                    plan.tile_seq.push(i as i32);
                    plan.qo_tile_indices.push(tile as i32);
                }
            }
            for pos in seq.kv_len - seq.q_len..seq.kv_len {
                let page = seq.pages[pos / dims.page_size] as usize;
                let row = (page * dims.page_size + pos % dims.page_size) as i32;
                ensure!(writes.insert(row), "two queries write the same KV row");
                plan.write_rows.push(row);
            }
            readers.push((i, seq));
        }
        for (i, seq) in &readers {
            let first_write_page = (seq.kv_len - seq.q_len) / dims.page_size;
            for p in &seq.pages[first_write_page..] {
                if readers
                    .iter()
                    .any(|(j, other)| i != j && other.pages.contains(p))
                {
                    bail!("a batch writes a KV page shared with another sequence");
                }
            }
        }
        if let Some(prefill) = wide {
            // Preserve request and page order; only partition the CTA worklist.
            for decode in (0..seqs.len()).filter(|i| *i != prefill) {
                plan.tile_seq.push(decode as i32);
                plan.qo_tile_indices.push(0);
            }
            for tile in 0..(seqs[prefill].q_len * (dims.q_heads / dims.kv_heads)).div_ceil(64) {
                plan.tile_seq.push(prefill as i32);
                plan.qo_tile_indices.push(tile as i32);
            }
        }
        Ok(plan)
    }

    pub(crate) fn uses_wide_prefill(&self) -> bool {
        self.wide_prefill
    }

    pub fn upload(&self, gpu: &Gpu) -> Result<GpuPagePlan<'_>> {
        Ok(GpuPagePlan {
            owner: self,
            q_indptr: gpu.upload(&self.q_indptr)?,
            page_indptr: gpu.upload(&self.page_indptr)?,
            pages: gpu.upload(&self.pages)?,
            tails: gpu.upload(&self.tails)?,
            request_indices: gpu.upload(&self.tile_seq)?,
            qo_tile_indices: gpu.upload(&self.qo_tile_indices)?,
            kv_tile_indices: gpu.zeros(self.tile_seq.len())?,
            kv_chunk_size: gpu.upload(&[32768])?,
            write_rows: gpu.upload(&self.write_rows)?,
        })
    }
}

pub struct GpuPagePlan<'plan> {
    owner: &'plan PagePlan,
    q_indptr: CudaSlice<i32>,
    page_indptr: CudaSlice<i32>,
    pages: CudaSlice<i32>,
    tails: CudaSlice<i32>,
    request_indices: CudaSlice<i32>,
    qo_tile_indices: CudaSlice<i32>,
    kv_tile_indices: CudaSlice<i32>,
    kv_chunk_size: CudaSlice<i32>,
    write_rows: CudaSlice<i32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_prefill_only_partitions_a_checked_mixed_shape() -> Result<()> {
        let dims = PageDims {
            page_size: 256,
            page_capacity: 35,
            q_heads: 40,
            kv_heads: 8,
        };
        let prefill_pages = (2..35).collect::<Vec<_>>();
        let mut seqs = [
            Sequence {
                pages: &[0],
                kv_len: 1,
                q_len: 1,
            },
            Sequence {
                pages: &prefill_pages[..32],
                kv_len: 8192,
                q_len: 256,
            },
            Sequence {
                pages: &[1],
                kv_len: 1,
                q_len: 1,
            },
        ];
        let eager = PagePlan::new(dims, &seqs)?;
        let mixed = PagePlan::with_wide_prefill(dims, &seqs, true)?;
        assert!(!eager.uses_wide_prefill());
        assert!(mixed.uses_wide_prefill());
        assert_eq!(mixed.q_indptr, [0, 1, 257, 258]);
        assert_eq!(mixed.page_indptr, eager.page_indptr);
        assert_eq!(mixed.write_rows, eager.write_rows);
        assert_eq!(&mixed.tile_seq[..2], &[0, 2]);
        assert_eq!(&mixed.tile_seq[2..], &[1; 20]);
        assert_eq!(&mixed.qo_tile_indices[2..], &(0..20).collect::<Vec<_>>());

        seqs[1].q_len = 255;
        assert!(!PagePlan::with_wide_prefill(dims, &seqs, true)?.uses_wide_prefill());
        seqs[1].q_len = 256;
        seqs[1].kv_len = 8193;
        seqs[1].pages = &prefill_pages;
        let fallback = PagePlan::with_wide_prefill(dims, &seqs, true)?;
        assert!(!fallback.uses_wide_prefill());
        assert_eq!(fallback.tile_seq.len(), 82);
        Ok(())
    }

    #[test]
    fn checked_attention_plan_allows_shared_reads_but_never_shared_writes() -> Result<()> {
        let dims = PageDims {
            page_size: 16,
            page_capacity: 8,
            q_heads: 40,
            kv_heads: 8,
        };
        let a = Sequence {
            pages: &[3, 1],
            kv_len: 21,
            q_len: 5,
        };
        let b = Sequence {
            pages: &[3, 7],
            kv_len: 20,
            q_len: 2,
        };
        let plan = PagePlan::new(dims, &[a, b])?;
        assert_eq!(plan.q_indptr, [0, 5, 7]);
        assert_eq!(plan.tile_seq, [0, 0, 1]);
        assert_eq!(plan.write_rows, [16, 17, 18, 19, 20, 114, 115]);
        let a = Sequence {
            pages: &[3, 1],
            kv_len: 21,
            q_len: 6,
        };
        let b = Sequence {
            pages: &[3, 7],
            kv_len: 20,
            q_len: 2,
        };
        assert!(PagePlan::new(dims, &[a, b]).is_err());
        Ok(())
    }
}
