use crate::{INKLING_ARCHS, check_released};
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{
    CudaContext, CudaGraph, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr,
    ValidAsZeroBits, result, sys,
};
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    ffi::c_void,
    marker::PhantomData,
    rc::Rc,
    sync::Arc,
};

type Ptr = *mut c_void;
type Const = *const c_void;

pub mod ampweave;
mod av_noise;
pub mod convrot;
pub mod deepseek;
pub mod exl3;
mod fitq;
pub mod flash_next;
pub mod gguf;
pub mod glm5;
mod host_relay;
pub mod hy4;
pub mod inkling;
mod inkling_ops;
pub mod inkling_q8;
pub mod ltx;
pub mod ltx_modulation;
pub mod ltx_time;
pub mod mimo;
pub mod mimo_attention;
pub mod minimax_h3;
pub mod mistral5;
pub(crate) mod mistral5_device;
pub mod nemosand;
mod page_runs;
mod prompt_lookup;
pub mod qwen3vl;
mod qwen_attention;
pub mod qwen_gdn;
pub mod qwen_hybrid;
pub mod qwen_image;
mod reference_flash;
pub mod split_rope;
mod vocoder;
pub mod wan;

#[cfg(test)]
mod greedy_test;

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

// Keep the CUDA kernel archive attached to the native FFI crate so downstream
// binaries link it as a transitive dependency in both debug and release builds.
#[link(name = "ampweave_native", kind = "static")]
unsafe extern "C" {
    fn ampweave_add_f32(stream: Ptr, x: Ptr, delta: Const, len: i32) -> i32;
    fn ampweave_gguf_q8_project_many(
        stream: Ptr,
        w0: Const,
        w1: Const,
        w2: Const,
        o0: Ptr,
        o1: Ptr,
        o2: Ptr,
        input: Const,
        k: i32,
        n0: i32,
        n1: i32,
        n2: i32,
    ) -> i32;
    fn ampweave_mistral5_wide_read_rms(
        stream: Ptr,
        out: Ptr,
        residual: Const,
        read: Const,
        norm: Const,
        hidden: i32,
        streams: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_mistral5_wide_write(
        stream: Ptr,
        residual: Ptr,
        value: Const,
        extra: Const,
        write: Const,
        retain: Const,
        hidden: i32,
        streams: i32,
        max_forget: f32,
    ) -> i32;
    fn ampweave_mistral5_rms_f32(
        stream: Ptr,
        out: Ptr,
        x: Const,
        weight: Const,
        width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_mistral5_sqrelu(stream: Ptr, values: Ptr, count: i32, clamp: f32) -> i32;
    fn ampweave_mistral5_f32_to_f16(stream: Ptr, input: Const, output: Ptr, count: i32) -> i32;
    fn ampweave_mistral5_silu_mul(stream: Ptr, values: Ptr, gate: Const, count: i32) -> i32;
    fn ampweave_mistral5_axpy(
        stream: Ptr,
        output: Ptr,
        input: Const,
        scale: f32,
        count: i32,
    ) -> i32;
    fn ampweave_mistral5_mxfp4_expert_up(
        stream: Ptr,
        out: Ptr,
        latent: Const,
        ids: Const,
        experts: Const,
        top: i32,
        latent_dim: i32,
        intermediate: i32,
        clamp: f32,
    ) -> i32;
    fn ampweave_mistral5_q2k_expert_down(
        stream: Ptr,
        out: Ptr,
        hidden: Const,
        ids: Const,
        experts: Const,
        weights: Const,
        top: i32,
        intermediate: i32,
        latent_dim: i32,
    ) -> i32;
    fn ampweave_mistral5_router_topk(
        stream: Ptr,
        logits: Const,
        bias: Const,
        ids: Ptr,
        weights: Ptr,
        experts: i32,
        top: i32,
        scale: f32,
    ) -> i32;
    fn ampweave_mistral5_kv_store(
        stream: Ptr,
        cache_k: Ptr,
        cache_v: Ptr,
        k: Const,
        v: Const,
        pos: i32,
        width: i32,
        bytes: i32,
    ) -> i32;
    fn ampweave_mistral5_mqa(
        stream: Ptr,
        out: Ptr,
        q: Const,
        cache_k: Const,
        cache_v: Const,
        selected: Const,
        count: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        bytes: i32,
    ) -> i32;
    fn ampweave_mistral5_layer_norm_f32(
        stream: Ptr,
        out: Ptr,
        x: Const,
        weight: Const,
        bias: Const,
        width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_mistral5_dsa_append(
        stream: Ptr,
        cache: Ptr,
        key: Const,
        pos: i32,
        width: i32,
        bytes: i32,
    ) -> i32;
    fn ampweave_mistral5_dsa_scores(
        stream: Ptr,
        scores: Ptr,
        qi: Const,
        wi: Const,
        cache: Const,
        length: i32,
        heads: i32,
        dim: i32,
        bytes: i32,
    ) -> i32;
    fn ampweave_mistral5_dsa_topk(
        stream: Ptr,
        selected: Ptr,
        scores: Ptr,
        length: i32,
        top_k: i32,
    ) -> i32;
    fn ampweave_mistral5_grouped_rms(
        stream: Ptr,
        values: Ptr,
        weight: Const,
        groups: i32,
        width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_mistral5_conv1d_silu(
        stream: Ptr,
        out: Ptr,
        history: Ptr,
        input: Const,
        weights: Const,
        channels: i32,
        taps: i32,
    ) -> i32;
    fn ampweave_mistral5_gdp_scan(
        stream: Ptr,
        out: Ptr,
        state: Ptr,
        q: Const,
        k: Const,
        v: Const,
        decay: Const,
        beta: Const,
        a_log: Const,
        dt_bias: Const,
        q_heads: i32,
        v_heads: i32,
        q_dim: i32,
        v_dim: i32,
        householder: i32,
        decay_lower_bound: f32,
    ) -> i32;
    fn ampweave_glm5_draft_join(
        stream: Ptr,
        first: Const,
        second: Const,
        output: Ptr,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_marlin_repack(stream: Ptr, w: *const u32, out: *mut u32, k: i32, n: i32) -> i32;
    fn ampweave_marlin_bf16(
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
    fn ampweave_paged_attention(stream: Ptr, p: *const Paged) -> i32;
    fn ampweave_paged_exl3_wide_prefill(stream: Ptr, p: *const Paged) -> i32;
    fn ampweave_exl3_reconstruct(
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
    fn ampweave_exl3_rotated_prefix(
        stream: Ptr,
        packed: *const u16,
        w: *mut u16,
        k: i32,
        n: i32,
        codebook: i32,
    ) -> i32;
    fn ampweave_exl3_gemv_blocks_per_sm(blocks: *mut i32) -> i32;
    fn ampweave_exl3_gemv(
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
    fn ampweave_exl3_mlp_dot(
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
    fn ampweave_exl3_mlp_rows(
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
    fn ampweave_exl3_resident_mlp(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        partial: Ptr,
        m: i32,
        k: i32,
        n: i32,
    ) -> i32;
    fn ampweave_blas_create(stream: Ptr, out: *mut Ptr) -> i32;
    fn ampweave_blas_destroy(blas: Ptr) -> i32;
    fn ampweave_blas_full_reduce(blas: Ptr, enabled: i32) -> i32;
    fn ampweave_gemm(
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
    fn ampweave_awq_dequant(
        stream: Ptr,
        w: *const u32,
        z: *const u32,
        s: *const u16,
        out: *mut u16,
        k: i32,
        n: i32,
        fp16_scale: i32,
    ) -> i32;
    fn ampweave_gather(
        stream: Ptr,
        ids: *const i32,
        x: *const u16,
        o: *mut u16,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_append(
        stream: Ptr,
        x: *const u16,
        pages: *mut u16,
        ids: *const i32,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_norm(
        stream: Ptr,
        x: *const u16,
        weight: *const u16,
        out: *mut u16,
        rows: i32,
        width: i32,
        eps: f32,
        fp16: i32,
    ) -> i32;
    fn ampweave_qk_norm_rope(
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
    fn ampweave_elementwise(
        stream: Ptr,
        a: *mut u16,
        b: *const u16,
        n: usize,
        silu: i32,
        fp16: i32,
    ) -> i32;
    fn ampweave_greedy(
        stream: Ptr,
        logits: *const f32,
        scores: *mut f32,
        indices: *mut i32,
        winners: *mut i32,
        rows: i32,
        vocab: i32,
    ) -> i32;
    fn ampweave_deepseek_project_fp16(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        columns: i32,
        fp32: i32,
    ) -> i32;
    fn ampweave_stable_fp16_gemm(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        columns: i32,
        transposed: i32,
        fp32: i32,
    ) -> i32;
    fn ampweave_stable_bf16_gemm(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        columns: i32,
        transposed: i32,
        fp32: i32,
        batches: i32,
        input_stride: usize,
        weight_stride: usize,
        output_stride: usize,
    ) -> i32;
    fn ampweave_prefetch_fp16_gemm(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        columns: i32,
        transposed: i32,
        fp32: i32,
    ) -> i32;
    fn ampweave_prefetch_fp16_gemm_sm80(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        columns: i32,
        transposed: i32,
        fp32: i32,
    ) -> i32;
    fn ampweave_thin_fp16_gemm(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        columns: i32,
        transposed: i32,
        fp32: i32,
    ) -> i32;
    fn ampweave_thin_fp16_gemm_cols4(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        columns: i32,
        transposed: i32,
        fp32: i32,
    ) -> i32;
    fn ampweave_partitioned_fp16_gemm(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        partial: Ptr,
        scratch_words: usize,
        rows: i32,
        width: i32,
        columns: i32,
        fp32: i32,
    ) -> i32;
}

const PARTITIONED_FP16_WORDS: usize = 4 << 20;
const PARTITIONED_FP16_BYTES: u64 = (PARTITIONED_FP16_WORDS * size_of::<f32>()) as u64;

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

// Keep the context, stream and cuBLAS handles on their creating thread.
pub struct Gpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    device_ordinal: usize,
    blas: Ptr,
    default_blas: Cell<Ptr>,
    pub sm_count: usize,
    shared_mem_per_block: i32,
    small_matmul_width: usize,
    stable_fp16_matmul: bool,
    deepseek_projection_tiles: bool,
    stable_bf16_matmul: bool,
    partitioned_fp16: Option<RefCell<CudaSlice<f32>>>,
    use_fp16_partitions: bool,
    use_fp16_prefetch: bool,
    use_fp16_wide_prefetch: bool,
    use_fp16_wide_prefill: bool,
    use_fp16_tall_prefill: bool,
    use_compact_qsa: bool,
    use_paged_qsa: bool,
    use_wide_qsa: bool,
    use_pruned_qsa: bool,
    use_qwen4_fast_recurrent: bool,
    use_fp16_thin: bool,
    use_sm80_qwen4_prefetch: bool,
    use_packed_fp16: bool,
    fuse_flash_next_residual: bool,
    pair_flash_next_experts: bool,
    pair_qwen4_expert_mode: i32,
    reference_image_attention: bool,
    staging: inkling::loader::StagingCache,
    _thread: PhantomData<Rc<()>>,
}

fn supports_inkling(archs: &str, major: u32, minor: u32) -> bool {
    // A CUDA cubin is compatible with later minor revisions of its own major.
    archs.split(';').any(|arch| {
        arch.parse::<u32>()
            .is_ok_and(|arch| arch / 10 == major && arch % 10 <= minor)
    })
}

#[cfg(test)]
#[test]
fn inkling_uses_the_compiled_cuda_architectures() {
    assert!(supports_inkling("80;86;120", 8, 9));
    assert!(supports_inkling("80;86;120", 12, 0));
    assert!(!supports_inkling("80;86;120", 9, 0));
    assert!(supports_inkling("90", 9, 0));
    assert!(!supports_inkling("86", 8, 0));
}

impl Gpu {
    pub fn open_released(uuid: &str) -> Result<Self> {
        check_released(uuid)?;
        Self::open(uuid, false)
    }

    pub fn open_ampweave(uuid: &str) -> Result<Self> {
        Self::open(uuid, true)
    }

    fn open(uuid: &str, ampweave: bool) -> Result<Self> {
        let mut ordinal = None;
        for i in 0..CudaContext::device_count()? {
            let dev = result::device::get(i)?;
            if uuid_text(result::device::get_uuid(dev)?) == uuid {
                ordinal = Some(i as usize);
                break;
            }
        }
        let ordinal = ordinal.context("GPU UUID is not visible to CUDA")?;
        let ctx = CudaContext::new(ordinal)?;
        ensure!(uuid_text(ctx.uuid()?) == uuid, "CUDA UUID mismatch");
        if ampweave {
            let major = ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
            let minor = ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
            ensure!(
                supports_inkling(INKLING_ARCHS, major.try_into()?, minor.try_into()?),
                "Inkling CUDA capability {major}.{minor} requires a compatible build (built for {INKLING_ARCHS})"
            );
        }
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
        Self::on_stream(stream, ordinal, sm_count, shared_mem_per_block)
    }

    // An exclusive scoped stage worker can borrow the original stream, but
    // creates and destroys its own cuBLAS handles on the calling thread.
    fn on_stream(
        stream: Arc<CudaStream>,
        device_ordinal: usize,
        sm_count: usize,
        shared_mem_per_block: i32,
    ) -> Result<Self> {
        let ctx = Arc::clone(stream.context());
        ctx.bind_to_thread()?;
        let mut blas = std::ptr::null_mut();
        status(
            unsafe { ampweave_blas_create(stream.cu_stream().cast(), &mut blas) },
            "create cuBLAS",
        )?;
        Ok(Self {
            ctx,
            stream,
            device_ordinal,
            blas,
            default_blas: Cell::new(std::ptr::null_mut()),
            sm_count,
            shared_mem_per_block,
            small_matmul_width: 0,
            stable_fp16_matmul: false,
            deepseek_projection_tiles: false,
            stable_bf16_matmul: false,
            partitioned_fp16: None,
            use_fp16_partitions: false,
            use_fp16_prefetch: false,
            use_fp16_wide_prefetch: false,
            use_fp16_wide_prefill: false,
            use_fp16_tall_prefill: false,
            use_compact_qsa: false,
            use_paged_qsa: false,
            use_wide_qsa: false,
            use_pruned_qsa: false,
            use_qwen4_fast_recurrent: true,
            use_fp16_thin: false,
            use_sm80_qwen4_prefetch: false,
            use_packed_fp16: false,
            fuse_flash_next_residual: false,
            pair_flash_next_experts: false,
            pair_qwen4_expert_mode: 0,
            reference_image_attention: false,
            staging: Default::default(),
            _thread: PhantomData,
        })
    }

    pub(crate) fn device_ordinal(&self) -> usize {
        self.device_ordinal
    }

    fn raw(&self) -> Ptr {
        self.stream.cu_stream().cast()
    }

    fn read<T>(&self, slice: &CudaSlice<T>) -> Const {
        self.read_view(slice)
    }

    fn read_view<T>(&self, slice: &impl DevicePtr<T>) -> Const {
        slice.device_ptr(&self.stream).0 as Const
    }

    fn write<T>(&self, slice: &mut impl DevicePtrMut<T>) -> Ptr {
        slice.device_ptr_mut(&self.stream).0 as Ptr
    }

    pub fn memory(&self) -> Result<(usize, usize)> {
        Ok(self.ctx.mem_get_info()?)
    }

    // Async frees of a preceding image's scratch can still be queued. Sample
    // after this stream retires them, while charging all live embeddings.
    fn free_for_image(&self) -> Result<usize> {
        if self.ctx.has_async_alloc() {
            self.synchronize()?;
        }
        Ok(self.memory()?.0)
    }

    pub(crate) fn compute_capability(&self) -> Result<(i32, i32)> {
        Ok((
            self.ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            self.ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ))
    }

    fn select_paired_expert_projections(&mut self, enabled: bool, qwen4: bool) {
        // Match PairShortPanels and PairSm80 in exl3_moe.cu.
        const SHORT_PANELS: i32 = 1;
        const SM80: i32 = 2;
        self.pair_flash_next_experts = enabled;
        self.pair_qwen4_expert_mode = if enabled && qwen4 {
            SHORT_PANELS
                | if self.compute_capability().is_ok_and(|cc| cc == (8, 0)) {
                    SM80
                } else {
                    0
                }
        } else {
            0
        };
    }

    pub fn supports_cmp_residency(&self) -> Result<bool> {
        Ok(self.sm_count == 74 && self.compute_capability()? == (8, 0))
    }

    pub fn synchronize(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }

    fn add_f32(&self, x: &mut CudaSlice<f32>, delta: &CudaSlice<f32>, len: usize) -> Result<()> {
        ensure!(
            len > 0 && len <= x.len().min(delta.len()),
            "invalid FP32 residual span"
        );
        status(
            unsafe {
                ampweave_add_f32(self.raw(), self.write(x), self.read(delta), len.try_into()?)
            },
            "FP32 residual addition",
        )
    }

    pub(crate) fn gguf_q8_project_many(
        &self,
        weights: [&CudaSlice<u8>; 3],
        input: &CudaSlice<u16>,
        o0: &mut CudaSlice<f32>,
        o1: &mut CudaSlice<f32>,
        o2: &mut CudaSlice<f32>,
        k: usize,
    ) -> Result<()> {
        status(
            unsafe {
                ampweave_gguf_q8_project_many(
                    self.raw(),
                    self.read(weights[0]),
                    self.read(weights[1]),
                    self.read(weights[2]),
                    self.write(o0),
                    self.write(o1),
                    self.write(o2),
                    self.read(input),
                    k.try_into()?,
                    o0.len().try_into()?,
                    o1.len().try_into()?,
                    o2.len().try_into()?,
                )
            },
            "GGUF fused Q8 projections",
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn mistral5_wide_read_rms(
        &self,
        out: &mut CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        read: &CudaSlice<f32>,
        norm: &CudaSlice<f32>,
        hidden: usize,
        streams: usize,
        eps: f32,
    ) -> Result<()> {
        ensure!(out.len() >= hidden && residual.len() >= hidden * streams);
        status(
            unsafe {
                ampweave_mistral5_wide_read_rms(
                    self.raw(),
                    self.write(out),
                    self.read(residual),
                    self.read(read),
                    self.read(norm),
                    hidden.try_into()?,
                    streams.try_into()?,
                    eps,
                )
            },
            "Mistral wide residual read/RMS",
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn mistral5_wide_write(
        &self,
        residual: &mut CudaSlice<f32>,
        value: &CudaSlice<f32>,
        extra: Option<&CudaSlice<f32>>,
        write: &CudaSlice<f32>,
        retain: &CudaSlice<f32>,
        hidden: usize,
        streams: usize,
        max_forget: f32,
    ) -> Result<()> {
        ensure!(residual.len() >= hidden * streams && value.len() >= hidden);
        status(
            unsafe {
                ampweave_mistral5_wide_write(
                    self.raw(),
                    self.write(residual),
                    self.read(value),
                    extra.map_or(std::ptr::null(), |x| self.read(x)),
                    self.read(write),
                    self.read(retain),
                    hidden.try_into()?,
                    streams.try_into()?,
                    max_forget,
                )
            },
            "Mistral wide residual write",
        )
    }

    pub(crate) fn mistral5_rms_f32(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        ensure!(out.len() >= width && x.len() >= width && weight.len() >= width);
        status(
            unsafe {
                ampweave_mistral5_rms_f32(
                    self.raw(),
                    self.write(out),
                    self.read(x),
                    self.read(weight),
                    width.try_into()?,
                    eps,
                )
            },
            "Mistral FP32 RMSNorm",
        )
    }

    pub(crate) fn mistral5_sqrelu(
        &self,
        values: &mut CudaSlice<f32>,
        count: usize,
        clamp: f32,
    ) -> Result<()> {
        ensure!(count > 0 && values.len() >= count);
        status(
            unsafe {
                ampweave_mistral5_sqrelu(self.raw(), self.write(values), count.try_into()?, clamp)
            },
            "Mistral squared ReLU",
        )
    }

    pub(crate) fn mistral5_f32_to_f16(
        &self,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<u16>,
        count: usize,
    ) -> Result<()> {
        ensure!(count > 0 && input.len() >= count && output.len() >= count);
        status(
            unsafe {
                ampweave_mistral5_f32_to_f16(
                    self.raw(),
                    self.read(input),
                    self.write(output),
                    count.try_into()?,
                )
            },
            "Mistral FP32 to FP16 conversion",
        )
    }

    pub(crate) fn mistral5_silu_mul(
        &self,
        values: &mut CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        count: usize,
    ) -> Result<()> {
        ensure!(count > 0 && values.len() >= count && gate.len() >= count);
        status(
            unsafe {
                ampweave_mistral5_silu_mul(
                    self.raw(),
                    self.write(values),
                    self.read(gate),
                    count.try_into()?,
                )
            },
            "Mistral SiLU gate",
        )
    }

    pub(crate) fn mistral5_axpy(
        &self,
        output: &mut CudaSlice<f32>,
        input: &CudaSlice<f32>,
        scale: f32,
        count: usize,
    ) -> Result<()> {
        ensure!(count > 0 && output.len() >= count && input.len() >= count);
        status(
            unsafe {
                ampweave_mistral5_axpy(
                    self.raw(),
                    self.write(output),
                    self.read(input),
                    scale,
                    count.try_into()?,
                )
            },
            "Mistral scaled residual accumulation",
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn mistral5_mxfp4_expert_up(
        &self,
        out: &mut CudaSlice<f32>,
        latent: &CudaSlice<f32>,
        ids: &CudaSlice<u64>,
        experts: &CudaSlice<i32>,
        top: usize,
        latent_dim: usize,
        intermediate: usize,
        clamp: f32,
    ) -> Result<()> {
        ensure!(
            out.len() >= top * intermediate
                && latent.len() >= latent_dim
                && !ids.is_empty()
                && experts.len() >= top
        );
        status(
            unsafe {
                ampweave_mistral5_mxfp4_expert_up(
                    self.raw(),
                    self.write(out),
                    self.read(latent),
                    self.read(ids),
                    self.read(experts),
                    top.try_into()?,
                    latent_dim.try_into()?,
                    intermediate.try_into()?,
                    clamp,
                )
            },
            "Mistral fused MXFP4 expert up",
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn mistral5_q2k_expert_down(
        &self,
        out: &mut CudaSlice<f32>,
        hidden: &CudaSlice<f32>,
        ids: &CudaSlice<u64>,
        experts: &CudaSlice<i32>,
        weights: &CudaSlice<f32>,
        top: usize,
        intermediate: usize,
        latent_dim: usize,
    ) -> Result<()> {
        ensure!(
            out.len() >= latent_dim
                && hidden.len() >= top * intermediate
                && !ids.is_empty()
                && experts.len() >= top
                && weights.len() >= top
        );
        status(
            unsafe {
                ampweave_mistral5_q2k_expert_down(
                    self.raw(),
                    self.write(out),
                    self.read(hidden),
                    self.read(ids),
                    self.read(experts),
                    self.read(weights),
                    top.try_into()?,
                    intermediate.try_into()?,
                    latent_dim.try_into()?,
                )
            },
            "Mistral fused Q2_K expert down",
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn mistral5_router_topk(
        &self,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        weights: &mut CudaSlice<f32>,
        experts: usize,
        top: usize,
        scale: f32,
    ) -> Result<()> {
        ensure!(experts > 0 && logits.len() >= experts && bias.len() >= experts);
        ensure!(top > 0 && top <= 32 && ids.len() >= top && weights.len() >= top);
        status(
            unsafe {
                ampweave_mistral5_router_topk(
                    self.raw(),
                    self.read(logits),
                    self.read(bias),
                    self.write(ids),
                    self.write(weights),
                    experts.try_into()?,
                    top.try_into()?,
                    scale,
                )
            },
            "Mistral device router top-k",
        )
    }

    pub(crate) fn mistral5_kv_store(
        &self,
        cache_k: &mut CudaSlice<u8>,
        cache_v: &mut CudaSlice<u8>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        pos: usize,
        bytes: usize,
    ) -> Result<()> {
        let width = k.len();
        let stride = width * bytes + if bytes == 1 { 2 } else { 0 };
        ensure!(width > 0 && width == v.len() && matches!(bytes, 1 | 2 | 4));
        ensure!(pos < cache_k.len() / stride && pos < cache_v.len() / stride);
        status(
            unsafe {
                ampweave_mistral5_kv_store(
                    self.raw(),
                    self.write(cache_k),
                    self.write(cache_v),
                    self.read(k),
                    self.read(v),
                    pos.try_into()?,
                    width.try_into()?,
                    bytes.try_into()?,
                )
            },
            "Mistral device KV append",
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn mistral5_mqa(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        cache_k: &CudaSlice<u8>,
        cache_v: &CudaSlice<u8>,
        selected: Option<&CudaSlice<i32>>,
        length: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        bytes: usize,
    ) -> Result<()> {
        let stride = kv_heads * head_dim * bytes + if bytes == 1 { 2 } else { 0 };
        ensure!(out.len() >= heads * head_dim && q.len() >= heads * head_dim);
        ensure!(stride > 0 && length <= cache_k.len() / stride && length <= cache_v.len() / stride);
        let count = selected.map_or(length, |s| s.len());
        ensure!(count > 0 && count <= length);
        status(
            unsafe {
                ampweave_mistral5_mqa(
                    self.raw(),
                    self.write(out),
                    self.read(q),
                    self.read(cache_k),
                    self.read(cache_v),
                    selected.map_or(std::ptr::null(), |s| self.read(s)),
                    count.try_into()?,
                    heads.try_into()?,
                    kv_heads.try_into()?,
                    head_dim.try_into()?,
                    bytes.try_into()?,
                )
            },
            "Mistral device MQA attention",
        )
    }

    pub(crate) fn mistral5_layer_norm_f32(
        &self,
        out: &mut CudaSlice<f32>,
        x: &impl DevicePtr<f32>,
        weight: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        eps: f32,
    ) -> Result<()> {
        ensure!(out.len() >= x.len() && weight.len() >= x.len() && bias.len() >= x.len());
        status(
            unsafe {
                ampweave_mistral5_layer_norm_f32(
                    self.raw(),
                    self.write(out),
                    self.read_view(x),
                    self.read(weight),
                    self.read(bias),
                    x.len().try_into()?,
                    eps,
                )
            },
            "Mistral DSA layer norm",
        )
    }

    pub(crate) fn mistral5_dsa_append(
        &self,
        cache: &mut CudaSlice<u8>,
        key: &CudaSlice<f32>,
        pos: usize,
        bytes: usize,
    ) -> Result<()> {
        ensure!(
            !key.is_empty() && matches!(bytes, 2 | 4) && pos < cache.len() / (key.len() * bytes)
        );
        status(
            unsafe {
                ampweave_mistral5_dsa_append(
                    self.raw(),
                    self.write(cache),
                    self.read(key),
                    pos.try_into()?,
                    key.len().try_into()?,
                    bytes.try_into()?,
                )
            },
            "Mistral DSA index cache append",
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn mistral5_dsa_scores(
        &self,
        scores: &mut CudaSlice<f32>,
        qi: &CudaSlice<f32>,
        wi: &CudaSlice<f32>,
        cache: &CudaSlice<u8>,
        length: usize,
        heads: usize,
        dim: usize,
        bytes: usize,
    ) -> Result<()> {
        ensure!(
            matches!(bytes, 2 | 4)
                && scores.len() >= length
                && qi.len() >= heads * dim
                && wi.len() >= heads
                && cache.len() >= length * dim * bytes
        );
        status(
            unsafe {
                ampweave_mistral5_dsa_scores(
                    self.raw(),
                    self.write(scores),
                    self.read(qi),
                    self.read(wi),
                    self.read(cache),
                    length.try_into()?,
                    heads.try_into()?,
                    dim.try_into()?,
                    bytes.try_into()?,
                )
            },
            "Mistral DSA index scores",
        )
    }

    pub(crate) fn mistral5_dsa_topk(
        &self,
        selected: &mut CudaSlice<i32>,
        scores: &mut CudaSlice<f32>,
        length: usize,
        top_k: usize,
    ) -> Result<()> {
        ensure!(
            length > 0
                && top_k > 0
                && top_k <= length
                && selected.len() >= top_k
                && scores.len() >= length
        );
        status(
            unsafe {
                ampweave_mistral5_dsa_topk(
                    self.raw(),
                    self.write(selected),
                    self.write(scores),
                    length.try_into()?,
                    top_k.try_into()?,
                )
            },
            "Mistral DSA top-k",
        )
    }

    pub(crate) fn mistral5_grouped_rms(
        &self,
        values: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        groups: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        ensure!(
            groups > 0
                && width > 0
                && values.len() >= groups * width
                && weight.len() >= groups * width
        );
        status(
            unsafe {
                ampweave_mistral5_grouped_rms(
                    self.raw(),
                    self.write(values),
                    self.read(weight),
                    groups.try_into()?,
                    width.try_into()?,
                    eps,
                )
            },
            "Mistral grouped RMSNorm",
        )
    }

    pub(crate) fn mistral5_conv1d_silu(
        &self,
        out: &mut CudaSlice<f32>,
        history: &mut CudaSlice<f32>,
        input: &CudaSlice<f32>,
        weights: &CudaSlice<f32>,
        channels: usize,
        taps: usize,
    ) -> Result<()> {
        ensure!(
            out.len() >= channels
                && input.len() >= channels
                && history.len() >= channels * taps.saturating_sub(1)
        );
        status(
            unsafe {
                ampweave_mistral5_conv1d_silu(
                    self.raw(),
                    self.write(out),
                    self.write(history),
                    self.read(input),
                    self.read(weights),
                    channels.try_into()?,
                    taps.try_into()?,
                )
            },
            "Mistral GDP convolution",
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn mistral5_gdp_scan(
        &self,
        out: &mut CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        q_heads: usize,
        v_heads: usize,
        q_dim: usize,
        v_dim: usize,
        householder: usize,
        decay_lower_bound: f32,
    ) -> Result<()> {
        ensure!(out.len() >= v_heads * v_dim && state.len() >= v_heads * q_dim * v_dim);
        status(
            unsafe {
                ampweave_mistral5_gdp_scan(
                    self.raw(),
                    self.write(out),
                    self.write(state),
                    self.read(q),
                    self.read(k),
                    self.read(v),
                    self.read(decay),
                    self.read(beta),
                    self.read(a_log),
                    self.read(dt_bias),
                    q_heads.try_into()?,
                    v_heads.try_into()?,
                    q_dim.try_into()?,
                    v_dim.try_into()?,
                    householder.try_into()?,
                    decay_lower_bound,
                )
            },
            "Mistral GDP scan",
        )
    }

    fn join_f16(
        &self,
        first: &CudaSlice<u16>,
        second: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let size = rows.checked_mul(width).context("FP16 join overflow")?;
        ensure!(
            size > 0 && size <= first.len().min(second.len()).min(output.len() / 2),
            "invalid FP16 join span"
        );
        status(
            unsafe {
                ampweave_glm5_draft_join(
                    self.raw(),
                    self.read(first),
                    self.read(second),
                    self.write(output),
                    rows.try_into()?,
                    width.try_into()?,
                )
            },
            "join two FP16 row planes",
        )
    }

    /// Measure work queued on this GPU stream with CUDA events.
    pub fn elapsed_ms(&self, run: impl FnOnce() -> Result<()>) -> Result<f64> {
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

    pub(crate) fn copy_view<T: DeviceRepr>(
        &self,
        src: &impl DevicePtr<T>,
        dst: &mut impl DevicePtrMut<T>,
    ) -> Result<()> {
        Ok(self.stream.memcpy_dtod(src, dst)?)
    }

    pub fn upload<T: DeviceRepr>(&self, values: &[T]) -> Result<CudaSlice<T>> {
        Ok(self.stream.clone_htod(values)?)
    }

    pub fn download<T: DeviceRepr>(&self, slice: &CudaSlice<T>) -> Result<Vec<T>> {
        Ok(self.stream.clone_dtoh(slice)?)
    }

    #[doc(hidden)]
    pub fn download_view<T: DeviceRepr>(&self, slice: &impl DevicePtr<T>) -> Result<Vec<T>> {
        Ok(self.stream.clone_dtoh(slice)?)
    }

    #[doc(hidden)]
    pub fn upload_view<T: DeviceRepr>(
        &self,
        source: &[T],
        target: &mut impl DevicePtrMut<T>,
    ) -> Result<()> {
        ensure!(source.len() == target.len(), "CUDA copy span mismatch");
        Ok(self.stream.memcpy_htod(source, target)?)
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
    ) -> Result<Vec<Option<u32>>> {
        ensure!(
            (1..=32).contains(&rows)
                && (2..=262144).contains(&vocab)
                && logits.len() >= rows * vocab
                && scores.len() >= rows * 32
                && indices.len() >= rows * 32
                && winners.len() >= rows,
            "invalid argmax buffers"
        );
        status(
            unsafe {
                ampweave_greedy(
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
        self.download_argmax(winners, rows, vocab)
    }

    pub(crate) fn download_argmax(
        &self,
        winners: &CudaSlice<i32>,
        rows: usize,
        vocab: usize,
    ) -> Result<Vec<Option<u32>>> {
        self.download_prefix(winners, rows)?
            .into_iter()
            .map(|id| match id {
                -1 => Ok(None),
                id if id >= 0 && (id as usize) < vocab => Ok(Some(id as u32)),
                _ => bail!("invalid device argmax index"),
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

    pub(crate) fn capture(&self, record: impl FnOnce() -> Result<()>) -> Result<Option<CudaGraph>> {
        if self.stream.capture_status()?
            != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        {
            return Ok(None);
        }
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let emitted = record();
        let captured = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        emitted?;
        let Some(graph) = captured? else {
            return Ok(None);
        };
        graph.upload()?;
        Ok(Some(graph))
    }

    /// Allocate scratch that will be fully written on this stream before any read.
    ///
    /// # Safety
    /// The caller must issue the complete write before the buffer is consumed.
    unsafe fn overwritten<T: DeviceRepr>(&self, len: usize) -> Result<CudaSlice<T>> {
        ensure!(
            len > 0 && len <= usize::MAX / std::mem::size_of::<T>(),
            "CUDA buffer size overflow"
        );
        Ok(unsafe { self.stream.alloc(len)? })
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
        self.gather_device(&rows, x, out, width)
    }

    pub(super) fn gather_device(
        &self,
        rows: &CudaSlice<i32>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        width: usize,
    ) -> Result<()> {
        status(
            unsafe {
                ampweave_gather(
                    self.raw(),
                    self.read(rows).cast(),
                    self.read(x).cast(),
                    self.write(out).cast(),
                    rows.len().try_into()?,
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
                ampweave_append(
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
                ampweave_norm(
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
                ampweave_qk_norm_rope(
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
                ampweave_elementwise(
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
        shape: (usize, usize, usize),
        fp16: bool,
        transpose: bool,
    ) -> Result<()> {
        self.gemm_view(a, w, out, shape, fp16, transpose)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_view<T: DeviceRepr>(
        &self,
        a: &CudaSlice<u16>,
        w: &impl DevicePtr<u16>,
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
        if !fp16 && self.stable_bf16_matmul && k.is_multiple_of(16) {
            return status(
                unsafe {
                    ampweave_stable_bf16_gemm(
                        self.raw(),
                        self.read(a),
                        self.read_view(w),
                        self.write(out),
                        m.try_into()?,
                        k.try_into()?,
                        n.try_into()?,
                        transpose as i32,
                        i32::from(size_of::<T>() == 4),
                        1,
                        0,
                        0,
                        0,
                    )
                },
                "fixed accumulation BF16 GEMM",
            );
        }
        if fp16 && self.stable_fp16_matmul && k.is_multiple_of(16) {
            let fp32 = i32::from(size_of::<T>() == 4);
            if self.deepseek_projection_tiles
                && !transpose
                && m <= 4096
                && k >= 128
                && k.is_multiple_of(64)
                && n.is_multiple_of(64)
            {
                return status(
                    unsafe {
                        ampweave_deepseek_project_fp16(
                            self.raw(),
                            self.read(a),
                            self.read_view(w),
                            self.write(out),
                            m.try_into()?,
                            k.try_into()?,
                            n.try_into()?,
                            fp32,
                        )
                    },
                    "DeepSeek fixed-order projection",
                );
            }
            if self.use_fp16_partitions
                && transpose
                && (2048..=16384).contains(&k)
                && (48..=512).contains(&n)
                && let Some(partial) = &self.partitioned_fp16
            {
                let mut partial = partial.borrow_mut();
                return status(
                    unsafe {
                        ampweave_partitioned_fp16_gemm(
                            self.raw(),
                            self.read(a),
                            self.read_view(w),
                            self.write(out),
                            self.write(&mut *partial),
                            PARTITIONED_FP16_WORDS,
                            m.try_into()?,
                            k.try_into()?,
                            n.try_into()?,
                            fp32,
                        )
                    },
                    "partitioned fixed FP16 GEMM",
                );
            }
            let prefetchable =
                transpose && m <= 512 && (2048..=16384).contains(&k) && (48..=512).contains(&n);
            let wide_prefetch = transpose
                && (256..=16384).contains(&k)
                && (2048..=262144).contains(&n)
                && (self.use_fp16_wide_prefetch && m <= 32
                    || self.use_fp16_wide_prefill
                        && (33..=4096).contains(&m)
                        && k.is_multiple_of(64)
                        && n.is_multiple_of(64));
            let thin_indexer = self.use_sm80_qwen4_prefetch
                && transpose
                && (k, n, fp32) == (2048, 640, 0)
                && m <= 80;
            let narrow_prefill = self.use_fp16_tall_prefill
                && transpose
                && m <= 4096
                && match (k, n, fp32) {
                    (8192, 256 | 260, 1) => m >= 512,
                    (2048, 512, 0) => m >= 384,
                    (2048, 640, 0) => m > 80,
                    _ => false,
                };
            // Qwen4's prefetch mode also enables wider narrow-projection tiles.
            let thin_rows = if self.use_fp16_wide_prefetch {
                if fp32 != 0 { 512 } else { 64 }
            } else {
                16
            };
            let deepseek_router = self.deepseek_projection_tiles
                && transpose
                && fp32 != 0
                && k == 5120
                && matches!(n, 384 | 512)
                && m <= 256;
            let project = if deepseek_router && m <= 64 {
                ampweave_thin_fp16_gemm_cols4
            } else if deepseek_router {
                ampweave_thin_fp16_gemm
            } else if narrow_prefill {
                ampweave_prefetch_fp16_gemm_sm80
            } else if self.use_fp16_thin && (thin_indexer || prefetchable && m <= thin_rows) {
                if self.use_sm80_qwen4_prefetch
                    && ((thin_indexer && m <= 16)
                        || (m <= 48 && matches!((k, n), (8192, 260) | (2048, 256))))
                {
                    ampweave_thin_fp16_gemm_cols4
                } else {
                    ampweave_thin_fp16_gemm
                }
            } else if wide_prefetch && self.use_fp16_tall_prefill && m >= 512 {
                ampweave_prefetch_fp16_gemm_sm80
            } else if wide_prefetch
                || (self.use_fp16_prefetch || self.use_fp16_thin) && prefetchable
            {
                ampweave_prefetch_fp16_gemm
            } else {
                ampweave_stable_fp16_gemm
            };
            return status(
                unsafe {
                    project(
                        self.raw(),
                        self.read(a),
                        self.read_view(w),
                        self.write(out),
                        m.try_into()?,
                        k.try_into()?,
                        n.try_into()?,
                        transpose as i32,
                        fp32,
                    )
                },
                "fixed accumulation FP16 GEMM",
            );
        }
        let m = self.matmul_width(m, a.len() / k, out.len() / n);
        status(
            unsafe {
                ampweave_gemm(
                    self.blas,
                    self.read(a),
                    self.read_view(w),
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

    /// Use the ordinary cuBLAS dimensions of each request in a packed projection.
    fn gemm_bf16_lanes<T: DeviceRepr>(
        &self,
        a: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        out: &mut CudaSlice<T>,
        (rows, k, n): (usize, usize, usize),
        lanes: &[usize],
    ) -> Result<()> {
        if lanes.is_empty() {
            return self.gemm(a, w, out, (rows, k, n), false, true);
        }
        let fp32 = match size_of::<T>() {
            2 => 0,
            4 => 1,
            _ => anyhow::bail!("invalid GEMM output dtype"),
        };
        spans((rows, k, n), a.len(), w.len(), out.len())?;
        ensure!(
            lanes.iter().all(|&m| m > 0) && lanes.iter().sum::<usize>() == rows,
            "projection lanes do not cover the packed rows"
        );
        let k_i = k.try_into()?;
        let n_i = n.try_into()?;
        let weight = self.read(w);
        let launch = |m: usize, x, y| {
            status(
                unsafe {
                    ampweave_gemm(self.blas, x, weight, y, m.try_into()?, k_i, n_i, 0, 1, fp32)
                },
                "cuBLAS BF16 lane projection",
            )
        };
        let mut start = 0;
        for &m in lanes {
            let end = start + m;
            let input = a.slice(start * k..end * k);
            let padded = self.matmul_width(m, a.len() / k, out.len() / n);
            let mut target = out.slice_mut(start * n..end * n);
            if padded == m {
                launch(m, self.read_view(&input), self.write(&mut target))?;
            } else {
                let mut staging = self.zeros::<u16>(padded * k)?;
                self.stream
                    .memcpy_dtod(&input, &mut staging.slice_mut(..m * k))?;
                let mut projected = unsafe { self.overwritten::<T>(padded * n)? };
                launch(padded, self.read(&staging), self.write(&mut projected))?;
                self.stream
                    .memcpy_dtod(&projected.slice(..m * n), &mut target)?;
            }
            start = end;
        }
        Ok(())
    }

    pub fn full_precision_reduction(&self, enabled: bool) -> Result<()> {
        status(
            unsafe { ampweave_blas_full_reduce(self.blas, enabled as i32) },
            "cuBLAS math mode",
        )
    }

    /// Checkpoint-specific math that must retain the cuBLAS default.
    fn default_blas(&self) -> Result<Ptr> {
        let mut handle = self.default_blas.get();
        if handle.is_null() {
            self.ctx.bind_to_thread()?;
            status(
                unsafe { ampweave_blas_create(self.raw(), &mut handle) },
                "create cuBLAS with default reduction",
            )?;
            self.default_blas.set(handle);
        }
        Ok(handle)
    }

    pub fn set_stable_fp16_matmul(&mut self, enabled: bool) {
        self.stable_fp16_matmul = enabled;
    }

    pub fn set_stable_bf16_matmul(&mut self, enabled: bool) {
        self.stable_bf16_matmul = enabled;
    }

    fn reserve_fp16_partitions(&mut self) -> Result<()> {
        self.partitioned_fp16 = Some(RefCell::new(unsafe {
            self.overwritten(PARTITIONED_FP16_WORDS)?
        }));
        self.use_fp16_partitions = true;
        Ok(())
    }

    pub fn set_reference_image_attention(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || cfg!(ampweave_reference_flash),
            "reference image attention requires prepare-native --reference-flash"
        );
        self.reference_image_attention = enabled;
        Ok(())
    }

    /// Use the same cuBLAS row geometry for thin packed decode batches.
    /// Caller buffers must already reserve room for the unused output rows.
    pub fn set_small_matmul_width(&mut self, width: usize) -> Result<()> {
        ensure!(
            matches!(width, 0 | 8 | 16),
            "unsupported small matmul width"
        );
        self.small_matmul_width = width;
        Ok(())
    }

    fn matmul_width(&self, rows: usize, input_rows: usize, output_rows: usize) -> usize {
        let width = self.small_matmul_width;
        if rows < width && width <= input_rows.min(output_rows) {
            width
        } else {
            rows
        }
    }

    pub(super) fn gemm_f32(
        &self,
        a: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        shape: (usize, usize, usize),
        transpose: bool,
    ) -> Result<()> {
        self.gemm_f32_view(a, w, out, shape, transpose)
    }

    pub(super) fn gemm_f32_any(
        &self,
        a: &impl DevicePtr<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        shape: (usize, usize, usize),
        transpose: bool,
    ) -> Result<()> {
        self.gemm_f32_view(a, w, out, shape, transpose)
    }

    fn gemm_f32_view(
        &self,
        a: &impl DevicePtr<f32>,
        w: &CudaSlice<f32>,
        out: &mut impl DevicePtrMut<f32>,
        (m, k, n): (usize, usize, usize),
        transpose: bool,
    ) -> Result<()> {
        spans((m, k, n), a.len(), w.len(), out.len())?;
        let m = self.matmul_width(m, a.len() / k, out.len() / n);
        status(
            unsafe {
                ampweave_gemm(
                    self.blas,
                    self.read_view(a),
                    self.read(w),
                    self.write(out),
                    m.try_into()?,
                    k.try_into()?,
                    n.try_into()?,
                    2,
                    transpose as i32,
                    1,
                )
            },
            "FP32 cuBLAS GEMM",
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
                ampweave_awq_dequant(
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
                ampweave_marlin_repack(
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
                ampweave_marlin_bf16(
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
                ampweave_exl3_reconstruct(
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
            unsafe { ampweave_exl3_gemv_blocks_per_sm(&mut blocks) },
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
                ampweave_exl3_gemv(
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
                ampweave_exl3_mlp_dot(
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
                ampweave_exl3_mlp_rows(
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
                ampweave_exl3_resident_mlp(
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
                ampweave_exl3_rotated_prefix(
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
            ampweave_paged_exl3_wide_prefill
        } else {
            ampweave_paged_attention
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
            if !self.default_blas.get().is_null() {
                ampweave_blas_destroy(self.default_blas.get());
            }
            ampweave_blas_destroy(self.blas);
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
