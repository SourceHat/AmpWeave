// Inference-only entry for the pinned FlashAttention forward kernel (BSD-3-Clause).
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "flash_fwd_launch_template.h"

namespace {
template<int Width, bool Causal, int Queries, int Keys>
void run(FLASH_NAMESPACE::Flash_fwd_params& p, cudaStream_t stream) {
    using Tile = Flash_fwd_kernel_traits<
        Width, Queries, Keys, 4, false, false, cutlass::bfloat16_t>;
    FLASH_NAMESPACE::run_flash_fwd<Tile, false, Causal>(p, stream);
}
}

extern "C" int ampweave_reference_flash(cudaStream_t stream, const void* q, const void* k,
        const void* v, void* output, float* lse, int rows, int keys, int heads, int kv_heads,
        int width, int stride, int causal, float scale, int group, int splits) {
    if (!stream || !q || !k || !v || !output || !lse || rows < 1 || rows > 65536 ||
        keys < rows || keys > 65536 || heads < 1 || heads > 64 || kv_heads < 1 ||
        heads % kv_heads || (width != 72 && width != 128) || stride < width ||
        stride > 128 || stride % 8 || !(scale > 0.f) || !std::isfinite(scale) ||
        (causal != 0 && causal != 1) || (causal && width != 128) ||
        group < 1 || heads % group || splits < 1 || splits > 128 ||
        ((group != heads || splits != 1) && (causal || width != 128 || heads != kv_heads))) {
        return cudaErrorInvalidValue;
    }
    int device = 0, major = 0, minor = 0;
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (rc != cudaSuccess) return rc;
    if (major < 8) return cudaErrorNotSupported;

    FLASH_NAMESPACE::Flash_fwd_params p{};
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = stride;
    p.q_row_stride = p.o_row_stride = heads * stride;
    p.k_row_stride = p.v_row_stride = kv_heads * stride;
    p.q_batch_stride = p.o_batch_stride = p.q_row_stride * rows;
    p.k_batch_stride = p.v_batch_stride = p.k_row_stride * keys;
    p.softmax_lse_ptr = lse;
    p.b = 1;
    p.h = group;
    p.h_k = group == heads ? kv_heads : group;
    p.h_h_k_ratio = p.h / p.h_k;
    p.seqlen_q = rows;
    p.seqlen_k = keys;
    p.seqlen_q_rounded = (rows + 127) / 128 * 128;
    p.seqlen_k_rounded = (keys + 127) / 128 * 128;
    p.d = width;
    p.d_rounded = (width + 31) / 32 * 32;
    p.scale_softmax = p.scale_softmax_rp_dropout = scale;
    p.scale_softmax_log2 = scale * 1.4426950408889634074;
    p.p_dropout = p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 255;
    p.window_size_left = causal ? keys : -1;
    p.window_size_right = causal ? 0 : -1;
    p.is_bf16 = p.is_seqlens_k_cumulative = true;
    p.is_causal = causal;
    p.num_splits = splits;
    if (splits > 1) {
        const size_t entries = size_t(rows) * group;
        const auto align = [](size_t count) { return (count + 3) / 4 * 4; };
        p.softmax_lseaccum_ptr = lse + align(entries);
        p.oaccum_ptr = lse + align(entries) + align(entries * splits);
    }
    try {
        for (int first = 0; first < heads; first += group) {
            const size_t offset = size_t(first) * stride;
            p.q_ptr = const_cast<uint16_t*>(static_cast<const uint16_t*>(q)) + offset;
            p.k_ptr = const_cast<uint16_t*>(static_cast<const uint16_t*>(k)) + offset;
            p.v_ptr = const_cast<uint16_t*>(static_cast<const uint16_t*>(v)) + offset;
            p.o_ptr = static_cast<uint16_t*>(output) + offset;
            if (splits > 1) {
                using Tile = Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, cutlass::bfloat16_t>;
                FLASH_NAMESPACE::run_flash_splitkv_fwd<Tile, false>(p, stream);
            } else if (width == 72) run<96, false, 128, 64>(p, stream);
            else if (causal) {
                if (major == 8 && minor > 0) run<128, true, 64, 64>(p, stream);
                else run<128, true, 128, 64>(p, stream);
            } else {
                if (major == 8 && minor > 0) run<128, false, 128, 32>(p, stream);
                else run<128, false, 128, 64>(p, stream);
            }
        }
    } catch (cudaError_t err) {
        return err;
    }
    return cudaPeekAtLastError();
}
