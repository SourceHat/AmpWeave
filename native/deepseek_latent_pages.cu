#include <climits>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
using Bf = nv_bfloat16;
constexpr int Threads = 256;
constexpr int Head = 512;
constexpr int NoPe = 448;
constexpr int Values = 576;
constexpr int Scales = 8;

template<class Byte>
__device__ void locate(Byte* pages, int slot, int rows, size_t stride, Byte*& values, Byte*& scales) {
    Byte* page = pages + size_t(slot / rows) * stride;
    const int local = slot % rows;
    values = page + size_t(local) * Values;
    scales = page + size_t(rows) * Values + size_t(local) * Scales;
}

__global__ void write_pages(const Bf* latent, const int* slots, const unsigned* positions,
        const float* frequency, unsigned char* pages, int page_rows, size_t stride) {
    const int row = blockIdx.x;
    const int slot = slots[row];
    if (slot < 0) return;
    unsigned char *values, *scales;
    locate(pages, slot, page_rows, stride, values, scales);
    const int group = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const Bf* x = latent + size_t(row) * Head;
    if (group < 7) {
        const int column = group * 64 + lane;
        const float a = __bfloat162float(x[column]);
        const float b = __bfloat162float(x[column + 32]);
        float peak = fmaxf(fabsf(a), fabsf(b));
        for (int shift = 16; shift; shift /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, shift));
        int exponent = 127;
        if (isfinite(peak)) {
            int e;
            const float fraction = frexpf(fmaxf(1e-4f, peak), &e);
            // 448 = 0.875 * 2^9. Do not approximate the ceil(log2) boundary.
            exponent = e - 9 + (fraction > 0.875f);
        }
        values[column] = __nv_cvt_float_to_fp8(ldexpf(a, -exponent), __NV_SATFINITE, __NV_E4M3);
        values[column + 32] = __nv_cvt_float_to_fp8(ldexpf(b, -exponent), __NV_SATFINITE, __NV_E4M3);
        if (!lane) scales[group] = static_cast<unsigned char>(exponent + 127);
    } else {
        float sine, cosine;
        sincosf(float(positions[row]) * frequency[lane], &sine, &cosine);
        const float a = __bfloat162float(x[NoPe + 2 * lane]);
        const float b = __bfloat162float(x[NoPe + 2 * lane + 1]);
        Bf* rope = reinterpret_cast<Bf*>(values + NoPe);
        rope[2 * lane] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, cosine), __fmul_rn(b, sine)));
        rope[2 * lane + 1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(b, cosine), __fmul_rn(a, sine)));
        if (!lane) scales[7] = 0;
    }
}

__device__ __forceinline__ Bf read_value(const unsigned char* values,
        const unsigned char* scales, int d) {
    if (d >= NoPe) return reinterpret_cast<const Bf*>(values + NoPe)[d - NoPe];
    const unsigned code = values[d];
    const unsigned mag = code & 127;
    const unsigned sign = (code & 128) << 8;
    if (mag == 0) return __ushort_as_bfloat16(sign);
    if (mag == 127) return __float2bfloat16_rn(nanf(""));

    const int scale = scales[d / 64];
    // A normal E4M3 value already has the BF16 mantissa bits after shifting;
    // the scale and the bias difference change only its exponent.
    const int magnitude = int(mag << 4) + (scale - 7) * 128;
    if (mag >= 8 && unsigned(magnitude - 0x0080) < 0x7f00)
        return __ushort_as_bfloat16(sign | unsigned(magnitude));

    const int e = mag >> 3;
    const float m = float((mag & 7) + (e ? 8 : 0));
    const float scaled = ldexpf(m, (e ? e : 1) - 10 + scale - 127);
    return __float2bfloat16_rn(sign ? -scaled : scaled);
}

__global__ void gather_pages(const unsigned char* pages, const int* slots, Bf* out,
        int page_rows, size_t stride) {
    const unsigned char *values, *scales;
    locate(pages, slots[blockIdx.x], page_rows, stride, values, scales);
    Bf* row = out + size_t(blockIdx.x) * Head;
    const int d = threadIdx.x;
    row[d] = read_value(values, scales, d);
    row[d + Threads] = read_value(values, scales, d + Threads);
}

__global__ void copy_rows(unsigned char* pages, const int2* pairs, int page_rows, size_t stride) {
    const int2 slots = pairs[blockIdx.x];
    unsigned char *src, *src_scale, *dst, *dst_scale;
    locate(pages, slots.x, page_rows, stride, src, src_scale);
    locate(pages, slots.y, page_rows, stride, dst, dst_scale);
    const int i = threadIdx.x;
    if (i < Values / 4)
        reinterpret_cast<uint32_t*>(dst)[i] = reinterpret_cast<const uint32_t*>(src)[i];
    if (i < Scales / 4)
        reinterpret_cast<uint32_t*>(dst_scale)[i] = reinterpret_cast<const uint32_t*>(src_scale)[i];
}

struct Pool {
    const unsigned char* data;
    size_t stride;
    int rows;
};

constexpr int Padding = INT_MIN;

__global__ void prepare_window(const unsigned* positions, const uint2* groups, int* slots,
        int* indices, int rows, unsigned window, int staging, int stride) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * stride) return;
    const unsigned row = i / stride, column = i % stride;
    if (column == 0) slots[row] = staging + row;
    const uint2 group = groups[row];
    const unsigned position = positions[row];
    const unsigned start = position - (row - group.y);
    const unsigned end = position + 1;
    const unsigned from = end > window ? end - window : 0;
    int key = Padding;
    if (column < end - from) {
        const unsigned p = from + column;
        key = p < start ? group.x + p % window : staging + group.y + (p - start);
    }
    indices[i] = key;
}

struct Selection {
    const int* window;
    const int* compressed;
    int window_count;
    int window_stride;
    int compressed_count;
};

__device__ int split_slot(const Selection& s, int row, int key) {
    if (key < s.window_count) {
        const int selected = s.window[size_t(row) * s.window_stride + key];
        return selected >= 0 ? selected : Padding;
    }
    const int column = key - s.window_count;
    if (column < s.compressed_count) {
        const int selected = s.compressed[size_t(row) * s.compressed_count + column];
        return selected >= 0 ? -1 - selected : Padding;
    }
    return Padding;
}

template<bool Split>
__global__ void gather_selection(Pool window, Pool compressed, Selection s, Bf* out, int keys) {
    const int code = Split ? split_slot(s, blockIdx.x / keys, blockIdx.x % keys)
                           : s.window[blockIdx.x];
    Bf* row = out + size_t(blockIdx.x) * Head;
    const int d = threadIdx.x;
    if (code == Padding) {
        row[d] = row[d + Threads] = __ushort_as_bfloat16(0);
        return;
    }
    const auto pool = code >= 0 ? window : compressed;
    const int slot = code >= 0 ? code : -1 - code;
    const unsigned char *values, *scales;
    locate(pool.data, slot, pool.rows, pool.stride, values, scales);
    row[d] = read_value(values, scales, d);
    row[d + Threads] = read_value(values, scales, d + Threads);
}

template<bool Split>
__global__ void sparse_softmax(const float* scores, Selection s, const float* sinks,
        Bf* out, int heads, int keys) {
    const int batch_head = blockIdx.x;
    scores += size_t(batch_head) * keys;
    out += size_t(batch_head) * keys;
    const int row = batch_head / heads;
    const auto* slots = Split ? nullptr : s.window + size_t(row) * keys;
    const float sink = sinks[batch_head % heads];
    __shared__ float reduction[Threads], maximum;
    float peak = sink;
    unsigned visible = 0;
    for (int k = threadIdx.x; k < keys; k += Threads) {
        const bool valid = Split ? split_slot(s, row, k) != Padding : slots[k] != Padding;
        if (valid) {
            // Reuse one bit per entry through the remaining softmax passes.
            if constexpr (Split) visible |= 1u << (k / Threads);
            peak = fmaxf(peak, scores[k]);
        }
    }
    reduction[threadIdx.x] = peak;
    __syncthreads();
    for (int stride = Threads / 2; stride; stride /= 2) {
        if (threadIdx.x < stride)
            reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        __syncthreads();
    }
    if (!threadIdx.x) maximum = reduction[0];
    __syncthreads();
    const float top = maximum;
    if (!isfinite(top)) {
        for (int k = threadIdx.x; k < keys; k += Threads) out[k] = __ushort_as_bfloat16(0);
        return;
    }

    // The sink contributes probability mass but never a value vector.
    float sum = threadIdx.x == 0 ? expf(sink - top) : 0.f;
    for (int k = threadIdx.x; k < keys; k += Threads) {
        const bool valid = Split ? (visible & (1u << (k / Threads))) != 0 : slots[k] != Padding;
        if (valid) sum += expf(scores[k] - top);
    }
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = Threads / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = 1.f / reduction[0];
    for (int k = threadIdx.x; k < keys; k += Threads) {
        const bool valid = Split ? (visible & (1u << (k / Threads))) != 0 : slots[k] != Padding;
        out[k] = __float2bfloat16_rn(valid ? expf(scores[k] - top) * inv : 0.f);
    }
}

bool valid(cudaStream_t stream, int n, int rows, size_t stride) {
    return stream && n > 0 && rows > 0 && stride >= size_t(rows) * (Values + Scales) && stride % Values == 0;
}
}

extern "C" int ampweave_deepseek_prepare_window(cudaStream_t stream, const unsigned* positions,
        const uint2* groups, int* slots, int* indices, int rows, unsigned window, int staging,
        int stride) {
    if (!stream || !positions || !groups || !slots || !indices || rows < 1 || window < 1 ||
        staging < 0 || stride < 1) return cudaErrorInvalidValue;
    const size_t blocks = (size_t(rows) * stride + Threads - 1) / Threads;
    if (blocks > INT_MAX) return cudaErrorInvalidValue;
    prepare_window<<<blocks, Threads, 0, stream>>>(
        positions, groups, slots, indices, rows, window, staging, stride);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_pages_write(cudaStream_t stream, const Bf* latent, const int* slots,
        const unsigned* positions, const float* frequency, unsigned char* pages, int n,
        int page_rows, size_t stride) {
    if (!latent || !slots || !positions || !frequency || !pages || !valid(stream, n, page_rows, stride))
        return cudaErrorInvalidValue;
    write_pages<<<n, Threads, 0, stream>>>(latent, slots, positions, frequency, pages, page_rows, stride);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_pages_gather(cudaStream_t stream, const unsigned char* pages,
        const int* slots, Bf* out, int n, int page_rows, size_t stride) {
    if (!pages || !slots || !out || !valid(stream, n, page_rows, stride)) return cudaErrorInvalidValue;
    gather_pages<<<n, Threads, 0, stream>>>(pages, slots, out, page_rows, stride);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_pages_copy(cudaStream_t stream, unsigned char* pages,
        const int2* pairs, int n, int page_rows, size_t stride) {
    if (!pages || !pairs || !valid(stream, n, page_rows, stride)) return cudaErrorInvalidValue;
    copy_rows<<<n, Threads, 0, stream>>>(pages, pairs, page_rows, stride);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_sparse_mla(cudaStream_t stream, void* blas, const Pool* window,
        const Pool* compressed, const Bf* q, const Selection* indices, const float* sink, Bf* out,
        Bf* latent, float* scores, Bf* prob, int rows, int heads, int keys, int tile, float scale) {
    if (!stream || !blas || !window || !window->data || !compressed || !q || !indices ||
        !sink || !out || !latent || !scores || !prob || rows < 1 || heads < 1 || keys < 1 ||
        tile < 1 || !(scale > 0.f)) return cudaErrorInvalidValue;
    const bool split = indices->compressed != nullptr;
    if (split) {
        if (!compressed->data || (indices->window_count && !indices->window) ||
            indices->window_count < 0 || indices->window_stride < indices->window_count ||
            indices->compressed_count < 1 || keys > 32 * Threads ||
            indices->window_count + indices->compressed_count > keys) return cudaErrorInvalidValue;
    } else if (!indices->window || indices->window_stride != keys) {
        return cudaErrorInvalidValue;
    }
    const auto h = static_cast<cublasHandle_t>(blas);
    const float one = 1.f, zero = 0.f;
    const long long kv_step = keys * Head;
    const long long query_step = heads * Head;
    const long long score_step = heads * keys;
    for (int at = 0; at < rows;) {
        const int n = min(rows - at, tile);
        auto slots = *indices;
        if (slots.window) slots.window += size_t(at) * slots.window_stride;
        if (split) {
            slots.compressed += size_t(at) * slots.compressed_count;
            gather_selection<true><<<n * keys, Threads, 0, stream>>>(*window, *compressed, slots, latent, keys);
        } else {
            gather_selection<false><<<n * keys, Threads, 0, stream>>>(*window, *compressed, slots, latent, keys);
        }
        auto code = cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
            keys, heads, Head, &scale,
            latent, CUDA_R_16BF, Head, kv_step,
            q + size_t(at) * query_step, CUDA_R_16BF, Head, query_step,
            &zero, scores, CUDA_R_32F, keys, score_step, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (code != CUBLAS_STATUS_SUCCESS) return -300 - int(code);
        if (split)
            sparse_softmax<true><<<n * heads, Threads, 0, stream>>>(scores, slots, sink, prob, heads, keys);
        else
            sparse_softmax<false><<<n * heads, Threads, 0, stream>>>(scores, slots, sink, prob, heads, keys);
        code = cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N,
            Head, heads, keys, &one,
            latent, CUDA_R_16BF, Head, kv_step,
            prob, CUDA_R_16BF, keys, score_step,
            &zero, out + size_t(at) * query_step, CUDA_R_16BF, Head, query_step, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (code != CUBLAS_STATUS_SUCCESS) return -300 - int(code);
        at += n;
    }
    return cudaPeekAtLastError();
}
