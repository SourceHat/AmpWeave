#include "abi.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <math_constants.h>

static int blas_status(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS ? 0 : -300 - int(s); }

extern "C" int meshify_blas_create(cudaStream_t stream, void** out) {
    if (!stream || !out) return cudaErrorInvalidValue;
    cublasHandle_t h = nullptr;
    auto status = cublasCreate(&h);
    if (status != CUBLAS_STATUS_SUCCESS) return blas_status(status);
    status = cublasSetStream(h, stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        return blas_status(status);
    }
    *out = h;
    return 0;
}

extern "C" int meshify_blas_destroy(void* h) {
    return blas_status(cublasDestroy(static_cast<cublasHandle_t>(h)));
}

extern "C" int meshify_blas_full_reduce(void* h, int enabled) {
    if (!h) return cudaErrorInvalidValue;
    auto mode = enabled ? CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION : CUBLAS_DEFAULT_MATH;
    return blas_status(cublasSetMathMode(static_cast<cublasHandle_t>(h), mode));
}

extern "C" int meshify_gemm(void* handle, const void* a, const void* w, void* o,
    int m, int k, int n, int fp16, int transpose_weight, int float_output) {
    if (!handle || !a || !w || !o || m < 1 || k < 1 || n < 1) return cudaErrorInvalidValue;
    float alpha = 1.f, beta = 0.f;
    auto type = fp16 ? CUDA_R_16F : CUDA_R_16BF;
    return blas_status(cublasGemmEx(static_cast<cublasHandle_t>(handle),
        transpose_weight ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
        w, type, transpose_weight ? k : n, a, type, k, &beta, o,
        float_output ? CUDA_R_32F : type, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

template <bool HalfScale>
__device__ float awq_scale(uint16_t value) {
    if constexpr (HalfScale)
        return __half2float(__ushort_as_half(value));
    return __bfloat162float(__ushort_as_bfloat16(value));
}

template <bool HalfScale, int TileRows>
__global__ void awq_dequant(const uint32_t* w, const uint32_t* z, const uint4* s,
    uint4* out, int words_per_row) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= words_per_row) return;
    const int row = blockIdx.y * TileRows;
    const size_t group_word = size_t(row / 128) * words_per_row + col;
    const uint32_t zero = z[group_word];
    const uint4 scale_bits = s[group_word];
    const uint32_t pairs[] = {scale_bits.x, scale_bits.y, scale_bits.z, scale_bits.w};
    constexpr int shift[] = {0, 16, 4, 20, 8, 24, 12, 28};
    float scales[8];
    int zeros[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        scales[i] = awq_scale<HalfScale>(uint16_t(pairs[i / 2] >> (16 * (i % 2))));
        zeros[i] = int((zero >> shift[i]) & 15);
    }
    // All rows in a tile use the same group of 128 input channels.
    #pragma unroll
    for (int r = 0; r < TileRows; ++r) {
        const size_t word = size_t(row + r) * words_per_row + col;
        const uint32_t packed = w[word];
        uint32_t restored[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int lo = 2 * p, hi = lo + 1;
            const float a = (int((packed >> shift[lo]) & 15) - zeros[lo]) * scales[lo];
            const float b = (int((packed >> shift[hi]) & 15) - zeros[hi]) * scales[hi];
            restored[p] = __bfloat16_as_ushort(__float2bfloat16(a)) |
                          (uint32_t(__bfloat16_as_ushort(__float2bfloat16(b))) << 16);
        }
        out[word] = make_uint4(restored[0], restored[1], restored[2], restored[3]);
    }
}

extern "C" int meshify_awq_dequant(cudaStream_t stream, const uint32_t* w, const uint32_t* z,
    const uint16_t* s, uint16_t* out, int k, int n, int fp16_scale) {
    constexpr int tile_rows = 4;
    constexpr int threads = 128;
    if (!stream || !w || !z || !s || !out || k < 128 || n < 8 || k % 128 || n % 8 ||
        k / tile_rows > 65535 || (uintptr_t(s) | uintptr_t(out)) % alignof(uint4))
        return cudaErrorInvalidValue;
    const int words = n / 8;
    const dim3 grid((words + threads - 1) / threads, k / tile_rows);
    const auto* scales = reinterpret_cast<const uint4*>(s);
    auto* weights = reinterpret_cast<uint4*>(out);
    if (fp16_scale)
        awq_dequant<true, tile_rows><<<grid, threads, 0, stream>>>(w, z, scales, weights, words);
    else
        awq_dequant<false, tile_rows><<<grid, threads, 0, stream>>>(w, z, scales, weights, words);
    return cudaPeekAtLastError();
}

template <bool scatter>
__global__ void indexed(const int* rows, const uint16_t* source, uint16_t* out, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t j = size_t(rows[i / width]) * width + i % width;
    if constexpr (scatter) out[j] = source[i];
    else out[i] = source[j];
}

extern "C" int meshify_gather(cudaStream_t s, const int* ids, const uint16_t* x, uint16_t* o,
    int rows, int width) {
    indexed<false><<<(rows * width + 255) / 256, 256, 0, s>>>(ids, x, o, rows * width, width);
    return cudaPeekAtLastError();
}

extern "C" int meshify_append(cudaStream_t s, const uint16_t* x, uint16_t* o, const int* ids,
    int rows, int width) {
    indexed<true><<<(rows * width + 255) / 256, 256, 0, s>>>(ids, x, o, rows * width, width);
    return cudaPeekAtLastError();
}

template <typename T>
__device__ float to_float(T x);
template <> __device__ float to_float(half x) { return __half2float(x); }
template <> __device__ float to_float(nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T>
__device__ T rounded(float x);
template <> __device__ half rounded(float x) { return __float2half(x); }
template <> __device__ nv_bfloat16 rounded(float x) { return __float2bfloat16(x); }

template <typename T, int threads>
__global__ void rms_norm(const T* x, const T* w, T* out, int width, float eps) {
    __shared__ float partial[threads];
    int j = threadIdx.x;
    size_t row = size_t(blockIdx.x) * width;
    float sum = 0.f;
    for (int i = j; i < width; i += threads) {
        float u = to_float(x[row + i]);
        sum += u * u;
    }
    partial[j] = sum;
    __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2) {
        if (j < stride) partial[j] += partial[j + stride];
        __syncthreads();
    }
    float inv = rsqrtf(partial[0] / width + eps);
    for (int i = j; i < width; i += threads)
        out[row + i] = rounded<T>(to_float(rounded<T>(to_float(x[row + i]) * inv)) * to_float(w[i]));
}

extern "C" int meshify_norm(cudaStream_t s, const uint16_t* x, const uint16_t* w, uint16_t* o,
    int rows, int width, float eps, int fp16) {
    if (fp16) rms_norm<half,128><<<rows,128,0,s>>>(
        (const half*)x, (const half*)w, (half*)o, width, eps);
    else rms_norm<nv_bfloat16,128><<<rows,128,0,s>>>(
        (const nv_bfloat16*)x, (const nv_bfloat16*)w, (nv_bfloat16*)o, width, eps);
    return cudaPeekAtLastError();
}

template <typename T>
__global__ void head_norm_rope(T* x, const T* w, const int* positions,
    int heads, float eps, float theta) {
    __shared__ float sums[128];
    __shared__ float normalized[128];
    const int j = threadIdx.x;
    size_t index = size_t(blockIdx.x) * 128 + j;
    float u = to_float(x[index]);
    sums[j] = u*u;
    __syncthreads();
    for (int stride=64; stride; stride /= 2) {
        if (j < stride) sums[j] += sums[j + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] * (1.f/128.f) + eps);
    normalized[j] = to_float(rounded<T>(to_float(rounded<T>(u * inv)) * to_float(w[j])));
    __syncthreads();
    const float freq = positions[blockIdx.x / heads] / powf(theta, (j % 64) * (1.f / 64.f));
    float sn, cs;
    sincosf(freq, &sn, &cs);
    const float rot = normalized[j ^ 64] * ((j < 64) ? -1.f : 1.f);
    x[index] = rounded<T>(to_float(rounded<T>(normalized[j] * to_float(rounded<T>(cs))))
                          + to_float(rounded<T>(rot * to_float(rounded<T>(sn)))));
}

extern "C" int meshify_qk_norm_rope(cudaStream_t s, uint16_t* x, const uint16_t* w,
    const int* positions, int rows, int heads, float eps, float theta, int fp16) {
    if (fp16) head_norm_rope<<<rows*heads,128,0,s>>>((half*)x, (const half*)w, positions, heads, eps, theta);
    else head_norm_rope<<<rows*heads,128,0,s>>>((nv_bfloat16*)x, (const nv_bfloat16*)w, positions, heads, eps, theta);
    return cudaPeekAtLastError();
}

template <typename T>
__global__ void elementwise(T* a, const T* b, size_t n, bool silu) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float u = to_float(a[i]), v = to_float(b[i]);
        a[i] = silu ? rounded<T>(to_float(rounded<T>(u / (1.f + expf(-u)))) * v)
                    : rounded<T>(u + v);
    }
}

extern "C" int meshify_elementwise(cudaStream_t s, uint16_t* a, const uint16_t* b, size_t n,
    int silu, int fp16) {
    if (fp16) elementwise<<<(n+255)/256,256,0,s>>>((half*)a,(const half*)b,n,silu);
    else elementwise<<<(n+255)/256,256,0,s>>>((nv_bfloat16*)a,(const nv_bfloat16*)b,n,silu);
    return cudaPeekAtLastError();
}

namespace {
constexpr int greedy_groups = 32;
constexpr int greedy_threads = 256;

struct Match {
    float score;
    int index;
};

__device__ Match best_of(Match a, Match b) {
    if (a.index < 0) return a;
    if (b.index < 0) return b;
    if (b.score > a.score || (b.score == a.score && b.index < a.index)) return b;
    return a;
}

__device__ Match warp_best(Match candidate) {
    for (int d = 16; d > 0; d /= 2) {
        float score = __shfl_down_sync(0xffffffff, candidate.score, d);
        int index = __shfl_down_sync(0xffffffff, candidate.index, d);
        candidate = best_of(candidate, {score, index});
    }
    return candidate;
}

__global__ void greedy_partials(const float* x, float* scores, int* ids, int vocab) {
    int row = blockIdx.y;
    constexpr int stride = greedy_threads * greedy_groups;
    Match candidate{-CUDART_INF_F, 2147483647};
    for (int i = blockIdx.x * greedy_threads + threadIdx.x; i < vocab; i += stride) {
        float v = x[size_t(row) * vocab + i];
        candidate = best_of(candidate, {v, isfinite(v) ? i : -1});
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    __shared__ Match parts[greedy_threads / 32];
    candidate = warp_best(candidate);
    if (lane == 0) parts[warp] = candidate;
    __syncthreads();
    if (warp == 0) {
        candidate = lane < greedy_threads / 32 ? parts[lane] : Match{-CUDART_INF_F, 2147483647};
        candidate = warp_best(candidate);
        if (lane == 0) {
            int i = row * greedy_groups + blockIdx.x;
            scores[i] = candidate.score;
            ids[i] = candidate.index;
        }
    }
}

__global__ void greedy_finish(const float* scores, const int* ids, int* winners) {
    int i = blockIdx.x * greedy_groups + threadIdx.x;
    Match candidate = warp_best({scores[i], ids[i]});
    if (threadIdx.x == 0) winners[blockIdx.x] = candidate.index;
}
}

extern "C" int meshify_greedy(cudaStream_t stream, const float* logits, float* scores,
    int32_t* indices, int32_t* winners, int rows, int vocab) {
    if (!stream || !logits || !scores || !indices || !winners || rows < 1 || rows > 4 || vocab < 2)
        return cudaErrorInvalidValue;
    greedy_partials<<<dim3(greedy_groups, rows), greedy_threads, 0, stream>>>(
        logits, scores, indices, vocab);
    auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    greedy_finish<<<rows, greedy_groups, 0, stream>>>(scores, indices, winners);
    return cudaPeekAtLastError();
}
