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

__global__ void awq_dequant(const uint32_t* w, const uint32_t* z, const uint16_t* s,
    nv_bfloat16* o, size_t total, int n, bool half_scale) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    size_t group = i / (128 * size_t(n));
    size_t col = i % n;
    size_t z_elem = group * n + col;
    constexpr int shift[] = {0, 16, 4, 20, 8, 24, 12, 28};
    int off = shift[col % 8];
    int q = (w[i / 8] >> off) & 15;
    int zp = (z[z_elem / 8] >> off) & 15;
    float scale = half_scale ? __half2float(reinterpret_cast<const half*>(s)[z_elem])
                             : __bfloat162float(reinterpret_cast<const nv_bfloat16*>(s)[z_elem]);
    o[i] = __float2bfloat16((q - zp) * scale);
}

extern "C" int meshify_awq_dequant(cudaStream_t stream, const uint32_t* w, const uint32_t* z,
    const uint16_t* s, uint16_t* out, int k, int n, int fp16_scale) {
    if (!stream || !w || !z || !s || !out || k < 128 || n < 8 || k % 128 || n % 8)
        return cudaErrorInvalidValue;
    size_t total = size_t(k) * n;
    awq_dequant<<<(total + 255) / 256, 256, 0, stream>>>(
        w, z, s, reinterpret_cast<nv_bfloat16*>(out), total, n, fp16_scale);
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
