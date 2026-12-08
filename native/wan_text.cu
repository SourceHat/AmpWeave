#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
constexpr int Threads = 256;
constexpr int Head = 64;
constexpr int Heads = 64;
constexpr int Width = Head * Heads;

template<bool Max>
__device__ float warp_reduce(float x) {
    for (int d = 16; d; d /= 2) {
        const float y = __shfl_down_sync(0xffffffffu, x, d);
        if constexpr (Max) x = fmaxf(x, y);
        else x += y;
    }
    return x;
}

template<bool Max>
__device__ float block_reduce(float x, float* partial) {
    x = warp_reduce<Max>(x);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < Threads / 32; ++j) {
            if constexpr (Max) x = fmaxf(x, partial[j]);
            else x += partial[j];
        }
        partial[0] = x;
    }
    __syncthreads();
    x = partial[0];
    __syncthreads();
    return x;
}

template<class T>
__global__ void expand(const T* w, float* out, size_t elements) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < elements) out[i] = float(w[i]);
}

__global__ void rms(const float* x, const float* w, float* y) {
    __shared__ float partial[Threads / 32];
    const size_t start = size_t(blockIdx.x) * Width;
    float sum = 0.f;
    for (int i = threadIdx.x; i < Width; i += Threads) {
        const float v = x[start + i];
        sum += __fmul_rn(v, v);
    }
    const float factor = rsqrtf(block_reduce<false>(sum, partial) / Width + 1.e-6f);
    for (int i = threadIdx.x; i < Width; i += Threads)
        y[start + i] = (x[start + i] * factor) * w[i];
}

__global__ void softmax_bias(float* scores, const float* bias, const uint8_t* buckets,
        int rows, int queries, int first) {
    __shared__ float partial[Threads / 32];
    const int head = blockIdx.y, query = first + blockIdx.x;
    auto* row = scores + (size_t(head) * queries + blockIdx.x) * rows;
    float top = -CUDART_INF_F;
    for (int j = threadIdx.x; j < rows; j += Threads) {
        const int delta = j - query;
        const int bucket = buckets[min(abs(delta), 128)] + (delta > 0 ? 16 : 0);
        const float logit = row[j] + bias[bucket * Heads + head];
        row[j] = logit;
        top = fmaxf(top, logit);
    }
    top = block_reduce<true>(top, partial);
    float total = 0.f;
    for (int j = threadIdx.x; j < rows; j += Threads) {
        const float p = expf(row[j] - top);
        row[j] = p;
        total += p;
    }
    const float inv = 1.f / block_reduce<false>(total, partial);
    for (int j = threadIdx.x; j < rows; j += Threads) row[j] *= inv;
}

template<bool Gate>
__global__ void join(float* a, const float* b, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    if constexpr (Gate) {
        const float x = a[i];
        const float gelu = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        a[i] = gelu * b[i];
    } else a[i] += b[i];
}

template<class T>
__global__ void emit(const float* x, T* y, size_t live, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count) y[i] = T(i < live ? x[i] : 0.f);
}

size_t blocks(size_t n) { return (n + Threads - 1) / Threads; }
}

extern "C" int ampweave_umt5_expand(cudaStream_t stream, const void* w, float* out, size_t n, bool bf16) {
    if (!stream || !w || !out || !n) return cudaErrorInvalidValue;
    if (bf16) expand<<<blocks(n), Threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(w), out, n);
    else expand<<<blocks(n), Threads, 0, stream>>>(static_cast<const __half*>(w), out, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_umt5_rms(cudaStream_t stream, const float* x,
        const float* w, float* y, int rows) {
    if (!stream || !x || !w || !y || rows < 1) return cudaErrorInvalidValue;
    rms<<<rows, Threads, 0, stream>>>(x, w, y);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_umt5_attention(cudaStream_t stream, cublasHandle_t h, const float* q,
        const float* k, const float* v, const float* bias, const uint8_t* buckets,
        float* out, float* scratch, int rows, int tile) {
    if (!stream || !h || !q || !k || !v || !bias || !buckets || !out || !scratch ||
            rows < 1 || tile < 1 || tile > rows) return cudaErrorInvalidValue;
    constexpr float one = 1.f, zero = 0.f;
    for (int first = 0; first < rows; first += tile) {
        const int queries = min(tile, rows - first);
        const long long stride = static_cast<long long>(rows) * queries;
        // UMT5's learned scores use the raw dot product, with no head-width scaling.
        auto rc = cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, queries, Head,
            &one, k, Width, Head, q + size_t(first) * Width, Width, Head,
            &zero, scratch, rows, stride, Heads);
        if (rc != CUBLAS_STATUS_SUCCESS) return cudaErrorLaunchFailure;
        softmax_bias<<<dim3(queries, Heads), Threads, 0, stream>>>(
            scratch, bias, buckets, rows, queries, first);
        auto ce = cudaPeekAtLastError();
        if (ce != cudaSuccess) return ce;
        rc = cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, Head, queries, rows,
            &one, v, Width, Head, scratch, rows, stride,
            &zero, out + size_t(first) * Width, Width, Head, Heads);
        if (rc != CUBLAS_STATUS_SUCCESS) return cudaErrorLaunchFailure;
    }
    return cudaSuccess;
}

extern "C" int ampweave_umt5_join(cudaStream_t stream, float* a, const float* b, size_t n, bool gate) {
    if (!stream || !a || !b || !n) return cudaErrorInvalidValue;
    if (gate) join<true><<<blocks(n), Threads, 0, stream>>>(a, b, n);
    else join<false><<<blocks(n), Threads, 0, stream>>>(a, b, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_umt5_emit(cudaStream_t stream, const float* x, void* out,
        size_t active_words, size_t all_words, bool bf16) {
    if (!stream || !x || !out || !active_words || all_words < active_words)
        return cudaErrorInvalidValue;
    if (bf16) emit<<<blocks(all_words), Threads, 0, stream>>>(x, static_cast<__nv_bfloat16*>(out), active_words, all_words);
    else emit<<<blocks(all_words), Threads, 0, stream>>>(x, static_cast<__half*>(out), active_words, all_words);
    return cudaPeekAtLastError();
}
