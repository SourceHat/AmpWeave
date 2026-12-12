#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

namespace {
using Bf = nv_bfloat16;
constexpr int Threads = 256;
constexpr int Head = 512;

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// DSpark concatenates unnormalized target residuals. Preserve the largest
// representable power-of-two scale per row before the packed FP16 projection.
__global__ void draft_input(const Bf* x, half* dst, float* scales, int width) {
    const size_t offset = size_t(blockIdx.x) * width;
    unsigned peak = 0;
    for (int i = threadIdx.x; i < width; i += Threads) {
        const unsigned bits = __bfloat16_as_ushort(x[offset + i]) & 0x7fff;
        if (bits < 0x7f80) peak = max(peak, bits);
    }
    __shared__ unsigned parts[Threads / 32];
    const int lane = threadIdx.x & 31;
    for (int d = 16; d; d >>= 1) peak = max(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (!lane) parts[threadIdx.x / 32] = peak;
    __syncthreads();
    peak = lane < Threads / 32 ? parts[lane] : 0;
    for (int d = 16; d; d >>= 1) peak = max(peak, __shfl_xor_sync(0xffffffff, peak, d));
    // BF16 mantissas fit in FP16. Exponent 15 covers values up to 65280.
    const int shift = max(0, int(peak >> 7) - 127 - 15);
    const float scale = __int_as_float((127 - shift) << 23);
    if (!threadIdx.x) scales[blockIdx.x] = scale;
    for (int i = threadIdx.x; i < width; i += Threads)
        dst[offset + i] = __float2half_rn(__bfloat162float(x[offset + i]) * scale);
}

__global__ void norm_pair(Bf* q, Bf* kv, const Bf* q_gamma, const Bf* kv_gamma,
        int rank, float eps, const float* scales = nullptr) {
    const bool key = blockIdx.y != 0;
    const int width = key ? Head : rank;
    Bf* row = (key ? kv : q) + size_t(blockIdx.x) * width;
    const Bf* gamma = key ? kv_gamma : q_gamma;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    float sum = 0.f;
    for (int i = threadIdx.x; i < width; i += Threads) {
        const float v = __bfloat162float(row[i]);
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum(sum);
    __shared__ float parts[Threads / 32];
    if (!lane) parts[warp] = sum;
    __syncthreads();
    const float total = warp_sum(lane < Threads / 32 ? parts[lane] : 0.f);
    if (scales) {
        // RMSNorm(s*x, eps*s^2) = RMSNorm(x, eps). Keep zero rows defined
        // even when an extreme BF16 exponent makes the adjusted eps underflow.
        const float s = scales[blockIdx.x];
        eps = fmaxf(FLT_MIN, eps * s * s);
    }
    const float inv = rsqrtf(total / width + eps);
    for (int i = threadIdx.x; i < width; i += Threads) {
        const float value = __bfloat162float(row[i]);
        row[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(value, inv), __bfloat162float(gamma[i])));
    }
}

__global__ void rotary(Bf* q, const uint32_t* positions, const float* freq,
        int heads, int inverse) {
    const int row = blockIdx.x / heads;
    const int pair = threadIdx.x;
    Bf* x = q + size_t(blockIdx.x) * Head + Head - 64 + 2 * pair;
    float sine, cosine;
    sincosf(float(positions[row]) * freq[pair], &sine, &cosine);
    if (inverse) sine = -sine;
    const float a = __bfloat162float(x[0]);
    const float b = __bfloat162float(x[1]);
    x[0] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, cosine), __fmul_rn(b, sine)));
    x[1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(b, cosine), __fmul_rn(a, sine)));
}

__global__ void copy_columns(const uint16_t* src, uint16_t* dst, int rows,
        int width, int source_stride, int destination_stride) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= size_t(rows) * width) return;
    const size_t row = i / width;
    const size_t col = i % width;
    dst[row * destination_stride + col] = src[row * source_stride + col];
}

__global__ void aux_mean(const Bf* src, const uint32_t* select, Bf* dst,
        int rows, int width, int streams, int stride) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= size_t(rows) * width) return;
    const size_t row = i / width, col = i % width;
    const Bf* x = src + size_t(select[row]) * streams * width + col;
    float sum = 0.f;
    for (int s = 0; s < streams; ++s) sum += __bfloat162float(x[s * width]);
    dst[row * stride + col] = __float2bfloat16_rn(sum / streams);
}
}

extern "C" int ampweave_deepseek_draft_input(cudaStream_t stream, const Bf* x, half* dst,
        float* scales, int rows, int width) {
    if (!stream || !x || !dst || !scales || rows < 1 || width < 1) return cudaErrorInvalidValue;
    draft_input<<<rows, Threads, 0, stream>>>(x, dst, scales, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_draft_norm(cudaStream_t stream, Bf* x, const Bf* gamma,
        const float* scales, int rows, int width, float eps) {
    if (!stream || !x || !gamma || !scales || rows < 1 || width < 1 || !(eps > 0.f))
        return cudaErrorInvalidValue;
    norm_pair<<<rows, Threads, 0, stream>>>(x, nullptr, gamma, nullptr, width, eps, scales);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_attention_norm(cudaStream_t stream, Bf* q, Bf* kv,
        const Bf* q_gamma, const Bf* kv_gamma, int rows, int rank, float eps) {
    if (!stream || !q || !kv || !q_gamma || !kv_gamma || rows < 1 || rank < 1 || !(eps > 0.f))
        return cudaErrorInvalidValue;
    norm_pair<<<dim3(rows, 2), Threads, 0, stream>>>(q, kv, q_gamma, kv_gamma, rank, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_rms_bf16(cudaStream_t stream, Bf* x,
        const Bf* gamma, int rows, int width, float eps) {
    if (!stream || !x || !gamma || rows < 1 || width < 1 || !(eps > 0.f)) return cudaErrorInvalidValue;
    norm_pair<<<rows, Threads, 0, stream>>>(x, nullptr, gamma, nullptr, width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_attention_rope(cudaStream_t stream, Bf* x,
        const uint32_t* positions, const float* freq, int rows, int heads, int inverse) {
    if (!stream || !x || !positions || !freq || rows < 1 || heads < 1)
        return cudaErrorInvalidValue;
    rotary<<<rows * heads, 32, 0, stream>>>(x, positions, freq, heads, inverse);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_attention_columns(cudaStream_t stream, const uint16_t* src,
        uint16_t* dst, int rows, int width, int source_stride, int destination_stride) {
    if (!stream || !src || !dst || rows < 1 || width < 1 || source_stride < width ||
        destination_stride < width) return cudaErrorInvalidValue;
    const size_t n = size_t(rows) * width;
    copy_columns<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(
        src, dst, rows, width, source_stride, destination_stride);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_aux_mean(cudaStream_t stream, const Bf* src,
        const uint32_t* select, Bf* dst, int rows, int width, int streams, int stride) {
    if (!stream || !src || !select || !dst || rows < 1 || width < 1 ||
            streams < 1 || stride < width) return cudaErrorInvalidValue;
    const size_t n = size_t(rows) * width;
    aux_mean<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(
        src, select, dst, rows, width, streams, stride);
    return cudaPeekAtLastError();
}
