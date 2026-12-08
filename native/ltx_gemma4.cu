#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Threads = 128;

__device__ float warp_sum(float x) {
    for (int shift = 16; shift; shift >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, shift);
    return x;
}

__global__ void normalize(const float* x, const Bf* weight, float* out,
        const float2* rotations, int pairs, int heads, int width, float epsilon) {
    const int t = threadIdx.x;
    const size_t group = blockIdx.x;
    const size_t base = group * width;
    float sum = 0.f;
    for (int d = t; d < width; d += Threads) sum = fmaf(x[base + d], x[base + d], sum);
    sum = warp_sum(sum);
    __shared__ float partial[Threads / 32], inverse;
    if (!(t & 31)) partial[t / 32] = sum;
    __syncthreads();
    if (t == 0) {
        sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        inverse = rsqrtf(__fdiv_rn(sum, float(width)) + epsilon);
    }
    __syncthreads();
    if (!pairs) {
        for (int d = t; d < width; d += Threads) {
            const float gamma = weight ? __bfloat162float(weight[d]) : 1.f;
            out[base + d] = (x[base + d] * inverse) * gamma;
        }
    } else {
        const int half = width / 2;
        for (int d = t; d < half; d += Threads) {
            float lo = (x[base + d] * inverse) * __bfloat162float(weight[d]);
            float hi = (x[base + half + d] * inverse) * __bfloat162float(weight[half + d]);
            if (d < pairs) {
                const float2 cs = rotations[(group / heads) * pairs + d];
                out[base + d] = fmaf(-hi, cs.y, __fmul_rn(lo, cs.x));
                out[base + half + d] = fmaf(lo, cs.y, __fmul_rn(hi, cs.x));
            } else {
                out[base + d] = lo;
                out[base + half + d] = hi;
            }
        }
    }
}

template<int Padded>
__global__ void attention(const float* q, const float* k, const float* v,
        float* out, const uint3* spans, int heads, int kv_heads, int width) {
    constexpr int Tile = 32;
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int h = blockIdx.y, kh = h / (heads / kv_heads);
    const size_t row = blockIdx.x, query = (row * heads + h) * width;
    const uint3 span = spans[row];
    if (span.z) {
        // Every remaining finite bias is -FLT_MAX in the reference mask.
        const float denominator = float(span.y - span.x + span.z);
        for (int d = t; d < width; d += Threads) {
            float sum = 0.f;
            for (unsigned i = 0; i < span.z; ++i) sum += v[(size_t(i) * kv_heads + kh) * width + d];
            for (unsigned i = span.x; i < span.y; ++i) sum += v[(size_t(i) * kv_heads + kh) * width + d];
            out[query + d] = sum / denominator;
        }
        return;
    }
    float qr[Padded / 32], acc[Padded / Threads]{};
    #pragma unroll
    for (int d = 0; d < Padded / 32; ++d) {
        const int col = lane + 32 * d;
        qr[d] = col < width ? q[query + col] : 0.f;
    }
    __shared__ float probabilities[Tile], maximum, denominator, keep;
    if (t == 0) {
        maximum = -CUDART_INF_F;
        denominator = 0.f;
    }
    __syncthreads();
    for (unsigned base = span.x; base < span.y; base += Tile) {
        const int count = min(unsigned(Tile), span.y - base);
        for (int i = warp; i < count; i += Threads / 32) {
            const float* key = k + ((size_t(base) + i) * kv_heads + kh) * width;
            float dot = 0.f;
            #pragma unroll
            for (int d = 0; d < Padded / 32; ++d) {
                const int col = lane + 32 * d;
                if (col < width) dot = fmaf(qr[d], key[col], dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) probabilities[i] = dot;
        }
        __syncthreads();
        if (warp == 0) {
            const float old = maximum;
            const float score = lane < count ? probabilities[lane] : -CUDART_INF_F;
            float next = score;
            for (int d = 16; d; d >>= 1) next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, d));
            next = fmaxf(old, next);
            const float p = expf(score - next);
            const float sum = warp_sum(p);
            probabilities[lane] = p;
            if (lane == 0) {
                keep = expf(old - next);
                denominator = fmaf(denominator, keep, sum);
                maximum = next;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < Padded / Threads; ++d) {
            const int col = t + Threads * d;
            if (col < width) {
                float sum = acc[d] * keep;
                for (int i = 0; i < count; ++i) {
                    const size_t key = (size_t(base + i) * kv_heads + kh) * width;
                    sum = fmaf(probabilities[i], v[key + col], sum);
                }
                acc[d] = sum;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int d = 0; d < Padded / Threads; ++d) {
        const int col = t + Threads * d;
        if (col < width) out[query + col] = acc[d] / denominator;
    }
}

__global__ void gated_gelu(float* gate, const float* up, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    const float x = gate[i];
    const float t = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
    gate[i] = ((0.5f * x) * (1.f + tanhf(t))) * up[i];
}

__global__ void residual(float* x, const float* branch, size_t count, float scale) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count) x[i] = (x[i] + branch[i]) * scale;
}

__global__ void capture(const float* x, Bf* out, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count) out[i] = __float2bfloat16_rn(x[i]);
}
}

extern "C" int ampweave_ltx_gemma_norm(cudaStream_t s, const float* x, const Bf* weight,
        float* out, const float2* rotations, int pairs, int rows, int heads, int width, float eps) {
    normalize<<<rows * heads, Threads, 0, s>>>(x, weight, out, rotations, pairs, heads, width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_gemma_attention(cudaStream_t s, const float* q, const float* k,
        const float* v, float* out, const uint3* spans, int rows, int heads, int kv_heads, int width) {
    if (width <= 0 || width > 512) return cudaErrorInvalidValue;
    const dim3 grid(rows, heads);
    if (width <= 128) attention<128><<<grid, Threads, 0, s>>>(q, k, v, out, spans, heads, kv_heads, width);
    else if (width <= 256) attention<256><<<grid, Threads, 0, s>>>(q, k, v, out, spans, heads, kv_heads, width);
    else attention<512><<<grid, Threads, 0, s>>>(q, k, v, out, spans, heads, kv_heads, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_gemma_gelu(cudaStream_t s, float* gate, const float* up, size_t count) {
    gated_gelu<<<(count + Threads - 1) / Threads, Threads, 0, s>>>(gate, up, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_gemma_residual(cudaStream_t s, float* x, const float* branch,
        size_t count, float scale) {
    residual<<<(count + Threads - 1) / Threads, Threads, 0, s>>>(x, branch, count, scale);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_gemma_capture(cudaStream_t s, const float* x, Bf* out, size_t count) {
    capture<<<(count + Threads - 1) / Threads, Threads, 0, s>>>(x, out, count);
    return cudaPeekAtLastError();
}
