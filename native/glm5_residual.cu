#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
constexpr int Threads = 128;
constexpr int MaxStreams = 8;

__device__ float sum(float v) {
    for (int d = 16; d; d /= 2) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

template<bool Delayed>
__global__ void mix(const float *x, const float *dots, const float *base, const float *scale,
                    float *post, float *comb, half *out, float *next,
                    int streams, int hidden, int iterations, float eps, float rms_eps) {
    const int row = blockIdx.x, t = threadIdx.x;
    const int n = streams * hidden, outputs = streams * (2 + streams);
    const float *r = x + size_t(row) * n;
    __shared__ float warp[Threads / 32], h[MaxStreams], matrix[MaxStreams * MaxStreams];
    __shared__ float rescale;
    float q = 0.f;
    for (int i = t; i < n; i += Threads) q = fmaf(r[i], r[i], q);
    q = sum(q);
    if (t % 32 == 0) warp[t / 32] = q;
    __syncthreads();
    if (t < 32) {
        q = sum(t < Threads / 32 ? warp[t] : 0.f);
        if (!t) rescale = rsqrtf(q / n + rms_eps);
    }
    __syncthreads();
    if (t < outputs) {
        const int kind = t < streams ? 0 : t < 2 * streams ? 1 : 2;
        float value = fmaf(dots[size_t(row) * outputs + t] * rescale, scale[kind], base[t]);
        if (kind == 0) {
            h[t] = 1.f / (1.f + expf(-value)) + eps;
            if constexpr (Delayed) next[size_t(row) * streams + t] = h[t];
        } else if (kind == 1) {
            post[size_t(row) * streams + t - streams] = 2.f / (1.f + expf(-value));
        } else {
            matrix[t - 2 * streams] = value;
        }
    }
    __syncthreads();
    if (t < streams) {
        int start = t * streams;
        float max_logit = -CUDART_INF_F, denom = 0.f;
        for (int j = 0; j < streams; ++j) max_logit = fmaxf(max_logit, matrix[start + j]);
        for (int j = 0; j < streams; ++j) {
            matrix[start + j] = expf(matrix[start + j] - max_logit);
            denom += matrix[start + j];
        }
        for (int j = 0; j < streams; ++j) matrix[start + j] = matrix[start + j] / denom + eps;
    }
    __syncthreads();
    for (int i = 0; i < iterations; ++i) {
        if (i != 0) {
            if (t < streams) {
                float s = eps;
                for (int j = 0; j < streams; ++j) s += matrix[t * streams + j];
                for (int j = 0; j < streams; ++j) matrix[t * streams + j] /= s;
            }
            __syncthreads();
        }
        if (t < streams) {
            float s = eps;
            for (int j = 0; j < streams; ++j) s += matrix[j * streams + t];
            for (int j = 0; j < streams; ++j) matrix[j * streams + t] /= s;
        }
        __syncthreads();
    }
    if (t < streams * streams) comb[size_t(row) * streams * streams + t] = matrix[t];
    if constexpr (!Delayed) {
        for (int d = t; d < hidden; d += Threads) {
            float y = 0.f;
            for (int i = 0; i < streams; ++i) y = fmaf(h[i], r[i * hidden + d], y);
            out[size_t(row) * hidden + d] = __float2half_rn(y);
        }
    }
}

template<typename T>
__global__ void residual(T *x, const T *y, const float *post, const float *comb,
                         int streams, int hidden, int columns) {
    int i = blockIdx.x * Threads + threadIdx.x;
    if (i >= columns) return;
    size_t row = i / hidden;
    T *r = x + row * streams * hidden + i % hidden;
    const float *matrix = comb + row * streams * streams;
    float before[MaxStreams];
    for (int s = 0; s < streams; ++s) before[s] = float(r[s * hidden]);
    for (int d = 0; d < streams; ++d) {
        float v = float(y[i]) * post[row * streams + d];
        for (int s = 0; s < streams; ++s) v = fmaf(before[s], matrix[s * streams + d], v);
        r[d * hidden] = T(v);
    }
}

__global__ void collapse_bf16(const __nv_bfloat16 *x, const float *pre, const float *weight,
                              __nv_bfloat16 *out, int streams, int width, float eps) {
    const int t = threadIdx.x;
    const size_t row = blockIdx.x;
    const auto *r = x + row * streams * width;
    extern __shared__ __nv_bfloat16 collapsed[];
    __shared__ float warp[Threads / 32], inverse;
    float q = 0.f;
    for (int i = t; i < width; i += Threads) {
        float v = 0.f;
        if (pre) {
            for (int s = 0; s < streams; ++s)
                v = fmaf(pre[row * streams + s], __bfloat162float(r[s * width + i]), v);
        } else {
            v = __bfloat162float(r[i]);
        }
        collapsed[i] = __float2bfloat16_rn(v);
        const float rounded = __bfloat162float(collapsed[i]);
        q = fmaf(rounded, rounded, q);
    }
    q = sum(q);
    if (t % 32 == 0) warp[t / 32] = q;
    __syncthreads();
    if (t < 32) {
        q = sum(t < Threads / 32 ? warp[t] : 0.f);
        if (!t) inverse = rsqrtf(q / width + eps);
    }
    __syncthreads();
    for (int i = t; i < width; i += Threads)
        out[row * width + i] = __float2bfloat16_rn(
            (__bfloat162float(collapsed[i]) * inverse) * weight[i]);
}

__global__ void collapse(const float *x, const uint32_t *selected, float *y,
                         int streams, int width, int n) {
    int i = blockIdx.x * Threads + threadIdx.x;
    if (i >= n) return;
    size_t row = selected ? selected[i / width] : i / width;
    const float *r = x + row * streams * width + i % width;
    float total = 0.f;
    for (int s = 0; s < streams; ++s) total += r[s * width];
    y[i] = total / streams;
}

template<bool Half>
__global__ void embeddings(const uint16_t *weight, const uint32_t *ids, void *out,
                           int streams, int hidden, int n, bool bf16) {
    int i = blockIdx.x * Threads + threadIdx.x;
    if (i >= n) return;
    size_t at = size_t(ids[i / (streams * hidden)]) * hidden + i % hidden;
    uint16_t v = weight[at];
    if constexpr (Half) {
        static_cast<half*>(out)[i] = bf16 ? __float2half_rn(__bfloat162float(__ushort_as_bfloat16(v)))
                                          : __ushort_as_half(v);
    } else {
        static_cast<float*>(out)[i] = bf16 ? __bfloat162float(__ushort_as_bfloat16(v))
                                           : __half2float(__ushort_as_half(v));
    }
}

__global__ void embedding_f16(uint16_t *w, size_t n) {
    size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < n)
        w[i] = __half_as_ushort(__float2half_rn(__bfloat162float(__ushort_as_bfloat16(w[i]))));
}

__global__ void swiglu(half *gate, const half *up, int n, float cap) {
    int i = blockIdx.x * Threads + threadIdx.x;
    if (i >= n) return;
    half x = gate[i], u = up[i];
    half g = __hmul(x, hrcp(__hadd(__float2half_rn(1.f), hexp(__hneg(x)))));
    if (cap > 0.f) {
        half hi = __float2half_rn(cap), lo = __hneg(hi);
        g = __hmin(g, hi);
        u = __hmin(__hmax(lo, u), hi);
    }
    gate[i] = __hmul(g, u);
}

__global__ void draft_join(const half *embed, const half *hidden, half *out, int width, int n) {
    int i = blockIdx.x * Threads + threadIdx.x;
    if (i >= n) return;
    int at = i + i / width * width;
    out[at] = embed[i];
    out[at + width] = hidden[i];
}

__global__ void add_f32(float *x, const float *delta, int n) {
    int i = blockIdx.x * Threads + threadIdx.x;
    if (i < n) x[i] += delta[i];
}

__global__ void peer_copy(const float *peer, float *local, size_t count) {
    for (size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
         i < count; i += size_t(gridDim.x) * Threads) {
        local[i] = peer[i];
    }
}
}

extern "C" int ampweave_glm5_mix(cudaStream_t stream, const float *x, const float *dots,
                                  const float *base, const float *scale,
                                  float *post, float *comb, half *out,
                                  int rows, int streams, int width, int iterations, float eps, float rms) {
    mix<false><<<rows, Threads, 0, stream>>>(x, dots, base, scale, post, comb,
                                           out, nullptr, streams, width, iterations, eps, rms);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_residual(cudaStream_t stream, float *x, const float *y, const float *post,
                                       const float *comb, int rows, int streams, int width) {
    int n = rows * width;
    residual<float><<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(
        x, y, post, comb, streams, width, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_mhc(cudaStream_t stream, const float *x, const float *dots,
                                    const float *base, const float *scale, float *post,
                                    float *comb, float *next, int rows, int streams,
                                    int width, int iterations, float eps, float rms) {
    mix<true><<<rows, Threads, 0, stream>>>(x, dots, base, scale, post, comb,
                                          nullptr, next, streams, width, iterations, eps, rms);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_mhc_apply(cudaStream_t stream, __nv_bfloat16 *x,
                                          const __nv_bfloat16 *y, const float *post,
                                          const float *comb, int rows, int streams, int width) {
    const int n = rows * width;
    residual<__nv_bfloat16><<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(
        x, y, post, comb, streams, width, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_mhc_collapse(cudaStream_t stream, const __nv_bfloat16 *x,
                                             const float *pre, const float *weight,
                                             __nv_bfloat16 *out, int rows, int streams,
                                             int width, float eps) {
    collapse_bf16<<<rows, Threads, width * sizeof(__nv_bfloat16), stream>>>(
        x, pre, weight, out, streams, width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_mean(cudaStream_t stream, const float *x, float *out,
                                   int rows, int streams, int width) {
    int n = rows * width;
    collapse<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(x, nullptr, out, streams, width, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_mean_rows(cudaStream_t stream, const float *x,
                                       const uint32_t *selected, float *out,
                                       int rows, int streams, int width) {
    int n = rows * width;
    collapse<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(x, selected, out, streams, width, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_embed(cudaStream_t stream, const uint16_t *w, const uint32_t *ids,
                                   float *out, int rows, int streams, int width, int bf16) {
    int n = rows * streams * width;
    embeddings<false><<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(w, ids, out, streams, width, n, bf16 != 0);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_embed_half(cudaStream_t stream, const uint16_t *w, const uint32_t *ids,
                                        half *out, int rows, int width, int bf16) {
    int n = rows * width;
    embeddings<true><<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(w, ids, out, 1, width, n, bf16 != 0);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_bf16_to_half(cudaStream_t stream, uint16_t *w, size_t n) {
    embedding_f16<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(w, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_swiglu(cudaStream_t stream, half *gate, const half *up,
                                     int rows, int width, float cap) {
    int n = rows * width;
    swiglu<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(gate, up, n, cap);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_draft_join(cudaStream_t stream, const half *embed, const half *hidden,
                                         half *out, int rows, int width) {
    int n = rows * width;
    draft_join<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(embed, hidden, out, width, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_add_f32(cudaStream_t stream, float *x, const float *delta, int n) {
    add_f32<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(x, delta, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_peer_copy(cudaStream_t stream, const float *peer, float *local,
                                        size_t count, int blocks) {
    peer_copy<<<blocks, Threads, 0, stream>>>(peer, local, count);
    return cudaPeekAtLastError();
}
