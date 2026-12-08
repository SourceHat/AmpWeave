#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace {
using Bf = __nv_bfloat16;
constexpr unsigned Threads = 256;

struct Layout {
    uint32_t width, parts, slots, first, stride;
};

__device__ float f32(Bf v) { return __bfloat162float(v); }
__device__ Bf bf(float v) { return __float2bfloat16_rn(v); }

__global__ void combine(const Bf* learned, const Bf* time, Bf* out, size_t n, size_t period) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            i < n; i += size_t(blockDim.x) * gridDim.x)
        out[i] = bf(f32(learned[i % period]) + f32(time[i]));
}

__device__ uint32_t row_slot(const uint32_t* map, Layout l) {
    const uint32_t slot = map ? map[(l.first + blockIdx.x) / l.stride] : 0;
    return slot < l.slots ? slot : 0;
}

__device__ size_t mod_offset(const uint32_t* map, Layout l) {
    return size_t(row_slot(map, l)) * l.parts * l.width;
}

__device__ float block_sum(float sum) {
    __shared__ float partial[Threads / 32];
    for (unsigned d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < Threads / 32; ++i) sum += partial[i];
    return sum;
}

__device__ float inverse_rms(const Bf* row, unsigned width, float epsilon) {
    float sum = 0.f;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        const float value = f32(row[i]);
        sum = __fmaf_rn(value, value, sum);
    }
    return rsqrtf(block_sum(sum) / float(width) + epsilon);
}

// Fused video RMS uses one output rounding. Audio and prompt KV keep the
// intermediate BF16 roundings of the original separate operations.
template<unsigned Mode>
__global__ void transform(const Bf* input, const Bf* mods, const uint32_t* map,
        Bf* output, Layout l, unsigned shift_part, unsigned scale_part) {
    const size_t start = size_t(blockIdx.x) * l.width;
    const size_t offset = mod_offset(map, l);
    const Bf* v = input + start;
    const Bf* shift = mods + offset + size_t(shift_part) * l.width;
    const Bf* scale = mods + offset + size_t(scale_part) * l.width;
    const float inv = Mode == 2 ? 1.f : inverse_rms(v, l.width, 1e-6f);
    for (unsigned i = threadIdx.x; i < l.width; i += blockDim.x) {
        if constexpr (Mode == 0) {
            output[start + i] = bf(__fmaf_rn(f32(v[i]) * inv, 1.f + f32(scale[i]), f32(shift[i])));
        } else {
            const float normalized = Mode == 2 ? f32(v[i]) : f32(bf(f32(v[i]) * inv));
            const float alpha = f32(bf(1.f + f32(scale[i])));
            output[start + i] = bf(f32(bf(normalized * alpha)) + f32(shift[i]));
        }
    }
}

template<bool Fused>
__global__ void residual(Bf* state, const Bf* branch, const Bf* mods, const uint32_t* map,
        Layout l, unsigned part) {
    const size_t start = size_t(blockIdx.x) * l.width;
    const Bf* gate = mods + mod_offset(map, l) + size_t(part) * l.width;
    for (unsigned i = threadIdx.x; i < l.width; i += blockDim.x) {
        const float x = f32(state[start + i]), y = f32(branch[start + i]), a = f32(gate[i]);
        state[start + i] = Fused ? bf(__fmaf_rn(y, a, x)) : bf(x + f32(bf(y * a)));
    }
}

__global__ void norm(const Bf* input, const Bf* weight, Bf* output,
        unsigned width, float epsilon, bool single_round) {
    const size_t start = size_t(blockIdx.x) * width;
    const Bf* row = input + start;
    const float inv = inverse_rms(row, width, epsilon);
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        const float unit = f32(row[i]) * inv;
        output[start + i] = weight ? bf((single_round ? unit : f32(bf(unit))) * f32(weight[i])) : bf(unit);
    }
}

__global__ void head_norm(const Bf* state, const Bf* learned, const Bf* time,
        const uint32_t* map, Bf* out, Layout l) {
    const size_t start = size_t(blockIdx.x) * l.width;
    const Bf* clock = time + size_t(row_slot(map, l)) * l.width;
    const Bf* row = state + start;
    float mean = 0.f;
    for (unsigned i = threadIdx.x; i < l.width; i += blockDim.x) mean += f32(row[i]);
    mean = block_sum(mean) / float(l.width);
    __syncthreads(); // All warps have consumed the mean before reusing the reduction workspace.
    float sq = 0.f;
    for (unsigned i = threadIdx.x; i < l.width; i += blockDim.x) {
        const float centered = f32(row[i]) - mean;
        sq = __fmaf_rn(centered, centered, sq);
    }
    const float inv = rsqrtf(block_sum(sq) / float(l.width) + 1e-6f);
    for (unsigned i = threadIdx.x; i < l.width; i += blockDim.x) {
        const float t = f32(clock[i]);
        const float b = f32(bf(f32(learned[i]) + t));
        const float a = f32(bf(1.f + f32(bf(f32(learned[l.width + i]) + t))));
        const float n = f32(bf((f32(row[i]) - mean) * inv));
        out[start + i] = bf(f32(bf(n * a)) + b);
    }
}

__global__ void gate_heads(Bf* output, const Bf* logits, size_t n, unsigned head_dim) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            i < n; i += size_t(gridDim.x) * blockDim.x) {
        const float p = 1.f / (1.f + expf(-f32(logits[i / head_dim])));
        output[i] = bf(f32(output[i]) * (2.f * f32(bf(p))));
    }
}

__global__ void add(Bf* state, const Bf* update, size_t n) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            i < n; i += size_t(gridDim.x) * blockDim.x)
        state[i] = bf(f32(state[i]) + f32(update[i]));
}

// Short spans fit all scores in one warp. Keep the probability-weighted sum in FP32.
template<int Head>
__global__ void short_attention(const Bf* q, const Bf* k, const Bf* v, Bf* out,
        int keys, int heads, float scale, const float* bias, unsigned mode, unsigned first, unsigned end) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned row = blockIdx.x;
    const size_t query = (size_t(row) * heads + blockIdx.y) * Head;
    const size_t key = size_t(blockIdx.y) * Head;
    __shared__ float p[32], inverse;
    float qr[Head / 32];
    #pragma unroll
    for (int d = 0; d < Head / 32; ++d) qr[d] = f32(q[query + lane + 32 * d]);
    for (int i = warp; i < keys; i += Head / 32) {
        const Bf* source = k + size_t(i) * heads * Head + key;
        float dot = 0.f;
        #pragma unroll
        for (int d = 0; d < Head / 32; ++d) dot = fmaf(qr[d], f32(source[lane + 32 * d]), dot);
        for (int d = 16; d; d >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, d);
        if (lane == 0) {
            float b = 0.f;
            if (mode == 1) b = bias[i];
            else if (mode == 2) b = bias[size_t(row) * keys + i];
            else if (mode == 3) {
                const unsigned col = unsigned(i);
                if (row < first && col >= first && col < end) b = bias[col - first];
                else if (row >= first && row < end && col < first) b = bias[row - first];
            }
            p[i] = fmaf(dot, scale, b);
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float score = lane < keys ? p[lane] : -CUDART_INF_F;
        float maximum = score;
        for (int d = 16; d; d >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, d));
        const float probability = maximum == -CUDART_INF_F ? 0.f : expf(score - maximum);
        float sum = probability;
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        p[lane] = probability;
        if (lane == 0) inverse = sum ? 1.f / sum : 0.f;
    }
    __syncthreads();
    float result = 0.f;
    for (int i = 0; i < keys; ++i) result = fmaf(p[i], f32(v[size_t(i) * heads * Head + key + t]), result);
    out[query + t] = bf(result * inverse);
}

unsigned element_grid(size_t n) {
    const size_t blocks = (n - 1) / Threads + 1;
    return unsigned(blocks < 65535 ? blocks : 65535);
}

bool valid(Layout l, unsigned rows) {
    return l.width && l.parts && l.slots && l.stride && rows && rows <= 2147483647u
        && uint64_t(l.first) + rows <= 4294967296ull;
}

} // namespace

extern "C" int ampweave_ltx_merge_modulation(cudaStream_t s, const Bf* learned,
        const Bf* time, Bf* out, size_t n, size_t period) {
    if (!s || !learned || !time || !out || !n || !period || n % period)
        return cudaErrorInvalidValue;
    combine<<<element_grid(n), Threads, 0, s>>>(learned, time, out, n, period);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_rms(cudaStream_t s, const Bf* in, const Bf* weight,
        Bf* out, unsigned rows, unsigned width, float epsilon, bool single_round) {
    if (!s || !in || !out || !rows || rows > 2147483647u || !width || !(epsilon > 0.f))
        return cudaErrorInvalidValue;
    norm<<<rows, Threads, 0, s>>>(in, weight, out, width, epsilon, single_round);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_output_norm(cudaStream_t s, const Bf* in, const Bf* learned,
        const Bf* time, const uint32_t* map, Bf* out, Layout layout, unsigned rows) {
    if (!s || !in || !learned || !time || !out || layout.parts != 2 || !valid(layout, rows))
        return cudaErrorInvalidValue;
    head_norm<<<rows, Threads, 0, s>>>(in, learned, time, map, out, layout);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_head_gate(cudaStream_t s, Bf* out, const Bf* logits,
        size_t n, unsigned dim) {
    if (!s || !out || !logits || !n || !dim || n % dim) return cudaErrorInvalidValue;
    gate_heads<<<element_grid(n), Threads, 0, s>>>(out, logits, n, dim);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_add(cudaStream_t s, Bf* state, const Bf* update, size_t n) {
    if (!s || !state || !update || !n) return cudaErrorInvalidValue;
    add<<<element_grid(n), Threads, 0, s>>>(state, update, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_short_attention(cudaStream_t s, const Bf* q, const Bf* k,
        const Bf* v, Bf* out, int rows, int keys, int heads, int width,
        const float* bias, unsigned mode, unsigned first, unsigned end) {
    if (rows < 1 || keys < 1 || keys > 32 || heads < 1) return cudaErrorInvalidValue;
    const dim3 grid(rows, heads);
    if (width == 64) short_attention<64><<<grid, 64, 0, s>>>(q, k, v, out, keys, heads, 0.125f, bias, mode, first, end);
    else if (width == 128) short_attention<128><<<grid, 128, 0, s>>>(q, k, v, out, keys, heads, 0.08838834764831845f, bias, mode, first, end);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_adaptive_norm(cudaStream_t s, const Bf* x, const Bf* mods,
        const uint32_t* map, Bf* out, Layout l, unsigned rows, unsigned shift, unsigned scale,
        unsigned mode) {
    if (!s || !x || !mods || !out || !valid(l, rows) || shift >= l.parts || scale >= l.parts || mode > 2)
        return cudaErrorInvalidValue;
    switch (mode) {
        case 0: transform<0><<<rows, Threads, 0, s>>>(x, mods, map, out, l, shift, scale); break;
        case 1: transform<1><<<rows, Threads, 0, s>>>(x, mods, map, out, l, shift, scale); break;
        case 2: transform<2><<<rows, Threads, 0, s>>>(x, mods, map, out, l, shift, scale); break;
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_gated_residual(cudaStream_t s, Bf* state, const Bf* branch,
        const Bf* mods, const uint32_t* map, Layout l, unsigned rows, unsigned part, bool fused) {
    if (!s || !state || !branch || !mods || !valid(l, rows) || part >= l.parts)
        return cudaErrorInvalidValue;
    if (fused)
        residual<true><<<rows, Threads, 0, s>>>(state, branch, mods, map, l, part);
    else
        residual<false><<<rows, Threads, 0, s>>>(state, branch, mods, map, l, part);
    return cudaPeekAtLastError();
}
