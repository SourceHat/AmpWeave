#include "inkling.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <type_traits>

namespace {
using Bf = __nv_bfloat16;
namespace wmma = nvcuda::wmma;
constexpr int D = 128, ScaleGroup = 32, Keys = 32, DecodeQueries = 8, PrefillQueries = 32, Page = 256;
#ifdef AMPWEAVE_Q8_REG_PREFILL
constexpr bool RegisterPrefill = true;
#else
constexpr bool RegisterPrefill = false;
#endif
#ifdef AMPWEAVE_Q8_PAD_VALUES
constexpr bool PaddedPrefill = true;
#else
constexpr bool PaddedPrefill = false;
#endif

__device__ int physical(int pos, int window, const int *pages) {
    return window ? pos % window : pages[pos / Page] * Page + pos % Page;
}

__global__ void pack(const Bf *key, const Bf *value, InklingQ8 out, int count) {
    int lane = threadIdx.x % 32;
    int group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (group >= count) return;
    size_t i = size_t(group) * ScaleGroup + lane;
    for (int v = 0; v < 2; ++v) {
        float x = __bfloat162float((v ? value : key)[i]);
        float a = fabsf(x);
        for (int d = 16; d; d /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, d));
        __half s = __float2half_rn(a == 0 ? 1.f : fmaxf(a / 127.f, 0x1p-24f));
        if (!lane) static_cast<__half *>(v ? out.value_scale : out.key_scale)[group] = s;
        static_cast<int8_t *>(v ? out.value : out.key)[i] =
            int8_t(max(-127, min(127, __float2int_rn(x / __half2float(s)))));
    }
}

constexpr float H32Norm = 0.17677669529663688f;

// One warp rotates and writes each packed group directly to its physical page.
template<int Bits>
__global__ void pack_rotated_paged(const half *key, const half *value, InklingQ8 out,
    const int *pages, int base, int width, int count) {
    static_assert(Bits == 6 || Bits == 8);
    const int lane = threadIdx.x % 32;
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (group >= count) return;
    const size_t src = size_t(group) * ScaleGroup + lane;
    const int pos = base + group / (width / ScaleGroup);
    const size_t dst = size_t(physical(pos, 0, pages)) * width + src % width;
    for (int v = 0; v < 2; ++v) {
        float x = __half2float((v ? value : key)[src]);
        for (int bit = 1; bit < 32; bit <<= 1) {
            const float peer = __shfl_xor_sync(0xffffffff, x, bit);
            x = (lane & bit) ? peer - x : x + peer;
        }
        x *= H32Norm;
        float scale = fabsf(x) + 1e-10f;
        for (int bit = 16; bit; bit >>= 1)
            scale = fmaxf(scale, __shfl_xor_sync(0xffffffff, scale, bit));
        constexpr int Mid = 1 << (Bits - 1);
        const int word = max(0, min(2 * Mid - 1,
            __float2int_rd(fmaf(x * (1.f / scale), float(Mid), float(Mid)))));
        auto *plane = v ? out.value : out.key;
        if constexpr (Bits == 8) {
            static_cast<uint8_t *>(plane)[dst] = uint8_t(word);
        } else {
            auto *group_words = static_cast<uint32_t *>(plane) + (dst / ScaleGroup) * 6;
            uint32_t upper = uint32_t(word >> 2) << ((lane & 7) * 4);
            uint32_t lower = uint32_t(word & 3) << ((lane & 15) * 2);
            #pragma unroll
            for (int bit = 1; bit < 16; bit <<= 1) {
                if (bit < 8) upper |= __shfl_xor_sync(0xffffffffu, upper, bit);
                lower |= __shfl_xor_sync(0xffffffffu, lower, bit);
            }
            if (!(lane & 7)) group_words[lane / 8] = upper;
            if (!(lane & 15)) group_words[4 + lane / 16] = lower;
        }
        if (lane == 0)
            static_cast<half *>(v ? out.value_scale : out.key_scale)[dst / ScaleGroup] =
                __float2half_rn(scale);
    }
}

template<int Mid = 128>
__device__ __forceinline__ void rotate4_local(uint32_t q, float scale, float *x) {
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        x[i] = (float(uint8_t(q >> (8 * i))) - (Mid - .5f)) * (scale * H32Norm / Mid);
    const float a = x[0] + x[1], b = x[0] - x[1];
    const float c = x[2] + x[3], d = x[2] - x[3];
    x[0] = a + c;
    x[1] = b + d;
    x[2] = a - c;
    x[3] = b - d;
}

__device__ __forceinline__ uint32_t load_q6_codes4(const void *data, size_t idx) {
    const auto *packed = static_cast<const uint32_t *>(data) + (idx / ScaleGroup) * 6;
    const unsigned d = unsigned(idx % ScaleGroup);
    const uint32_t hi = __ldg(packed + d / 8) >> ((d & 7) * 4);
    const uint32_t lo = __ldg(packed + 4 + d / 16) >> ((d & 15) * 2);
    uint32_t codes = 0;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        codes |= ((((hi >> (4 * j)) & 15u) << 2) | ((lo >> (2 * j)) & 3u)) << (8 * j);
    return codes;
}

template<int Mid = 128>
__device__ void unpack_rotated4(uint32_t q, float scale, half *dst) {
    float x[4];
    rotate4_local<Mid>(q, scale, x);
    // Eight adjacent threads own a 32-value group. Each warp stays within
    // one key, so a short final tile never partially masks these shuffles.
    #pragma unroll
    for (int bit = 1; bit <= 4; bit <<= 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = __shfl_xor_sync(0xffffffff, x[i], bit);
            x[i] = (threadIdx.x & bit) ? peer - x[i] : x[i] + peer;
        }
    }
    auto *out = reinterpret_cast<half2 *>(dst);
    out[0] = __floats2half2_rn(x[0], x[1]);
    out[1] = __floats2half2_rn(x[2], x[3]);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
__device__ __forceinline__ uint32_t half_pair_bits(float a, float b) {
    const __half2_raw pair = __floats2half2_rn(a, b);
    return uint32_t(pair.x) | (uint32_t(pair.y) << 16);
}

__device__ __forceinline__ void load_rotated16(const void *q, const void *scales,
        size_t idx, half *dst, unsigned mask) {
    const auto packed = __ldg(reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(q) + idx));
    const float scale = __half2float(static_cast<const half *>(scales)[idx / ScaleGroup]);
    float x[16];
    rotate4_local(packed.x, scale, x);
    rotate4_local(packed.y, scale, x + 4);
    rotate4_local(packed.z, scale, x + 8);
    rotate4_local(packed.w, scale, x + 12);
    // Keep the fourth butterfly in the same lane, in the original FP32 order.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 16; j += 8) {
            const float a = x[j + i], b = x[j + i + 4];
            x[j + i] = __fadd_rn(a, b);
            x[j + i + 4] = __fsub_rn(a, b);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = x[i], b = x[i + 8];
        x[i] = __fadd_rn(a, b);
        x[i + 8] = __fsub_rn(a, b);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float peer = __shfl_xor_sync(mask, x[i], 1);
        x[i] = (threadIdx.x & 1) ? peer - x[i] : x[i] + peer;
    }
    auto *out = reinterpret_cast<uint4 *>(dst);
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        out[i] = make_uint4(half_pair_bits(x[8 * i], x[8 * i + 1]),
            half_pair_bits(x[8 * i + 2], x[8 * i + 3]), half_pair_bits(x[8 * i + 4], x[8 * i + 5]),
            half_pair_bits(x[8 * i + 6], x[8 * i + 7]));
}
#endif

template<typename T>
__device__ float q8_float(T x) {
    if constexpr (std::is_same_v<T, half>) return __half2float(x);
    else return __bfloat162float(x);
}

template<typename T>
__device__ T q8_word(float x) {
    if constexpr (std::is_same_v<T, half>) return __float2half_rn(x);
    else return __float2bfloat16_rn(x);
}

struct PooledSelection {
    const uint64_t *winners;
    int blocks, group_shift;
    bool fixed_order;
};

constexpr int pool_shift(int group) {
    return group == 4 ? 2 : group == 8 ? 3 : 1;
}

struct HalfWindow {
    const half *key, *value;
    int first, rows;
    const unsigned *pools = nullptr;
    const unsigned *hits = nullptr;
    unsigned threshold = 0;
};

enum class Window { None, Partial, Complete, SelectedPools };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
__device__ __forceinline__ void copy_cached_half16(half *dst, const half *src, bool valid) {
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(address), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template<int Stride>
__device__ __forceinline__ void load_score_query(const half *query, uint2 (&words)[16],
        int warp, int lane) {
    if (warp >= 2) return;
    const auto b = static_cast<unsigned>(__cvta_generic_to_shared(
        query + (lane % 8) * Stride + 8 * (lane / 8 % 2)));
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(words[i].x), "=r"(words[i].y) : "r"(b + 32 * i) : "memory");
    }
}

template<int Stride, bool ReuseQuery = false>
__device__ __forceinline__ void score_cached_half(const half *query, const half *key,
        float *scores, int warp, int lane, const uint2* words = nullptr) {
    if (warp >= 2) return;
    // Each warp computes K*Q^T for 16 keys and the same eight queries.
    const auto a = static_cast<unsigned>(__cvta_generic_to_shared(
        key + (16 * warp + lane % 16) * Stride + 8 * (lane / 16)));
    const auto b = static_cast<unsigned>(__cvta_generic_to_shared(
        query + (lane % 8) * Stride + 8 * (lane / 8 % 2)));
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll
    for (int d = 0; d < 256; d += 16) {
        unsigned a0, a1, a2, a3, b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a + 2 * d) : "memory");
        if constexpr (ReuseQuery) {
            b0 = words[d / 16].x;
            b1 = words[d / 16].y;
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(b0), "=r"(b1) : "r"(b + 2 * d) : "memory");
        }
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    const int j = warp * 16 + lane / 4, i = (lane % 4) * 2;
    scores[i * Keys + j] = c0;
    scores[(i + 1) * Keys + j] = c1;
    scores[i * Keys + j + 8] = c2;
    scores[(i + 1) * Keys + j + 8] = c3;
}

template<int Stride, int Tiles>
__device__ __forceinline__ void accumulate_cached_value(const half *v, const half *p,
        const float *factor, float4 (&sums)[Tiles], int warp, int lane) {
    const int head = 2 * (lane & 3);
    const float f0 = factor[head], f1 = factor[head + 1];
    #pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        auto &c = sums[tile];
        c.x *= f0; c.y *= f1; c.z *= f0; c.w *= f1;
    }
    const auto probabilities = static_cast<unsigned>(__cvta_generic_to_shared(
        p + (lane % 8) * Keys + 8 * (lane / 8 % 2)));
    const auto values = static_cast<unsigned>(__cvta_generic_to_shared(
        v + (lane % 8 + 8 * (lane / 16)) * Stride + 8 * (lane / 8 % 2) + 16 * warp));
    // V^T * P^T; every output still accumulates its two K16 slices in order.
    #pragma unroll
    for (int k = 0; k < Keys; k += 16) {
        unsigned b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(b0), "=r"(b1) : "r"(probabilities + 2 * k) : "memory");
        #pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            unsigned a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(values + 2 * (k * Stride + tile * 64)) : "memory");
            auto &c = sums[tile];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
}
#endif

struct DecodeSplits {
    int rows[4];
};

__host__ __device__ int qsa_splits(int keys, int cap) {
    const int count = (keys + 2 * Keys - 1) / (2 * Keys);
    return count < cap ? count : cap;
}

// Fixed splits can end before their nominal count when the last key
// pushes the span up to another whole tile.
__device__ __forceinline__ int nonempty_qsa_splits(int keys, int splits) {
    const int tiles = (keys + Keys - 1) / Keys;
    if (tiles <= splits) return tiles;
    if (tiles <= 2 * splits) return (tiles + 1) / 2;
    if (tiles <= 3 * splits) return (tiles + 2) / 3;
    const int span = (tiles + splits - 1) / splits;
    return (tiles + span - 1) / span;
}

__device__ int selected_keys(PooledSelection s, int visible) {
    const int full = visible >> s.group_shift;
    const int tail = visible & ((1 << s.group_shift) - 1);
    return (min(full, s.blocks) << s.group_shift) + tail;
}

__device__ int selected_token(PooledSelection s, int row, int visible, int index) {
    const int full = visible >> s.group_shift;
    if (full <= s.blocks) return index;
    const int first_tail = s.blocks << s.group_shift;
    if (index >= first_tail) return (full << s.group_shift) + (index - first_tail);
    const auto pool = UINT32_MAX - uint32_t(s.winners[size_t(row) * s.blocks + (index >> s.group_shift)]);
    return (pool << s.group_shift) + (index & ((1 << s.group_shift) - 1));
}

template<int TileQueries, bool RequestedRegisters = false, bool RequestedPadding = false,
         int HeadDim = D, int ValueDim = HeadDim, typename T = Bf, bool HeadSinks = false,
         bool Selected = false, bool Rotated = false, bool Partitioned = false, bool DecodeRows = false,
         bool NarrowSelection = false, Window Cached = Window::None, bool WarpCopy = false,
         bool Grouped = false, bool PackedQ6 = false>
__global__ void attend(const T *query, const T *relative, const T *sink,
    InklingQ8 old, InklingQ8 pending, const int *pages, T *output, float *partials,
    float *maxima, float *denom, InklingAttention a, PooledSelection selection = {},
    int partition_keys = 0, DecodeSplits decode = {}, HalfWindow window = {}, int group_log2 = 0) {
#include "inkling_attention_scan.cuh"
}

#define AMPWEAVE_QSA_BUNDLED
template<int TileQueries, bool RequestedRegisters = false, bool RequestedPadding = false,
         int HeadDim = D, int ValueDim = HeadDim, typename T = Bf, bool HeadSinks = false,
         bool Selected = false, bool Rotated = false, bool Partitioned = false, bool DecodeRows = false,
         bool NarrowSelection = false, Window Cached = Window::None, bool WarpCopy = false, bool Grouped = false, int SplitBundle = 4>
__global__ void attend_bundled(const T *query, const T *relative, const T *sink,
    InklingQ8 old, InklingQ8 pending, const int *pages, T *output, float *partials,
    float *maxima, float *denom, InklingAttention a, PooledSelection selection = {},
    int partition_keys = 0, DecodeSplits decode = {}, HalfWindow window = {}, int group_log2 = 0) {
    constexpr bool PackedQ6 = false;
#include "inkling_attention_scan.cuh"
}
#undef AMPWEAVE_QSA_BUNDLED

template<int D, typename T = Bf, bool FixedSelection = false, bool DecodeRows = false,
         bool ParallelSplit = false, bool SkipEmpty = false>
__global__ void combine(const float *partial, const float *maxima, const float *denom,
                         T *out, int splits, int rows, InklingAttention a = {}, PooledSelection s = {},
                         DecodeSplits decode = {}) {
    int row = blockIdx.x, d = threadIdx.x;
    bool skipped = false;
    if constexpr (FixedSelection) {
        const int keys = selected_keys(s, a.base + row / a.q_heads + 1);
        splits = qsa_splits(keys, splits);
        if (splits == 1) return;  // The first kernel already wrote this row.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
        if constexpr (SkipEmpty) {
            const int active = nonempty_qsa_splits(keys, splits);
            skipped = active < splits;
            splits = active;
        }
#endif
    }
    if constexpr (DecodeRows) {
        splits = decode.rows[row / a.q_heads];
        if (splits == 1) return;
    }
    __shared__ float factors[256], inv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    constexpr bool Parallel = ParallelSplit;
#else
    constexpr bool Parallel = false;
#endif
    if constexpr (Parallel) {
        __shared__ float masses[32];
        if (d < 32) {
            const size_t i = size_t(d) * rows + row;
            const float maximum = d < splits ? maxima[i] : -INFINITY;
            float best = maximum;
            for (int offset = 16; offset; offset /= 2)
                best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, offset));
            if (best == -INFINITY) best = 0.f;
            if (d < splits) {
                factors[d] = expf(maximum - best);
                masses[d] = denom[i];
            }
            __syncwarp();
            // Keep the same ordered FP32 fold as the serial preparation.
            if (d == 0) {
                float mass = 0.f;
                for (int s = 0; s < splits; ++s)
                    mass = fmaf(factors[s], masses[s], mass);
                inv = mass > 0.f ? 1.f / mass : 0.f;
            }
        }
    } else if (d == 0) {
        float best = -INFINITY;
        for (int s = 0; s < splits; ++s) best = fmaxf(best, maxima[size_t(s) * rows + row]);
        if (best == -INFINITY) best = 0;
        float mass = 0;
        for (int s = 0; s < splits; ++s) {
            size_t i = size_t(s) * rows + row;
            factors[s] = expf(maxima[i] - best);
            mass = fmaf(factors[s], denom[i], mass);
        }
        inv = mass > 0 ? 1.f / mass : 0.f;
    }
    __syncthreads();
    float result = 0;
    for (int s = 0; s < splits; ++s)
        result = fmaf(factors[s], partial[(size_t(s) * rows + row) * D + d], result);
    // The old zero contribution canonicalized a negative zero.
    if (skipped) result = __fadd_rn(result, 0.f);
    out[size_t(row) * D + d] = q8_word<T>(result * inv);
}

template<int D>
__global__ void commit(InklingQ8 cache, InklingQ8 pending, const int *pages,
                       int rows, int kv_heads, int base, int window, const int *position) {
    if (position) base = *position;
    int row = blockIdx.y;
    if (window && row + window < rows) return;
    int dest = physical(base + row, window, pages);
    int width = kv_heads * D;
    for (int x = (blockIdx.x * blockDim.x + threadIdx.x) * 4; x < width; x += blockDim.x * gridDim.x * 4) {
        size_t src = size_t(row) * width + x, dst = size_t(dest) * width + x;
        *reinterpret_cast<uint32_t *>(static_cast<int8_t *>(cache.key) + dst) =
            *reinterpret_cast<const uint32_t *>(static_cast<const int8_t *>(pending.key) + src);
        *reinterpret_cast<uint32_t *>(static_cast<int8_t *>(cache.value) + dst) =
            *reinterpret_cast<const uint32_t *>(static_cast<const int8_t *>(pending.value) + src);
        if (!(x % ScaleGroup)) {
            static_cast<__half *>(cache.key_scale)[dst / ScaleGroup] =
                static_cast<const __half *>(pending.key_scale)[src / ScaleGroup];
            static_cast<__half *>(cache.value_scale)[dst / ScaleGroup] =
                static_cast<const __half *>(pending.value_scale)[src / ScaleGroup];
        }
    }
}

constexpr int MiMoKey = 192, MiMoValue = 128;

__global__ void mimo_rope(half* query, half* key, const float* inverse_freq,
        int base, int q_heads, int kv_heads, int half_rotary) {
    const int head = blockIdx.x, row = blockIdx.y, pair = threadIdx.x;
    const bool is_q = head < q_heads;
    const size_t index = is_q ? size_t(row) * q_heads + head
                             : size_t(row) * kv_heads + head - q_heads;
    auto* values = (is_q ? query : key) + index * MiMoKey;
    const float first = __half2float(values[pair]);
    const float second = __half2float(values[pair + half_rotary]);
    float sine, cosine;
    sincosf(float(base + row) * inverse_freq[pair], &sine, &cosine);
    values[pair] = __float2half_rn(first * cosine - second * sine);
    values[pair + half_rotary] = __float2half_rn(second * cosine + first * sine);
}

__global__ void pack_mimo(const half* key, const half* value, InklingQ8 out,
        int heads, int value_stride) {
    const int lane = threadIdx.x % 32;
    const int head = blockIdx.x, row = blockIdx.y;
    const int group = threadIdx.x / 32;
    const bool is_key = group < MiMoKey / ScaleGroup;
    const int d = (is_key ? group : group - MiMoKey / ScaleGroup) * ScaleGroup + lane;
    const size_t item = size_t(row) * heads + head;
    const float x = __half2float(is_key ? key[item * MiMoKey + d] : value[item * value_stride + d]);
    float maximum = fabsf(x);
    for (int k = 16; k; k /= 2) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, k));
    const half scale = __float2half_rn(maximum == 0 ? 1.f : fmaxf(maximum / 127.f, 0x1p-24f));
    const size_t index = item * (is_key ? MiMoKey : MiMoValue) + d;
    auto* codes = static_cast<int8_t*>(is_key ? out.key : out.value);
    auto* scales = static_cast<half*>(is_key ? out.key_scale : out.value_scale);
    if (!lane) scales[index / ScaleGroup] = scale;
    codes[index] = int8_t(max(-127, min(127, __float2int_rn(x / __half2float(scale)))));
}

__global__ void commit_mimo(InklingQ8 target, InklingQ8 pending, const int* pages,
        int rows, int heads, int base, int window) {
    const int row = blockIdx.y;
    if (window && row + window < rows) return;
    const int dest = physical(base + row, window, pages);
    constexpr int H = MiMoKey + MiMoValue;
    for (int x = 4 * (blockIdx.x * blockDim.x + threadIdx.x); x < heads * H;
         x += 4 * blockDim.x * gridDim.x) {
        const bool is_key = x < heads * MiMoKey;
        const int width = heads * (is_key ? MiMoKey : MiMoValue);
        const int d = is_key ? x : x - heads * MiMoKey;
        const size_t from = size_t(row) * width + d, to = size_t(dest) * width + d;
        const auto* values = static_cast<const int8_t*>(is_key ? pending.key : pending.value);
        auto* out = static_cast<int8_t*>(is_key ? target.key : target.value);
        *reinterpret_cast<uint32_t*>(out + to) = *reinterpret_cast<const uint32_t*>(values + from);
        if (d % ScaleGroup == 0) {
            const auto* scales = static_cast<const half*>(is_key ? pending.key_scale : pending.value_scale);
            auto* out_scales = static_cast<half*>(is_key ? target.key_scale : target.value_scale);
            out_scales[to / ScaleGroup] = scales[from / ScaleGroup];
        }
    }
}
}

extern "C" int ampweave_inkling_q8_pack(void *raw, const void *key, const void *value,
    const InklingQ8 *pending, int rows, int kv_heads) {
    if (!pending || rows < 1 || rows > 4096 || kv_heads < 1 || kv_heads > 64) return cudaErrorInvalidValue;
    int groups = rows * kv_heads * (D / ScaleGroup);
    pack<<<(groups + 3) / 4, 128, 0, static_cast<cudaStream_t>(raw)>>>(
        static_cast<const Bf *>(key), static_cast<const Bf *>(value), *pending, groups);
    return cudaGetLastError();
}

template<bool Partitioned>
static int launch_inkling_q8_attention(void *raw, const void *query, const void *relative,
    const void *sink, const InklingQ8 *old, const InklingQ8 *pending, const int32_t *pages,
    void *output, float *partial, float *maxima, float *denom, const InklingAttention *shape, int partition_keys) {
    if (!shape || !old || !pending) return cudaErrorInvalidValue;
    auto a = *shape;
    if (a.rows < 1 || a.rows > 4096 || a.kv_heads < 1 || a.kv_heads > 64 ||
        a.q_heads < a.kv_heads || a.q_heads % a.kv_heads || a.q_heads > a.kv_heads * DecodeQueries ||
        a.base < 0 || a.base > 2097152 || a.window < 0 || (!a.window && !pages) ||
        a.relative_extent < 0 || (a.relative_extent && !relative) || a.splits < 1 || a.splits > 256 ||
        ((a.splits > 1 || Partitioned) && (!partial || !maxima || !denom))) return cudaErrorInvalidValue;
    if constexpr (Partitioned) {
        const int tile = a.rows >= 16 ? PrefillQueries : DecodeQueries;
        const int heads = a.q_heads / a.kv_heads;
        const int query_span = min(a.rows, (tile + 2 * heads - 2) / heads);
        if (partition_keys < Keys || partition_keys > 2097152 || partition_keys % Keys
            || a.window > 2097152) return cudaErrorInvalidValue;
        const int keys = a.window ? a.window + query_span + partition_keys - 2 : a.base + a.rows;
        if (a.splits < (keys + partition_keys - 1) / partition_keys) return cudaErrorInvalidValue;
    }
    auto stream = static_cast<cudaStream_t>(raw);
    int queries = a.rows * (a.q_heads / a.kv_heads);
    auto q = static_cast<const Bf *>(query);
    auto r = static_cast<const Bf *>(relative);
    auto s = static_cast<const Bf *>(sink);
    auto o = static_cast<Bf *>(output);
    if (a.rows >= 16) {
        dim3 blocks((queries + PrefillQueries - 1) / PrefillQueries, a.kv_heads, a.splits);
        if constexpr (Partitioned)
            attend<PrefillQueries, false, false, D, D, Bf, false, false, false, true><<<blocks, 128, 0, stream>>>(
                q,r,s,*old,*pending,pages,o,partial,maxima,denom,a,{},partition_keys);
        else if (!a.window && (RegisterPrefill || PaddedPrefill))
            attend<PrefillQueries, RegisterPrefill, PaddedPrefill><<<blocks, 128, 0, stream>>>(
                q,r,s,*old,*pending,pages,o,partial,maxima,denom,a);
        else
            attend<PrefillQueries><<<blocks, 128, 0, stream>>>(
                q,r,s,*old,*pending,pages,o,partial,maxima,denom,a);
    } else if constexpr (Partitioned) {
        attend<DecodeQueries, false, false, D, D, Bf, false, false, false, true>
            <<<dim3((queries + DecodeQueries - 1) / DecodeQueries, a.kv_heads, a.splits), 128, 0, stream>>>(
            q,r,s,*old,*pending,pages,o,partial,maxima,denom,a,{},partition_keys);
    } else {
        attend<DecodeQueries><<<dim3((queries + DecodeQueries - 1) / DecodeQueries, a.kv_heads, a.splits), 128, 0, stream>>>(
            q,r,s,*old,*pending,pages,o,partial,maxima,denom,a);
    }
    auto code = cudaGetLastError();
    if (code != cudaSuccess || (a.splits == 1 && !Partitioned)) return code;
    combine<D><<<a.rows * a.q_heads, D, 0, stream>>>(partial, maxima, denom, static_cast<Bf *>(output), a.splits, a.rows * a.q_heads);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_q8_attention(void *raw, const void *query, const void *relative,
    const void *sink, const InklingQ8 *old, const InklingQ8 *pending, const int32_t *pages,
    void *output, float *partial, float *maxima, float *denom, const InklingAttention *shape) {
    return launch_inkling_q8_attention<false>(
        raw, query, relative, sink, old, pending, pages, output, partial, maxima, denom, shape, 0);
}

extern "C" int ampweave_inkling_q8_attention_partitioned(void *raw, const void *query,
    const void *relative, const void *sink, const InklingQ8 *old, const InklingQ8 *pending,
    const int32_t *pages, void *output, float *partial, float *maxima, float *denom,
    const InklingAttention *shape, int partition_keys) {
    if (!partition_keys) {
        return ampweave_inkling_q8_attention(
            raw, query, relative, sink, old, pending, pages, output, partial, maxima, denom, shape);
    }
    return launch_inkling_q8_attention<true>(raw, query, relative, sink, old, pending,
        pages, output, partial, maxima, denom, shape, partition_keys);
}

extern "C" int ampweave_inkling_q8_commit(void *raw, const InklingQ8 *old, const InklingQ8 *pending,
    const int32_t *pages, int rows, int kv_heads, int base, int window, const int32_t *position) {
    if (!old || !pending || rows < 1 || rows > 4096 || kv_heads < 1 || kv_heads > 64 ||
        base < 0 || base > 2097152 || window < 0 || (!window && !pages)) return cudaErrorInvalidValue;
    commit<D><<<dim3((kv_heads + 3) / 4, rows), 128, 0, static_cast<cudaStream_t>(raw)>>>(
        *old, *pending, pages, rows, kv_heads, base, window, position);
    return cudaGetLastError();
}

template<int Dim>
static int paged_decode_rows(cudaStream_t stream, const Bf *q, const Bf *k, const Bf *v,
    InklingQ8 cache, InklingQ8 pending, const int32_t *pages, Bf *out,
    float *partial, float *maxima, float *denom, InklingAttention a, DecodeSplits splits) {
    const int groups = a.rows * a.kv_heads * (Dim / ScaleGroup);
    pack<<<(groups + 3) / 4, 128, 0, stream>>>(k, v, pending, groups);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    attend<DecodeQueries, false, false, Dim, Dim, Bf, false, false, false, false, true>
        <<<dim3(a.rows, a.kv_heads, a.splits), 128, 0, stream>>>(
            q, nullptr, nullptr, cache, pending, pages, out, partial, maxima, denom, a, {}, 0, splits);
    error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    if (a.splits > 1) {
        combine<Dim, Bf, false, true><<<a.rows * a.q_heads, Dim, 0, stream>>>(
            partial, maxima, denom, out, a.splits, a.rows * a.q_heads, a, {}, splits);
        error = cudaGetLastError();
        if (error != cudaSuccess) return error;
    }
    constexpr int heads = 512 / Dim;
    commit<Dim><<<dim3((a.kv_heads + heads - 1) / heads, a.rows), 128, 0, stream>>>(
        cache, pending, pages, a.rows, a.kv_heads, a.base, 0, a.position);
    return cudaGetLastError();
}

extern "C" int ampweave_paged_q8(void *raw, const void *q, const void *k, const void *v,
    const InklingQ8 *old, const InklingQ8 *pending, const int32_t *pages, void *output,
    float *partial, float *maxima, float *denom, const InklingAttention *shape, int head_dim,
    const int *decode_splits) {
    if (!raw || !q || !k || !v || !old || !pending || !pages || !output || !shape ||
        (head_dim != 128 && head_dim != 256))
        return cudaErrorInvalidValue;
    auto a = *shape;
    if (a.rows < 1 || a.rows > 4096 || a.kv_heads < 1 || a.kv_heads > 64 ||
        a.q_heads < a.kv_heads || a.q_heads % a.kv_heads || a.q_heads > a.kv_heads * DecodeQueries ||
        a.base < 0 || a.base > 2097152 || a.window != 0 || a.relative_extent != 0 ||
        a.splits < 1 || a.splits > 256 || (a.splits > 1 && (!partial || !maxima || !denom)))
        return cudaErrorInvalidValue;
    if (decode_splits) {
        if (a.rows > 4 || a.position) return cudaErrorInvalidValue;
        DecodeSplits splits{};
        for (int i = 0; i < a.rows; ++i) {
            const auto n = decode_splits[i];
            if (n < 1 || n > a.splits) return cudaErrorInvalidValue;
            splits.rows[i] = n;
        }
        const auto stream = static_cast<cudaStream_t>(raw);
        const auto *query = static_cast<const Bf *>(q), *key = static_cast<const Bf *>(k),
                   *value = static_cast<const Bf *>(v);
        auto *out = static_cast<Bf *>(output);
        return head_dim == 128
            ? paged_decode_rows<128>(stream, query, key, value, *old, *pending, pages,
                                    out, partial, maxima, denom, a, splits)
            : paged_decode_rows<256>(stream, query, key, value, *old, *pending, pages,
                                    out, partial, maxima, denom, a, splits);
    }
    if (head_dim == 128) {
        auto code = ampweave_inkling_q8_pack(raw, k, v, pending, a.rows, a.kv_heads);
        if (code) return code;
        code = ampweave_inkling_q8_attention(raw, q, nullptr, nullptr, old, pending, pages, output,
            partial, maxima, denom, &a);
        if (code) return code;
        return ampweave_inkling_q8_commit(raw, old, pending, pages, a.rows, a.kv_heads,
            a.base, 0, a.position);
    }
    auto stream = static_cast<cudaStream_t>(raw);
    const int groups = a.rows * a.kv_heads * (256 / ScaleGroup);
    auto query = static_cast<const Bf *>(q);
    auto result = static_cast<Bf *>(output);
    pack<<<(groups + 3) / 4, 128, 0, stream>>>(
        static_cast<const Bf *>(k), static_cast<const Bf *>(v), *pending, groups);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    const int queries = a.rows * (a.q_heads / a.kv_heads);
    if (a.rows >= 8) {
        // 16x16 with register accumulation keeps the 256-wide tiles below 48 KiB of shared memory.
        attend<16, true, false, 256, 256, Bf><<<dim3((queries + 15) / 16, a.kv_heads, a.splits), 128, 0, stream>>>(
            query, nullptr, nullptr, *old, *pending, pages, result, partial, maxima, denom, a);
    } else {
        attend<DecodeQueries, false, false, 256, 256, Bf><<<dim3((queries + 7) / 8, a.kv_heads, a.splits), 128, 0, stream>>>(
            query, nullptr, nullptr, *old, *pending, pages, result, partial, maxima, denom, a);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    if (a.splits > 1) {
        combine<256><<<a.rows * a.q_heads, 256, 0, stream>>>(partial, maxima, denom, result,
            a.splits, a.rows * a.q_heads);
        error = cudaGetLastError();
        if (error != cudaSuccess) return error;
    }
    commit<256><<<dim3((a.kv_heads + 1) / 2, a.rows), 128, 0, stream>>>(
        *old, *pending, pages, a.rows, a.kv_heads, a.base, 0, a.position);
    return cudaGetLastError();
}

namespace {
template<typename Position>
__device__ void decode_logical_kv(InklingQ8 cache, const int32_t *pages,
        half *key, half *value, size_t words, Position position) {
    constexpr int Width = 2 * 256;
    const int t = blockDim.x * blockIdx.x + threadIdx.x, threads = blockDim.x * gridDim.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    if (uintptr_t(key) % 16 == 0) {
        for (size_t i = 16 * t; i < words; i += 16 * threads) {
            const int token = physical(position(int(i / Width)), 0, pages);
            const size_t src = size_t(token) * Width + i % Width;
            load_rotated16(cache.key, cache.key_scale, src, key + i, 0xffffffffu);
            load_rotated16(cache.value, cache.value_scale, src, value + i, 0xffffffffu);
        }
        return;
    }
#endif
    for (size_t i = 4 * t; i < words; i += 4 * threads) {
        const int token = physical(position(int(i / Width)), 0, pages);
        const size_t src = size_t(token) * Width + i % Width;
        const auto kk = __ldg(reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(cache.key) + src));
        const auto vv = __ldg(reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(cache.value) + src));
        const auto sk = __half2float(static_cast<const half *>(cache.key_scale)[src / ScaleGroup]);
        const auto sv = __half2float(static_cast<const half *>(cache.value_scale)[src / ScaleGroup]);
        unpack_rotated4(kk, sk, key + i);
        unpack_rotated4(vv, sv, value + i);
    }
}

__global__ void decode_half_window(InklingQ8 cache, const int32_t *pages,
        half *key, half *value, int first, int words) {
    decode_logical_kv(cache, pages, key, value, words, [=](int row) { return first + row; });
}

template<Window Cached, bool WarpCopy = false>
int rotated_qsa_fixed(cudaStream_t stream, const half *q, InklingQ8 cache, const int32_t *pages,
        half *out, float *partial, float *maxima, float *denom, InklingAttention a,
        PooledSelection selection, HalfWindow window = {}) {
    // Use smaller groups for scattered selected pools. Keep the original
    // grid for short or unaligned windows, where neighboring rows share more keys.
    constexpr bool CachedTile = Cached == Window::Complete ||
        (Cached == Window::Partial && WarpCopy) || (Cached == Window::SelectedPools && WarpCopy);
    constexpr int shift = Cached == Window::SelectedPools ? 4 : 5;
    constexpr int width = 1 << shift;
    bool bundled = false;
    if constexpr (CachedTile) {
        if (a.rows >= 64 && a.splits > 1) {
            // Fewer CTAs reuse Q; the four logical splits still write their original slots.
            const int groups = (a.splits + 3) / 4;
            if (a.base >= 8192 && a.rows % width == 0) {
                attend_bundled<16, true, false, 256, 256, half, false, true, true, false, false, true,
                        Cached, WarpCopy, true>
                    <<<dim3(width * groups, a.kv_heads, a.rows / width), 128, 0, stream>>>(q, nullptr,
                        nullptr, cache, {}, pages, out, partial, maxima, denom, a, selection, 0, {}, window, shift);
            } else {
                attend_bundled<16, true, false, 256, 256, half, false, true, true, false, false, true,
                        Cached, WarpCopy, false>
                    <<<dim3(a.rows, a.kv_heads, groups), 128, 0, stream>>>(q, nullptr, nullptr, cache, {},
                        pages, out, partial, maxima, denom, a, selection, 0, {}, window);
            }
            bundled = true;
        }
    }
    if (!bundled) {
        if (CachedTile && a.base >= 8192 && a.rows >= 64 && a.rows % width == 0 && a.splits > 1) {
            attend<16, true, false, 256, 256, half, false, true, true, false, false, true, Cached, WarpCopy, true>
                <<<dim3(width * a.splits, a.kv_heads, a.rows / width), 128, 0, stream>>>(q, nullptr, nullptr, cache, {},
                    pages, out, partial, maxima, denom, a, selection, 0, {}, window, shift);
        } else {
            attend<16, true, false, 256, 256, half, false, true, true, false, false, true, Cached, WarpCopy>
                <<<dim3(a.rows, a.kv_heads, a.splits), 128, 0, stream>>>(q, nullptr, nullptr, cache, {},
                    pages, out, partial, maxima, denom, a, selection, 0, {}, window);
        }
    }
    const auto error = cudaGetLastError();
    if (error || a.splits == 1) return error;
    if (a.splits <= 32)
        combine<256, half, true, false, true, true><<<a.rows * a.q_heads, 256, 0, stream>>>(
            partial, maxima, denom, out, a.splits, a.rows * a.q_heads, a, selection);
    else
        combine<256, half, true, false, false, true><<<a.rows * a.q_heads, 256, 0, stream>>>(
            partial, maxima, denom, out, a.splits, a.rows * a.q_heads, a, selection);
    return cudaGetLastError();
}
}

extern "C" int ampweave_qsa_decode_half_window(void *raw, const InklingQ8 *cache,
        const int32_t *pages, void *scratch, int first, int rows) {
    if (!raw || !cache || !pages || !scratch || first < 0 || rows < 1 || rows > 65536 ||
        first > INT32_MAX - rows)
        return cudaErrorInvalidValue;
    auto *key = static_cast<half *>(scratch);
    const int words = rows * 2 * 256;
    decode_half_window<<<std::min(rows, 2048), 128, 0, static_cast<cudaStream_t>(raw)>>>(
        *cache, pages, key, key + words, first, words);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qsa_paged_half_window(void *raw, const void *q, const InklingQ8 *cache,
        const int32_t *pages, const uint64_t *winners, int blocks, int group, void *output,
        float *partial, float *maxima, float *denom, const InklingAttention *shape,
        const void *scratch, int first, int rows) {
    if (!raw || !q || !cache || !pages || !output || !shape || !winners || !scratch ||
        blocks < 1 || blocks > 512 || (group != 2 && group != 4 && group != 8) ||
        first < 0 || rows < 1 || rows > 65536 || first > INT32_MAX - rows)
        return cudaErrorInvalidValue;
    auto a = *shape;
    if (a.rows < 1 || a.rows > 4096 || a.kv_heads != 2 || a.q_heads != 16 || a.base < 0 ||
        a.base > INT32_MAX - a.rows || a.window || a.relative_extent || a.position ||
        a.splits < 1 || a.splits > 256 || (a.splits > 1 && (!partial || !maxima || !denom)))
        return cudaErrorInvalidValue;
    const PooledSelection selection{winners, blocks, pool_shift(group), true};
    a.splits = qsa_splits(std::min(a.base + a.rows, blocks * group + group - 1), a.splits);
    const auto *key = static_cast<const half *>(scratch);
    const HalfWindow window{key, key + rows * 2 * 256, first, rows};
    const bool aligned = uintptr_t(key) % 16 == 0;
    const bool complete = first == 0 && rows >= a.base + a.rows;
    const auto run = !aligned ? rotated_qsa_fixed<Window::Partial>
        : complete ? rotated_qsa_fixed<Window::Complete>
        : rotated_qsa_fixed<Window::Partial, true>;
    return run(static_cast<cudaStream_t>(raw), static_cast<const half *>(q), *cache,
        pages, static_cast<half *>(output), partial, maxima, denom, a, selection, window);
}

extern "C" int ampweave_qsa_paged_q8(void *raw, const void *q, const InklingQ8 *cache,
    const int32_t *pages, const uint64_t *winners, int blocks, int group, void *output,
    float *partial, float *maxima, float *denom, const InklingAttention *shape, int rotated,
    int fixed_order) {
    if (!raw || !q || !cache || !pages || !output || !shape || !winners ||
        blocks < 1 || blocks > 512 || (group != 2 && group != 4 && group != 8))
        return cudaErrorInvalidValue;
    auto a = *shape;
    if (a.rows < 1 || a.rows > 4096 || a.kv_heads < 1 || a.kv_heads > 64 ||
        a.q_heads < a.kv_heads || a.q_heads % a.kv_heads || a.q_heads > a.kv_heads * 16 ||
        a.base < 0 || a.base > INT32_MAX - a.rows || a.window || a.relative_extent ||
        a.position || a.splits < 1 || a.splits > 256 ||
        (a.splits > 1 && (!partial || !maxima || !denom))) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(raw);
    const PooledSelection selection{winners, blocks, pool_shift(group), fixed_order != 0};
    if (selection.fixed_order)
        a.splits = qsa_splits(std::min(a.base + a.rows, blocks * group + group - 1), a.splits);
    if (rotated) {
        auto out = static_cast<half *>(output);
        const dim3 grid(a.rows, a.kv_heads, a.splits);
        // The SM80 eight-head tile keeps the same key and split order.
        if (selection.fixed_order && a.q_heads == DecodeQueries * a.kv_heads) {
            return rotated_qsa_fixed<Window::None, true>(s, static_cast<const half *>(q),
                *cache, pages, out, partial, maxima, denom, a, selection);
        }
        attend<16, true, false, 256, 256, half, false, true, true>
            <<<grid, 128, 0, s>>>(static_cast<const half *>(q), nullptr, nullptr, *cache,
                {}, pages, out, partial, maxima, denom, a, selection);
        auto error = cudaGetLastError();
        if (error || a.splits == 1) return error;
        if (selection.fixed_order)
            combine<256, half, true><<<a.rows * a.q_heads, 256, 0, s>>>(
                partial, maxima, denom, out, a.splits, a.rows * a.q_heads, a, selection);
        else
            combine<256, half><<<a.rows * a.q_heads, 256, 0, s>>>(
                partial, maxima, denom, out, a.splits, a.rows * a.q_heads);
        return cudaGetLastError();
    }
    auto out = static_cast<Bf *>(output);
    attend<16, true, false, 256, 256, Bf, false, true>
        <<<dim3(a.rows, a.kv_heads, a.splits), 128, 0, s>>>(
            static_cast<const Bf *>(q), nullptr, nullptr, *cache, {}, pages, out, partial,
            maxima, denom, a, selection);
    auto error = cudaGetLastError();
    if (error || a.splits == 1) return error;
    if (selection.fixed_order)
        combine<256, Bf, true><<<a.rows * a.q_heads, 256, 0, s>>>(
            partial, maxima, denom, out, a.splits, a.rows * a.q_heads, a, selection);
    else
        combine<256><<<a.rows * a.q_heads, 256, 0, s>>>(
            partial, maxima, denom, out, a.splits, a.rows * a.q_heads);
    return cudaGetLastError();
}

extern "C" int ampweave_append_paged_q8(void *raw, const void *k, const void *v,
    const InklingQ8 *old, const InklingQ8 *pending, const int32_t *pages, int rows,
    int kv_heads, int base, int head_dim, int rotated) {
    if (!raw || !k || !v || !old || !pending || !pages || rows < 1 || rows > 4096 ||
        kv_heads < 1 || kv_heads > 64 || base < 0 || base > 2097152 ||
        (head_dim != 128 && head_dim != 256) || (rotated && head_dim != 256))
        return cudaErrorInvalidValue;
    auto stream = static_cast<cudaStream_t>(raw);
    int groups = rows * kv_heads * (head_dim / ScaleGroup);
    if (rotated) {
        pack_rotated_paged<8><<<(groups + 3) / 4, 128, 0, stream>>>(
            static_cast<const half *>(k), static_cast<const half *>(v), *old,
            pages, base, kv_heads * head_dim, groups);
        return cudaGetLastError();
    }
    pack<<<(groups + 3) / 4, 128, 0, stream>>>(
        static_cast<const Bf *>(k), static_cast<const Bf *>(v), *pending, groups);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    if (head_dim == 128) {
        commit<128><<<dim3((kv_heads + 3) / 4, rows), 128, 0, stream>>>(
            *old, *pending, pages, rows, kv_heads, base, 0, nullptr);
    } else {
        commit<256><<<dim3((kv_heads + 1) / 2, rows), 128, 0, stream>>>(
            *old, *pending, pages, rows, kv_heads, base, 0, nullptr);
    }
    return cudaGetLastError();
}

extern "C" int ampweave_sensenova_paged_q6(void *raw, const void *q, const void *k, const void *v,
    const InklingQ8 *cache, const int32_t *pages, void *output, float *partial,
    float *maxima, float *denom, const InklingAttention *shape) {
    if (!raw || !q || !k || !v || !cache || !pages || !output || !shape)
        return cudaErrorInvalidValue;
    const auto a = *shape;
    if (a.rows < 1 || a.rows > 4096 || a.q_heads != 16 || a.kv_heads != 4 ||
        a.base < 0 || a.base > 2097152 - a.rows || a.window || a.relative_extent || a.position ||
        a.splits < 1 || a.splits > 256 || (a.splits > 1 && (!partial || !maxima || !denom)))
        return cudaErrorInvalidValue;
    const auto stream = static_cast<cudaStream_t>(raw);
    const int groups = a.rows * a.kv_heads * (256 / ScaleGroup);
    pack_rotated_paged<6><<<(groups + 3) / 4, 128, 0, stream>>>(
        static_cast<const half *>(k), static_cast<const half *>(v), *cache,
        pages, a.base, a.kv_heads * 256, groups);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    const auto *query = static_cast<const half *>(q);
    auto *out = static_cast<half *>(output);
    const int queries = a.rows * (a.q_heads / a.kv_heads);
    if (a.rows >= 8) {
        attend<16, true, false, 256, 256, half, false, false, false, false, false,
               false, Window::None, false, false, true>
            <<<dim3((queries + 15) / 16, a.kv_heads, a.splits), 128, 0, stream>>>(
                query, nullptr, nullptr, *cache, {}, pages, out, partial, maxima, denom, a);
    } else {
        attend<DecodeQueries, false, false, 256, 256, half, false, false, false, false, false,
               false, Window::None, false, false, true>
            <<<dim3((queries + 7) / 8, a.kv_heads, a.splits), 128, 0, stream>>>(
                query, nullptr, nullptr, *cache, {}, pages, out, partial, maxima, denom, a);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess || a.splits == 1) return error;
    combine<256, half><<<a.rows * a.q_heads, 256, 0, stream>>>(
        partial, maxima, denom, out, a.splits, a.rows * a.q_heads);
    return cudaGetLastError();
}

extern "C" int ampweave_mimo_rope(void* raw, void* query, void* key, const float* inverse_freq,
        int base, int rows, int q_heads, int kv_heads, int rotary) {
    if (!raw || !query || !key || !inverse_freq || rows < 1 || rows > 4096 ||
        base < 0 || base > 2097152 - rows || q_heads < 1 || q_heads > 128 ||
        kv_heads < 1 || kv_heads > 64 || rotary < 2 || rotary > MiMoKey || rotary % 2)
        return cudaErrorInvalidValue;
    mimo_rope<<<dim3(q_heads + kv_heads, rows), rotary / 2, 0, static_cast<cudaStream_t>(raw)>>>(
        static_cast<half*>(query), static_cast<half*>(key), inverse_freq, base, q_heads, kv_heads,
        rotary / 2);
    return cudaGetLastError();
}

extern "C" int ampweave_mimo_pack_q8(void* raw, const void* k, const void* v,
        const InklingQ8* pending, int rows, int heads, int value_stride) {
    if (!raw || !k || !v || !pending || rows < 1 || rows > 4096 || heads < 1 || heads > 64 ||
        (value_stride != MiMoValue && value_stride != MiMoKey))
        return cudaErrorInvalidValue;
    pack_mimo<<<dim3(heads, rows), MiMoKey + MiMoValue, 0, static_cast<cudaStream_t>(raw)>>>(
        static_cast<const half*>(k), static_cast<const half*>(v), *pending, heads, value_stride);
    return cudaGetLastError();
}

extern "C" int ampweave_mimo_begin_q8(void* raw, const void* q, const void* k, const void* v,
        const void* sink, const InklingQ8* cache, const InklingQ8* pending, const int32_t* pages,
        void* output, float* partial, float* maxima, float* denom,
        const InklingAttention* shape, int value_stride) {
    if (!raw || !q || !k || !v || !cache || !pending || !output || !shape ||
        (value_stride != MiMoValue && value_stride != MiMoKey))
        return cudaErrorInvalidValue;
    auto a = *shape;
    if (a.rows < 1 || a.rows > 4096 || a.base < 0 || a.base > 2097152 ||
        a.kv_heads < 1 || a.kv_heads > 64 || a.q_heads < a.kv_heads ||
        a.q_heads > 128 || a.q_heads % a.kv_heads || a.relative_extent ||
        a.window < 0 || (!a.window && !pages) || a.position ||
        a.splits < 1 || a.splits > 256 || (a.splits > 1 && (!partial || !maxima || !denom)))
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(raw);
    auto error = ampweave_mimo_pack_q8(raw, k, v, pending, a.rows, a.kv_heads, value_stride);
    if (error != cudaSuccess) return error;
    const int queries = a.rows * a.q_heads / a.kv_heads;
    const auto* query = static_cast<const half*>(q);
    const auto* sinks = static_cast<const half*>(sink);
    auto* out = static_cast<half*>(output);
    if (a.rows >= 8) {
        constexpr int Tile = 16;
        attend<Tile, true, false, MiMoKey, MiMoValue, half, true>
            <<<dim3((queries + Tile - 1) / Tile, a.kv_heads, a.splits), 128, 0, s>>>(
                query, nullptr, sinks, *cache, *pending, pages, out, partial, maxima, denom, a);
    } else {
        attend<DecodeQueries, false, false, MiMoKey, MiMoValue, half, true>
            <<<dim3((queries + DecodeQueries - 1) / DecodeQueries, a.kv_heads, a.splits), 128, 0, s>>>(
                query, nullptr, sinks, *cache, *pending, pages, out, partial, maxima, denom, a);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess || a.splits == 1) return error;
    combine<MiMoValue, half><<<a.rows * a.q_heads, MiMoValue, 0, s>>>(
        partial, maxima, denom, out, a.splits, a.rows * a.q_heads);
    return cudaGetLastError();
}

extern "C" int ampweave_mimo_commit_q8(void* raw, const InklingQ8* target, const InklingQ8* pending,
        const int32_t* pages, int rows, int heads, int base, int window) {
    if (!raw || !target || !pending || rows < 1 || rows > 4096 || heads < 1 || heads > 64 ||
        base < 0 || base > 2097152 || window < 0 || (!window && !pages))
        return cudaErrorInvalidValue;
    commit_mimo<<<dim3((heads * (MiMoKey + MiMoValue) + 511) / 512, rows), 128, 0,
            static_cast<cudaStream_t>(raw)>>>(*target, *pending, pages, rows, heads, base, window);
    return cudaGetLastError();
}

namespace {
constexpr int Pool = 4, Width = 2 * 256, PoolWords = Pool * Width;

__global__ void count_selected(const uint64_t *winners, unsigned *map, int rows, int base, int blocks) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * blocks; i += gridDim.x * blockDim.x) {
        const int visible = (base + i / blocks + 1) / Pool;
        if (visible <= blocks) continue;
        const unsigned pool = UINT32_MAX - uint32_t(winners[i]);
        if (pool < unsigned(visible)) atomicAdd(map + pool, 1);
    }
}

__global__ void assign_selected(unsigned *map, unsigned *reverse, unsigned *cached, int pools, int limit) {
    unsigned hits = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pools; i += gridDim.x * blockDim.x) {
        const unsigned visits = map[i];
        unsigned slot = limit;
        if (visits >= 4) slot = atomicAdd(cached, 1);
        map[i] = slot < unsigned(limit) ? slot + 1 : 0;
        if (slot < unsigned(limit)) { reverse[slot] = i; hits += visits; }
    }
    for (int shift = 16; shift; shift >>= 1) hits += __shfl_down_sync(0xffffffff, hits, shift);
    if (!(threadIdx.x % 32) && hits) atomicAdd(cached + 1, hits);
}

__global__ void decode_selected(InklingQ8 cache, const int32_t *pages, const unsigned *reverse,
        const unsigned *cached, int limit, half *key, half *value, unsigned threshold) {
    // Leave low-reuse groups on the existing Q8 loads.
    if (cached[1] < threshold) return;
    const size_t words = size_t(min(*cached, unsigned(limit))) * PoolWords;
    decode_logical_kv(cache, pages, key, value, words,
        [=](int row) { return int(reverse[row / Pool]) * Pool + row % Pool; });
}

int prepare_selected_pools(cudaStream_t stream, const InklingQ8 *cache, const int32_t *pages,
        const uint64_t *winners, int base, int rows, int blocks, int limit,
        half *key, half *value, unsigned *map, unsigned *reverse, unsigned *cached) {
    const int pools = (base + rows) / Pool + 1;
    if (auto rc = cudaMemsetAsync(map, 0, size_t(pools) * sizeof(unsigned), stream)) return rc;
    if (auto rc = cudaMemsetAsync(cached, 0, 2 * sizeof(unsigned), stream)) return rc;
    count_selected<<<std::min((rows * blocks + 255) / 256, 256), 256, 0, stream>>>(winners, map, rows, base, blocks);
    assign_selected<<<std::min((pools + 255) / 256, 1024), 256, 0, stream>>>(map, reverse, cached, pools, limit);
    decode_selected<<<std::min(limit * 4, 768), 128, 0, stream>>>(
        *cache, pages, reverse, cached, limit, key, value, (rows * blocks + 1) / 2);
    return cudaPeekAtLastError();
}

int attend_reused_pools(cudaStream_t stream, const half *q, const InklingQ8 *cache,
        const int32_t *pages, const uint64_t *winners, int blocks, half *output,
        float *partial, float *maxima, float *denom, const InklingAttention *shape,
        const half *key, const half *value, const unsigned *map, const unsigned *hits, unsigned threshold) {
    auto a = *shape;
    a.splits = qsa_splits(std::min(a.base + a.rows, blocks * Pool + Pool - 1), a.splits);
    const PooledSelection selected{winners, blocks, pool_shift(Pool), true};
    const HalfWindow window{key, value, 0, 0, map, hits, threshold};
    const auto run = uintptr_t(key) % 16 == 0 ? rotated_qsa_fixed<Window::SelectedPools, true>
        : rotated_qsa_fixed<Window::SelectedPools>;
    return run(stream, q, *cache, pages, output, partial, maxima, denom, a, selected, window);
}

constexpr int SlabRows = 16;
constexpr size_t AlignBytes = 256;
size_t align_pool(size_t bytes) { return (bytes + AlignBytes - 1) & ~(AlignBytes - 1); }
}

extern "C" int ampweave_qsa_reuse_pools(void *raw, const void *q, const InklingQ8 *cache,
        const int32_t *pages, const uint64_t *winners, int blocks, void *out, float *partial,
        float *maxima, float *denom, const InklingAttention *shape, void *scratch, size_t bytes) {
    if (!raw || !q || !cache || !pages || !winners || !out || !partial || !maxima || !denom ||
        !shape || !scratch || blocks != 512)
        return cudaErrorInvalidValue;
    const auto a = *shape;
    if (a.q_heads != 16 || a.kv_heads != 2 || a.rows < SlabRows || a.rows > 128 ||
        a.base < 0 || a.base > INT32_MAX - a.rows || a.window || a.relative_extent || a.position ||
        a.splits < 1 || a.splits > 32)
        return cudaErrorInvalidValue;
    const int pools = (a.base + a.rows) / Pool + 1;
    const size_t map_bytes = align_pool(pools * sizeof(unsigned));
    const size_t meta_bytes = AlignBytes;
    constexpr size_t PerPool = sizeof(unsigned) + 2 * sizeof(half) * PoolWords;
    if (bytes <= map_bytes + meta_bytes + AlignBytes + PerPool) return cudaErrorInvalidValue;
    const int limit = std::min(size_t(8192), (bytes - map_bytes - meta_bytes - AlignBytes) / PerPool);
    auto *buffer = static_cast<unsigned char *>(scratch);
    auto *map = reinterpret_cast<unsigned *>(buffer);
    auto *meta = reinterpret_cast<unsigned *>(buffer + map_bytes);
    auto *reverse = reinterpret_cast<unsigned *>(buffer + map_bytes + meta_bytes);
    auto *key = reinterpret_cast<half *>(buffer + map_bytes + meta_bytes + align_pool(limit * sizeof(unsigned)));
    auto *value = key + size_t(limit) * PoolWords;
    auto stream = static_cast<cudaStream_t>(raw);
    const auto *query = static_cast<const half *>(q);
    auto *output = static_cast<half *>(out);
    const int rc = prepare_selected_pools(
        stream, cache, pages, winners, a.base, a.rows, blocks, limit, key, value, map, reverse, meta);
    if (rc) return rc;
    const unsigned threshold = (a.rows * blocks + 1) / 2;
    // Keep every existing pool slot; borrow only the space after the two cache planes.
    auto* reduction = reinterpret_cast<unsigned char*>(value + size_t(limit) * PoolWords);
    const size_t per_row = size_t(a.splits) * a.q_heads;
    const size_t capacity = (bytes - size_t(reduction - buffer)) / (per_row * (256 + 2) * sizeof(float));
    int slab_rows = SlabRows;
    for (int width : {128, 64, 32}) {
        if (capacity < size_t(width) || a.rows <= SlabRows) continue;
        slab_rows = std::min(width, a.rows);
        partial = reinterpret_cast<float*>(reduction);
        maxima = partial + slab_rows * per_row * 256;
        denom = maxima + slab_rows * per_row;
        break;
    }
    for (int i = 0; i < a.rows; i += slab_rows) {
        auto slab = a;
        slab.rows = std::min(slab_rows, a.rows - i);
        slab.base += i;
        const size_t off = size_t(i) * slab.q_heads * 256;
        const auto *ranked = winners + size_t(i) * blocks;
        const int result = attend_reused_pools(
            stream, query + off, cache, pages, ranked, blocks, output + off,
            partial, maxima, denom, &slab, key, value, map, meta + 1, threshold);
        if (result) return result;
    }
    return 0;
}
