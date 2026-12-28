#include "quant/reconstruct.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <type_traits>

#include "ptx.cuh"
#include "quant/exl3_kernel_map.cuh"

// Grouped launches assign one block to each column tile for the entire K
// range. Keep the block barriers without waiting on a global lock.
namespace full_k {
__device__ __forceinline__ void barrier_acquire(int*, int) { __syncthreads(); }
__device__ __forceinline__ void barrier_release(int*, int, bool) { __syncthreads(); }
#define CEIL_DIVIDE(x, d) (((x) + (d) - 1) / (d))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#include "quant/exl3_gemm_inner.cuh"
#undef MAX
#undef CEIL_DIVIDE
}

namespace {
constexpr int Threads = 128;
constexpr int MaxExperts = 512;
constexpr int MaxTop = 16;
constexpr int K = 32, N = 128, Stages = 4, Frags = 3;
constexpr int AccRows = 16;
constexpr int PairShortPanels = 1, PairSm80 = 2;

__device__ uint64_t router_key(float score, int expert) {
    if (isnan(score)) return 0;
    uint32_t bits = __float_as_uint(score + 0.f);
    bits ^= bits >> 31 ? 0xffffffffu : 0x80000000u;
    return (uint64_t(bits) << 32) | (UINT32_MAX - uint32_t(expert));
}

__device__ float sigmoid(float x) {
    return x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x));
}

enum class Scoring { Softmax, Sigmoid, SqrtSoftplus };

template<Scoring Mode>
__device__ float affinity(float x) {
    if constexpr (Mode == Scoring::Softmax) return x;
    if constexpr (Mode == Scoring::Sigmoid) return sigmoid(x);
    return sqrtf(x > 20.f ? x : log1pf(expf(x)));
}

template<Scoring Mode>
__global__ void route(const float* logits, const float* bias, const float* bias_vl,
                      const uint8_t* vision, int* ids, float* scores,
                      int experts, int top, float factor) {
    constexpr bool Softmax = Mode == Scoring::Softmax;
    constexpr int PerThread = MaxExperts / Threads;
    using Sort = cub::BlockRadixSort<uint64_t, Threads, PerThread>;
    __shared__ typename Sort::TempStorage scratch;
    __shared__ float weights[MaxTop];
    const int row = blockIdx.x, t = threadIdx.x;
    const float* in = logits + size_t(row) * experts;
    if constexpr (Mode == Scoring::SqrtSoftplus) {
        if (vision && vision[row]) bias = bias_vl;
    }
    uint64_t keys[PerThread];
    #pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        int e = t * PerThread + i;
        keys[i] = e < experts && (!Softmax || isfinite(in[e]))
            ? router_key(Softmax ? in[e] : affinity<Mode>(in[e]) + bias[e], e) : 0;
    }
    Sort(scratch).SortDescending(keys);
    for (int i = 0; i < PerThread; ++i) {
        int j = t * PerThread + i;
        if (j >= top) break;
        uint32_t e = UINT32_MAX - uint32_t(keys[i]);
        ids[row * top + j] = keys[i] && e < uint32_t(experts) ? int(e) : -1;
        weights[j] = keys[i] && e < uint32_t(experts)
            ? affinity<Mode>(in[e]) : (Softmax ? -CUDART_INF_F : 0.f);
    }
    __syncthreads();
    if (t < top) {
        if constexpr (Softmax) {
            // Normalizing the selected full-softmax weights cancels the
            // denominator, so only the selected logits need an exponential.
            const float peak = weights[0];
            float norm = 0.f;
            for (int j = 0; j < top; ++j) norm += expf(weights[j] - peak);
            scores[row * top + t] = isfinite(peak) ? expf(weights[t] - peak) / norm : 0.f;
        } else {
            float norm = 1e-20f;
            for (int j = 0; j < top; ++j) norm += weights[j];
            scores[row * top + t] = (factor / norm) * weights[t];
        }
    }
}

struct Bank {
    const uint16_t *packed;
    const half *input_scale, *output_scale;
    int words, codebook;
};

struct Hy4Bank {
    const uint16_t *packed;
    const half *input_scale, *output_scale;
    const uint64_t *offsets;
    const uint8_t *bits;
};

struct Shape {
    int rows, experts, hidden, intermediate, top;
    float limit;
};

struct Group { int expert, first; };

struct Scratch {
    int *counts, *pairs, *total, *inverse, *locks;
    Group *groups;
    half *rotated;
    float *gate, *values;
    int capacity, tile;
    size_t bytes;
};

struct PrefillList {
    int* indices = nullptr;
    int* count = nullptr;
    int capacity = 0;
};

struct PrefillGroups {
    PrefillList pairs, tails;
};

PrefillGroups prefill_groups(Scratch s, Shape p) {
    // The activated FP16 down input uses only the first half of the FP32 gate slab.
    auto* list = reinterpret_cast<int*>(reinterpret_cast<half*>(s.gate)
        + size_t(s.capacity) * s.tile * p.intermediate);
    const int pairs = s.capacity / 2;
    return {{list, s.locks, pairs},
            {list + pairs, s.locks + 1, min(p.experts, s.capacity)}};
}

bool valid(Shape p) {
    return p.rows >= 1 && p.rows <= 4096 && p.experts >= 1 && p.experts <= MaxExperts
        && p.hidden >= 128 && p.hidden <= 16384 && p.hidden % 128 == 0
        && p.intermediate >= 128 && p.intermediate <= 8192 && p.intermediate % 128 == 0
        && p.top >= 1 && p.top <= MaxTop && p.top <= p.experts
        && isfinite(p.limit) && p.limit >= 0.f;
}

bool supported(Bank b) {
    return b.packed && b.input_scale && b.output_scale
        && ((b.words == 64 && b.codebook >= 0 && b.codebook <= 2)
            || ((b.words == 32 || b.words == 48 || b.words == 80 || b.words == 96
                    || b.words == 112 || b.words == 128)
                && b.codebook == 2));
}

Scratch layout(void* workspace, Shape p, bool fused = false) {
    const int tile = p.rows <= 4 ? p.rows : AccRows;
    const int pairs = p.rows * p.top;
    const int capacity = min(pairs, p.experts + (pairs + tile - 1) / tile);
    const int width = max(p.hidden, p.intermediate);
    const int values = fused ? max(p.hidden, 2 * p.intermediate) : width;
    size_t offset = 0;
    auto take = [&](size_t bytes) {
        auto* ptr = workspace ? static_cast<char*>(workspace) + offset : nullptr;
        offset += (bytes + 255) & ~size_t(255);
        return ptr;
    };
    Scratch s;
    // The full-K GEMM still takes a lock pointer. Leave room for its tile
    // address calculation without assigning or clearing locks per group.
    s.counts = reinterpret_cast<int*>(take((p.experts + 1 + values / N) * sizeof(int)));
    s.total = s.counts ? s.counts + p.experts : nullptr;
    s.locks = s.total ? s.total + 1 : nullptr;
    s.pairs = reinterpret_cast<int*>(take(size_t(p.experts) * p.rows * sizeof(int)));
    s.inverse = reinterpret_cast<int*>(take(pairs * sizeof(int)));
    s.groups = reinterpret_cast<Group*>(take(capacity * sizeof(Group)));
    const size_t grouped = size_t(capacity) * tile;
    s.rotated = reinterpret_cast<half*>(take(grouped * width * sizeof(half)));
    s.gate = fused ? nullptr : reinterpret_cast<float*>(take(grouped * p.intermediate * sizeof(float)));
    s.values = reinterpret_cast<float*>(take(grouped * values * sizeof(float)));
    s.capacity = capacity;
    s.tile = tile;
    s.bytes = offset;
    return s;
}

struct PairedScratch {
    half* rotated;
    size_t bytes;
};

PairedScratch paired_scratch(void* workspace, Scratch s, Shape p) {
    auto* start = workspace ? static_cast<char*>(workspace) + s.bytes : nullptr;
    return {reinterpret_cast<half*>(start), s.bytes + size_t(s.capacity) * s.tile * p.hidden * sizeof(half)};
}

__global__ void assign(Scratch s, const int* ids, Shape p) {
    const int pair = blockIdx.x * Threads + threadIdx.x;
    if (pair >= p.rows * p.top) return;
    const int expert = ids[pair];
    if (expert < 0 || expert >= p.experts) return;
    const int slot = atomicAdd(s.counts + expert, 1);
    if (slot < p.rows) s.pairs[size_t(expert) * p.rows + slot] = pair;
}

template<bool Prefill = false>
__global__ void schedule(Scratch s, Shape p, PrefillGroups work = {}) {
    const int expert = blockIdx.x;
    const int count = min(s.counts[expert], p.rows);
    if (!count) return;
    __shared__ int first, first_pair;
    const int groups = (count + s.tile - 1) / s.tile;
    if (!threadIdx.x) {
        first = atomicAdd(s.total, groups);
        if constexpr (Prefill) {
            if (groups >= 2) first_pair = atomicAdd(work.pairs.count, groups / 2);
            if (groups & 1)
                work.tails.indices[atomicAdd(work.tails.count, 1)] = first + groups - 1;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < groups; i += Threads)
        s.groups[first + i] = {expert, i * s.tile};
    if constexpr (Prefill) {
        for (int i = threadIdx.x; i < groups / 2; i += Threads)
            work.pairs.indices[first_pair + i] = first + 2 * i;
    }
    for (int slot = threadIdx.x; slot < count; slot += Threads)
        s.inverse[s.pairs[size_t(expert) * p.rows + slot]] = first * s.tile + slot;
}

// With at most four rows, one block can lay out the expert groups without
// atomics or separate scratch clears.
__global__ void schedule_thin(Scratch s, const int* ids, Shape p) {
    const int pairs = p.rows * p.top;
    const int t = threadIdx.x;
    if (t == 0) *s.total = pairs;
    if (t >= pairs) return;
    const int expert = ids[t];
    s.groups[t] = {-1, 0};
    if (expert < 0 || expert >= p.experts) return;
    int first = t, slot = 0, count = 0;
    for (int i = 0; i < pairs; ++i) {
        if (ids[i] != expert) continue;
        first = min(first, i);
        slot += i < t;
        ++count;
    }
    s.inverse[t] = first * s.tile + slot;
    s.pairs[size_t(expert) * p.rows + slot] = t;
    if (first == t) {
        s.counts[expert] = count;
        s.groups[t] = {expert, 0};
    }
}

constexpr int RouteThreads = 256;
constexpr int MaxPanelRoutes = 64 * 8;
using RouteScan = cub::BlockScan<int, RouteThreads, cub::BLOCK_SCAN_WARP_SCANS>;

__global__ void compact_groups(Scratch s, const int* ids, Shape p) {
    const int t = threadIdx.x, pairs = p.rows * p.top;
    __shared__ int counts[RouteThreads], offsets[RouteThreads], slots[MaxPanelRoutes];
    __shared__ RouteScan::TempStorage scan;
    counts[t] = 0;
    __syncthreads();
    for (int pair = t; pair < pairs; pair += RouteThreads) {
        const int expert = ids[pair];
        int slot = -1;
        if (expert >= 0 && expert < p.experts) {
            slot = atomicAdd(counts + expert, 1);
            if (slot < p.rows) s.pairs[size_t(expert) * p.rows + slot] = pair;
        }
        slots[pair] = slot;
    }
    __syncthreads();
    const int count = min(counts[t], p.rows), groups = (count + s.tile - 1) / s.tile;
    int first, total;
    RouteScan(scan).ExclusiveSum(groups, first, total);
    offsets[t] = first;
    s.counts[t] = count;
    for (int i = 0; i < groups; ++i) s.groups[first + i] = {t, i * s.tile};
    if (!t) *s.total = total;
    __syncthreads();
    for (int pair = t; pair < pairs; pair += RouteThreads) {
        const int slot = slots[pair];
        if (slot >= 0 && slot < p.rows)
            s.inverse[pair] = offsets[ids[pair]] * s.tile + slot;
    }
}

__device__ void had128(half4 value, half4 scale, half* out) {
    const float2 a = __half22float2(__hmul2(value.x, scale.x));
    const float2 b = __half22float2(__hmul2(value.y, scale.y));
    const float s0 = a.x + a.y, s1 = b.x + b.y;
    const float d0 = a.x - a.y, d1 = b.x - b.y;
    float x0 = s0 + s1, x1 = d0 + d1, x2 = s0 - s1, x3 = d0 - d1;
    shuffle_had_f4x32(x0, x1, x2, x3, threadIdx.x & 31);
    constexpr float scale128 = 0.08838834764831845f;
    *reinterpret_cast<half4*>(out) = half4(
        __floats2half2_rn(x0 * scale128, x1 * scale128),
        __floats2half2_rn(x2 * scale128, x3 * scale128));
}

__device__ half activation(float g, float u, float limit) {
    float a = g * sigmoid(g);
    if (limit > 0.f) {
        a = fminf(a, limit);
        u = fminf(limit, fmaxf(-limit, u));
    }
    return __float2half_rn(a * u);
}

__device__ float bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ half hy4_activation(float g, float u, float limit) {
    g = bf16(fminf(bf16(g), limit));
    u = bf16(fminf(limit, fmaxf(-limit, bf16(u))));
    return __float2half_rn(bf16(bf16(g / (1.f + expf(-g))) * u));
}

template<bool Activated, typename W>
__device__ __forceinline__ void rotate_pair(Scratch s, W bank, const void* x, Shape p, int width,
    int expert, int row, size_t pair_slot) {
    constexpr bool Hy4 = std::is_same_v<W, Hy4Bank>;
    const int chunk = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    if (chunk >= width / 128) return;
    const int col = chunk * 128 + (threadIdx.x % 32) * 4;
    const size_t grouped = pair_slot * width + col;
    half4 a;
    if constexpr (Activated && Hy4) {
        const float* gate = s.values + pair_slot * (2 * width) + col;
        const float* up = gate + width;
        a = half4(
            __halves2half2(hy4_activation(gate[0], up[0], p.limit), hy4_activation(gate[1], up[1], p.limit)),
            __halves2half2(hy4_activation(gate[2], up[2], p.limit), hy4_activation(gate[3], up[3], p.limit)));
    } else if constexpr (Activated) {
        const float *gates = s.gate + grouped, *up = s.values + grouped;
        a = half4(
            __halves2half2(activation(gates[0], up[0], p.limit), activation(gates[1], up[1], p.limit)),
            __halves2half2(activation(gates[2], up[2], p.limit), activation(gates[3], up[3], p.limit)));
    } else {
        const size_t offset = size_t(row) * width + col;
        if constexpr (Hy4) {
            const auto* input = static_cast<const nv_bfloat16*>(x) + offset;
            a = half4(
                __floats2half2_rn(__bfloat162float(input[0]), __bfloat162float(input[1])),
                __floats2half2_rn(__bfloat162float(input[2]), __bfloat162float(input[3])));
        } else {
            a = *reinterpret_cast<const half4*>(static_cast<const half*>(x) + offset);
        }
    }
    const auto scale = *reinterpret_cast<const half4*>(bank.input_scale + size_t(expert) * width + col);
    had128(a, scale, s.rotated + grouped);
}

template<bool Activated, typename W>
__device__ __forceinline__ void prepare_group(Scratch s, W bank, const void* x, Shape p, int width, int group) {
    if (group >= *s.total) return;
    const Group g = s.groups[group];
    if (g.expert < 0) return;
    const int slot = g.first + blockIdx.y;
    if (slot >= min(s.counts[g.expert], p.rows)) return;
    const int row = Activated ? 0 : s.pairs[size_t(g.expert) * p.rows + slot] / p.top;
    rotate_pair<Activated>(s, bank, x, p, width, g.expert, row, size_t(group) * s.tile + blockIdx.y);
}

template<bool Activated, typename W>
__global__ void prepare(Scratch s, W bank, const void* x, Shape p, int width) {
    prepare_group<Activated>(s, bank, x, p, width, blockIdx.z);
}

// The inverse route table identifies the same destination without launching
// a block for every empty slot in a partially filled expert group.
template<bool Activated>
__global__ void prepare_routes(Scratch s, Bank bank, const half* x, const int* ids, Shape p, int width) {
    const int pair = blockIdx.y;
    const int expert = ids[pair];
    if (expert < 0 || expert >= p.experts) return;
    rotate_pair<Activated>(s, bank, x, p, width, expert, Activated ? 0 : pair / p.top, s.inverse[pair]);
}

// Both EXL3 banks apply their own scales to the same FP16 input.
template<bool ByRow>
__global__ void prepare_input_pair(Scratch s, half* up_rotated, Bank gate, Bank up,
    const half* x, const int* ids, Shape p) {
    const int first = ByRow ? blockIdx.y * p.top : blockIdx.y;
    const int count = ByRow ? p.top : 1;
    const int row = ByRow ? blockIdx.y : first / p.top;
    const int col = blockIdx.x * Threads * 4 + threadIdx.x * 4;
    const auto a = *reinterpret_cast<const half4*>(x + size_t(row) * p.hidden + col);
    #pragma unroll 1
    for (int pick = 0; pick < count; ++pick) {
        const int pair = first + pick, expert = ids[pair];
        if (expert < 0 || expert >= p.experts) continue;
        const size_t scale = size_t(expert) * p.hidden + col;
        const size_t dst = size_t(s.inverse[pair]) * p.hidden + col;
        had128(a, *reinterpret_cast<const half4*>(gate.input_scale + scale), s.rotated + dst);
        had128(a, *reinterpret_cast<const half4*>(up.input_scale + scale), up_rotated + dst);
    }
}

template<bool Activated>
void launch_prepare(cudaStream_t stream, bool by_route, Scratch s, Bank bank,
    const half* x, const int* ids, Shape p, int width) {
    const int columns = (width / 128 + 3) / 4;
    if (by_route)
        prepare_routes<Activated><<<dim3(columns, p.rows * p.top), Threads, 0, stream>>>(
            s, bank, x, ids, p, width);
    else
        prepare<Activated><<<dim3(columns, s.tile, s.capacity), Threads, 0, stream>>>(
            s, bank, x, p, width);
}

__global__ void prepare_paired(Scratch s, PairedScratch extra, Bank gate, Bank up, const half* x, Shape p) {
    int group = blockIdx.z;
    if (group >= s.capacity) {
        s.rotated = extra.rotated;
        gate = up;
        group -= s.capacity;
    }
    prepare_group<false>(s, gate, x, p, p.hidden, group);
}

// The SM80 thin panel has at most 24 routes, so each warp can find
// a route's group and slot without waiting on a separate schedule kernel.
__global__ void prepare_thin_pair(Scratch s, PairedScratch extra, Bank gate, Bank up,
    const half* x, const int* ids, Shape p) {
    const int pair = blockIdx.y, lane = threadIdx.x & 31;
    const int pairs = p.rows * p.top, expert = ids[pair];
    const bool schedule = !blockIdx.x && !blockIdx.z && !threadIdx.x;
    if (schedule && !pair) *s.total = pairs;
    if (expert < 0 || expert >= p.experts) {
        if (schedule) s.groups[pair] = {-1, 0};
        return;
    }
    const unsigned peers = __ballot_sync(0xffffffffu, lane < pairs && ids[lane] == expert);
    const int first = __ffs(peers) - 1;
    const int slot = __popc(peers & ((1u << pair) - 1));
    const int dst = first * s.tile + slot;
    if (schedule) {
        s.groups[pair] = {first == pair ? expert : -1, 0};
        if (first == pair) s.counts[expert] = __popc(peers);
        s.inverse[pair] = dst;
    }
    if (blockIdx.z) s.rotated = extra.rotated;
    rotate_pair<false>(s, blockIdx.z ? up : gate, x, p, p.hidden, expert, pair / p.top, dst);
}

template<int Bits, int Codebook, int TileN, typename W, int F = Frags>
__device__ __forceinline__ void project_group(Scratch s, W b, float* out, int rows, int k, int n, int group) {
    if (group >= *s.total) return;
    const Group g = s.groups[group];
    if (g.expert < 0) return;
    const int count = min(s.tile, min(s.counts[g.expert], rows) - g.first);
    size_t offset;
    if constexpr (std::is_same_v<W, Hy4Bank>) {
        if (b.bits[g.expert] != Bits) return;
        offset = b.offsets[g.expert];
    } else {
        offset = g.expert * ((size_t(k) / 16) * (n / 16) * (16 * Bits));
    }
    full_k::exl3_gemm_kernel_inner<Bits, false, true, Codebook, AccRows, K, TileN, Stages, F, true>(
        s.rotated + size_t(group) * s.tile * k, b.packed + offset,
        out + size_t(group) * s.tile * n, count, k, n,
        s.locks, b.output_scale + size_t(g.expert) * n);
}

template<int Bits, int Codebook, int TileN, typename W, int F = Frags>
__global__ __launch_bounds__(512) void project(Scratch s, W b, float* out, int rows, int k, int n) {
    project_group<Bits, Codebook, TileN, W, F>(s, b, out, rows, k, n, blockIdx.z);
}

template<int Bits, int TileN, bool Fallback = false>
__global__ __launch_bounds__(512) void project_paired(Scratch s, PairedScratch extra, Bank gate, Bank up, Shape p) {
    if constexpr (Fallback) {
        if (*s.total >= (p.rows * p.top + 3) / 4) return;
    }
    int group = blockIdx.z;
    float* out = s.gate;
    if (group >= s.capacity) {
        s.rotated = extra.rotated;
        gate = up;
        out = s.values;
        group -= s.capacity;
    }
    project_group<Bits, 2, TileN>(s, gate, out, p.rows, p.hidden, p.intermediate, group);
}

template<int Bits, int TileN = N, bool Fallback = false>
void launch_paired(cudaStream_t stream, Scratch s, PairedScratch extra, Bank gate, Bank up, Shape p) {
    constexpr int shared = exl3_gemm_smem_bytes(AccRows, K, TileN, Stages, Frags, Bits, false, true);
    project_paired<Bits, TileN, Fallback><<<dim3(p.intermediate / TileN, 1, 2 * s.capacity), 512, shared, stream>>>(
        s, extra, gate, up, p);
}

template<int Bits, int Codebook, int TileN, typename W, int F = Frags>
void launch_tile(cudaStream_t stream, Scratch s, W b, float* out, int rows, int in, int width) {
    constexpr int shared = exl3_gemm_smem_bytes(AccRows, K, TileN, Stages, F, Bits, false, true);
    project<Bits, Codebook, TileN, W, F><<<dim3(width / TileN, 1, s.capacity), 512, shared, stream>>>
        (s, b, out, rows, in, width);
}

void launch_hy4(cudaStream_t stream, Scratch s, Hy4Bank b, unsigned rates, int rows, int in, int width) {
    // Each group uses its checkpoint's original bit width. The larger 8-bit
    // tile would exceed the portable dynamic shared-memory limit.
    #define PROJECT(bits) if (rates & (1u << bits)) \
        launch_tile<bits, 2, N>(stream, s, b, s.values, rows, in, width)
    PROJECT(4);
    PROJECT(5);
    PROJECT(8);
    #undef PROJECT
}

void launch_projection(cudaStream_t stream, Scratch s, Bank b, float* out, int rows, int in, int width) {
    #define PROJECT(bits, cb) \
        if (width % (2*N) == 0) launch_tile<bits, cb, 2*N>(stream, s, b, out, rows, in, width); \
        else launch_tile<bits, cb, N>(stream, s, b, out, rows, in, width)
    if (b.words == 128) launch_tile<8, 2, N>(stream, s, b, out, rows, in, width);
    else if (b.words == 112) { PROJECT(7, 2); }
    else if (b.words == 96) { PROJECT(6, 2); }
    else if (b.words == 80) { PROJECT(5, 2); }
    else if (b.words == 48) { PROJECT(3, 2); }
    else if (b.words == 32) { PROJECT(2, 2); }
    else if (b.codebook == 2) { PROJECT(4, 2); }
    else if (b.codebook == 1) { PROJECT(4, 1); }
    else { PROJECT(4, 0); }
    #undef PROJECT
}

namespace mma = nvcuda::wmma;
constexpr int DenseN = 64, DenseK = 32;

// The native Qwen4 MTP bank stores gate and up contiguously per expert.
// One block reads their common input tile once and applies both projections.
template<bool Gate>
__global__ void dense_project(Scratch s, const half* weights, const half* x, Shape p) {
    const int group = blockIdx.y, t = threadIdx.x;
    if (group >= *s.total) return;
    const Group g = s.groups[group];
    if (g.expert < 0) return;
    const int len = min(s.tile, min(s.counts[g.expert], p.rows) - g.first);
    const int width = Gate ? p.hidden : p.intermediate;
    const int columns = Gate ? p.intermediate : p.hidden;
    const int first = blockIdx.x * DenseN, warp_col = t / 32 * 16;
    const size_t row0 = size_t(group) * s.tile;
    weights += (size_t(g.expert) * columns * (Gate ? 2 : 1) + first) * width;
    __shared__ __align__(32) half input[AccRows * DenseK];
    __shared__ __align__(32) half first_weight[DenseN * DenseK];
    __shared__ __align__(32) half second_weight[Gate ? DenseN * DenseK : 1];
    __shared__ __align__(32) float first_values[AccRows * DenseN];
    __shared__ __align__(32) float second_values[Gate ? AccRows * DenseN : 1];
    mma::fragment<mma::accumulator, 16, 16, 16, float> a, b;
    mma::fill_fragment(a, 0.f);
    if constexpr (Gate) mma::fill_fragment(b, 0.f);
    for (int start = 0; start < width; start += DenseK) {
        for (int i = t * 8; i < AccRows * DenseK; i += Threads * 8) {
            int row = i / DenseK, k = start + i % DenseK;
            uint4 values{};
            if (row < len) {
                const half* from;
                if constexpr (Gate) {
                    const int pair = s.pairs[size_t(g.expert) * p.rows + g.first + row];
                    from = x + size_t(pair / p.top) * width;
                } else {
                    from = s.rotated + (row0 + row) * width;
                }
                values = *reinterpret_cast<const uint4*>(from + k);
            }
            *reinterpret_cast<uint4*>(input + i) = values;
        }
        for (int i = t * 8; i < DenseN * DenseK; i += Threads * 8) {
            const size_t offset = size_t(i / DenseK) * width + start + i % DenseK;
            *reinterpret_cast<uint4*>(first_weight + i) =
                *reinterpret_cast<const uint4*>(weights + offset);
            if constexpr (Gate) {
                *reinterpret_cast<uint4*>(second_weight + i) =
                    *reinterpret_cast<const uint4*>(weights + size_t(columns) * width + offset);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < DenseK; k += 16) {
            mma::fragment<mma::matrix_a, 16, 16, 16, half, mma::row_major> tile;
            mma::fragment<mma::matrix_b, 16, 16, 16, half, mma::col_major> w;
            mma::load_matrix_sync(tile, input + k, DenseK);
            mma::load_matrix_sync(w, first_weight + warp_col * DenseK + k, DenseK);
            mma::mma_sync(a, tile, w, a);
            if constexpr (Gate) {
                mma::load_matrix_sync(w, second_weight + warp_col * DenseK + k, DenseK);
                mma::mma_sync(b, tile, w, b);
            }
        }
        __syncthreads();
    }
    mma::store_matrix_sync(first_values + warp_col, a, DenseN, mma::mem_row_major);
    if constexpr (Gate)
        mma::store_matrix_sync(second_values + warp_col, b, DenseN, mma::mem_row_major);
    __syncthreads();
    for (int i = t; i < len * DenseN; i += Threads) {
        const size_t dst = (row0 + i / DenseN) * columns + first + i % DenseN;
        if constexpr (Gate) {
            const float gate = __half2float(__float2half_rn(first_values[i]));
            const float up = __half2float(__float2half_rn(second_values[i]));
            s.rotated[dst] = activation(gate, up, p.limit);
        } else {
            s.values[dst] = first_values[i];
        }
    }
}

__global__ void combine(Scratch s, const int* ids, const float* weights, const float* shared_gate,
                        float* out, Shape p) {
    const int col = blockIdx.x * Threads + threadIdx.x;
    if (col >= p.hidden) return;
    const int row = blockIdx.y;
    float acc = 0.f;
    for (int i = 0; i < p.top; ++i) {
        int pair = row * p.top + i;
        if (ids[pair] < 0 || ids[pair] >= p.experts) continue;
        acc = fmaf(s.values[size_t(s.inverse[pair]) * p.hidden + col], weights[pair], acc);
    }
    const size_t at = size_t(row) * p.hidden + col;
    const float shared = out[at];
    out[at] = shared_gate ? fmaf(shared, sigmoid(shared_gate[row]), acc) : shared + acc;
}

__global__ void combine_hy4(Scratch s, const int* ids, const float* weights, nv_bfloat16* out, Shape p) {
    __shared__ int order[MaxTop];
    const int col = blockIdx.x * Threads + threadIdx.x;
    const int row = blockIdx.y, base = row * p.top;
    if (threadIdx.x == 0) {
        for (int i = 0; i < p.top; ++i) {
            const int pair = base + i;
            int j = i;
            while (j > 0 && ids[order[j - 1]] > ids[pair]) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = pair;
        }
    }
    __syncthreads();
    float acc = 0.f;
    for (int i = 0; i < p.top; ++i) {
        const int pair = order[i];
        if (ids[pair] < 0 || ids[pair] >= p.experts) continue;
        const float value = bf16(s.values[size_t(s.inverse[pair]) * p.hidden + col]);
        acc = bf16(acc + bf16(value * weights[pair]));
    }
    out[size_t(row) * p.hidden + col] = __float2bfloat16_rn(acc);
}

cudaError_t group_routes(cudaStream_t stream, Scratch s, const int* ids, Shape p, PrefillGroups work = {}) {
    if (p.rows <= 4 && s.capacity == p.rows * p.top) {
        schedule_thin<<<1, Threads, 0, stream>>>(s, ids, p);
    } else {
        // The exact prefill kernels do not use grouped GEMM locks.
        const int counters = p.experts + (work.pairs.indices ? 3 : 1);
        const auto rc = cudaMemsetAsync(s.counts, 0, counters * sizeof(int), stream);
        if (rc != cudaSuccess) return rc;
        assign<<<(p.rows * p.top + Threads - 1) / Threads, Threads, 0, stream>>>(s, ids, p);
        if (work.pairs.indices)
            schedule<true><<<p.experts, Threads, 0, stream>>>(s, p, work);
        else
            schedule<><<<p.experts, Threads, 0, stream>>>(s, p);
    }
    return cudaPeekAtLastError();
}
}

#include "exl3_register_pair.cuh"
#include "exl3_prefill_block.cuh"
#include "exl3_prefill_fused.cuh"

extern "C" int ampweave_sigmoid_expert_route(cudaStream_t stream, const float* logits,
    const float* bias, int* ids, float* scores, int rows, int experts, int top, float factor) {
    if (!stream || !logits || !bias || !ids || !scores || rows < 1 || rows > 4096
        || experts < 1 || experts > MaxExperts || top < 1 || top > MaxTop || top > experts
        || !isfinite(factor) || factor <= 0.f) return cudaErrorInvalidValue;
    route<Scoring::Sigmoid><<<rows, Threads, 0, stream>>>(
        logits, bias, nullptr, nullptr, ids, scores, experts, top, factor);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_sqrt_softplus_expert_route(cudaStream_t stream, const float* logits,
    const float* bias, const float* bias_vl, const uint8_t* vision, int* ids, float* scores,
    int rows, int experts, int top, float factor) {
    if (!stream || !logits || !bias || (vision && !bias_vl) || !ids || !scores
        || rows < 1 || rows > 4096 || experts < 1 || experts > MaxExperts
        || top < 1 || top > MaxTop || top > experts
        || !isfinite(factor) || factor <= 0.f) return cudaErrorInvalidValue;
    route<Scoring::SqrtSoftplus><<<rows, Threads, 0, stream>>>(
        logits, bias, bias_vl, vision, ids, scores, experts, top, factor);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_softmax_expert_route(cudaStream_t stream, const float* logits,
    int* ids, float* scores, int rows, int experts, int top) {
    if (!stream || !logits || !ids || !scores || rows < 1 || rows > 4096
        || experts < 1 || experts > MaxExperts || top < 1 || top > MaxTop || top > experts)
        return cudaErrorInvalidValue;
    route<Scoring::Softmax><<<rows, Threads, 0, stream>>>(
        logits, nullptr, nullptr, nullptr, ids, scores, experts, top, 1.f);
    return cudaPeekAtLastError();
}

extern "C" size_t ampweave_exl3_moe_workspace(const Shape* shape) {
    if (!shape || !valid(*shape)) return 0;
    const auto s = layout(nullptr, *shape);
    return shape->rows == 1 ? paired_scratch(nullptr, s, *shape).bytes : s.bytes;
}

extern "C" size_t ampweave_exl3_moe_pair_workspace(const Shape* shape) {
    if (!shape || !valid(*shape)) return 0;
    const auto s = layout(nullptr, *shape);
    return shape->rows == 1 || (shape->rows <= 4 && s.capacity == shape->rows * shape->top)
        ? paired_scratch(nullptr, s, *shape).bytes : s.bytes;
}

// Each DeepSeek verification group has at most eight rows. The gate and up
// projections can use one route schedule but must keep separate input scales.
template<int Bits>
static int deepseek_panel(cudaStream_t stream, Scratch s, PairedScratch second,
        const Bank* banks, Shape p, const half* x, const int* ids, const float* weights, float* out) {
    schedule_thin<<<1, Threads, 0, stream>>>(s, ids, p);
    prepare_input_pair<false><<<dim3(p.hidden / (Threads * 4), p.rows * p.top), Threads, 0, stream>>>(
        s, second.rotated, banks[0], banks[1], x, ids, p);
    if constexpr (Bits == 4)
        launch_paired<4, 2 * N>(stream, s, second, banks[0], banks[1], p);
    else
        project_paired_registers<Bits><<<dim3(p.intermediate / RegisterTile, 2 * s.capacity),
            RegisterThreads, 0, stream>>>(s, second, banks[0], banks[1], p);
    launch_prepare<true>(stream, true, s, banks[2], nullptr, ids, p, p.intermediate);
    if constexpr (Bits == 4)
        launch_tile<4, 2, 2 * N>(stream, s, banks[2], s.values, p.rows, p.intermediate, p.hidden);
    else
        project_in_registers<Bits><<<dim3(p.hidden / RegisterTile, s.capacity),
            RegisterThreads, 0, stream>>>(s, banks[2], s.values, p.rows, p.intermediate, p.hidden);
    combine<<<dim3(p.hidden / Threads, p.rows), Threads, 0, stream>>>(s, ids, weights, nullptr, out, p);
    return cudaGetLastError();
}

static int moe_pair_mode(cudaStream_t stream, const Bank* banks, const Shape* shape,
    const half* x, const int* ids, const float* weights, const float* shared_gate, float* out,
    void* workspace, size_t bytes, int pair_inputs, int pair_mode, cudaEvent_t shared_ready) {
    if (!stream || !banks || !shape || !valid(*shape) || !x || !ids || !weights || !out || !workspace
        || !supported(banks[0]) || !supported(banks[1]) || !supported(banks[2]))
        return cudaErrorInvalidValue;
    const auto p = *shape;
    const auto s = layout(workspace, p);
    const bool qwen4_shape = p.experts == 256 && p.top == 8 && p.hidden == 2048 && p.intermediate == 512;
    const bool by_route = p.rows >= 5 && qwen4_shape;
    const bool qwen4_k4 = qwen4_shape && banks[0].words == 64 && banks[0].codebook == 2
        && banks[1].words == 64 && banks[1].codebook == 2
        && banks[2].words == 64 && banks[2].codebook == 2;
    const bool compact = by_route && p.rows * p.top <= MaxPanelRoutes && qwen4_k4;
    if (bytes < s.bytes) return cudaErrorInvalidValue;
    const dim3 input_grid((p.hidden / 128 + 3) / 4, s.tile, s.capacity);
    const int words = banks[0].words;
    if (p.rows <= 8 && p.hidden == 5120 && p.intermediate == 2304
        && ((p.experts == 384 && p.top == 6) || (p.experts == 128 && p.top == 3))
        && !shared_gate && !shared_ready && s.capacity == p.rows * p.top
        && banks[1].words == words && banks[2].words == words
        && banks[0].codebook == 2 && banks[1].codebook == 2 && banks[2].codebook == 2) {
        const auto extra = paired_scratch(workspace, s, p);
        if (bytes >= extra.bytes) {
            if (words == 32) return deepseek_panel<2>(stream, s, extra, banks, p, x, ids, weights, out);
            if (words == 48) return deepseek_panel<3>(stream, s, extra, banks, p, x, ids, weights, out);
            if (words == 64) return deepseek_panel<4>(stream, s, extra, banks, p, x, ids, weights, out);
        }
    }
    const bool short_panel = (pair_mode & PairShortPanels) && 1 < p.rows && p.rows <= 4 && words == 64
        && s.capacity == p.rows * p.top;
    const bool paired = pair_inputs && (p.rows == 1 || short_panel) && p.intermediate % N == 0
        && (words == 64 || (words == 96 && p.intermediate % (2 * N)))
        && banks[1].words == words && banks[0].codebook == 2 && banks[1].codebook == 2;
    // Smaller batches use the short-panel expert kernels through 128 rows.
    const bool paired_prefill = (pair_mode & PairSm80) && qwen4_k4 && p.rows > 128;
    const auto groups = paired_prefill && p.rows >= 1024 ? prefill_groups(s, p) : PrefillGroups{};
    auto down = s;
    bool registers = false;
    if (paired && bytes >= paired_scratch(nullptr, s, p).bytes) {
        const auto extra = paired_scratch(workspace, s, p);
        // Gate and up share the route list, but have different EXL3 input scales.
        registers = (pair_mode & PairSm80) && qwen4_k4 && p.rows <= 3;
        if (registers) {
            prepare_thin_pair<<<dim3(input_grid.x, s.capacity, 2), Threads, 0, stream>>>(
                s, extra, banks[0], banks[1], x, ids, p);
        } else {
            schedule_thin<<<1, Threads, 0, stream>>>(s, ids, p);
            prepare_paired<<<dim3(input_grid.x, s.tile, 2 * s.capacity), Threads, 0, stream>>>(
                s, extra, banks[0], banks[1], x, p);
        }
        if (registers)
            project_paired_registers<<<dim3(p.intermediate / RegisterTile, 2 * s.capacity),
                RegisterThreads, 0, stream>>>(s, extra, banks[0], banks[1], p);
        else if (short_panel && p.intermediate % (2 * N) == 0)
            launch_paired<4, 2 * N>(stream, s, extra, banks[0], banks[1], p);
        else if (words == 64) launch_paired<4>(stream, s, extra, banks[0], banks[1], p);
        else launch_paired<6>(stream, s, extra, banks[0], banks[1], p);
    } else {
        cudaError_t rc;
        if (compact) {
            compact_groups<<<1, RouteThreads, 0, stream>>>(s, ids, p);
            rc = cudaPeekAtLastError();
        } else {
            rc = group_routes(stream, s, ids, p, groups);
        }
        if (rc != cudaSuccess) return rc;
        auto up = s;
        const bool paired_decode = (pair_mode & PairSm80) && qwen4_k4 && p.rows >= 5 && p.rows <= 128;
        if (paired_decode || paired_prefill) {
            // Up writes the front of values; the down projection reuses the whole slab later.
            up.rotated = reinterpret_cast<half*>(s.values + size_t(s.capacity) * s.tile * p.intermediate);
            const int columns = p.hidden / (Threads * 4);
            if (paired_decode)
                prepare_input_pair<false><<<dim3(columns, p.rows * p.top), Threads, 0, stream>>>(
                    s, up.rotated, banks[0], banks[1], x, ids, p);
            else
                prepare_input_pair<true><<<dim3(columns, p.rows), Threads, 0, stream>>>(
                    s, up.rotated, banks[0], banks[1], x, ids, p);
        } else {
            launch_prepare<false>(stream, by_route, s, banks[0], x, ids, p, p.hidden);
        }
        if (paired_decode) {
            const PairedScratch staged{up.rotated, s.bytes};
            // Diffuse routes favor more, smaller tiles. Both kernels inspect the
            // same count, so the inactive launch returns before loading weights.
            const int min_groups = (p.rows * p.top + 3) / 4;
            const dim3 grid(p.intermediate / PrefillCols, 2 * s.capacity);
            project_prefill_block<2, 1, false, false, true><<<grid, PrefillThreads, 0, stream>>>(
                s, banks[0], s.gate, p.rows, p.hidden, p.intermediate, {}, banks[1], up.rotated,
                min_groups);
            launch_paired<4, 2 * N, true>(stream, s, staged, banks[0], banks[1], p);
        } else if (paired_prefill) {
            // The fused activation must not overwrite the still-live gate inputs.
            down.rotated = reinterpret_cast<half*>(s.gate);
            rc = launch_prefill_fused(stream, s, banks[0], banks[1], banks[2], up.rotated, down.rotated, p, groups);
            if (rc != cudaSuccess) return rc;
        } else {
            launch_projection(stream, s, banks[0], s.gate, p.rows, p.hidden, p.intermediate);
            launch_prepare<false>(stream, by_route, s, banks[1], x, ids, p, p.hidden);
            launch_projection(stream, up, banks[1], s.values, p.rows, p.hidden, p.intermediate);
        }
    }
    if (!paired_prefill)
        launch_prepare<true>(stream, by_route, s, banks[2], nullptr, ids, p, p.intermediate);
    if (registers)
        launch_register_projection(stream, s, banks[2], s.values, p.rows, p.intermediate, p.hidden);
    else if (paired_prefill || ((pair_mode & PairSm80) && qwen4_k4 && p.rows >= 4 && p.rows <= 128)) {
        const auto rc = launch_prefill_block<2>(
            stream, down, banks[2], s.values, p.rows, p.intermediate, p.hidden, groups);
        if (rc != cudaSuccess) return rc;
    } else {
        launch_projection(stream, down, banks[2], s.values, p.rows, p.intermediate, p.hidden);
    }
    if (shared_ready) {
        const auto rc = cudaStreamWaitEvent(stream, shared_ready, 0);
        if (rc != cudaSuccess) return rc;
    }
    combine<<<dim3(p.hidden / Threads, p.rows), Threads, 0, stream>>>(s, ids, weights, shared_gate, out, p);
    return cudaGetLastError();
}


extern "C" int ampweave_exl3_moe_pair_mode(cudaStream_t stream, const Bank* banks, const Shape* shape,
    const half* x, const int* ids, const float* weights, const float* shared_gate, float* out,
    void* workspace, size_t bytes, int pair_inputs, int pair_mode) {
    return moe_pair_mode(stream, banks, shape, x, ids, weights, shared_gate, out,
        workspace, bytes, pair_inputs, pair_mode, nullptr);
}

extern "C" int ampweave_glm5_swiglu(cudaStream_t, half*, const half*, int, int, float);
using Qwen4Gemm = int(cudaStream_t, const half*, const half*, void*, int, int, int, int, int);
extern "C" Qwen4Gemm ampweave_prefetch_fp16_gemm_sm80;
using Qwen4Route = int(cudaStream_t, const half*, const half*, const half*, float*, float*, int);
extern "C" Qwen4Route ampweave_qwen4_prefill_route_with_shared_gate;

extern "C" int ampweave_softmax_expert_route_256x8(cudaStream_t, const float*, int*, float*, int);

namespace {
struct SharedOverlapCall {
    const half *input, *router, *shared_router;
    const half* matrices[3];
    half* intermediate[2];
    float *logits, *shared_gate;
    int* ids;
    float *gains, *output;
    void* scratch;
    size_t bytes;
};

int qwen4_shared(cudaStream_t stream, const SharedOverlapCall& x, int rows) {
    constexpr int Hidden = 2048, Inner = 512;
    auto* gate = x.intermediate[0];
    auto* up = x.intermediate[1];
    const auto gemm = ampweave_prefetch_fp16_gemm_sm80;
    if (const int rc = gemm(stream, x.input, x.matrices[0], gate, rows, Hidden, Inner, 1, 0)) return rc;
    if (const int rc = gemm(stream, x.input, x.matrices[1], up, rows, Hidden, Inner, 1, 0)) return rc;
    if (const int rc = ampweave_glm5_swiglu(stream, gate, up, rows, Inner, 0.f)) return rc;
    return gemm(stream, gate, x.matrices[2], x.output, rows, Inner, Hidden, 1, 1);
}
}

extern "C" int ampweave_qwen4_expert_overlap(cudaStream_t stream, cudaStream_t side,
        cudaEvent_t input_ready, cudaEvent_t shared_ready, const Bank* banks, const Shape* shape,
        const SharedOverlapCall* call, int pair_inputs, int pair_mode) {
    const auto& x = *call;
    const int rows = shape->rows;
    if (!side) return -1; // No work submitted; the caller can use the serial path.
    // The shared expert owns output until the routed projection is ready to combine.
    if (const auto rc = cudaEventRecord(input_ready, stream)) return rc;
    if (const auto rc = cudaStreamWaitEvent(side, input_ready, 0)) return rc;
    if (const int rc = qwen4_shared(side, x, rows)) return rc;
    if (const auto rc = cudaEventRecord(shared_ready, side)) return rc;
    if (const int rc = ampweave_qwen4_prefill_route_with_shared_gate(
            stream, x.input, x.router, x.shared_router, x.logits, x.shared_gate, rows))
        return rc;
    if (const int rc = ampweave_softmax_expert_route_256x8(stream, x.logits, x.ids, x.gains, rows))
        return rc;
    return moe_pair_mode(stream, banks, shape, x.input, x.ids, x.gains, x.shared_gate,
        x.output, x.scratch, x.bytes, pair_inputs, pair_mode, shared_ready);
}


extern "C" int ampweave_exl3_moe_variant(cudaStream_t stream, const Bank* banks, const Shape* shape,
    const half* x, const int* ids, const float* weights, const float* shared_gate, float* out,
    void* workspace, size_t bytes, int pair_inputs) {
    return ampweave_exl3_moe_pair_mode(stream, banks, shape, x, ids, weights, shared_gate, out,
        workspace, bytes, pair_inputs, 0);
}

extern "C" int ampweave_exl3_moe(cudaStream_t stream, const Bank* banks, const Shape* shape,
    const half* x, const int* ids, const float* weights, const float* shared_gate, float* out,
    void* workspace, size_t bytes) {
    return ampweave_exl3_moe_variant(stream, banks, shape, x, ids, weights, shared_gate, out,
        workspace, bytes, 0);
}

extern "C" int ampweave_dense_moe(cudaStream_t stream, const half* gate_up, const half* down,
    const Shape* shape, const half* x, const int* ids, const float* weights, const float* shared_gate,
    float* out, void* workspace, size_t bytes) {
    if (!stream || !shape || !valid(*shape) || !gate_up || !down || !x || !ids || !weights
        || !out || !workspace) return cudaErrorInvalidValue;
    const auto p = *shape;
    const auto s = layout(workspace, p);
    if (bytes < s.bytes) return cudaErrorInvalidValue;
    auto rc = group_routes(stream, s, ids, p);
    if (rc != cudaSuccess) return rc;
    dense_project<true><<<dim3(p.intermediate / DenseN, s.capacity), Threads, 0, stream>>>(s, gate_up, x, p);
    rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    dense_project<false><<<dim3(p.hidden / DenseN, s.capacity), Threads, 0, stream>>>(s, down, nullptr, p);
    rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    combine<<<dim3(p.hidden / Threads, p.rows), Threads, 0, stream>>>(s, ids, weights, shared_gate, out, p);
    return cudaGetLastError();
}

extern "C" size_t ampweave_hy4_exl3_workspace(const Shape* shape) {
    return shape && valid(*shape) ? layout(nullptr, *shape, true).bytes : 0;
}

extern "C" int ampweave_hy4_exl3(cudaStream_t stream, const Hy4Bank* banks, const Shape* shape,
    unsigned rates, const nv_bfloat16* x, const int* ids, const float* weights, nv_bfloat16* out,
    void* workspace, size_t bytes) {
    constexpr unsigned supported_rates = (1u << 4) | (1u << 5) | (1u << 8);
    if (!stream || !banks || !shape || !valid(*shape) || !x || !ids || !weights || !out || !workspace
        || rates == 0 || (rates & ~supported_rates)) return cudaErrorInvalidValue;
    for (int i = 0; i < 2; ++i)
        if (!banks[i].packed || !banks[i].input_scale || !banks[i].output_scale
            || !banks[i].offsets || !banks[i].bits) return cudaErrorInvalidValue;
    const auto p = *shape;
    const auto s = layout(workspace, p, true);
    if (bytes < s.bytes) return cudaErrorInvalidValue;
    const auto rc = group_routes(stream, s, ids, p);
    if (rc != cudaSuccess) return rc;
    const dim3 input_grid((p.hidden / 128 + 3) / 4, s.tile, s.capacity);
    prepare<false><<<input_grid, Threads, 0, stream>>>(s, banks[0], x, p, p.hidden);
    launch_hy4(stream, s, banks[0], rates, p.rows, p.hidden, 2 * p.intermediate);
    const dim3 down_grid((p.intermediate / 128 + 3) / 4, s.tile, s.capacity);
    prepare<true><<<down_grid, Threads, 0, stream>>>(s, banks[1], nullptr, p, p.intermediate);
    launch_hy4(stream, s, banks[1], rates, p.rows, p.intermediate, p.hidden);
    combine_hy4<<<dim3(p.hidden / Threads, p.rows), Threads, 0, stream>>>(s, ids, weights, out, p);
    return cudaGetLastError();
}

#include "draft_experts.cuh"
