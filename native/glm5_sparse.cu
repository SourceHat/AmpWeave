#include <cublas_v2.h>
#include <cub/block/block_exchange.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <type_traits>
#include "qsa_score.cuh"

extern "C" int ampweave_qsa_score_pools(cudaStream_t, const half*, const half*, uint16_t*, int, int);

namespace {
constexpr int Threads = 128;
constexpr int Page = 256;
constexpr int ScoreTile = 4096;
constexpr int MaxWinners = 512;
constexpr int ScoreItems = ScoreTile / Threads;
constexpr int PriorItems = MaxWinners / Threads;
constexpr int SortItems = (ScoreTile + MaxWinners) / Threads;
constexpr int PositionBits = 13;
constexpr uint32_t PositionMask = (1u << PositionBits) - 1;
static_assert(ScoreTile + MaxWinners <= PositionMask);
constexpr float H32 = 0.1767766952966369f;

struct Cache {
    half *fp16;
    uint8_t *quantized;
    half *scales;
    half *pooled;
    half *tail_keys;
    half *tail_gates;
};

struct Append {
    const half *latent;
    const half *keys;
    const half *gates;
    const float *ape;
    const uint32_t *pages;
    Cache cache;
    int base, rows, latent_width, index_width, group, tail_rows;
};

__device__ size_t locate(const uint32_t *pages, int pos) {
    return size_t(pages[pos / Page]) * Page + pos % Page;
}

__device__ float warp_sum(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__device__ float warp_max(float x) {
    for (int d = 16; d; d /= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

__device__ float h32(float x) {
    for (int d = 1; d < 32; d *= 2) {
        float neighbor = __shfl_xor_sync(0xffffffff, x, d);
        x = (threadIdx.x & d) ? neighbor - x : x + neighbor;
    }
    return x * H32;
}

__global__ void append_latent(Append a) {
    int row = blockIdx.x;
    size_t dst = locate(a.pages, a.base + row) * a.latent_width;
    for (int d = threadIdx.x; d < a.latent_width; d += Threads) {
        half val = a.latent[size_t(row) * a.latent_width + d];
        if (a.cache.fp16) {
            a.cache.fp16[dst + d] = val;
        } else {
            float x = h32(__half2float(val));
            float scale = warp_max(fabsf(x));
            int code = scale > 0.f ? __float2int_rd(x * (128.f / scale) + 128.f) : 128;
            a.cache.quantized[dst + d] = uint8_t(max(0, min(255, code)));
            if (!(d % 32)) a.cache.scales[(dst + d) / 32] = __float2half_rn(scale);
        }
    }
}

__global__ void complete_pools(Append a) {
    int pool = a.base / a.group + int(blockIdx.x);
    size_t dst = locate(a.pages, pool * a.group) / a.group * a.index_width;
    for (int d = threadIdx.x; d < a.index_width; d += Threads) {
        float gate[8], key[8], maximum = -CUDART_INF_F;
        for (int i = 0; i < a.group; ++i) {
            int token = pool * a.group + i;
            bool old = token < a.base;
            size_t at = size_t(old ? token % a.tail_rows : token - a.base) * a.index_width + d;
            gate[i] = __half2float(old ? a.cache.tail_gates[at] : a.gates[at])
                + a.ape[i * a.index_width + d];
            key[i] = __half2float(old ? a.cache.tail_keys[at] : a.keys[at]);
            maximum = fmaxf(maximum, gate[i]);
        }
        float total = 0.f, weighted = 0.f;
        for (int i = 0; i < a.group; ++i) {
            float w = expf(gate[i] - maximum);
            total += w;
            weighted = fmaf(w, key[i], weighted);
        }
        a.cache.pooled[dst + d] = __float2half_rn(weighted / total);
    }
}

__global__ void append_tail(Append a) {
    int row = max(0, a.rows - a.tail_rows) + int(blockIdx.x);
    size_t dst = size_t((a.base + row) % a.tail_rows) * a.index_width;
    for (int d = threadIdx.x; d < a.index_width; d += Threads) {
        a.cache.tail_keys[dst + d] = a.keys[size_t(row) * a.index_width + d];
        a.cache.tail_gates[dst + d] = a.gates[size_t(row) * a.index_width + d];
    }
}

template <typename T>
__device__ float norm_value(T x) { return float(x); }

template <>
__device__ float norm_value(half x) { return __half2float(x); }

template <typename T>
__global__ void normalize(const T *input, const float *w, const float *bias,
                          half *out, int width, float eps) {
    __shared__ float sums[Threads / 32], squares[Threads / 32];
    int tid = threadIdx.x;
    size_t row = size_t(blockIdx.x) * width;
    float s = 0.f, q = 0.f;
    for (int d = tid; d < width; d += Threads) {
        float x = norm_value(input[row + d]);
        if (bias) s += x;
        q = fmaf(x, x, q);
    }
    s = warp_sum(s);
    q = warp_sum(q);
    if (!(tid % 32)) {
        sums[tid / 32] = s;
        squares[tid / 32] = q;
    }
    __syncthreads();
    if (tid < 32) {
        s = warp_sum(tid < Threads / 32 ? sums[tid] : 0.f) / width;
        q = warp_sum(tid < Threads / 32 ? squares[tid] : 0.f) / width;
        if (!tid) {
            sums[0] = s;
            squares[0] = rsqrtf(fmaxf(0.f, q - s * s) + eps);
        }
    }
    __syncthreads();
    for (int d = tid; d < width; d += Threads) {
        float x = norm_value(input[row + d]);
        float normalized = bias ? fmaf((x - sums[0]) * squares[0], w[d], bias[d])
                                : (x * w[d]) * squares[0];
        out[row + d] = __float2half_rn(normalized);
    }
}

__global__ void head_layout(const half *src, half *dst, int rows, int heads, int width, bool to_heads) {
    size_t flat = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (flat >= size_t(rows) * heads * width) return;
    size_t row = flat / (heads * width), h = flat / width % heads;
    size_t reordered = (h * rows + row) * width + flat % width;
    if (to_heads) dst[reordered] = src[flat];
    else dst[flat] = src[reordered];
}

__global__ void gather_pools(const half *pooled, const uint32_t *pages, half *dst,
                             int first, int width, int group) {
    size_t at = locate(pages, (first + int(blockIdx.x)) * group) / group * width;
    for (int d = threadIdx.x; d < width; d += Threads)
        dst[size_t(blockIdx.x) * width + d] = pooled[at + d];
}

__device__ float previous_score(uint64_t rank) {
    const uint32_t score = rank >> 32;
    return __uint_as_float(score ^ ((score & 0x80000000u) ? 0x80000000u : 0xffffffffu));
}

__device__ uint32_t expand_ordered_score(uint32_t score) {
    const half value = __ushort_as_half(score ^ ((score & 0x8000u) ? 0x8000u : 0xffffu));
    const uint32_t bits = __float_as_uint(__half2float(value));
    return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

template<int Items>
__device__ void store_winner_ranks(const uint32_t (&keys)[Items], const uint32_t *previous_positions,
                                    uint64_t *kept, int budget, int first) {
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int out = int(threadIdx.x) + i * Threads;
        if (out >= budget) break;
        const uint32_t key = keys[i];
        uint64_t rank = 0;
        if (key) {
            const int origin = PositionMask - (key & PositionMask);
            const uint32_t position = origin < MaxWinners ? previous_positions[origin]
                : UINT32_MAX - uint32_t(first + origin - MaxWinners);
            rank = (uint64_t(expand_ordered_score(key >> PositionBits)) << 32) | position;
        }
        kept[out] = rank;
    }
}

template<typename Score, bool Prune>
__device__ __forceinline__ void merge_pools(const Score *dots, const half *weights, uint64_t *winners,
        int heads, int width, int budget, int base, int group, int first, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    constexpr bool StableScore = std::is_same_v<Score, uint16_t> && !Prune;
#else
    constexpr bool StableScore = false;
#endif
    using Sort = cub::BlockRadixSort<uint32_t, Threads, SortItems>;
    using Exchange = cub::BlockExchange<uint32_t, Threads, SortItems>;
    using ShortSort = cub::BlockRadixSort<uint32_t, Threads, 2 * PriorItems>;
    using Scan = cub::BlockScan<int, Threads, cub::BLOCK_SCAN_WARP_SCANS>;
    union Scratch {
        typename Sort::TempStorage full;
        typename ShortSort::TempStorage narrow;
        typename Scan::TempStorage counts;
        std::conditional_t<StableScore, typename Exchange::TempStorage, char> exchange;
    };
    __shared__ Scratch scratch;
    __shared__ uint32_t previous_positions[MaxWinners];
    __shared__ uint32_t survivors[Prune ? MaxWinners : 1];
    uint32_t keys[SortItems];
    int row = blockIdx.x, full = (base + row + 1) / group;
    uint64_t *kept = winners + size_t(row) * budget;
    const int valid = max(0, min(count, full - first));
    uint32_t cutoff = 0;
    if constexpr (Prune) {
        if (!valid) return;
        const uint64_t boundary = kept[budget - 1];
        if (boundary) cutoff = order_half_score(previous_score(boundary));
    }
    int live = 0;
    const float scale = rsqrtf(float(width)) * (weights ? rsqrtf(float(heads)) : 1.f);
    #pragma unroll
    for (int i = 0; i < SortItems; ++i) {
        int col = int(threadIdx.x) + i * Threads;
        if constexpr (StableScore) col += i < PriorItems ? ScoreTile : -MaxWinners;
        uint32_t key = 0;
        if (col < valid) {
            uint32_t score_order;
            if constexpr (std::is_same_v<Score, float>) {
                float score = 0.f;
                for (int h = 0; h < heads; ++h) {
                    float dot = dots[(size_t(row) * heads + h) * count + col];
                    if (weights)
                        score = fmaf(fmaxf(0.f, dot), __half2float(weights[row * heads + h]), score);
                    else
                        score += fmaxf(0.f, dot);
                }
                score_order = order_half_score(score * scale);
            } else {
                score_order = dots[size_t(row) * count + col];
            }
            // Earlier tiles win tied scores, including against the cutoff.
            if (!Prune || !cutoff || score_order > cutoff) {
                key = (score_order << PositionBits) | (PositionMask - (MaxWinners + col));
                if constexpr (Prune) ++live;
            }
        } else if (col >= ScoreTile && col < ScoreTile + budget && first) {
            const int prior = col - ScoreTile;
            const uint64_t rank = kept[prior];
            previous_positions[prior] = uint32_t(rank);
            // Earlier tiles win ties. Their sorted entries retain logical order.
            if (rank) key = (order_half_score(previous_score(rank)) << PositionBits)
                | (PositionMask - prior);
        }
        keys[i] = key;
    }
    if constexpr (Prune) {
        if (cutoff) {
            int offset, total;
            Scan(scratch.counts).ExclusiveSum(live, offset, total);
            if (!total) return;
            if (total <= MaxWinners) {
                // The compact tile and the retained winners fit one 1024-key sort.
                #pragma unroll
                for (int i = 0; i < ScoreItems; ++i)
                    if (keys[i]) survivors[offset++] = keys[i];
                __syncthreads();
                uint32_t narrow[2 * PriorItems];
                #pragma unroll
                for (int i = 0; i < PriorItems; ++i) {
                    const int col = int(threadIdx.x) + i * Threads;
                    narrow[i] = col < total ? survivors[col] : 0;
                    narrow[i + PriorItems] = keys[ScoreItems + i];
                }
                ShortSort(scratch.narrow).SortDescendingBlockedToStriped(narrow, 0, PositionBits + 16);
                store_winner_ranks(narrow, previous_positions, kept, budget, first);
                return;
            }
        }
    }
    if constexpr (StableScore) {
        // Stable score ordering preserves old winners before new pools on ties.
        Exchange(scratch.exchange).StripedToBlocked(keys);
        __syncthreads();
        Sort(scratch.full).SortDescendingBlockedToStriped(keys, PositionBits, PositionBits + 16);
    } else {
        __syncthreads();
        Sort(scratch.full).SortDescendingBlockedToStriped(keys, 0, PositionBits + 16);
    }
    store_winner_ranks(keys, previous_positions, kept, budget, first);
}

template<typename Score>
__global__ void top_pools(const Score *dots, const half *weights, uint64_t *winners,
                          int heads, int width, int budget, int base, int group, int first, int count) {
    merge_pools<Score, false>(dots, weights, winners, heads, width, budget, base, group, first, count);
}

__global__ void __launch_bounds__(Threads, 4) prune_pools(const uint16_t *scores, uint64_t *winners,
        int budget, int base, int group, int first, int count) {
    merge_pools<uint16_t, true>(scores, nullptr, winners, 4, 128, budget, base, group, first, count);
}

struct Gather {
    Cache cache;
    const uint32_t *pages;
    const uint64_t *winners;
    half *output;
    int base, rows, count, width, budget, group, tail, sparse;
};

__device__ int kept_rows(Gather a, int visible) {
    int pools = visible / a.group;
    return pools <= a.budget ? visible
        : a.budget * a.group + (a.tail ? visible % a.group : 0);
}

__global__ void gather_latent(Gather a) {
    int row = blockIdx.y, i = blockIdx.x;
    int visible = a.base + row + 1, full = visible / a.group;
    int position = i;
    bool valid = !a.sparse || i < kept_rows(a, visible);
    if (a.sparse && valid && full > a.budget) {
        if (i < a.budget * a.group) {
            uint64_t winner = a.winners[size_t(row) * a.budget + i / a.group];
            uint32_t pool = UINT32_MAX - uint32_t(winner);
            valid = winner && pool < uint32_t(full);
            if (valid) position = int(pool) * a.group + i % a.group;
        } else {
            position = full * a.group + i - a.budget * a.group;
        }
    }
    size_t src = valid ? locate(a.pages, position) * a.width : 0;
    half *out = a.output + (size_t(row) * a.count + i) * a.width;
    for (int d = threadIdx.x; d < a.width; d += Threads) {
        float value = 0.f;
        if (valid) {
            if (a.cache.fp16) value = __half2float(a.cache.fp16[src + d]);
            else {
                float scale = __half2float(a.cache.scales[(src + d) / 32]) / 128.f;
                float decoded = (float(a.cache.quantized[src + d]) - 127.5f) * scale;
                value = h32(__half2float(__float2half_rn(decoded)));
            }
        }
        out[d] = __float2half_rn(value);
    }
}

__global__ void probabilities(const float *scores, half *out, int heads, int count,
                               int base, int budget, int group, int tail, float scale) {
    __shared__ float parts[Threads / 32], maximum, denom;
    int row = blockIdx.x / heads, visible = base + row + 1;
    int n = visible / group <= budget
        ? visible : budget * group + (tail ? visible % group : 0);
    size_t offset = size_t(blockIdx.x) * count;
    int tid = threadIdx.x;
    float m = -CUDART_INF_F;
    for (int i = tid; i < n; i += Threads) m = fmaxf(m, scores[offset + i] * scale);
    m = warp_max(m);
    if (!(tid % 32)) parts[tid / 32] = m;
    __syncthreads();
    if (tid < 32) {
        m = warp_max(tid < Threads / 32 ? parts[tid] : -CUDART_INF_F);
        if (!tid) maximum = m;
    }
    __syncthreads();
    float d = 0.f;
    for (int i = tid; i < n; i += Threads) d += expf(scores[offset + i] * scale - maximum);
    d = warp_sum(d);
    if (!(tid % 32)) parts[tid / 32] = d;
    __syncthreads();
    if (tid < 32) {
        d = warp_sum(tid < Threads / 32 ? parts[tid] : 0.f);
        if (!tid) denom = 1.f / d;
    }
    __syncthreads();
    for (int i = tid; i < count; i += Threads)
        out[offset + i] = __float2half_rn(i < n ? expf(scores[offset + i] * scale - maximum) * denom : 0.f);
}
}

extern "C" int ampweave_glm5_append(cudaStream_t s, const Append *a) {
    append_latent<<<a->rows, Threads, 0, s>>>(*a);
    int pools = (a->base + a->rows) / a->group - a->base / a->group;
    if (pools) complete_pools<<<pools, Threads, 0, s>>>(*a);
    append_tail<<<min(a->rows, a->tail_rows), Threads, 0, s>>>(*a);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_norm(cudaStream_t s, const void *x, const float *w, const float *b,
                                  half *out, int rows, int width, float eps, int fp32) {
    if (fp32)
        normalize<<<rows, Threads, 0, s>>>(static_cast<const float *>(x), w, b, out, width, eps);
    else
        normalize<<<rows, Threads, 0, s>>>(static_cast<const half *>(x), w, b, out, width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_head_layout(cudaStream_t s, const half *x, half *out,
                                          int rows, int heads, int width, int to_heads) {
    int n = rows * heads * width;
    head_layout<<<(n + Threads - 1) / Threads, Threads, 0, s>>>(x, out, rows, heads, width, to_heads);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_gather_pools(cudaStream_t s, const half *pooled, const uint32_t *pages,
                                           half *dst, int first, int count, int width, int group) {
    gather_pools<<<count, Threads, 0, s>>>(pooled, pages, dst, first, width, group);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_top_pools(cudaStream_t s, const float *dots, const half *weights,
                                        uint64_t *winners, int rows, int heads, int width, int budget,
                                        int base, int group, int first, int count) {
    top_pools<<<rows, Threads, 0, s>>>(dots, weights, winners, heads, width, budget, base, group, first, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qsa_select_scored_pools(cudaStream_t stream, const uint16_t *scores,
        uint64_t *winners, int rows, int budget, int base, int group, int first, int count,
        int prune) {
    if (!stream || !scores || !winners || rows < 1 || rows > 128 || budget < 1
        || budget > MaxWinners || group < 1 || count < 1 || count > ScoreTile)
        return cudaErrorInvalidValue;
    if (prune && first)
        prune_pools<<<rows, Threads, 0, stream>>>(scores, winners, budget, base, group, first, count);
    else
        top_pools<<<rows, Threads, 0, stream>>>(
            scores, nullptr, winners, 4, 128, budget, base, group, first, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qsa_score_and_select(cudaStream_t stream, const half* queries, const half* keys,
        uint16_t* scores, uint64_t* winners, int rows, int budget, int base, int group,
        int first, int count, int prune) {
    if (!stream || !queries || !keys || !scores || !winners || rows < 1 || rows > 128 ||
        budget < 1 || budget > MaxWinners || group < 1 || count < 1 || count > ScoreTile)
        return cudaErrorInvalidValue;
    const auto code = ampweave_qsa_score_pools(stream, queries, keys, scores, rows, count);
    if (code != cudaSuccess) return code;
    return ampweave_qsa_select_scored_pools(stream, scores, winners, rows, budget, base, group,
        first, count, prune);
}

extern "C" int ampweave_glm5_gather_latent(cudaStream_t s, const Gather *a) {
    gather_latent<<<dim3(a->count, a->sparse ? a->rows : 1), Threads, 0, s>>>(*a);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_probabilities(cudaStream_t s, const float *logits, half *out,
                                            int rows, int heads, int count, int base, int budget,
                                            int group, int tail, float scale) {
    probabilities<<<rows * heads, Threads, 0, s>>>(logits, out, heads, count, base, budget, group, tail, scale);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_bmm(void *handle, const half *a, const half *w, void *out,
                                 int m, int k, int n, int batches, int transpose, int fp32) {
    float alpha = 1.f, beta = 0.f;
    cublasStatus_t rc = cublasGemmStridedBatchedEx(
        static_cast<cublasHandle_t>(handle), transpose ? CUBLAS_OP_T : CUBLAS_OP_N,
        CUBLAS_OP_N, n, m, k, &alpha, w, CUDA_R_16F, transpose ? k : n, int64_t(k) * n,
        a, CUDA_R_16F, k, int64_t(m) * k, &beta, out, fp32 ? CUDA_R_32F : CUDA_R_16F, n,
        int64_t(m) * n, batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return rc == CUBLAS_STATUS_SUCCESS ? 0 : -300 - int(rc);
}
