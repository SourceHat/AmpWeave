#include <cub/block/block_exchange.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "qsa_score.cuh"
#include <cstdint>
#include <type_traits>

extern "C" int ampweave_qsa_select_scored_pools(cudaStream_t, const uint16_t*, uint64_t*,
    int, int, int, int, int, int, int);

namespace {
constexpr int Width = 128;
constexpr int Page = 256;
struct Update {
    const half *qk, *q_norm, *k_norm;
    const float *freq;
    const uint32_t *pages;
    half *query, *pool, *tail;
    int rows, heads, base, group, ring, rotary, stride;
    float eps;
};

__device__ void norm_rope(float x, const half* weight, half* out, const float* freq,
                          int position, int rotary, float eps) {
    using Reduce = cub::BlockReduce<float, Width>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ float rms;
    __shared__ half normalized[Width];
    const int d = threadIdx.x;
    const float square = Reduce(scratch).Sum(x * x);
    if (!d) rms = rsqrtf(square / Width + eps);
    __syncthreads();
    half y = __float2half_rn(x * rms * (1.f + __half2float(weight[d])));
    normalized[d] = y;
    __syncthreads();
    if (d < rotary) {
        const int half_dim = rotary / 2, pair = d % half_dim;
        float sn, cs;
        sincosf(float(position) * freq[pair], &sn, &cs);
        half other = normalized[d < half_dim ? d + half_dim : pair];
        half along = __hmul(y, __float2half_rn(cs));
        half across = __hmul(other, __float2half_rn(sn));
        y = d < half_dim ? __hsub(along, across) : __hadd(along, across);
    }
    out[d] = y;
}

__device__ __forceinline__ void normalize_query(const Update& p, int row, int h) {
    size_t src = size_t(row) * p.stride + h * Width;
    size_t dst = (size_t(row) * p.heads + h) * Width;
    norm_rope(__half2float(p.qk[src + threadIdx.x]), p.q_norm, p.query + dst,
              p.freq, p.base + row, p.rotary, p.eps);
}

__global__ void queries(Update p) {
    normalize_query(p, blockIdx.x, blockIdx.y);
}

__device__ __forceinline__ const half* raw_key(const Update& p, int row) {
    return p.qk + (size_t(row) + 1) * p.stride - Width;
}

__device__ __forceinline__ void write_pool(const Update& p, int start) {
    const int d = threadIdx.x;
    float sum = 0.f;
    for (int i = 0; i < p.group; ++i) {
        const int token = start + i;
        if (token < p.base)
            sum += __half2float(p.tail[size_t(token % p.ring) * Width + d]);
        else
            sum += __half2float(raw_key(p, token - p.base)[d]);
    }
    size_t dst = size_t(p.pages[start / Page]) * (Page / p.group)
                 + start % Page / p.group;
    const float mean = __half2float(__float2half_rn(sum / p.group));
    norm_rope(mean, p.k_norm, p.pool + dst * Width, p.freq, start, p.rotary, p.eps);
}

__global__ void pools(Update p) {
    write_pool(p, (p.base / p.group + int(blockIdx.x)) * p.group);
}

__device__ __forceinline__ void write_tail(const Update& p, int row) {
    const size_t dst = size_t((p.base + row) % p.ring) * Width;
    p.tail[dst + threadIdx.x] = raw_key(p, row)[threadIdx.x];
}

__global__ void tail(Update p, int first) {
    write_tail(p, first + blockIdx.x);
}

constexpr int ShortRows = 5, BatchLanes = 8;
struct ShortUpdates { Update lanes[BatchLanes]; };
static_assert(sizeof(ShortUpdates) <= 4096);

__global__ void update_short(__grid_constant__ const ShortUpdates updates) {
    const auto& p = updates.lanes[blockIdx.y];
    if (blockIdx.x) {
        const int i = blockIdx.x - 1;
        if (p.query && i < p.rows * p.heads) normalize_query(p, i / p.heads, i % p.heads);
        return;
    }
    // Read every completed pool before overwriting any of this lane's ring slots.
    const int end = (p.base + p.rows) / p.group * p.group;
    for (int start = p.base / p.group * p.group; start < end; start += p.group) {
        write_pool(p, start);
        if (start + p.group < end) __syncthreads();
    }
    for (int row = max(0, p.rows - p.ring); row < p.rows; ++row) write_tail(p, row);
}

bool valid_update(const Update& p) {
    return p.qk && p.k_norm && p.freq && p.pages && p.pool && p.tail &&
        p.rows >= 1 && p.rows <= 4096 && p.heads >= 1 && p.heads <= 16 &&
        (p.stride == Width || p.stride == (p.heads + 1) * Width) &&
        (!p.query || (p.q_norm && p.stride != Width)) &&
        p.base >= 0 && p.base <= INT32_MAX - p.rows && p.group >= 2 && Page % p.group == 0 &&
        p.rotary >= 2 && p.rotary <= Width && p.rotary % 2 == 0 && p.ring >= p.group - 1 && p.eps > 0;
}
} // namespace

extern "C" int ampweave_qsa_update(cudaStream_t stream, const Update* call) {
    if (!stream || !call) return cudaErrorInvalidValue;
    const Update p = *call;
    if (!valid_update(p)) return cudaErrorInvalidValue;
    if (p.query) queries<<<dim3(p.rows, p.heads), Width, 0, stream>>>(p);
    const int complete = (p.base + p.rows) / p.group - p.base / p.group;
    if (complete) pools<<<complete, Width, 0, stream>>>(p);
    const int keep = min(p.rows, p.ring);
    tail<<<keep, Width, 0, stream>>>(p, p.rows - keep);
    return cudaGetLastError();
}

extern "C" int ampweave_qsa_update_short(cudaStream_t stream, const Update* calls, int count) {
    if (!stream || !calls || count < 1 || count > BatchLanes) return cudaErrorInvalidValue;
    ShortUpdates updates{};
    int queries = 0;
    for (int i = 0; i < count; ++i) {
        const auto& p = calls[i];
        if (!valid_update(p) || p.rows > ShortRows || p.heads != 4 || p.group != 4)
            return cudaErrorInvalidValue;
        updates.lanes[i] = p;
        if (p.query) queries = max(queries, p.rows * p.heads);
    }
    update_short<<<dim3(1 + queries, count), Width, 0, stream>>>(updates);
    return cudaGetLastError();
}

namespace qsa_fold {
constexpr int Width = 128, Heads = 4, Columns = 64, Threads = 128;
constexpr int Pack = 8, Pitch = Width + Pack;
constexpr int ScoreTile = 4096, PagedGroup = 4;
static_assert(Columns == Page / PagedGroup);

__device__ __forceinline__ unsigned shared(const half* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

template<int Height>
__device__ __forceinline__ void stage(half* dst, const half* src, int active) {
    #pragma unroll
    for (int i = threadIdx.x; i < Height * (Width / Pack); i += Threads) {
        const int r = i / (Width / Pack), c = i % (Width / Pack) * Pack;
        const auto* p = r < active ? src + r * Width + c : src;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
            :: "r"(shared(dst + r * Pitch + c)), "l"(p), "r"(r < active ? 16 : 0) : "memory");
    }
}

template<int M, bool Paged, int Grouping = 1, bool FastFold = false>
__global__ void score(const half* queries, const half* keys, uint16_t* out, int rows, int columns,
                      const uint32_t* pages, int score_width) {
    __shared__ __align__(32) half q[M * Pitch];
    __shared__ __align__(32) half k[Columns * Pitch];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int panel = blockIdx.y * Grouping + blockIdx.x % Grouping;
    const int page = blockIdx.x / Grouping;
    const int row = panel * M / Heads, col = page * Columns;
    if constexpr (Grouping > 1) if (row >= rows) return;
    stage<M>(q, queries + row * (Heads * Width), (rows - row) * Heads);
    const size_t first_key = Paged ? size_t(pages[page]) * Columns : size_t(col);
    stage<Columns>(k, keys + first_key * Width, columns - col);
    const int first_score = Paged ? col / ScoreTile * ScoreTile : 0;
    const int stride = Paged ? min(ScoreTile, columns - first_score) : columns;
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float acc[M / 16][2][4] = {};
    #pragma unroll
    for (int d = 0; d < Width; d += 16) {
        unsigned a[M / 16][4];
        #pragma unroll
        for (int m = 0; m < M / 16; ++m) {
            unsigned addr = shared(q + (16 * m + lane % 16) * Pitch + d + lane / 16 * Pack);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a[m][0]), "=r"(a[m][1]), "=r"(a[m][2]), "=r"(a[m][3]) : "r"(addr) : "memory");
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            unsigned addr = shared(k + (16 * warp + 8 * n + lane % 8) * Pitch + d + (lane / 8 % 2) * Pack);
            unsigned b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
            #pragma unroll
            for (int m = 0; m < M / 16; ++m) {
                auto& c = acc[m][n];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), "r"(b0), "r"(b1));
            }
        }
    }

    // A lane owns two columns of head h and the same columns two queries
    // later. Lanes four apart own adjacent heads of that same output.
    const int leader = lane & ~12;
    // Use the same runtime reciprocal square root as the reference ranker.
    const float scale = rsqrtf(float(score_width));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    constexpr bool DirectFold = FastFold;
#else
    constexpr bool DirectFold = false;
#endif
    if constexpr (!DirectFold) {
        #pragma unroll
        for (int m = 0; m < M / 16; ++m) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = fmaxf(0.f, acc[m][n][i]);
                    float sum = 0.f;
                    #pragma unroll
                    for (int h = 0; h < Heads; ++h)
                        sum += __shfl_sync(0xffffffff, v, leader + 4 * h);
                    const int r = row + 4 * m + lane / 16 + (i / 2) * 2;
                    const int c = col + 16 * warp + 8 * n + (lane % 4) * 2 + i % 2;
                    if (lane == leader && r < rows && c < columns)
                        out[size_t(first_score) * rows + size_t(r) * stride + c - first_score]
                            = uint16_t(order_half_score(sum * scale));
                }
            }
        }
    } else {
        #pragma unroll
        for (int m = 0; m < M / 16; ++m) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; i += 2) {
                    const auto reduce = [&](float v) {
                        v = fmaxf(0.f, v);
                        float sum = v;  // The storing lane already holds head zero.
                        #pragma unroll
                        for (int h = 1; h < Heads; ++h)
                            sum += __shfl_sync(0xffffffff, v, leader + 4 * h);
                        return sum * scale;
                    };
                    const float x = reduce(acc[m][n][i]), y = reduce(acc[m][n][i+1]);
                    const int r = row + 4 * m + lane / 16 + i;
                    const int c = col + 16 * warp + 8 * n + (lane % 4) * 2;
                    if (lane == leader && r < rows && c < columns) {
                        auto* dest = out + size_t(first_score) * rows + size_t(r) * stride + c - first_score;
                        // A sum of rectified heads has a nonnegative binary16 ordering.
                        dest[0] = __half_as_ushort(__float2half_rn(x)) | 0x8000u;
                        if (c + 1 < columns)
                            dest[1] = __half_as_ushort(__float2half_rn(y)) | 0x8000u;
                    }
                }
            }
        }
    }
}

template<bool Paged = false>
inline int launch(cudaStream_t stream, const half* queries, const half* keys,
                  uint16_t* scores, int rows, int columns, const uint32_t* pages = nullptr) {
    const int x = (columns + Columns - 1) / Columns;
    if (rows <= 4)
        score<16, Paged><<<x, Threads, 0, stream>>>(queries, keys, scores, rows, columns, pages, Width);
    else
        score<32, Paged><<<dim3(x, (rows + 7) / 8), Threads, 0, stream>>>(
            queries, keys, scores, rows, columns, pages, Width);
    return cudaPeekAtLastError();
}
template<int M, int Grouping, bool FastFold = false>
int launch_paged(cudaStream_t stream, const half* queries, const half* keys,
        uint16_t* scores, int rows, int columns, const uint32_t* pages) {
    const int query_panels = (rows + M / Heads - 1) / (M / Heads);
    const int key_pages = (columns + Columns - 1) / Columns;
    const dim3 grid(key_pages * Grouping, (query_panels + Grouping - 1) / Grouping);
    score<M, true, Grouping, FastFold><<<grid, Threads, 0, stream>>>(
        queries, keys, scores, rows, columns, pages, Width);
    return cudaPeekAtLastError();
}

}

extern "C" int ampweave_qsa_score_pools(cudaStream_t stream, const half* queries, const half* keys,
        uint16_t* scores, int rows, int columns) {
    return qsa_fold::launch(stream, queries, keys, scores, rows, columns);
}

extern "C" int ampweave_qsa_select_paged_tile(cudaStream_t stream,
        const half* queries, const half* pool, const uint32_t* pages,
        uint16_t* scores, uint64_t* winners, int rows, int budget,
        int base, int first, int count, int prune) {
    using namespace qsa_fold;
    if (!stream || !queries || !pool || !pages || !scores || !winners
            || rows < 1 || rows > 128 || budget < 1 || budget > 512
            || base < 0 || base > INT32_MAX - rows || first < 0 || first % Columns
            || count < 1 || count > ScoreTile) return cudaErrorInvalidValue;
    const int code = launch<true>(stream, queries, pool, scores, rows, count,
        pages + first / Columns);
    if (code != cudaSuccess) return code;
    return ampweave_qsa_select_scored_pools(stream, scores, winners, rows, budget,
        base, PagedGroup, first, count, prune);
}

namespace qsa_rank {
constexpr int Tile = qsa_fold::ScoreTile, Group = qsa_fold::PagedGroup;
constexpr int Threads = 128, Items = Tile / Threads, MaxBudget = 512, PosBits = 12;
static_assert((1 << PosBits) == Tile);

__device__ uint64_t expand_rank(uint32_t key, int first) {
    if (!key) return 0;
    const uint32_t score = key >> PosBits;
    const half value = __ushort_as_half(score ^ ((score & 0x8000u) ? 0x8000u : 0xffffu));
    const uint32_t bits = __float_as_uint(__half2float(value));
    const uint32_t ordered = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    const int position = first + Tile - 1 - (key & (Tile - 1));
    return (uint64_t(ordered) << 32) | (UINT32_MAX - uint32_t(position));
}

template<int VectorWords = 0, bool OmitHighBit = false>
__global__ void rank_tiles(const uint16_t* scores, uint64_t* winners,
        int rows, int budget, int base, int pools) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    constexpr int DirectWords = VectorWords;
    constexpr bool ShortDigits = OmitHighBit;
#else
    constexpr int DirectWords = 0;
    constexpr bool ShortDigits = false;
#endif
    using Sort = cub::BlockRadixSort<uint32_t, Threads, Items>;
    using FastSort = std::conditional_t<ShortDigits,
        cub::BlockRadixSort<uint32_t, Threads, Items, cub::NullType, 5>, Sort>;
    using Exchange = cub::BlockExchange<uint32_t, Threads, Items>;
    union Scratch {
        Sort::TempStorage sort;
        typename FastSort::TempStorage fast;
        Exchange::TempStorage exchange;
    };
    __shared__ Scratch tmp;
    const int row = blockIdx.x, first = int(blockIdx.y) * Tile;
    const int count = min(Tile, pools - first);
    const int valid = max(0, min(count, (base + row + 1) / Group - first));
    const auto* in = scores + size_t(first) * rows + size_t(row) * count;
    auto* out = winners + (size_t(blockIdx.y) * rows + row) * budget;
    uint32_t keys[Items];
    // Each lane reads its stable contiguous input slice. The same score bits
    // are sorted, so identical scores retain ascending logical position.
    const bool direct = DirectWords && valid == Tile && uintptr_t(in) % (4 * max(1, DirectWords)) == 0;
    if (direct) {
        if constexpr (DirectWords > 0) {
            const int first = threadIdx.x * Items;
            #pragma unroll
            for (int i = 0; i < Items; i += 2 * DirectWords) {
                const int col = first + i;
                uint32_t value[DirectWords];
                if constexpr (DirectWords == 4) {
                    const auto v = *reinterpret_cast<const uint4*>(in + col);
                    value[0] = v.x; value[1] = v.y; value[2] = v.z; value[3] = v.w;
                } else {
                    const auto v = *reinterpret_cast<const uint2*>(in + col);
                    value[0] = v.x; value[1] = v.y;
                }
                #pragma unroll
                for (int j = 0; j < DirectWords; ++j) {
                    keys[i + 2*j] = ((value[j] & 0xffffu) << PosBits) | (Tile - 1 - col - 2*j);
                    keys[i + 2*j + 1] = ((value[j] >> 16) << PosBits) | (Tile - 2 - col - 2*j);
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int col = threadIdx.x + i * Threads;
            keys[i] = col < valid ? (uint32_t(in[col]) << PosBits) | (Tile - 1 - col) : 0;
        }
        Exchange(tmp.exchange).StripedToBlocked(keys);
        __syncthreads();
    }
    // Complete tiles from the fast score writer all have the high bit set.
    if (ShortDigits && direct)
        FastSort(tmp.fast).SortDescendingBlockedToStriped(keys, PosBits, PosBits + 15);
    else
        Sort(tmp.sort).SortDescendingBlockedToStriped(keys, PosBits, PosBits + 16);
    #pragma unroll
    for (int i = 0; i < MaxBudget / Threads; ++i) {
        const int at = threadIdx.x + i * Threads;
        if (at < budget) out[at] = expand_rank(keys[i], first);
    }
}

template<int Run = 1>
__global__ void merge_pairs(const uint64_t* in, uint64_t* out, int rows, int budget, int tiles) {
    __shared__ uint64_t a[MaxBudget], b[MaxBudget];
    const int row = blockIdx.x, tile = 2 * blockIdx.y;
    const auto* left = in + (size_t(tile) * rows + row) * budget;
    auto* dest = out + (size_t(blockIdx.y) * rows + row) * budget;
    if (tile + 1 == tiles) {
        for (int j = threadIdx.x; j < budget; j += Threads) dest[j] = left[j];
        return;
    }
    const auto* right = left + size_t(rows) * budget;
    for (int j = threadIdx.x; j < budget; j += Threads) {
        a[j] = left[j];
        b[j] = right[j];
    }
    __syncthreads();
    // Find the cut once per run. Both lists still have an element while
    // the output position is below budget.
    for (int j = threadIdx.x * Run; j < budget; j += Threads * Run) {
        const int length = j + (Run == 1);
        int lo = 0, hi = length;
        while (lo < hi) {
            const int from_a = (lo + hi) / 2;
            if (a[from_a] > b[length - from_a - 1]) lo = from_a + 1;
            else hi = from_a;
        }
        int from_b = length - lo;
        if constexpr (Run == 1) {
            dest[j] = !lo ? b[from_b - 1] : !from_b ? a[lo - 1] : min(a[lo - 1], b[from_b - 1]);
        } else {
            #pragma unroll
            for (int i = 0; i < Run; ++i) {
                if (j + i < budget) {
                    const auto left = a[lo], right = b[from_b];
                    const bool take_left = left > right;
                    dest[j + i] = take_left ? left : right;
                    lo += take_left;
                    from_b += !take_left;
                }
            }
        }
    }
}
}

extern "C" int ampweave_qsa_select_paged(cudaStream_t stream, const half* queries,
        const half* pool, const uint32_t* pages, uint16_t* scores, uint64_t* scratch,
        uint64_t* winners, int rows, int budget, int base) {
    using namespace qsa_rank;
    if (!stream || !queries || !pool || !pages || !scores || !scratch || !winners
            || rows < 1 || rows > 128 || budget < 1 || budget > MaxBudget
            || base < 0 || base > INT32_MAX - rows) return cudaErrorInvalidValue;
    const int pools = (base + rows) / Group;
    if (pools <= Tile) return cudaErrorInvalidValue;
    int tiles = (pools - 1) / Tile + 1;
    auto* from = scratch;
    auto* to = scratch + size_t(tiles) * rows * budget;
    // Group adjacent query panels around the same long cache page.
    int code;
    if (rows >= 32 && pools >= 118784)
        code = qsa_fold::launch_paged<32, 4, true>(stream, queries, pool, scores, rows, pools, pages);
    else if (rows >= 16)
        code = qsa_fold::launch_paged<32, 1, true>(stream, queries, pool, scores, rows, pools, pages);
    else
        code = qsa_fold::launch<true>(stream, queries, pool, scores, rows, pools, pages);
    if (code != cudaSuccess) return code;
    const dim3 rank_grid(rows, tiles);
    if (rows >= 64 && pools >= 32768)
        rank_tiles<4, true><<<rank_grid, Threads, 0, stream>>>(scores, from, rows, budget, base, pools);
    else
        rank_tiles<><<<rank_grid, Threads, 0, stream>>>(scores, from, rows, budget, base, pools);
    code = cudaPeekAtLastError();
    if (code != cudaSuccess) return code;
    while (tiles > 1) {
        const int next = (tiles + 1) / 2;
        const dim3 grid(rows, next);
        auto* dest = next == 1 ? winners : to;
        if (budget < 256)
            merge_pairs<1><<<grid, Threads, 0, stream>>>(from, dest, rows, budget, tiles);
        else if (rows <= 4)
            merge_pairs<4><<<grid, Threads, 0, stream>>>(from, dest, rows, budget, tiles);
        else
            merge_pairs<2><<<grid, Threads, 0, stream>>>(from, dest, rows, budget, tiles);
        code = cudaPeekAtLastError();
        if (code != cudaSuccess) return code;
        auto* temporary = from;
        from = to;
        to = temporary;
        tiles = next;
    }
    return cudaSuccess;
}
