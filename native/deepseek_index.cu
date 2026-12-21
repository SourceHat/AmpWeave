#include <cub/block/block_load.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cuda/iterator>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <stdint.h>

namespace {
using Bf = nv_bfloat16;
using Rank = uint64_t;
namespace mma = nvcuda::wmma;
constexpr int Dim = 128;
constexpr int Rotary = 64;
constexpr int Tile = 16;
constexpr int Threads = 128;
constexpr int MaxHeads = 128;

struct Cache {
    const uint8_t* values;
    size_t stride;
    int page;
};

struct Row {
    int table;
    int visible;
};

struct Score {
    Cache cache;
    const Bf* decoded_fp8;
    const Bf* queries;
    const float* weights;
    const uint32_t* pages;
    const Row* plan;
    const int* candidates;
    int heads;
    int pitch;
    int candidate_count;
    int block;
};

struct Selection {
    Rank* ranks;
    Rank* sorted;
    Rank* blocks;
    void* sort;
    size_t sort_bytes;
    int* top_rows;
    int* top_slots;
    float* top_scores;
    int* top_blocks;
    int rows;
    int width;
    int output;
    int block_output;
    int tile_rows;
};

struct IndexWorkspace {
    size_t sorted_ranks;
    size_t sort_bytes;
};

struct VisibleSelection {
    const Row* plan;
    const uint32_t* pages;
    int* logical;
    int* slots;
    int* candidates;
    int rows;
    int top;
    int page;
    int block;
    int block_top;
};

__global__ void emit_visible(VisibleSelection s, int width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(s.rows) * width) return;
    const int r = i / width, j = i % width;
    const Row row = s.plan[r];
    if (j < s.top) {
        const size_t at = size_t(r) * s.top + j;
        const bool valid = j < row.visible;
        if (s.logical) s.logical[at] = valid ? j : -1;
        if (s.slots)
            s.slots[at] = valid ? s.pages[size_t(row.table) + j / s.page] * s.page + j % s.page : -1;
    }
    if (j < s.block_top) {
        const int count = (row.visible + s.block - 1) / s.block;
        // The incumbent pins the newest block, then breaks ties by logical ID.
        s.candidates[size_t(r) * s.block_top + j] = j >= count ? -1 : (j ? j - 1 : count - 1);
    }
}

template<int Kind>
__global__ void cast_projection(const void* input, void* output, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    if constexpr (Kind == 0) {
        const auto* words = static_cast<const Bf*>(input);
        static_cast<half*>(output)[i] = __float2half_rn(__bfloat162float(words[i]));
    } else if constexpr (Kind == 1) {
        static_cast<Bf*>(output)[i] = __float2bfloat16_rn(static_cast<const float*>(input)[i]);
    } else {
        static_cast<float*>(output)[i] = __bfloat162float(static_cast<const Bf*>(input)[i]);
    }
}

__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ float warp_reduce(float v, bool peak) {
    for (int n = 16; n; n /= 2) {
        const float other = __shfl_xor_sync(0xffffffff, v, n);
        v = peak ? fmaxf(v, other) : v + other;
    }
    return v;
}

__device__ float reduce(float v, float* partial, bool peak) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    v = warp_reduce(v, peak);
    if (!lane) partial[warp] = v;
    __syncthreads();
    const float result = warp_reduce(lane < Threads / 32 ? partial[lane] : 0.f, peak);
    __syncthreads();
    return result;
}

__device__ float rotate(float x, float other, const float* frequency, uint32_t position, int d) {
    if (d < Dim - Rotary) return x;
    const int pair = (d - (Dim - Rotary)) / 2;
    float sin, cos;
    sincosf(float(position) * frequency[pair], &sin, &cos);
    if (!(d & 1)) sin = -sin;
    return bf(__fadd_rn(__fmul_rn(x, cos), __fmul_rn(other, sin)));
}

__device__ int scale_exponent(float peak) {
    if (!isfinite(peak)) return 127;
    int e = 0;
    const float fraction = frexpf(fmaxf(peak, 1e-4f), &e);
    return e - 9 + (fraction > 0.875f);
}

__global__ void write_keys(const Bf* inputs, const Bf* gamma, const float* freq, const int* slots,
        const uint32_t* positions, uint8_t* cache, int page, size_t stride, float eps) {
    const int row = blockIdx.x, d = threadIdx.x, slot = slots[row];
    if (slot < 0) return;
    const Bf* input = inputs + size_t(row) * Dim;
    const float x = __bfloat162float(input[d]);
    __shared__ float partial[Threads / 32], normalized[Dim];
    const float inv = rsqrtf(reduce(x * x, partial, false) / Dim + eps);
    normalized[d] = bf(__fmul_rn(__fmul_rn(x, inv), __bfloat162float(gamma[d])));
    __syncthreads();
    const float value = rotate(normalized[d], normalized[d ^ 1], freq, positions[row], d);
    const int e = scale_exponent(reduce(fabsf(value), partial, true));
    uint8_t* dest = cache + size_t(slot / page) * stride;
    const int local = slot % page;
    dest[local * Dim + d] = __nv_cvt_float_to_fp8(ldexpf(value, -e), __NV_SATFINITE, __NV_E4M3);
    if (!d) reinterpret_cast<float*>(dest + size_t(page) * Dim)[local] = ldexpf(1.f, e);
}

__global__ void query_quant(const Bf* x, const float* weights, const uint32_t* positions,
        const float* frequency, const Bf* fp8, Bf* decoded, float* folded,
        int heads, int pitch, float scale, float head_scale) {
    const int row = blockIdx.x / pitch, h = blockIdx.x % pitch, d = threadIdx.x;
    Bf* out = decoded + (size_t(row) * pitch + h) * Dim;
    if (h >= heads) {
        out[d] = __ushort_as_bfloat16(0);
        return;
    }
    const Bf* src = x + (size_t(row) * heads + h) * Dim;
    const float r = rotate(__bfloat162float(src[d]), __bfloat162float(src[d ^ 1]),
                           frequency, positions[row], d);
    __shared__ float partial[Threads / 32];
    const int e = scale_exponent(reduce(fabsf(r), partial, true));
    const uint8_t code = __nv_cvt_float_to_fp8(ldexpf(r, -e), __NV_SATFINITE, __NV_E4M3);
    out[d] = fp8[code];
    if (!d) {
        const size_t at = size_t(row) * heads + h;
        folded[at] = __fmul_rn(__fmul_rn(ldexpf(weights[at], e), scale), head_scale);
    }
}

__device__ Rank pack(float score, uint32_t logical) {
    if (isnan(score) || score == -CUDART_INF_F) return 0;
    const uint32_t bits = __float_as_uint(score == 0.f ? 0.f : score);
    const uint32_t ordered = bits ^ ((bits >> 31) ? UINT32_MAX : 0x80000000u);
    return (Rank(ordered) << 32) | (UINT32_MAX - logical);
}

__device__ float score_of(Rank rank) {
    if (!rank) return -CUDART_INF_F;
    const uint32_t order = rank >> 32;
    return __uint_as_float(order ^ ((order >> 31) ? 0x80000000u : UINT32_MAX));
}

__device__ int id_of(Rank rank) {
    return rank ? int(UINT32_MAX - uint32_t(rank)) : -1;
}

__device__ void score_head_tile(const Bf* q, const Bf* k, float* dots) {
    mma::fragment<mma::accumulator, Tile, Tile, Tile, float> result;
    mma::fill_fragment(result, 0.f);
    for (int d = 0; d < Dim; d += Tile) {
        mma::fragment<mma::matrix_a, Tile, Tile, Tile, Bf, mma::row_major> af;
        mma::fragment<mma::matrix_b, Tile, Tile, Tile, Bf, mma::col_major> bf;
        mma::load_matrix_sync(af, q + d, Dim);
        mma::load_matrix_sync(bf, k + d, Dim);
        mma::mma_sync(result, af, bf, result);
    }
    mma::store_matrix_sync(dots, result, Tile, mma::mem_row_major);
}

__device__ Rank rank_key(const Score& a, const float* dots, float scale, int r,
        int key, int logical) {
    float s = 0.f;
    for (int h = 0; h < a.heads; ++h) {
        const float value = fmaxf(0.f, dots[h * Tile + key] * scale);
        s += value * a.weights[size_t(r) * a.heads + h];
    }
    return pack(s, logical);
}

__global__ void score_tiles(Score a, Rank* out, int first, int width, int key_offset) {
    const int r = first + int(blockIdx.y);
    const int base = key_offset + int(blockIdx.x) * Tile;
    const Row row = a.plan[r];
    __shared__ __align__(32) Bf k[Tile * Dim];
    __shared__ __align__(32) float dots[MaxHeads * Tile];
    __shared__ int positions[Tile];
    __shared__ size_t byte_at[Tile];
    __shared__ float scales[Tile];
    if (threadIdx.x < Tile) {
        int c = base + threadIdx.x;
        int logical = c;
        if (a.candidates && c < width) {
            const int b = a.candidates[size_t(r) * a.candidate_count + c / a.block];
            logical = b >= 0 ? b * a.block + c % a.block : -1;
        }
        if (c >= width || logical < 0 || logical >= row.visible) {
            positions[threadIdx.x] = -1;
        } else {
            const int within = logical % a.cache.page;
            const auto page = a.pages[size_t(row.table) + logical / a.cache.page];
            const uint8_t* encoded = a.cache.values + size_t(page) * a.cache.stride;
            positions[threadIdx.x] = logical;
            byte_at[threadIdx.x] = size_t(page) * a.cache.stride + within * Dim;
            scales[threadIdx.x] = reinterpret_cast<const float*>(encoded + size_t(a.cache.page) * Dim)[within];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Tile * Dim; i += Threads) {
        const int key = i / Dim;
        k[i] = positions[key] < 0 ? __ushort_as_bfloat16(0)
            : a.decoded_fp8[a.cache.values[byte_at[key] + (i % Dim)]];
    }
    __syncthreads();
    const Bf* q = a.queries + size_t(r) * a.pitch * Dim;
    for (int head = (threadIdx.x / 32) * Tile; head < a.pitch; head += (Threads / 32) * Tile)
        score_head_tile(q + size_t(head) * Dim, k, dots + head * Tile);
    __syncthreads();
    if (threadIdx.x < Tile && base + threadIdx.x < width) {
        const int key = threadIdx.x;
        out[size_t(blockIdx.y) * width + base + key] = positions[key] < 0 ? Rank(0)
            : rank_key(a, dots, scales[key], r, key, positions[key]);
    }
}

constexpr int QueryWarps = Threads / 32;

struct alignas(32) ScoringKeys {
    Bf words[Tile * Dim];
    size_t offsets[Tile];
    float scales[Tile];
};

__device__ void load_scoring_keys(const Score& a, ScoringKeys& k, int table, int limit,
        int base) {
    const int t = threadIdx.x;
    if (t < Tile && base + t < limit) {
        const int logical = base + t;
        const int within = logical % a.cache.page;
        const auto page = a.pages[size_t(table) + logical / a.cache.page];
        const size_t prefix = size_t(page) * a.cache.stride;
        k.offsets[t] = prefix + within * Dim;
        k.scales[t] = reinterpret_cast<const float*>(a.cache.values + prefix +
            size_t(a.cache.page) * Dim)[within];
    }
    __syncthreads();
    for (int i = t; i < Tile * Dim; i += Threads) {
        const int key = i / Dim;
        k.words[i] = base + key >= limit ? __ushort_as_bfloat16(0)
            : a.decoded_fp8[a.cache.values[k.offsets[key] + i % Dim]];
    }
    __syncthreads();
}

// One warp per query, with one decoded key tile across a shared page table.
template<int HeadTiles>
__global__ void score_query_tiles(Score a, Rank* out, int first, int rows, int width) {
    const int group = int(blockIdx.y) * QueryWarps;
    const int count = min(QueryWarps, rows - group);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int base = int(blockIdx.x) * Tile;
    int visible = 0;
    for (int i = 0; i < count; ++i)
        visible = max(visible, a.plan[first + group + i].visible);
    __shared__ ScoringKeys keys;
    __shared__ __align__(32) float dots[QueryWarps][HeadTiles * Tile * Tile];
    load_scoring_keys(a, keys, a.plan[first + group].table, min(visible, width), base);
    if (warp >= count) return;
    const int r = first + group + warp;
    const auto row = a.plan[r];
    const Bf* q = a.queries + size_t(r) * HeadTiles * Tile * Dim;
    #pragma unroll
    for (int h = 0; h < HeadTiles; ++h)
        score_head_tile(q + h * Tile * Dim, keys.words, dots[warp] + h * Tile * Tile);
    __syncwarp();
    const int logical = base + lane;
    if (lane < Tile && logical < width) {
        out[size_t(group + warp) * width + logical] = logical >= row.visible ? Rank(0)
            : rank_key(a, dots[warp], keys.scales[lane], r, lane, logical);
    }
}

int score_shared_prefix(const int* host_plan, const int* shared_prefixes,
        int first, int rows, int width) {
    if (!host_plan) return 0;
    auto* plan = host_plan + 2 * size_t(first);
    int shared = width;
    for (int r = 1; r < rows; ++r) {
        if (plan[2 * r] != plan[2 * (r - 1)])
            shared = shared_prefixes ? min(shared, shared_prefixes[first + r]) : 0;
    }
    return shared;
}

void launch_scoring(cudaStream_t stream, const Score& a, Rank* out, int first, int rows,
        int width, const int* host_plan, const int* shared_prefixes) {
    const int tiles = (width + Tile - 1) / Tile;
    int shared_tiles = 0;
    const bool shared_shape = (a.pitch == Tile && width >= 4096) ||
                              (a.pitch == 2 * Tile && width >= 32768);
    if (!a.candidates && shared_shape && rows >= QueryWarps) {
        const int shared = score_shared_prefix(host_plan, shared_prefixes, first, rows, width);
        if (shared == width) shared_tiles = tiles;
        // Only split off a private tail when almost all keys can use the shared path.
        else if (shared > 0 && width - shared <= a.cache.page)
            shared_tiles = shared / Tile;
    }
    if (shared_tiles) {
        const dim3 grid(shared_tiles, (rows + QueryWarps - 1) / QueryWarps);
        if (a.pitch == Tile)
            score_query_tiles<1><<<grid, Threads, 0, stream>>>(a, out, first, rows, width);
        else
            score_query_tiles<2><<<grid, Threads, 0, stream>>>(a, out, first, rows, width);
    }
    if (shared_tiles < tiles)
        score_tiles<<<dim3(tiles - shared_tiles, rows), Threads, 0, stream>>>(
            a, out, first, width, shared_tiles * Tile);
}

__global__ void block_maxima(const Rank* ranks, const Row* rows,
        Rank* blocks, int width, int nblocks, int block_size) {
    const int r = blockIdx.y;
    const int b = blockIdx.x * Threads + threadIdx.x;
    if (b >= nblocks) return;
    const int count = rows[r].visible;
    const int start = b * block_size;
    Rank value = 0;
    if (start < count) {
        if (b == (count - 1) / block_size) {
            value = pack(CUDART_INF_F, b);
        } else {
            const Rank* input = ranks + size_t(r) * width;
            for (int i = start; i < min(start + block_size, count); ++i)
                value = value < input[i] ? input[i] : value;
            if (value) value = (value & 0xffffffff00000000ull) | (UINT32_MAX - uint32_t(b));
        }
    }
    blocks[size_t(r) * nblocks + b] = value;
}

__global__ void emit(const Rank* sorted, int width, int* logical, int* slots, float* scores,
        int top, const Row* rows, const uint32_t* pages, int page) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= top) return;
    const Rank rank = i < width ? sorted[size_t(r) * width + i] : Rank(0);
    const int j = id_of(rank);
    const size_t at = size_t(r) * top + i;
    if (logical) logical[at] = j;
    if (slots)
        slots[at] = j < 0 ? -1 : pages[size_t(rows[r].table) + j / page] * page + j % page;
    if (scores) scores[at] = score_of(rank);
}

struct Offset {
    int stride;
    __host__ __device__ int operator()(int i) const { return i * stride; }
};

constexpr int RunThreads = 256;
constexpr int RunItems = 16;
constexpr int RunKeys = RunThreads * RunItems;
constexpr int RunKeep = 512;
constexpr int MergeThreads = RunKeep / 2;

bool use_index_runs(int width, int top, bool position_order, bool publish) {
    return width >= 32768 && top <= RunKeep && position_order && !publish;
}

int index_runs(int width) { return 1 + (width - 1) / RunKeys; }

__global__ void sort_index_runs(const Rank* in, Rank* out, int width) {
    using Load = cub::BlockLoad<Rank, RunThreads, RunItems, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
    using Sort = cub::BlockRadixSort<Rank, RunThreads, RunItems>;
    __shared__ union {
        typename Load::TempStorage load;
        typename Sort::TempStorage sort;
    } state;
    const size_t row = blockIdx.y;
    const int first = int(blockIdx.x) * RunKeys;
    Rank rank[RunItems];
    Load(state.load).Load(in + row * width + first, rank, min(width - first, RunKeys), Rank(0));
    __syncthreads();
    // Dense logical order makes the stable score sort preserve rank ties.
    Sort(state.sort).SortDescendingBlockedToStriped(rank, 32, 64);
    Rank* run = out + (row * gridDim.x + blockIdx.x) * RunKeep;
    for (int i = 0; i < RunKeep / RunThreads; ++i)
        run[i * RunThreads + threadIdx.x] = rank[i];
}

__global__ void merge_index_runs(const Rank* in, Rank* out, int runs) {
    const int t = threadIdx.x;
    const int pair = int(blockIdx.x) * 2;
    const Rank* a = in + (size_t(blockIdx.y) * runs + pair) * RunKeep;
    Rank* next = out + (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * RunKeep;
    if (pair + 1 == runs) {
        next[t] = a[t];
        next[t + MergeThreads] = a[t + MergeThreads];
        return;
    }
    __shared__ Rank merged[RunKeep];
    // Pair a descending run with an ascending run. The maxima form the
    // upper half of the merged ranks in bitonic order.
    const Rank* b = a + RunKeep;
    merged[t] = max(a[t], b[RunKeep - 1 - t]);
    merged[t + MergeThreads] = max(a[t + MergeThreads], b[RunKeep - 1 - t - MergeThreads]);
    __syncthreads();
    for (int step = MergeThreads; step >= 32; step /= 2) {
        const int i = 2 * t - (t & (step - 1));
        const Rank x = merged[i], y = merged[i + step];
        merged[i] = max(x, y);
        merged[i + step] = min(x, y);
        __syncthreads();
    }
    for (int i = t; i < RunKeep; i += MergeThreads) {
        Rank rank = merged[i];
        for (int step = 16; step; step /= 2) {
            const Rank other = __shfl_xor_sync(0xffffffff, rank, step);
            rank = (i & step) ? min(rank, other) : max(rank, other);
        }
        next[i] = rank;
    }
}

const Rank* select_index_runs(cudaStream_t stream, Rank* ranks, Rank* sorted, int rows, int width) {
    int n = index_runs(width);
    sort_index_runs<<<dim3(n, rows), RunThreads, 0, stream>>>(ranks, sorted, width);
    // Scoring is finished, so reuse its input buffer for the merge passes.
    while (n > 1) {
        const int next = (n + 1) / 2;
        merge_index_runs<<<dim3(next, rows), MergeThreads, 0, stream>>>(sorted, ranks, n);
        Rank* temp = sorted;
        sorted = ranks;
        ranks = temp;
        n = next;
    }
    return sorted;
}

cudaError_t sort_rows(void* temp, size_t& bytes, const Rank* in, Rank* out,
        int rows, int width, bool position_order, cudaStream_t stream) {
    // Decode has few segments and many keys. Give each long row the whole
    // device rather than constraining its sort to one segment of a batch.
    if (width >= 32768) {
        // The sort is stable: dense input already has the required order for ties.
        const int begin_bit = position_order ? 32 : 0;
        if (!temp)
            return cub::DeviceRadixSort::SortKeysDescending(nullptr, bytes, in, out,
                width, begin_bit, 64, stream);
        for (int row = 0; row < rows; ++row) {
            const size_t first = size_t(row) * width;
            size_t available = bytes;
            const auto result = cub::DeviceRadixSort::SortKeysDescending(temp, available,
                in + first, out + first, width, begin_bit, 64, stream);
            if (result != cudaSuccess) return result;
        }
        return cudaSuccess;
    }
    const auto begin = cuda::make_transform_iterator(cuda::counting_iterator{0}, Offset{width});
    const auto end = begin + 1;
    return cub::DeviceSegmentedRadixSort::SortKeysDescending(temp, bytes, in, out,
        rows * width, rows, begin, end, 0, 64, stream);
}
}  // namespace

extern "C" int ampweave_deepseek_index_visible(cudaStream_t stream, const VisibleSelection* select) {
    if (!stream || !select) return cudaErrorInvalidValue;
    const auto s = *select;
    if (!s.plan || (!s.logical && !s.slots) || (s.slots && (!s.pages || s.page < 1)) ||
        s.rows < 1 || s.top < 1 || (s.block_top && (!s.candidates || s.block < 1)))
        return cudaErrorInvalidValue;
    const int width = max(s.top, s.block_top);
    const size_t blocks = (size_t(s.rows) * width + Threads - 1) / Threads;
    if (blocks > INT32_MAX) return cudaErrorInvalidValue;
    emit_visible<<<blocks, Threads, 0, stream>>>(s, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_index_cast(cudaStream_t stream, const void* x, void* y,
        size_t count, int kind) {
    if (!stream || !x || !y || !count || count > INT32_MAX) return cudaErrorInvalidValue;
    const int blocks = (count + Threads - 1) / Threads;
    switch (kind) {
        case 0: cast_projection<0><<<blocks, Threads, 0, stream>>>(x, y, count); break;
        case 1: cast_projection<1><<<blocks, Threads, 0, stream>>>(x, y, count); break;
        case 2: cast_projection<2><<<blocks, Threads, 0, stream>>>(x, y, count); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_index_insert(cudaStream_t stream, const Bf* x, const Bf* gamma,
        const float* frequency, const int* slots, const uint32_t* positions, uint8_t* data,
        int rows, int page, size_t stride, float eps) {
    if (!stream || !x || !gamma || !frequency || !slots || !positions || !data || rows < 1 ||
        page < 1 || stride < size_t(page) * (Dim + sizeof(float)) || stride % 4 || !(eps > 0.f))
        return cudaErrorInvalidValue;
    write_keys<<<rows, Threads, 0, stream>>>(x, gamma, frequency, slots, positions, data, page, stride, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_index_query(cudaStream_t stream, const Bf* x, const float* weights,
        const uint32_t* positions, const float* freq, const Bf* table, Bf* q, float* folded,
        int rows, int heads, int pitch, float scale, float head_scale) {
    if (!stream || !x || !weights || !positions || !freq || !table || !q || !folded ||
        rows < 1 || heads < 1 || pitch < heads || pitch > MaxHeads || pitch % Tile)
        return cudaErrorInvalidValue;
    query_quant<<<rows * pitch, Threads, 0, stream>>>(x, weights, positions, freq, table, q, folded,
        heads, pitch, scale, head_scale);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_index_workspace(cudaStream_t stream,
        int rows, int width, int blocks, int top, bool position_order,
        IndexWorkspace* workspace) {
    if (!stream || !workspace || rows < 1 || width < 1 || blocks < 0 || top < 1)
        return cudaErrorInvalidValue;
    *workspace = {1, 1};
    if (use_index_runs(width, top, position_order, blocks != 0)) {
        workspace->sorted_ranks = size_t(rows) * index_runs(width) * RunKeep;
        return cudaSuccess;
    }
    workspace->sorted_ranks = size_t(rows) * width;
    for (int n : {width, blocks}) {
        if (!n) continue;
        size_t bytes = 0;
        const auto error = sort_rows(nullptr, bytes, nullptr, nullptr, rows, n, position_order, stream);
        if (error != cudaSuccess) return error;
        workspace->sort_bytes = max(workspace->sort_bytes, bytes);
    }
    return cudaSuccess;
}

template<bool UseRuns>
static int select_index(cudaStream_t stream, const Score* scoring,
        const Selection* selection, const int* host_plan, const int* shared_prefixes) {
    if (!stream || !scoring || !selection) return cudaErrorInvalidValue;
    const auto a = *scoring;
    const auto s = *selection;
    if (!a.cache.values || !a.decoded_fp8 || !a.queries || !a.weights || !a.pages || !a.plan ||
        !s.ranks || !s.sorted || !s.sort || (!s.top_rows && !s.top_slots) ||
        a.cache.page < 1 || a.heads < 1 || a.pitch < a.heads || a.pitch > MaxHeads || a.pitch % Tile ||
        s.rows < 1 || s.width < 1 || s.output < 1 || s.tile_rows < 1 || a.block < 1 ||
        (a.candidates && (a.candidate_count < 1 || s.block_output)) ||
        (s.block_output && (!s.top_blocks || !s.blocks)))
        return cudaErrorInvalidValue;
    for (int first = 0; first < s.rows;) {
        const int rows = min(s.rows - first, s.tile_rows);
        launch_scoring(stream, a, s.ranks, first, rows, s.width, host_plan, shared_prefixes);
        size_t bytes = s.sort_bytes;
        if (s.block_output) {
            const int blocks = (s.width + a.block - 1) / a.block;
            block_maxima<<<dim3((blocks + Threads - 1) / Threads, rows), Threads, 0, stream>>>(
                s.ranks, a.plan + first, s.sorted, s.width, blocks, a.block);
            auto err = sort_rows(s.sort, bytes, s.sorted, s.blocks, rows, blocks,
                true, stream);
            if (err != cudaSuccess) return err;
            emit<<<dim3((s.block_output + Threads - 1) / Threads, rows), Threads, 0, stream>>>(
                s.blocks, blocks, s.top_blocks + size_t(first) * s.block_output, nullptr, nullptr,
                s.block_output, nullptr, nullptr, 0);
        }
        const Rank* chosen = s.ranks;
        int chosen_width = s.width;
        if (UseRuns && use_index_runs(s.width, s.output,
                !a.candidates, s.block_output != 0)) {
            chosen = select_index_runs(stream, s.ranks, s.sorted, rows, s.width);
            chosen_width = RunKeep;
        } else {
            bytes = s.sort_bytes;
            // A proposal shortlist is ordered by rank, not by logical position.
            auto err = sort_rows(s.sort, bytes, s.ranks, s.sorted, rows, s.width,
                !a.candidates, stream);
            if (err != cudaSuccess) return err;
            chosen = s.sorted;
        }
        emit<<<dim3((s.output + Threads - 1) / Threads, rows), Threads, 0, stream>>>(
            chosen, chosen_width,
            s.top_rows ? s.top_rows + size_t(first) * s.output : nullptr,
            s.top_slots ? s.top_slots + size_t(first) * s.output : nullptr,
            s.top_scores ? s.top_scores + size_t(first) * s.output : nullptr,
            s.output, a.plan + first, a.pages, a.cache.page);
        first += rows;
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_index_select(cudaStream_t stream, const Score* scoring,
        const Selection* selection, const int* host_plan, const int* shared_prefixes) {
    return select_index<true>(stream, scoring, selection, host_plan, shared_prefixes);
}
