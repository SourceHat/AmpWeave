#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
constexpr int Threads = 256, Group = 32, Tile = 8, Panel = 8, TilesPerWarp = 2;

__device__ int code(float x, float peak) {
    return isfinite(peak) && peak > 0.f
        ? max(-127, min(127, __float2int_rn((x * 127.f) / peak))) : 0;
}

__device__ unsigned pack4(const half* src, float peak) {
    unsigned bits = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        bits |= unsigned(uint8_t(code(__half2float(src[i]), peak))) << (8 * i);
    return bits;
}

// One warp quantizes one source row. Store each MMA fragment as an aligned
// pair of words so all lanes of the projection warp read one contiguous span.
__global__ void pack_weights(const half* w, uint2* packed, float* scales, int k, int n) {
    const int lane = threadIdx.x % 32;
    const int col = (Threads / 32) * blockIdx.x + threadIdx.x / 32;
    if (col >= n) return;
    const half* src = w + size_t(col) * k;
    float peak = 0.f;
    for (int i = lane; i < k; i += 32) {
        const float v = __half2float(src[i]);
        peak = fmaxf(peak, isfinite(v) ? fabsf(v) : CUDART_INF_F);
    }
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (lane == 0) scales[col] = peak / 127.f;
    const int groups = k / Group;
    for (int word = lane; word < groups * 4; word += 32) {
        const int g = word / 4, at = g * Group + (word % 4) * 4;
        const size_t dst = (size_t(col / Tile) * groups + g) * 32 + (col % Tile) * 4 + word % 4;
        packed[dst] = make_uint2(pack4(src + at, peak), pack4(src + at + 16, peak));
    }
}

__global__ void pack_input(const half* x, uint32_t* packed, float* scales, int k) {
    const int row = blockIdx.x, t = threadIdx.x;
    const half* src = x + size_t(row) * k;
    __shared__ float peaks[Threads / 32];
    float peak = 0.f;
    for (int i = t; i < k; i += Threads) {
        const float v = __half2float(src[i]);
        peak = fmaxf(peak, isfinite(v) ? fabsf(v) : CUDART_INF_F);
    }
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (t % 32 == 0) peaks[t / 32] = peak;
    __syncthreads();
    for (int i = 0; i < Threads / 32; ++i) peak = fmaxf(peak, peaks[i]);
    if (!t) scales[row] = peak / 127.f;
    for (int w = t; w < k / 4; w += Threads)
        packed[size_t(row) * (k / 4) + w] = pack4(src + 4 * w, peak);
}

using Rank = unsigned long long;

__device__ __forceinline__ Rank rank_score(float score, int index) {
    // Match the original reduction: any nonfinite score invalidates the row.
    if (!isfinite(score)) return ~Rank(0);
    const unsigned bits = score == 0.f ? 0u : __float_as_uint(score);
    const unsigned ascending = bits ^ (bits >> 31 ? ~0u : 0x80000000u);
    return Rank(ascending) << 32 | ~unsigned(index);
}

__device__ __forceinline__ Rank warp_max(Rank rank) {
    for (int d = 16; d > 0; d /= 2)
        rank = max(rank, __shfl_xor_sync(0xffffffffu, rank, d));
    return rank;
}

__global__ void finish_ranks(const Rank* parts, int* winners, int tiles) {
    Rank rank = 0;
    for (int tile = threadIdx.x; tile < tiles; tile += Threads)
        rank = max(rank, parts[size_t(blockIdx.x) * tiles + tile]);
    rank = warp_max(rank);
    __shared__ Rank maxima[Threads / 32];
    const int lane = threadIdx.x % 32;
    if (!lane) maxima[threadIdx.x / 32] = rank;
    __syncthreads();
    if (threadIdx.x < 32) {
        rank = warp_max(lane < Threads / 32 ? maxima[lane] : Rank(0));
        if (!lane) winners[blockIdx.x] = rank && rank != ~Rank(0) ? int(~unsigned(rank)) : -1;
    }
}

template<int Rows>
__global__ void pick_dp4a(const uint2* packed, const float* wscale, const uint32_t* input,
                         const float* xscale, Rank* parts, int k, int n) {
    constexpr int Warps = Threads / 32, Batch = Warps * TilesPerWarp;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int first = blockIdx.x * Batch + warp * TilesPerWarp;
    const int pair = lane % 4, groups = k / Group;
    int sums[Rows][TilesPerWarp] = {};
    for (int g = 0; g < groups; ++g) {
        uint2 w[TilesPerWarp];
        #pragma unroll
        for (int j = 0; j < TilesPerWarp; ++j) {
            const int tile = first + j;
            w[j] = tile * Tile + lane / 4 < n ? packed[(size_t(tile) * groups + g) * 32 + lane]
                                             : make_uint2(0, 0);
        }
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const auto* x = input + size_t(row) * (k / 4) + 8 * g;
            const auto a = x[pair], b = x[pair + 4];
            #pragma unroll
            for (int j = 0; j < TilesPerWarp; ++j) {
                sums[row][j] = __dp4a(int(a), int(w[j].x), sums[row][j]);
                sums[row][j] = __dp4a(int(b), int(w[j].y), sums[row][j]);
            }
        }
    }
    __shared__ Rank partials[Rows][Warps];
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        Rank rank = 0;
        #pragma unroll
        for (int j = 0; j < TilesPerWarp; ++j) {
            int sum = sums[row][j];
            sum += __shfl_xor_sync(0xffffffffu, sum, 1, 4);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2, 4);
            const int col = (first + j) * Tile + lane / 4;
            if (!pair && col < n) rank = max(rank, rank_score((float(sum) * xscale[row]) * wscale[col], col));
        }
        rank = warp_max(rank);
        if (!lane) partials[row][warp] = rank;
    }
    __syncthreads();
    if (threadIdx.x < Rows) {
        Rank rank = 0;
        #pragma unroll
        for (int i = 0; i < Warps; ++i) rank = max(rank, partials[threadIdx.x][i]);
        parts[size_t(threadIdx.x) * gridDim.x + blockIdx.x] = rank;
    }
}

template<bool Fused = false, bool Wide = false>
__global__ void project(const uint2* packed, const float* wscale, const uint32_t* x,
                        const float* xscale, float* out, int rows, int k, int n, Rank* scratch) {
    static_assert(!Wide || Fused);
    constexpr int TilesPerBlock = (Threads / 32) * TilesPerWarp;
    constexpr int PanelRows = Wide ? 2 * Panel : Panel;
    const int lane = threadIdx.x % 32;
    const int tile = blockIdx.x * TilesPerBlock + (threadIdx.x / 32) * TilesPerWarp;
    const int row = blockIdx.y * PanelRows + lane / 4;
    if constexpr (!Fused) { if (tile * Tile >= n) return; }
    const int groups = k / Group, pair = lane % 4;
    int acc[TilesPerWarp][4] = {};
    for (int g = 0; g < groups; ++g) {
        const uint32_t* src = row < rows ? x + size_t(row) * (k / 4) + 8 * g : nullptr;
        const uint32_t* upper = Wide && row + Panel < rows
            ? x + size_t(row + Panel) * (k / 4) + 8 * g : nullptr;
        const unsigned a0 = src ? src[pair] : 0, a2 = src ? src[pair + 4] : 0;
        const unsigned a1 = upper ? upper[pair] : 0, a3 = upper ? upper[pair + 4] : 0;
        #pragma unroll
        for (int j = 0; j < TilesPerWarp; ++j) {
            const int col = (tile + j) * Tile + lane / 4;
            const uint2 b = col < n ? packed[(size_t(tile + j) * groups + g) * 32 + lane]
                                    : make_uint2(0, 0);
            auto& a = acc[j];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
        }
    }
    if constexpr (Fused) {
        constexpr int Warps = Threads / 32;
        __shared__ Rank parts[PanelRows][Warps];
        #pragma unroll
        for (int half = 0; half < PanelRows / Panel; ++half) {
            const int r = row + half * Panel;
            Rank rank = 0;
            if (r < rows) {
                #pragma unroll
                for (int j = 0; j < TilesPerWarp; ++j) {
                    const int col = (tile + j) * Tile + pair * 2;
                    if (col < n) rank = max(rank, rank_score((float(acc[j][2 * half]) * xscale[r]) * wscale[col], col));
                    if (col + 1 < n) rank = max(rank, rank_score((float(acc[j][2 * half + 1]) * xscale[r]) * wscale[col + 1], col + 1));
                }
            }
            rank = max(rank, __shfl_xor_sync(0xffffffffu, rank, 1, 4));
            rank = max(rank, __shfl_xor_sync(0xffffffffu, rank, 2, 4));
            if (!pair) parts[lane / 4 + half * Panel][threadIdx.x / 32] = rank;
        }
        __syncthreads();
        const int output_row = blockIdx.y * PanelRows + threadIdx.x;
        if (threadIdx.x < PanelRows && output_row < rows) {
            Rank rank = 0;
            #pragma unroll
            for (int i = 0; i < Warps; ++i) rank = max(rank, parts[threadIdx.x][i]);
            scratch[size_t(output_row) * gridDim.x + blockIdx.x] = rank;
        }
    } else {
        if (row >= rows) return;
        #pragma unroll
        for (int j = 0; j < TilesPerWarp; ++j) {
            const int col = (tile + j) * Tile + pair * 2;
            if (col < n)
                out[size_t(row) * n + col] = (float(acc[j][0]) * xscale[row]) * wscale[col];
            if (col + 1 < n)
                out[size_t(row) * n + col + 1] = (float(acc[j][1]) * xscale[row]) * wscale[col + 1];
        }
    }
}

// For up to eight requests, treat the vocabulary as the MMA's M axis.
// This fills both halves of m16 with the two unchanged eight-word tiles.
__global__ void pick_transposed(const uint2* packed, const float* wscale, const uint32_t* x,
                                const float* xscale, Rank* scratch, int rows, int k, int n) {
    constexpr int Warps = Threads / 32;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile = (blockIdx.x * Warps + warp) * 2;
    const int col0 = tile * Tile + lane / 4, col1 = col0 + Tile;
    const int rx = blockIdx.y * Panel + lane / 4, pair = lane % 4;
    const int groups = k / Group;
    int acc[4] = {};
    for (int g = 0; g < groups; ++g) {
        const size_t at = (size_t(tile) * groups + g) * 32 + lane;
        const uint2 lo = col0 < n ? packed[at] : make_uint2(0, 0);
        const uint2 hi = col1 < n ? packed[at + groups * 32] : make_uint2(0, 0);
        const auto* src = rx < rows ? x + size_t(rx) * (k / 4) + 8 * g : nullptr;
        const unsigned b0 = src ? src[pair] : 0, b1 = src ? src[pair + 4] : 0;
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
            : "r"(lo.x), "r"(hi.x), "r"(lo.y), "r"(hi.y), "r"(b0), "r"(b1));
    }
    __shared__ Rank parts[Panel][Warps];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = blockIdx.y * Panel + pair * 2 + half;
        Rank rank = 0;
        if (r < rows) {
            if (col0 < n) rank = max(rank, rank_score((float(acc[half]) * xscale[r]) * wscale[col0], col0));
            if (col1 < n) rank = max(rank, rank_score((float(acc[half + 2]) * xscale[r]) * wscale[col1], col1));
        }
        for (int d = 16; d >= 4; d /= 2) rank = max(rank, __shfl_xor_sync(0xffffffffu, rank, d));
        if (lane < 4) parts[pair * 2 + half][warp] = rank;
    }
    __syncthreads();
    const int output_row = blockIdx.y * Panel + threadIdx.x;
    if (threadIdx.x < Panel && output_row < rows) {
        Rank rank = 0;
        #pragma unroll
        for (int i = 0; i < Warps; ++i) rank = max(rank, parts[threadIdx.x][i]);
        scratch[size_t(output_row) * gridDim.x + blockIdx.x] = rank;
    }
}


bool geometry(int k, int n) {
    // The inner dimension bounds the signed 32-bit accumulator.
    return k >= Group && k <= 16384 && k % Group == 0 && n >= 2 && n <= 262144;
}
}

extern "C" int ampweave_i8_head_pack(cudaStream_t stream, const half* w,
        uint2* codes, float* scales, int k, int n) {
    if (!stream || !w || !codes || !scales || !geometry(k, n)) return cudaErrorInvalidValue;
    pack_weights<<<(n + Threads / 32 - 1) / (Threads / 32), Threads, 0, stream>>>(
        w, codes, scales, k, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_i8_head_project(cudaStream_t stream, const uint2* codes,
        const float* scales, const half* input, uint32_t* input_codes, float* input_scales,
        float* out, int rows, int k, int n) {
    if (!stream || !codes || !scales || !input || !input_codes || !input_scales || !out
        || rows < 1 || rows > 32 || !geometry(k, n)) return cudaErrorInvalidValue;
    pack_input<<<rows, Threads, 0, stream>>>(input, input_codes, input_scales, k);
    auto rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    constexpr int Columns = Tile * (Threads / 32) * TilesPerWarp;
    project<><<<dim3((n + Columns - 1) / Columns, (rows + Panel - 1) / Panel), Threads, 0, stream>>>(
        codes, scales, input_codes, input_scales, out, rows, k, n, nullptr);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_i8_head_pick(cudaStream_t stream, const uint2* codes, const float* scales,
        const half* input, uint32_t* input_codes, float* input_scales, Rank* ranks,
        int* winners, int rows, int k, int n) {
    if (!stream || !codes || !scales || !input || !input_codes || !input_scales ||
        !ranks || !winners || rows < 1 || rows > 32 || !geometry(k, n))
        return cudaErrorInvalidValue;
    pack_input<<<rows, Threads, 0, stream>>>(input, input_codes, input_scales, k);
    auto rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    constexpr int Columns = Tile * (Threads / 32) * TilesPerWarp;
    const int tiles = (n + Columns - 1) / Columns;
    if (rows > Panel) {
        constexpr int Full = 2 * Panel;
        project<true, true><<<dim3(tiles, (rows + Full - 1) / Full), Threads, 0, stream>>>(
            codes, scales, input_codes, input_scales, nullptr, rows, k, n, ranks);
    } else if (k == 2048 && (rows == 1 || rows > 4)) {
        pick_transposed<<<tiles, Threads, 0, stream>>>(codes, scales, input_codes, input_scales, ranks, rows, k, n);
    } else if (rows > 4) {
        project<true><<<dim3(tiles, (rows + Panel - 1) / Panel), Threads, 0, stream>>>(
            codes, scales, input_codes, input_scales, nullptr, rows, k, n, ranks);
    } else if (rows == 1) {
        pick_dp4a<1><<<tiles, Threads, 0, stream>>>(codes, scales, input_codes, input_scales, ranks, k, n);
    } else if (rows == 2) {
        pick_dp4a<2><<<tiles, Threads, 0, stream>>>(codes, scales, input_codes, input_scales, ranks, k, n);
    } else if (rows == 3) {
        pick_dp4a<3><<<tiles, Threads, 0, stream>>>(codes, scales, input_codes, input_scales, ranks, k, n);
    } else {
        pick_dp4a<4><<<tiles, Threads, 0, stream>>>(codes, scales, input_codes, input_scales, ranks, k, n);
    }
    rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    finish_ranks<<<rows, Threads, 0, stream>>>(ranks, winners, tiles);
    return cudaPeekAtLastError();
}
