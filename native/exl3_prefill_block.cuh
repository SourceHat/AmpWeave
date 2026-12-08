#pragma once

namespace {
constexpr int PrefillCols = 128, PrefillThreads = 256, PrefillK = 32;

// Each parity keeps its original MMA order within the wider SM80 stage.
template<int Panels>
__device__ constexpr int prefill_stage_k() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    return Panels == 2 ? 2 * PrefillK : PrefillK;
#else
    return PrefillK;
#endif
}

template<int Panels, int TileK = PrefillK>
struct alignas(16) PrefillStage {
    half input[Panels * AccRows][TileK];
    uint32_t packed[TileK / 16][PrefillCols / 16][32];
};

__device__ __forceinline__ void copy_prefill_input(void* to, const half* from, bool live) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(to));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(shared), "l"(from), "r"(live ? 16 : 0) : "memory");
}

template<bool Indexed>
__device__ __forceinline__ int prefill_block(Scratch s, PrefillList list) {
    if constexpr (Indexed)
        return blockIdx.y < *list.count ? list.indices[blockIdx.y] : -1;
    else
        return blockIdx.y < *s.total ? int(blockIdx.y) : -1;
}

template<int Panels>
__device__ __forceinline__ int prefill_group_rows(const Scratch& s, int rows, Group g) {
    return g.expert < 0 ? 0 : min(Panels * s.tile, min(s.counts[g.expert], rows) - g.first);
}

template<int Depth, int Panels = 1, bool Indexed = false, bool SameWarp = false, bool PairedBanks = false>
__global__ __launch_bounds__(PrefillThreads, 3) void project_prefill_block(
        Scratch s, Bank bank, float* out, int rows, int k, int n, PrefillList list = {},
        Bank second = {}, half* second_input = nullptr, int min_groups = 0) {
    // Only the guarded gate/up kernel uses the wider single-panel SM80 stage.
    constexpr int TileK = prefill_stage_k<PairedBanks ? 2 : Panels>();
    int block;
    if constexpr (PairedBanks) {
        if (*s.total < min_groups) return;
        block = blockIdx.y;
        if (block >= s.capacity) {
            block -= s.capacity;
            bank = second;
            s.rotated = second_input;
            out = s.values;
        }
        if (block >= *s.total) return;
    } else {
        block = prefill_block<Indexed>(s, list);
    }
    if (block < 0) return;
    const Group g = s.groups[block];
    const int count = prefill_group_rows<Panels>(s, rows, g);
    if (count <= 0) return;
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    constexpr bool Local = SameWarp && TileK == 64;
    constexpr int Parities = Local ? 2 : 1;
    constexpr int WarpsPerK = 4 * Parities, TilesPerWarp = 2 / Parities;
    const int odd = warp / WarpsPerK, col_warp = warp % WarpsPerK * TilesPerWarp * 16;
    const int column = blockIdx.x * PrefillCols;
    const int tiles_n = n / 16;
    const size_t row0 = size_t(block) * s.tile;
    const auto* input = s.rotated + row0 * k;
    const auto* packed = reinterpret_cast<const uint32_t*>(bank.packed)
        + (size_t(g.expert) * (k / 16) * tiles_n + column / 16) * 32;

    using Stage = PrefillStage<Panels, TileK>;
    constexpr int StageBytes = sizeof(Stage) * Depth;
    constexpr int ResultBytes = sizeof(float) * Panels * AccRows * PrefillCols;
    __shared__ __align__(16) unsigned char space[StageBytes > ResultBytes ? StageBytes : ResultBytes];
    auto* stage = reinterpret_cast<Stage*>(space);
    auto copy = [&](int start, Stage& buf) {
        constexpr int A = Panels * AccRows * (TileK / 8);
        constexpr int B = (TileK / 16) * (PrefillCols / 16) * 8;
        #pragma unroll
        for (int i = t; i < t + PrefillThreads * ((A + B + PrefillThreads - 1) / PrefillThreads);
                i += PrefillThreads) {
            if (i < A) {
                const int row = i / (TileK / 8), c = i % (TileK / 8);
                const bool live = row < count;
                const half* from = input + size_t(live ? row : 0) * k + start + c * 8;
                copy_prefill_input(buf.input[row] + 8 * (c ^ ((row >> 1) & 3)), from, live);
            } else if (i < A + B) {
                const int j = i - A, k16 = j / 64, n16 = j / 8 % 8, word = (j % 8) * 4;
                const auto* from = packed + (size_t(start / 16 + k16) * tiles_n + n16) * 32 + word;
                cp_async(buf.packed[k16][n16] + word, from);
            }
        }
    };

    #pragma unroll
    for (int i = 0; i < Depth - 1; ++i) {
        copy(i * TileK, stage[i]);
        cp_async_fence();
    }
    FragC sum[Parities][Panels][2 * TilesPerWarp]{};
    int buf = 0;
    for (int start = 0; start < k; start += TileK) {
        const int ahead = start + (Depth - 1) * TileK;
        if (ahead < k) copy(ahead, stage[(buf + Depth - 1) % Depth]);
        cp_async_fence();
        cp_async_wait<Depth - 1>();
        __syncthreads();
        const int r = lane % 16;
        #pragma unroll
        for (int at = 0; at < TileK; at += PrefillK) {
            #pragma unroll
            for (int parity = 0; parity < Parities; ++parity) {
                const int c = (odd + parity) * 2 + lane / 16;
                FragA a[Panels];
                #pragma unroll
                for (int panel = 0; panel < Panels; ++panel)
                    ldsm4(a[panel], stage[buf].input[panel * AccRows + r] + at + 8 * (c ^ ((r >> 1) & 3)));
                #pragma unroll
                for (int i = 0; i < TilesPerWarp; ++i) {
                    FragB b0, b1;
                    decode_register_word(stage[buf].packed[odd + parity + at / 16][col_warp / 16 + i][lane], lane, b0, b1);
                    #pragma unroll
                    for (int panel = 0; panel < Panels; ++panel) {
                        ptx_mma_m16n8k16(a[panel], b0, sum[parity][panel][i * 2]);
                        ptx_mma_m16n8k16(a[panel], b1, sum[parity][panel][i * 2 + 1]);
                    }
                }
            }
        }
        __syncthreads();
        if (++buf == Depth) buf = 0;
    }
    cp_async_wait<0>();
    __syncthreads();

    // The two parity groups reduce in the original order before restoring columns.
    auto* tile = reinterpret_cast<float (*)[PrefillCols]>(space);
    const int r = lane / 4, c = col_warp + 2 * (lane % 4);
    auto write = [&](int r, int col, float v) {
        if (r < count) {
            if constexpr (Local) tile[r][col] = v;
            else tile[r][col] = odd ? v : v + tile[r][col];
        }
    };
    auto total = [&](int panel, int col, int word) {
        const float even = sum[0][panel][col][word];
        if constexpr (Local) return even + sum[1][panel][col][word];
        else return even;
    };
    #pragma unroll
    for (int pass = Local ? 0 : 1; pass >= 0; --pass) {
        if (Local || odd == pass) {
            #pragma unroll
            for (int panel = 0; panel < Panels; ++panel) {
                const int row = panel * AccRows + r;
                #pragma unroll
                for (int i = 0; i < 2 * TilesPerWarp; ++i) {
                    write(row, c + i * 8, total(panel, i, 0));
                    write(row, c + i * 8 + 1, total(panel, i, 1));
                    write(row + 8, c + i * 8, total(panel, i, 2));
                    write(row + 8, c + i * 8 + 1, total(panel, i, 3));
                }
            }
        }
        __syncthreads();
    }
    const auto* scale = bank.output_scale + size_t(g.expert) * n + column;
    for (int i = warp; i < count; i += PrefillThreads / 32)
        restore_register_tile(tile[i], out + (row0 + i) * n + column, scale);
}

template<int Depth>
cudaError_t launch_prefill_block(cudaStream_t stream, Scratch s, Bank bank, float* out, int rows, int k, int n,
        PrefillGroups groups) {
    const dim3 grid(n / PrefillCols, s.capacity);
    if (groups.pairs.indices) {
        project_prefill_block<Depth, 2, true, true><<<dim3(grid.x, groups.pairs.capacity),
            PrefillThreads, 0, stream>>>(s, bank, out, rows, k, n, groups.pairs);
        if (const auto rc = cudaPeekAtLastError(); rc != cudaSuccess) return rc;
        project_prefill_block<Depth, 1, true><<<dim3(grid.x, groups.tails.capacity),
            PrefillThreads, 0, stream>>>(s, bank, out, rows, k, n, groups.tails);
    } else {
        project_prefill_block<Depth><<<grid, PrefillThreads, 0, stream>>>(s, bank, out, rows, k, n);
    }
    return cudaPeekAtLastError();
}
}
