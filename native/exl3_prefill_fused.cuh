#pragma once

namespace {
struct PrefillPair {
    Bank up;
    const half* up_input;
    const half* down_scale;
    half* down_input;
    float limit;
};

constexpr int FusedBankThreads = 128;

template<int Panels, bool Indexed = false, bool LocalParity = false>
__global__ __launch_bounds__(2 * FusedBankThreads, 2) void project_prefill_fused(
        Scratch s, Bank gate, int rows, PrefillPair pair, PrefillList list = {}) {
    constexpr int PerBank = FusedBankThreads, Depth = 2, k = 2048, n = 512;
    constexpr int TileK = prefill_stage_k<Panels>();
    constexpr bool SameWarp = LocalParity && TileK == 64;
    const int block = prefill_block<Indexed>(s, list);
    if (block < 0) return;
    const Group g = s.groups[block];
    const int count = prefill_group_rows<Panels>(s, rows, g);
    if (count <= 0) return;
    // Keep the original even and odd K16 chains in the same warp.
    constexpr int Parities = SameWarp ? 2 : 1;
    constexpr int WarpsPerK = Parities * PerBank / 64;
    constexpr int TilesPerWarp = PrefillCols / 16 / WarpsPerK;
    constexpr int TotalWarps = PerBank / 16;
    const int side = threadIdx.x / PerBank;
    const int t = threadIdx.x % PerBank, lane = t % 32, warp = t / 32;
    const int odd = warp / WarpsPerK, col_warp = warp % WarpsPerK * TilesPerWarp * 16;
    const Bank bank = side ? pair.up : gate;
    const int column = blockIdx.x * PrefillCols;
    const int tiles_n = n / 16;
    const size_t row0 = size_t(block) * s.tile;
    const auto* input = (side ? pair.up_input : s.rotated) + row0 * k;
    const auto* packed = reinterpret_cast<const uint32_t*>(bank.packed)
        + (size_t(g.expert) * (k / 16) * tiles_n + column / 16) * 32;

    using Stage = PrefillStage<Panels, TileK>;
    constexpr int StageBytes = sizeof(Stage) * Depth;
    constexpr int ResultBytes = sizeof(float) * Panels * AccRows * PrefillCols;
    __shared__ __align__(16) unsigned char space[2][StageBytes > ResultBytes ? StageBytes : ResultBytes];
    auto* stage = reinterpret_cast<Stage*>(space[side]);
    auto copy = [&](int start, Stage& buf) {
        constexpr int A = Panels * AccRows * (TileK / 8);
        constexpr int B = (TileK / 16) * (PrefillCols / 16) * 8;
        #pragma unroll
        for (int pass = 0; pass < (A + B + PerBank - 1) / PerBank; ++pass) {
            const int i = t + pass * PerBank;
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
    auto* tile = reinterpret_cast<float (*)[PrefillCols]>(space[side]);
    const int r = lane / 4, c = col_warp + 2 * (lane % 4);
    auto write = [&](int r, int col, float v) {
        if (r < count) {
            if constexpr (SameWarp) tile[r][col] = v;
            else tile[r][col] = odd ? v : v + tile[r][col];
        }
    };
    auto total = [&](int panel, int col, int word) {
        const float even = sum[0][panel][col][word];
        if constexpr (SameWarp) return even + sum[1][panel][col][word];
        else return even;
    };
    #pragma unroll
    for (int pass = SameWarp ? 0 : 1; pass >= 0; --pass) {
        if (SameWarp || odd == pass) {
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
    const size_t col = size_t(g.expert) * n + column;
    const auto* g_tile = reinterpret_cast<const float (*)[PrefillCols]>(space[0]);
    const auto* u_tile = reinterpret_cast<const float (*)[PrefillCols]>(space[1]);
    const auto* down_scale = reinterpret_cast<const half4*>(pair.down_scale + col) + lane;
    // Restore both FP32 results before rounding the activation to half.
    for (int i = threadIdx.x / 32; i < count; i += TotalWarps) {
        const auto x = restore_register_values(g_tile[i], gate.output_scale + col);
        const auto y = restore_register_values(u_tile[i], pair.up.output_scale + col);
        const half4 a(
            __halves2half2(activation(x.x, y.x, pair.limit), activation(x.y, y.y, pair.limit)),
            __halves2half2(activation(x.z, y.z, pair.limit), activation(x.w, y.w, pair.limit)));
        had128(a, *down_scale, pair.down_input + (row0 + i) * n + column + 4 * lane);
    }
}

cudaError_t launch_prefill_fused(cudaStream_t stream, Scratch s, Bank gate, Bank up, Bank down,
        const half* up_input, half* down_input, Shape p, PrefillGroups groups) {
    const PrefillPair pair{up, up_input, down.input_scale, down_input, p.limit};
    const dim3 grid(p.intermediate / PrefillCols, s.capacity);
    if (groups.pairs.indices) {
        project_prefill_fused<2, true, true><<<dim3(grid.x, groups.pairs.capacity),
            2 * FusedBankThreads, 0, stream>>>(s, gate, p.rows, pair, groups.pairs);
        if (const auto rc = cudaPeekAtLastError(); rc != cudaSuccess) return rc;
        project_prefill_fused<1, true><<<dim3(grid.x, groups.tails.capacity),
            2 * FusedBankThreads, 0, stream>>>(s, gate, p.rows, pair, groups.tails);
    } else {
        project_prefill_fused<1><<<grid, 2 * FusedBankThreads, 0, stream>>>(s, gate, p.rows, pair);
    }
    return cudaPeekAtLastError();
}
}
