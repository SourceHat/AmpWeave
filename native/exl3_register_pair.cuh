#pragma once

namespace {
constexpr int RegisterTile = 128;
constexpr int RegisterThreads = (RegisterTile / 16) * 32;

__device__ __forceinline__ void decode_register_word(uint32_t b, int lane, FragB& first, FragB& second) {
    const uint32_t a = __shfl_sync(0xffffffffu, b, (lane + 31) & 31);
    const uint32_t s = __funnelshift_r(b, a, 20);
    first[0] = decode_3inst_2<2>((s >> 8) & 0xffffu, (s >> 4) & 0xffffu);
    first[1] = decode_3inst_2<2>(s & 0xffffu, (b >> 16) & 0xffffu);
    second[0] = decode_3inst_2<2>((b >> 12) & 0xffffu, (b >> 8) & 0xffffu);
    second[1] = decode_3inst_2<2>((b >> 4) & 0xffffu, b & 0xffffu);
}

__device__ __forceinline__ void decode_registers(const uint32_t* tile, int lane, FragB& first, FragB& second) {
    decode_register_word(__ldg(tile + lane), lane, first, second);
}

__device__ float4 restore_register_values(const float* in, const half* scale) {
    const int lane = threadIdx.x & 31;
    const float4 v = reinterpret_cast<const float4*>(in)[lane];
    const auto s = reinterpret_cast<const half4*>(scale)[lane];
    const float s0 = v.x + v.y, s1 = v.z + v.w, d0 = v.x - v.y, d1 = v.z - v.w;
    float a = s0 + s1, b = d0 + d1, c = s0 - s1, d = d0 - d1;
    shuffle_had_f2x32(a, b, lane);
    shuffle_had_f2x32(c, d, lane);
    constexpr float norm = 0.088388347648f;
    return make_float4((a * norm) * __low2float(s.x), (b * norm) * __high2float(s.x),
                    (c * norm) * __low2float(s.y), (d * norm) * __high2float(s.y));
}

__device__ void restore_register_tile(const float* in, float* out, const half* scale) {
    reinterpret_cast<float4*>(out)[threadIdx.x & 31] = restore_register_values(in, scale);
}


template<int Bits = 4>
__device__ __forceinline__ void project_register_group(
    Scratch s, Bank b, float* out, int rows, int k, int n, int group) {
    if (group >= *s.total) return;
    const Group g = s.groups[group];
    if (g.expert < 0) return;
    const int count = min(s.tile, min(s.counts[g.expert], rows) - g.first);
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, r = lane / 4, col = (lane & 3) * 2;
    const int nt = blockIdx.x * (RegisterTile / 16) + warp;
    const size_t row = size_t(group) * s.tile + r;
    const half* row0 = r < count ? s.rotated + row * k : nullptr;
    const half* row1 = r + 8 < count ? s.rotated + (row + 8) * k : nullptr;
    const auto* packed = reinterpret_cast<const uint32_t*>(b.packed)
        + (size_t(g.expert) * (k / 16) * (n / 16) + nt) * (8 * Bits);
    const int stride = (n / 16) * (8 * Bits);
    const auto zero = __float2half2_rn(0.f);
    FragC acc[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][w][i] = 0.f;
        }
    }
    for (int step = 0; step < k; step += 32) {
        // Preserve the separate even and odd K16 accumulators of the existing K32 tile.
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int at = step + col + 16 * j;
            FragA a;
            a[0] = row0 ? *reinterpret_cast<const half2*>(row0 + at) : zero;
            a[1] = row1 ? *reinterpret_cast<const half2*>(row1 + at) : zero;
            a[2] = row0 ? *reinterpret_cast<const half2*>(row0 + at + 8) : zero;
            a[3] = row1 ? *reinterpret_cast<const half2*>(row1 + at + 8) : zero;
            FragB first, second;
            if constexpr (Bits == 4)
                decode_registers(packed + size_t(j) * stride, lane, first, second);
            else
                dq_dispatch<Bits, 2>(packed + size_t(j) * stride, lane * 8, first, second);
            ptx_mma_m16n8k16(a, first, acc[j][0]);
            ptx_mma_m16n8k16(a, second, acc[j][1]);
        }
        packed += 2 * stride;
    }
    __shared__ __align__(16) float tile[16][RegisterTile];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = warp * 16 + j * 8 + col;
        if (r < count) {
            tile[r][c] = acc[0][j][0] + acc[1][j][0];
            tile[r][c + 1] = acc[0][j][1] + acc[1][j][1];
        }
        if (r + 8 < count) {
            tile[r + 8][c] = acc[0][j][2] + acc[1][j][2];
            tile[r + 8][c + 1] = acc[0][j][3] + acc[1][j][3];
        }
    }
    __syncthreads();
    const int c = blockIdx.x * RegisterTile;
    for (int i = warp; i < count; i += RegisterTile / 16)
        restore_register_tile(tile[i], out + (size_t(group) * s.tile + i) * n + c,
            b.output_scale + size_t(g.expert) * n + c);
}

template<int Bits = 4>
__global__ void project_in_registers(Scratch s, Bank b, float* out, int rows, int k, int n) {
    project_register_group<Bits>(s, b, out, rows, k, n, blockIdx.y);
}

void launch_register_projection(cudaStream_t stream, Scratch s, Bank b, float* out, int rows, int k, int n) {
    project_in_registers<<<dim3(n / RegisterTile, s.capacity), RegisterThreads, 0, stream>>>(s, b, out, rows, k, n);
}
}

namespace {
template<int Bits = 4>
__global__ void project_paired_registers(Scratch s, PairedScratch extra, Bank first, Bank second, Shape p) {
    int group = blockIdx.y;
    float* out = s.gate;
    if (group >= s.capacity) {
        group -= s.capacity;
        s.rotated = extra.rotated;
        first = second;
        out = s.values;
    }
    project_register_group<Bits>(s, first, out, p.rows, p.hidden, p.intermediate, group);
}
}
