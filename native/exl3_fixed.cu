// Original-basis reconstruction derived from ExLlamaV3 (MIT).
// See THIRD_PARTY.md for the pinned revision and notice.
#include "abi.h"
#include "quant/reconstruct.cuh"
#include <mma.h>
#include <type_traits>

namespace {
template <int K, int cb, bool HALF = false>
__device__ __forceinline__ void reconstruct_fixed_tile(half2* stile, uint4* scratch,
    const uint16_t* g_packed, const half* suh, const half* svh, int packed_blocks_n,
    int packed_n_offset, int kb, int nb) {
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);
    constexpr float r_scale = 0.08838834764831845f;

    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int n = nb * 8;

    auto& s_packed = *reinterpret_cast<uint32_t (*)[8][8][packed_size / 2]>(scratch);

    auto tix = [&] (int R, int q, int p)
    {
        return R * 64 + (q ^ ((R >> 2) & 31)) * 2 + p;
    };

    constexpr int j_int4 = packed_size / 8;
    for (int u = t; u < 8 * 8 * j_int4; u += RH_THREADS)
    {
        int j = u / (8 * j_int4);
        int r = u % (8 * j_int4);
        const uint16_t* gp = g_packed +
            ((size_t) ((kb * 8 + j) * packed_blocks_n + packed_n_offset + n)) * packed_size;
        ((int4*) s_packed[j])[r] = ((const int4*) gp)[r];
    }
    __syncthreads();

    for (int jj = 0; jj < 8 * 8 / (RH_THREADS / 32); ++jj)
    {
        int j = (warp_id / 8) * (8 / (RH_THREADS / 256)) + jj;
        int wn = warp_id % 8;
        register FragB frag[2];
        dq_dispatch<K, cb, HALF>(s_packed[j][wn], lane_id * 8, frag[0], frag[1]);

        half2 n0 = __shfl_down_sync(0xFFFFFFFF, frag[0][0], 4, 32);
        half2 n1 = __shfl_down_sync(0xFFFFFFFF, frag[0][1], 4, 32);
        half2 n2 = __shfl_down_sync(0xFFFFFFFF, frag[1][0], 4, 32);
        half2 n3 = __shfl_down_sync(0xFFFFFFFF, frag[1][1], 4, 32);

        if (!(lane_id & 4))
        {
            half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
            half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
            half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
            half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
            half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
            half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
            half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
            half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
            int r0 = j * 16 + (lane_id % 4) * 2;
            int r1 = r0 + 1;
            int r2 = r0 + 8;
            int r3 = r0 + 9;
            int c0 = lane_id / 8;
            int q0 = (wn * 8 + c0) >> 1, p0 = c0 & 1;
            int q1 = (wn * 8 + c0 + 4) >> 1, p1 = c0 & 1;
            stile[tix(r0, q0, p0)] = m0;
            stile[tix(r1, q0, p0)] = m1;
            stile[tix(r2, q0, p0)] = m2;
            stile[tix(r3, q0, p0)] = m3;
            stile[tix(r0, q1, p1)] = m4;
            stile[tix(r1, q1, p1)] = m5;
            stile[tix(r2, q1, p1)] = m6;
            stile[tix(r3, q1, p1)] = m7;
        }
    }
    __syncthreads();

    const half2 rs2 = __float2half2_rn(r_scale);
    constexpr int CHUNKS_PW = 32 / (RH_THREADS / 32);
    #pragma unroll
    for (int qq = 0; qq < CHUNKS_PW; ++qq)
    {
        int q = warp_id * CHUNKS_PW + qq;
        int qs = q ^ lane_id;
        // a[i]/b[i]: 4 columns x row (4 * lane + i), all four rows share swizzle == lane
        half2 a[4], b[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            half4 v = *((const half4*) (stile + (lane_id * 4 + i) * 64 + qs * 2));
            a[i] = v.x;
            b[i] = v.y;
        }
        // butterfly over the 4 rows, two columns at a time, fp16 with pre-applied scale
        #pragma unroll
        for (int x = 0; x < 2; ++x)
        {
            half2* v = x == 0 ? a : b;
            half2 s0 = __hadd2(v[0], v[1]), d0 = __hsub2(v[0], v[1]);
            half2 s1 = __hadd2(v[2], v[3]), d1 = __hsub2(v[2], v[3]);
            v[0] = __hmul2(__hadd2(s0, s1), rs2);
            v[1] = __hmul2(__hadd2(d0, d1), rs2);
            v[2] = __hmul2(__hsub2(s0, s1), rs2);
            v[3] = __hmul2(__hsub2(d0, d1), rs2);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = shuffle_had_h2x32(v[i], lane_id);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            half4 v;
            v.x = a[i];
            v.y = b[i];
            *((half4*) (stile + (lane_id * 4 + i) * 64 + qs * 2)) = v;
        }
    }
    __syncthreads();

    // Row transform fused with the store: after the lane butterfly, lane l holds the
    // FINAL columns 4l..4l+3 of row R. Apply the sign scales in registers and write the
    // coalesced 256-byte row directly.
    constexpr int ROWS_PW = 128 / (RH_THREADS / 32);
    const half4 sv4 = ((const half4*) svh)[nb * 32 + lane_id];
    #pragma unroll
    for (int rr = 0; rr < ROWS_PW; ++rr)
    {
        int R = warp_id * ROWS_PW + rr;
        int base = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        half2 v01 = stile[base];
        half2 v23 = stile[base + 1];
        float v0 = __low2float(v01), v1 = __high2float(v01);
        float v2 = __low2float(v23), v3 = __high2float(v23);
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        half2 h01 = __hmul2(__floats2half2_rn(s0 + s1, d0 + d1), rs2);
        half2 h23 = __hmul2(__floats2half2_rn(s0 - s1, d0 - d1), rs2);
        h01 = shuffle_had_h2x32(h01, lane_id);
        h23 = shuffle_had_h2x32(h23, lane_id);
        half2 su2 = __half2half2(suh[kb * 128 + R]);
        half4 v;
        v.x = __hmul2(__hmul2(h01, su2), sv4.x);
        v.y = __hmul2(__hmul2(h23, su2), sv4.y);
        // All lanes finish reading this swizzled row before it is rewritten.
        __syncwarp();
        reinterpret_cast<half4*>(stile + R * 64)[lane_id] = v;
    }
}

namespace mma = nvcuda::wmma;
constexpr int Tile = 128, Rows = 16;

template<int Bits>
constexpr int shared_bytes = Tile * Tile * (16 + Bits) / 8;

template<int Bits, typename Out>
__global__ __launch_bounds__(RH_THREADS) void project(const half* a, const uint16_t* packed,
    const half* su, const half* sv, Out* out, int m, int k, int n, int first, int width) {
    extern __shared__ __align__(32) unsigned char arena[];
    auto* tile = reinterpret_cast<half2*>(arena);
    auto* scratch = reinterpret_cast<uint4*>(arena + Tile * Tile * sizeof(half));
    auto* w = reinterpret_cast<half*>(tile);
    auto* x = reinterpret_cast<half*>(scratch);
    const int t = threadIdx.x, col = (t / 32) * 16;
    const int nb = first / Tile + blockIdx.x, row = blockIdx.y * Rows;
    mma::fragment<mma::accumulator, 16, 16, 16, float> sum;
    mma::fill_fragment(sum, 0.f);
    for (int kb = 0; kb < k / Tile; ++kb) {
        reconstruct_fixed_tile<Bits, 2>(tile, scratch, packed, su, sv, n / 16, 0, kb, nb);
        // The packed scratch is reusable once the weight tile is reconstructed.
        for (int i = t * 8; i < Rows * Tile; i += 8 * RH_THREADS) {
            const int r = row + i / Tile;
            const auto part = r < m
                ? *reinterpret_cast<const uint4*>(a + size_t(r) * k + kb * Tile + i % Tile)
                : uint4{};
            *reinterpret_cast<uint4*>(x + i) = part;
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < Tile; s += 16) {
            mma::fragment<mma::matrix_a, 16, 16, 16, half, mma::row_major> qa;
            mma::fragment<mma::matrix_b, 16, 16, 16, half, mma::row_major> qb;
            mma::load_matrix_sync(qa, x + s, Tile);
            mma::load_matrix_sync(qb, w + s * Tile + col, Tile);
            mma::mma_sync(sum, qa, qb, sum);
        }
        __syncthreads();
    }
    auto* y = reinterpret_cast<float*>(tile);
    mma::store_matrix_sync(y + col, sum, Tile, mma::mem_row_major);
    __syncthreads();
    for (int i = t; i < Rows * Tile; i += RH_THREADS) {
        if (row + i / Tile >= m) continue;
        const size_t dst = size_t(row + i / Tile) * width + blockIdx.x * Tile + i % Tile;
        if constexpr (std::is_same_v<Out, half>)
            out[dst] = __float2half_rn(y[i]);
        else
            out[dst] = y[i];
    }
}

template<int Bits, typename Out>
int launch(cudaStream_t stream, const uint16_t* a, const uint16_t* packed, const uint16_t* su,
    const uint16_t* sv, Out* out, int m, int k, int n, int first, int width) {
    project<Bits, Out><<<dim3(width / Tile, (m - 1) / Rows + 1), RH_THREADS, shared_bytes<Bits>, stream>>>(
        reinterpret_cast<const half*>(a), packed, reinterpret_cast<const half*>(su),
        reinterpret_cast<const half*>(sv), out, m, k, n, first, width);
    return cudaPeekAtLastError();
}

template<int Bits>
int configure() {
    auto rc = cudaFuncSetAttribute(project<Bits, half>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<Bits>);
    if (rc != cudaSuccess) return rc;
    return cudaFuncSetAttribute(project<Bits, float>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<Bits>);
}
}

extern "C" int ampweave_exl3_prepare_fixed() {
    int rc = configure<4>();
    if (rc == cudaSuccess) rc = configure<5>();
    if (rc == cudaSuccess) rc = configure<6>();
    if (rc == cudaSuccess) rc = configure<7>();
    if (rc == cudaSuccess) rc = configure<8>();
    return rc;
}

extern "C" int ampweave_exl3_fixed_project_span(cudaStream_t stream, const uint16_t* a, const uint16_t* packed,
    const uint16_t* su, const uint16_t* sv, void* out, int m, int k, int n, int first, int width,
    int words, int fp32) {
    if (!stream || !a || !packed || !su || !sv || !out ||
        m < 1 || k < Tile || k % Tile || n < Tile || n % Tile ||
        first < 0 || first % Tile || width < Tile || width % Tile || width > n || first > n - width)
        return cudaErrorInvalidValue;
    #define AMPWEAVE_FIXED(Bits) return fp32 ? launch<Bits>(stream, a, packed, su, sv, static_cast<float*>(out), m, k, n, first, width) \
        : launch<Bits>(stream, a, packed, su, sv, static_cast<half*>(out), m, k, n, first, width)
    switch (words) {
        case 64: AMPWEAVE_FIXED(4);
        case 80: AMPWEAVE_FIXED(5);
        case 96: AMPWEAVE_FIXED(6);
        case 112: AMPWEAVE_FIXED(7);
        case 128: AMPWEAVE_FIXED(8);
        default: return cudaErrorNotSupported;
    }
    #undef AMPWEAVE_FIXED
}

extern "C" int ampweave_exl3_fixed_project(cudaStream_t stream, const uint16_t* a, const uint16_t* packed,
    const uint16_t* su, const uint16_t* sv, void* out, int m, int k, int n, int words, int fp32) {
    return ampweave_exl3_fixed_project_span(stream, a, packed, su, sv, out, m, k, n, 0, n, words, fp32);
}
