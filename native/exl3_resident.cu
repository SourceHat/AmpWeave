#include "abi.h"
#include <cuda_fp16.h>
#include <stdint.h>

// Same FP32 accumulation order as the packed EXL3 MLP dot. Only the
// producer of the FP16 weights changes: this arm reads a resident matrix.
namespace {
struct __align__(8) Half4 {
    half2 lo;
    half2 hi;
};

template<int Rows>
__global__ __launch_bounds__(256)
void dense_tile(const half* __restrict__ a, const half* __restrict__ w,
                float* __restrict__ partial, int k, int n) {
    constexpr int Cols = 128, Warps = 8, KPerWarp = 16;
    __shared__ float warp_sums[Rows][Warps][Cols];
    const int t = threadIdx.x;
    const int warp = t / 32, c = (t % 32) * 4;
    const int start_k = blockIdx.y * 128 + warp * KPerWarp;
    const int start_n = blockIdx.x * Cols;
    float acc[Rows][4] = {};

    #pragma unroll
    for (int r = 0; r < KPerWarp; ++r) {
        const Half4 v = *reinterpret_cast<const Half4*>(w + (size_t)(start_k + r) * n + start_n + c);
        const float weight[4] = {
            __low2float(v.lo), __high2float(v.lo), __low2float(v.hi), __high2float(v.hi)
        };
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const float x = __half2float(a[(size_t)row * k + start_k + r]);
            #pragma unroll
            for (int col = 0; col < 4; ++col)
                acc[row][col] = __fmaf_rn(x, weight[col], acc[row][col]);
        }
    }

    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        #pragma unroll
        for (int col = 0; col < 4; ++col)
            warp_sums[row][warp][c + col] = acc[row][col];
    }
    __syncthreads();
    if (t < Cols) {
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            float sum = 0.f;
            #pragma unroll
            for (int plane = 0; plane < Warps; ++plane)
                sum += warp_sums[row][plane][t];
            partial[((size_t)row * gridDim.y + blockIdx.y) * n + start_n + t] = sum;
        }
    }
}

__global__ void finish(const float* partial, half* out, int splits, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    float sum = 0.f;
    for (int i = 0; i < splits; ++i)
        sum += partial[((size_t)row * splits + i) * n + c];
    out[(size_t)row * n + c] = __float2half_rn(sum);
}
}

extern "C" int ampweave_exl3_resident_mlp(cudaStream_t stream, const uint16_t* a,
    const uint16_t* w, uint16_t* out, float* partial, int m, int k, int n) {
    if (!stream || !a || !w || !out || !partial || k < 128 || n < 128 ||
        k % 128 || n % 128 || k / 128 > 65535)
        return cudaErrorInvalidValue;
    const dim3 grid(n / 128, k / 128);
    auto* input = reinterpret_cast<const half*>(a);
    auto* weight = reinterpret_cast<const half*>(w);
    switch (m) {
        case 1: dense_tile<1><<<grid, 256, 0, stream>>>(input, weight, partial, k, n); break;
        case 2: dense_tile<2><<<grid, 256, 0, stream>>>(input, weight, partial, k, n); break;
        case 3: dense_tile<3><<<grid, 256, 0, stream>>>(input, weight, partial, k, n); break;
        case 4: dense_tile<4><<<grid, 256, 0, stream>>>(input, weight, partial, k, n); break;
        default: return cudaErrorInvalidValue;
    }
    auto err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;
    finish<<<dim3(n / 128, m), 128, 0, stream>>>(partial, reinterpret_cast<half*>(out), k / 128, n);
    return cudaPeekAtLastError();
}
