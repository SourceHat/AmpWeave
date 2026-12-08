#include "abi.h"
#include "quant/reconstruct.cuh"
#include "quant/reconstruct_dot.cuh"
#include "quant/reconstruct_dot_rows.cuh"
#include <algorithm>

#define CEIL_DIVIDE(x, size) (((x) + (size) - 1) / (size))
#include "quant/exl3_gemv_kernel.cuh"
#undef CEIL_DIVIDE

namespace {
constexpr int GEMV_THREADS = 512;
constexpr int GEMV_COLUMNS = 32;
const void* gemv_kernel() {
    return reinterpret_cast<const void*>(exl3_gemv_kernel<4, false, 0, 0, 0, false, false, true>);
}
}

extern "C" int ampweave_exl3_gemv_blocks_per_sm(int* blocks) {
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks, gemv_kernel(), GEMV_THREADS, 0);
}

extern "C" int ampweave_exl3_gemv(cudaStream_t stream, const uint16_t* x, const uint16_t* packed,
    const uint16_t* su, const uint16_t* sv, uint16_t* out, uint16_t* rotated,
    int k, int n, int max_blocks) {
    if (!stream || !x || !packed || !su || !sv || !out || !rotated ||
        k < 128 || n < 128 || k % 128 || n % 128 || max_blocks < 1)
        return cudaErrorInvalidValue;
    auto* input = reinterpret_cast<const half*>(x);
    auto* scales_u = reinterpret_cast<const half*>(su);
    auto* scales_v = reinterpret_cast<const half*>(sv);
    auto* had = reinterpret_cast<half*>(rotated);
    void* output = out;
    int rows = 1;
    // The kernel synchronizes the grid instead of using the GEMM lock array.
    int* locks = nullptr;
    void* args[] = {&input, &packed, &output, &rows, &k, &n, &locks, &scales_u, &had, &scales_v};
    return cudaLaunchCooperativeKernel(gemv_kernel(), std::min(n / GEMV_COLUMNS, max_blocks),
                                       GEMV_THREADS, args, 0, stream);
}

__global__ __launch_bounds__(RH_THREADS)
void mlp_dot_tile(const half* input, const uint16_t* packed, const half* su,
                  const half* sv, float* partial, int n) {
    reconstruct_had_dot_tile<4, 0>(input, packed, su, sv, n / 16, partial);
}

__global__ void mlp_dot_finish(const float* partial, half* out, int splits, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    float value = 0.f;
    for (int i = 0; i < splits; ++i) value += partial[size_t(i) * n + col];
    out[col] = __float2half_rn(value);
}

extern "C" int ampweave_exl3_mlp_dot(cudaStream_t stream, const uint16_t* input, const uint16_t* packed,
    const uint16_t* su, const uint16_t* sv, uint16_t* out, float* partial, int k, int n) {
    if (!stream || !input || !packed || !su || !sv || !out || !partial ||
        k < 128 || n < 128 || k % 128 || n % 128 || k / 128 > 65535)
        return cudaErrorInvalidValue;
    mlp_dot_tile<<<dim3(n / 128, k / 128), RH_THREADS, 0, stream>>>(
        reinterpret_cast<const half*>(input), packed, reinterpret_cast<const half*>(su),
        reinterpret_cast<const half*>(sv), partial, n);
    auto err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;
    mlp_dot_finish<<<n / 128, 128, 0, stream>>>(partial, reinterpret_cast<half*>(out), k / 128, n);
    return cudaPeekAtLastError();
}

template<int Rows>
__global__ __launch_bounds__(RH_THREADS)
void mlp_dot_rows(const half* input, const uint16_t* packed, const half* su,
                  const half* sv, float* partial, int k, int n) {
    reconstruct_had_dot_rows<Rows, 4, 0>(input, packed, su, sv, n / 16, k, partial);
}

__global__ void mlp_dot_rows_finish(const float* partial, half* out, int splits, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    float value = 0.f;
    for (int i = 0; i < splits; ++i)
        value += partial[(size_t(row) * splits + i) * n + col];
    out[size_t(row) * n + col] = __float2half_rn(value);
}

extern "C" int ampweave_exl3_mlp_rows(cudaStream_t stream, const uint16_t* input,
    const uint16_t* packed, const uint16_t* su, const uint16_t* sv, uint16_t* out,
    float* partial, int m, int k, int n) {
    if (!stream || !input || !packed || !su || !sv || !out || !partial ||
        m < 2 || m > 4 || k < 128 || n < 128 || k % 128 || n % 128 || k / 128 > 65535)
        return cudaErrorInvalidValue;
    const dim3 grid(n / 128, k / 128);
    auto* a = reinterpret_cast<const half*>(input);
    auto* scales_u = reinterpret_cast<const half*>(su);
    auto* scales_v = reinterpret_cast<const half*>(sv);
    switch (m) {
        case 2: mlp_dot_rows<2><<<grid, RH_THREADS, 0, stream>>>(a, packed, scales_u, scales_v, partial, k, n); break;
        case 3: mlp_dot_rows<3><<<grid, RH_THREADS, 0, stream>>>(a, packed, scales_u, scales_v, partial, k, n); break;
        case 4: mlp_dot_rows<4><<<grid, RH_THREADS, 0, stream>>>(a, packed, scales_u, scales_v, partial, k, n); break;
    }
    auto err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;
    mlp_dot_rows_finish<<<dim3(n / 128, m), 128, 0, stream>>>(
        partial, reinterpret_cast<half*>(out), k / 128, n);
    return cudaPeekAtLastError();
}

template<int bits, int cb>
int run_had(cudaStream_t stream, const uint16_t* packed, const uint16_t* su, const uint16_t* sv,
            uint16_t* w, int k, int n) {
    reconstruct_had_kernel<bits, cb><<<dim3(n / 128, k / 128), RH_THREADS, 0, stream>>>(
        reinterpret_cast<half*>(w), packed, reinterpret_cast<const half*>(su),
        reinterpret_cast<const half*>(sv), n / 16, 0);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_exl3_reconstruct(cudaStream_t stream, const uint16_t* packed,
    const uint16_t* su, const uint16_t* sv, uint16_t* w, int k, int n, int bits, int codebook) {
    if (!stream || !packed || !su || !sv || !w || k < 128 || n < 128 || k % 128 || n % 128)
        return cudaErrorInvalidValue;
    if (codebook != 0) return cudaErrorNotSupported;
    if (bits == 4) return run_had<4, 0>(stream, packed, su, sv, w, k, n);
    if (bits == 6) return run_had<6, 0>(stream, packed, su, sv, w, k, n);
    return cudaErrorNotSupported;
}

extern "C" int ampweave_exl3_rotated_prefix(cudaStream_t stream, const uint16_t* packed,
    uint16_t* w, int k, int n, int codebook) {
    if (!stream || !packed || !w || k < 128 || n < 128 || k % 128 || n % 128 || codebook != 0)
        return cudaErrorInvalidValue;
    reconstruct_kernel<4, 0><<<dim3(1, k / 16), 256, 0, stream>>>(
        reinterpret_cast<half*>(w), packed, n / 16, 0);
    return cudaPeekAtLastError();
}
