#include "abi.h"
#include "quant/reconstruct.cuh"
#include "quant/reconstruct_dot.cuh"
#include "quant/reconstruct_dot_rows.cuh"
#include "deepseek_projection.cuh"
#include <cuda_bf16.h>
#include <type_traits>

namespace {

// Each DeepSeek wo_a group has its own scales and trellis. Keep the original
// K order and round the result to BF16 before the following wo_b projection.
constexpr int Groups = 8, GroupK = 4096, GroupN = 1024;
struct OutputGroups { AmpWeaveStockBank bank[Groups]; };

template<int Bits>
__global__ __launch_bounds__(RH_THREADS) void unpack_groups(OutputGroups banks, half* out) {
    const auto& w = banks.bank[blockIdx.z];
    reconstruct_had_tile<Bits, 2>(out + blockIdx.z * GroupK * GroupN, w.packed,
        reinterpret_cast<const half*>(w.suh), reinterpret_cast<const half*>(w.svh),
        GroupN / 16, 0);
}

__global__ void gather_groups(const __nv_bfloat16* x, half* grouped, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * Groups * GroupK) return;
    const int g = i / GroupK % Groups, row = i / (Groups * GroupK);
    grouped[(g * rows + row) * GroupK + i % GroupK] = __float2half_rn(__bfloat162float(x[i]));
}

__global__ void join_groups(const float* grouped, __nv_bfloat16* out, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * Groups * GroupN) return;
    const int g = i / GroupN % Groups, row = i / (Groups * GroupN);
    out[i] = __float2bfloat16_rn(grouped[(g * rows + row) * GroupN + i % GroupN]);
}

template<int Codebook, int Bits, bool HalfBits = false>
int launch(cudaStream_t stream, const uint16_t* packed, const uint16_t* su,
           const uint16_t* sv, uint16_t* out, int k, int n, int first, int width) {
    // The trellis keeps its original stride; output and output scales are a span.
    reconstruct_had_kernel<Bits, Codebook, HalfBits>
        <<<dim3(width / 128, k / 128), RH_THREADS, 0, stream>>>(
            reinterpret_cast<half*>(out), packed, reinterpret_cast<const half*>(su),
            reinterpret_cast<const half*>(sv + first), n / 16, first / 16);
    return cudaPeekAtLastError();
}

template<int Codebook>
int dispatch(cudaStream_t stream, const uint16_t* packed, const uint16_t* su,
             const uint16_t* sv, uint16_t* out, int k, int n, int first, int width, int words) {
    #define AW_EXL3(Bits) launch<Codebook, Bits>(stream, packed, su, sv, out, k, n, first, width)
    switch (words) {
        case 16: return AW_EXL3(1);
        case 32: return AW_EXL3(2);
        case 48: return AW_EXL3(3);
        case 64: return AW_EXL3(4);
        case 80: return AW_EXL3(5);
        case 96: return AW_EXL3(6);
        case 112: return AW_EXL3(7);
        case 128: return AW_EXL3(8);
    }
    #undef AW_EXL3
    if constexpr (Codebook == 2) {
        switch (words) {
            case 24: return launch<2, 1, true>(stream, packed, su, sv, out, k, n, first, width);
            case 40: return launch<2, 2, true>(stream, packed, su, sv, out, k, n, first, width);
            case 56: return launch<2, 3, true>(stream, packed, su, sv, out, k, n, first, width);
        }
    }
    return cudaErrorNotSupported;
}

template<int Bits>
__global__ __launch_bounds__(RH_THREADS) void mul1_dot_tile(
    const half* input, const uint16_t* packed, const half* su, const half* sv,
    float* partial, int n) {
    reconstruct_had_dot_tile<Bits, 2>(input, packed, su, sv, n / 16, partial);
}

__global__ void finish_dot(const float* partial, half* out, int splits, int n) {
    const int col = blockIdx.x * 128 + threadIdx.x;
    float value = 0.0f;
    for (int i = 0; i < splits; ++i) value += partial[size_t(i) * n + col];
    out[col] = __float2half_rn(value);
}

template<int Rows, int Bits>
__global__ __launch_bounds__(RH_THREADS) void mul1_logits_tile(
    const half* input, const uint16_t* packed, const half* su, const half* sv,
    float* partial, int k, int n) {
    reconstruct_had_dot_rows<Rows, Bits, 2>(input, packed, su, sv, n / 16, k, partial);
}

template<typename Out>
__global__ void finish_rows(const float* partial, Out* out, int splits, int n) {
    const int col = blockIdx.x * 128 + threadIdx.x;
    const size_t row = blockIdx.y;
    float value = 0.0f;
    for (int i = 0; i < splits; ++i)
        value += partial[(row * splits + i) * n + col];
    if constexpr (std::is_same_v<Out, half>)
        out[row * n + col] = __float2half_rn(value);
    else
        out[row * n + col] = value;
}

template<int Bits>
void logits(cudaStream_t stream, const half* a, const uint16_t* packed,
    const half* su, const half* sv, float* partial, int rows, int k, int n) {
    const dim3 grid(n / 128, k / 128);
    #define AW_LOGITS(Rows) mul1_logits_tile<Rows, Bits><<<grid, RH_THREADS, 0, stream>>>(a, packed, su, sv, partial, k, n)
    switch (rows) {
        case 1: AW_LOGITS(1); break;
        case 2: AW_LOGITS(2); break;
        case 3: AW_LOGITS(3); break;
        case 4: AW_LOGITS(4); break;
    }
    #undef AW_LOGITS
}

template<typename Out>
int project_rows(cudaStream_t stream, const uint16_t* input, const uint16_t* packed,
    const uint16_t* su, const uint16_t* sv, Out* out,
    float* partial, int rows, int k, int n, int words) {
    if (!stream || !input || !packed || !su || !sv || !out || !partial ||
        rows < 1 || rows > 4 || k < 128 || k % 128 || k / 128 > 65535 || n < 128 || n % 128)
        return cudaErrorInvalidValue;
    auto a = reinterpret_cast<const half*>(input);
    auto scales_u = reinterpret_cast<const half*>(su);
    auto scales_v = reinterpret_cast<const half*>(sv);
    #define AW_LOGIT_BITS(Bits) logits<Bits>(stream, a, packed, scales_u, scales_v, partial, rows, k, n)
    switch (words) {
        case 80: AW_LOGIT_BITS(5); break;
        case 96: AW_LOGIT_BITS(6); break;
        case 112: AW_LOGIT_BITS(7); break;
        case 128: AW_LOGIT_BITS(8); break;
        default: return cudaErrorNotSupported;
    }
    #undef AW_LOGIT_BITS
    auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    finish_rows<<<dim3(n / 128, rows), 128, 0, stream>>>(partial, out, k / 128, n);
    return cudaPeekAtLastError();
}

}

extern "C" int ampweave_exl3_mul1_decode(cudaStream_t stream, const uint16_t* input,
    const uint16_t* packed, const uint16_t* su, const uint16_t* sv, uint16_t* out,
    float* partial, int k, int n, int words) {
    if (!stream || !input || !packed || !su || !sv || !out || !partial ||
        k < 128 || k % 128 || k / 128 > 65535 || n < 128 || n % 128)
        return cudaErrorInvalidValue;
    const dim3 grid(n / 128, k / 128);
    auto x = reinterpret_cast<const half*>(input);
    auto scales_u = reinterpret_cast<const half*>(su);
    auto scales_v = reinterpret_cast<const half*>(sv);
    #define AW_DOT(Bits) mul1_dot_tile<Bits><<<grid, RH_THREADS, 0, stream>>>(x, packed, scales_u, scales_v, partial, n)
    switch (words) {
        case 80: AW_DOT(5); break;
        case 96: AW_DOT(6); break;
        case 112: AW_DOT(7); break;
        case 128: AW_DOT(8); break;
        default: return cudaErrorNotSupported;
    }
    #undef AW_DOT
    auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    finish_dot<<<n / 128, 128, 0, stream>>>(partial, reinterpret_cast<half*>(out), k / 128, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_exl3_mul1_logits(cudaStream_t stream, const uint16_t* input,
    const uint16_t* packed, const uint16_t* su, const uint16_t* sv, float* out,
    float* partial, int rows, int k, int n, int words) {
    return project_rows(stream, input, packed, su, sv, out, partial, rows, k, n, words);
}

extern "C" int ampweave_exl3_mul1_rows(cudaStream_t stream, const uint16_t* input,
    const uint16_t* packed, const uint16_t* su, const uint16_t* sv, uint16_t* out,
    float* partial, int rows, int k, int n, int words) {
    return project_rows(stream, input, packed, su, sv, reinterpret_cast<half*>(out),
        partial, rows, k, n, words);
}

extern "C" int ampweave_deepseek_project_fp16(cudaStream_t stream, const half* x,
        const half* weights, void* out, int rows, int k, int n, int fp32) {
    if (!stream || !x || !weights || !out || rows < 1 || rows > 4096 ||
        k < 128 || k % 64 || n < 64 || n % 64) return cudaErrorInvalidValue;
    return fp32
        ? deepseek_projection::launch(stream, x, weights, static_cast<float*>(out), rows, k, n, 1)
        : deepseek_projection::launch(stream, x, weights, static_cast<half*>(out), rows, k, n, 1);
}

extern "C" int ampweave_deepseek_unpack_groups(cudaStream_t stream,
        const AmpWeaveStockBank* banks, half* dense, int words) {
    if (!stream || !banks || !dense || (words != 64 && words != 96))
        return cudaErrorInvalidValue;
    OutputGroups weights;
    for (int g = 0; g < Groups; ++g) weights.bank[g] = banks[g];
    const dim3 grid(GroupN / 128, GroupK / 128, Groups);
    if (words == 96) unpack_groups<6><<<grid, RH_THREADS, 0, stream>>>(weights, dense);
    else unpack_groups<4><<<grid, RH_THREADS, 0, stream>>>(weights, dense);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_deepseek_output_groups(cudaStream_t stream, const half* dense,
        const __nv_bfloat16* x, __nv_bfloat16* out, float* scratch, int rows) {
    if (!stream || !x || !out || !dense || !scratch || rows < 1 || rows > 4096)
        return cudaErrorInvalidValue;
    auto* input = reinterpret_cast<half*>(scratch);
    auto* result = scratch + size_t(rows) * Groups * GroupK / 2;
    gather_groups<<<rows * Groups * GroupK / 256, 256, 0, stream>>>(x, input, rows);
    auto rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    rc = deepseek_projection::launch(stream, input, dense, result, rows, GroupK, GroupN, Groups);
    if (rc != cudaSuccess) return rc;
    join_groups<<<rows * Groups * GroupN / 256, 256, 0, stream>>>(result, out, rows);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_exl3_reconstruct_span(cudaStream_t stream, const uint16_t* packed,
    const uint16_t* su, const uint16_t* sv, uint16_t* out,
    int k, int n, int first, int width, int words, int codebook) {
    if (!stream || !packed || !su || !sv || !out || k < 128 || k % 128 || k / 128 > 65535 ||
        n < 128 || n % 128 || first < 0 || first % 128 || width < 128 || width % 128 ||
        first > n || width > n - first)
        return cudaErrorInvalidValue;
    switch (codebook) {
        case 0: return dispatch<0>(stream, packed, su, sv, out, k, n, first, width, words);
        case 1: return dispatch<1>(stream, packed, su, sv, out, k, n, first, width, words);
        case 2: return dispatch<2>(stream, packed, su, sv, out, k, n, first, width, words);
        default: return cudaErrorNotSupported;
    }
}
