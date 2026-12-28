#include "abi.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <type_traits>

namespace {
template<int Type> struct Layout;
template<> struct Layout<6>  { static constexpr int values = 32, bytes = 22; };  // Q5_0
template<> struct Layout<7>  { static constexpr int values = 32, bytes = 24; };  // Q5_1
template<> struct Layout<8>  { static constexpr int values = 32, bytes = 34; };  // Q8_0
template<> struct Layout<10> { static constexpr int values = 256, bytes = 84; };  // Q2_K
template<> struct Layout<11> { static constexpr int values = 256, bytes = 110; }; // Q3_K
template<> struct Layout<12> { static constexpr int values = 256, bytes = 144; }; // Q4_K
template<> struct Layout<13> { static constexpr int values = 256, bytes = 176; }; // Q5_K
template<> struct Layout<14> { static constexpr int values = 256, bytes = 210; }; // Q6_K
template<> struct Layout<39> { static constexpr int values = 32, bytes = 17; }; // MXFP4

__device__ float half_at(const uint8_t* block, int offset) {
    return __half2float(*reinterpret_cast<const half*>(block + offset));
}

__device__ float e8m0_at(uint8_t exponent) {
    const uint32_t bits = exponent == 0 ? 0x00400000u : uint32_t(exponent) << 23;
    return __int_as_float(bits);
}

__device__ float mxfp4_value(int code) {
    constexpr float values[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return values[code & 0x0f];
}

__global__ void emulate_q8_1(const half* in, half* out, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = __half2float(in[i]);
    float peak = fabsf(x);
    for (int delta = 16; delta; delta /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta));
    const float inv = peak ? 127.f / peak : 0.f;
    out[i] = __float2half_rn(peak ? roundf(x * inv) / inv : 0.f);
}

template<int Type>
__device__ float value_at(const uint8_t* packed, size_t i) {
    const uint8_t* b = packed + (i / Layout<Type>::values) * Layout<Type>::bytes;
    const int j = i % Layout<Type>::values;
    float value;
    if constexpr (Type == 8) {
        value = half_at(b, 0) * int8_t(b[2 + j]);
    } else if constexpr (Type == 10) {
        const int n = j / 128;
        const int l = j % 128;
        const int lane = l % 32;
        const int section = l / 32;
        const int scale = 8 * n + lane / 16 + 2 * section;
        const int q = (b[16 + 32 * n + lane] >> (2 * section)) & 3;
        const float d = half_at(b, 80);
        const float dmin = half_at(b, 82);
        value = d * (b[scale] & 0x0f) * q - dmin * (b[scale] >> 4);
    } else if constexpr (Type == 39) {
        const uint8_t packed = b[1 + (j < 16 ? j : j - 16)];
        const int code = j < 16 ? packed & 0x0f : packed >> 4;
        // GGUF stores the low and high nibbles as the first and second halves.
        value = e8m0_at(b[0]) * mxfp4_value(code);
    } else if constexpr (Type == 6 || Type == 7) {
        constexpr int header = Type == 6 ? 2 : 4;
        const int high = (b[header + j / 8] >> (j % 8)) & 1;
        const int low = (b[header + 4 + j % 16] >> (4 * (j / 16))) & 15;
        const int q = (high * 16 + low) - (Type == 6 ? 16 : 0);
        value = half_at(b, 0) * q;
        if constexpr (Type == 7) value += half_at(b, 2);
    } else if constexpr (Type == 11) {
        const int g = j / 16;
        const int scale_low = (b[96 + g % 8] >> (4 * (g / 8))) & 15;
        const int scale_high = (b[104 + g % 4] >> (2 * (g / 4))) & 3;
        const int scale = scale_low + 16 * scale_high - 32;
        const int low = (b[32 + (j / 128) * 32 + j % 32] >> (2 * ((j / 32) % 4))) & 3;
        const int is_positive = (b[j % 32] >> (j / 32)) & 1;
        value = half_at(b, 108) * scale * (low - (is_positive ? 0 : 4));
    } else if constexpr (Type == 12 || Type == 13) {
        const uint8_t* scales = b + 4;
        const int g = j / 32;
        const int d = g < 4 ? scales[g] & 63 : (scales[g + 4] & 15) | ((scales[g - 4] >> 6) << 4);
        const int m = g < 4 ? scales[g + 4] & 63 : (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4);
        constexpr int data_offset = Type == 12 ? 16 : 48;
        int q = (b[data_offset + (g / 2) * 32 + j % 32] >> (4 * (g % 2))) & 15;
        if constexpr (Type == 13) q |= ((b[16 + j % 32] >> g) & 1) << 4;
        value = __fsub_rn((half_at(b, 0) * d) * q, half_at(b, 2) * m);
    } else {
        static_assert(Type == 14);
        const int section = j / 128;
        const int quarter = (j / 32) % 4;
        const int lane = j % 32;
        const int low = (b[section * 64 + (quarter % 2) * 32 + lane] >> (4 * (quarter / 2))) & 15;
        const int high = (b[128 + section * 32 + lane] >> (2 * quarter)) & 3;
        value = half_at(b, 208) * int8_t(b[192 + j / 16]) * (low + 16 * high - 32);
    }
    return value;
}

template<int Type>
__global__ void unpack(const uint8_t* weight, half* dense, size_t values) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < values) dense[i] = __float2half_rn(value_at<Type>(weight, i));
}

template<int Type>
__global__ void project(const uint8_t* packed, const half* input, float* output, int k) {
    const size_t first = size_t(blockIdx.x) * k;
    const int t = threadIdx.x;
    float total = 0.f;
    for (int i = t; i < k; i += blockDim.x) {
        total = fmaf(value_at<Type>(packed, first + i), __half2float(input[i]), total);
    }
    for (int delta = 16; delta; delta /= 2)
        total += __shfl_xor_sync(0xffffffff, total, delta);
    __shared__ float warps[4];
    if (t % 32 == 0) warps[t / 32] = total;
    __syncthreads();
    if (t == 0) output[blockIdx.x] = warps[0] + warps[1] + warps[2] + warps[3];
}

template<int Type>
__global__ void project_f32(const uint8_t* packed, const float* input, float* output, int k) {
    const size_t first = size_t(blockIdx.x) * k;
    const int t = threadIdx.x;
    float total = 0.f;
    for (int i = t; i < k; i += blockDim.x)
        total = fmaf(value_at<Type>(packed, first + i), input[i], total);
    for (int delta = 16; delta; delta /= 2)
        total += __shfl_xor_sync(0xffffffff, total, delta);
    __shared__ float warps[4];
    if (t % 32 == 0) warps[t / 32] = total;
    __syncthreads();
    if (t == 0) output[blockIdx.x] = warps[0] + warps[1] + warps[2] + warps[3];
}



// Q2_K has eight 32-value sections per block. Each warp owns one section so
// scale/min decoding is shared across the row reduction instead of repeated by
// every scalar lane in the generic path.
__global__ void project_q2k_warp_blocks(const uint8_t* packed, const half* input,
                                        float* output, int k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int blocks = k / 256;
    const size_t row_bytes = size_t(blocks) * 84;
    float subtotal = 0.0f;
    for (int block = warp; block < blocks; block += warps) {
        const uint8_t* b = packed + size_t(blockIdx.x) * row_bytes + size_t(block) * 84;
        const float d = half_at(b, 80);
        const float dmin = half_at(b, 82);
        for (int segment = 0; segment < 8; ++segment) {
            const int j = segment * 32 + lane;
            const int n = j / 128;
            const int l = j % 128;
            const int qlane = l % 32;
            const int section = l / 32;
            const int scale = 8 * n + qlane / 16 + 2 * section;
            const int q = (b[16 + 32 * n + qlane] >> (2 * section)) & 3;
            const float weight = d * float(b[scale] & 0x0f) * float(q)
                - dmin * float(b[scale] >> 4);
            float part = weight * __half2float(input[block * 256 + j]);
            for (int delta = 16; delta; delta >>= 1)
                part += __shfl_down_sync(0xffffffff, part, delta);
            if (lane == 0) subtotal += part;
        }
    }
    __shared__ float warp_sums[8];
    if (lane == 0) warp_sums[warp] = subtotal;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < warps; ++i) total += warp_sums[i];
        output[blockIdx.x] = total;
    }
}

// MXFP4 is the dominant routed-expert weight. Decode one 32-value block per
// lane and share the E8M0 scale across the warp instead of calling value_at for
// every scalar thread in the generic GEMV.
__global__ void project_mxfp4_warp_blocks(const uint8_t* packed, const half* input,
                                          float* output, int k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int blocks = k / 32;
    const size_t row_bytes = size_t(blocks) * 17;
    float subtotal = 0.0f;
    for (int block = warp; block < blocks; block += warps) {
        const uint8_t* b = packed + size_t(blockIdx.x) * row_bytes + size_t(block) * 17;
        const float scale = e8m0_at(b[0]);
        const int code = b[1 + (lane < 16 ? lane : lane - 16)] >> (lane < 16 ? 0 : 4);
        subtotal = fmaf(scale * mxfp4_value(code), __half2float(input[block * 32 + lane]), subtotal);
    }
    for (int delta = 16; delta; delta >>= 1)
        subtotal += __shfl_down_sync(0xffffffffu, subtotal, delta);
    __shared__ float warp_sums[4];
    if (lane == 0) warp_sums[warp] = subtotal;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < warps; ++i) total += warp_sums[i];
        output[blockIdx.x] = total;
    }
}

template<int Type>
int dequant(cudaStream_t stream, const uint8_t* packed, uint16_t* dense, size_t values) {
    if (!stream || !packed || !dense || values == 0 || values % Layout<Type>::values ||
        values > size_t(0x7fffffff) * 256)
        return cudaErrorInvalidValue;
    unpack<Type><<<(values + 255) / 256, 256, 0, stream>>>(
        packed, reinterpret_cast<half*>(dense), values);
    return cudaPeekAtLastError();
}

template<int Type>
int dot(cudaStream_t stream, const uint8_t* packed, const uint16_t* input, float* output, int k, int n) {
    if (!stream || !packed || !input || !output || k < Layout<Type>::values || k % Layout<Type>::values || n < 1)
        return cudaErrorInvalidValue;
    project<Type><<<n, 128, 0, stream>>>(packed, reinterpret_cast<const half*>(input), output, k);
    return cudaPeekAtLastError();
}
}

#define GGUF_TYPES(op, ...) \
    case 6: return op<6>(__VA_ARGS__); case 7: return op<7>(__VA_ARGS__); \
    case 8: return op<8>(__VA_ARGS__); case 11: return op<11>(__VA_ARGS__); \
    case 12: return op<12>(__VA_ARGS__); case 13: return op<13>(__VA_ARGS__); \
    case 14: return op<14>(__VA_ARGS__); \
    default: return cudaErrorNotSupported

#define GGUF_PROJECTION_TYPES(op, ...) \
    case 6: return op<6>(__VA_ARGS__); case 7: return op<7>(__VA_ARGS__); \
    case 10: return op<10>(__VA_ARGS__); \
    case 8: return op<8>(__VA_ARGS__); case 11: return op<11>(__VA_ARGS__); \
    case 12: return op<12>(__VA_ARGS__); case 13: return op<13>(__VA_ARGS__); \
    case 14: return op<14>(__VA_ARGS__); case 39: return op<39>(__VA_ARGS__); \
    default: return cudaErrorNotSupported

extern "C" int ampweave_gguf_dequant(cudaStream_t stream, const uint8_t* packed,
    uint16_t* dense, size_t values, int type) {
    switch (type) { GGUF_PROJECTION_TYPES(dequant, stream, packed, dense, values); }
}

extern "C" int ampweave_gguf_emulate_q8_1(cudaStream_t stream, const half* in, half* out,
    size_t count) {
    if (!stream || !in || !out || !count || count % 32) return cudaErrorInvalidValue;
    emulate_q8_1<<<(count + 255) / 256, 256, 0, stream>>>(in, out, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_gguf_dot(cudaStream_t stream, const uint8_t* packed,
    const uint16_t* input, float* output, int k, int n, int type) {
    if (type == 10) {
        if (!stream || !packed || !input || !output || k < 256 || k % 256 || n < 1)
            return cudaErrorInvalidValue;
        project_q2k_warp_blocks<<<n, 256, 0, stream>>>(
            packed, reinterpret_cast<const half*>(input), output, k);
        return cudaPeekAtLastError();
    }
    if (type == 39) {
        if (!stream || !packed || !input || !output || k < 32 || k % 32 || n < 1)
            return cudaErrorInvalidValue;
        project_mxfp4_warp_blocks<<<n, 128, 0, stream>>>(
            packed, reinterpret_cast<const half*>(input), output, k);
        return cudaPeekAtLastError();
    }
    switch (type) { GGUF_PROJECTION_TYPES(dot, stream, packed, input, output, k, n); }
}

// Exact Q8_0 multi-projection GEMV. Each projection keeps the same warp
// reduction and accumulation order as ampweave_gguf_dot; the shared launch
// removes duplicate activation conversion and kernel-launch overhead without
// changing numerical results.
__global__ void project_q8_many(const uint8_t* w0, const uint8_t* w1,
                                const uint8_t* w2, float* o0, float* o1,
                                float* o2, const half* input, int k,
                                int n0, int n1, int n2) {
    const int row = blockIdx.x;
    const int which = blockIdx.y;
    const int n = which == 0 ? n0 : (which == 1 ? n1 : n2);
    if (row >= n) return;
    const uint8_t* packed = which == 0 ? w0 : (which == 1 ? w1 : w2);
    float* output = which == 0 ? o0 : (which == 1 ? o1 : o2);
    const size_t first = size_t(row) * k;
    const int lane = threadIdx.x;
    float total = 0.f;
    for (int i = lane; i < k; i += blockDim.x)
        total = fmaf(value_at<8>(packed, first + i), __half2float(input[i]), total);
    for (int delta = 16; delta; delta /= 2)
        total += __shfl_xor_sync(0xffffffff, total, delta);
    __shared__ float warps[4];
    if (lane % 32 == 0) warps[lane / 32] = total;
    __syncthreads();
    if (lane == 0) output[row] = warps[0] + warps[1] + warps[2] + warps[3];
}

extern "C" int ampweave_gguf_q8_project_many(cudaStream_t stream,
    const uint8_t* w0, const uint8_t* w1, const uint8_t* w2,
    float* o0, float* o1, float* o2, const void* input, int k,
    int n0, int n1, int n2) {
    if (!stream || !w0 || !w1 || !w2 || !o0 || !o1 || !o2 || !input ||
        k < 32 || k % 32 || n0 < 1 || n1 < 1 || n2 < 1)
        return cudaErrorInvalidValue;
    const int rows = max(n0, max(n1, n2));
    project_q8_many<<<dim3(rows, 3), 128, 0, stream>>>(
        w0, w1, w2, o0, o1, o2, reinterpret_cast<const half*>(input), k, n0, n1, n2);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_gguf_dot_f32(cudaStream_t stream, const uint8_t* packed,
    const float* input, float* output, int k, int n, int type) {
    if (!stream || !packed || !input || !output || k < 32 || n < 1) return cudaErrorInvalidValue;
    switch (type) {
        case 6: return project_f32<6><<<n, 128, 0, stream>>>(packed, input, output, k), cudaPeekAtLastError();
        case 7: return project_f32<7><<<n, 128, 0, stream>>>(packed, input, output, k), cudaPeekAtLastError();
        case 8: return project_f32<8><<<n, 128, 0, stream>>>(packed, input, output, k), cudaPeekAtLastError();
        case 10: return project_f32<10><<<n, 128, 0, stream>>>(packed, input, output, k), cudaPeekAtLastError();
        case 11: return project_f32<11><<<n, 128, 0, stream>>>(packed, input, output, k), cudaPeekAtLastError();
        case 12: return project_f32<12><<<n, 128, 0, stream>>>(packed, input, output, k), cudaPeekAtLastError();
        case 13: return project_f32<13><<<n, 128, 0, stream>>>(packed, input, output, k), cudaPeekAtLastError();
        case 14: return project_f32<14><<<n, 128, 0, stream>>>(packed, input, output, k), cudaPeekAtLastError();
        case 39: return project_f32<39><<<n, 128, 0, stream>>>(packed, input, output, k), cudaPeekAtLastError();
        default: return cudaErrorNotSupported;
    }
}



namespace {
// For decode, put the eight int32 words of every Q8 group in separate
// planes. Adjacent lanes now read adjacent words; the total size is unchanged.
__global__ void q8_planes(const uint8_t* src, uint8_t* dst, int groups, int n) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n * groups) return;
    const int row = g / groups, col = g % groups;
    const uint16_t* p = reinterpret_cast<const uint16_t*>(src + size_t(g) * 34);
    auto scales = reinterpret_cast<uint16_t*>(dst + size_t(n) * groups * 32);
    scales[g] = p[0];
    auto words = reinterpret_cast<uint32_t*>(dst) + row * 8 * groups + col;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        words[j * groups] = uint32_t(p[1 + j*2]) | (uint32_t(p[2 + j*2]) << 16);
}

__global__ void q8_fast_quantize(const float* x, int8_t* q, float* scales, int groups) {
    const int lane = threadIdx.x & 31;
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (group >= groups) return;
    const float value = x[group * 32 + lane];
    float peak = fabsf(value);
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float inv = peak ? 127.f / peak : 0.f;
    if (!lane) scales[group] = inv ? 1.f / inv : 0.f;
    q[((lane >> 2) * groups + group)*4 + (lane & 3)] = int8_t(roundf(value * inv));
}

template<int Groups>
__global__ void q8_fast_gemv(const uint8_t* weights, const int* x, const float* scales,
                             float* out, int groups, int n) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const int stride = Groups ? Groups : groups;
    const int* codes = reinterpret_cast<const int*>(weights) + size_t(row) * stride * 8;
    const half* ws = reinterpret_cast<const half*>(weights + size_t(n) * stride * 32) + row * stride;
    float sum = 0.f;
    #pragma unroll 3
    for (int g = lane; g < stride; g += 32) {
        int dot = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = __dp4a(codes[i*stride+g], x[i*stride+g], dot);
        sum = fmaf(float(dot), scales[g] * __half2float(ws[g]), sum);
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) out[row] = sum;
}
}

extern "C" int ampweave_gguf_q8_planes(cudaStream_t stream, const uint8_t* src, uint8_t* dst,
    int k, int n) {
    if (!stream || !src || !dst || k < 32 || k % 32 || n < 1 || int64_t(k / 32) * n > INT_MAX)
        return cudaErrorInvalidValue;
    q8_planes<<<(size_t(n) * (k / 32) + 255) / 256, 256, 0, stream>>>(src, dst, k / 32, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_gguf_q8_fast_gemv(cudaStream_t stream, const uint8_t* packed,
    const float* input, float* output, uint8_t* scratch, size_t scratch_bytes, int k, int n) {
    if (!stream || !packed || !input || !output || !scratch || k < 32 || k % 32 || n < 1)
        return cudaErrorInvalidValue;
    const int groups = k / 32;
    if (scratch_bytes < size_t(k) + groups * sizeof(float)) return cudaErrorInvalidValue;
    auto* scales = reinterpret_cast<float*>(scratch + k);
    q8_fast_quantize<<<(groups + 3) / 4, 128, 0, stream>>>(input, reinterpret_cast<int8_t*>(scratch), scales, groups);
    if (cudaPeekAtLastError() != cudaSuccess) return cudaGetLastError();
    const int* x = reinterpret_cast<const int*>(scratch);
    if (groups == 96)
        q8_fast_gemv<96><<<(n + 3) / 4, 128, 0, stream>>>(packed, x, scales, output, groups, n);
    else
        q8_fast_gemv<0><<<(n + 3) / 4, 128, 0, stream>>>(packed, x, scales, output, groups, n);
    return cudaPeekAtLastError();
}

namespace {
using Bf = __nv_bfloat16;
using namespace nvcuda;
constexpr int MmaRows = 16, MmaCols = 64, MmaK = 32, Threads = 128;

struct Q8Block { float scale; int8_t q[32]; };

__device__ uint32_t pair_words(const uint8_t* p) {
    const auto* terms = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(terms[0]) | (uint32_t(terms[1]) << 16);
}

template<int Type>
__device__ float dot4(const uint8_t* packed, int j, int x) {
    const uint8_t* b = packed + (j / Layout<Type>::values) * Layout<Type>::bytes;
    j %= Layout<Type>::values;
    if constexpr (Type == 8) {
        return half_at(b, 0) * __dp4a(int(pair_words(b + 2 + j)), x, 0);
    } else if constexpr (Type == 6 || Type == 7) {
        constexpr int header = Type == 6 ? 2 : 4;
        const int hi = (b[header + j / 8] >> (j % 8)) & 15;
        const uint32_t higher = ((hi & 1) << 4) | ((hi & 2) << 11) | ((hi & 4) << 18) | ((hi & 8) << 25);
        uint32_t q = ((pair_words(b + header + 4 + j % 16) >> (4 * (j / 16))) & 0x0f0f0f0f) | higher;
        if constexpr (Type == 6) q = __vsub4(q, 0x10101010);
        float y = half_at(b, 0) * __dp4a(int(q), x, 0);
        if constexpr (Type == 7) y += half_at(b, 2) * __dp4a(0x01010101, x, 0);
        return y;
    } else if constexpr (Type == 11) {
        const int g = j / 16;
        const int a = ((b[96 + g % 8] >> (4 * (g / 8))) & 15)
            + 16 * ((b[104 + g % 4] >> (2 * (g / 4))) & 3) - 32;
        const uint32_t lo = (pair_words(b + 32 + (j / 128) * 32 + j % 32) >> (2 * ((j / 32) % 4))) & 0x03030303;
        const uint32_t hi = (pair_words(b + j % 32) >> (j / 32)) & 0x01010101;
        const uint32_t q = __vsub4(lo, 0x04040404 ^ (hi << 2));
        return (half_at(b, 108) * a) * __dp4a(int(q), x, 0);
    } else if constexpr (Type == 12 || Type == 13) {
        const auto* s = b + 4;
        const int g = j / 32;
        const int d = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        const int m = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        constexpr int data = Type == 12 ? 16 : 48;
        uint32_t q = (pair_words(b + data + (g / 2) * 32 + j % 32) >> (4 * (g % 2))) & 0x0f0f0f0f;
        if constexpr (Type == 13) q |= ((pair_words(b + 16 + j % 32) >> g) & 0x01010101) << 4;
        return (half_at(b, 0) * d) * __dp4a(int(q), x, 0)
            - (half_at(b, 2) * m) * __dp4a(0x01010101, x, 0);
    } else {
        static_assert(Type == 14);
        const int section = j / 128, quadrant = (j / 32) % 4, lane = j % 32;
        const uint32_t lo = (pair_words(b + section * 64 + (quadrant % 2) * 32 + lane)
            >> (4 * (quadrant / 2))) & 0x0f0f0f0f;
        const uint32_t hi = ((pair_words(b + 128 + section * 32 + lane)
            >> (2 * quadrant)) & 0x03030303) << 4;
        const uint32_t q = __vsub4(lo | hi, 0x20202020);
        return (half_at(b, 208) * int8_t(b[192 + j / 16])) * __dp4a(int(q), x, 0);
    }
}

template<class T, bool ReduceToHalf = false, bool Reference = false, bool GroupMajor = false>
__global__ void quantize_rows(const T* input, Q8Block* output, int rows, int k) {
    const int lane = threadIdx.x % 32;
    const int g = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    const int groups = k / 32;
    if (g >= rows * groups) return;
    const T value = input[size_t(g) * 32 + lane];
    float x;
    if constexpr (std::is_same_v<T, Bf>) {
        x = __bfloat162float(value);
        if constexpr (ReduceToHalf) x = __half2float(__float2half_rn(x));
    } else {
        x = __half2float(value);
    }
    float max_abs = fabsf(x);
    for (int d = 16; d; d /= 2) max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffff, max_abs, d));
    Q8Block& block = output[GroupMajor ? (g % groups) * rows + g / groups : g];
    if constexpr (Reference) {
        const float inv = max_abs > 0.f ? 127.f / max_abs : 0.f;
        block.q[lane] = int8_t(roundf(x * inv));
        if (!lane) block.scale = inv ? 1.f / inv : 0.f;
    } else {
        // Round the ratio once so an approximate reciprocal cannot bias exact ties.
        const float shrink = max_abs > 0x1p120f ? 0x1p-7f : 1.f;
        block.q[lane] = max_abs > 0.f
            ? int8_t(__float2int_rn(__fdiv_rn((x * shrink) * 127.f, max_abs * shrink)))
            : int8_t(0);
        if (!lane) block.scale = max_abs / 127.f;
    }
}

__global__ void repack_q8_tensor(const uint8_t* src, uint8_t* dst, int n, int groups) {
    const int word = threadIdx.x % 8;
    const size_t i = size_t(blockIdx.x) * (Threads / 8) + threadIdx.x / 8;
    if (i >= size_t(n) * groups) return;
    const size_t dest = (i % groups) * n + i / groups;
    const uint8_t* block = src + i * 34;
    reinterpret_cast<uint32_t*>(dst)[dest * 8 + word] = pair_words(block + 2 + word * 4);
    if (!word) {
        auto* scales = reinterpret_cast<uint16_t*>(dst + size_t(n) * groups * 32);
        scales[dest] = *reinterpret_cast<const uint16_t*>(block);
    }
}

template<int RowTiles, int ColTiles, bool GroupMajor>
__global__ void project_q8_tensor(const uint8_t* w, const Q8Block* x, half* out,
        int rows, int n, int groups) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row0 = int(blockIdx.y) * 16 * RowTiles + lane / 4;
    const int col0 = (int(blockIdx.x) * (Threads / 32) + warp) * 8 * ColTiles;
    if (col0 >= n) return;
    const int j = 4 * (lane % 4);
    const int first = 8 * (lane % 4);
    float sums[RowTiles][ColTiles][4] = {};
    const auto data = [](const Q8Block* t, int at) {
        return t ? *reinterpret_cast<const uint32_t*>(t->q + at) : 0u;
    };
    const auto* scales = reinterpret_cast<const half*>(w + size_t(n) * groups * 32);
    for (int i = 0; i < groups; ++i) {
        uint32_t a[RowTiles][4];
        float dx[RowTiles][2];
        #pragma unroll
        for (int r = 0; r < RowTiles; ++r) {
            const int row = row0 + 16 * r;
            const size_t base = GroupMajor ? size_t(i) * rows + row : size_t(row) * groups + i;
            const Q8Block* t0 = row < rows ? x + base : nullptr;
            const Q8Block* t1 = row + 8 < rows
                ? x + base + (GroupMajor ? 8 : 8 * groups) : nullptr;
            a[r][0] = data(t0, j);
            a[r][1] = data(t1, j);
            a[r][2] = data(t0, j + 16);
            a[r][3] = data(t1, j + 16);
            dx[r][0] = t0 ? t0->scale : 0.f;
            dx[r][1] = t1 ? t1->scale : 0.f;
        }
        #pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
            const int wc = col0 + 8 * c + lane / 4;
            uint32_t b0 = 0, b1 = 0;
            float ws = 0.f;
            if (wc < n) {
                if constexpr (GroupMajor) {
                    const size_t index = size_t(i) * n + wc;
                    const uint32_t* q = reinterpret_cast<const uint32_t*>(w) + index * 8 + j / 4;
                    b0 = q[0];
                    b1 = q[4];
                    ws = __half2float(scales[index]);
                } else {
                    const uint8_t* q = w + (size_t(wc) * groups + i) * 34;
                    b0 = pair_words(q + 2 + j);
                    b1 = pair_words(q + 18 + j);
                    ws = half_at(q, 0);
                }
            }
            const float s0 = __shfl_sync(0xffffffff, ws, first);
            const float s1 = __shfl_sync(0xffffffff, ws, first + 4);
            #pragma unroll
            for (int r = 0; r < RowTiles; ++r) {
                int v0, v1, v2, v3;
                // Each MMA uses the same independent scale pair for its 32-value block.
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
                    : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                    : "r"(a[r][0]), "r"(a[r][1]), "r"(a[r][2]), "r"(a[r][3]),
                      "r"(b0), "r"(b1), "r"(0));
                auto& y = sums[r][c];
                y[0] = fmaf(s0 * dx[r][0], float(v0), y[0]);
                y[1] = fmaf(s1 * dx[r][0], float(v1), y[1]);
                y[2] = fmaf(s0 * dx[r][1], float(v2), y[2]);
                y[3] = fmaf(s1 * dx[r][1], float(v3), y[3]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RowTiles; ++r) {
        const int row = row0 + 16 * r;
        #pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
            const int col = col0 + 8 * c + 2 * (lane % 4);
            const auto& y = sums[r][c];
            if (row < rows && col < n) out[size_t(row) * n + col] = __float2half_rn(y[0]);
            if (row < rows && col + 1 < n) out[size_t(row) * n + col + 1] = __float2half_rn(y[1]);
            if (row + 8 < rows && col < n) out[size_t(row + 8) * n + col] = __float2half_rn(y[2]);
            if (row + 8 < rows && col + 1 < n) out[size_t(row + 8) * n + col + 1] = __float2half_rn(y[3]);
        }
    }
}

template<int R, int C, bool GroupMajor = false>
void launch_q8_tensor(cudaStream_t stream, const uint8_t* w, const Q8Block* x,
        half* y, int rows, int n, int groups) {
    constexpr int cols = Threads / 32 * 8 * C;
    constexpr int stripe = 16 * R;
    project_q8_tensor<R, C, GroupMajor><<<dim3((n + cols - 1) / cols, (rows + stripe - 1) / stripe),
        Threads, 0, stream>>>(w, x, y, rows, n, groups);
}

template<int Type>
__device__ float block_dot4(const uint8_t* weight, const Q8Block* x, int j) {
    const Q8Block& a = x[j / 32];
    return a.scale * dot4<Type>(weight, j, int(pair_words(reinterpret_cast<const uint8_t*>(a.q) + j % 32)));
}

template<int Type>
__global__ void vocab_gather(const uint8_t* w, const int* ids, Bf* out, int k, int n) {
    const int row = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) return;
    const int id = ids[row];
    const float value = id < 0 || id >= n ? 0.f : value_at<Type>(w, size_t(id) * k + j);
    out[size_t(row) * k + j] = __float2bfloat16_rn(value);
}

template<int Type>
int gather_packed(cudaStream_t stream, const uint8_t* w, const int* ids, void* out, int rows, int k, int n) {
    if (k < Layout<Type>::values || k % Layout<Type>::values) return cudaErrorInvalidValue;
    vocab_gather<Type><<<dim3((k + Threads - 1) / Threads, rows), Threads, 0, stream>>>(
        w, ids, static_cast<Bf*>(out), k, n);
    return cudaPeekAtLastError();
}

template<bool F32>
__global__ void q8_gather_exact(const uint8_t* w, const int* ids, void* out, int k, int n) {
    const int row = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) return;
    const int id = ids[row];
    float x = 0.f;
    if (id >= 0 && id < n) {
        const size_t i = size_t(id) * k + j;
        const uint8_t* b = w + i / 32 * 34;
        x = half_at(b, 0) * int8_t(b[2 + i % 32]);
    }
    const size_t i = size_t(row) * k + j;
    if constexpr (F32) static_cast<float*>(out)[i] = x;
    else static_cast<half*>(out)[i] = __float2half_rn(x);
}

template<int Type, int Rows>
__global__ void vocab_score(const uint8_t* w, const Bf* x, float* out, int k, int n, int rows) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    if (col >= n) return;
    float sums[Rows] = {};
    for (int j = lane; j < k; j += 32) {
        const float v = value_at<Type>(w, size_t(col) * k + j);
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            if (r < rows) sums[r] = fmaf(v, __bfloat162float(x[size_t(r) * k + j]), sums[r]);
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (r >= rows) break;
        for (int d = 16; d; d /= 2) sums[r] += __shfl_down_sync(0xffffffff, sums[r], d);
        if (!lane) out[size_t(r) * n + col] = sums[r];
    }
}

template<int Type>
int score_packed(cudaStream_t stream, const uint8_t* w, const void* x, float* y, int rows, int k, int n) {
    if (k < Layout<Type>::values || k % Layout<Type>::values) return cudaErrorInvalidValue;
    const int grid = (n + Threads / 32 - 1) / (Threads / 32);
    const auto* input = static_cast<const Bf*>(x);
    if (rows == 1) vocab_score<Type, 1><<<grid, Threads, 0, stream>>>(w, input, y, k, n, rows);
    else if (rows == 2) vocab_score<Type, 2><<<grid, Threads, 0, stream>>>(w, input, y, k, n, rows);
    else vocab_score<Type, 4><<<grid, Threads, 0, stream>>>(w, input, y, k, n, rows);
    return cudaPeekAtLastError();
}

template<int Type, int Rows>
__global__ void vocab_i8(const uint8_t* w, const Q8Block* x, float* out, int k, int n, int rows) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    if (col >= n) return;
    const auto* weight = w + size_t(col) * (k / Layout<Type>::values) * Layout<Type>::bytes;
    float sums[Rows] = {};
    for (int j = 4 * lane; j < k; j += 128) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            if (r < rows) sums[r] += block_dot4<Type>(weight, x + size_t(r) * (k / 32), j);
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (r >= rows) break;
        for (int d = 16; d; d /= 2) sums[r] += __shfl_down_sync(0xffffffff, sums[r], d);
        if (!lane) out[size_t(r) * n + col] = sums[r];
    }
}

template<int Type>
int score_i8(cudaStream_t stream, const uint8_t* w, const Q8Block* x, float* y, int rows, int k, int n) {
    if (k < Layout<Type>::values || k % Layout<Type>::values) return cudaErrorInvalidValue;
    const int grid = (n + Threads / 32 - 1) / (Threads / 32);
    if (rows == 1) vocab_i8<Type, 1><<<grid, Threads, 0, stream>>>(w, x, y, k, n, rows);
    else if (rows == 2) vocab_i8<Type, 2><<<grid, Threads, 0, stream>>>(w, x, y, k, n, rows);
    else vocab_i8<Type, 4><<<grid, Threads, 0, stream>>>(w, x, y, k, n, rows);
    return cudaPeekAtLastError();
}

struct ExpertGroup { int expert, first, count; };

struct DecodeScratch {
    half* mid;
    Q8Block* quantized;
    float* down;
    size_t bytes;
};

DecodeScratch decode_layout(void* workspace, int rows, int h, int i, int top) {
    size_t offset = 0;
    auto take = [&](size_t bytes) {
        uint8_t* p = workspace ? static_cast<uint8_t*>(workspace) + offset : nullptr;
        offset += (bytes + 255) & ~size_t(255);
        return p;
    };
    const size_t pairs = rows * top;
    auto* mid = reinterpret_cast<half*>(take(pairs * i * sizeof(half)));
    auto* quantized = reinterpret_cast<Q8Block*>(
        take(max(size_t(rows) * h, pairs * i) / 32 * sizeof(Q8Block)));
    auto* down = reinterpret_cast<float*>(take(pairs * h * sizeof(float)));
    return {mid, quantized, down, offset};
}

__device__ float sum_warp(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

__device__ half activate(float a, float b, float gc, float uc) {
    return __float2half_rn(gc * tanhf(a / gc) / (1.f + expf(-a)) * uc * tanhf(b / uc));
}

template<int Type, bool Quantized>
__global__ void decode_gate(const uint8_t* bank, const Bf* input, const int* ids,
        DecodeScratch s, int h, int i, int e, int top, float gc, float uc) {
    const int pair = blockIdx.y, lane = threadIdx.x % 32;
    const int col = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    if (col >= i) return;
    const int expert = ids[pair], row = pair / top;
    if (expert < 0 || expert >= e) {
        if (!lane) s.mid[size_t(pair) * i + col] = __float2half_rn(0);
        return;
    }
    const size_t stride = size_t(h / Layout<Type>::values) * Layout<Type>::bytes;
    const auto* gate = bank + (size_t(expert) * 2 * i + col) * stride;
    const auto* up = gate + size_t(i) * stride;
    float a = 0, b = 0;
    if constexpr (Quantized) {
        const Q8Block* q = s.quantized + size_t(row) * (h / 32);
        for (int j = lane * 4; j < h; j += 128) {
            const Q8Block& block = q[j / 32];
            const int x = int(pair_words(reinterpret_cast<const uint8_t*>(block.q) + j % 32));
            a += block.scale * dot4<Type>(gate, j, x);
            b += block.scale * dot4<Type>(up, j, x);
        }
    } else {
        const Bf* x = input + size_t(row) * h;
        for (int j = lane; j < h; j += 32) {
            const float v = __half2float(__float2half_rn(__bfloat162float(x[j])));
            a = fmaf(value_at<Type>(gate, j), v, a);
            b = fmaf(value_at<Type>(up, j), v, b);
        }
    }
    a = sum_warp(a);
    b = sum_warp(b);
    if (!lane) s.mid[size_t(pair) * i + col] = activate(a, b, gc, uc);
}

template<int Type, bool Quantized>
__global__ void decode_down(const uint8_t* bank, const int* ids, DecodeScratch s, int h, int i, int e) {
    const int pair = blockIdx.y, lane = threadIdx.x % 32;
    const int col = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    if (col >= h) return;
    const int expert = ids[pair];
    if (expert < 0 || expert >= e) return;
    const size_t stride = size_t(i / Layout<Type>::values) * Layout<Type>::bytes;
    const auto* w = bank + (size_t(expert) * h + col) * stride;
    float sum = 0;
    if constexpr (Quantized) {
        const Q8Block* q = s.quantized + size_t(pair) * (i / 32);
        for (int j = lane * 4; j < i; j += 128) sum += block_dot4<Type>(w, q, j);
    } else {
        const half* x = s.mid + size_t(pair) * i;
        for (int j = lane; j < i; j += 32)
            sum = fmaf(value_at<Type>(w, j), __half2float(x[j]), sum);
    }
    sum = sum_warp(sum);
    if (!lane) s.down[size_t(pair) * h + col] = sum;
}

__global__ void decode_merge(DecodeScratch s, const int* ids, const float* route,
        Bf* out, int e, int h, int top) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h) return;
    float sum = 0;
    for (int p = row * top; p < (row + 1) * top; ++p) {
        const int expert = ids[p];
        if (expert >= 0 && expert < e) sum = fmaf(s.down[size_t(p) * h + col], route[p], sum);
    }
    out[size_t(row) * h + col] = __float2bfloat16_rn(sum);
}

template<int Type>
int launch_decode_gate(cudaStream_t stream, const uint8_t* bank, const Bf* input, const int* ids,
        DecodeScratch s, int rows, int h, int i, int e, int top, float gc, float uc, bool quantized) {
    if (h % Layout<Type>::values) return cudaErrorInvalidValue;
    const dim3 grid((i + Threads / 32 - 1) / (Threads / 32), rows * top);
    if (quantized) decode_gate<Type, true><<<grid, Threads, 0, stream>>>(bank, input, ids, s, h, i, e, top, gc, uc);
    else decode_gate<Type, false><<<grid, Threads, 0, stream>>>(bank, input, ids, s, h, i, e, top, gc, uc);
    return cudaPeekAtLastError();
}

template<int Type>
int launch_decode_down(cudaStream_t stream, const uint8_t* bank, const int* ids, DecodeScratch s,
        int pairs, int h, int i, int e, bool quantized) {
    if (i % Layout<Type>::values) return cudaErrorInvalidValue;
    const dim3 grid((h + Threads / 32 - 1) / (Threads / 32), pairs);
    if (quantized) decode_down<Type, true><<<grid, Threads, 0, stream>>>(bank, ids, s, h, i, e);
    else decode_down<Type, false><<<grid, Threads, 0, stream>>>(bank, ids, s, h, i, e);
    return cudaPeekAtLastError();
}

int select_decode_gate(int type, cudaStream_t stream, const uint8_t* bank, const Bf* input,
        const int* ids, DecodeScratch s, int rows, int h, int i, int e, int top, float gc, float uc, bool quantized) {
    switch (type) { GGUF_TYPES(launch_decode_gate, stream, bank, input, ids, s, rows, h, i, e, top, gc, uc, quantized); }
}

int select_decode_down(int type, cudaStream_t stream, const uint8_t* bank, const int* ids,
        DecodeScratch s, int pairs, int h, int i, int e, bool quantized) {
    switch (type) { GGUF_TYPES(launch_decode_down, stream, bank, ids, s, pairs, h, i, e, quantized); }
}

int decode_experts(cudaStream_t stream, const uint8_t* gate, int gate_type, const uint8_t* down,
        int down_type, const Bf* input, const int* ids, const float* route, Bf* out,
        void* workspace, size_t bytes, int rows, int e, int h, int i, int top, float gc, float uc,
        bool quantized) {
    const auto s = decode_layout(workspace, rows, h, i, top);
    if (bytes < s.bytes) return cudaErrorInvalidValue;
    const int pairs = rows * top;
    if (quantized) {
        quantize_rows<Bf, true><<<(rows * (h / 32) + Threads / 32 - 1) / (Threads / 32), Threads, 0, stream>>>(
            input, s.quantized, rows, h);
    }
    int rc = select_decode_gate(gate_type, stream, gate, input, ids, s, rows, h, i, e, top, gc, uc, quantized);
    if (rc != cudaSuccess) return rc;
    if (quantized) {
        quantize_rows<<<(pairs * (i / 32) + Threads / 32 - 1) / (Threads / 32), Threads, 0, stream>>>(
            s.mid, s.quantized, pairs, i);
    }
    rc = select_decode_down(down_type, stream, down, ids, s, pairs, h, i, e, quantized);
    if (rc != cudaSuccess) return rc;
    decode_merge<<<dim3((h + Threads - 1) / Threads, rows), Threads, 0, stream>>>(s, ids, route, out, e, h, top);
    return cudaPeekAtLastError();
}

struct ExpertScratch {
    int *counts, *picks, *total, *destination;
    ExpertGroup* groups;
    half* input;
    float* output;
    int capacity;
    size_t bytes;
};

bool valid_experts(int rows, int e, int h, int i, int top) {
    return rows >= 1 && rows <= 4096 && e >= 1 && e <= 512
        && h >= 32 && h <= 16384 && h % 32 == 0
        && i >= 32 && i <= 8192 && i % 32 == 0
        && top >= 1 && top <= 16 && top <= e;
}

ExpertScratch experts_layout(void* workspace, int rows, int e, int h, int i, int top) {
    const int m = MmaRows;
    const int pairs = rows * top;
    const int groups = min(pairs, e + (pairs - 1) / m);
    size_t offset = 0;
    auto take = [&](size_t bytes) {
        uint8_t* p = workspace ? static_cast<uint8_t*>(workspace) + offset : nullptr;
        offset += (bytes + 255) & ~size_t(255);
        return p;
    };
    const size_t lanes = size_t(groups) * m;
    ExpertScratch s;
    s.counts = reinterpret_cast<int*>(take(size_t(e) * sizeof(int)));
    s.picks = reinterpret_cast<int*>(take(size_t(e) * rows * sizeof(int)));
    s.total = reinterpret_cast<int*>(take(sizeof(int)));
    s.destination = reinterpret_cast<int*>(take(size_t(pairs) * sizeof(int)));
    s.groups = reinterpret_cast<ExpertGroup*>(take(size_t(groups) * sizeof(ExpertGroup)));
    s.input = reinterpret_cast<half*>(take(lanes * max(h, i) * sizeof(half)));
    s.output = reinterpret_cast<float*>(take(lanes * max(h, 2 * i) * sizeof(float)));
    s.capacity = groups;
    s.bytes = offset;
    return s;
}

__global__ void expert_assign(ExpertScratch s, const int* ids, int rows, int e, int top) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= rows * top) return;
    s.destination[p] = -1;
    const int expert = ids[p];
    if (expert < 0 || expert >= e) return;
    const int index = atomicAdd(s.counts + expert, 1);
    if (index < rows) s.picks[size_t(expert) * rows + index] = p;
}

__global__ void expert_schedule(ExpertScratch s, int rows, int e, int m) {
    const int expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= e) return;
    const int count = min(s.counts[expert], rows);
    if (!count) return;
    const int n = (count + m - 1) / m;
    const int start = atomicAdd(s.total, n);
    for (int j = 0; j < n && start + j < s.capacity; ++j) {
        const int g = start + j;
        const int from = j * m, size = min(count - from, m);
        s.groups[g] = {expert, from, size};
        for (int r = 0; r < size; ++r) {
            const int pick = s.picks[size_t(expert) * rows + from + r];
            s.destination[pick] = g * m + r;
        }
    }
}

__global__ void expert_input(ExpertScratch s, const Bf* input, int rows, int top, int m, int h) {
    const int g = blockIdx.z, r = blockIdx.y;
    if (g >= *s.total) return;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h) return;
    const ExpertGroup group = s.groups[g];
    float value = 0;
    if (r < group.count) {
        const int pick = s.picks[size_t(group.expert) * rows + group.first + r];
        value = __bfloat162float(input[size_t(pick / top) * h + col]);
    }
    s.input[(size_t(g) * m + r) * h + col] = __float2half_rn(value);
}

// Lanes unpack four aligned weights that share a scale before writing the MMA tile.
template<int Type>
__device__ __forceinline__ void unpack_four(const uint8_t* packed, size_t first, half* dest) {
    half value[4];
    if constexpr (Type >= 11) {
        const auto* b = packed + (first / Layout<Type>::values) * Layout<Type>::bytes;
        const int j = first % Layout<Type>::values;
        uint32_t q;
        float scale, minimum = 0;
        if constexpr (Type == 11) {
            const int g = j / 16;
            const int d = ((b[96 + g % 8] >> (4 * (g / 8))) & 15)
                + 16 * ((b[104 + g % 4] >> (2 * (g / 4))) & 3) - 32;
            scale = half_at(b, 108) * d;
            const uint32_t lo = (pair_words(b + 32 + (j / 128) * 32 + j % 32) >> (2 * ((j / 32) % 4))) & 0x03030303;
            const uint32_t hi = (pair_words(b + j % 32) >> (j / 32)) & 0x01010101;
            q = __vsub4(lo, 0x04040404 ^ (hi << 2));
        } else if constexpr (Type == 12 || Type == 13) {
            const auto* s = b + 4;
            const int g = j / 32;
            const int d = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
            const int m = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
            constexpr int data = Type == 12 ? 16 : 48;
            const auto lo = *reinterpret_cast<const uint32_t*>(b + data + (g / 2) * 32 + j % 32);
            q = (lo >> (4 * (g % 2))) & 0x0f0f0f0f;
            if constexpr (Type == 13) {
                const auto hi = *reinterpret_cast<const uint32_t*>(b + 16 + j % 32);
                q |= ((hi >> g) & 0x01010101) << 4;
            }
            scale = half_at(b, 0) * d;
            minimum = half_at(b, 2) * m;
        } else {
            static_assert(Type == 14);
            const int section = j / 128, quadrant = (j / 32) % 4, lane = j % 32;
            const uint32_t lo = (pair_words(b + section * 64 + (quadrant % 2) * 32 + lane)
                >> (4 * (quadrant / 2))) & 0x0f0f0f0f;
            const uint32_t hi = ((pair_words(b + 128 + section * 32 + lane)
                >> (2 * quadrant)) & 0x03030303) << 4;
            q = __vsub4(lo | hi, 0x20202020);
            scale = half_at(b, 208) * int8_t(b[192 + j / 16]);
        }
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float x = scale * int8_t(q >> (8 * v));
            if constexpr (Type == 12 || Type == 13) x = __fsub_rn(x, minimum);
            value[v] = __float2half_rn(x);
        }
    } else {
        #pragma unroll
        for (int v = 0; v < 4; ++v) value[v] = __float2half_rn(value_at<Type>(packed, first + v));
    }
    *reinterpret_cast<uint2*>(dest) = make_uint2(
        uint32_t(__half_as_ushort(value[0])) | (uint32_t(__half_as_ushort(value[1])) << 16),
        uint32_t(__half_as_ushort(value[2])) | (uint32_t(__half_as_ushort(value[3])) << 16));
}

template<int Type>
__global__ __launch_bounds__(Threads) void expert_mma(
        const uint8_t* bank, ExpertScratch s, size_t stride, int k, int n) {
    const int g = blockIdx.y, warp = threadIdx.x / 32;
    if (g >= *s.total) return;
    const int first = blockIdx.x * MmaCols;
    const uint8_t* w = bank + s.groups[g].expert * stride;
    const half* x = s.input + size_t(g) * MmaRows * k;
    __shared__ __align__(32) half a[MmaRows * MmaK], b[MmaCols * MmaK];
    __shared__ __align__(32) float tile[MmaRows * MmaCols];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
    wmma::fill_fragment(cf, 0.f);
    for (int base = 0; base < k; base += MmaK) {
        for (int p = threadIdx.x; p < MmaRows * MmaK; p += Threads)
            a[p] = x[size_t(p / MmaK) * k + base + p % MmaK];
        for (int p = threadIdx.x * 4; p < MmaCols * MmaK; p += Threads * 4) {
            const int j = first + p / MmaK;
            if (j < n) unpack_four<Type>(w, size_t(j) * k + base + p % MmaK, b + p);
            else *reinterpret_cast<uint2*>(b + p) = make_uint2(0, 0);
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < MmaK; q += 16) {
            wmma::load_matrix_sync(af, a + q, MmaK);
            wmma::load_matrix_sync(bf, b + warp * 16 * MmaK + q, MmaK);
            wmma::mma_sync(cf, af, bf, cf);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(tile + warp * 16, cf, MmaCols, wmma::mem_row_major);
    __syncthreads();
    for (int p = threadIdx.x; p < MmaRows * MmaCols; p += Threads) {
        const int j = first + p % MmaCols;
        if (j < n) s.output[(size_t(g) * MmaRows + p / MmaCols) * n + j] = tile[p];
    }
}

__global__ void expert_activate(ExpertScratch s, int m, int size, float gc, float uc) {
    const int g = blockIdx.z;
    if (g >= *s.total) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= size) return;
    const size_t lane = size_t(g) * m + blockIdx.y;
    const float* x = s.output + lane * 2 * size;
    const float a = x[j], b = x[j + size];
    s.input[lane * size + j] = activate(a, b, gc, uc);
}

__global__ void expert_merge(ExpertScratch s, const float* route, Bf* out, int h, int top) {
    const int r = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= h) return;
    float sum = 0;
    for (int p = r * top; p < (r + 1) * top; ++p) {
        const int dst = s.destination[p];
        if (dst >= 0) sum = fmaf(s.output[size_t(dst) * h + j], route[p], sum);
    }
    out[size_t(r) * h + j] = __float2bfloat16_rn(sum);
}

template<int Type>
int project_bank(cudaStream_t stream, const uint8_t* bank, ExpertScratch s, int k, int n) {
    if (k % Layout<Type>::values) return cudaErrorInvalidValue;
    const size_t stride = size_t(k / Layout<Type>::values) * Layout<Type>::bytes * n;
    expert_mma<Type><<<dim3((n + MmaCols - 1) / MmaCols, s.capacity), Threads, 0, stream>>>(
        bank, s, stride, k, n);
    return cudaPeekAtLastError();
}

int project_selected(cudaStream_t stream, const uint8_t* bank, ExpertScratch s, int k, int n, int type) {
    switch (type) { GGUF_TYPES(project_bank, stream, bank, s, k, n); }
}
}

extern "C" int ampweave_gguf_gather(cudaStream_t stream, const uint8_t* w, const int* ids,
        void* out, int rows, int k, int n, int type) {
    if (!stream || !w || !ids || !out || rows < 1 || rows > 4096 || k < 1 || n < 1)
        return cudaErrorInvalidValue;
    switch (type) { GGUF_PROJECTION_TYPES(gather_packed, stream, w, ids, out, rows, k, n); }
}

extern "C" int ampweave_gguf_q8_gather_exact(cudaStream_t stream, const uint8_t* w, const int* ids,
        void* out, int rows, int k, int n, int fp32) {
    if (!stream || !w || !ids || !out || rows < 1 || rows > 4096 || k < 32 || k % 32 || n < 1)
        return cudaErrorInvalidValue;
    const dim3 grid((k + Threads - 1) / Threads, rows);
    if (fp32) q8_gather_exact<true><<<grid, Threads, 0, stream>>>(w, ids, out, k, n);
    else q8_gather_exact<false><<<grid, Threads, 0, stream>>>(w, ids, out, k, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_gguf_score(cudaStream_t stream, const uint8_t* w, const void* x,
        float* y, int rows, int k, int n, int type) {
    if (!stream || !w || !x || !y || rows < 1 || rows > 4 || k < 1 || n < 1)
        return cudaErrorInvalidValue;
    switch (type) { GGUF_PROJECTION_TYPES(score_packed, stream, w, x, y, rows, k, n); }
}

extern "C" size_t ampweave_gguf_score_workspace(int rows, int k) {
    if (rows < 1 || rows > 4 || k < 32 || k % 32) return 0;
    return size_t(rows) * (k / 32) * sizeof(Q8Block);
}

extern "C" int ampweave_gguf_score_int8(cudaStream_t stream, const uint8_t* w,
        const void* x, float* y, void* workspace, size_t bytes, int rows, int k, int n, int type) {
    const size_t need = ampweave_gguf_score_workspace(rows, k);
    if (!stream || !w || !x || !y || !workspace || !need || bytes < need || n < 1)
        return cudaErrorInvalidValue;
    auto* q8 = static_cast<Q8Block*>(workspace);
    quantize_rows<<<(rows * (k / 32) + Threads / 32 - 1) / (Threads / 32), Threads, 0, stream>>>(
        static_cast<const Bf*>(x), q8, rows, k);
    switch (type) { GGUF_TYPES(score_i8, stream, w, q8, y, rows, k, n); }
}

extern "C" int ampweave_gguf_project_q8_tensor(cudaStream_t stream, const uint8_t* w,
        const half* x, half* y, void* workspace, size_t bytes, int rows, int k, int n, int tile) {
    if (!stream || !w || !x || !y || !workspace || rows < 1 || rows > 4096 ||
        k < 32 || k % 32 || k > 131072 || n < 1 || n > 131072 || tile < 0 || tile > 4)
        return cudaErrorInvalidValue;
    const int groups = k / 32;
    if (bytes < size_t(rows) * groups * sizeof(Q8Block)) return cudaErrorInvalidValue;
    auto* q8 = static_cast<Q8Block*>(workspace);
    quantize_rows<half, false, true><<<(rows * groups + Threads / 32 - 1) / (Threads / 32),
        Threads, 0, stream>>>(x, q8, rows, k);
    auto rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    switch (tile) {
        case 0: launch_q8_tensor<1, 1>(stream, w, q8, y, rows, n, groups); break;
        case 1: launch_q8_tensor<1, 2>(stream, w, q8, y, rows, n, groups); break;
        case 2: launch_q8_tensor<2, 2>(stream, w, q8, y, rows, n, groups); break;
        case 3: launch_q8_tensor<1, 4>(stream, w, q8, y, rows, n, groups); break;
        case 4: launch_q8_tensor<2, 4>(stream, w, q8, y, rows, n, groups); break;
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_gguf_repack_q8_tensor(cudaStream_t stream, const uint8_t* w,
        uint8_t* dst, int k, int n) {
    if (!stream || !w || !dst || k < 32 || k % 32 || k > 131072 || n < 1 || n > 131072)
        return cudaErrorInvalidValue;
    const auto blocks = size_t(n) * (k / 32);
    repack_q8_tensor<<<(blocks + Threads / 8 - 1) / (Threads / 8), Threads, 0, stream>>>(
        w, dst, n, k / 32);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_gguf_project_q8_group_major(cudaStream_t stream, const uint8_t* w,
        const half* x, half* y, void* workspace, size_t bytes, int rows, int k, int n) {
    if (!stream || !w || !x || !y || !workspace || rows < 1 || rows > 4096 ||
        k < 32 || k % 32 || k > 131072 || n < 1 || n > 131072)
        return cudaErrorInvalidValue;
    const int groups = k / 32;
    if (bytes < size_t(rows) * groups * sizeof(Q8Block)) return cudaErrorInvalidValue;
    auto* q8 = static_cast<Q8Block*>(workspace);
    quantize_rows<half, false, true, true><<<(rows * groups + Threads / 32 - 1) / (Threads / 32),
        Threads, 0, stream>>>(x, q8, rows, k);
    auto rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    launch_q8_tensor<2, 4, true>(stream, w, q8, y, rows, n, groups);
    return cudaPeekAtLastError();
}

extern "C" size_t ampweave_gguf_expert_workspace(int rows, int e, int h, int i, int top) {
    if (!valid_experts(rows, e, h, i, top)) return 0;
    return rows <= 4 ? decode_layout(nullptr, rows, h, i, top).bytes
                     : experts_layout(nullptr, rows, e, h, i, top).bytes;
}

extern "C" int ampweave_gguf_experts(cudaStream_t stream,
        const uint8_t* gate_up, int gate_type, const uint8_t* down, int down_type,
        const void* input, const int* ids, const float* route, void* out, void* workspace,
        size_t bytes, int rows, int e, int h, int i, int top, float gc, float uc, int int8_decode) {
    if (!valid_experts(rows, e, h, i, top) || !stream || !gate_up || !down || !input
        || !ids || !route || !out || !workspace || !(gc > 0) || !(uc > 0)) return cudaErrorInvalidValue;
    if (rows <= 4)
        return decode_experts(stream, gate_up, gate_type, down, down_type, static_cast<const Bf*>(input),
            ids, route, static_cast<Bf*>(out), workspace, bytes, rows, e, h, i, top, gc, uc, int8_decode);
    const int m = MmaRows;
    const auto s = experts_layout(workspace, rows, e, h, i, top);
    if (bytes < s.bytes) return cudaErrorInvalidValue;
    auto err = cudaMemsetAsync(s.counts, 0, e * sizeof(int), stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(s.total, 0, sizeof(int), stream);
    if (err != cudaSuccess) return err;
    expert_assign<<<(rows * top + Threads - 1) / Threads, Threads, 0, stream>>>(s, ids, rows, e, top);
    expert_schedule<<<(e + Threads - 1) / Threads, Threads, 0, stream>>>(s, rows, e, m);
    expert_input<<<dim3((h + Threads - 1) / Threads, m, s.capacity), Threads, 0, stream>>>(
        s, static_cast<const Bf*>(input), rows, top, m, h);
    int rc = project_selected(stream, gate_up, s, h, 2 * i, gate_type);
    if (rc != cudaSuccess) return rc;
    expert_activate<<<dim3((i + Threads - 1) / Threads, m, s.capacity), Threads, 0, stream>>>(
        s, m, i, gc, uc);
    rc = project_selected(stream, down, s, i, h, down_type);
    if (rc != cudaSuccess) return rc;
    expert_merge<<<dim3((h + Threads - 1) / Threads, rows), Threads, 0, stream>>>(
        s, route, static_cast<Bf*>(out), h, top);
    return cudaPeekAtLastError();
}
