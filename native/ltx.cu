#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

namespace {

using Bf = __nv_bfloat16;
constexpr unsigned Tile = 32;
constexpr unsigned Strip = 8;
constexpr unsigned Threads = 256;

__device__ Bf convert(float x) { return __float2bfloat16_rn(x); }
__device__ float convert(Bf x) { return __bfloat162float(x); }

template<class In, class Out>
__global__ void transpose_video(const In* in, Out* out, size_t a, size_t b, size_t across) {
    __shared__ Out tile[Tile][Tile + 1];
    const size_t i = (blockIdx.x / across) * Tile;
    const size_t j = (blockIdx.x % across) * Tile;
    const unsigned x = threadIdx.x, y = threadIdx.y;
    #pragma unroll
    for (unsigned k = y; k < Tile; k += Strip) {
        if (i + k < a && j + x < b)
            tile[k][x] = convert(in[(i + k) * b + j + x]);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned k = y; k < Tile; k += Strip) {
        if (j + k < b && i + x < a)
            out[(j + k) * a + i + x] = tile[x][k];
    }
}

template<class In, class Out>
__global__ void transpose_audio(const In* in, Out* out, size_t a, size_t b,
        size_t span, size_t count) {
    for (size_t p = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            p < count; p += size_t(blockDim.x) * gridDim.x) {
        const size_t f = p % span, row = p / span;
        const size_t c = row % a, t = row / a;
        out[p] = convert(in[(c * b + t) * span + f]);
    }
}

unsigned grid(size_t n) {
    const size_t blocks = (n - 1) / Threads + 1;
    return unsigned(blocks < 65535 ? blocks : 65535);
}

template<class In, class Out>
int transpose(cudaStream_t stream, const In* in, Out* out, size_t a, size_t b, size_t span) {
    constexpr size_t Max = std::numeric_limits<size_t>::max();
    if (!stream || !in || !out || a == 0 || b == 0 || span == 0
            || a > Max / b || a * b > Max / span)
        return cudaErrorInvalidValue;
    if (span == 1) {
        const size_t across = (b - 1) / Tile + 1;
        const size_t down = (a - 1) / Tile + 1;
        if (down > 2147483647u / across) return cudaErrorInvalidValue;
        transpose_video<<<unsigned(down * across), dim3(Tile, Strip), 0, stream>>>(
            in, out, a, b, across);
    } else {
        const size_t count = a * b * span;
        transpose_audio<<<grid(count), Threads, 0, stream>>>(in, out, a, b, span, count);
    }
    return cudaPeekAtLastError();
}

__global__ void add_bias(const float* input, const Bf* bias, Bf* output,
        size_t width, size_t count) {
    for (size_t p = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            p < count; p += size_t(blockDim.x) * gridDim.x) {
        output[p] = convert(input[p] + convert(bias[p % width]));
    }
}

__global__ void add_rounded_bias(Bf* output, const Bf* bias, size_t width, size_t count) {
    for (size_t p = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            p < count; p += size_t(blockDim.x) * gridDim.x)
        output[p] = convert(convert(output[p]) + convert(bias[p % width]));
}

} // namespace

extern "C" int ampweave_ltx_pack(cudaStream_t stream, const float* in, Bf* out,
        size_t channels, size_t rows, size_t span) {
    return transpose(stream, in, out, channels, rows, span);
}

extern "C" int ampweave_ltx_unpack(cudaStream_t stream, const Bf* in, float* out,
        size_t channels, size_t rows, size_t span) {
    return transpose(stream, in, out, rows, channels, span);
}

extern "C" int ampweave_ltx_bias(cudaStream_t stream, const float* in, const Bf* bias,
        Bf* out, size_t width, size_t count) {
    if (!stream || !in || !bias || !out || width == 0 || count == 0 || count % width)
        return cudaErrorInvalidValue;
    add_bias<<<grid(count), Threads, 0, stream>>>(in, bias, out, width, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_bias_bf16(cudaStream_t stream, Bf* output, const Bf* bias,
        size_t width, size_t count) {
    if (!stream || !output || !bias || !width || !count || count % width)
        return cudaErrorInvalidValue;
    add_rounded_bias<<<grid(count), Threads, 0, stream>>>(output, bias, width, count);
    return cudaPeekAtLastError();
}
