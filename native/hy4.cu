#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using Bf16 = __nv_bfloat16;
constexpr int Threads = 256, Tile = 1024, MaxStreams = 8;

struct Read {
    const Bf16* input;
    const float* weights;
    const float* base;
    const float* scale;
    float* partial;
    Bf16* mixed;
    float* post;
    int rows, width, streams, gates;
    float norm_eps, gate_eps, magnitude;
};

__device__ float warp_sum(float v) {
    for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffff, v, d);
    return v;
}

// Each CTA reads a contiguous FP32 weight tile, with the final channel
// reserved for the squared norm of the original BF16 stream stack.
__global__ void partial(Read x) {
    const int row = blockIdx.y;
    const int gate = blockIdx.z;
    const int full_width = x.width*x.streams;
    const int slot = blockIdx.x*Tile;
    const int end = min(slot+Tile, full_width);
    const int lane = threadIdx.x%32, warp = threadIdx.x/32;
    const auto* input = x.input+size_t(row)*full_width;
    const auto* weights = x.weights+size_t(gate)*full_width;
    float value = 0.f;
    for (int i = slot+threadIdx.x; i < end; i += Threads) {
        const float v = __bfloat162float(input[i]);
        value = fmaf(v, gate == x.gates ? v : weights[i], value);
    }
    __shared__ float sums[Threads/32];
    value = warp_sum(value);
    if (lane == 0) sums[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = warp_sum(lane < Threads/32 ? sums[lane] : 0.f);
        if (lane == 0) x.partial[(size_t(row)*(x.gates+1)+gate)*gridDim.x+blockIdx.x] = value;
    }
}

__global__ void mix(Read x, int tiles) {
    const int row = blockIdx.y;
    const int t = threadIdx.x;
    __shared__ float gates[2*MaxStreams+1];
    const auto* input = x.input+size_t(row)*x.width*x.streams;
    if (t <= x.gates) {
        const auto* from = x.partial+(size_t(row)*(x.gates+1)+t)*tiles;
        float sum = 0.f;
        for (int i = 0; i < tiles; ++i) sum += from[i];
        gates[t] = sum;
    }
    __syncthreads();
    if (t < x.gates) {
        const float norm = rsqrtf(gates[x.gates]/(x.width*x.streams)+x.norm_eps);
        const float z = (gates[t]*norm)*x.scale[t/x.streams]+x.base[t];
        gates[t] = 1.f/(1.f+expf(-z));
        if (t >= x.streams && blockIdx.x == 0)
            x.post[size_t(row)*x.streams+t-x.streams] = x.magnitude*gates[t]+x.gate_eps;
    }
    __syncthreads();
    const int column = blockIdx.x*Threads+t;
    if (column >= x.width) return;
    float value = 0.f;
    for (int s = 0; s < x.streams; ++s)
        value = fmaf(gates[s]+x.gate_eps, __bfloat162float(input[s*x.width+column]), value);
    x.mixed[size_t(row)*x.width+column] = __float2bfloat16_rn(value);
}

__global__ void inject(Bf16* streams, const Bf16* branch, const float* post, size_t count,
                      int width, int heads) {
    const size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const size_t gate = i/width;
    const size_t at = gate/heads*width+i%width;
    const float old = __bfloat162float(streams[i]);
    const float update = __fmul_rn(post[gate], __bfloat162float(branch[at]));
    streams[i] = __float2bfloat16_rn(__fadd_rn(old, update));
}

__global__ void unpack_engram(const uint8_t* rows, Bf16* out, int width, size_t count) {
    const size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const auto* row = rows+(i/width)*(width+2);
    const uint8_t c = row[i%width];
    const int exponent = c>>3 & 15;
    const float base = (c&127) == 127 ? nanf("") : exponent == 0 ? (c&7)*(1.f/512)
        : (1.f+(c&7)*0.125f)*__uint_as_float((exponent+120)<<23);
    const float scale = __bfloat162float(*reinterpret_cast<const Bf16*>(row+width));
    out[i] = __float2bfloat16_rn((c&128 ? -base : base)*scale);
}
}

extern "C" int ampweave_hy4_ihc_read(cudaStream_t stream, const Read* call) {
    if (!stream || !call) return cudaErrorInvalidValue;
    const auto x = *call;
    if (!x.input || !x.weights || !x.base || !x.scale || !x.partial || !x.mixed || x.rows < 1
        || x.rows > 4096 || x.width < 128 || x.width > 16384 || x.streams < 1 || x.streams > MaxStreams
        || (x.gates != x.streams && (x.gates != 2*x.streams || !x.post))
        || !(x.norm_eps > 0.f) || !(x.gate_eps > 0.f) || !(x.magnitude > 0.f)) return cudaErrorInvalidValue;
    const int tiles = (x.width*x.streams+Tile-1)/Tile;
    partial<<<dim3(tiles, x.rows, x.gates+1), Threads, 0, stream>>>(x);
    auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    mix<<<dim3((x.width+Threads-1)/Threads, x.rows), Threads, 0, stream>>>(x, tiles);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_ihc_write(cudaStream_t stream, Bf16* streams, const Bf16* branch,
    const float* post, int rows, int width, int count) {
    if (!stream || !streams || !branch || !post || rows < 1 || rows > 4096 || width < 128
        || width > 16384 || count < 1 || count > MaxStreams) return cudaErrorInvalidValue;
    size_t n = size_t(rows)*width*count;
    inject<<<(n+Threads-1)/Threads, Threads, 0, stream>>>(streams, branch, post, n, width, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_unpack_engram(cudaStream_t stream, const uint8_t* source, Bf16* values,
    int width, int rows) {
    if (!stream || !source || !values || width < 2 || width > 8192 || width%2
        || rows < 1 || rows > 65536) return cudaErrorInvalidValue;
    const size_t count = size_t(rows)*width;
    unpack_engram<<<(count+Threads-1)/Threads, Threads, 0, stream>>>(source, values, width, count);
    return cudaPeekAtLastError();
}
