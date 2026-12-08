#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Threads = 128;

struct Apply {
    Bf* residual;
    const float* projected;
    const Bf *bias, *pre_gamma, *key_norm, *query_norm, *scale;
    const uint8_t* mask;
    Bf* signal;
    int rows, width, streams;
};

__device__ float rounded(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ float sum(float x, float* shared) {
    const int t = threadIdx.x, lane = t & 31;
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(0xffffffff, x, i);
    if (!lane) shared[t / 32] = x;
    __syncthreads();
    x = lane < Threads / 32 ? shared[lane] : 0.f;
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(0xffffffff, x, i);
    __syncthreads();
    return x;
}

__global__ void normalize_heads(const Bf* x, const Bf* weight, Bf* out, int heads, int width) {
    const size_t row = blockIdx.x;
    const Bf* gain = weight + (row % heads) * width;
    const Bf* src = x + row * width;
    Bf* dst = out + row * width;
    __shared__ float shared[Threads / 32];
    float square = 0.f;
    for (int d = threadIdx.x; d < width; d += Threads) {
        const float v = __bfloat162float(src[d]);
        square = fmaf(v, v, square);
    }
    const float inv = rsqrtf(sum(square, shared) / width + FLT_EPSILON);
    for (int d = threadIdx.x; d < width; d += Threads)
        dst[d] = __float2bfloat16_rn((__bfloat162float(src[d]) * inv) * __bfloat162float(gain[d]));
}

__device__ float biased(const float* projected, const Bf* bias, int i) {
    return rounded(projected[i] + __bfloat162float(bias[i]));
}

__global__ void value_signal(Apply a) {
    const int row = blockIdx.x;
    if (!a.mask[row]) return;
    const float* v = a.projected + size_t(row) * (a.streams + 1) * a.width;
    Bf* out = a.signal + size_t(row) * a.width;
    __shared__ float shared[Threads / 32];
    float square = 0.f;
    for (int d = threadIdx.x; d < a.width; d += Threads) {
        const float x = biased(v, a.bias, d);
        square = fmaf(x, x, square);
    }
    const float inv = rsqrtf(sum(square, shared) / a.width + FLT_EPSILON);
    for (int d = threadIdx.x; d < a.width; d += Threads)
        out[d] = __float2bfloat16_rn(rounded(biased(v, a.bias, d) * inv) * __bfloat162float(a.pre_gamma[d]));
}

__global__ void gate_residual(Apply a) {
    const int row = blockIdx.x, stream = blockIdx.y;
    if (!a.mask[row]) return;
    const int k = stream * a.width, v = (stream + 1) * a.width;
    const float* key = a.projected + size_t(row) * (a.streams + 1) * a.width + v;
    Bf* x = a.residual + (size_t(row) * a.streams + stream) * a.width;
    const Bf* signal = a.signal + size_t(row) * a.width;
    const Bf* bias = a.bias + v;
    __shared__ float shared[Threads / 32];
    float sk = 0.f, sq = 0.f;
    for (int d = threadIdx.x; d < a.width; d += Threads) {
        const float y = biased(key, bias, d);
        const float z = __bfloat162float(x[d]);
        sk = fmaf(y, y, sk);
        sq = fmaf(z, z, sq);
    }
    const float ik = rsqrtf(sum(sk, shared) / a.width + FLT_EPSILON);
    const float iq = rsqrtf(sum(sq, shared) / a.width + FLT_EPSILON);
    float accum = 0.f;
    for (int d = threadIdx.x; d < a.width; d += Threads) {
        const float y = rounded((biased(key, bias, d) * ik) * __bfloat162float(a.key_norm[k + d]));
        const float z = rounded((__bfloat162float(x[d]) * iq) * __bfloat162float(a.query_norm[k + d]));
        accum += rounded(y * z);
    }
    const float score = rounded(rounded(sum(accum, shared)) * rsqrtf(float(a.width)));
    const float root = rounded(sqrtf(fmaxf(fabsf(score), rounded(1e-6f))));
    const float gated = score > 0.f ? root : score < 0.f ? -root : 0.f;
    const float gate = rounded(1.f / (1.f + expf(-gated)));
    for (int d = threadIdx.x; d < a.width; d += Threads) {
        const float y = __bfloat162float(signal[d]);
        const float memory = rounded(rounded(gate * y) + rounded(__bfloat162float(a.scale[k + d]) * y));
        x[d] = __float2bfloat16_rn(__bfloat162float(x[d]) + memory);
    }
}
}

extern "C" int ampweave_hy4_engram_norm(cudaStream_t s, const Bf* x, const Bf* weight,
        Bf* out, int rows, int heads, int width) {
    if (!s || !x || !weight || !out || rows < 1 || heads < 1 || width < 1)
        return cudaErrorInvalidValue;
    normalize_heads<<<rows * heads, Threads, 0, s>>>(x, weight, out, heads, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_engram_add(cudaStream_t s, const Apply* args) {
    if (!s || !args || args->rows < 1 || args->width < 1 || args->streams < 1)
        return cudaErrorInvalidValue;
    value_signal<<<args->rows, Threads, 0, s>>>(*args);
    gate_residual<<<dim3(args->rows, args->streams), Threads, 0, s>>>(*args);
    return cudaPeekAtLastError();
}
