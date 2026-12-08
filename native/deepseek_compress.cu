#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr int Width = 512;
constexpr int Threads = 256;

__device__ float pool(float a, float b, float sa, float sb) {
    const float peak = fmaxf(sa, sb);
    const float wa = expf(sa - peak), wb = expf(sb - peak);
    return (wa * a + wb * b) / (wa + wb);
}

template<bool Paired>
__global__ void compress(const float* kv, const float* gate, const float* pending_kv,
        const float* pending_gate, const float* norm, nv_bfloat16* out, int first, float eps) {
    const int close = first + blockIdx.x * (Paired ? 2 : 1);
    const int d = threadIdx.x;
    const float* right = kv + size_t(close) * Width;
    float a = right[d], b = right[d + Threads];
    if constexpr (Paired) {
        const float* left = close ? right - Width : pending_kv;
        const float* g = gate + size_t(close) * Width;
        const float* previous_gate = close ? g - Width : pending_gate;
        a = pool(left[d], a, previous_gate[d], g[d]);
        b = pool(left[d + Threads], b, previous_gate[d + Threads], g[d + Threads]);
    }

    const int lane = d & 31;
    const int warp = d / 32;
    float squares = fmaf(a, a, b * b);
    for (int shift = 16; shift; shift >>= 1)
        squares += __shfl_xor_sync(0xffffffff, squares, shift);
    __shared__ float partial[Threads / 32];
    if (!lane) partial[warp] = squares;
    __syncthreads();
    float total = lane < Threads / 32 ? partial[lane] : 0.f;
    for (int shift = 16; shift; shift >>= 1)
        total += __shfl_xor_sync(0xffffffff, total, shift);
    const float scale = rsqrtf(total / Width + eps);
    nv_bfloat16* dst = out + size_t(blockIdx.x) * Width;
    dst[d] = __float2bfloat16_rn(a * scale * norm[d]);
    dst[d + Threads] = __float2bfloat16_rn(b * scale * norm[d + Threads]);
}
}

extern "C" int ampweave_deepseek_compress(cudaStream_t stream, const float* kv, const float* gate,
        const float* pending_kv, const float* pending_gate, const float* norm, nv_bfloat16* output,
        int rows, int emitted, int first, int ratio, float eps) {
    if (!stream || !kv || !norm || !output || rows < 1 || emitted < 1 || first < 0
        || (ratio != 1 && ratio != 2) || first >= ratio || !(eps > 0.f)
        || int64_t(first) + int64_t(emitted - 1) * ratio >= rows)
        return cudaErrorInvalidValue;
    if (ratio == 2) {
        if (!gate || (!first && (!pending_kv || !pending_gate))) return cudaErrorInvalidValue;
        compress<true><<<emitted, Threads, 0, stream>>>(kv, gate, pending_kv, pending_gate, norm, output, first, eps);
    } else {
        compress<false><<<emitted, Threads, 0, stream>>>(kv, nullptr, nullptr, nullptr, norm, output, first, eps);
    }
    return cudaPeekAtLastError();
}
