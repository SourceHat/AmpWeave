#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
constexpr int Threads = 256, Chunk = 8 * Threads;

__device__ float reduce_max(float value) {
    __shared__ float warps[Threads / 32];
    const int t = threadIdx.x;
    for (int d = 16; d; d /= 2) value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, d));
    if (!(t % 32)) warps[t / 32] = value;
    __syncthreads();
    return t < Threads / 32 ? warps[t] : -CUDART_INF_F;
}

__device__ float block_max(float v) {
    v = reduce_max(v);
    if (threadIdx.x < 32) {
        for (int d = 16; d; d /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, d));
    }
    return v;
}

__global__ void maxima(const float* in, const int* source, float* partial, int vocab,
                        uint32_t* out, int stride) {
    const int row = blockIdx.y, first = blockIdx.x * Chunk, t = threadIdx.x;
    const float* scores = in + size_t(source ? source[row] : row) * vocab;
    float value = -CUDART_INF_F;
    for (int i = first + t; i < min(first + Chunk, vocab); i += Threads) {
        const float one = scores[i];
        value = fmaxf(value, isfinite(one) ? one : CUDART_INF_F);
    }
    value = block_max(value);
    if (!t) {
        partial[row * gridDim.x + blockIdx.x] = value;
        if (!blockIdx.x) out[size_t(row) * stride + 1] = 0;
    }
}

__global__ void collect(const float* in, const int* source, const float* cutoffs,
                        uint32_t* out, int vocab, int cap, const float* partial) {
    const int row = blockIdx.y, first = blockIdx.x * Chunk;
    auto* block = out + size_t(row) * (2 + cap * 2);
    __shared__ float row_best;
    if (threadIdx.x < 32) {
        float v = -CUDART_INF_F;
        for (int i = threadIdx.x; i < gridDim.x; i += 32)
            v = fmaxf(v, partial[row * gridDim.x + i]);
        #pragma unroll
        for (int d = 16; d; d /= 2)
            v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, d));
        if (!threadIdx.x) {
            row_best = v;
            if (!blockIdx.x) block[0] = __float_as_uint(v);
        }
    }
    __syncthreads();
    const float best = row_best;
    if (!isfinite(best)) return;
    const auto* x = in + size_t(source ? source[row] : row) * vocab;
    const float cutoff = cutoffs[row];
    const int lane = threadIdx.x % 32;
    for (int j = 0; j < Chunk; j += Threads) {
        const int id = first + j + threadIdx.x;
        const float v = id < vocab ? x[id] : -CUDART_INF_F;
        const bool keep = id < vocab && __fsub_rn(v, best) > cutoff;
        const unsigned bits = __ballot_sync(0xffffffff, keep);
        if (bits == 0) continue;
        const int leader = __ffs(bits) - 1;
        unsigned slot = lane == leader ? atomicAdd(block + 1, __popc(bits)) : 0;
        slot = __shfl_sync(0xffffffff, slot, leader);
        slot += __popc(bits & ((1u << lane) - 1u));
        if (keep && slot < unsigned(cap)) {
            block[2 + 2 * slot] = id;
            block[3 + 2 * slot] = __float_as_uint(v);
        }
    }
}
}

extern "C" int ampweave_compact_scores(cudaStream_t stream, const float* in, const int* source,
    const float* cutoffs, float* partial, uint32_t* out, int rows, int vocab, int cap) {
    if (!stream || !in || !cutoffs || !partial || !out || rows < 1 || rows > 32 ||
        vocab < 2 || vocab > 262144 || cap < 1 || cap > vocab) return cudaErrorInvalidValue;
    const int parts = (vocab + Chunk - 1) / Chunk;
    maxima<<<dim3(parts, rows), Threads, 0, stream>>>(
        in, source, partial, vocab, out, 2 + cap * 2);
    collect<<<dim3(parts, rows), Threads, 0, stream>>>(
        in, source, cutoffs, out, vocab, cap, partial);
    return cudaPeekAtLastError();
}
