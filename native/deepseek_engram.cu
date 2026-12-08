#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>

namespace {
using Bf = __nv_bfloat16;
constexpr int Threads = 256;

struct Stats {
    float dot, hidden_sq, key_sq;
};
struct Add {
    __device__ Stats operator()(Stats a, Stats b) const {
        return {a.dot + b.dot, a.hidden_sq + b.hidden_sq, a.key_sq + b.key_sq};
    }
};

__device__ float as_bf16(half value) {
    return __bfloat162float(__float2bfloat16_rn(__half2float(value)));
}

__global__ void inject(Bf* hidden, const half* wkv, const float* q, const float* k,
        const uint8_t* mask, int dim, int streams, float eps) {
    const int token = blockIdx.x, stream = blockIdx.y, t = threadIdx.x;
    if (mask && !mask[token]) return;
    Bf* x = hidden + (size_t(token) * streams + stream) * dim;
    const half* key = wkv + (size_t(token) * (streams + 1) + stream) * dim;
    const half* value = key + (streams - stream) * dim;
    q += stream * dim;
    k += stream * dim;
    Stats part{};
    for (int i = t; i < dim; i += Threads) {
        const float h = __bfloat162float(x[i]), z = as_bf16(key[i]);
        part.hidden_sq = fmaf(h, h, part.hidden_sq);
        part.key_sq = fmaf(z, z, part.key_sq);
        part.dot = fmaf(h * q[i] * k[i], z, part.dot);
    }
    using Reduce = cub::BlockReduce<Stats, Threads>;
    __shared__ Reduce::TempStorage reduce;
    __shared__ float gate;
    const auto total = Reduce(reduce).Reduce(part, Add{});
    if (!t) {
        const float score = total.dot * rsqrtf(total.hidden_sq / dim + eps)
            * rsqrtf(total.key_sq / dim + eps) * rsqrtf(float(dim));
        const float root = sqrtf(fmaxf(fabsf(score), 1e-6f));
        gate = 1.f / (1.f + expf(score < 0.f ? root : -root));
    }
    __syncthreads();
    for (int i = t; i < dim; i += Threads)
        x[i] = __float2bfloat16_rn(fmaf(gate, as_bf16(value[i]), __bfloat162float(x[i])));
}
}

extern "C" int ampweave_deepseek_engram_inject(cudaStream_t stream, void* hidden,
        const half* wkv, const float* q, const float* k, const uint8_t* mask,
        int tokens, int dim, int streams, float eps) {
    if (!stream || !hidden || !wkv || !q || !k || tokens < 1 || dim < 1 ||
        streams < 1 || streams > 65535 || dim > INT_MAX / (streams + 1) ||
        !(eps > 0) || !isfinite(eps))
        return cudaErrorInvalidValue;
    inject<<<dim3(tokens, streams), Threads, 0, stream>>>(
        static_cast<Bf*>(hidden), wkv, q, k, mask, dim, streams, eps);
    return cudaPeekAtLastError();
}
