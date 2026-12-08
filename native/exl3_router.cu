#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
__device__ uint64_t router_key(float score, int expert) {
    if (isnan(score)) return 0;
    uint32_t bits = __float_as_uint(score + 0.f);
    bits ^= bits >> 31 ? 0xffffffffu : 0x80000000u;
    return (uint64_t(bits) << 32) | (UINT32_MAX - uint32_t(expert));
}

constexpr int RouteWarps = 8, RouteTop = 8;

__device__ unsigned route_warp_max(unsigned value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, value);
#else
    for (int delta = 16; delta > 0; delta >>= 1)
        value = max(value, __shfl_xor_sync(0xffffffffu, value, delta));
    return value;
#endif
}

__global__ void route_256_top8(const float* logits, int* ids, float* scores) {
    constexpr unsigned All = 0xffffffffu;
    const int id = threadIdx.x, lane = id % 32, warp = id / 32;
    const auto* in = logits + size_t(blockIdx.x) * 256;
    auto* out = ids + size_t(blockIdx.x) * RouteTop;
    auto* probability = scores + size_t(blockIdx.x) * RouteTop;
    __shared__ unsigned keys[RouteWarps * RouteTop];
    __shared__ int local_ids[RouteWarps * RouteTop];
    __shared__ float selected[RouteTop];

    float value = in[id];
    unsigned key = isfinite(value) ? unsigned(router_key(value, id) >> 32) : 0;
    // A row's global top eight can contain at most eight scores from any warp.
    #pragma unroll
    for (int rank = 0; rank < RouteTop; ++rank) {
        const unsigned best = route_warp_max(key);
        const int winner = __ffs(__ballot_sync(All, key == best)) - 1;
        if (lane == 0) {
            keys[rank * RouteWarps + warp] = best;
            local_ids[rank * RouteWarps + warp] = best ? warp * 32 + winner : -1;
        }
        if (lane == winner) key = 0;
    }
    __syncthreads();
    if (warp != 0) return;

    int next = 0;
    // The first warp performs a stable merge of the eight sorted lists.
    #pragma unroll
    for (int rank = 0; rank < RouteTop; ++rank) {
        const auto current = lane < RouteWarps ? keys[next * RouteWarps + lane] : 0u;
        const unsigned best = route_warp_max(current);
        const int winner = __ffs(__ballot_sync(All, lane < RouteWarps && current == best)) - 1;
        if (lane == winner && best) {
            const int expert = local_ids[next * RouteWarps + lane];
            out[rank] = expert;
            selected[rank] = in[expert];
            ++next;
        } else if (lane == 0 && !best) {
            out[rank] = -1;
            selected[rank] = -CUDART_INF_F;
        }
    }
    __syncwarp();
    if (lane < RouteTop) {
        const float peak = selected[0];
        float norm = 0.f;
        #pragma unroll
        for (int j = 0; j < RouteTop; ++j) norm += expf(selected[j] - peak);
        probability[lane] = isfinite(peak) ? expf(selected[lane] - peak) / norm : 0.f;
    }
}
} // namespace

extern "C" int ampweave_softmax_expert_route_256x8(cudaStream_t stream, const float* logits,
        int* ids, float* scores, int rows) {
    if (!stream || !logits || !ids || !scores || rows < 1 || rows > 4096)
        return cudaErrorInvalidValue;
    route_256_top8<<<rows, 256, 0, stream>>>(logits, ids, scores);
    return cudaPeekAtLastError();
}
