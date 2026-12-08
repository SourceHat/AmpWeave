#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

// Order rounded half scores, treating signed zero as zero and NaN as -infinity.
__device__ __forceinline__ uint32_t order_half_score(float score) {
    uint32_t bits = __half_as_ushort(__float2half_rn(score));
    const uint32_t abs = bits & 0x7fffu;
    if (!abs) bits = 0;
    if (abs > 0x7c00u) bits = 0xfc00u;
    return bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
}
