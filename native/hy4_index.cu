#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Dim = 128, Page = 256, Rope = 64;

struct Phase {
    float frequency;
    int axis;
};

struct Pool {
    const float* projection;
    const float* ape;
    const float* gamma;
    const Phase* frequency;
    const uint32_t* positions;
    const int* slots;
    uint8_t* cache;
    size_t stride;
    int rows, group, page;
    float eps;
};

struct Queries {
    const Bf *projected, *weight, *decode;
    const uint32_t* positions;
    const int* rows;
    const Phase* frequency;
    Bf* words;
    float* weights;
    int count, heads, pitch;
    float scale;
};

template<bool Max>
__device__ float reduce(float x, float* partial) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    for (int d = 16; d; d /= 2) {
        const float other = __shfl_xor_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, other) : x + other;
    }
    if (!lane) partial[warp] = x;
    __syncthreads();
    x = lane < Dim / 32 ? partial[lane] : (Max ? -CUDART_INF_F : 0.f);
    for (int d = 16; d; d /= 2) {
        const float other = __shfl_xor_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, other) : x + other;
    }
    __syncthreads();
    return x;
}

// The deployed indexer stores the even and odd rotated columns in separate halves.
__device__ float rotate(const float* x, const Phase* phase, const uint32_t* pos) {
    const int d = threadIdx.x;
    if (d < Dim - Rope) return x[d];
    const int local = d - (Dim - Rope), i = local % (Rope / 2);
    const int even = Dim - Rope + 2 * i;
    const Phase p = phase[i];
    float s, c;
    sincosf(float(pos[p.axis]) * p.frequency, &s, &c);
    const bool odd = local >= Rope / 2;
    return __bfloat162float(__float2bfloat16_rn(__fadd_rn(
        __fmul_rn(x[even + odd], c), __fmul_rn(x[even + !odd], odd ? s : -s))));
}

__device__ float h128(float x, float* data) {
    const int d = threadIdx.x;
    for (int bit = 1; bit < 32; bit *= 2) {
        const float other = __shfl_xor_sync(0xffffffff, x, bit);
        x = (d & bit) ? other - x : x + other;
    }
    // Finish the butterfly across warp boundaries.
    __syncthreads();
    for (int bit = 32; bit < Dim; bit *= 2) {
        data[d] = x;
        __syncthreads();
        const float other = data[d ^ bit];
        x = (d & bit) ? other - x : x + other;
        __syncthreads();
    }
    return x * 0.08838834764831845f;
}

__device__ int exponent(float peak) {
    if (!isfinite(peak)) return 127;
    int e;
    const float fraction = frexpf(fmaxf(peak, 1e-4f), &e);
    return e - 9 + (fraction > 0.875f);
}

__global__ void gather_rows(const Bf* current, const Bf* tails, const int* rows, float* out) {
    const int index = rows[blockIdx.x];
    const Bf* in = index >= 0 ? current + size_t(index) * Dim : tails + size_t(-index - 1) * Dim;
    out[size_t(blockIdx.x) * Dim + threadIdx.x] = __bfloat162float(in[threadIdx.x]);
}

__global__ void pack_groups(Pool p) {
    const int d = threadIdx.x, row = blockIdx.x;
    const float* input = p.projection + size_t(row) * p.group * 2 * Dim + d;
    float gates[8], peak = -CUDART_INF_F;
    for (int i = 0; i < p.group; ++i) {
        gates[i] = input[i * 2 * Dim + Dim] + p.ape[i * Dim + d];
        peak = fmaxf(peak, gates[i]);
    }
    float total = 0.f, weighted = 0.f;
    for (int i = 0; i < p.group; ++i) {
        gates[i] = expf(gates[i] - peak);
        total += gates[i];
    }
    for (int i = 0; i < p.group; ++i)
        weighted += __fmul_rn(input[i * 2 * Dim], gates[i] / total);
    __shared__ float part[Dim / 32], data[Dim];
    const float inv = rsqrtf(reduce<false>(weighted * weighted, part) / Dim + p.eps);
    data[d] = __bfloat162float(__float2bfloat16_rn((weighted * inv) * p.gamma[d]));
    __syncthreads();
    const float value = h128(rotate(data, p.frequency, p.positions + size_t(row) * 3), data);
    const int exp = exponent(reduce<true>(fabsf(value), part));
    const int slot = p.slots[row], within = slot % p.page;
    uint8_t* page = p.cache + size_t(slot / p.page) * p.stride;
    page[size_t(within) * Dim + d] = __nv_cvt_float_to_fp8(ldexpf(value, -exp), __NV_SATFINITE, __NV_E4M3);
    if (!d) reinterpret_cast<float*>(page + size_t(p.page) * Dim)[within] = ldexpf(1.f, exp);
}

__global__ void pack_queries(Queries a) {
    const int q = blockIdx.x / a.pitch, h = blockIdx.x % a.pitch, d = threadIdx.x;
    Bf* out = a.words + (size_t(q) * a.pitch + h) * Dim;
    if (h >= a.heads) {
        out[d] = __ushort_as_bfloat16(0);
        return;
    }
    const int src = a.rows[q];
    const size_t row = size_t(src) * a.heads + h;
    __shared__ float part[Dim / 32], data[Dim];
    data[d] = __bfloat162float(a.projected[row * Dim + d]);
    __syncthreads();
    const float value = h128(rotate(data, a.frequency, a.positions + size_t(src) * 3), data);
    const int exp = exponent(reduce<true>(fabsf(value), part));
    const uint8_t code = __nv_cvt_float_to_fp8(ldexpf(value, -exp), __NV_SATFINITE, __NV_E4M3);
    out[d] = a.decode[code];
    if (!d) a.weights[size_t(q) * a.heads + h] = ldexpf(__bfloat162float(a.weight[row]) * a.scale, exp);
}

__global__ void expand_groups(const uint32_t* pages, const int* rows, const int* winners,
        int* out, int group, int top, int count, int width) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= size_t(count) * width) return;
    const int row = index / width, column = index % width;
    const int* query = rows + size_t(row) * 3;
    const int token = query[1], budget = group * top;
    int logical = -1;
    if (token < budget) {
        if (column <= token) logical = column;
    } else if (column < budget) {
        const int r = column / group;
        const int selected = r == top - 1 ? token / group :
            winners[size_t(query[2]) * (top - 1) + r];
        if (selected >= 0) {
            const int p = selected * group + column % group;
            if (p <= token) logical = p;
        }
    }
    out[index] = logical < 0 ? -1 :
        int(pages[size_t(query[0]) + logical / Page] * Page + logical % Page);
}
}

extern "C" int ampweave_hy4_index_gather(cudaStream_t stream, const Bf* current, const Bf* tail,
        const int* rows, float* out, int count) {
    if (!stream || !current || !tail || !rows || !out || count < 1) return cudaErrorInvalidValue;
    gather_rows<<<count, Dim, 0, stream>>>(current, tail, rows, out);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_index_groups(cudaStream_t stream, const Pool* args) {
    if (!stream || !args || !args->rows || args->group < 2 || args->group > 8 || args->page < 1 ||
        args->stride < size_t(args->page) * (Dim + sizeof(float))) return cudaErrorInvalidValue;
    pack_groups<<<args->rows, Dim, 0, stream>>>(*args);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_index_queries(cudaStream_t stream, const Queries* args) {
    if (!stream || !args || args->count < 1 || args->heads < 1 || args->pitch < args->heads)
        return cudaErrorInvalidValue;
    pack_queries<<<args->count * args->pitch, Dim, 0, stream>>>(*args);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_index_expand(cudaStream_t stream, const uint32_t* pages,
        const int* rows, const int* winners, int* out, int group, int top, int count, int width) {
    if (!stream || !pages || !rows || !out || group < 2 || top < 1 || count < 1 || width < 1)
        return cudaErrorInvalidValue;
    const size_t n = size_t(count) * width;
    expand_groups<<<(n + 255) / 256, 256, 0, stream>>>(pages, rows, winners, out, group, top, count, width);
    return cudaPeekAtLastError();
}
