#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using Bf = __nv_bfloat16;
constexpr unsigned Threads = 256, Width = 32, Strip = 8;

struct Tile {
    uint32_t layers, width, rows, first, count;
};

__device__ float from_bf(Bf x) { return __bfloat162float(x); }
__device__ Bf bf(float x) { return __float2bfloat16_rn(x); }

__global__ void inverse_rms(const Bf* state, Bf* inverse, Tile t) {
    const size_t token = blockIdx.x, layer = blockIdx.y;
    const Bf* x = state + ((layer * t.rows + t.first + token) * t.width);
    float sum = 0.f;
    // The reference rounds the square, mean, epsilon add and rsqrt to BF16.
    for (unsigned i = threadIdx.x; i < t.width; i += Threads) {
        const float v = from_bf(x[i]);
        sum += from_bf(bf(v * v));
    }
    __shared__ float warps[Threads / 32];
    for (unsigned d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!(threadIdx.x & 31)) warps[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        sum = 0.f;
        for (unsigned i = 0; i < Threads / 32; ++i) sum += warps[i];
        const float mean = from_bf(bf(sum / float(t.width)));
        inverse[token * t.layers + layer] = bf(rsqrtf(from_bf(bf(mean + 1e-6f))));
    }
}

__global__ void pack(const Bf* state, const Bf* inverse, Bf* output, Tile t, float gain) {
    __shared__ Bf shared[Width][Width + 1];
    const size_t token = blockIdx.z;
    const unsigned h0 = blockIdx.x * Width, l0 = blockIdx.y * Width;
    const unsigned x = threadIdx.x, y = threadIdx.y;
    for (unsigned k = y; k < Width; k += Strip) {
        const size_t layer = l0 + k;
        const unsigned h = h0 + x;
        if (layer < t.layers && h < t.width) {
            const float value = from_bf(state[(layer * t.rows + t.first + token) * t.width + h]);
            const float norm = from_bf(inverse[token * t.layers + layer]);
            shared[k][x] = bf(from_bf(bf(value * norm)) * gain);
        }
    }
    __syncthreads();
    // The dual projection has [hidden, layer] features for each token.
    for (unsigned k = y; k < Width; k += Strip) {
        const unsigned h = h0 + k, layer = l0 + x;
        if (h < t.width && layer < t.layers)
            output[(token * t.width + h) * t.layers + layer] = shared[x][k];
    }
}

bool valid(Tile t) {
    return t.layers && t.layers <= 65535 && t.width && t.count && t.count <= 65535
        && t.first < t.rows && t.count <= t.rows - t.first;
}
}

extern "C" int ampweave_ltx_text_inverse(cudaStream_t s, const Bf* state, Bf* inverse, Tile t) {
    if (!s || !state || !inverse || !valid(t)) return cudaErrorInvalidValue;
    inverse_rms<<<dim3(t.count, t.layers), Threads, 0, s>>>(state, inverse, t);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_text_pack(cudaStream_t s, const Bf* state, const Bf* inverse,
        Bf* output, Tile t, float gain) {
    if (!s || !state || !inverse || !output || !valid(t)) return cudaErrorInvalidValue;
    const dim3 blocks((t.width - 1) / Width + 1, (t.layers - 1) / Width + 1, t.count);
    pack<<<blocks, dim3(Width, Strip), 0, s>>>(state, inverse, output, t, gain);
    return cudaPeekAtLastError();
}
