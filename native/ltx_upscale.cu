#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Threads = 256, Groups = 32, MomentLanes = 512;

unsigned blocks(size_t n) { return unsigned((n - 1) / Threads + 1); }
__device__ float wide(Bf x) { return __bfloat162float(x); }
__device__ Bf bf(float x) { return __float2bfloat16_rn(x); }
__device__ float round_bf(float x) { return wide(bf(x)); }

__global__ void unnormalize(const float* x, const Bf* mean, const Bf* dev, Bf* out,
        size_t rows, size_t words) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= words) return;
    const size_t c = i / rows;
    out[i] = bf(round_bf(round_bf(x[i]) * wide(dev[c])) + wide(mean[c]));
}

__global__ void normalize_latent(const Bf* x, const Bf* mean, const Bf* dev,
        float* out, size_t rows, size_t words) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= words) return;
    const size_t c = i / rows;
    out[i] = round_bf(round_bf(wide(x[i]) - wide(mean[c])) / wide(dev[c]));
}

__global__ void add_bias(Bf* x, const Bf* bias, size_t rows, size_t words) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < words) x[i] = bf(wide(x[i]) + wide(bias[i / rows]));
}

// The spatial convolution batches frames: [C,T,H,W] -> [T,C,H,W].
__global__ void batch_frames(const Bf* x, Bf* out, size_t plane, int time,
        int width, size_t words) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= words) return;
    const size_t t = i / plane % time, c = i / plane / time;
    out[(t * width + c) * plane + i % plane] = x[i];
}

__global__ void shuffle(const Bf* x, const Bf* bias, Bf* out, size_t t, size_t h,
        size_t w, size_t conv_width, size_t words) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= words) return;
    const size_t plane = h * w;
    const size_t time = i / plane / conv_width, c = i / plane % conv_width;
    const size_t y = i / w % h * 2 + (c / 2) % 2, u = i % w * 2 + c % 2;
    out[((c / 4 * t + time) * (h * 2) + y) * (w * 2) + u] = bf(wide(x[i]) + wide(bias[c]));
}

struct Moments { float mean, m2, count; };

__device__ Moments merge(Moments a, Moments b) {
    if (!a.count || !b.count) return a.count ? a : b;
    const float delta = b.mean - a.mean;
    const float n = a.count + b.count;
    const float part = b.count / n;
    return {a.mean + delta * part, a.m2 + b.m2 + delta * delta * a.count * part, n};
}

__device__ Moments warp_merge(Moments x) {
    for (int step = 16; step; step >>= 1) {
        Moments y{__shfl_down_sync(0xffffffff, x.mean, step),
            __shfl_down_sync(0xffffffff, x.m2, step),
            __shfl_down_sync(0xffffffff, x.count, step)};
        x = merge(x, y);
    }
    return x;
}

// One logical reduction per group, with its independent warps spread across blocks.
__global__ void accumulate(const Bf* x, Moments* parts, size_t words, int lanes) {
    const size_t group = blockIdx.y;
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    Moments m{};
    for (size_t j = i; j < words; j += lanes) {
        const float v = wide(x[group * words + j]);
        const float delta = v - m.mean;
        m.count += 1.f;
        m.mean += delta / m.count;
        m.m2 += delta * (v - m.mean);
    }
    m = warp_merge(m);
    if (!(i % 32)) parts[group * (lanes / 32) + i / 32] = m;
}

__global__ void finish(const Moments* parts, float2* result, int warps) {
    const auto lane = threadIdx.x;
    Moments m = lane < warps ? parts[blockIdx.x * warps + lane] : Moments{};
    m = warp_merge(m);
    if (!lane) result[blockIdx.x] = make_float2(m.mean, rsqrtf(m.m2 / m.count + round_bf(1e-5f)));
}

__global__ void activate(Bf* x, const Bf* scale, const Bf* bias, const Bf* skip,
        const float2* moments, size_t rows, int width, size_t words) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= words) return;
    const size_t c = i / rows;
    const auto m = moments[c / (width / Groups)];
    const float gamma = wide(scale[c]), beta = wide(bias[c]), value = wide(x[i]);
    const float gain = m.y * gamma;
    // Keep the reference's FP32 offset rounding ahead of the fused affine.
    const float offset = __fadd_rn(__fmul_rn(-gain, m.x), beta);
    float v = round_bf(rows == 1 ? fmaf((value - m.x) * m.y, gamma, beta)
                                 : fmaf(gain, value, offset));
    if (skip) v = round_bf(v + wide(skip[i]));
    x[i] = bf(v / (1.f + expf(-v)));
}
}

extern "C" int ampweave_ltx_upscale_ingress(cudaStream_t s, const float* x,
        const Bf* mean, const Bf* dev, Bf* out, size_t rows, size_t words) {
    unnormalize<<<blocks(words), Threads, 0, s>>>(x, mean, dev, out, rows, words);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_upscale_egress(cudaStream_t s, const Bf* x,
        const Bf* mean, const Bf* dev, float* out, size_t rows, size_t words) {
    normalize_latent<<<blocks(words), Threads, 0, s>>>(x, mean, dev, out, rows, words);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_upscale_add_bias(cudaStream_t s, Bf* x, const Bf* bias,
        size_t rows, size_t words) {
    add_bias<<<blocks(words), Threads, 0, s>>>(x, bias, rows, words);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_upscale_batch_frames(cudaStream_t s, const Bf* x, Bf* out,
        size_t plane, int time, int width, size_t words) {
    batch_frames<<<blocks(words), Threads, 0, s>>>(x, out, plane, time, width, words);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_upscale_shuffle(cudaStream_t s, const Bf* x, const Bf* bias,
        Bf* out, size_t t, size_t h, size_t w, size_t conv_width, size_t words) {
    shuffle<<<blocks(words), Threads, 0, s>>>(x, bias, out, t, h, w, conv_width, words);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_upscale_norm(cudaStream_t s, Bf* x, const Bf* scale,
        const Bf* bias, const Bf* skip, void* scratch, float2* moments, size_t rows, int width) {
    const size_t per_group = rows * (width / Groups);
    const int lanes = per_group < MomentLanes ? 32 : MomentLanes, stripe = lanes == 32 ? 32 : 128;
    auto* parts = static_cast<Moments*>(scratch);
    accumulate<<<dim3(lanes / stripe, Groups), stripe, 0, s>>>(x, parts, per_group, lanes);
    auto rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    finish<<<Groups, 32, 0, s>>>(parts, moments, lanes / 32);
    rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    const size_t words = rows * width;
    activate<<<blocks(words), Threads, 0, s>>>(x, scale, bias, skip, moments, rows, width, words);
    return cudaPeekAtLastError();
}
