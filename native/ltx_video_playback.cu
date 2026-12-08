#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Threads = 256;

struct Grid {
    int t, h, w;
    __device__ __host__ size_t pixels() const { return size_t(t) * h * w; }
};

size_t blocks(size_t n) { return (n - 1) / Threads + 1; }

__global__ void gather(const float* x, float* out, Grid volume, Grid base, Grid tile, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= n) return;
    const size_t c = i / tile.pixels(), row = i / tile.w;
    const size_t t = row / tile.h % tile.t + base.t;
    const size_t y = row % tile.h + base.h, u = i % tile.w + base.w;
    out[i] = x[((c * volume.t + t) * volume.h + y) * volume.w + u];
}

__global__ void noise(Bf* x, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * Threads;
    curandStatePhilox4_32_10_t rng;
    curand_init(0, i, 0, &rng);
    // Four normal draws occupy successive grid strides in the reference RNG.
    for (size_t at = i; at < n; at += 4 * stride) {
        const float4 z = curand_normal4(&rng);
        x[at] = __float2bfloat16_rn(z.x);
        if (at + stride < n) x[at + stride] = __float2bfloat16_rn(z.y);
        if (at + 2 * stride < n) x[at + 2 * stride] = __float2bfloat16_rn(z.z);
        if (at + 3 * stride < n) x[at + 3 * stride] = __float2bfloat16_rn(z.w);
    }
}

__device__ float taper(float m, int i, int length, int ramp) {
    if (ramp >= length) return m;
    const int u = i + 1, v = length - i;
    const int lo = min(u, v), hi = max(u, v);
    if (lo <= ramp) m *= float(lo) / float(ramp);
    if (hi <= ramp) m *= float(hi) / float(ramp);
    return m;
}

__global__ void blend(float4* ring, const Bf* x, Grid canvas, Grid at, Grid tile, Grid ramp) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= tile.pixels()) return;
    const int t = i / tile.w / tile.h, y = i / tile.w % tile.h, u = i % tile.w;
    float m = taper(1.f, t, tile.t, ramp.t);
    m = taper(m, y, tile.h, ramp.h);
    m = taper(m, u, tile.w, ramp.w);
    const size_t dst = (size_t((t + at.t) % canvas.t) * canvas.h + y + at.h) * canvas.w + u + at.w;
    auto sum = ring[dst];
    sum.x += __fmul_rn(__bfloat162float(x[3 * i]), m);
    sum.y += __fmul_rn(__bfloat162float(x[3 * i + 1]), m);
    sum.z += __fmul_rn(__bfloat162float(x[3 * i + 2]), m);
    sum.w += m;
    ring[dst] = sum;
}

__device__ unsigned char channel(float v, float w) {
    const float level = fminf(1.f, fmaxf(0.f, (v / w) * 0.5f + 0.5f));
    return static_cast<unsigned char>(__float2int_rn(level * 255.f));
}

__global__ void emit(float4* ring, unsigned char* rgb, Grid canvas, int first, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= n) return;
    const size_t plane = size_t(canvas.h) * canvas.w;
    const size_t at = ((first + i / plane) % canvas.t) * plane + i % plane;
    const auto a = ring[at];
    rgb[3 * i] = channel(a.x, a.w);
    rgb[3 * i + 1] = channel(a.y, a.w);
    rgb[3 * i + 2] = channel(a.z, a.w);
    ring[at] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}

extern "C" int ampweave_ltx_playback_gather(cudaStream_t s, const float* x, float* out,
        Grid volume, Grid base, Grid tile, int channels) {
    const size_t n = channels * tile.pixels();
    gather<<<blocks(n), Threads, 0, s>>>(x, out, volume, base, tile, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_playback_noise(cudaStream_t stream, Bf* x, size_t n) {
    int device = 0, multiprocessors = 0, threads = 0;
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device);
    if (rc != cudaSuccess) return rc;
    const size_t limit = size_t(multiprocessors) * (threads / Threads);
    noise<<<min(blocks(n), limit), Threads, 0, stream>>>(x, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_playback_blend(cudaStream_t s, float4* ring, const Bf* input,
        Grid canvas, Grid at, Grid tile, Grid ramp) {
    blend<<<blocks(tile.pixels()), Threads, 0, s>>>(ring, input, canvas, at, tile, ramp);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_playback_emit(cudaStream_t s, float4* ring, unsigned char* rgb,
        Grid canvas, int first, int frames) {
    const size_t n = size_t(frames) * canvas.h * canvas.w;
    emit<<<blocks(n), Threads, 0, s>>>(ring, rgb, canvas, first, n);
    return cudaPeekAtLastError();
}
