#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
constexpr int Tile = 16, Channels = 24, Head = 64, Threads = 256;

struct Spatial {
    int source_t, source_h, source_w;
    int start_t, start_y, start_x;
    int tile_t, tile_h, tile_w;
};

__device__ float f(half x) { return __half2float(x); }
__device__ half h(float x) { return __float2half_rn(x); }

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__global__ void extract(const float* input, const half* mean, const half* std,
        half* output, Spatial g, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = i % Channels, x = i / Channels % g.tile_w, y = i / Channels / g.tile_w % g.tile_h;
    const int dt = i / Channels / g.tile_w / g.tile_h;
    const int t = g.start_t + min(g.source_t - 1 - g.start_t, dt);
    const size_t src = ((size_t(c) * g.source_t + t) * g.source_h + y + g.start_y)
        * g.source_w + x + g.start_x;
    output[i] = __hadd(__hmul(h(input[src]), std[c]), mean[c]);
}

__global__ void rotary(half* table, int t, int height, int width, int axes, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairs = axes * 8, row = i / pairs;
    if (row >= rows) return;
    const int lane = i % 8, axis = i / 8 % axes;
    float pos = 0.f;
    if (row < t * height * width) {
        const int xyz[3] = {row / (height * width), row / width % height, row % width};
        const int span[3] = {t, height, width};
        const int a = axis + 3 - axes;
        const half rel = h((xyz[a] + 0.5f) / span[a]);
        pos = f(__hsub(__hmul(h(2.f), rel), h(1.f)));
    }
    float sin, cos;
    sincosf((6.283185307179586f * pos) / powf(100.f, lane / 8.f), &sin, &cos);
    table[2 * i] = h(cos);
    table[2 * i + 1] = h(sin);
}

template<bool Center>
__global__ void norm(const half* x, const half* weight, const half* bias, half* out, int width) {
    const int t = threadIdx.x;
    const size_t row = size_t(blockIdx.x) * width;
    __shared__ float ss[Threads / 32], sums[Threads / 32], inv, mean;
    float square = 0.f, sum = 0.f;
    for (int i = t * 4; i < width; i += Threads * 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = f(x[row + i + j]);
            square = fmaf(v, v, square);
            if constexpr (Center) sum += v;
        }
    }
    square = warp_sum(square);
    if constexpr (Center) sum = warp_sum(sum);
    if (t % 32 == 0) {
        ss[t / 32] = square;
        if constexpr (Center) sums[t / 32] = sum;
    }
    __syncthreads();
    if (t < 32) {
        square = warp_sum(t < Threads / 32 ? ss[t] : 0.f);
        if constexpr (Center) sum = warp_sum(t < Threads / 32 ? sums[t] : 0.f);
        if (t == 0) {
            mean = sum / width;
            inv = rsqrtf(fmaxf(square / width - mean * mean, 0.f) + 1e-5f);
        }
    }
    __syncthreads();
    for (int i = t; i < width; i += Threads) {
        const float value = (f(x[row + i]) - mean) * inv;
        if constexpr (Center) out[row + i] = h(fmaf(value, f(weight[i]), f(bias[i])));
        else out[row + i] = h(value * f(weight[i]));
    }
}

__global__ void pack(const half* hqkv, const half* table, half* q, half* k, half* v,
        int heads, int pairs) {
    const int row = blockIdx.x / heads, t = threadIdx.x;
    const half* x = hqkv + size_t(blockIdx.x) * 3 * Head;
    __shared__ float qs[Head], ks[Head], inv[2];
    const int lane = t % 32, which = t / 32;
    const half* plane = x + which * Head;
    float first = f(plane[lane]), second = f(plane[lane + 32]);
    const float ss = warp_sum(fmaf(second, second, first * first));
    if (!lane) inv[which] = rsqrtf(ss / Head + 1e-5f);
    __syncthreads();
    qs[t] = f(h(f(x[t]) * inv[0]));
    ks[t] = f(h(f(x[Head + t]) * inv[1]));
    __syncthreads();
    float qr = qs[t], kr = ks[t];
    if (t < 2 * pairs) {
        const int other = t < pairs ? t + pairs : t - pairs;
        const size_t id = (size_t(row) * pairs + t % pairs) * 2;
        const float c = f(table[id]), s = f(table[id + 1]) * (t < pairs ? -1.f : 1.f);
        qr = fmaf(s, qs[other], qr * c);
        kr = fmaf(s, ks[other], kr * c);
    }
    const size_t dest = size_t(blockIdx.x) * Head + t;
    q[dest] = h(qr);
    k[dest] = h(kr);
    v[dest] = x[2 * Head + t];
}

__global__ void swiglu(const half* x, half* out, int width, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t gate = i / width * (2 * width) + i % width;
    const float a = f(x[gate]);
    out[i] = __hmul(h(a / (1.f + expf(-a))), x[gate + width]);
}

__global__ void residual(half* x, const half* branch, const half* scale, int width, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] = h(fmaf(f(branch[i]), f(scale[i % width]), f(x[i])));
}

__device__ half blend(half a, half b, int at, int overlap) {
    const half w = h(float(at) / overlap);
    return __hadd(__hmul(a, __hsub(h(1.f), w)), __hmul(b, w));
}

__global__ void render(const half* patches, const half* top, half* canvas, Spatial g,
        int patch_t, int first_frame, int top_overlap, int left_overlap, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int tile_w = g.tile_w * Tile, tile_h = g.tile_h * Tile;
    const int c = i % 3, x = i / 3 % tile_w, y = i / 3 / tile_w % tile_h;
    const int local_frame = i / 3 / tile_w / tile_h, frame = local_frame + first_frame;
    const size_t row = (size_t(frame / patch_t) * g.tile_h + y / Tile) * g.tile_w + x / Tile;
    const size_t patch = ((row * 3 + c) * patch_t + frame % patch_t) * Tile * Tile;
    half rgb = patches[patch + (y % Tile) * Tile + x % Tile];
    const int w = g.source_w * Tile, global_x = g.start_x * Tile + x;
    const size_t dst = ((size_t(local_frame) * g.source_h * Tile + g.start_y * Tile + y) * w + global_x) * 3 + c;
    if (y < top_overlap)
        rgb = blend(top[((size_t(local_frame) * top_overlap + y) * w + global_x) * 3 + c], rgb, y, top_overlap);
    if (x < left_overlap)
        rgb = blend(canvas[dst], rgb, x, left_overlap);
    canvas[dst] = rgb;
}

__global__ void pixels(const half* raw, const half* previous, float* out, size_t frame_samples,
        int overlap, size_t count) {
    constexpr float mean[] = {0.485f, 0.456f, 0.406f}, sd[] = {0.229f, 0.224f, 0.225f};
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = i % 3;
    const int frame = i / frame_samples;
    const half x = frame < overlap ? blend(previous[i], raw[i], frame, overlap) : raw[i];
    out[i] = fminf(fmaxf(__fadd_rn(__fmul_rn(f(x), sd[c]), mean[c]), 0.f), 1.f);
}

size_t blocks(size_t n) { return (n + Threads - 1) / Threads; }
}  // namespace

extern "C" int ampweave_h3_vae_extract(cudaStream_t s, const float* x, const half* mean,
        const half* std, half* o, const Spatial* g) {
    const size_t n = size_t(g->tile_t) * g->tile_h * g->tile_w * Channels;
    extract<<<blocks(n), Threads, 0, s>>>(x, mean, std, o, *g, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_vae_rope(cudaStream_t s, half* o, int t, int h, int w, int axes) {
    const int rows = t * h * w + 5;
    rotary<<<blocks(rows * axes * 8), Threads, 0, s>>>(o, t, h, w, axes, rows);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_vae_norm(cudaStream_t s, const half* x, const half* weight,
        const half* bias, half* o, int rows, int width) {
    if (bias) norm<true><<<rows, Threads, 0, s>>>(x, weight, bias, o, width);
    else norm<false><<<rows, Threads, 0, s>>>(x, weight, bias, o, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_vae_qkv(cudaStream_t s, const half* x, const half* rope,
        half* q, half* k, half* v, int rows, int heads, int axes) {
    pack<<<rows * heads, Head, 0, s>>>(x, rope, q, k, v, heads, axes * 8);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_vae_mlp_input(cudaStream_t s, const half* x, half* o, int rows, int width) {
    const size_t n = size_t(rows) * width;
    swiglu<<<blocks(n), Threads, 0, s>>>(x, o, width, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_vae_residual(cudaStream_t s, half* x, const half* dx,
        const half* scale, int rows, int width) {
    const size_t n = size_t(rows) * width;
    residual<<<blocks(n), Threads, 0, s>>>(x, dx, scale, width, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_vae_strip(cudaStream_t s, const half* canvas, half* top,
        int height, int width, int start, int overlap, int frames) {
    const size_t row = size_t(width) * 3;
    const size_t pitch = overlap * row * sizeof(half);
    return cudaMemcpy2DAsync(top, pitch, canvas + start * row, height * row * sizeof(half),
        pitch, frames, cudaMemcpyDeviceToDevice, s);
}

extern "C" int ampweave_h3_vae_render(cudaStream_t s, const half* patches, const half* top,
        half* canvas, const Spatial* g, int pt, int first, int count, int upper, int left) {
    const size_t n = size_t(count) * g->tile_h * g->tile_w * Tile * Tile * 3;
    render<<<blocks(n), Threads, 0, s>>>(patches, top, canvas, *g, pt, first, upper, left, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_vae_pixels(cudaStream_t s, const half* raw, const half* previous,
        float* out, size_t frame_samples, int frames, int overlap) {
    const size_t n = frame_samples * frames;
    pixels<<<blocks(n), Threads, 0, s>>>(raw, previous, out, frame_samples, overlap, n);
    return cudaPeekAtLastError();
}
