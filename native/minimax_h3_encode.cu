#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
constexpr int Threads = 256, Groups = 32, Latent = 24, Moments = 2 * Latent;
__device__ float f(half x) { return __half2float(x); }
__device__ half h(float x) { return __float2half_rn(x); }

__global__ void image_tile(const float* input, half* out, int width, int y, int x, int side, size_t n) {
    constexpr float mean[] = {0.485f, 0.456f, 0.406f}, std[] = {0.229f, 0.224f, 0.225f};
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % 3;
    const size_t offset = ((i / 3 / side + y) * width + i / 3 % side + x) * 3 + c;
    // The VAE receives the image in [-1, 1] and normalizes it in FP16.
    half source = h(2.f * input[offset] - 1.f);
    half unit = __hmul(__hadd(source, h(1.f)), h(0.5f));
    out[i] = h(f(__hsub(unit, h(mean[c]))) / f(h(std[c])));
}

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__global__ void normalize(const half* x, const half* weight, const half* bias,
        half* out, int rows, int width) {
    const int group = blockIdx.x, t = threadIdx.x, lane = t % 32;
    const int inner = width / Groups, n = rows * inner, offset = group * inner;
    __shared__ float partial[Threads / 32], squares[Threads / 32], inv, mean;
    float sum = 0.f, sq = 0.f;
    for (int i = t; i < n; i += Threads) {
        const float v = f(x[size_t(i / inner) * width + offset + i % inner]);
        sum += v;
        sq = fmaf(v, v, sq);
    }
    sum = warp_sum(sum);
    sq = warp_sum(sq);
    if (!lane) {
        partial[t / 32] = sum;
        squares[t / 32] = sq;
    }
    __syncthreads();
    if (t < 32) {
        sum = warp_sum(t < Threads / 32 ? partial[t] : 0.f);
        sq = warp_sum(t < Threads / 32 ? squares[t] : 0.f);
        if (!t) {
            mean = sum / n;
            inv = rsqrtf(fmaxf(sq / n - mean * mean, 0.f) + 1e-6f);
        }
    }
    __syncthreads();
    for (int i = t; i < n; i += Threads) {
        const int c = offset + i % inner;
        const size_t j = size_t(i / inner) * width + c;
        const float scale = inv * f(weight[c]);
        const float shift = fmaf(-mean, scale, f(bias[c]));
        // The reference materializes the FP16 GroupNorm result before SiLU.
        const float v = f(h(fmaf(f(x[j]), scale, shift)));
        out[j] = h(v / (1.f + expf(-v)));
    }
}

__device__ int reflect(int at, int edge) {
    return at < 0 ? -at : at >= edge ? 2 * edge - 2 - at : at;
}

__global__ void columns(const half* x, half* o, int height, int width, int channels,
        int stride, int first, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i % channels, tap = i / channels % 9;
    const int ow = width / stride, row = first + i / channels / 9, pad = stride == 2 ? 0 : 1;
    const int py = reflect(row / ow * stride + tap / 3 - pad, height);
    const int px = reflect(row % ow * stride + tap % 3 - pad, width);
    o[i] = x[(size_t(py) * width + px) * channels + c];
}

__global__ void add(half* x, const half* residual, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __hadd(x[i], residual[i]);
}

__global__ void add_bias(half* x, const half* bias, size_t n, int channels) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __hadd(x[i], bias[i % channels]);
}

__device__ half blend(half a, half b, int at, int overlap) {
    const half w = h(float(at) / overlap);
    return __hadd(__hmul(a, __hsub(h(1.f), w)), __hmul(b, w));
}

struct Stitch {
    int tile_h, tile_w, keep_h, keep_w, dest_w, dest_y, dest_x, top, left;
};

__global__ void stitch(const half* x, const half* top, const half* left, half* out,
        Stitch p, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i % Moments, y = i / Moments / p.keep_w, col = i / Moments % p.keep_w;
    half v = x[(size_t(y) * p.tile_w + col) * Moments + c];
    if (y < p.top)
        v = blend(top[(size_t(y + p.tile_h - p.top) * p.tile_w + col) * Moments + c], v, y, p.top);
    if (col < p.left)
        v = blend(left[(size_t(y) * p.tile_w + col + p.tile_w - p.left) * Moments + c], v, col, p.left);
    out[(size_t(y + p.dest_y) * p.dest_w + col + p.dest_x) * Moments + c] = v;
}

__global__ void posterior(const half* raw, const float* mean, const float* std,
        const float* noise, float* out, size_t area) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= area * Latent) return;
    const int c = i / area;
    const size_t j = (i % area) * Moments + c;
    float value = f(raw[j]);
    if (noise) {
        const float lv = fminf(20.f, fmaxf(-30.f, f(raw[j + Latent])));
        value = fmaf(expf(lv * 0.5f), noise[i], value);
    }
    out[i] = (value - mean[c]) / std[c];
}

size_t grid(size_t n) { return (n + Threads - 1) / Threads; }
}  // namespace

extern "C" int ampweave_h3_encode_tile(cudaStream_t s, const float* input, half* out,
        int width, int y, int x, int tile_h, int tile_w) {
    const size_t n = size_t(tile_h) * tile_w * 3;
    image_tile<<<grid(n), Threads, 0, s>>>(input, out, width, y, x, tile_w, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_encode_norm(cudaStream_t s, const half* x, const half* scale,
        const half* bias, half* out, int rows, int channels) {
    normalize<<<Groups, Threads, 0, s>>>(x, scale, bias, out, rows, channels);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_encode_columns(cudaStream_t s, const half* x, half* o,
        int h, int w, int channels, int stride, int first, int rows) {
    const size_t n = size_t(rows) * channels * 9;
    columns<<<grid(n), Threads, 0, s>>>(x, o, h, w, channels, stride, first, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_encode_residual(cudaStream_t s, half* x, const half* residual, size_t n) {
    add<<<grid(n), Threads, 0, s>>>(x, residual, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_encode_bias(cudaStream_t s, half* x, const half* bias,
        size_t n, int channels) {
    add_bias<<<grid(n), Threads, 0, s>>>(x, bias, n, channels);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_encode_stitch(cudaStream_t s, const half* x, const half* top,
        const half* left, half* out, const Stitch* p) {
    const size_t n = size_t(p->keep_h) * p->keep_w * Moments;
    stitch<<<grid(n), Threads, 0, s>>>(x, top, left, out, *p, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_encode_posterior(cudaStream_t s, const half* raw,
        const float* mean, const float* std, const float* noise, float* out, size_t area) {
    posterior<<<grid(area * Latent), Threads, 0, s>>>(raw, mean, std, noise, out, area);
    return cudaPeekAtLastError();
}
