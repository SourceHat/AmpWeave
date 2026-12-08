#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>

namespace {
using Bf = __nv_bfloat16;
namespace mma = nvcuda::wmma;
constexpr int Head = 64, QuerySide = 4, Queries = 16, Keys = 16, Threads = 128;

struct Grid {
    int t, h, w;
    __host__ __device__ int rows() const { return t * h * w; }
};

struct Rotary {
    int pairs[3], offsets[3];
};

__device__ float f32(Bf x) { return __bfloat162float(x); }
__device__ Bf bf(float x) { return __float2bfloat16_rn(x); }
__device__ float narrow(float x) { return f32(bf(x)); }

__device__ int start(int pos, int span, int window) {
    return min(max(pos - window / 2, 0), span - window);
}

__device__ float sum_warp(float x) {
    for (int s = 16; s; s >>= 1) x += __shfl_down_sync(0xffffffff, x, s);
    return __shfl_sync(0xffffffff, x, 0);
}

__global__ void latent(const float* x, const Bf* mean, const Bf* stddev, Bf* out,
        Grid in, int channels, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int plane = in.h * in.w;
    const size_t row = i / channels;
    const size_t c = i % channels;
    const size_t from = c * in.rows() + min(row / plane, size_t(in.t - 1)) * plane + row % plane;
    out[i] = bf(narrow(narrow(x[from]) * f32(stddev[c])) + f32(mean[c]));
}

__global__ void prepare_qkv(const Bf* source, const Bf* q_weight, const Bf* k_weight,
        const float2* freq, Bf* qkv, Grid grid, Rotary rot, int heads, int first, int length) {
    const int group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (group >= length * heads) return;
    const int local = group / heads, row = first + local, head = group % heads;
    const int pair = threadIdx.x % 32, i = pair * 2;
    const int width = heads * Head;
    const int coordinate[] = {row / (grid.h * grid.w), row / grid.w % grid.h, row % grid.w};
    int axis = 0, band = pair;
    for (; axis < 2 && band >= rot.pairs[axis]; ++axis) band -= rot.pairs[axis];
    const float2 cs = freq[rot.offsets[axis] + coordinate[axis] * rot.pairs[axis] + band];
    const Bf* from = source + size_t(local) * 3 * width + head * Head + i;
    Bf* out = qkv + size_t(row) * width + head * Head + i;
    const size_t plane = size_t(grid.rows()) * width;
    #pragma unroll
    for (int kind = 0; kind < 2; ++kind) {
        float a = f32(from[kind * width]), b = f32(from[kind * width + 1]);
        const float inv = rsqrtf(sum_warp(fmaf(a, a, b * b)) / float(Head) + 1.e-6f);
        const Bf* scale = kind ? k_weight : q_weight;
        const float gain = kind ? 1.f : 0.125f;
        a = narrow((a * inv) * narrow(f32(scale[i]) * gain));
        b = narrow((b * inv) * narrow(f32(scale[i + 1]) * gain));
        out[kind * plane] = bf(fmaf(-b, cs.y, __fmul_rn(a, cs.x)));
        out[kind * plane + 1] = bf(fmaf(a, cs.y, __fmul_rn(b, cs.x)));
    }
    out[2 * plane] = from[2 * width];
    out[2 * plane + 1] = from[2 * width + 1];
}

// Share the window union across a 4 by 4 query patch. Keep the softmax
// boundary at each key row: mixing rows changes the rounded BF16 P.V.
__global__ void neighborhoods(const Bf* packed, Bf* output, Grid shape, Grid window, int heads) {
    const int tx = (shape.w + QuerySide - 1) / QuerySide, ty = (shape.h + QuerySide - 1) / QuerySide;
    const int t = blockIdx.x / (tx * ty), h = blockIdx.x / tx % ty * QuerySide, w = blockIdx.x % tx * QuerySide;
    const int t0 = start(t, shape.t, window.t);
    const int h0 = start(h, shape.h, window.h), w0 = start(w, shape.w, window.w);
    const int hs = start(min(h + QuerySide - 1, shape.h - 1), shape.h, window.h) + window.h - h0;
    const int ws = start(min(w + QuerySide - 1, shape.w - 1), shape.w, window.w) + window.w - w0;
    const int slices = (ws + Keys - 1) / Keys, tiles = window.t * hs * slices, head = blockIdx.y;
    const int thread = threadIdx.x, warp = thread / 32, width = heads * Head;
    const size_t plane = size_t(shape.rows()) * width;
    __shared__ __align__(32) Bf q[Queries * Head], k[Keys * Head], v[Keys * Head], prob[Queries * Keys];
    __shared__ __align__(32) float score[Queries * Keys], out[Queries * Head];
    __shared__ float maximum[Queries], denom[Queries], factor[Queries];

    const int qrow = thread / (Head / 8), dim = thread % (Head / 8) * 8;
    const int yq = h + qrow / QuerySide, xq = w + qrow % QuerySide;
    const size_t row = (size_t(t) * shape.h + yq) * shape.w + xq;
    const uint4 zeros = make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(q)[thread] = yq < shape.h && xq < shape.w
        ? *reinterpret_cast<const uint4*>(packed + row * width + head * Head + dim) : zeros;
    if (thread < Queries) {
        maximum[thread] = -CUDART_INF_F;
        denom[thread] = 0.f;
    }
    for (int i = thread; i < Queries * Head; i += Threads) out[i] = 0.f;
    __syncthreads();

    const int qi = thread / 8, rank = thread % 8;
    const int yl = start(min(h + qi / QuerySide, shape.h - 1), shape.h, window.h);
    const int xl = start(min(w + qi % QuerySide, shape.w - 1), shape.w, window.w);
    for (int tile = 0; tile < tiles; ++tile) {
        const int y = h0 + tile / slices % hs, x = w0 + tile % slices * Keys;
        const int count = min(Keys, w0 + ws - x);
        const size_t base = (size_t(t0 + tile / (hs * slices)) * shape.h + y) * shape.w + x;
        for (int i = thread; i < Keys * Head / 8; i += Threads) {
            const int key = i / (Head / 8), col = i % (Head / 8) * 8;
            if (key < count) {
                const Bf* source = packed + (base + key) * width + head * Head + col;
                reinterpret_cast<uint4*>(k)[i] = *reinterpret_cast<const uint4*>(source + plane);
                reinterpret_cast<uint4*>(v)[i] = *reinterpret_cast<const uint4*>(source + 2 * plane);
            } else {
                reinterpret_cast<uint4*>(k)[i] = zeros;
                reinterpret_cast<uint4*>(v)[i] = zeros;
            }
        }
        __syncthreads();
        mma::fragment<mma::accumulator, 16, 16, 16, float> accum;
        if (!warp) {
            mma::fill_fragment(accum, 0.f);
            #pragma unroll
            for (int d = 0; d < Head; d += 16) {
                mma::fragment<mma::matrix_a, 16, 16, 16, Bf, mma::row_major> a;
                mma::fragment<mma::matrix_b, 16, 16, 16, Bf, mma::col_major> b;
                mma::load_matrix_sync(a, q + d, Head);
                mma::load_matrix_sync(b, k + d, Head);
                mma::mma_sync(accum, a, b, accum);
            }
            mma::store_matrix_sync(score, accum, Keys, mma::mem_row_major);
        }
        __syncthreads();

        float local[Keys / 8];
        float next = maximum[qi];
        #pragma unroll
        for (int i = 0; i < Keys / 8; ++i) {
            const int key = rank + 8 * i;
            const bool allowed = key < count && y >= yl && y < yl + window.h
                && x + key >= xl && x + key < xl + window.w;
            local[i] = allowed ? score[qi * Keys + key] : -CUDART_INF_F;
            next = fmaxf(next, local[i]);
        }
        for (int d = 4; d; d >>= 1) next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, d, 8));
        const float carry = isfinite(next) ? __expf(maximum[qi] - next) : 0.f;
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < Keys / 8; ++i) {
            const float p = isfinite(next) ? __expf(local[i] - next) : 0.f;
            prob[qi * Keys + rank + 8 * i] = bf(p);
            sum += p;
        }
        for (int d = 4; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d, 8);
        if (!rank) {
            factor[qi] = carry;
            denom[qi] = fmaf(denom[qi], carry, sum);
            maximum[qi] = next;
        }
        __syncthreads();
        for (int i = thread; i < Queries * Head; i += Threads) out[i] *= factor[i / Head];
        __syncthreads();
        mma::load_matrix_sync(accum, out + warp * 16, Head, mma::mem_row_major);
        mma::fragment<mma::matrix_a, 16, 16, 16, Bf, mma::row_major> a;
        mma::fragment<mma::matrix_b, 16, 16, 16, Bf, mma::row_major> b;
        mma::load_matrix_sync(a, prob, Keys);
        mma::load_matrix_sync(b, v + warp * 16, Head);
        mma::mma_sync(accum, a, b, accum);
        mma::store_matrix_sync(out + warp * 16, accum, Head, mma::mem_row_major);
        __syncthreads();
    }
    for (int i = thread; i < Queries * Head; i += Threads) {
        const int qr = i / Head, y = h + qr / QuerySide, x = w + qr % QuerySide;
        if (y < shape.h && x < shape.w) {
            const size_t row = (size_t(t) * shape.h + y) * shape.w + x;
            output[row * width + head * Head + i % Head] = bf(out[i] / denom[qr]);
        }
    }
}

__global__ void swiglu(Bf* gate, const Bf* up, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float x = f32(gate[i]);
        gate[i] = bf(narrow(x / (1.f + expf(-x))) * f32(up[i]));
    }
}

__global__ void shuffle(const Bf* proj, Bf* out, Grid source, Grid target, Grid stride,
        int channels, int first, int omit, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int mult = stride.rows();
    const int row = first + i / (channels * mult), phase = i % mult;
    const int t = row / (source.h * source.w) * stride.t + phase / (stride.h * stride.w) - omit;
    if (t < 0 || t >= target.t) return;
    const int y = row / source.w % source.h * stride.h + phase / stride.w % stride.h;
    const int x = row % source.w * stride.w + phase % stride.w;
    const size_t node = (size_t(t) * target.h + y) * target.w + x;
    out[node * channels + i / mult % channels] = proj[i];
}

template<bool Inverse>
__global__ void pixel_patch(const Bf* in, Bf* out, Grid grid, int patch, int channels,
        int first, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t area = size_t(patch) * patch;
    const int row = first + i / (channels * area), channel = i / area % channels;
    // The decoder orders each channel's patch columns before its rows.
    const int phase = i % area;
    const size_t y = size_t(row / grid.w) * patch + phase % patch;
    const size_t x = size_t(row % grid.w) * patch + phase / patch;
    const size_t pixel = y * grid.w * patch + x;
    if constexpr (Inverse) out[pixel * channels + channel] = in[i];
    else out[i] = in[size_t(channel) * grid.rows() * area + pixel];
}

size_t blocks(size_t count) { return (count + 255) / 256; }
}

extern "C" int ampweave_ltx_vae_latent(cudaStream_t s, const float* x, const Bf* mean, const Bf* stddev,
        Bf* out, Grid source, Grid target, int channels) {
    const size_t count = size_t(target.rows()) * channels;
    latent<<<blocks(count), 256, 0, s>>>(x, mean, stddev, out, source, channels, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_vae_qkv(cudaStream_t s, const Bf* source, const Bf* q_weight, const Bf* k_weight,
        const float2* freq, Bf* qkv, Grid grid, Rotary rot, int heads, int first, int length) {
    prepare_qkv<<<(size_t(length) * heads + 3) / 4, 128, 0, s>>>(source, q_weight, k_weight, freq, qkv, grid, rot, heads, first, length);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_vae_attention(cudaStream_t s, const Bf* qkv, Bf* out,
        Grid grid, Grid window, int heads) {
    const dim3 tiles(grid.t * ((grid.h + 3) / 4) * ((grid.w + 3) / 4), heads);
    neighborhoods<<<tiles, Threads, 0, s>>>(qkv, out, grid, window, heads);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_vae_swiglu(cudaStream_t s, Bf* gate, const Bf* up, size_t count) {
    swiglu<<<blocks(count), 256, 0, s>>>(gate, up, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_vae_shuffle(cudaStream_t s, const Bf* proj, Bf* out,
        Grid source, Grid target, Grid stride, int channels, int first, int rows, int omit) {
    const size_t count = size_t(rows) * channels * stride.rows();
    shuffle<<<blocks(count), 256, 0, s>>>(proj, out, source, target, stride, channels, first, omit, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_vae_patch_pixels(cudaStream_t s, const Bf* in, Bf* out,
        Grid grid, int patch, int channels, int first, int rows, bool inverse) {
    const size_t count = size_t(rows) * channels * patch * patch;
    if (inverse) pixel_patch<true><<<blocks(count), 256, 0, s>>>(in, out, grid, patch, channels, first, count);
    else pixel_patch<false><<<blocks(count), 256, 0, s>>>(in, out, grid, patch, channels, first, count);
    return cudaPeekAtLastError();
}
