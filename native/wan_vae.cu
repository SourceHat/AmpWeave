#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using Bf = nv_bfloat16;
constexpr int Threads = 256;

struct Conv {
    int frames, history, height, width, input, output, time, side, spatial, tile, time_stride;
};

size_t blocks(size_t n) { return (n + Threads - 1) / Threads; }
__device__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template<int Pack>
__global__ void columns(const Bf* x, const Bf* past, Bf* out, Conv a, int oh, int ow,
        int first, int taps, int skip, size_t count) {
    const size_t i = (size_t(blockIdx.x) * Threads + threadIdx.x) * Pack;
    if (i >= count) return;
    const int c = i % a.input;
    const int tap = i / a.input % taps + skip;
    const int row = first + i / (a.input * taps);
    const int square = a.side * a.side;
    const int time_left = a.time_stride == 1 ? a.time - 1 : a.history;
    const int t = row / (oh * ow) * a.time_stride + tap / square - time_left;
    const int upscale = a.spatial == 1 ? 2 : 1;
    const int stride = a.spatial == 2 ? 2 : 1;
    const int pad = a.spatial == 2 ? 0 : a.side / 2;
    const int y = row / ow % oh * stride + tap % square / a.side - pad;
    const int z = row % ow * stride + tap % a.side - pad;
    const Bf* source = nullptr;
    if (t >= -a.history && t < a.frames && y >= 0 && z >= 0 &&
        y < upscale * a.height && z < upscale * a.width) {
        const size_t f = t < 0 ? t + a.history : t;
        source = (t < 0 ? past : x) +
            ((f * a.height + y / upscale) * a.width + z / upscale) * a.input + c;
    }
    if constexpr (Pack == 8) {
        reinterpret_cast<uint4*>(out + i)[0] =
            source ? reinterpret_cast<const uint4*>(source)[0] : make_uint4(0, 0, 0, 0);
    } else out[i] = source ? source[0] : __ushort_as_bfloat16(0);
}

__global__ void bias_round(const float* acc, const Bf* bias, Bf* out, int width, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count)
        out[i] = __float2bfloat16_rn(round_bf(acc[i]) + __bfloat162float(bias[i % width]));
}

__device__ float warp_sum(float x) {
    for (int n = 16; n; n /= 2) x += __shfl_down_sync(0xffffffffu, x, n);
    return x;
}

__global__ void normalize(const Bf* input, const Bf* gamma, Bf* out, int c, float scale, bool silu) {
    __shared__ float partial[Threads / 32];
    __shared__ float norm;
    const size_t start = size_t(blockIdx.x) * c;
    float sum = 0.f;
    for (int i = threadIdx.x; i < c; i += Threads) {
        const float x = __bfloat162float(input[start + i]);
        sum = fmaf(x, x, sum);
    }
    sum = warp_sum(sum);
    if (!(threadIdx.x % 32)) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (!threadIdx.x) {
        for (int i = 1; i < Threads / 32; ++i) sum += partial[i];
        norm = fmaxf(round_bf(sqrtf(sum)), round_bf(1.e-12f));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < c; i += Threads) {
        float y = round_bf(__bfloat162float(input[start + i]) / norm);
        y = round_bf(round_bf(y * scale) * __bfloat162float(gamma[i]));
        if (silu) y /= 1.f + expf(-y);
        out[start + i] = __float2bfloat16_rn(y);
    }
}

__global__ void latent_words(const float* latent, Bf* out, int total, int first, int c,
        size_t plane, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    const size_t pos = i / c;
    const size_t frame = first + pos / plane;
    out[i] = __float2bfloat16_rn(latent[(size_t(i % c) * total + frame) * plane + pos % plane]);
}

__global__ void interleave(const Bf* phases, Bf* out, int c, size_t plane, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    const size_t t = i / (c * plane);
    const size_t pixel = i / c % plane;
    out[i] = phases[((t / 2 * plane + pixel) * 2 + t % 2) * c + i % c];
}

__global__ void rgb_ingress(const float* rgb, Bf* out, int first, int height, int width,
        int crop_h, int crop_w, bool pad_still, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    const size_t pixel = i / 3;
    const size_t frame = first + pixel / (size_t(crop_h) * crop_w);
    if (pad_still && (!rgb || frame != 0)) {
        out[i] = __ushort_as_bfloat16(0);
        return;
    }
    const int y = pixel / crop_w % crop_h + (height - crop_h) / 2;
    const int x = pixel % crop_w + (width - crop_w) / 2;
    const float v = rgb[((frame * height + y) * width + x) * 3 + i % 3];
    out[i] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(v, 2.f), 1.f));
}

__global__ void collect_mean(const Bf* moments, float* out, int frames,
        int first, int c, size_t plane, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    const size_t channel = i % c, pos = i / c;
    out[(channel * frames + first + pos / plane) * plane + pos % plane] =
        __bfloat162float(moments[2 * (i - channel) + channel]);
}
}

extern "C" int ampweave_wan_vae_conv(cudaStream_t stream, cublasHandle_t h, const Bf* x,
        const Bf* past, const Bf* weights, const Bf* bias, Bf* out, Bf* col, float* acc,
        const Conv* s) {
    if (!stream || !h || !x || !weights || !bias || !out || !col || !acc || !s)
        return cudaErrorInvalidValue;
    const auto a = *s;
    if (a.frames < 1 || a.history < 0 || a.history >= a.time || (a.history && !past) ||
        a.height < 1 || a.width < 1 || a.input < 1 || a.output < 1 || a.tile < 1 ||
        (a.time != 1 && a.time != 3) || (a.side != 1 && a.side != 3) ||
        a.spatial < 0 || a.spatial > 2 || (a.spatial && a.side != 3) ||
        (a.time_stride != 1 && (a.time_stride != 2 || a.history != 1 ||
            a.time != 3 || a.frames < 2 || a.side != 1)))
        return cudaErrorInvalidValue;
    const int oh = a.spatial == 1 ? 2 * a.height : a.spatial == 2 ? a.height / 2 : a.height;
    const int ow = a.spatial == 1 ? 2 * a.width : a.spatial == 2 ? a.width / 2 : a.width;
    const int time_out = a.time_stride == 1 ? a.frames : (a.frames + a.history - a.time) / 2 + 1;
    const int rows = time_out * oh * ow;
    const int side = a.side * a.side;
    const int skip = (!a.history && a.frames == 1) ? (a.time - 1) * side : 0;
    const int taps = a.time * side - skip;
    const int k = a.input * taps, full_k = a.input * a.time * side;
    constexpr float one = 1.f, zero = 0.f;
    weights += skip * a.input;
    for (int at = 0; at < rows;) {
        const int m = min(rows - at, a.tile);
        const Bf* values = taps == 1 ? x + size_t(at) * a.input : col;
        if (taps != 1) {
            const size_t count = size_t(m) * k;
            if (a.input % 8 == 0)
                columns<8><<<blocks(count / 8), Threads, 0, stream>>>(
                    x, past, col, a, oh, ow, at, taps, skip, count);
            else columns<1><<<blocks(count), Threads, 0, stream>>>(
                x, past, col, a, oh, ow, at, taps, skip, count);
        }
        auto rc = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, a.output, m, k, &one,
            weights, CUDA_R_16BF, full_k, values, CUDA_R_16BF, k, &zero,
            acc, CUDA_R_32F, a.output, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) return -300 - int(rc);
        const size_t n = size_t(m) * a.output;
        bias_round<<<blocks(n), Threads, 0, stream>>>(acc, bias, out + size_t(at) * a.output, a.output, n);
        at += m;
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_vae_norm(cudaStream_t stream, const Bf* x, const Bf* gamma, Bf* out,
        int rows, int channels, bool silu) {
    if (!stream || !x || !gamma || !out || rows < 1 || channels < 1) return cudaErrorInvalidValue;
    normalize<<<rows, Threads, 0, stream>>>(x, gamma, out, channels, sqrtf(float(channels)), silu);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_vae_ingress(cudaStream_t stream, const float* x, Bf* out,
        int total, int first, int frames, int channels, size_t plane) {
    if (!stream || !x || !out || total < 1 || first < 0 || frames < 1 ||
        first + frames > total || channels < 1 || !plane) return cudaErrorInvalidValue;
    const size_t n = size_t(frames) * plane * channels;
    latent_words<<<blocks(n), Threads, 0, stream>>>(x, out, total, first, channels, plane, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_vae_time_shuffle(cudaStream_t stream, const Bf* x, Bf* out,
        int frames, int channels, size_t plane) {
    if (!stream || !x || !out || frames < 1 || channels < 1 || !plane)
        return cudaErrorInvalidValue;
    const size_t n = size_t(frames) * 2 * plane * channels;
    interleave<<<blocks(n), Threads, 0, stream>>>(x, out, channels, plane, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_vae_rgb_ingress(cudaStream_t stream, const float* x, Bf* out,
        int first, int frames, int height, int width, int crop_h, int crop_w, bool pad_still) {
    if (!stream || (!x && !pad_still) || !out || first < 0 || frames < 1 ||
        crop_h < 1 || crop_w < 1 || crop_h > height || crop_w > width)
        return cudaErrorInvalidValue;
    const size_t count = size_t(frames) * crop_h * crop_w * 3;
    rgb_ingress<<<blocks(count), Threads, 0, stream>>>(
        x, out, first, height, width, crop_h, crop_w, pad_still, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_vae_collect_mean(cudaStream_t stream, const Bf* moments, float* out,
        int total, int first, int frames, int channels, size_t plane) {
    if (!stream || !moments || !out || first < 0 || frames < 1 ||
        first + frames > total || channels < 1 || !plane)
        return cudaErrorInvalidValue;
    const size_t count = size_t(frames) * plane * channels;
    collect_mean<<<blocks(count), Threads, 0, stream>>>(
        moments, out, total, first, channels, plane, count);
    return cudaPeekAtLastError();
}
