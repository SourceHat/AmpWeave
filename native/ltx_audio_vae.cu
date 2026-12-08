#include <cuda_runtime.h>

namespace {
constexpr int Threads = 128;

struct Shape {
    int time, bins, channels;
};

size_t blocks(size_t n) { return (n + Threads - 1) / Threads; }

__global__ void ingress(const float* x, const float* mean, const float* stddev,
        float* out, Shape s, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t c = i % s.channels, row = i / s.channels;
    const size_t f = row % s.bins, stat = c * s.bins + f;
    const size_t source = c * s.time * s.bins + row;
    out[i] = __fmul_rn(x[source], stddev[stat]) + mean[stat];
}

template<bool Up>
__global__ void columns(const float* x, float* dst, Shape s, int first, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t c = i % s.channels, slot = i / s.channels;
    const int tap = slot % 9, row = first + slot / 9, width = s.bins * (Up ? 2 : 1);
    // The causal upsample drops the first time row after the convolution.
    int t = row / width + int(Up) + tap / 3 - 2;
    int f = row % width + tap % 3 - 1;
    if (t < 0 || f < 0 || f >= width) {
        dst[i] = 0.f;
    } else {
        if (Up) { t /= 2; f /= 2; }
        dst[i] = x[(size_t(t) * s.bins + f) * s.channels + c];
    }
}

__global__ void norm_silu(const float* in, float* out, int width) {
    const float* row = in + size_t(blockIdx.x) * width;
    float* dst = out + size_t(blockIdx.x) * width;
    float v = 0.f;
    for (int c = threadIdx.x; c < width; c += Threads) v = fmaf(row[c], row[c], v);
    for (int stride = 16; stride; stride /= 2) v += __shfl_down_sync(0xffffffff, v, stride);
    __shared__ float sums[Threads / 32];
    if (!(threadIdx.x & 31)) sums[threadIdx.x / 32] = v;
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < Threads / 32; ++i) sum += sums[i];
    const float inverse = rsqrtf(sum / float(width) + 1.e-6f);
    for (int c = threadIdx.x; c < width; c += Threads) {
        const float y = row[c] * inverse;
        dst[c] = y / (1.f + expf(-y));
    }
}

__global__ void merge(float* out, const float* bias, const float* residual, int width, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float affine = out[i] + bias[i % width];
    out[i] = residual ? affine + residual[i] : affine;
}

__global__ void vocoder_pack(const float* mel, float* packed, int bins, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        packed[i] = mel[(i / (2 * bins) * bins + i % bins) * 2 + i / bins % 2];
}

__global__ void analysis_columns(const float* pcm, float* columns, int samples, int fft,
        int hop, int first, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = first + i / fft, offset = int(i % fft);
    const int t = (row / 2 + 1) * hop - fft + offset;
    columns[i] = t >= 0 && t < samples ? pcm[2 * size_t(t) + (row & 1)] : 0.f;
}

__global__ void magnitude(const float* spec, float* energy, int bins, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t from = i + i / bins * bins;
    const float re = spec[from], im = spec[from + bins];
    energy[i] = sqrtf(__fmul_rn(re, re) + __fmul_rn(im, im));
}

__global__ void log_mel(float* mel, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) mel[i] = logf(fmaxf(mel[i], 1.e-5f));
}

__global__ void bandwidth_skip(const float* low, const float* residual, const float* hann,
        float* out, int samples, int padded, int ratio, int wing, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = int(i / 2) + 2 * wing * ratio;
    const int taps = 2 * wing * ratio + 1, c = i & 1;
    float skip = 0.f;
    for (int k = t % ratio; k < taps; k += ratio) {
        const int j = min(max((t - k) / ratio - wing, 0), padded - 1);
        if (j < samples) skip = fmaf(low[2 * size_t(j) + c], hann[k], skip);
    }
    out[i] = fminf(1.f, fmaxf(-1.f, __fmul_rn(skip, float(ratio)) + residual[i]));
}
}

extern "C" int ampweave_ltx_audio_ingress(cudaStream_t stream, const float* x,
        const float* mean, const float* stddev, float* out, Shape shape) {
    const size_t n = size_t(shape.time) * shape.bins * shape.channels;
    ingress<<<blocks(n), Threads, 0, stream>>>(x, mean, stddev, out, shape, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_audio_columns(cudaStream_t stream, const float* x,
        float* out, Shape shape, int first, int rows, bool up) {
    const size_t n = size_t(rows) * shape.channels * 9;
    if (up) columns<true><<<blocks(n), Threads, 0, stream>>>(x, out, shape, first, n);
    else columns<false><<<blocks(n), Threads, 0, stream>>>(x, out, shape, first, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_audio_norm_silu(cudaStream_t stream, const float* x,
        float* out, int rows, int width) {
    norm_silu<<<rows, Threads, 0, stream>>>(x, out, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_audio_merge(cudaStream_t stream, float* x,
        const float* bias, const float* residual, int width, size_t count) {
    merge<<<blocks(count), Threads, 0, stream>>>(x, bias, residual, width, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_audio_vocoder_pack(cudaStream_t s, const float* in, float* out,
        int bins, size_t count) {
    vocoder_pack<<<blocks(count), Threads, 0, s>>>(in, out, bins, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_bwe_columns(cudaStream_t s, const float* pcm, float* columns,
        int samples, int fft, int hop, int first, int rows) {
    const size_t count = size_t(rows) * fft;
    analysis_columns<<<blocks(count), Threads, 0, s>>>(pcm, columns, samples, fft, hop, first, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_bwe_magnitude(cudaStream_t s, const float* spectrum,
        float* energy, int bins, size_t count) {
    magnitude<<<blocks(count), Threads, 0, s>>>(spectrum, energy, bins, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_bwe_log(cudaStream_t s, float* mel, size_t count) {
    log_mel<<<blocks(count), Threads, 0, s>>>(mel, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_bwe_skip(cudaStream_t s, const float* low, const float* residual,
        const float* hann, float* out, int samples, int padded, int ratio, int wing, size_t count) {
    bandwidth_skip<<<blocks(count), Threads, 0, s>>>(low, residual, hann, out, samples, padded, ratio, wing, count);
    return cudaPeekAtLastError();
}
