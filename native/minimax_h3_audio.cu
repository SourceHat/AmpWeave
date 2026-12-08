#include <cuda_runtime.h>

namespace {
constexpr int Threads = 256, Latent = 32, Taps = 12;

__global__ void input(const float* stereo, const float* mean, const float* std,
        float* out, int frames, int channel) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frames * Latent) return;
    const int c = i % Latent, t = i / Latent;
    out[i] = __fadd_rn(stereo[(c * 2 + channel) * frames + t] * std[c], mean[c]);
}

__global__ void columns(const float* x, float* col, int channels, int extent,
        int first, int taps, int dilation, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i % channels, tap = i / channels % taps;
    const int time = first + int(i / channels / taps) + (tap - taps / 2) * dilation;
    col[i] = (time >= 0 && time < extent) ? x[size_t(time) * channels + c] : 0.f;
}

__global__ void bias_add(float* x, const float* bias, int channels, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += bias[i % channels];
}

// The dense product contains a column for each output channel and kernel
// tap. Gather the columns that land on this output phase.
__global__ void transpose_conv(const float* product, const float* bias, float* out,
        int channels, int frames, int stride, int taps, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i % channels, at = i / channels + (taps - stride) / 2;
    float value = 0.f;
    for (int tap = at % stride; tap < taps; tap += stride) {
        const int t = (at - tap) / stride;
        if (t >= 0 && t < frames)
            value += product[(size_t(t) * taps + tap) * channels + c];
    }
    out[i] = value + bias[c];
}

__global__ void snake_up(const float* x, const float* filter, const float* alpha,
        const float* inverse_beta, float* up, int width, int frames, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i % width, padded = i / width + 5;
    float sum = 0.f;
    for (int tap = padded & 1; tap < Taps; tap += 2) {
        const int at = min(max((padded - tap) / 2, 0), frames - 1);
        sum = fmaf(x[size_t(at) * width + c], filter[tap], sum);
    }
    const float value = 2.f * sum;
    const float s = sinf(value * alpha[c]);
    up[i] = __fadd_rn((s * s) * inverse_beta[c], value);
}

__global__ void lowpass(const float* up, const float* filter, float* x,
        int width, int frames, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i % width, base = 2 * int(i / width) - 5;
    float value = 0.f;
    #pragma unroll
    for (int tap = 0; tap < Taps; ++tap) {
        const int at = min(max(base + tap, 0), 2 * frames - 1);
        value = fmaf(up[size_t(at) * width + c], filter[tap], value);
    }
    x[i] = value;
}

__global__ void finish(float* x, size_t n, float scale, bool clamp) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float level = x[i] * scale;
        x[i] = clamp ? fmaxf(-1.f, fminf(1.f, level)) : level;
    }
}

size_t grid(size_t n) { return (n + Threads - 1) / Threads; }
}  // namespace

extern "C" int ampweave_h3_audio_input(cudaStream_t s, const float* z, const float* mean,
        const float* std, float* out, int frames, int channel) {
    input<<<grid(size_t(frames) * Latent), Threads, 0, s>>>(z, mean, std, out, frames, channel);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_audio_columns(cudaStream_t s, const float* x, float* col,
        int channels, int extent, int first, int taps, int dilation, int rows) {
    const size_t n = size_t(rows) * taps * channels;
    columns<<<grid(n), Threads, 0, s>>>(x, col, channels, extent, first, taps, dilation, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_audio_bias(cudaStream_t s, float* x, const float* bias,
        int channels, size_t n) {
    bias_add<<<grid(n), Threads, 0, s>>>(x, bias, channels, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_audio_upsample(cudaStream_t s, const float* product,
        const float* bias, float* out, int channels, int frames, int stride, int taps) {
    const size_t n = size_t(frames) * stride * channels;
    transpose_conv<<<grid(n), Threads, 0, s>>>(product, bias, out, channels, frames, stride, taps, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_audio_activate(cudaStream_t s, const float* x, const float* up_filter,
        const float* down_filter, const float* alpha, const float* inverse_beta,
        float* scratch, float* out, int width, int frames) {
    const size_t n = size_t(width) * frames;
    snake_up<<<grid(2 * n), Threads, 0, s>>>(
        x, up_filter, alpha, inverse_beta, scratch, width, frames, 2 * n);
    const auto rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    lowpass<<<grid(n), Threads, 0, s>>>(scratch, down_filter, out, width, frames, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_vocoder_finish(cudaStream_t s, float* x, size_t n, float scale, bool clamp) {
    finish<<<grid(n), Threads, 0, s>>>(x, n, scale, clamp);
    return cudaPeekAtLastError();
}
