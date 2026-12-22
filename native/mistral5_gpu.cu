#include "abi.h"
#include <cuda_fp16.h>
#include <math_constants.h>

namespace {
constexpr int Threads = 256;

__device__ float warp_sum(float value) {
    for (int delta = 16; delta; delta >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, delta);
    return value;
}

__device__ float block_sum(float value, float* partial) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    value = warp_sum(value);
    if (lane == 0) partial[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < (blockDim.x >> 5) ? partial[lane] : 0.0f;
        value = warp_sum(value);
        if (lane == 0) partial[0] = value;
    }
    __syncthreads();
    return partial[0];
}

__global__ void wide_read_rms(float* out, const float* residual, const float* read,
                              const float* norm, int hidden, int streams, float eps) {
    __shared__ float weights[8];
    __shared__ float partial[8];
    if (threadIdx.x < streams) weights[threadIdx.x] = 1.0f / (1.0f + expf(-read[threadIdx.x]));
    __syncthreads();
    float sum = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float value = 0.0f;
        for (int stream = 0; stream < streams; ++stream)
            value += weights[stream] * residual[stream * hidden + d];
        out[d] = value;
        sum = fmaf(value, value, sum);
    }
    const float inverse = rsqrtf(block_sum(sum, partial) / float(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x)
        out[d] *= inverse * norm[d];
}

__global__ void wide_write(float* residual, const float* value, const float* extra,
                           const float* write, const float* retain, int hidden,
                           int streams, float max_forget) {
    __shared__ float gain[8];
    __shared__ float keep[8];
    if (threadIdx.x < streams) {
        gain[threadIdx.x] = 2.0f / (1.0f + expf(-write[threadIdx.x]));
        keep[threadIdx.x] = 1.0f - max_forget / (1.0f + expf(retain[threadIdx.x]));
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float update = value[d] + (extra ? extra[d] : 0.0f);
        for (int stream = 0; stream < streams; ++stream) {
            float* dst = residual + stream * hidden + d;
            *dst = keep[stream] * *dst + gain[stream] * update;
        }
    }
}

__global__ void rms_f32(float* out, const float* x, const float* weight, int width, float eps) {
    __shared__ float partial[8];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum = fmaf(x[i], x[i], sum);
    const float inverse = rsqrtf(block_sum(sum, partial) / float(width) + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        out[i] = x[i] * inverse * weight[i];
}

__global__ void sqrelu(float* values, int count, float clamp) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        float value = values[i];
        if (clamp > 0.0f) value = clamp * tanhf(value / clamp);
        values[i] = value > 0.0f ? value * value : 0.0f;
    }
}

__global__ void conv1d_silu(float* out, float* history, const float* input,
                            const float* weights, int channels, int taps) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int history_taps = taps - 1;
    float value = weights[history_taps * channels + channel] * input[channel];
    for (int t = 0; t < history_taps; ++t)
        value += weights[t * channels + channel] * history[t * channels + channel];
    out[channel] = value / (1.0f + expf(-value));
    if (history_taps > 0) {
        for (int t = 0; t + 1 < history_taps; ++t)
            history[t * channels + channel] = history[(t + 1) * channels + channel];
        history[(history_taps - 1) * channels + channel] = input[channel];
    }
}
}

extern "C" int ampweave_mistral5_wide_read_rms(cudaStream_t stream, float* out,
    const float* residual, const float* read, const float* norm, int hidden, int streams, float eps) {
    if (!stream || !out || !residual || !read || !norm || hidden < 1 || streams < 1 || streams > 8)
        return cudaErrorInvalidValue;
    wide_read_rms<<<1, Threads, 0, stream>>>(out, residual, read, norm, hidden, streams, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_wide_write(cudaStream_t stream, float* residual,
    const float* value, const float* extra, const float* write, const float* retain,
    int hidden, int streams, float max_forget) {
    if (!stream || !residual || !value || !write || !retain || hidden < 1 || streams < 1 || streams > 8)
        return cudaErrorInvalidValue;
    wide_write<<<1, Threads, 0, stream>>>(residual, value, extra, write, retain,
        hidden, streams, max_forget);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_rms_f32(cudaStream_t stream, float* out,
    const float* x, const float* weight, int width, float eps) {
    if (!stream || !out || !x || !weight || width < 1)
        return cudaErrorInvalidValue;
    rms_f32<<<1, Threads, 0, stream>>>(out, x, weight, width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_sqrelu(cudaStream_t stream, float* values,
    int count, float clamp) {
    if (!stream || !values || count < 1)
        return cudaErrorInvalidValue;
    sqrelu<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(values, count, clamp);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_conv1d_silu(cudaStream_t stream, float* out,
    float* history, const float* input, const float* weights, int channels, int taps) {
    if (!stream || !out || !history || !input || !weights || channels < 1 || taps < 1)
        return cudaErrorInvalidValue;
    conv1d_silu<<<(channels + Threads - 1) / Threads, Threads, 0, stream>>>(
        out, history, input, weights, channels, taps);
    return cudaPeekAtLastError();
}
