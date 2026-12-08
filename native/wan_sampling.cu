#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
constexpr int Threads = 256;
constexpr int Channels = 16;
constexpr int MaskChannels = 4;

__device__ __constant__ float Mean[Channels] = {
    -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
    0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.0345f, -0.2751f, 0.2077f,
};
__device__ __constant__ float Std[Channels] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f,
};

__device__ float centered(float x, int channel) {
    return __fdiv_rn(x - Mean[channel], Std[channel]);
}

__device__ float vae_space(float x, int channel) {
    return __fadd_rn(__fmul_rn(x, Std[channel]), Mean[channel]);
}

__global__ void prepare(const float* state, const float* image, float* input,
        size_t volume, size_t prefix, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value;
    if (i < Channels * volume) value = state[i];
    else if (i < (Channels + MaskChannels) * volume) value = float(i % volume < prefix);
    else {
        const size_t source = i - (Channels + MaskChannels) * volume;
        value = centered(image[source], source / volume);
    }
    // The FP16 transformer receives rounded inputs before the FP32 patch convolution.
    input[i] = __half2float(__float2half_rn(value));
}

__global__ void advance(float* state, const float* positive, const float* negative,
        const float* noise, const float* anchor, size_t volume, size_t pinned,
        float sigma, float next, float cfg) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= Channels * volume) return;
    const size_t position = i % volume;
    if (position < pinned) {
        const float clean = centered(anchor[i / volume * pinned + position], i / volume);
        state[i] = __fadd_rn(__fmul_rn(next, noise[i]), __fmul_rn(1.f - next, clean));
        return;
    }
    const float x = state[i];
    const float cond = __fsub_rn(x, __fmul_rn(positive[i], sigma));
    float pred = cond;
    if (negative) {
        const float uncond = __fsub_rn(x, __fmul_rn(negative[i], sigma));
        pred = __fadd_rn(uncond, __fmul_rn(cond - uncond, cfg));
    }
    const float d = __fdiv_rn(x - pred, sigma);
    state[i] = __fadd_rn(x, __fmul_rn(d, next - sigma));
}

__global__ void handoff(float* state, size_t volume, size_t pinned, float scale) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= Channels * volume || i % volume < pinned) return;
    const int channel = i / volume;
    const float parted = vae_space(__fdiv_rn(state[i], scale), channel);
    state[i] = __fmul_rn(centered(parted, channel), scale);
}

__global__ void finish(float* state, const float* anchor, size_t volume, size_t pinned) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= Channels * volume) return;
    const size_t position = i % volume;
    const int channel = i / volume;
    state[i] = position < pinned ? anchor[channel * pinned + position]
                                : vae_space(state[i], channel);
}

size_t blocks(size_t n) { return (n + Threads - 1) / Threads; }
}

extern "C" int ampweave_wan_sample_input(cudaStream_t stream, const float* state,
        const float* image, float* out, size_t volume, size_t prefix) {
    if (!stream || !state || !out || !volume || prefix > volume || (prefix && !image))
        return cudaErrorInvalidValue;
    const size_t count = (image ? 2 * Channels + MaskChannels : Channels) * volume;
    prepare<<<blocks(count), Threads, 0, stream>>>(state, image, out, volume, prefix, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_euler(cudaStream_t stream, float* state, const float* positive,
        const float* negative, const float* noise, const float* anchor, size_t volume,
        size_t pinned, float sigma, float next, float cfg) {
    if (!stream || !state || !positive || !noise || !volume || pinned > volume ||
        (pinned && !anchor) || !(sigma > next) || next < 0.f)
        return cudaErrorInvalidValue;
    advance<<<blocks(Channels * volume), Threads, 0, stream>>>(
        state, positive, negative, noise, anchor, volume, pinned, sigma, next, cfg);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_handoff(cudaStream_t stream, float* state, size_t volume,
        size_t pinned, float sigma) {
    if (!stream || !state || !volume || pinned > volume || !(sigma > 0.f && sigma < 1.f))
        return cudaErrorInvalidValue;
    handoff<<<blocks(Channels * volume), Threads, 0, stream>>>(state, volume, pinned, 1.f - sigma);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_finish_sample(cudaStream_t stream, float* state,
        const float* anchor, size_t volume, size_t pinned) {
    if (!stream || !state || !volume || pinned > volume || (pinned && !anchor))
        return cudaErrorInvalidValue;
    finish<<<blocks(Channels * volume), Threads, 0, stream>>>(state, anchor, volume, pinned);
    return cudaPeekAtLastError();
}
