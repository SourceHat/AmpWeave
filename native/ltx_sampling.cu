#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr unsigned Threads = 256;

struct Grid {
    size_t words, rows, frequencies, mask_stride;
};

struct Renoise {
    const float* noise;
    float carry, alpha, gain;
};

__device__ float fraction(const float* mask, Grid l, float uniform, size_t word) {
    return mask ? mask[(word / l.frequencies % l.rows) / l.mask_stride] : uniform;
}

__device__ float mix(float x, float clean, float weight) {
    return __fadd_rn(__fmul_rn(x, weight), __fmul_rn(clean, 1.f - weight));
}

__global__ void initialize(float* state, const float* noise, const float* clean,
        size_t n, float sigma) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            i < n; i += size_t(gridDim.x) * blockDim.x) {
        state[i] = mix(noise[i], clean ? clean[i] : 0.f, sigma);
    }
}

__global__ void model_input(const float* state, const float* clean, float* output,
        const float* mask, Grid l, float uniform) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            i < l.words; i += size_t(gridDim.x) * blockDim.x) {
        output[i] = mix(state[i], clean ? clean[i] : 0.f, fraction(mask, l, uniform, i));
    }
}

template<bool Ancestral>
__global__ void advance(float* state, const float* input, const float* positive,
        const float* negative, const float* clean, const float* mask, Grid l,
        float uniform, float sigma, float dt, float cfg, Renoise step) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            i < l.words; i += size_t(gridDim.x) * blockDim.x) {
        const float x = input[i];
        float denoised = __fsub_rn(x, __fmul_rn(positive[i], sigma));
        if (negative) {
            const float uncond = __fsub_rn(x, __fmul_rn(negative[i], sigma));
            denoised = __fadd_rn(uncond, __fmul_rn(denoised - uncond, cfg));
        }
        if (mask || uniform != 1.f)
            denoised = mix(denoised, clean ? clean[i] : 0.f, fraction(mask, l, uniform, i));
        if constexpr (Ancestral) {
            state[i] = step.noise
                ? __fadd_rn(__fmul_rn(step.alpha, mix(state[i], denoised, step.carry)),
                    __fmul_rn(step.noise[i], step.gain))
                : denoised;
        } else {
            const float d = __fdiv_rn(state[i] - denoised, sigma);
            state[i] = __fadd_rn(state[i], __fmul_rn(d, dt));
        }
    }
}

unsigned blocks(size_t n) {
    const size_t count = (n - 1) / Threads + 1;
    return unsigned(count < 65535 ? count : 65535);
}

bool valid(Grid l) {
    return l.words && l.rows && l.frequencies && l.mask_stride &&
        l.rows <= SIZE_MAX / l.frequencies && l.words % (l.rows * l.frequencies) == 0;
}
} // namespace

extern "C" int ampweave_ltx_seed(cudaStream_t stream, void* state, const void* noise,
        const void* clean, size_t n, float sigma) {
    if (!stream || !state || !noise || !n || !(sigma >= 0.f && sigma <= 1.f))
        return cudaErrorInvalidValue;
    initialize<<<blocks(n), Threads, 0, stream>>>(static_cast<float*>(state),
        static_cast<const float*>(noise), static_cast<const float*>(clean), n, sigma);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_sampler_input(cudaStream_t stream, const void* state,
        const void* clean, void* out, const void* mask, Grid grid, float uniform) {
    if (!stream || !state || !out || !valid(grid)) return cudaErrorInvalidValue;
    model_input<<<blocks(grid.words), Threads, 0, stream>>>(static_cast<const float*>(state),
        static_cast<const float*>(clean), static_cast<float*>(out),
        static_cast<const float*>(mask), grid, uniform);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_euler_step(cudaStream_t stream, void* state, const void* input,
        const void* positive, const void* negative, const void* clean, const void* mask,
        Grid grid, float uniform, float sigma, float next, float cfg) {
    if (!stream || !state || !input || !positive || !valid(grid) || !(sigma > next && next >= 0.f))
        return cudaErrorInvalidValue;
    advance<false><<<blocks(grid.words), Threads, 0, stream>>>(static_cast<float*>(state),
        static_cast<const float*>(input), static_cast<const float*>(positive),
        static_cast<const float*>(negative), static_cast<const float*>(clean),
        static_cast<const float*>(mask), grid, uniform, sigma, next - sigma, cfg, {});
    return cudaPeekAtLastError();
}

extern "C" int ampweave_ltx_ancestral_step(cudaStream_t stream, void* state, const void* input,
        const void* positive, const void* negative, const void* clean, const void* mask,
        Grid grid, float uniform, float sigma, float cfg, Renoise step) {
    if (!stream || !state || !input || !positive || !valid(grid) || !(sigma > 0.f))
        return cudaErrorInvalidValue;
    advance<true><<<blocks(grid.words), Threads, 0, stream>>>(static_cast<float*>(state),
        static_cast<const float*>(input), static_cast<const float*>(positive),
        static_cast<const float*>(negative), static_cast<const float*>(clean),
        static_cast<const float*>(mask), grid, uniform, sigma, 0.f, cfg, step);
    return cudaPeekAtLastError();
}
