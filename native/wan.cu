#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int Threads = 256;

__global__ void expand_e4m3(const uint8_t* codes, __half_raw* output, size_t count) {
    const size_t pair = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t i = pair * 2;
    if (i + 1 < count) {
        const uint16_t raw = reinterpret_cast<const uint16_t*>(codes)[pair];
        reinterpret_cast<__half2_raw*>(output)[pair] = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    } else if (i < count) {
        output[i] = __nv_cvt_fp8_to_halfraw(codes[i], __NV_E4M3);
    }
}

__global__ void patch_rows(const float* input, float* output, int height, int width,
        int frames, int columns, int first, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t row = first + i / columns;
    const int col = i % columns;
    const int patches_w = width / 2, patches_h = height / 2;
    const int t = row / (size_t(patches_w) * patches_h);
    const int h = 2 * (row / patches_w % patches_h) + (col % 4) / 2;
    const int w = 2 * (row % patches_w) + col % 2;
    output[i] = input[((size_t(col / 4) * frames + t) * height + h) * width + w];
}

__global__ void patch_bias(const float* projection, const float* bias, __half* output,
        int width, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = __float2half_rn(projection[i] + bias[i % width]);
}

__global__ void timestep_rows(const float* time, __half* out, int half_width, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int width = 2 * half_width;
    const int d = i % half_width;
    const auto row = i / half_width;
    const float phase = time[row] * powf(10000.f, -float(d) / float(half_width));
    float sine, cosine;
    sincosf(phase, &sine, &cosine);
    out[row * width + d] = __float2half_rn(cosine);
    out[row * width + half_width + d] = __float2half_rn(sine);
}

template<bool Silu>
__global__ void condition_activation(const __half* x, __half* out, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = __half2float(x[i]);
    float y;
    if constexpr (Silu) y = v / (1.f + expf(-v));
    else {
        // The checkpoint uses the tanh approximation to GELU.
        constexpr float sqrt_two_over_pi = 0.7978845608028654f;
        const float inner = sqrt_two_over_pi * (v + 0.044715f * (v * v * v));
        y = 0.5f * v * (1.f + tanhf(inner));
    }
    out[i] = __float2half_rn(y);
}

__device__ float warp_sum(float value) {
    for (int delta = 16; delta > 0; delta /= 2)
        value += __shfl_down_sync(0xffffffffu, value, delta);
    return value;
}

// RMSNorm spans the entire hidden row, while RoPE restarts for each head.
__global__ void normalize_qk(__half2* x, const __half2* weights, const float2* rotation,
        int pairs) {
    constexpr int HeadPairs = 64;
    __shared__ float norms[Threads / 32];
    __shared__ float inv_rms;
    const size_t row = blockIdx.x;
    auto* values = x + row * pairs;
    float sum = 0.f;
    for (int d = threadIdx.x; d < pairs; d += Threads) {
        const float2 value = __half22float2(values[d]);
        sum = fmaf(value.x, value.x, sum);
        sum = fmaf(value.y, value.y, sum);
    }
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) norms[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mean = 0.f;
        for (int i = 0; i < Threads / 32; ++i) mean += norms[i];
        inv_rms = rsqrtf(mean / (2 * pairs) + 1.e-6f);
    }
    __syncthreads();
    for (int d = threadIdx.x; d < pairs; d += Threads) {
        const float2 value = __half22float2(values[d]);
        const float2 weight = __half22float2(weights[d]);
        const __half2 norm = __floats2half2_rn(
            (value.x * inv_rms) * weight.x, (value.y * inv_rms) * weight.y);
        if (rotation) {
            const float2 y = __half22float2(norm);
            const float2 cs = rotation[row * HeadPairs + d % HeadPairs];
            values[d] = __floats2half2_rn(
                fmaf(-cs.y, y.y, cs.x * y.x), fmaf(cs.x, y.y, cs.y * y.x));
        } else {
            values[d] = norm;
        }
    }
}

__device__ float row_sum(float value, float* partial) {
    value = warp_sum(value);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < Threads / 32; ++i) value += partial[i];
        partial[0] = value;
    }
    __syncthreads();
    value = partial[0];
    __syncthreads();
    return value;
}

__global__ void modulation(const __half* learned, const __half* time, __half* out,
        int width, size_t count, bool broadcast) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = __hadd(learned[i], time[broadcast ? i % width : i]);
}

__global__ void layer_norm(const __half* x, __half* out, int width,
        const __half* weight, const __half* bias, const __half* shift, const __half* scale) {
    __shared__ float partial[Threads / 32];
    const size_t start = size_t(blockIdx.x) * width;
    float sum = 0.f;
    for (int i = threadIdx.x; i < width; i += Threads)
        sum += __half2float(x[start + i]);
    const float mean = row_sum(sum, partial) / width;
    sum = 0.f;
    for (int i = threadIdx.x; i < width; i += Threads) {
        const float a = __half2float(x[start + i]) - mean;
        sum = fmaf(a, a, sum);
    }
    const float inv = rsqrtf(row_sum(sum, partial) / width + 1.e-6f);
    for (int i = threadIdx.x; i < width; i += Threads) {
        float n = (__half2float(x[start + i]) - mean) * inv;
        if (weight) n = fmaf(n, __half2float(weight[i]), __half2float(bias[i]));
        if (shift) {
            // Keep the FP16 LayerNorm and "1 + scale" rounding points.
            n = fmaf(__half2float(__float2half_rn(n)),
                __half2float(__hadd(__float2half(1.f), scale[i])), __half2float(shift[i]));
        }
        out[start + i] = __float2half_rn(n);
    }
}

__global__ void add_residual(__half* main, const __half* branch, const __half* gate,
        int width, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (gate) main[i] = __float2half_rn(fmaf(
        __half2float(branch[i]), __half2float(gate[i % width]), __half2float(main[i])));
    else main[i] = __hadd(main[i], branch[i]);
}

__global__ void unpatch(const __half* rows, float* latent, int frames, int height,
        int width, int channels, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t plane = size_t(height) * width;
    const int x = i % width, y = i / width % height;
    const int t = i / plane % frames, c = i / (plane * frames);
    const size_t row = (size_t(t) * (height / 2) + y / 2) * (width / 2) + x / 2;
    const int spatial = 2 * (y % 2) + x % 2;
    latent[i] = __half2float(rows[(row * 4 + spatial) * channels + c]);
}
}

extern "C" int ampweave_wan_expand_e4m3(cudaStream_t stream, const uint8_t* codes,
        __half_raw* out, size_t count) {
    if (!stream || !codes || !out || !count) return cudaErrorInvalidValue;
    expand_e4m3<<<(count + 2 * Threads - 1) / (2 * Threads), Threads, 0, stream>>>(codes, out, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_patch_rows(cudaStream_t stream, const float* input, float* output,
        int frames, int height, int width, int channels, int first, int rows) {
    if (!stream || !input || !output || frames < 1 || height < 2 || width < 2 ||
        height % 2 || width % 2 || (channels != 16 && channels != 36) || first < 0 ||
        rows < 1 || size_t(first) + rows > size_t(frames) * (height / 2) * (width / 2))
        return cudaErrorInvalidValue;
    const int columns = 4 * channels;
    const size_t count = size_t(rows) * columns;
    patch_rows<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        input, output, height, width, frames, columns, first, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_patch_bias(cudaStream_t stream, const float* projection,
        const float* bias, __half* output, int width, int rows) {
    if (!stream || !projection || !bias || !output || width < 1 || rows < 1)
        return cudaErrorInvalidValue;
    const size_t count = size_t(rows) * width;
    patch_bias<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        projection, bias, output, width, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_timestep_rows(cudaStream_t stream, const float* time,
        __half* out, int rows, int width) {
    if (!stream || !time || !out || rows < 1 || width < 2 || width % 2)
        return cudaErrorInvalidValue;
    const size_t count = size_t(rows) * (width / 2);
    timestep_rows<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        time, out, width / 2, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_condition_activation(cudaStream_t stream, const __half* input,
        __half* output, size_t count, bool silu) {
    if (!stream || !input || !output || !count) return cudaErrorInvalidValue;
    const auto blocks = (count + Threads - 1) / Threads;
    if (silu) condition_activation<true><<<blocks, Threads, 0, stream>>>(input, output, count);
    else condition_activation<false><<<blocks, Threads, 0, stream>>>(input, output, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_normalize_qk(cudaStream_t stream, __half2* x,
        const __half2* weights, const float2* rotation, int rows, int width) {
    if (!stream || !x || !weights || rows < 1 || width < 128 || width % 128)
        return cudaErrorInvalidValue;
    normalize_qk<<<rows, Threads, 0, stream>>>(x, weights, rotation, width / 2);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_modulation(cudaStream_t stream, const __half* learned,
        const __half* time, __half* out, int width, int parts, bool broadcast) {
    if (!stream || !learned || !time || !out || width < 1 || (parts != 2 && parts != 6))
        return cudaErrorInvalidValue;
    const size_t count = size_t(parts) * width;
    modulation<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        learned, time, out, width, count, broadcast);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_layer_norm(cudaStream_t stream, const __half* x, __half* out,
        int rows, int width, const __half* weight, const __half* bias,
        const __half* shift, const __half* scale) {
    if (!stream || !x || !out || rows < 1 || width < 1 ||
        bool(weight) != bool(bias) || bool(shift) != bool(scale) || (weight && shift))
        return cudaErrorInvalidValue;
    layer_norm<<<rows, Threads, 0, stream>>>(x, out, width, weight, bias, shift, scale);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_residual(cudaStream_t stream, __half* main,
        const __half* branch, const __half* gate, int rows, int width) {
    if (!stream || !main || !branch || rows < 1 || width < 1)
        return cudaErrorInvalidValue;
    const size_t count = size_t(rows) * width;
    add_residual<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        main, branch, gate, width, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_wan_unpatch(cudaStream_t stream, const __half* rows, float* latent,
        int frames, int height, int width, int channels) {
    if (!stream || !rows || !latent || frames < 1 || height < 2 || width < 2 ||
        height % 2 || width % 2 || channels < 1)
        return cudaErrorInvalidValue;
    const size_t count = size_t(channels) * frames * height * width;
    unpatch<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        rows, latent, frames, height, width, channels, count);
    return cudaPeekAtLastError();
}
