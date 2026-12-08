#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

namespace {
using Bf = nv_bfloat16;
constexpr int Block = 128;
constexpr int Head = 128;
constexpr int NoiseThreads = 256;

__global__ void image_noise(Bf* output, int rows, int channels, unsigned long long seed) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const size_t count = size_t(rows) * channels;
    if (index >= count) return;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, index, 0, &state);
    for (size_t base = index; base < count; base += stride * 4) {
        const float4 value = curand_normal4(&state);
        const float words[4] = {value.x, value.y, value.z, value.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const size_t offset = base + stride * i;
            if (offset < count)
                output[(offset % rows) * channels + offset / rows] = __float2bfloat16_rn(words[i]);
        }
    }
}

__device__ float rounded(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ float sum(float x, float* tmp) {
    const int lane = threadIdx.x % 32;
    for (int d = 16; d; d /= 2) x += __shfl_xor_sync(0xffffffff, x, d);
    if (!lane) tmp[threadIdx.x / 32] = x;
    __syncthreads();
    float total = lane < Block / 32 ? tmp[lane] : 0.f;
    for (int d = 16; d; d /= 2) total += __shfl_xor_sync(0xffffffff, total, d);
    __syncthreads();
    return total;
}

__global__ void layer_scale(const Bf* x, const Bf* mod, Bf* out,
        int width, int prefix, int stage, float eps) {
    const int row = blockIdx.x;
    const size_t off = size_t(row) * width;
    const Bf* scale = mod + ((row < prefix ? 4 : 0) + 2 * stage) * width;
    __shared__ float tmp[Block / 32];
    float total = 0.f;
    for (int i = threadIdx.x; i < width; i += Block) total += __bfloat162float(x[off + i]);
    const float mean = sum(total, tmp) / width;
    float variance = 0.f;
    for (int i = threadIdx.x; i < width; i += Block) {
        const float centered = __bfloat162float(x[off + i]) - mean;
        variance = fmaf(centered, centered, variance);
    }
    const float inv = rsqrtf(sum(variance, tmp) / width + eps);
    for (int i = threadIdx.x; i < width; i += Block) {
        const float norm = rounded((__bfloat162float(x[off + i]) - mean) * inv);
        out[off + i] = __float2bfloat16_rn(norm * rounded(1.f + __bfloat162float(scale[i])));
    }
}

__global__ void norm_rotate(Bf* x, const Bf* weights, const float2* rotary, int heads, float eps) {
    const int row_head = blockIdx.x, lane = threadIdx.x;
    const size_t off = size_t(row_head) * Head;
    const float a = __bfloat162float(x[off + lane]);
    __shared__ float tmp[Block / 32], normalized[Head];
    const float inv = rsqrtf(sum(a * a, tmp) / Head + eps);
    // Attention uses ordinary RMSNorm with a BF16 cast before gamma.
    normalized[lane] = rounded(rounded(a * inv) * __bfloat162float(weights[lane]));
    __syncthreads();
    const float2 cs = rotary[size_t(row_head / heads) * (Head / 2) + lane / 2];
    const float other = normalized[lane ^ 1] * ((lane & 1) ? cs.y : -cs.y);
    x[off + lane] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(normalized[lane], cs.x), other));
}

__global__ void gated_residual(Bf* x, const Bf* update, const Bf* mod,
        int count, int width, int prefix, int stage) {
    const int i = blockIdx.x * Block + threadIdx.x;
    if (i >= count) return;
    const Bf* gate = mod + ((i / width < prefix ? 4 : 0) + 2 * stage + 1) * width;
    const float mul = rounded(tanhf(__bfloat162float(gate[i % width])));
    x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + rounded(mul * __bfloat162float(update[i])));
}

__global__ void swiglu(const Bf* gate, Bf* value, int count) {
    const int i = blockIdx.x * Block + threadIdx.x;
    if (i >= count) return;
    const float g = __bfloat162float(gate[i]);
    value[i] = __float2bfloat16_rn(rounded(g / (1.f + expf(-g))) * __bfloat162float(value[i]));
}

__global__ void text_norm(const Bf* x, const Bf* gamma, Bf* out, int width, float eps) {
    const size_t offset = size_t(blockIdx.x) * width;
    __shared__ float tmp[Block / 32];
    float sq = 0.f;
    for (int i = threadIdx.x; i < width; i += Block) {
        const float v = __bfloat162float(x[offset + i]);
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(sum(sq, tmp) / width + eps);
    for (int i = threadIdx.x; i < width; i += Block) {
        const float v = __bfloat162float(x[offset + i]);
        out[offset + i] = __float2bfloat16_rn((v * inv) * (1.f + __bfloat162float(gamma[i])));
    }
}

__global__ void activation(Bf* x, int count, bool gelu) {
    const int i = blockIdx.x * Block + threadIdx.x;
    if (i >= count) return;
    const float a = __bfloat162float(x[i]);
    const float value = gelu
        ? 0.5f * a * (1.f + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a)))
        : a / (1.f + expf(-a));
    x[i] = __float2bfloat16_rn(value);
}

__global__ void joint(const Bf* text, const Bf* images, const int* map, Bf* out, int width) {
    const int row = blockIdx.x;
    const int from = map[row];
    const Bf* source = from < 0 ? images + size_t(-1 - from) * width : text + size_t(from) * width;
    for (int i = threadIdx.x; i < width; i += Block) out[size_t(row) * width + i] = source[i];
}

__global__ void euler(Bf* sample, const Bf* velocity, int count, float dt) {
    const int i = blockIdx.x * Block + threadIdx.x;
    if (i >= count) return;
    const float product = rounded(dt * __bfloat162float(velocity[i]));
    sample[i] = __float2bfloat16_rn(__bfloat162float(sample[i]) + product);
}

bool valid_mod(int rows, int width, int prefix, int stage) {
    return rows > 0 && rows <= 65536 && width > 0 && width <= 8192 &&
        prefix >= 0 && prefix <= rows && (stage == 0 || stage == 1);
}
}

extern "C" int ampweave_qwen_image_noise(cudaStream_t stream, Bf* output,
        int rows, int channels, unsigned long long seed) {
    if (!stream || !output || rows < 1 || channels < 1) return cudaErrorInvalidValue;
    int device, sms, threads;
    cudaError_t result = cudaGetDevice(&device);
    if (result != cudaSuccess) return result;
    result = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (result != cudaSuccess) return result;
    result = cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device);
    if (result != cudaSuccess) return result;
    // Match CUDA randn's stream assignment for a fresh generator, then
    // write spatial-major latents directly instead of transposing a CHW tensor.
    const int rank_blocks = sms * (threads / NoiseThreads);
    if (rank_blocks < 1) return cudaErrorNotSupported;
    const size_t blocks = (size_t(rows) * channels + NoiseThreads - 1) / NoiseThreads;
    image_noise<<<blocks < size_t(rank_blocks) ? int(blocks) : rank_blocks, NoiseThreads, 0, stream>>>(
        output, rows, channels, seed);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_layer_scale(cudaStream_t stream, const Bf* x, const Bf* mod,
        Bf* out, int rows, int width, int prefix, int stage, float eps) {
    if (!stream || !x || !mod || !out || !valid_mod(rows, width, prefix, stage) || !(eps > 0.f))
        return cudaErrorInvalidValue;
    layer_scale<<<rows, Block, 0, stream>>>(x, mod, out, width, prefix, stage, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_norm_rotate(cudaStream_t stream, Bf* x, const Bf* weights,
        const float2* rotary, int rows, int heads, float eps) {
    if (!stream || !x || !weights || !rotary || rows < 1 || rows > 65536 ||
        heads < 1 || heads > 64 || !(eps > 0.f)) return cudaErrorInvalidValue;
    norm_rotate<<<rows * heads, Block, 0, stream>>>(x, weights, rotary, heads, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_residual(cudaStream_t stream, Bf* x, const Bf* update,
        const Bf* mod, int rows, int width, int prefix, int stage) {
    if (!stream || !x || !update || !mod || !valid_mod(rows, width, prefix, stage))
        return cudaErrorInvalidValue;
    const int count = rows * width;
    gated_residual<<<(count + Block - 1) / Block, Block, 0, stream>>>(x, update, mod, count, width, prefix, stage);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_swiglu(cudaStream_t stream, const Bf* gate, Bf* value, int count) {
    if (!stream || !gate || !value || count < 1 || count > 65536 * 8192 * 3) return cudaErrorInvalidValue;
    swiglu<<<(count + Block - 1) / Block, Block, 0, stream>>>(gate, value, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_text_norm(cudaStream_t stream, const Bf* x, const Bf* gamma,
        Bf* out, int rows, int width, float eps) {
    if (!stream || !x || !gamma || !out || !valid_mod(rows, width, 0, 0) || !(eps > 0.f))
        return cudaErrorInvalidValue;
    text_norm<<<rows, Block, 0, stream>>>(x, gamma, out, width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_activation(cudaStream_t stream, Bf* x, int count, int gelu) {
    if (!stream || !x || count < 1 || count > 65536 * 8192 || (gelu != 0 && gelu != 1))
        return cudaErrorInvalidValue;
    activation<<<(count + Block - 1) / Block, Block, 0, stream>>>(x, count, gelu != 0);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_joint(cudaStream_t stream, const Bf* text, const Bf* images,
        const int* map, Bf* out, int rows, int width) {
    if (!stream || !images || !map || !out || !valid_mod(rows, width, 0, 0)) return cudaErrorInvalidValue;
    joint<<<rows, Block, 0, stream>>>(text, images, map, out, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_euler(cudaStream_t stream, Bf* sample, const Bf* velocity,
        int count, float dt) {
    if (!stream || !sample || !velocity || count < 1 || count > 65536 * 512 || !(dt >= -1.f && dt <= 0.f))
        return cudaErrorInvalidValue;
    euler<<<(count + Block - 1) / Block, Block, 0, stream>>>(sample, velocity, count, dt);
    return cudaPeekAtLastError();
}
