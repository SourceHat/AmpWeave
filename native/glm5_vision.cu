#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int Threads = 256;
constexpr int Head = 64;

template<int Mode>
__global__ void epilogue(const float* input, const half* bias, void* output, int n, int width) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    if (i >= n) return;
    float value = input[i] + (bias ? __half2float(bias[i % width]) : 0.f);
    if constexpr (Mode == 0) {
        static_cast<float*>(output)[i] += value;
    } else if constexpr (Mode == 1) {
        static_cast<half*>(output)[i] = __float2half_rn(value);
    } else {
        static_cast<float*>(output)[i] = __half2float(__float2half_rn(value));
    }
}

__global__ void norm_rotate(half* input, const float* gain, const float2* rotation,
        int heads, int grid_width, float eps) {
    int d = threadIdx.x;
    int row = blockIdx.x / heads;
    half* head = input + size_t(blockIdx.x) * Head;
    float value = __half2float(head[d]);
    float squares = value * value;
    for (int offset = 16; offset; offset /= 2)
        squares += __shfl_xor_sync(0xffffffff, squares, offset);
    __shared__ float sums[2];
    __shared__ float normalized[Head];
    if (d % 32 == 0) sums[d / 32] = squares;
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1]) / Head + eps);
    normalized[d] = __half2float(__float2half_rn(value * inv * gain[d]));
    __syncthreads();
    constexpr int Half = Head / 2;
    constexpr int Quarter = Head / 4;
    const int block = row / 4;
    const int local = row % 4;
    const int groups_w = grid_width / 2;
    const int y = block / groups_w * 2 + local / 2;
    const int x = block % groups_w * 2 + local % 2;
    const int axis = d % Half < Quarter ? y : x;
    const float2 angle = rotation[axis * Quarter + d % Quarter];
    const float paired = normalized[d ^ Half];
    head[d] = __float2half_rn(normalized[d] * angle.x + (d < Half ? -paired : paired) * angle.y);
}

// Convolution weights are [out, channel, y, x]; image rows are merge-major.
__global__ void group_rows(const half* input, half* output, int n, int width) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    if (i >= n) return;
    const int group = i / (4 * width);
    const int channel = (i / 4) % width;
    output[i] = input[(group * 4 + (i % 4)) * width + channel];
}

__global__ void expand_image(const half* input, float* residual, int n, int width, int streams) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    if (i < n) residual[i] = __half2float(input[i / (width * streams) * width + i % width]);
}

__global__ void gelu(half* input, int n) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    if (i < n) {
        const float x = __half2float(input[i]);
        input[i] = __float2half_rn(.5f * x * (1.f + erff(x * .7071067811865475f)));
    }
}

__global__ void merger_glu(half* gate, const half* value, int n, float limit) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    if (i < n) {
        float g = __half2float(gate[i]), v = __half2float(value[i]);
        if (limit > 0.f) {
            g = fminf(g, limit);
            v = fminf(fmaxf(v, -limit), limit);
        }
        const half activation = __float2half_rn(g / (1.f + expf(-g)));
        gate[i] = __hmul(activation, __float2half_rn(v));
    }
}

__global__ void mimo_qkv(const float* input, const half* bias, const int2* pos,
        const float2* angles, half* query, half* key, half* value, int rows, int q, int kv) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    const int width = q + 2 * kv;
    if (i >= rows * width) return;
    const int row = i / width, col = i % width;
    if (col >= q + kv) {
        value[row * kv + col - q - kv] = __float2half_rn(input[i] + __half2float(bias[col]));
        return;
    }
    const int d = col % Head, paired = col ^ (Head / 2);
    const float x = __half2float(__float2half_rn(input[i] + __half2float(bias[col])));
    const float y = __half2float(__float2half_rn(input[row * width + paired] + __half2float(bias[paired])));
    const int axis = (d % 32 < 16) ? pos[row].x : pos[row].y;
    const float2 a = angles[axis * 16 + d % 16];
    half result = __float2half_rn(x * a.x + (d < 32 ? -y : y) * a.y);
    if (col < q) query[row * q + col] = result;
    else key[row * kv + col - q] = result;
}

__global__ void mimo_gather(const float* input, float* output, const int* order, int n, int width) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    if (i < n) output[i] = input[order[i / width] * width + i % width];
}

__global__ void mimo_glu(const float* gate, const float* up, const half* gb, const half* ub,
        half* output, int n, int width, float scale) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    if (i >= n) return;
    const int col = i % width;
    float g = gate[i] + __half2float(gb[col]), u = up[i] + __half2float(ub[col]);
    if (scale == 1.f) {
        g = __half2float(__float2half_rn(g));
        u = __half2float(__float2half_rn(u));
    }
    output[i] = __float2half_rn((g / (1.f + expf(-g))) * (u / scale));
}

__global__ void mimo_residual(const float* x, const half* bias, float* out,
        int n, int width, float scale) {
    const int i = blockIdx.x * Threads + threadIdx.x;
    if (i < n) out[i] += (x[i] + __half2float(bias[i % width])) * scale;
}

bool span(int rows, int width) {
    return rows > 0 && width > 0 && int64_t(rows) * width <= INT32_MAX - Threads;
}
int blocks(int elements) { return (elements + Threads - 1) / Threads; }
}

extern "C" int ampweave_glm5_vision_epilogue(cudaStream_t s, const float* input,
        const half* bias, void* out, int rows, int width, int mode) {
    if (!s || !input || !out || !span(rows, width)) return cudaErrorInvalidValue;
    const int n = rows * width, grid = blocks(n);
    switch (mode) {
        case 0: epilogue<0><<<grid, Threads, 0, s>>>(input, bias, out, n, width); break;
        case 1: epilogue<1><<<grid, Threads, 0, s>>>(input, bias, out, n, width); break;
        case 2: epilogue<2><<<grid, Threads, 0, s>>>(input, bias, out, n, width); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_vision_rotate(cudaStream_t s, half* values, const float* gain,
        const float2* rotation, int rows, int heads, int grid_width, float eps) {
    if (!s || !values || !gain || !rotation || !span(rows, heads * Head) ||
        heads < 1 || heads > 64 || grid_width < 2 || grid_width % 2 || !(eps > 0.f))
        return cudaErrorInvalidValue;
    norm_rotate<<<rows * heads, Head, 0, s>>>(values, gain, rotation, heads, grid_width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_vision_group(cudaStream_t s, const half* in, half* out,
        int rows, int width) {
    if (!s || !in || !out || width < 1 || width > 4096 || !span(rows, 4 * width))
        return cudaErrorInvalidValue;
    const int n = rows * 4 * width;
    group_rows<<<blocks(n), Threads, 0, s>>>(in, out, n, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_vision_gelu(cudaStream_t s, half* input, int rows, int width) {
    if (!s || !input || !span(rows, width)) return cudaErrorInvalidValue;
    const int n = rows * width;
    gelu<<<blocks(n), Threads, 0, s>>>(input, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_vision_expand(cudaStream_t s, const half* in, float* out,
        int rows, int width, int streams) {
    if (!s || !in || !out || width < 1 || width > 16384 || streams < 1 || streams > 8 ||
        !span(rows, width * streams))
        return cudaErrorInvalidValue;
    const int n = rows * width * streams;
    expand_image<<<blocks(n), Threads, 0, s>>>(in, out, n, width, streams);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_glm5_vision_merger_glu(cudaStream_t s, half* gate, const half* value,
        int rows, int width, float limit) {
    if (!s || !gate || !value || !span(rows, width)) return cudaErrorInvalidValue;
    const int n = rows * width;
    merger_glu<<<blocks(n), Threads, 0, s>>>(gate, value, n, limit);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mimo_vision_qkv(cudaStream_t s, const float* input, const half* bias,
        const int2* positions, const float2* angles, half* query, half* key, half* value,
        int rows, int q, int kv) {
    if (!s || !input || !bias || !positions || !angles || !query || !key || !value ||
        q < Head || q > 64 * Head || kv < Head || kv > q || q % Head || kv % Head ||
        !span(rows, q + 2 * kv)) return cudaErrorInvalidValue;
    mimo_qkv<<<blocks(rows * (q + 2 * kv)), Threads, 0, s>>>(
        input, bias, positions, angles, query, key, value, rows, q, kv);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mimo_vision_gather(cudaStream_t s, const float* in, float* out,
        const int* order, int rows, int width) {
    if (!s || !in || !out || !order || !span(rows, width)) return cudaErrorInvalidValue;
    mimo_gather<<<blocks(rows * width), Threads, 0, s>>>(in, out, order, rows * width, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mimo_vision_glu(cudaStream_t s, const float* gate, const float* up,
        const half* gb, const half* ub, half* out, int rows, int width, float scale) {
    if (!s || !gate || !up || !gb || !ub || !out || !span(rows, width) || !(scale >= 1.f))
        return cudaErrorInvalidValue;
    mimo_glu<<<blocks(rows * width), Threads, 0, s>>>(
        gate, up, gb, ub, out, rows * width, width, scale);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mimo_vision_residual(cudaStream_t s, const float* input,
        const half* bias, float* out, int rows, int width, float scale) {
    if (!s || !input || !bias || !out || !span(rows, width) || !(scale >= 1.f))
        return cudaErrorInvalidValue;
    mimo_residual<<<blocks(rows * width), Threads, 0, s>>>(
        input, bias, out, rows * width, width, scale);
    return cudaPeekAtLastError();
}
