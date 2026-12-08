#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {
constexpr int Threads = 128;
constexpr int Segment = 512;
constexpr int HeadLimit = 128;

__device__ float warp_sum(float x) {
    for (int d = 16; d > 0; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

template<bool Fp16>
__device__ float load(const void* input, size_t i) {
    if constexpr (Fp16) return __half2float(static_cast<const half*>(input)[i]);
    else return static_cast<const float*>(input)[i];
}

template<bool Fp16>
__global__ void layer_norm(const void* input, const float* weight, const float* bias,
        float* out, int width, float eps) {
    const size_t base = size_t(blockIdx.x) * width;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float stat[Threads / 32], mean, inv;
    float s = 0.f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) s += load<Fp16>(input, base + j);
    s = warp_sum(s);
    if (!lane) stat[warp] = s;
    __syncthreads();
    if (!threadIdx.x) {
        s = 0.f;
        for (float w : stat) s += w;
        mean = s / width;
    }
    __syncthreads();
    s = 0.f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float x = load<Fp16>(input, base + j) - mean;
        s = fmaf(x, x, s);
    }
    s = warp_sum(s);
    if (!lane) stat[warp] = s;
    __syncthreads();
    if (!threadIdx.x) {
        s = 0.f;
        for (float w : stat) s += w;
        inv = rsqrtf(s / width + eps);
    }
    __syncthreads();
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        out[base + j] = (load<Fp16>(input, base + j) - mean) * inv * weight[j] + bias[j];
}

__global__ void elementwise(float* x, const float* other, size_t count, int width, int op) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (op == 0) x[i] += other[i % width];
    else if (op == 1) x[i] += other[i];
    else x[i] *= 0.5f * (1.f + erff(x[i] * 0.7071067811865475f));
}

__global__ void pool(const float* x, float* out, int rows, int width, float inv_count) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float value = 0.f;
    for (int r = 0; r < rows; ++r) value += x[size_t(r) * width + col];
    out[col] += value * inv_count;
}

// Each CTA handles one head, one query and a segment of memory. Keep the
// unnormalized numerator and denominator so the final merge is stable.
__global__ void attention_parts(const float* query, const float* keys, const float* values,
        float* part, int kv_rows, int heads, int dim, int queries, int at) {
    const int head = blockIdx.x, row = blockIdx.y, segment = blockIdx.z;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const size_t offset = size_t(head) * dim, width = size_t(heads) * dim;
    const size_t qi = size_t(at + row) * width + offset;
    float q[HeadLimit / 32] = {}, v[HeadLimit / 32] = {};
    for (int j = lane, i = 0; j < dim; j += 32, ++i) q[i] = query[qi + j];
    float maximum = -INFINITY, sum = 0.f;
    const int first = segment * Segment;
    const float scale = rsqrtf(float(dim));
    for (int k = first + warp; k < min(first + Segment, kv_rows); k += Threads / 32) {
        const size_t ki = size_t(k) * width + offset;
        float dot = 0.f;
        for (int j = lane, i = 0; j < dim; j += 32, ++i) dot = fmaf(q[i], keys[ki + j], dot);
        const float score = __shfl_sync(0xffffffff, warp_sum(dot), 0) * scale;
        const float next = fmaxf(maximum, score);
        const float old = expf(maximum - next), weight = expf(score - next);
        sum = fmaf(sum, old, weight);
        for (int j = lane, i = 0; j < dim; j += 32, ++i)
            v[i] = fmaf(weight, values[ki + j], old * v[i]);
        maximum = next;
    }
    __shared__ float wmax[Threads / 32], wsum[Threads / 32], data[Threads / 32][HeadLimit];
    if (!lane) {
        wmax[warp] = maximum;
        wsum[warp] = sum;
    }
    for (int j = lane, i = 0; j < dim; j += 32, ++i) data[warp][j] = v[i];
    __syncthreads();
    if (threadIdx.x >= dim) return;
    maximum = -INFINITY;
    for (float m : wmax) maximum = fmaxf(maximum, m);
    const size_t dst = ((size_t(segment) * queries + row) * heads + head) * (dim + 2);
    float value = 0.f;
    sum = 0.f;
    for (int w = 0; w < Threads / 32; ++w) {
        float factor = expf(wmax[w] - maximum);
        value = fmaf(factor, data[w][threadIdx.x], value);
        sum = fmaf(factor, wsum[w], sum);
    }
    part[dst + threadIdx.x] = value;
    if (!threadIdx.x) {
        part[dst + dim] = maximum;
        part[dst + dim + 1] = sum;
    }
}

__global__ void attention_merge(const float* part, float* out, int heads, int dim,
        int queries, int segments, int at) {
    const int head = blockIdx.x, row = blockIdx.y, col = threadIdx.x;
    const size_t stride = size_t(queries) * heads * (dim + 2);
    const size_t src = (size_t(row) * heads + head) * (dim + 2);
    __shared__ float maximum;
    if (!col) {
        float m = -INFINITY;
        for (int k = 0; k < segments; ++k) m = fmaxf(m, part[src + k * stride + dim]);
        maximum = m;
    }
    __syncthreads();
    if (col >= dim) return;
    float num = 0.f, den = 0.f;
    for (int k = 0; k < segments; ++k) {
        const float* p = part + src + k * stride;
        const float w = expf(p[dim] - maximum);
        num = fmaf(p[col], w, num);
        den = fmaf(p[dim + 1], w, den);
    }
    out[(size_t(at + row) * heads + head) * dim + col] = num / den;
}
}

extern "C" int ampweave_clef_norm(cudaStream_t s, const void* x, const float* w,
        const float* b, float* out, int rows, int width, int fp16, float eps) {
    if (!s || !x || !w || !b || !out || rows < 1 || width < 1 || !(eps > 0.f))
        return cudaErrorInvalidValue;
    if (fp16) layer_norm<true><<<rows, Threads, 0, s>>>(x, w, b, out, width, eps);
    else layer_norm<false><<<rows, Threads, 0, s>>>(x, w, b, out, width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_clef_elementwise(cudaStream_t s, float* x, const float* other,
        int rows, int width, int op) {
    if (!s || !x || (!other && op != 2) || rows < 1 || width < 1 || op < 0 || op > 2)
        return cudaErrorInvalidValue;
    const size_t count = size_t(rows) * width;
    elementwise<<<(count + Threads - 1) / Threads, Threads, 0, s>>>(x, other, count, width, op);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_clef_pool(cudaStream_t s, const float* x, float* out,
        int rows, int width, float inverse_count) {
    if (!s || !x || !out || rows < 1 || width < 1 || !(inverse_count > 0.f))
        return cudaErrorInvalidValue;
    pool<<<(width + Threads - 1) / Threads, Threads, 0, s>>>(x, out, rows, width, inverse_count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_clef_attention(cudaStream_t s, const float* q, const float* k,
        const float* v, float* out, float* scratch, size_t words,
        int queries, int kv_rows, int heads, int dim) {
    constexpr int Tile = 16;
    if (!s || !q || !k || !v || !out || !scratch || queries < 1 || kv_rows < 1
            || heads < 1 || dim < 1 || dim > HeadLimit)
        return cudaErrorInvalidValue;
    const int segments = (kv_rows + Segment - 1) / Segment;
    if (segments > 65535 || size_t(std::min(queries, Tile)) * segments * heads * (dim + 2) > words)
        return cudaErrorInvalidValue;
    for (int offset = 0; offset < queries; offset += Tile) {
        const int rows = std::min(Tile, queries - offset);
        attention_parts<<<dim3(heads, rows, segments), Threads, 0, s>>>(
            q, k, v, scratch, kv_rows, heads, dim, rows, offset);
        if (auto e = cudaPeekAtLastError(); e != cudaSuccess) return e;
        attention_merge<<<dim3(heads, rows), Threads, 0, s>>>(scratch, out, heads, dim, rows, segments, offset);
        if (auto e = cudaPeekAtLastError(); e != cudaSuccess) return e;
    }
    return cudaSuccess;
}
