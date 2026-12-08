#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Threads = 256;
constexpr int AttentionWidth = 128;

__device__ int2 coords(int row, int w, int merge) {
    const int group = row / (merge * merge), within = row % (merge * merge);
    return make_int2((group % (w / merge)) * merge + within % merge,
                     (group / (w / merge)) * merge + within / merge);
}

__device__ float bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__global__ void init_position(float* x, const half* bias, const Bf* pos, int hidden,
        int h, int w, int merge, int grid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * w * hidden) return;
    const int d = i % hidden;
    const int2 rc = coords(i / hidden, w, merge);
    const float xx = float(rc.x * (grid - 1)) / max(w - 1, 1);
    const float yy = float(rc.y * (grid - 1)) / max(h - 1, 1);
    const int x0 = int(xx), x1 = min(x0 + 1, grid - 1), y0 = int(yy), y1 = min(y0 + 1, grid - 1);
    const float xf = xx - x0, yf = yy - y0;
    const auto get = [&](int x, int y, float scale) {
        return bf(__bfloat162float(pos[(y * grid + x) * hidden + d]) * bf(scale));
    };
    const float a = get(x0, y0, (1.f - xf) * (1.f - yf));
    const float b = get(x1, y0, xf * (1.f - yf));
    const float c = get(x0, y1, (1.f - xf) * yf);
    const float e = get(x1, y1, xf * yf);
    x[i] += __half2float(bias[d]) + bf(bf(bf(a + b) + c) + e);
}

__global__ void normalize(const float* x, const half* weight, const half* bias, half* out,
        int hidden, float eps) {
    const int t = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * hidden;
    float sum = 0, squares = 0;
    for (int d = t; d < hidden; d += Threads) {
        const float v = x[at + d];
        sum += v;
        squares = fmaf(v, v, squares);
    }
    for (int s = 16; s; s /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, s);
        squares += __shfl_down_sync(0xffffffff, squares, s);
    }
    __shared__ float partial[Threads / 32][2];
    __shared__ float mean, inv_std;
    if (t % 32 == 0) {
        partial[t / 32][0] = sum;
        partial[t / 32][1] = squares;
    }
    __syncthreads();
    if (!t) {
        sum = squares = 0;
        for (const auto& p : partial) {
            sum += p[0];
            squares += p[1];
        }
        mean = sum / hidden;
        inv_std = rsqrtf(fmaxf(0.f, squares / hidden - mean * mean) + eps);
    }
    __syncthreads();
    for (int d = t; d < hidden; d += Threads)
        out[at + d] = __float2half_rn(fmaf((x[at + d] - mean) * inv_std,
            __half2float(weight[d]), __half2float(bias[d])));
}

template<bool Rope>
__global__ void expand_qkv(const float* x, const half* bias, half* out, int rows, int heads,
        int dim, int w, int merge) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads * AttentionWidth) return;
    const int d = i % AttentionWidth;
    if (d >= dim) {
        out[i] = __float2half_rn(0);
        return;
    }
    const int row = i / (heads * AttentionWidth);
    const int head = i / AttentionWidth % heads;
    const int base = head * dim;
    const float* src = x + size_t(row) * heads * dim + base;
    const auto component = [&](int v) {
        return __half2float(__float2half_rn(src[v] + __half2float(bias[base + v])));
    };
    float value = component(d);
    if constexpr (Rope) {
        const int inner = dim / 2, quarter = dim / 4;
        const int k = d % inner;
        const int2 rc = coords(row, w, merge);
        const int axis = k < quarter ? rc.y : rc.x;
        float sin_a, cos_a;
        sincosf(axis * powf(10000.f, -2.f * (k % quarter) / inner), &sin_a, &cos_a);
        const float other = component(d < inner ? d + inner : d - inner);
        value = value * cos_a + (d < inner ? -other : other) * sin_a;
    }
    out[i] = __float2half_rn(value);
}

__global__ void trim_heads(const half* in, half* out, int n, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[size_t(i / dim) * AttentionWidth + i % dim];
}

template<int Mode>
__global__ void bias_and_cast(const float* src, const half* bias, float* residual, half* out,
        int elements, int cols, int logical) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const int col = i % cols;
    float v = src[i] + __half2float(bias[col]);
    if constexpr (Mode == 0) {
        residual[i] += v;
    } else if constexpr (Mode == 1) {
        v = __half2float(__float2half_rn(v));
        const float tmp = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        out[i] = __float2half_rn(col < logical ? 0.5f * v * (1.f + tmp) : 0.f);
    } else {
        out[i] = __float2half_rn(v);
    }
}

bool span(int rows, int cols) {
    return rows >= 1 && rows <= 65536 && cols >= 1 && cols <= 32768 &&
        int64_t(rows) * cols <= 0x7fffffff - Threads;
}
}

extern "C" int ampweave_vl_position(cudaStream_t stream, void* x, const void* bias, const void* pos,
        int hidden, int h, int w, int merge, int grid) {
    if (!stream || !x || !bias || !pos || h < 1 || w < 1 || h > 8192 || w > 8192 ||
        merge < 1 || h % merge || w % merge || grid < 2 || !span(h * w, hidden))
        return cudaErrorInvalidValue;
    init_position<<<(h * w * hidden + Threads - 1) / Threads, Threads, 0, stream>>>(
        static_cast<float*>(x), static_cast<const half*>(bias), static_cast<const Bf*>(pos),
        hidden, h, w, merge, grid);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_vl_norm(cudaStream_t stream, const void* x, const void* w, const void* b,
        void* out, int rows, int hidden, float eps) {
    if (!stream || !x || !w || !b || !out || !span(rows, hidden) || !(eps > 0))
        return cudaErrorInvalidValue;
    normalize<<<rows, Threads, 0, stream>>>(static_cast<const float*>(x), static_cast<const half*>(w),
        static_cast<const half*>(b), static_cast<half*>(out), hidden, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_vl_qkv(cudaStream_t stream, const void* x, const void* bias, void* out,
        int rows, int heads, int dim, int w, int merge, int rope) {
    if (!stream || !x || !bias || !out || !span(rows, heads) || heads > 64 || dim < 4 ||
        dim > AttentionWidth || dim % 4 || w < 1 || merge < 1 || w % merge)
        return cudaErrorInvalidValue;
    const int blocks = (rows * heads * AttentionWidth + Threads - 1) / Threads;
    const auto* src = static_cast<const float*>(x);
    const auto* b = static_cast<const half*>(bias);
    auto* o = static_cast<half*>(out);
    if (rope) expand_qkv<true><<<blocks, Threads, 0, stream>>>(src, b, o, rows, heads, dim, w, merge);
    else expand_qkv<false><<<blocks, Threads, 0, stream>>>(src, b, o, rows, heads, dim, w, merge);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_vl_trim(cudaStream_t stream, const void* x, void* out, int n, int dim) {
    if (!stream || !x || !out || n <= 0 || n > 0x7fffffff - Threads || dim < 1 || dim > AttentionWidth)
        return cudaErrorInvalidValue;
    trim_heads<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(
        static_cast<const half*>(x), static_cast<half*>(out), n, dim);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_vl_finish(cudaStream_t stream, const void* src, const void* bias,
        void* out, int rows, int cols, int logical, int mode) {
    if (!stream || !src || !bias || !out || !span(rows, cols) || logical <= 0 || logical > cols ||
        mode < 0 || mode > 2) return cudaErrorInvalidValue;
    const int n = rows * cols;
    const int blocks = (n + Threads - 1) / Threads;
    const auto* x = static_cast<const float*>(src);
    const auto* b = static_cast<const half*>(bias);
    if (mode == 0) bias_and_cast<0><<<blocks, Threads, 0, stream>>>(x, b, static_cast<float*>(out), nullptr, n, cols, logical);
    else if (mode == 1) bias_and_cast<1><<<blocks, Threads, 0, stream>>>(x, b, nullptr, static_cast<half*>(out), n, cols, logical);
    else bias_and_cast<2><<<blocks, Threads, 0, stream>>>(x, b, nullptr, static_cast<half*>(out), n, cols, logical);
    return cudaPeekAtLastError();
}
