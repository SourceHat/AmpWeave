#include "inkling.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Block = 128;

__device__ float get(InklingView a, size_t i) {
    if (a.type == 2) return __half2float(static_cast<const half *>(a.ptr)[i]);
    return a.type == 1 ? static_cast<const float *>(a.ptr)[i] : __bfloat162float(static_cast<const Bf *>(a.ptr)[i]);
}

__global__ void cast(InklingView x, void *out, int len, int type) {
    const int i = blockIdx.x * Block + threadIdx.x;
    if (i >= len) return;
    const float value = get(x, i);
    if (type == 1) static_cast<float *>(out)[i] = value;
    else if (type == 2) static_cast<half *>(out)[i] = __float2half_rn(value);
    else static_cast<Bf *>(out)[i] = __float2bfloat16_rn(value);
}

__device__ float sum(float value, float *scratch) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int d = 16; d; d /= 2) value += __shfl_xor_sync(0xffffffff, value, d);
    if (!lane) scratch[warp] = value;
    __syncthreads();
    float total = lane < Block / 32 ? scratch[lane] : 0.f;
    for (int d = 16; d; d /= 2) total += __shfl_xor_sync(0xffffffff, total, d);
    __syncthreads();
    return total;
}

__global__ void norm(InklingView src, InklingView weight, Bf *out, const int *positions, int width, int groups,
                     int l2, float threshold, float alpha, float floor) {
    int row = blockIdx.x;
    int start = row * width;
    int w = row % groups * width;
    float squares = 0;
    __shared__ float tmp[Block / 32];
    for (int i = threadIdx.x; i < width; i += Block) {
        float f = get(src, start + i);
        if (l2 && weight.ptr) f *= get(weight, w + i);
        squares = fmaf(f, f, squares);
    }
    squares = sum(squares, tmp);
    float mul = l2 ? fminf(1.f, threshold / (sqrtf(squares) + 1e-6f)) : rsqrtf(squares / width + threshold);
    float log = alpha == 0 ? 1.f : 1.f + alpha * logf(fmaxf(1.f, float(positions[row / groups] + 1) / floor));
    for (int i = threadIdx.x; i < width; i += Block) {
        float f = get(src, start + i);
        float g = weight.ptr ? get(weight, w + i) : 1.f;
        float val = l2 ? (f * g) * mul : (f * mul) * g;
        if (alpha != 0)
            val = log * __bfloat162float(__float2bfloat16_rn(val));
        out[start + i] = __float2bfloat16_rn(val);
    }
}

__global__ void combine(InklingView a, InklingView b, InklingView c, InklingView d, void *result,
                         int len, int op, bool fp32) {
    int i = blockIdx.x * Block + threadIdx.x;
    if (i >= len) return;
    float x = get(a, i), y = get(b, i);
    float v = x + y;
    if (op == 1) v = x / (1.f + expf(-y));
    if (op == 2) v = (1.f - tanhf(get(c, i))) * x + tanhf(get(d, i)) * y;
    if (fp32) static_cast<float *>(result)[i] = v;
    else static_cast<Bf *>(result)[i] = __float2bfloat16_rn(v);
}

__global__ void join(const Bf *a, const Bf *b, Bf *out, int n, int width) {
    int i = blockIdx.x * Block + threadIdx.x;
    if (i < n) {
        int idx = (i / width) * 2 * width + i % width;
        out[idx] = a[i];
        out[idx + width] = b[i];
    }
}

__global__ void state_attention(InklingStates states, const float *query, float *out, int rows, int width, int count) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    __shared__ float tmp[Block / 32], scores[16], norms[16], weight[16];
    for (int k = 0; k < count; ++k) {
        float sq = 0, dot = 0;
        for (int i = t; i < width; i += Block) {
            float a = get(states.values[k], size_t(row) * width + i);
            sq = fmaf(a, a, sq);
            dot = fmaf(a, query[i], dot);
        }
        float inv = rsqrtf(sum(sq, tmp) / width + 1e-6f);
        float score = sum(dot, tmp) * inv * rsqrtf(float(width));
        if (!t) { norms[k] = inv; scores[k] = score; }
    }
    __syncthreads();
    if (!t) {
        float m = -INFINITY, d = 0;
        for (int k = 0; k < count; ++k) m = fmaxf(m, scores[k]);
        for (int k = 0; k < count; ++k) { weight[k] = expf(scores[k] - m); d += weight[k]; }
        for (int k = 0; k < count; ++k) weight[k] = weight[k] * norms[k] / d;
    }
    __syncthreads();
    for (int i = t; i < width; i += Block) {
        size_t offset = size_t(row) * width + i;
        float v = 0;
        for (int k = 0; k < count; ++k) v = fmaf(weight[k], get(states.values[k], offset), v);
        out[offset] = v;
    }
}

__global__ void conv(const Bf *in, InklingView weight, const Bf *dynamic, Bf *history, Bf *out,
                     int width, int kernel, int base, int dynamic_heads, const int *position) {
    if (position) base = *position;
    int d = blockIdx.x * Block + threadIdx.x, row = blockIdx.y;
    if (d >= width) return;
    float sum = __bfloat162float(in[size_t(row) * width + d]);
    for (int lag = 0; lag < kernel && lag <= base + row; ++lag) {
        int rel = row - lag;
        float x = __bfloat162float(rel >= 0 ? in[size_t(rel) * width + d] :
            history[size_t(kernel - 1 + rel) * width + d]);
        if (dynamic_heads) {
            int head = d / (width / dynamic_heads);
            float a = get(weight, size_t(lag) * width + d);
            float b = __bfloat162float(dynamic[(size_t(row) * dynamic_heads + head) * kernel + lag]);
            sum = fmaf(a + b, x, sum);
        } else {
            sum = fmaf(get(weight, size_t(d) * kernel + kernel - 1 - lag), x, sum);
        }
    }
    out[size_t(row) * width + d] = __float2bfloat16_rn(sum * rsqrtf(float((dynamic_heads ? 2 : 1) * kernel + 1)));
    if (gridDim.y == 1) {
        // Each thread owns its channel and has finished reading the old taps.
        for (int h = 0; h < kernel - 2; ++h) {
            history[size_t(h) * width + d] = base + h + 2 >= kernel
                ? history[size_t(h + 1) * width + d] : __float2bfloat16_rn(0.f);
        }
        if (kernel > 1) history[size_t(kernel - 2) * width + d] = in[d];
    }
}

__global__ void advance(const Bf *in, Bf *history, int width, int rows, int kernel, int base, const int *position) {
    if (position) base = *position;
    int d = blockIdx.x * Block + threadIdx.x;
    if (d >= width) return;
    for (int h = 0; h < kernel - 1; ++h) {
        int r = rows + h - (kernel - 1);
        Bf v = __float2bfloat16_rn(0);
        if (r >= 0) v = in[size_t(r) * width + d];
        else if (base + r >= 0) v = history[size_t(r + kernel - 1) * width + d];
        history[size_t(h) * width + d] = v;
    }
}

__global__ void route(const float *logits, const float *bias, int *ids, float *weights,
                      int experts, int top_k, float scale) {
    int lane = threadIdx.x, row = blockIdx.x;
    __shared__ float scores[512], unbiased[512], selected[16];
    for (int i = lane; i < experts; i += 32) {
        float s = 1.f / (1.f + expf(-logits[size_t(row) * experts + i]));
        unbiased[i] = s;
        scores[i] = s + (bias ? bias[i] : 0.f);
    }
    __syncwarp();
    for (int i = 0; i < top_k; ++i) {
        float best = -INFINITY;
        int index = experts;
        for (int id = lane; id < experts; id += 32)
            if (scores[id] > best) { best = scores[id]; index = id; }
        for (int d = 16; d; d /= 2) {
            float s = __shfl_xor_sync(0xffffffff,best,d);
            int idx = __shfl_xor_sync(0xffffffff,index,d);
            if (s > best || (s == best && idx < index)) { best = s; index = idx; }
        }
        if (!lane) {
            ids[size_t(row) * top_k + i] = index < experts ? index : -1;
            selected[i] = index < experts ? unbiased[index] : 0.f;
            if (index < experts) scores[index] = -INFINITY;
        }
        __syncwarp();
    }
    if (!lane) {
        float sum = 1e-20f;
        for (int i = 0; i < top_k; ++i) sum += selected[i];
        for (int i = 0; i < top_k; ++i) weights[size_t(row) * top_k + i] = selected[i] * scale / sum;
    }
}

__global__ void softcap(const float *x, float *y, int n, float cap) {
    int i = blockIdx.x * Block + threadIdx.x;
    if (i < n) y[i] = cap * tanhf(x[i] / cap);
}
}

extern "C" int ampweave_inkling_norm(void *s, InklingView x, InklingView w, void *y, const int *positions,
        int rows, int width, int groups, int l2, float threshold, float alpha, float floor) {
    norm<<<rows * groups, Block, 0, static_cast<cudaStream_t>(s)>>>(x,w,static_cast<Bf *>(y),
        positions,width,groups,l2,threshold,alpha,floor);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_combine(void *s, InklingView a, InklingView b, InklingView c, InklingView d,
                                      void *output, int len, int op, int fp32) {
    combine<<<(len + Block - 1) / Block, Block, 0, static_cast<cudaStream_t>(s)>>>(a,b,c,d,output,len,op,fp32);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_join(void *s, const void *a, const void *b, void *out, int rows, int width) {
    join<<<(rows * width + Block - 1) / Block, Block, 0, static_cast<cudaStream_t>(s)>>>(
        static_cast<const Bf *>(a), static_cast<const Bf *>(b), static_cast<Bf *>(out), rows * width, width);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_state_attention(void *s, const InklingStates *states, const float *query,
             float *out, int rows, int width, int count) {
    state_attention<<<rows, Block, 0, static_cast<cudaStream_t>(s)>>>(*states,query,out,rows,width,count);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_conv(void *s, const void *input, InklingView weight, const void *dynamic,
    void *history, void *out, int rows, int width, int kernel, int base, int dynamic_heads, const int32_t *position) {
    auto stream = static_cast<cudaStream_t>(s);
    int grid = (width + Block - 1) / Block;
    auto *state = static_cast<Bf *>(history);
    auto *in = static_cast<const Bf *>(input);
    conv<<<dim3(grid, rows), Block, 0, stream>>>(in,weight,
        static_cast<const Bf *>(dynamic),state,static_cast<Bf *>(out),width,kernel,base,dynamic_heads,position);
    auto code = cudaGetLastError();
    if (code != cudaSuccess || kernel == 1 || rows == 1) return code;
    advance<<<grid, Block, 0, stream>>>(in,state,width,rows,kernel,base,position);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_cast(void *stream, InklingView input, void *out, int len, int type) {
    cast<<<(len + Block - 1) / Block, Block, 0, static_cast<cudaStream_t>(stream)>>>(input, out, len, type);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_route(void *s, const float *logits, const float *bias, int32_t *ids,
    float *weights, int rows, int experts, int top_k, float scale) {
    route<<<rows, 32, 0, static_cast<cudaStream_t>(s)>>>(logits,bias,ids,weights,experts,top_k,scale);
    return cudaGetLastError();
}

extern "C" int ampweave_inkling_softcap(void *s, const float *x, float *y, int n, float cap) {
    softcap<<<(n+Block-1)/Block,Block,0,static_cast<cudaStream_t>(s)>>>(x,y,n,cap);
    return cudaGetLastError();
}
