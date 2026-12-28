#include "abi.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <math_constants.h>

namespace {
constexpr int Threads = 256;

__device__ float warp_sum(float value) {
    for (int delta = 16; delta; delta >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, delta);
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
    out += blockIdx.x * hidden;
    residual += blockIdx.x * hidden * streams;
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

// M4-Sparse projects three keys and a shared value. Its post-gate mask
// leaves only the trunk stream active, so the other two never need writes.
__global__ void conditional_memory(float* residual, const float* projected,
                                   const float* gate, int width, float eps,
                                   float alpha, float threshold) {
    __shared__ float partial[3][8];
    float* trunk = residual + 2 * width;
    const float* key = projected + 2 * width;
    const float* value = projected + 3 * width;
    float xx = 0.f, kk = 0.f, cross = 0.f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        xx += trunk[i] * trunk[i];
        kk += key[i] * key[i];
        cross += trunk[i] * key[i] * gate[2 * width + i];
    }
    const float xnorm = rsqrtf(block_sum(xx, partial[0]) / width + eps);
    const float knorm = rsqrtf(block_sum(kk, partial[1]) / width + eps);
    const float dot = block_sum(cross, partial[2]) * xnorm * knorm * rsqrtf(float(width));
    const float magnitude = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float prob = 1.f / (1.f + expf(dot < 0.f ? magnitude : -magnitude));
    const float gain = alpha * fmaxf(prob - threshold, 0.f);
    if (gain > 0.f) {
        for (int i = threadIdx.x; i < width; i += blockDim.x)
            trunk[i] = fmaf(gain, value[i], trunk[i]);
    }
}

__global__ void wide_write(float* residual, const float* value, const float* extra,
                           const float* write, const float* retain, int hidden,
                           int streams, float max_forget) {
    residual += blockIdx.x * hidden * streams;
    value += blockIdx.x * hidden;
    if (extra) extra += blockIdx.x * hidden;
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
    out += blockIdx.x * width;
    x += blockIdx.x * width;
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

__global__ void f32_to_f16(const float* input, __half* output, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x)
        output[i] = __float2half_rn(input[i]);
}

__global__ void silu_mul(float* values, const float* gate, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const float g = gate[i];
        values[i] *= g / (1.0f + expf(-g));
    }
}

__global__ void axpy(float* output, const float* input, float scale, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x)
        output[i] = fmaf(input[i], scale, output[i]);
}

__global__ void grouped_rms(float* values, const float* weight, int groups,
                            int width, float eps) {
    values += blockIdx.y * groups * width;
    const int group = blockIdx.x;
    if (group >= groups) return;
    const int base = group * width;
    __shared__ float partial[8];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum = fmaf(values[base + i], values[base + i], sum);
    const float inverse = rsqrtf(block_sum(sum, partial) / float(width) + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        values[base + i] *= inverse * weight[base + i];
}

__device__ __forceinline__ float mxfp4_code(int code) {
    // E2M1 magnitudes in half units fit in two registers.
    const int twice = __byte_perm(0x03020100, 0x0c080604, code & 7) & 255;
    return float(twice) * ((code & 8) ? -.5f : .5f);
}

__device__ __forceinline__ float mxfp4_dot8_fast(const uint8_t* q, float4 lo, float4 hi) {
    const float w0 = mxfp4_code(q[0] & 15), w1 = mxfp4_code(q[1] & 15);
    const float w2 = mxfp4_code(q[2] & 15), w3 = mxfp4_code(q[3] & 15);
    const float z0 = mxfp4_code(q[0] >> 4), z1 = mxfp4_code(q[1] >> 4);
    const float z2 = mxfp4_code(q[2] >> 4), z3 = mxfp4_code(q[3] >> 4);
    return fmaf(lo.x, w0, fmaf(lo.y, w1, fmaf(lo.z, w2, fmaf(lo.w, w3,
        fmaf(hi.x, z0, fmaf(hi.y, z1, fmaf(hi.z, z2, hi.w * z3)))))));
}

__device__ __forceinline__ float2 mxfp4_dot2_fast(const uint8_t* row0, const uint8_t* row1,
                                                   bool has1, const float* x, int width) {
    const int lane = threadIdx.x & 31;
    const int block_lane = lane >> 2;
    const int sub = lane & 3;
    const int blocks = width >> 5;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int block = block_lane; block < blocks; block += 8) {
        const float4 lo = *reinterpret_cast<const float4*>(x + (block << 5) + (sub << 2));
        const float4 hi = *reinterpret_cast<const float4*>(x + (block << 5) + 16 + (sub << 2));
        const uint8_t* b0 = row0 + block * 17;
        const uint8_t* q0 = b0 + 1 + (sub << 2);
        sum0 = fmaf(b0[0] == 0 ? 0x1p-127f : __uint_as_float(uint32_t(b0[0]) << 23),
                    mxfp4_dot8_fast(q0, lo, hi), sum0);
        if (has1) {
            const uint8_t* b1 = row1 + block * 17;
            const uint8_t* q1 = b1 + 1 + (sub << 2);
            sum1 = fmaf(b1[0] == 0 ? 0x1p-127f : __uint_as_float(uint32_t(b1[0]) << 23),
                        mxfp4_dot8_fast(q1, lo, hi), sum1);
        }
    }
    for (int delta = 16; delta; delta >>= 1) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, delta);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, delta);
    }
    return make_float2(sum0, has1 ? sum1 : 0.0f);
}

__device__ float q2k_value(const uint8_t* b, int j) {
    const int n = j / 128;
    const int l = j % 128;
    const int lane = l % 32;
    const int section = l / 32;
    const int scale = 8 * n + lane / 16 + 2 * section;
    const int q = (b[16 + 32 * n + lane] >> (2 * section)) & 3;
    const float d = __half2float(*reinterpret_cast<const __half*>(b + 80));
    const float dm = __half2float(*reinterpret_cast<const __half*>(b + 82));
    return d * float(b[scale] & 15) * float(q) - dm * float(b[scale] >> 4);
}

__global__ void mxfp4_expert_up(float* out, const float* latent, const uint64_t* ids,
                                const int32_t* experts,
                                int top, int latent_dim, int intermediate, float clamp) {
    // Four warps cover eight rows by keeping the latent activation in a
    // register while decoding two adjacent MXFP4 rows.  The old launch used
    // the same eight-row grid but emitted only four rows per block.
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    const int row1 = row0 + 1;
    const int route = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row0 >= intermediate) return;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(ids[experts[route]]);
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    const int blocks = latent_dim / 32;
    for (int block = lane; block < blocks * 32; block += 32) {
        const int j = block;
        const float x = latent[j];
        const uint8_t* b0 = base + (size_t(row0) * blocks + j / 32) * 17;
        const uint8_t packed0 = b0[1 + (j % 32 < 16 ? j % 32 : j % 32 - 16)];
        const int code0 = j % 32 < 16 ? packed0 & 15 : packed0 >> 4;
        const float scale0 = b0[0] == 0 ? 0x1p-127f : __int_as_float(int(b0[0]) << 23);
        sum0 = fmaf(scale0 * mxfp4_code(code0), x, sum0);
        if (row1 < intermediate) {
            const uint8_t* b1 = base + (size_t(row1) * blocks + j / 32) * 17;
            const uint8_t packed1 = b1[1 + (j % 32 < 16 ? j % 32 : j % 32 - 16)];
            const int code1 = j % 32 < 16 ? packed1 & 15 : packed1 >> 4;
            const float scale1 = b1[0] == 0 ? 0x1p-127f : __int_as_float(int(b1[0]) << 23);
            sum1 = fmaf(scale1 * mxfp4_code(code1), x, sum1);
        }
    }
    for (int d = 16; d; d >>= 1) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, d);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, d);
    }
    if (lane == 0) {
        sum0 = clamp > 0 ? clamp * tanhf(sum0 / clamp) : sum0;
        out[route * intermediate + row0] = sum0 > 0 ? sum0 * sum0 : 0;
        if (row1 < intermediate) {
            sum1 = clamp > 0 ? clamp * tanhf(sum1 / clamp) : sum1;
            out[route * intermediate + row1] = sum1 > 0 ? sum1 * sum1 : 0;
        }
    }
}

__global__ void mxfp4_expert_up_fast(float* out, const float* latent, const uint64_t* ids,
                                     const int32_t* experts, int top, int latent_dim,
                                     int intermediate, float clamp) {
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    const int route = blockIdx.y;
    if (row0 >= intermediate) return;
    const bool has1 = row0 + 1 < intermediate;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(ids[experts[route]]);
    const int blocks = latent_dim / 32;
    const uint8_t* w0 = base + size_t(row0) * blocks * 17;
    const uint8_t* w1 = has1 ? w0 + size_t(blocks) * 17 : w0;
    const float2 sums = mxfp4_dot2_fast(w0, w1, has1, latent, latent_dim);
    if ((threadIdx.x & 31) == 0) {
        const float y0 = clamp > 0 ? clamp * tanhf(sums.x / clamp) : sums.x;
        out[route * intermediate + row0] = y0 > 0 ? y0 * y0 : 0.0f;
        if (has1) {
            const float y1 = clamp > 0 ? clamp * tanhf(sums.y / clamp) : sums.y;
            out[route * intermediate + row0 + 1] = y1 > 0 ? y1 * y1 : 0.0f;
        }
    }
}

__global__ void q2k_expert_down(float* out, const float* hidden, const uint64_t* ids,
                                const int32_t* experts, const float* weights,
                                int top, int intermediate, int latent_dim) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int token = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row >= latent_dim) return;
    float sum = 0.0f;
    for (int slot = 0; slot < top; ++slot) {
        const int route = token * top + slot;
        const uint8_t* base = reinterpret_cast<const uint8_t*>(ids[experts[route]]);
        float part = 0.0f;
        const int blocks = intermediate / 256;
        for (int j = lane; j < intermediate; j += 32) {
            const uint8_t* b = base + (size_t(row) * blocks + j / 256) * 84;
            part = fmaf(q2k_value(b, j % 256), hidden[route * intermediate + j], part);
        }
        for (int d = 16; d; d >>= 1) part += __shfl_xor_sync(0xffffffffu, part, d);
        if (lane == 0) sum = fmaf(weights[route], part, sum);
    }
    if (lane == 0) out[token * latent_dim + row] = sum;
}

// Route-parallel Q2_K down projection.  The previous kernel assigned one warp
// per output row and walked all selected experts serially.  Four warps now
// process routes in parallel while each warp computes two adjacent rows; this
// keeps the route reduction on device and exposes the top-k work to the SMs.
__global__ void q2k_expert_down_parallel(float* out, const float* hidden,
                                         const uint64_t* ids, const int32_t* experts,
                                         const float* weights, int top, int intermediate,
                                         int latent_dim) {
    const int row0 = blockIdx.x * 2;
    const int row1 = row0 + 1;
    const int token = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (row0 >= latent_dim) return;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    const int blocks = intermediate / 256;
    for (int slot = warp; slot < top; slot += 4) {
        const int route = token * top + slot;
        const uint8_t* base = reinterpret_cast<const uint8_t*>(ids[experts[route]]);
        float part0 = 0.0f;
        float part1 = 0.0f;
        for (int block = 0; block < blocks; ++block) {
            const uint8_t* b0 = base + (size_t(row0) * blocks + block) * 84;
            const uint8_t* b1 = row1 < latent_dim ? b0 + blocks * 84 : b0;
            const float* input = hidden + route * intermediate + block * 256;
            // One set of scale words and two payload bytes per lane cover
            // eight successive products. Preserve the original FMA order.
            #pragma unroll
            for (int slice = 0; slice < 8; ++slice) {
                const int j = lane + 32 * slice;
                const float x = input[j];
                part0 = fmaf(q2k_value(b0, j), x, part0);
                part1 = fmaf(q2k_value(b1, j), x, part1);
            }
        }
        for (int d = 16; d; d >>= 1) {
            part0 += __shfl_xor_sync(0xffffffffu, part0, d);
            part1 += __shfl_xor_sync(0xffffffffu, part1, d);
        }
        if (lane == 0) {
            sum0 = fmaf(weights[route], part0, sum0);
            sum1 = fmaf(weights[route], part1, sum1);
        }
    }
    __shared__ float partial0[4];
    __shared__ float partial1[4];
    if (lane == 0) {
        partial0[warp] = sum0;
        partial1[warp] = sum1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        out[token * latent_dim + row0] = (partial0[0] + partial0[1]) + (partial0[2] + partial0[3]);
        if (row1 < latent_dim)
            out[token * latent_dim + row1] = (partial1[0] + partial1[1]) + (partial1[2] + partial1[3]);
    }
}

__global__ void weighted_expert_sum(float* out, const float* values, const float* weights,
                                    int top, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float sum = 0.0f;
    for (int route = 0; route < top; ++route)
        sum = fmaf(weights[route], values[route * width + i], sum);
    out[i] = sum;
}

__global__ void router_topk(const float* logits, const float* bias, int32_t* ids,
                            float* weights, int experts, int top, float scale) {
    logits += blockIdx.x * experts;
    weights += blockIdx.x * top;
    ids += blockIdx.x * top;
    // One warp ranks disjoint candidate sets. Index ordering is the
    // stable secondary key, including equal scores in different lanes.
    const int lane = threadIdx.x;
    __shared__ int best_id[32];
    __shared__ float scores[512];
    for (int e = lane; e < experts && e < 512; e += 32)
        scores[e] = 1.f / (1.f + expf(-logits[e])) + bias[e];
    __syncwarp();
    for (int rank = 0; rank < top; ++rank) {
        float best = -CUDART_INF_F;
        int id = INT_MAX;
        for (int e = lane; e < experts; e += 32) {
            float score;
            if (e < 512) score = scores[e];
            else {
                score = 1.f / (1.f + expf(-logits[e])) + bias[e];
                for (int prev = 0; prev < rank; ++prev)
                    if (best_id[prev] == e) score = -CUDART_INF_F;
            }
            if (score > best) { best = score; id = e; }
        }
        for (int step = 16; step; step >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, step);
            const int other_id = __shfl_xor_sync(0xffffffffu, id, step);
            if (other > best || (other == best && other_id < id)) {
                best = other;
                id = other_id;
            }
        }
        if (!lane) {
            best_id[rank] = id == INT_MAX ? 0 : id;
            if (id < 512) scores[id] = -CUDART_INF_F;
        }
        __syncwarp();
    }
    if (lane) return;
    float log_weight[32];
    float peak = -CUDART_INF_F;
    for (int k = 0; k < top; ++k) {
        const float x = logits[best_id[k]];
        log_weight[k] = x >= 0.0f ? -log1pf(expf(-x)) : x - log1pf(expf(x));
        peak = fmaxf(peak, log_weight[k]);
    }
    float total = 0.0f;
    for (int k = 0; k < top; ++k) total += expf(log_weight[k] - peak);
    total = fmaxf(total, 1e-8f);
    for (int k = 0; k < top; ++k) {
        ids[k] = best_id[k];
        weights[k] = scale * expf(log_weight[k] - peak) / total;
    }
}

// FP8 rows carry their rounded FP16 scale after the last element.
template<int Bytes>
__device__ float kv_read(const uint8_t* cache, int pos, int width, int d) {
    const size_t offset = size_t(pos) * width + d;
    if constexpr (Bytes == 4) return reinterpret_cast<const float*>(cache)[offset];
    if constexpr (Bytes == 2) return __half2float(reinterpret_cast<const __half*>(cache)[offset]);
    const uint8_t* row = cache + size_t(pos) * (width + 2);
    const __half scale = *reinterpret_cast<const __half*>(row + width);
    // SATFINITE stores only finite E4M3 values. Reuse FP16's subnormal
    // encoding and correct the eight-bit exponent bias difference exactly.
    const unsigned code = row[d];
    const __half value = __ushort_as_half(((code & 128) << 8) | ((code & 127) << 7));
    return (__half2float(scale) * 256.f) * __half2float(value);
}

template<int Bytes>
__global__ void kv_append(uint8_t* key, uint8_t* value, const float* k, const float* v,
                          int pos, int width) {
    k += blockIdx.y * width;
    v += blockIdx.y * width;
    pos += blockIdx.y;
    uint8_t* cache = blockIdx.x ? value : key;
    const float* src = blockIdx.x ? v : k;
    const int t = threadIdx.x;
    if constexpr (Bytes == 1) {
        __shared__ float partial[8];
        float peak = 0.f;
        for (int i = t; i < width; i += blockDim.x) peak = fmaxf(peak, fabsf(src[i]));
        for (int j = 16; j; j /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, j));
        if (!(t & 31)) partial[t / 32] = peak;
        __syncthreads();
        peak = partial[t & 7];
        for (int j = 4; j; j /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, j));
        __half scale = __float2half_rn(peak > 0 ? fmaxf(peak / 448.f, 0x1p-24f) : 1.f);
        uint8_t* dst = cache + size_t(pos) * (width + 2);
        if (!t) *reinterpret_cast<__half*>(dst + width) = scale;
        for (int i = t; i < width; i += blockDim.x)
            dst[i] = __nv_cvt_float_to_fp8(src[i] / __half2float(scale), __NV_SATFINITE, __NV_E4M3);
    } else {
        for (int i = t; i < width; i += blockDim.x) {
            const size_t j = size_t(pos) * width + i;
            if constexpr (Bytes == 2) reinterpret_cast<__half*>(cache)[j] = __float2half_rn(src[i]);
            else reinterpret_cast<float*>(cache)[j] = src[i];
        }
    }
}

// Eight warps split the history, then combine their online softmax states.
// Each lane owns up to eight dimensions and streams only its own K/V values.
template<int Bytes>
__global__ void mqa_online(float* out, const float* q, const uint8_t* k, const uint8_t* v,
                           const int32_t* selected, int count, int heads, int kv_heads, int dim,
                           int top_k = 0) {
    q += blockIdx.y * heads * dim;
    out += blockIdx.y * heads * dim;
    count += blockIdx.y;
    if (top_k) {
        if (count > top_k) {
            selected += blockIdx.y * top_k;
            count = top_k;
        } else {
            selected = nullptr;
        }
    }
    const int head = blockIdx.x;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int width = kv_heads * dim, base = head / (heads / kv_heads) * dim;
    const float scale = rsqrtf(float(dim));
    float query[8], sum[8] = {};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        query[j] = d < dim ? q[head * dim + d] * scale : 0.f;
    }
    float peak = -CUDART_INF_F, denom = 0.f;
    for (int i = warp; i < count; i += 8) {
        const int pos = selected ? selected[i] : i;
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) dot = fmaf(query[j], kv_read<Bytes>(k, pos, width, base + d), dot);
        }
        dot = warp_sum(dot);
        const float next = fmaxf(peak, dot);
        const float a = expf(peak - next), b = expf(dot - next);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) sum[j] = sum[j] * a + b * kv_read<Bytes>(v, pos, width, base + d);
        }
        denom = denom * a + b;
        peak = next;
    }
    __shared__ float partial[8][256], maxes[8], weights[8];
    if (!lane) { maxes[warp] = peak; weights[warp] = denom; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) partial[warp][lane + 32*j] = sum[j];
    __syncthreads();
    const int d = threadIdx.x;
    if (d >= dim) return;
    float maximum = maxes[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) maximum = fmaxf(maximum, maxes[w]);
    float total = 0, z = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float factor = expf(maxes[w] - maximum);
        z += factor * weights[w];
        total += factor * partial[w][d];
    }
    out[head * dim + d] = total / z;
}

__global__ void layer_norm_affine_f32(float* out, const float* x, const float* weight,
                                      const float* bias, int width, float eps) {
    out += blockIdx.x * width;
    x += blockIdx.x * width;
    __shared__ float partial[8];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) sum += x[i];
    const float mean = block_sum(sum, partial) / float(width);
    float var = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float d = x[i] - mean;
        var = fmaf(d, d, var);
    }
    const float inv = rsqrtf(block_sum(var, partial) / float(width) + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
}

template<class T>
__global__ void dsa_index_append(T* cache, const float* key, int pos, int width) {
    key += blockIdx.y * width;
    pos += blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width;
         i += gridDim.x * blockDim.x)
        cache[size_t(pos) * width + i] = T(key[i]);
}

template<class T>
__global__ void dsa_scores(float* scores, const float* qi, const float* wi,
                               const T* cache, int length, int heads, int dim) {
    const int j0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (j0 >= length) return;
    float score = 0.0f;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d)
            dot = fmaf(qi[h * dim + d], float(cache[size_t(j0) * dim + d]), dot);
        if (dot > 0.0f) score = fmaf(wi[h], dot, score);
    }
    scores[j0] = score * rsqrtf(float(heads * dim));
}

__device__ __forceinline__ uint32_t dsa_order_key(float value) {
    if (!(value == value)) value = -CUDART_INF_F;
    const uint32_t bits = __float_as_uint(value);
    return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

__global__ void dsa_topk_f32(int32_t* selected, float* scores, int length, int top_k,
                             int stride = 0) {
    length += blockIdx.y;
    if (length <= top_k && stride) return;
    selected += blockIdx.y * top_k;
    scores += size_t(blockIdx.y) * stride;
    const int tid = threadIdx.x;
    if (blockIdx.x != 0 || tid >= 256) return;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix;
    __shared__ uint32_t need;
    if (tid == 0) { prefix = 0; need = top_k; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t p = prefix;
        const uint32_t mask = shift == 24 ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < length; j += blockDim.x) {
            const uint32_t key = dsa_order_key(scores[j]);
            if ((key & mask) == p) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t left = need;
            for (int b = 255; b >= 0; --b) {
                if (hist[b] < left) left -= hist[b];
                else { prefix = p | (uint32_t(b) << shift); need = left; break; }
            }
        }
        __syncthreads();
    }
    const uint32_t threshold = prefix;
    const int warp = tid >> 5, lane = tid & 31;
    const int span = ((length + 255) / 256) * 32;
    const int begin = warp * span, end = min(begin + span, length);
    unsigned wins = 0, ties = 0;
    for (int j = begin; j < end; j += 32) {
        const int p = j + lane;
        const uint32_t key = p < end ? dsa_order_key(scores[p]) : 0;
        wins += __popc(__ballot_sync(0xffffffffu, p < end && key > threshold));
        ties += __popc(__ballot_sync(0xffffffffu, p < end && key == threshold));
    }
    if (lane == 0) { hist[warp] = wins; hist[warp + 8] = ties; }
    __syncthreads();
    unsigned win = 0, tie = top_k - need;
    for (int w = 0; w < warp; ++w) { win += hist[w]; tie += hist[w + 8]; }
    const unsigned before = (1u << lane) - 1u;
    for (int j = begin; j < end; j += 32) {
        const int p = j + lane;
        const uint32_t key = p < end ? dsa_order_key(scores[p]) : 0;
        const unsigned above = __ballot_sync(0xffffffffu, p < end && key > threshold);
        const unsigned equal = __ballot_sync(0xffffffffu, p < end && key == threshold);
        if (p < end && key > threshold) selected[win + __popc(above & before)] = p;
        const unsigned rank = tie + __popc(equal & before);
        if (p < end && key == threshold && rank < (unsigned)top_k) selected[rank] = p;
        win += __popc(above);
        tie += __popc(equal);
    }
}

__global__ void conv1d_silu(float* out, float* history, const float* input,
                            const float* weights, int channels, int taps) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int history_taps = taps - 1;
    const int base = channel * taps;
    float value = 0.0f;
    for (int t = 0; t < history_taps; ++t)
        value += weights[base + t] * history[t * channels + channel];
    value += weights[base + history_taps] * input[channel];
    out[channel] = value / (1.0f + expf(-value));
    if (history_taps > 0) {
        for (int t = 0; t + 1 < history_taps; ++t)
            history[t * channels + channel] = history[(t + 1) * channels + channel];
        history[(history_taps - 1) * channels + channel] = input[channel];
    }
}

__device__ float softplus_m5(float value) {
    if (value > 20.0f) return value;
    if (value < -20.0f) return expf(value);
    return log1pf(expf(value));
}

// A warp owns a column, with four contiguous state elements per lane. Keep
// state in column-major order across steps, including prefix snapshots.
__global__ void gdp_scan_128(float* out, float4* state, const float4* q, const float4* k,
                             const float* v, const float* decay, const float* beta,
                             const float* a_log, const float* dt_bias, int heads_per_q,
                             int v_dim, int steps, float floor, int rows = 1) {
    const int head = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (col >= v_dim) return;
    const int lane = threadIdx.x & 31;
    const int slot = (head * v_dim + col) * 32 + lane;
    float4 acc = state[slot];
    for (int row = 0; row < rows; ++row) {
    const int h = row * gridDim.y + head;
    const int group = h / heads_per_q;
    const float ld = -expf(a_log[head]) * softplus_m5(decay[h] + dt_bias[head]);
    const float retain = expf(floor < 0.f ? fmaxf(ld, floor) : ld);
    acc.x *= retain; acc.y *= retain; acc.z *= retain; acc.w *= retain;
    for (int u = 0; u <= steps; ++u) {
        const bool read = u == steps;
        float4 axis = read ? q[group * 32 + lane] : k[(group * steps + u) * 32 + lane];
        const float ss = axis.x*axis.x + axis.y*axis.y + axis.z*axis.z + axis.w*axis.w;
        const float scale = rsqrtf(warp_sum(ss) + 1e-6f) * (read ? rsqrtf(128.f) : 1.f);
        axis.x *= scale; axis.y *= scale; axis.z *= scale; axis.w *= scale;
        const float dot = warp_sum(acc.x*axis.x + acc.y*axis.y + acc.z*axis.z + acc.w*axis.w);
        if (read) {
            if (!lane) out[h * v_dim + col] = dot;
            break;
        }
        const int j = h * steps + u;
        const float correction = (v[j * v_dim + col] - dot) * (1.f / (1.f + expf(-beta[j])));
        acc.x += correction * axis.x; acc.y += correction * axis.y;
        acc.z += correction * axis.z; acc.w += correction * axis.w;
    }
    }
    state[slot] = acc;
}

__global__ void gdp_scan_one(float* out, float* state, const float* q, const float* k,
                             const float* v, const float* decay, const float* beta,
                             const float* a_log, const float* dt_bias, int q_heads,
                             int v_heads, int q_dim, int v_dim, int householder,
                             float decay_lower_bound) {
    const int head = blockIdx.x;
    const int column = threadIdx.x;
    if (head >= v_heads || column >= v_dim) return;
    const int q_head = head / (v_heads / q_heads);
    float s[128];
    for (int i = 0; i < q_dim; ++i)
        s[i] = state[(head * q_dim + i) * v_dim + column];
    float log_decay = -expf(a_log[head]) * softplus_m5(decay[head] + dt_bias[head]);
    if (decay_lower_bound < 0.f) log_decay = fmaxf(log_decay, decay_lower_bound);
    const float keep = expf(log_decay);
    for (int i = 0; i < q_dim; ++i) s[i] *= keep;
    for (int u = 0; u < householder; ++u) {
        float norm = 0.0f;
        for (int i = 0; i < q_dim; ++i) {
            const float value = k[(q_head * householder + u) * q_dim + i];
            norm = fmaf(value, value, norm);
        }
        norm = rsqrtf(norm + 1e-6f);
        float predicted = 0.0f;
        for (int i = 0; i < q_dim; ++i)
            predicted += s[i] * k[(q_head * householder + u) * q_dim + i] * norm;
        const float gain = 1.0f / (1.0f + expf(-beta[head * householder + u]));
        const float delta = (v[(head * householder + u) * v_dim + column] - predicted) * gain;
        for (int i = 0; i < q_dim; ++i)
            s[i] += k[(q_head * householder + u) * q_dim + i] * norm * delta;
    }
    float q_norm = 0.0f;
    for (int i = 0; i < q_dim; ++i) {
        const float value = q[q_head * q_dim + i];
        q_norm = fmaf(value, value, q_norm);
    }
    q_norm = rsqrtf(q_norm + 1e-6f) * rsqrtf(float(q_dim));
    float result = 0.0f;
    for (int i = 0; i < q_dim; ++i)
        result += s[i] * q[q_head * q_dim + i] * q_norm;
    out[head * v_dim + column] = result;
    for (int i = 0; i < q_dim; ++i)
        state[(head * q_dim + i) * v_dim + column] = s[i];
}
}

extern "C" int ampweave_mistral5_conditional_memory(cudaStream_t stream, float* residual,
    const float* projected, const float* gate, int width, float eps, float alpha, float threshold) {
    if (!stream || !residual || !projected || !gate || width < 1) return cudaErrorInvalidValue;
    conditional_memory<<<1, Threads, 0, stream>>>(residual, projected, gate, width, eps, alpha, threshold);
    return cudaPeekAtLastError();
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

extern "C" int ampweave_mistral5_f32_to_f16(cudaStream_t stream, const float* input,
    unsigned short* output, int count) {
    if (!stream || !input || !output || count < 1) return cudaErrorInvalidValue;
    f32_to_f16<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(input,
        reinterpret_cast<__half*>(output), count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_silu_mul(cudaStream_t stream, float* values,
    const float* gate, int count) {
    if (!stream || !values || !gate || count < 1) return cudaErrorInvalidValue;
    silu_mul<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(values, gate, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_axpy(cudaStream_t stream, float* output,
    const float* input, float scale, int count) {
    if (!stream || !output || !input || count < 1) return cudaErrorInvalidValue;
    axpy<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(output, input, scale, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_grouped_rms(cudaStream_t stream, float* values,
    const float* weight, int groups, int width, float eps) {
    if (!stream || !values || !weight || groups < 1 || width < 1) return cudaErrorInvalidValue;
    grouped_rms<<<groups, Threads, 0, stream>>>(values, weight, groups, width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_mxfp4_expert_up(cudaStream_t stream, float* out,
    const float* latent, const uint64_t* ids, const int32_t* experts, int top,
    int latent_dim, int intermediate, float clamp) {
    if (!stream || !out || !latent || !ids || !experts || top < 1 || latent_dim < 32 || intermediate < 1)
        return cudaErrorInvalidValue;
    const char* fast = getenv("AMPWEAVE_M5_FAST_EXPERT");
    if (fast && fast[0] == '1') {
        mxfp4_expert_up_fast<<<dim3((intermediate + 7) / 8, top), 128, 0, stream>>>(
            out, latent, ids, experts, top, latent_dim, intermediate, clamp);
    } else {
        mxfp4_expert_up<<<dim3((intermediate + 7) / 8, top), 128, 0, stream>>>(
            out, latent, ids, experts, top, latent_dim, intermediate, clamp);
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_q2k_expert_down(cudaStream_t stream, float* out,
    const float* hidden, const uint64_t* ids, const int32_t* experts, const float* weights,
    int top, int intermediate, int latent_dim) {
    if (!stream || !out || !hidden || !ids || !experts || !weights || top < 1 ||
        intermediate < 256 || intermediate % 256 || latent_dim < 1)
        return cudaErrorInvalidValue;
    q2k_expert_down_parallel<<<dim3((latent_dim + 1) / 2, 1), 128, 0, stream>>>(
        out, hidden, ids, experts, weights, top, intermediate, latent_dim);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_weighted_sum(cudaStream_t stream, float* out,
    const float* values, const float* weights, int top, int width) {
    if (!stream || !out || !values || !weights || top < 1 || width < 1)
        return cudaErrorInvalidValue;
    weighted_expert_sum<<<(width + Threads - 1) / Threads, Threads, 0, stream>>>(
        out, values, weights, top, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_router_topk(cudaStream_t stream, const float* logits,
    const float* bias, int32_t* ids, float* weights, int experts, int top, float scale) {
    if (!stream || !logits || !bias || !ids || !weights || experts < 1 || top < 1 || top > experts || top > 32)
        return cudaErrorInvalidValue;
    router_topk<<<1, 32, 0, stream>>>(logits, bias, ids, weights, experts, top, scale);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_kv_store(cudaStream_t stream, uint8_t* ck, uint8_t* cv,
    const float* k, const float* v, int pos, int width, int bytes) {
    if (!stream || !ck || !cv || !k || !v || pos < 0 || width < 1) return cudaErrorInvalidValue;
    if (bytes == 4) kv_append<4><<<2, Threads, 0, stream>>>(ck, cv, k, v, pos, width);
    else if (bytes == 2) kv_append<2><<<2, Threads, 0, stream>>>(ck, cv, k, v, pos, width);
    else if (bytes == 1 && !(width & 1)) kv_append<1><<<2, Threads, 0, stream>>>(ck, cv, k, v, pos, width);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_mqa(cudaStream_t stream, float* out, const float* q,
    const uint8_t* ck, const uint8_t* cv, const int32_t* selected, int count,
    int heads, int kv_heads, int dim, int bytes) {
    if (!stream || !out || !q || !ck || !cv || count < 1 || kv_heads < 1 ||
        heads < 1 || heads % kv_heads || dim < 1 || dim > 256) return cudaErrorInvalidValue;
    if (bytes == 4) mqa_online<4><<<heads, Threads, 0, stream>>>(out, q, ck, cv, selected, count, heads, kv_heads, dim);
    else if (bytes == 2) mqa_online<2><<<heads, Threads, 0, stream>>>(out, q, ck, cv, selected, count, heads, kv_heads, dim);
    else if (bytes == 1 && !(dim & 1)) mqa_online<1><<<heads, Threads, 0, stream>>>(out, q, ck, cv, selected, count, heads, kv_heads, dim);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_layer_norm_f32(cudaStream_t stream, float* out,
    const float* x, const float* weight, const float* bias, int width, float eps) {
    if (!stream || !out || !x || !weight || !bias || width < 1) return cudaErrorInvalidValue;
    layer_norm_affine_f32<<<1, Threads, 0, stream>>>(out, x, weight, bias, width, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_dsa_append(cudaStream_t stream, uint8_t* cache,
    const float* key, int pos, int width, int bytes) {
    if (!stream || !cache || !key || pos < 0 || width < 1) return cudaErrorInvalidValue;
    if (bytes == 4) dsa_index_append<<<1, Threads, 0, stream>>>(reinterpret_cast<float*>(cache), key, pos, width);
    else if (bytes == 2) dsa_index_append<<<1, Threads, 0, stream>>>(reinterpret_cast<__half*>(cache), key, pos, width);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_dsa_scores(cudaStream_t stream, float* scores,
    const float* qi, const float* wi, const uint8_t* cache, int length, int heads, int dim, int bytes) {
    if (!stream || !scores || !qi || !wi || !cache || length < 1 || heads < 1 || dim < 1)
        return cudaErrorInvalidValue;
    const int blocks = (length + Threads - 1) / Threads;
    if (bytes == 4) dsa_scores<<<blocks, Threads, 0, stream>>>(scores, qi, wi, reinterpret_cast<const float*>(cache), length, heads, dim);
    else if (bytes == 2) dsa_scores<<<blocks, Threads, 0, stream>>>(scores, qi, wi, reinterpret_cast<const __half*>(cache), length, heads, dim);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_dsa_topk(cudaStream_t stream, int32_t* selected,
    float* scores, int length, int top_k) {
    if (!stream || !selected || !scores || length < 1 || top_k < 1 || top_k > length)
        return cudaErrorInvalidValue;
    dsa_topk_f32<<<1, Threads, 0, stream>>>(selected, scores, length, top_k);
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

extern "C" int ampweave_mistral5_gdp_scan(cudaStream_t stream, float* out, float* state,
    const float* q, const float* k, const float* v, const float* decay, const float* beta,
    const float* a_log, const float* dt_bias, int q_heads, int v_heads, int q_dim,
    int v_dim, int householder, float decay_lower_bound) {
    if (!stream || !out || !state || !q || !k || !v || !decay || !beta || !a_log || !dt_bias ||
        q_heads < 1 || v_heads < 1 || q_dim < 1 || q_dim > 128 || v_dim < 1 || householder < 1)
        return cudaErrorInvalidValue;
    if (v_heads % q_heads || v_dim > 1024) return cudaErrorInvalidValue;
    if (q_dim == 128) {
        gdp_scan_128<<<dim3((v_dim + 3) / 4, v_heads), 128, 0, stream>>>(
            out, reinterpret_cast<float4*>(state), reinterpret_cast<const float4*>(q),
            reinterpret_cast<const float4*>(k), v, decay, beta, a_log, dt_bias,
            v_heads / q_heads, v_dim, householder, decay_lower_bound);
        return cudaPeekAtLastError();
    }
    gdp_scan_one<<<v_heads, v_dim, 0, stream>>>(out, state, q, k, v, decay, beta,
        a_log, dt_bias, q_heads, v_heads, q_dim, v_dim, householder, decay_lower_bound);
    return cudaPeekAtLastError();
}

#include "mistral5_prefill.cuh"
