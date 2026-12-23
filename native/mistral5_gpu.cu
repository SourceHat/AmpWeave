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

__global__ void f32_to_f16(const float* input, __half* output, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x)
        output[i] = __float2half_rn(input[i]);
}

__global__ void f16_to_f32(const __half* input, float* output, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x)
        output[i] = __half2float(input[i]);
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

__device__ float mxfp4_code(int code) {
    constexpr float values[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return values[code & 15];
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
        sum0 += __shfl_down_sync(0xffffffffu, sum0, d);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, d);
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
        for (int d = 16; d; d >>= 1) part += __shfl_down_sync(0xffffffffu, part, d);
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
        for (int j = lane; j < intermediate; j += 32) {
            const float x = hidden[route * intermediate + j];
            const uint8_t* b0 = base + (size_t(row0) * blocks + j / 256) * 84;
            part0 = fmaf(q2k_value(b0, j % 256), x, part0);
            if (row1 < latent_dim) {
                const uint8_t* b1 = base + (size_t(row1) * blocks + j / 256) * 84;
                part1 = fmaf(q2k_value(b1, j % 256), x, part1);
            }
        }
        for (int d = 16; d; d >>= 1) {
            part0 += __shfl_down_sync(0xffffffffu, part0, d);
            part1 += __shfl_down_sync(0xffffffffu, part1, d);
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

__global__ void router_topk(const float* logits, const float* bias, int32_t* ids,
                            float* weights, int experts, int top, float scale) {
    if (blockIdx.x || threadIdx.x) return;
    float best_score[32];
    int best_id[32];
    for (int k = 0; k < top; ++k) { best_score[k] = -CUDART_INF_F; best_id[k] = -1; }
    for (int e = 0; e < experts; ++e) {
        const float score = 1.0f / (1.0f + expf(-logits[e])) + bias[e];
        int at = top;
        for (int k = 0; k < top; ++k) if (score > best_score[k]) { at = k; break; }
        if (at == top) continue;
        for (int k = top - 1; k > at; --k) { best_score[k] = best_score[k - 1]; best_id[k] = best_id[k - 1]; }
        best_score[at] = score; best_id[at] = e;
    }
    float total = 0.0f;
    for (int k = 0; k < top; ++k) total += 1.0f / (1.0f + expf(-logits[best_id[k]]));
    total = fmaxf(total, 1e-8f);
    for (int k = 0; k < top; ++k) {
        ids[k] = best_id[k];
        weights[k] = scale * (1.0f / (1.0f + expf(-logits[best_id[k]]))) / total;
    }
}

__global__ void attention_append_f16(__half* cache_k, __half* cache_v,
                                     const float* k, const float* v, int pos, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    cache_k[pos * width + i] = __float2half_rn(k[i]);
    cache_v[pos * width + i] = __float2half_rn(v[i]);
}

__global__ void mqa_attention(float* out, const float* q, const __half* cache_k,
                              const __half* cache_v, int length, int heads, int kv_heads,
                              int head_dim) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    if (head >= heads || d >= head_dim) return;
    const int group = heads / kv_heads;
    const int kv_head = head / group;
    const float* qh = q + head * head_dim;
    const int kv_width = kv_heads * head_dim;
    const float scale = rsqrtf(float(head_dim));
    float mx = -CUDART_INF_F;
    for (int p = 0; p < length; ++p) {
        float score = 0.0f;
        const __half* kh = cache_k + p * kv_width + kv_head * head_dim;
        for (int j = 0; j < head_dim; ++j)
            score = fmaf(qh[j], __half2float(kh[j]), score);
        mx = fmaxf(mx, score * scale);
    }
    float z = 0.0f;
    float value = 0.0f;
    for (int p = 0; p < length; ++p) {
        float score = 0.0f;
        const __half* kh = cache_k + p * kv_width + kv_head * head_dim;
        for (int j = 0; j < head_dim; ++j)
            score = fmaf(qh[j], __half2float(kh[j]), score);
        const float w = expf(score * scale - mx);
        z += w;
        value = fmaf(w, __half2float(cache_v[p * kv_width + kv_head * head_dim + d]), value);
    }
    out[head * head_dim + d] = value / z;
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

__device__ float softplus_m5(float value) {
    if (value > 20.0f) return value;
    if (value < -20.0f) return expf(value);
    return log1pf(expf(value));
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
    if (log_decay < decay_lower_bound) log_decay = decay_lower_bound;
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

extern "C" int ampweave_mistral5_f16_to_f32(cudaStream_t stream, const unsigned short* input,
    float* output, int count) {
    if (!stream || !input || !output || count < 1) return cudaErrorInvalidValue;
    f16_to_f32<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        reinterpret_cast<const __half*>(input), output, count);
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
    mxfp4_expert_up<<<dim3((intermediate + 7) / 8, top), 128, 0, stream>>>(
        out, latent, ids, experts, top, latent_dim, intermediate, clamp);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_q2k_expert_down(cudaStream_t stream, float* out,
    const float* hidden, const uint64_t* ids, const int32_t* experts, const float* weights,
    int top, int intermediate, int latent_dim) {
    if (!stream || !out || !hidden || !ids || !experts || !weights || top < 1 || intermediate < 256 || latent_dim < 1)
        return cudaErrorInvalidValue;
    q2k_expert_down_parallel<<<dim3((latent_dim + 1) / 2, 1), 128, 0, stream>>>(
        out, hidden, ids, experts, weights, top, intermediate, latent_dim);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_router_topk(cudaStream_t stream, const float* logits,
    const float* bias, int32_t* ids, float* weights, int experts, int top, float scale) {
    if (!stream || !logits || !bias || !ids || !weights || experts < 1 || top < 1 || top > 32)
        return cudaErrorInvalidValue;
    router_topk<<<1, 1, 0, stream>>>(logits, bias, ids, weights, experts, top, scale);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_attention_append_f16(cudaStream_t stream,
    unsigned short* cache_k, unsigned short* cache_v, const float* k, const float* v,
    int pos, int width) {
    if (!stream || !cache_k || !cache_v || !k || !v || pos < 0 || width < 1)
        return cudaErrorInvalidValue;
    attention_append_f16<<<(width + Threads - 1) / Threads, Threads, 0, stream>>>(
        reinterpret_cast<__half*>(cache_k), reinterpret_cast<__half*>(cache_v), k, v, pos, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mistral5_attention_f16(cudaStream_t stream, float* out,
    const float* q, const unsigned short* cache_k, const unsigned short* cache_v,
    int length, int heads, int kv_heads, int head_dim) {
    if (!stream || !out || !q || !cache_k || !cache_v || length < 1 || heads < 1 ||
        kv_heads < 1 || heads % kv_heads || head_dim < 1 || head_dim > 256)
        return cudaErrorInvalidValue;
    mqa_attention<<<heads, head_dim, 0, stream>>>(out, q,
        reinterpret_cast<const __half*>(cache_k), reinterpret_cast<const __half*>(cache_v),
        length, heads, kv_heads, head_dim);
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
    gdp_scan_one<<<v_heads, v_dim, 0, stream>>>(out, state, q, k, v, decay, beta,
        a_log, dt_bias, q_heads, v_heads, q_dim, v_dim, householder, decay_lower_bound);
    return cudaPeekAtLastError();
}
