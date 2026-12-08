#include "qwen_attention.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace {

template<typename T>
__device__ T attention_word(float x) {
    if constexpr (std::is_same_v<T, half>) return __float2half_rn(x);
    else return __float2bfloat16_rn(x);
}

template<typename T>
__device__ float attention_float(T x) {
    if constexpr (std::is_same_v<T, half>) return __half2float(x);
    else return __bfloat162float(x);
}

template<typename T>
__global__ void prepare(AmpWeaveQwenAttention a) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    const bool is_q = head < a.q_heads;
    const int head_group = is_q ? head : head - a.q_heads;
    const auto plane = reinterpret_cast<const half*>(is_q ? a.q : a.k);
    auto out = reinterpret_cast<T*>(is_q ? a.q_ready : a.k_ready);
    const int num = is_q ? a.q_heads : a.kv_heads;
    const size_t i = (size_t(row) * num + head_group) * a.head_dim;
    const size_t offset = i * (is_q ? 2 : 1);
    const auto norm = is_q ? a.q_norm : a.k_norm;
    __shared__ float partial[8];
    __shared__ float scale;
    const float x = __half2float(plane[offset + d]);
    float x2 = x * x;
    for (int step = 16; step > 0; step /= 2)
        x2 += __shfl_xor_sync(0xffffffff, x2, step);
    if (d % 32 == 0) partial[d / 32] = x2;
    __syncthreads();
    if (d == 0) {
        float sum = 0;
        for (int w = 0; w < a.head_dim / 32; ++w) sum += partial[w];
        scale = rsqrtf(sum / a.head_dim + a.eps);
    }
    __syncthreads();
    float y = x * scale * (1.0f + norm[d]);
    if (d < a.rotary_dim) {
        const int half_dim = a.rotary_dim / 2;
        const int other = d < half_dim ? d + half_dim : d - half_dim;
        const float other_y = __half2float(plane[offset + other]) * scale * (1.0f + norm[other]);
        float sn, cs;
        const float inverse = a.yarn_inv_freq ? a.yarn_inv_freq[d % half_dim]
            : powf(a.theta, -2.0f * (d % half_dim) / a.rotary_dim);
        const int pos = a.mrope_positions
            ? a.mrope_positions[3 * row + a.mrope_axes[d % half_dim]] : a.positions[row];
        sincosf(pos * inverse, &sn, &cs);
        if (a.yarn_inv_freq) {
            sn *= a.yarn_attention_factor;
            cs *= a.yarn_attention_factor;
        }
        y = y * cs + (d < half_dim ? -other_y : other_y) * sn;
    }
    out[i + d] = attention_word<T>(y);
    if (!is_q) {
        const auto value = reinterpret_cast<const half*>(a.v);
        reinterpret_cast<T*>(a.v_ready)[i + d] = attention_word<T>(__half2float(value[i + d]));
    }
}

template<typename T>
__global__ void apply_gate(const half* q, const T* attention, half* out,
                           size_t count, int head_dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    size_t gate_base = (i / head_dim * 2 + 1) * head_dim;
    float g = __half2float(q[gate_base + i % head_dim]);
    out[i] = __float2half(attention_float(attention[i]) / (1.0f + expf(-g)));
}

}

extern "C" int ampweave_qwen_prepare_attention(cudaStream_t stream, const AmpWeaveQwenAttention* call) {
    if (!stream || !call) return cudaErrorInvalidValue;
    auto a = *call;
    if (!a.k || !a.v || !a.k_ready || !a.v_ready || !a.k_norm || !a.positions ||
        a.rows < 1 || a.rows > 4096 ||
        (a.head_dim != 128 && a.head_dim != 256) || a.q_heads < 0 || a.q_heads > 128 ||
        a.kv_heads < 1 || a.kv_heads > 128 ||
        (a.q_heads && (!a.q || !a.q_ready || !a.q_norm ||
                       a.kv_heads > a.q_heads || a.q_heads % a.kv_heads)) ||
        a.rotary_dim < 2 || a.rotary_dim > a.head_dim || a.rotary_dim % 2 ||
        (a.mrope_positions && !a.mrope_axes) ||
        !(a.theta > 0) || !(a.eps > 0))
        return cudaErrorInvalidValue;
    const dim3 grid(a.q_heads + a.kv_heads, a.rows);
    if (a.fp16) prepare<half><<<grid, a.head_dim, 0, stream>>>(a);
    else prepare<__nv_bfloat16><<<grid, a.head_dim, 0, stream>>>(a);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_attention_gate(cudaStream_t stream, const uint16_t* q,
    const uint16_t* attention, uint16_t* out, int rows, int heads, int dim, int fp16) {
    if (!stream || !q || !attention || !out || rows < 1 || rows > 4096 ||
        heads < 1 || heads > 128 || (dim != 128 && dim != 256))
        return cudaErrorInvalidValue;
    size_t count = size_t(rows) * heads * dim;
    if (fp16) {
        apply_gate<<<(count + 127) / 128, 128, 0, stream>>>(reinterpret_cast<const half*>(q),
            reinterpret_cast<const half*>(attention), reinterpret_cast<half*>(out), count, dim);
    } else {
        apply_gate<<<(count + 127) / 128, 128, 0, stream>>>(reinterpret_cast<const half*>(q),
            reinterpret_cast<const __nv_bfloat16*>(attention), reinterpret_cast<half*>(out), count, dim);
    }
    return cudaPeekAtLastError();
}
