#include <cuda_runtime.h>
#include <cfloat>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>

namespace {
using Bf = cutlass::bfloat16_t;

__global__ void causal_bias(uint16_t* bias, int rows, int keys, int pitch) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < rows * pitch) {
        const int visible = keys - rows + at / pitch + 1;
        bias[at] = at % pitch < visible ? 0 : 0xff80;
    }
}
__global__ void causal_bias_f32(float* bias, int rows, int pitch) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < rows * pitch)
        bias[at] = at % pitch <= at / pitch ? 0.f : -FLT_MAX / 4.f;
}
template<int Queries, int Keys, int MaxHead, bool Bias>
using Attention = PyTorchMemEffAttention::AttentionKernel<
    Bf, cutlass::arch::Sm80, true, Queries, Keys, MaxHead, true, Bias>;

template<class Kernel>
int launch(cudaStream_t stream, const typename Kernel::scalar_t* q,
        const typename Kernel::scalar_t* k, const typename Kernel::scalar_t* v,
        typename Kernel::output_t* out, const typename Kernel::scalar_t* bias,
        float* accum, int rows, int keys, int heads, int kv_heads, int width,
        int query_pitch, int kv_pitch, int bias_pitch, float scale) {
    typename Kernel::Params p{};
    p.query_ptr = q;
    p.key_ptr = k;
    p.value_ptr = v;
    p.attn_bias_ptr = bias;
    p.output_ptr = out;
    p.output_accum_ptr = accum;
    p.scale = scale;
    p.head_dim = p.head_dim_value = width;
    p.num_queries = rows;
    p.num_keys = keys;
    p.q_strideM = query_pitch;
    p.k_strideM = p.v_strideM = kv_pitch;
    p.q_strideH = p.k_strideH = p.v_strideH = width;
    p.o_strideM = width * heads;
    p.bias_strideM = bias_pitch;
    p.num_batches = 1;
    p.num_heads = heads;
    p.q_heads_per_kv = heads / kv_heads;
    constexpr auto kernel = PyTorchMemEffAttention::attention_kernel_batched_impl<Kernel>;
    constexpr int smem = sizeof(typename Kernel::SharedStorage);
    try {
        if (!Kernel::check_supported(p)) return cudaErrorNotSupported;
    } catch (cudaError_t error) {
        return error;
    }
    if (smem > 48 * 1024) {
        const auto rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (rc != cudaSuccess) return rc;
    }
    kernel<<<p.getBlocksGrid(), p.getThreadsGrid(), smem, stream>>>(p);
    return cudaPeekAtLastError();
}
}

extern "C" int ampweave_reference_causal_bias(cudaStream_t stream, uint16_t* out,
        int rows, int keys, int pitch) {
    if (!stream || !out || rows < 1 || keys < rows || keys > 65536 ||
        pitch < keys || pitch > 65536 || pitch % 8 || size_t(rows) * pitch > 8388608)
        return cudaErrorInvalidValue;
    causal_bias<<<(rows * pitch + 255) / 256, 256, 0, stream>>>(out, rows, keys, pitch);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_reference_efficient(cudaStream_t stream, const Bf* q, const Bf* k,
        const Bf* v, Bf* out, const Bf* bias, float* accum, int rows, int keys, int heads,
        int width, int stride, int bias_pitch, float scale) {
    if (!stream || !q || !k || !v || !out || rows < 1 || keys < rows || keys > 65536 ||
        heads < 1 || heads > 64 || width < 1 || width > 384 ||
        stride < heads * width || !(scale > 0.f))
        return cudaErrorInvalidValue;
    if (width == 128 && bias && bias_pitch >= keys)
        return launch<Attention<64, 128, 128, true>>(
            stream, q,k,v,out,bias,nullptr,rows,keys,heads,heads,width,stride,stride,bias_pitch,scale);
    if (width == 384 && !bias && accum)
        return launch<Attention<32, 128, 65536, true>>(
            stream, q,k,v,out,nullptr,accum,rows,keys,heads,heads,width,stride,stride,0,scale);
    return cudaErrorNotSupported;
}

extern "C" int ampweave_reference_conditioner_f32(cudaStream_t stream, const float* q,
        const float* k, const float* v, float* out, float* bias, int rows,
        int heads, int kv_heads, int bias_pitch, float scale) {
    if (!stream || !q || !k || !v || !out || !bias || rows < 1 || rows > 65536 ||
        heads < 1 || heads > 64 || kv_heads < 1 || heads % kv_heads ||
        bias_pitch < rows || bias_pitch % 8 || size_t(rows) * bias_pitch > 8388608 ||
        !(scale > 0.f))
        return cudaErrorInvalidValue;
    if (rows > 1) {
        causal_bias_f32<<<(rows * bias_pitch + 255) / 256, 256, 0, stream>>>(
            bias, rows, bias_pitch);
        if (const auto err = cudaPeekAtLastError(); err != cudaSuccess) return err;
    }
    using F32 = PyTorchMemEffAttention::AttentionKernel<
        float, cutlass::arch::Sm80, true, 64, 128, 128, true, true>;
    return launch<F32>(stream, q, k, v, out, rows > 1 ? bias : nullptr, nullptr,
        rows, rows, heads, kv_heads, 128, heads * 128, kv_heads * 128, bias_pitch, scale);
}
