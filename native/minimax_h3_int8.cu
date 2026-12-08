#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include <exception>

extern "C" void launch_quant_qk_per_thread_int8(
    const void*, void*, void*, const void*, void*, void*, int, int, int, int, int, int,
    int, int, int, int, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    int, void*, cudaStream_t);
extern "C" void launch_quant_v_int8_kernel(
    const void*, void*, void*, int, int, int, int, int,
    int64_t, int64_t, int64_t, int, cudaStream_t);
extern "C" void launch_sage_attn_kernel(
    const void*, const void*, const void*, void*, const void*, const void*, const void*,
    const void*, int64_t, int64_t, int64_t, int64_t, int,
    int, int, int, int, int, int, int,
    int64_t, int, int64_t, int64_t, int, int64_t, int64_t, int64_t, int,
    int64_t, int, int64_t, float, int, cudaStream_t, const float*);

extern "C" int ampweave_h3_int8_attention(cudaStream_t stream,
        void* query_and_output, const void* key, const void* value,
        void* qi, void* ki, void* vi, void* qs, void* ks, void* vs, void* anchors,
        int rows, int heads) {
    constexpr int width = 128, bf16 = 2;
    if (!stream || !query_and_output || !key || !value || !qi || !ki || !vi
        || !qs || !ks || !vs || !anchors || rows <= 0 || heads <= 0
        || heads > 64 || rows > INT_MAX / (heads * width)) {
        return cudaErrorInvalidValue;
    }
    const int cta_k = rows > 1024 ? 128 : 64;
    const int padded = (rows + cta_k - 1) / cta_k * cta_k;
    const int stride = heads * width;
    const int64_t head = int64_t(rows) * width;
    const int64_t v_head = int64_t(padded) * width;
    const int64_t batch = heads * head;
    constexpr float scale = 0.08838834764831844f; // 1 / sqrt(128)
    try {
        launch_quant_qk_per_thread_int8(
            query_and_output, qi, qs, key, ki, ks,
            1, heads, rows, heads, rows, width, 128, 32, cta_k, cta_k,
            batch, width, stride, batch, width, stride, bf16, anchors, stream);
        launch_quant_v_int8_kernel(
            value, vi, vs, 1, heads, rows, width, padded,
            batch, width, stride, bf16, stream);
        // The kernel reads INT8 scratch, so the attention result can reuse Q.
        launch_sage_attn_kernel(
            qi, ki, vi, query_and_output, qs, ks, vs, nullptr, 0, 0, 0, 0, -1,
            cta_k, 1, rows, rows, heads, heads, width,
            batch, width, head, batch, width, head, heads * v_head, v_head, padded,
            batch, stride, width, scale, bf16, stream, nullptr);
    } catch (const std::exception&) {
        const auto error = cudaGetLastError();
        return error == cudaSuccess ? cudaErrorUnknown : error;
    }
    return cudaPeekAtLastError();
}
