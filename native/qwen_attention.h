#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

struct AmpWeaveQwenAttention {
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    const float* q_norm;
    const float* k_norm;
    const int32_t* positions;
    uint16_t* q_ready;
    uint16_t* k_ready;
    uint16_t* v_ready;
    int rows;
    int q_heads;
    int kv_heads;
    int head_dim;
    int rotary_dim;
    float eps;
    float theta;
    const float* yarn_inv_freq;
    float yarn_attention_factor;
    const int32_t* mrope_positions;
    const uint8_t* mrope_axes;
    int fp16;
};

extern "C" int ampweave_qwen_prepare_attention(cudaStream_t, const AmpWeaveQwenAttention*);
extern "C" int ampweave_qwen_attention_gate(cudaStream_t, const uint16_t*, const uint16_t*,
    uint16_t*, int rows, int heads, int dim, int fp16);
