#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

struct AmpWeaveGdn {
    const uint16_t* input;
    const void* gate;
    const float* a;
    const float* b;
    const void* conv_weight;
    const float* a_log;
    const float* dt_bias;
    const float* norm_weight;
    uint16_t* conv_state;
    float* delta_state;
    uint16_t* convolved;
    float* normalized_qk;
    uint16_t* reduced;
    uint16_t* output;
    uint16_t* conv_checkpoints;
    float* delta_checkpoints;
    int checkpoint_rows;
    int rows;
    int key_heads;
    int value_heads;
    int key_dim;
    int value_dim;
    int conv_taps;
    float norm_eps;
    int tiled_heads;
    int channelwise;
    int sigmoid_output;
    float beta_scale;
};

struct AmpWeaveGdnSavedRows {
    uint16_t* input;
    float* a;
    float* b;
};

extern "C" int ampweave_qwen_gdn(cudaStream_t, const AmpWeaveGdn*);
extern "C" int ampweave_qwen_gdn_prefill(cudaStream_t, const AmpWeaveGdn*);
extern "C" int ampweave_qwen_gdn_batch(cudaStream_t, const AmpWeaveGdn*, int count);
extern "C" int ampweave_qwen_gdn_capture(
    cudaStream_t, const AmpWeaveGdn*, int count, const AmpWeaveGdnSavedRows*);
