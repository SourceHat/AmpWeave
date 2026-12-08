#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// All pointers except the stream denote CUDA memory. One workspace per in-flight launch.
typedef struct {
    const int8_t *gate_up;
    const float *gate_up_scale;
    const void *kept_bf16;
    const uint32_t *columns;
    const int8_t *down;
    const float *down_scale;
} AmpWeaveWeights;

size_t ampweave_expert_workspace(int rows, int experts, int hidden, int intermediate, int top_k);
int ampweave_experts(void *stream, const AmpWeaveWeights *weights, const void *input_bf16,
    const int32_t *expert_ids, const float *route_weights, void *output_bf16, void *workspace,
    size_t workspace_bytes, int rows, int experts, int hidden, int intermediate, int top_k,
    float gate_cap, float up_cap, int path);

#ifdef __cplusplus
}
#endif
