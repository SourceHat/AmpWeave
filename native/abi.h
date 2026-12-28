#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

struct AmpWeaveStockBank {
    const uint16_t* packed;
    const uint16_t* suh;
    const uint16_t* svh;
};

extern "C" size_t ampweave_stock_expert_workspace(int rows, int experts, int hidden,
                                                int intermediate, int top_k);
extern "C" int ampweave_stock_experts(cudaStream_t stream, const AmpWeaveStockBank* gate_up,
    const AmpWeaveStockBank* down, const void* input, const int* ids, const float* route,
    void* output, void* workspace, size_t bytes, int rows, int experts, int hidden,
    int intermediate, int top_k, float gate_cap, float up_cap);

extern "C" {
int ampweave_marlin_repack(cudaStream_t, const uint32_t*, uint32_t*, int k, int n);
int ampweave_marlin_bf16(cudaStream_t, const void* a, const void* w, const void* s, const void* z,
                       void* out, void* reduce, int* locks, int m, int k, int n, int sms, int shared);

struct AmpWeavePaged {
    const void* q;
    const void* k;
    const void* v;
    void* o;
    int32_t* q_indptr;
    int32_t* page_indptr;
    int32_t* pages;
    int32_t* tails;
    int32_t* request_indices;
    int32_t* qo_tile_indices;
    int32_t* kv_tile_indices;
    int32_t* o_indptr;
    int32_t* kv_chunk_size;
    int32_t sequences;
    int32_t tiles;
    int32_t query_heads;
    int32_t kv_heads;
    int32_t page_size;
    int32_t fp16;
};
int ampweave_paged_attention(cudaStream_t, const AmpWeavePaged*);
int ampweave_paged_exl3_wide_prefill(cudaStream_t, const AmpWeavePaged*);

int ampweave_exl3_reconstruct(cudaStream_t, const uint16_t* packed, const uint16_t* su,
                            const uint16_t* sv, uint16_t* w, int k, int n, int bits, int codebook);
int ampweave_exl3_reconstruct_span(cudaStream_t, const uint16_t* packed, const uint16_t* su,
                                 const uint16_t* sv, uint16_t* w,
                                 int k, int n, int first, int width, int tile_words, int codebook);
int ampweave_exl3_mul1_decode(cudaStream_t, const uint16_t* input, const uint16_t* packed,
                            const uint16_t* su, const uint16_t* sv, uint16_t* out,
                            float* partial, int k, int n, int tile_words);
int ampweave_exl3_mul1_logits(cudaStream_t, const uint16_t* input, const uint16_t* packed,
                            const uint16_t* su, const uint16_t* sv, float* out,
                            float* partial, int rows, int k, int n, int tile_words);
int ampweave_exl3_mul1_rows(cudaStream_t, const uint16_t* input, const uint16_t* packed,
                          const uint16_t* su, const uint16_t* sv, uint16_t* out,
                          float* partial, int rows, int k, int n, int tile_words);
int ampweave_exl3_rotated_prefix(cudaStream_t, const uint16_t* packed,
                               uint16_t* w, int k, int n, int codebook);
int ampweave_exl3_gemv_blocks_per_sm(int* blocks);
int ampweave_exl3_gemv(cudaStream_t, const uint16_t* x, const uint16_t* packed,
                     const uint16_t* su, const uint16_t* sv, uint16_t* out,
                     uint16_t* rotated, int k, int n, int max_blocks);
int ampweave_exl3_mlp_dot(cudaStream_t, const uint16_t* x, const uint16_t* packed,
                        const uint16_t* su, const uint16_t* sv, uint16_t* out,
                        float* partial, int k, int n);
int ampweave_exl3_mlp_rows(cudaStream_t, const uint16_t* x, const uint16_t* packed,
                         const uint16_t* su, const uint16_t* sv, uint16_t* out,
                         float* partial, int m, int k, int n);
int ampweave_exl3_resident_mlp(cudaStream_t, const uint16_t* x, const uint16_t* weights,
                             uint16_t* out, float* partial, int m, int k, int n);

int ampweave_blas_create(cudaStream_t, void**);
int ampweave_blas_destroy(void*);
int ampweave_blas_full_reduce(void*, int enabled);
int ampweave_gemm(void* blas, const void* a, const void* w, void* o, int m, int k, int n,
                 int fp16, int transpose_weight, int float_output);
int ampweave_awq_dequant(cudaStream_t, const uint32_t* w, const uint32_t* z, const uint16_t* s,
                        uint16_t* out, int k, int n, int fp16_scale);
int ampweave_gather(cudaStream_t, const int* ids, const uint16_t* source, uint16_t* out, int rows, int width);
int ampweave_norm(cudaStream_t, const uint16_t* x, const uint16_t* w, uint16_t* out,
                  int rows, int width, float eps, int fp16);
int ampweave_qk_norm_rope(cudaStream_t, uint16_t* x, const uint16_t* w, const int* positions,
                         int rows, int heads, float eps, float theta, int fp16);
int ampweave_append(cudaStream_t, const uint16_t* x, uint16_t* pages,
                    const int* write_rows, int rows, int width);
int ampweave_elementwise(cudaStream_t, uint16_t* a, const uint16_t* b, size_t n, int silu, int fp16);
int ampweave_greedy(cudaStream_t, const float* logits, float* scores, int32_t* indices,
                  int32_t* winners, int rows, int vocab);
int ampweave_mistral5_wide_read_rms(cudaStream_t, float* out, const float* residual,
                  const float* read, const float* norm, int hidden, int streams, float eps);
int ampweave_mistral5_wide_write(cudaStream_t, float* residual, const float* value,
                  const float* extra, const float* write, const float* retain,
                  int hidden, int streams, float max_forget);
int ampweave_mistral5_rms_f32(cudaStream_t, float* out, const float* x,
                  const float* weight, int width, float eps);
int ampweave_mistral5_sqrelu(cudaStream_t, float* values, int count, float clamp);
int ampweave_mistral5_f32_to_f16(cudaStream_t, const float* input, unsigned short* output, int count);
int ampweave_mistral5_silu_mul(cudaStream_t, float* values, const float* gate, int count);
int ampweave_mistral5_axpy(cudaStream_t, float* output, const float* input, float scale, int count);
int ampweave_mistral5_mxfp4_expert_up(cudaStream_t, float* out, const float* latent,
    const uint64_t* ids, const int32_t* experts, int top, int latent_dim, int intermediate, float clamp);
int ampweave_mistral5_q2k_expert_down(cudaStream_t, float* out, const float* hidden,
    const uint64_t* ids, const int32_t* experts, const float* weights,
    int top, int intermediate, int latent_dim);
int ampweave_mistral5_router_topk(cudaStream_t, const float* logits, const float* bias,
    int32_t* ids, float* weights, int experts, int top, float scale);
int ampweave_mistral5_kv_store(cudaStream_t, uint8_t* cache_k, uint8_t* cache_v,
    const float* k, const float* v, int pos, int width, int bytes);
int ampweave_mistral5_mqa(cudaStream_t, float* out, const float* q, const uint8_t* cache_k,
    const uint8_t* cache_v, const int32_t* selected, int count, int heads, int kv_heads, int dim, int bytes);
int ampweave_mistral5_layer_norm_f32(cudaStream_t, float* out, const float* x,
    const float* weight, const float* bias, int width, float eps);
int ampweave_mistral5_dsa_append(cudaStream_t, uint8_t* cache, const float* key, int pos, int width, int bytes);
int ampweave_mistral5_dsa_scores(cudaStream_t, float* scores, const float* qi,
    const float* wi, const uint8_t* cache, int length, int heads, int dim, int bytes);
int ampweave_mistral5_dsa_topk(cudaStream_t, int32_t* selected, float* scores,
    int length, int top_k);
int ampweave_mistral5_grouped_rms(cudaStream_t, float* values, const float* weight,
    int groups, int width, float eps);
int ampweave_mistral5_conv1d_silu(cudaStream_t, float* out, float* history,
                  const float* input, const float* weights, int channels, int taps);
int ampweave_mistral5_gdp_scan(cudaStream_t, float* out, float* state, const float* q,
                  const float* k, const float* v, const float* decay, const float* beta,
                  const float* a_log, const float* dt_bias, int q_heads, int v_heads,
                  int q_dim, int v_dim, int householder, float decay_lower_bound);
int ampweave_gguf_q8_project_many(cudaStream_t, const uint8_t* w0, const uint8_t* w1,
    const uint8_t* w2, float* o0, float* o1, float* o2, const void* input,
    int k, int n0, int n1, int n2);
}
