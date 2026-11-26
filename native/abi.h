#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

extern "C" {
int meshify_marlin_repack(cudaStream_t, const uint32_t*, uint32_t*, int k, int n);
int meshify_marlin_bf16(cudaStream_t, const void* a, const void* w, const void* s, const void* z,
                       void* out, void* reduce, int* locks, int m, int k, int n, int sms, int shared);

struct MeshifyPaged {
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
int meshify_paged_attention(cudaStream_t, const MeshifyPaged*);
int meshify_paged_exl3_wide_prefill(cudaStream_t, const MeshifyPaged*);

int meshify_exl3_reconstruct(cudaStream_t, const uint16_t* packed, const uint16_t* su,
                            const uint16_t* sv, uint16_t* w, int k, int n, int bits, int codebook);
int meshify_exl3_rotated_prefix(cudaStream_t, const uint16_t* packed,
                               uint16_t* w, int k, int n, int codebook);
int meshify_exl3_gemv_blocks_per_sm(int* blocks);
int meshify_exl3_gemv(cudaStream_t, const uint16_t* x, const uint16_t* packed,
                     const uint16_t* su, const uint16_t* sv, uint16_t* out,
                     uint16_t* rotated, int k, int n, int max_blocks);
int meshify_exl3_mlp_dot(cudaStream_t, const uint16_t* x, const uint16_t* packed,
                        const uint16_t* su, const uint16_t* sv, uint16_t* out,
                        float* partial, int k, int n);
int meshify_exl3_mlp_rows(cudaStream_t, const uint16_t* x, const uint16_t* packed,
                         const uint16_t* su, const uint16_t* sv, uint16_t* out,
                         float* partial, int m, int k, int n);
int meshify_exl3_resident_mlp(cudaStream_t, const uint16_t* x, const uint16_t* weights,
                             uint16_t* out, float* partial, int m, int k, int n);

int meshify_blas_create(cudaStream_t, void**);
int meshify_blas_destroy(void*);
int meshify_blas_full_reduce(void*, int enabled);
int meshify_gemm(void* blas, const void* a, const void* w, void* o, int m, int k, int n,
                 int fp16, int transpose_weight, int float_output);
int meshify_awq_dequant(cudaStream_t, const uint32_t* w, const uint32_t* z, const uint16_t* s,
                        uint16_t* out, int k, int n, int fp16_scale);
int meshify_gather(cudaStream_t, const int* ids, const uint16_t* source, uint16_t* out, int rows, int width);
int meshify_norm(cudaStream_t, const uint16_t* x, const uint16_t* w, uint16_t* out,
                  int rows, int width, float eps, int fp16);
int meshify_qk_norm_rope(cudaStream_t, uint16_t* x, const uint16_t* w, const int* positions,
                         int rows, int heads, float eps, float theta, int fp16);
int meshify_append(cudaStream_t, const uint16_t* x, uint16_t* pages,
                    const int* write_rows, int rows, int width);
int meshify_elementwise(cudaStream_t, uint16_t* a, const uint16_t* b, size_t n, int silu, int fp16);
int meshify_greedy(cudaStream_t, const float* logits, float* scores, int32_t* indices,
                  int32_t* winners, int rows, int vocab);
}
