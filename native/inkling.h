#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void *key, *value, *key_scale, *value_scale;
} InklingQ8;

typedef struct {
    int rows, q_heads, kv_heads, base, window, relative_extent, splits;
    const int32_t *position;
} InklingAttention;

int ampweave_inkling_q8_pack(void *stream, const void *key, const void *value,
    const InklingQ8 *pending, int rows, int kv_heads);
int ampweave_inkling_q8_attention(void *stream, const void *query, const void *relative,
    const void *sink, const InklingQ8 *old, const InklingQ8 *pending, const int32_t *pages,
    void *output, float *partial, float *maxima, float *denom, const InklingAttention *shape);
int ampweave_inkling_q8_attention_partitioned(void *stream, const void *query,
    const void *relative, const void *sink, const InklingQ8 *old, const InklingQ8 *pending,
    const int32_t *pages, void *output, float *partial, float *maxima, float *denom,
    const InklingAttention *shape, int partition_keys);
int ampweave_inkling_q8_commit(void *stream, const InklingQ8 *old, const InklingQ8 *pending,
    const int32_t *pages, int rows, int kv_heads, int base, int window, const int32_t *position);

typedef struct { const void *ptr; int type; } InklingView;
typedef struct { InklingView values[16]; } InklingStates;

int ampweave_inkling_norm(void *, InklingView, InklingView, void *, const int *, int, int, int,
    int, float, float, float);
int ampweave_inkling_combine(void *, InklingView, InklingView, InklingView, InklingView, void *, int, int, int);
int ampweave_inkling_join(void *, const void *, const void *, void *, int, int);
int ampweave_inkling_state_attention(void *, const InklingStates *, const float *, float *, int, int, int);
int ampweave_inkling_conv(void *, const void *, InklingView, const void *, void *, void *, int, int, int, int, int, const int32_t *);
int ampweave_inkling_cast(void *, InklingView, void *, int, int);
int ampweave_inkling_route(void *, const float *, const float *, int32_t *, float *, int, int, int, float);
int ampweave_inkling_softcap(void *, const float *, float *, int, float);
int ampweave_inkling_vision_embed(void *,const void *,const void *,const void *,const void *,
    const int32_t *,void *,int,int,int,int);
int ampweave_inkling_vision_norm(void *,const void *,const void *,const void *,void *,int,int,float);
int ampweave_inkling_vision_affine(void *,const void *,const void *,const void *,void *,int,int,int);
int ampweave_inkling_vision_attention(void *,const void *,const void *,const void *,const int32_t *,
    void *,void *,void *,int,int,float);

#ifdef __cplusplus
}
#endif
