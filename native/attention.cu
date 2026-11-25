#include "abi.h"
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>

template <typename T>
int run_paged(cudaStream_t stream, const MeshifyPaged& x) {
    using namespace flashinfer;
    using Params = BatchPrefillPagedParams<T, T, T, int32_t>;
    auto unconst = [](const void* p) { return const_cast<T*>(static_cast<const T*>(p)); };
    paged_kv_t<T, int32_t> paged(x.kv_heads, x.page_size, 128, x.sequences,
        QKVLayout::kNHD, unconst(x.k), unconst(x.v), x.pages, x.page_indptr, x.tails);
    Params p(unconst(x.q), paged, nullptr, x.q_indptr, nullptr, nullptr, static_cast<T*>(x.o),
             nullptr, nullptr, x.query_heads, x.query_heads * 128, 128, -1, 0.f,
             0.08838834764831845f, 1.f, 1.f);
    p.request_indices = x.request_indices;
    p.qo_tile_indices = x.qo_tile_indices;
    p.kv_tile_indices = x.kv_tile_indices;
    p.o_indptr = x.o_indptr;
    p.kv_chunk_size_ptr = x.kv_chunk_size;
    p.padded_batch_size = x.tiles;
    return BatchPrefillWithPagedKVCacheDispatched<true, 16, 128, 128, PosEncodingMode::kNone,
        false, MaskMode::kCausal, false, DefaultAttention<false, false, false, false>, Params>(
            p, nullptr, nullptr, false, stream);
}

extern "C" int meshify_paged_attention(cudaStream_t stream, const MeshifyPaged* p) {
    if (!stream || !p || !p->q || !p->k || !p->v || !p->o || !p->q_indptr || !p->page_indptr
        || !p->pages || !p->tails || !p->request_indices || !p->qo_tile_indices
        || !p->kv_tile_indices || !p->o_indptr || !p->kv_chunk_size || p->sequences < 1
        || p->sequences > 4 || p->tiles < 1 || p->query_heads <= 0 || p->kv_heads <= 0
        || p->query_heads % p->kv_heads || (p->page_size != 16 && p->page_size != 256))
        return cudaErrorInvalidValue;
    try {
        return p->fp16 ? run_paged<half>(stream, *p) : run_paged<nv_bfloat16>(stream, *p);
    } catch (...) {
        return cudaErrorNotSupported;
    }
}
