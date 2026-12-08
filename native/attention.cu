#include "abi.h"
#include "inkling.h"
#include <algorithm>
#include <math_constants.h>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>

template <typename T, uint32_t QueryTile = 16>
int run_paged(cudaStream_t stream, const AmpWeavePaged& x) {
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
    return BatchPrefillWithPagedKVCacheDispatched<true, QueryTile, 128, 128, PosEncodingMode::kNone,
        false, MaskMode::kCausal, false, DefaultAttention<false, false, false, false>, Params>(
            p, nullptr, nullptr, false, stream);
}

static bool valid_paged(cudaStream_t stream, const AmpWeavePaged* p) {
    return stream && p && p->q && p->k && p->v && p->o && p->q_indptr && p->page_indptr
        && p->pages && p->tails && p->request_indices && p->qo_tile_indices
        && p->kv_tile_indices && p->o_indptr && p->kv_chunk_size && p->sequences >= 1
        && p->sequences <= 4 && p->tiles >= 1 && p->query_heads > 0 && p->kv_heads > 0
        && p->query_heads % p->kv_heads == 0 && (p->page_size == 16 || p->page_size == 256);
}

extern "C" int ampweave_paged_attention(cudaStream_t stream, const AmpWeavePaged* p) {
    if (!valid_paged(stream, p))
        return cudaErrorInvalidValue;
    try {
        return p->fp16 ? run_paged<half>(stream, *p) : run_paged<nv_bfloat16>(stream, *p);
    } catch (...) {
        return cudaErrorNotSupported;
    }
}

extern "C" int ampweave_paged_exl3_wide_prefill(cudaStream_t stream, const AmpWeavePaged* p) {
    constexpr int DecodeTiles = 2;
    constexpr int PrefillTiles = 256 * 5 / 64;
    if (!valid_paged(stream, p) || p->fp16 != 1 || p->page_size != 256 ||
        p->query_heads != 40 || p->kv_heads != 8 || p->sequences != 3 ||
        p->tiles != DecodeTiles + PrefillTiles)
        return cudaErrorInvalidValue;
    // Rust packs the decode indices first. Both launches keep the original
    // query offsets and write to disjoint rows on the same owner stream.
    AmpWeavePaged decode = *p;
    decode.tiles = DecodeTiles;
    AmpWeavePaged prefill = *p;
    prefill.tiles = PrefillTiles;
    prefill.request_indices += DecodeTiles;
    prefill.qo_tile_indices += DecodeTiles;
    prefill.kv_tile_indices += DecodeTiles;
    try {
        const auto status = run_paged<half>(stream, decode);
        if (status != cudaSuccess) return status;
        return run_paged<half, 64>(stream, prefill);
    } catch (...) {
        return cudaErrorNotSupported;
    }
}

template<int Width>
static int dense_fp16_attention(cudaStream_t stream, const void* q, const void* k, const void* v,
        void* out, int rows, int keys, int query_heads, int kv_heads, float scale) {
    if (!stream || !q || !k || !v || !out || rows < 1 || keys < 1 ||
        query_heads < 1 || query_heads > 64 || kv_heads < 1 ||
        query_heads % kv_heads || !(scale > 0) ||
        uint64_t(rows) * query_heads * Width > INT32_MAX ||
        uint64_t(keys) * kv_heads * Width > INT32_MAX) return cudaErrorInvalidValue;
    using namespace flashinfer;
    using Params = SinglePrefillParams<half, half, half>;
    auto read = [](const void* p) { return const_cast<half*>(static_cast<const half*>(p)); };
    Params p(read(q), read(k), read(v),
        nullptr, static_cast<half*>(out), nullptr, nullptr, query_heads, kv_heads, rows, keys,
        query_heads * Width, Width, kv_heads * Width, Width, Width, -1, 0.f, scale, 1.f, 1.f);
    try {
        return SinglePrefillWithKVCacheDispatched<Width, Width, PosEncodingMode::kNone, false,
            MaskMode::kNone, false, DefaultAttention<false, false, false, false>, Params>(
                p, nullptr, stream);
    } catch (...) {
        return cudaErrorNotSupported;
    }
}

template<int Width>
static int vision_attention(cudaStream_t stream, void* q, void* k, void* v,
        void* out, int rows, int query_heads, int kv_heads, float scale) {
    if (rows > 65536) return cudaErrorInvalidValue;
    return dense_fp16_attention<Width>(
        stream, q, k, v, out, rows, rows, query_heads, kv_heads, scale);
}

extern "C" int ampweave_vision_attention_128(cudaStream_t s, void* q, void* k, void* v,
        void* out, int rows, int heads, float scale) {
    return vision_attention<128>(s, q, k, v, out, rows, heads, heads, scale);
}

extern "C" int ampweave_vision_attention_64(cudaStream_t s, void* q, void* k, void* v,
        void* out, int rows, int heads, float scale) {
    return vision_attention<64>(s, q, k, v, out, rows, heads, heads, scale);
}

extern "C" int ampweave_dense_fp16_attention_128(cudaStream_t s, const void* q, const void* k,
        const void* v, void* out, int rows, int keys, int heads) {
    return dense_fp16_attention<128>(s, q, k, v, out, rows, keys, heads, heads, 0.08838834764831845f);
}

namespace {
template<flashinfer::MaskMode Mask, int Head = 128>
int image_attention(cudaStream_t stream, const void* q, const void* k, const void* v,
        void* out, int rows, int keys, int heads, int kv_heads, float scale = 0.08838834764831845f) {
    using namespace flashinfer;
    using Bf = nv_bfloat16;
    using Params = SinglePrefillParams<Bf, Bf, Bf>;
    auto read = [](const void* p) { return const_cast<Bf*>(static_cast<const Bf*>(p)); };
    Params p(read(q), read(k), read(v), nullptr, static_cast<Bf*>(out), nullptr, nullptr,
        heads, kv_heads, rows, keys, heads * Head, Head, kv_heads * Head, Head, Head, -1, 0.f,
        scale, 1.f, 1.f);
    return SinglePrefillWithKVCacheDispatched<Head, Head, PosEncodingMode::kNone,
        false, Mask, false, DefaultAttention<false, false, false, false>, Params>(p, nullptr, stream);
}

using LtxDense = flashinfer::SinglePrefillParams<nv_bfloat16, nv_bfloat16, nv_bfloat16>;

struct LtxBiasParams : LtxDense {
    using LtxDense::LtxDense;
    const float* bias;
    unsigned mode, first, end;
};

struct LtxAttentionBias : flashinfer::AttentionVariantBase {
    static constexpr bool use_softmax = true;
    float sm_scale_log2;
    uint32_t window_left;

    template<typename Params>
    __device__ __host__ LtxAttentionBias(const Params& params, uint32_t, uint8_t*)
        : sm_scale_log2(flashinfer::math::log2e), window_left(params.kv_len) {}

    REGISTER_LOGITS_TRANSFORM(params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
        float bias = 0.f;
        if (qo_idx < params.qo_len && kv_idx < params.kv_len) {
            if (params.mode == 1) {
                bias = params.bias[kv_idx];
            } else if (params.mode == 2) {
                bias = params.bias[uint64_t(qo_idx) * params.kv_len + kv_idx];
            } else if (qo_idx < params.first && kv_idx >= params.first && kv_idx < params.end) {
                bias = params.bias[kv_idx - params.first];
            } else if (qo_idx >= params.first && qo_idx < params.end && kv_idx < params.first) {
                bias = params.bias[qo_idx - params.first];
            }
        }
        return logits * params.sm_scale + bias;
    })
};

template<int Head>
int ltx_attention(cudaStream_t stream, const void* q, const void* k, const void* v,
        void* out, int rows, int keys, int heads, const float* bias, unsigned mode,
        unsigned first, unsigned end) {
    using namespace flashinfer;
    const float scale = 1.f / sqrtf(float(Head));
    if (!bias)
        return image_attention<MaskMode::kNone, Head>(stream, q, k, v, out, rows, keys,
            heads, heads, scale);
    auto read = [](const void* ptr) { return const_cast<nv_bfloat16*>(static_cast<const nv_bfloat16*>(ptr)); };
    LtxBiasParams p(read(q), read(k), read(v), nullptr, static_cast<nv_bfloat16*>(out),
        nullptr, nullptr, heads, heads, rows, keys, heads * Head, Head, heads * Head, Head,
        Head, -1, 0.f, scale, 1.f, 1.f);
    p.bias = bias;
    p.mode = mode;
    p.first = first;
    p.end = end;
    return SinglePrefillWithKVCacheDispatched<Head, Head, PosEncodingMode::kNone,
        false, MaskMode::kNone, false, LtxAttentionBias, LtxBiasParams>(p, nullptr, stream);
}
}

extern "C" int ampweave_ltx_attention(cudaStream_t stream, const void* q, const void* k,
        const void* v, void* out, int rows, int keys, int heads, int dim, const float* bias,
        unsigned mode, unsigned first, unsigned end) {
    if (!stream || !q || !k || !v || !out || rows < 1 || keys < 1 || heads < 1 ||
        (dim != 64 && dim != 128) || uint64_t(rows) * heads * dim > INT32_MAX ||
        uint64_t(keys) * heads * dim > INT32_MAX || mode > 3 || (mode != 0) != (bias != nullptr) ||
        (mode == 3 && (first >= end || rows != keys || end > unsigned(rows))))
        return cudaErrorInvalidValue;
    try {
        return dim == 64 ? ltx_attention<64>(stream, q, k, v, out, rows, keys, heads, bias, mode, first, end)
                         : ltx_attention<128>(stream, q, k, v, out, rows, keys, heads, bias, mode, first, end);
    } catch (...) {
        return cudaErrorNotSupported;
    }
}

extern "C" int ampweave_qwen_image_attention(cudaStream_t stream, const void* q,
        const void* k, const void* v, void* out, int rows, int keys, int heads, int causal) {
    if (!stream || !q || !k || !v || !out || rows < 1 || keys < rows || keys > 65536 ||
        heads < 1 || heads > 64 || (causal != 0 && causal != 1)) return cudaErrorInvalidValue;
    try {
        return causal ? image_attention<flashinfer::MaskMode::kCausal>(stream, q, k, v, out, rows, keys, heads, heads)
                      : image_attention<flashinfer::MaskMode::kNone>(stream, q, k, v, out, rows, keys, heads, heads);
    } catch (...) {
        return cudaErrorNotSupported;
    }
}

extern "C" int ampweave_dense_bf16_attention_128(cudaStream_t stream, const void* q,
        const void* k, const void* v, void* out, int rows, int keys, int heads) {
    if (!stream || !q || !k || !v || !out || rows < 1 || keys < rows ||
        heads < 1 || heads > 64 || uint64_t(keys) * heads * 128 > INT32_MAX)
        return cudaErrorInvalidValue;
    try {
        return image_attention<flashinfer::MaskMode::kNone>(stream, q, k, v, out, rows, keys, heads, heads);
    } catch (...) {
        return cudaErrorNotSupported;
    }
}

extern "C" int ampweave_qwen3vl_attention(cudaStream_t stream, const void* q, const void* k,
        const void* v, void* out, int rows, int heads, int kv_heads) {
    if (!stream || !q || !k || !v || !out || rows < 1 || rows > 65536 ||
        heads < 1 || heads > 64 || kv_heads < 1 || heads % kv_heads) return cudaErrorInvalidValue;
    try {
        return image_attention<flashinfer::MaskMode::kCausal>(
            stream, q, k, v, out, rows, rows, heads, kv_heads);
    } catch (...) {
        return cudaErrorNotSupported;
    }
}

extern "C" int ampweave_qwen3vl_vision_attention(cudaStream_t stream, const void* q,
        const void* k, const void* v, void* out, int rows, int heads, int logical_dim) {
    if (!stream || !q || !k || !v || !out || rows < 1 || rows > 65536 ||
        heads < 1 || heads > 64 || logical_dim < 4 || logical_dim > 128)
        return cudaErrorInvalidValue;
    try {
        return image_attention<flashinfer::MaskMode::kNone>(
            stream, q, k, v, out, rows, rows, heads, heads, 1.f / sqrtf(float(logical_dim)));
    } catch (...) {
        return cudaErrorNotSupported;
    }
}

namespace {

__global__ void vision_window_64(const half* q, const half* k, const half* v,
        const half* sinks, half* out, int rows, int q_heads, int kv_heads, int window) {
    constexpr unsigned Mask = 0xffffffff;
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    const int row = group / q_heads;
    if (row >= rows) return;
    const int head = group % q_heads;
    const int kv_head = head / (q_heads / kv_heads);
    const int out_index = group * 64 + lane;
    const float q0 = __half2float(q[out_index]);
    const float q1 = __half2float(q[out_index + 32]);
    const float sink = sinks ? __half2float(sinks[head]) : 0.f;
    float max_score = -CUDART_INF_F, mass = 0.f, sum0 = 0.f, sum1 = 0.f;
    for (int j = max(0, row - window); j <= min(rows - 1, row + window); ++j) {
        const int index = (j * kv_heads + kv_head) * 64 + lane;
        float dot = fmaf(q1, __half2float(k[index + 32]), q0 * __half2float(k[index]));
        for (int d = 16; d != 0; d >>= 1)
            dot += __shfl_down_sync(Mask, dot, d);
        const float score = __shfl_sync(Mask, dot, 0) * .125f + (j == 0 ? sink : 0.f);
        const float maximum = fmaxf(max_score, score);
        const float old = expf(max_score - maximum);
        const float add = expf(score - maximum);
        mass = fmaf(old, mass, add);
        sum0 = fmaf(add, __half2float(v[index]), old * sum0);
        sum1 = fmaf(add, __half2float(v[index + 32]), old * sum1);
        max_score = maximum;
    }
    out[out_index] = __float2half(sum0 / mass);
    out[out_index + 32] = __float2half(sum1 / mass);
}

} // namespace

extern "C" int ampweave_mimo_vision_attention_64(cudaStream_t stream, void* q, void* k, void* v,
        const void* sinks, void* out, int rows, int q_heads, int kv_heads, int window) {
    if (window == 0 && !sinks)
        return vision_attention<64>(stream, q, k, v, out, rows, q_heads, kv_heads, .125f);
    if (!stream || !q || !k || !v || !out || rows < 1 || rows > 65536 ||
        q_heads < 1 || q_heads > 64 || kv_heads < 1 || q_heads % kv_heads ||
        window < 1 || window > 4096)
        return cudaErrorInvalidValue;
    vision_window_64<<<(rows * q_heads + 3) / 4, 128, 0, stream>>>(
        static_cast<const half*>(q), static_cast<const half*>(k), static_cast<const half*>(v),
        static_cast<const half*>(sinks), static_cast<half*>(out), rows, q_heads, kv_heads, window);
    return cudaGetLastError();
}

namespace {

using Bf = nv_bfloat16;
constexpr int Q8Head = 256;

__global__ void unpack_q8(InklingQ8 cache, const int32_t* pages,
    Bf* k, Bf* v, int begin, int length, int width) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int pos = begin + i / width;
    if (pos >= begin + length) return;
    const int page = pages[pos / 256];
    const size_t src = (size_t(page) * 256 + pos % 256) * width + i % width;
    const auto sk = __half2float(static_cast<const half*>(cache.key_scale)[src / 32]);
    const auto sv = __half2float(static_cast<const half*>(cache.value_scale)[src / 32]);
    const uint32_t kk = reinterpret_cast<const uint32_t*>(cache.key)[src / 4];
    const uint32_t vv = reinterpret_cast<const uint32_t*>(cache.value)[src / 4];
    #pragma unroll
    for (int word = 0; word < 4; ++word) {
        k[i + word] = __float2bfloat16_rn(float(int8_t(kk >> (8 * word))) * sk);
        v[i + word] = __float2bfloat16_rn(float(int8_t(vv >> (8 * word))) * sv);
    }
}

template<typename T, int Width>
__global__ void merge_q8_segment(const T* tile, const float* lse, float* acc,
    float* combined, T* final, bool first, bool last) {
    const int row_head = blockIdx.x;
    const size_t i = size_t(row_head) * Width + threadIdx.x;
    float value = float(tile[i]);
    float total = lse[row_head];
    if (!first) {
        const float prev = combined[row_head];
        const float peak = fmaxf(total, prev);
        const float a = exp2f(prev - peak);
        const float b = exp2f(total - peak);
        value = (acc[i] * a + value * b) / (a + b);
        total = peak + log2f(a + b);
    }
    // Every thread must read the old logsumexp before the first updates it.
    __syncthreads();
    if (last) {
        final[i] = T(value);
    } else {
        acc[i] = value;
        if (threadIdx.x == 0) combined[row_head] = total;
    }
}

template<flashinfer::MaskMode Mask>
int q8_flash(cudaStream_t stream, Bf* q, Bf* k, Bf* v, Bf* out, float* lse,
    int rows, int keys, int q_heads, int kv_heads) {
    using namespace flashinfer;
    using Params = SinglePrefillParams<Bf, Bf, Bf>;
    Params p(q, k, v, nullptr, out, lse, nullptr, q_heads, kv_heads, rows, keys,
        q_heads * Q8Head, Q8Head, kv_heads * Q8Head, Q8Head, Q8Head, -1, 0.f, 0.0625f, 1.f, 1.f);
    return SinglePrefillWithKVCacheDispatched<Q8Head, Q8Head, PosEncodingMode::kNone,
        false, Mask, false, DefaultAttention<false, false, false, false>, Params>(p, nullptr, stream);
}

}

extern "C" int ampweave_prefill_dense_256(cudaStream_t stream, void* query,
    void* key, void* value, void* output, int rows, int keys, int q_heads, int kv_heads) {
    if (!stream || !query || !key || !value || !output ||
        rows < 1 || rows > 4096 || keys < rows || keys > 2097152 ||
        q_heads < 1 || q_heads > 128 || kv_heads < 1 || q_heads % kv_heads)
        return cudaErrorInvalidValue;
    try {
        return q8_flash<flashinfer::MaskMode::kCausal>(stream,
            static_cast<Bf*>(query), static_cast<Bf*>(key), static_cast<Bf*>(value),
            static_cast<Bf*>(output), nullptr, rows, keys, q_heads, kv_heads);
    } catch (...) {
        return cudaErrorNotSupported;
    }
}

extern "C" int ampweave_prefill_q8_256(cudaStream_t stream, const void* query,
    const InklingQ8* cache, const int32_t* pages, void* output, void* workspace,
    size_t bytes, int rows, int q_heads, int kv_heads, int base) {
    if (!stream || !query || !cache || !pages || !output || !workspace ||
        rows < 1 || rows > 4096 || q_heads < 1 || q_heads > 128 ||
        kv_heads < 1 || q_heads % kv_heads || base < 0 || base > 2097152)
        return cudaErrorInvalidValue;
    const int row_heads = rows * q_heads;
    const size_t output_words = size_t(row_heads) * Q8Head;
    const size_t aligned_heads = (row_heads + 31) / 32 * 32;
    const size_t fixed = output_words * (sizeof(Bf) + sizeof(float)) + 2 * aligned_heads * sizeof(float);
    const int width = kv_heads * Q8Head;
    if (bytes < fixed) return cudaErrorInvalidValue;
    const int segment = int(std::min<size_t>(8192, (bytes - fixed) / (2 * sizeof(Bf) * width)));
    if (segment < rows) return cudaErrorInvalidValue;
    auto* acc = static_cast<float*>(workspace);
    auto* tile = reinterpret_cast<Bf*>(acc + output_words);
    auto* lse = reinterpret_cast<float*>(tile + output_words);
    auto* combined = lse + aligned_heads;
    auto* k = reinterpret_cast<Bf*>(combined + aligned_heads);
    auto* v = k + size_t(segment) * width;
    auto* q = const_cast<Bf*>(static_cast<const Bf*>(query));
    auto* out = static_cast<Bf*>(output);
    try {
        // Historical segments are fully visible. The final segment holds the
        // current rows and uses the causal mask.
        for (int begin = 0; begin <= base;) {
            const bool first = begin == 0;
            const bool last = begin == base;
            const int length = last ? rows : std::min(segment, base - begin);
            unpack_q8<<<(length * width + 511) / 512, 128, 0, stream>>>(*cache, pages, k, v, begin, length, width);
            auto status = cudaPeekAtLastError();
            if (status != cudaSuccess) return status;
            auto dest = first && last ? out : tile;
            const int code = last
                ? q8_flash<flashinfer::MaskMode::kCausal>(stream, q, k, v, dest, lse, rows, length, q_heads, kv_heads)
                : q8_flash<flashinfer::MaskMode::kNone>(stream, q, k, v, dest, lse, rows, length, q_heads, kv_heads);
            if (code) return code;
            if (first && last) return cudaSuccess;
            merge_q8_segment<Bf, Q8Head><<<row_heads, Q8Head, 0, stream>>>(
                tile, lse, acc, combined, out, first, last);
            status = cudaPeekAtLastError();
            if (status != cudaSuccess || last) return status;
            begin += length;
        }
    } catch (...) {
        return cudaErrorNotSupported;
    }
    return cudaErrorInvalidValue;
}

namespace {
constexpr int MiMoK = 192, MiMoV = 128;

__global__ void unpack_mimo(const void* data, const void* scales, const int32_t* pages,
    half* output, int begin, int length, int width) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int pos = begin + i / width;
    if (pos >= begin + length) return;
    const size_t slot = pages ? size_t(pages[pos / 256]) * 256 + pos % 256 : size_t(pos);
    const size_t src = slot * width + i % width;
    const float scale = __half2float(static_cast<const half*>(scales)[src / 32]);
    const uint32_t packed = static_cast<const uint32_t*>(data)[src / 4];
    #pragma unroll
    for (int word = 0; word < 4; ++word)
        output[i + word] = __float2half_rn(float(int8_t(packed >> (8 * word))) * scale);
}

template<flashinfer::MaskMode Mask>
int flash_mimo(cudaStream_t stream, half* q, half* k, half* v, half* out, float* lse,
    int rows, int keys, int q_heads, int kv_heads) {
    using namespace flashinfer;
    using Params = SinglePrefillParams<half, half, half>;
    Params p(q, k, v, nullptr, out, lse, nullptr, q_heads, kv_heads, rows, keys,
        q_heads * MiMoK, MiMoK, kv_heads * MiMoK, MiMoK, MiMoK, -1, 0.f,
        0.07216878364870322f, 1.f, 1.f);
    p.v_stride_n = kv_heads * MiMoV;
    p.v_stride_h = MiMoV;
    return SinglePrefillWithKVCacheDispatched<MiMoK, MiMoV, PosEncodingMode::kNone,
        false, Mask, false, DefaultAttention<false, false, false, false>, Params>(p, nullptr, stream);
}
}

// Read the committed pages and the pending rows separately. Both remain in
// their original Q8 storage and only Pending::commit writes the page pool.
extern "C" int ampweave_mimo_flash_q8(cudaStream_t stream, const void* query,
    const InklingQ8* cache, const InklingQ8* pending, const int32_t* pages, void* output,
    void* workspace, size_t bytes, int rows, int q_heads, int kv_heads, int base) {
    if (!stream || !query || !cache || !pending || !pages || !output || !workspace ||
        rows < 1 || rows > 4096 || q_heads < 1 || q_heads > 128 ||
        kv_heads < 1 || q_heads % kv_heads || base < 0 || base > 2097152 - rows)
        return cudaErrorInvalidValue;
    const int row_heads = rows * q_heads;
    const size_t words = size_t(row_heads) * MiMoV;
    const size_t heads = (row_heads + 31) / 32 * 32;
    const size_t fixed = words * (sizeof(half) + sizeof(float)) + 2 * heads * sizeof(float);
    const int k_width = kv_heads * MiMoK, v_width = kv_heads * MiMoV;
    if (bytes < fixed) return cudaErrorInvalidValue;
    const int segment = int(std::min<size_t>(8192, (bytes - fixed) / (sizeof(half) * (k_width + v_width))));
    if (segment < rows) return cudaErrorInvalidValue;
    auto* acc = static_cast<float*>(workspace);
    auto* tile = reinterpret_cast<half*>(acc + words);
    auto* lse = reinterpret_cast<float*>(tile + words);
    auto* combined = lse + heads;
    auto* k = reinterpret_cast<half*>(combined + heads);
    auto* v = k + size_t(segment) * k_width;
    auto* q = const_cast<half*>(static_cast<const half*>(query));
    auto* out = static_cast<half*>(output);
    try {
        for (int begin = 0; begin <= base;) {
            const bool first = begin == 0, last = begin == base;
            const int length = last ? rows : std::min(segment, base - begin);
            const auto& source = last ? *pending : *cache;
            const auto* indices = last ? nullptr : pages;
            const int offset = last ? 0 : begin;
            unpack_mimo<<<(length * k_width + 511) / 512, 128, 0, stream>>>(
                source.key, source.key_scale, indices, k, offset, length, k_width);
            unpack_mimo<<<(length * v_width + 511) / 512, 128, 0, stream>>>(
                source.value, source.value_scale, indices, v, offset, length, v_width);
            auto status = cudaPeekAtLastError();
            if (status != cudaSuccess) return status;
            auto* dest = first && last ? out : tile;
            const int code = last
                ? flash_mimo<flashinfer::MaskMode::kCausal>(stream, q, k, v, dest, lse, rows, length, q_heads, kv_heads)
                : flash_mimo<flashinfer::MaskMode::kNone>(stream, q, k, v, dest, lse, rows, length, q_heads, kv_heads);
            if (code || (first && last)) return code;
            merge_q8_segment<half, MiMoV><<<row_heads, MiMoV, 0, stream>>>(
                tile, lse, acc, combined, out, first, last);
            status = cudaPeekAtLastError();
            if (status != cudaSuccess || last) return status;
            begin += length;
        }
    } catch (...) {
        return cudaErrorNotSupported;
    }
    return cudaErrorInvalidValue;
}
