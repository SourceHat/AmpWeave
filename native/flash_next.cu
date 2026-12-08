#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cstdint>

namespace {

constexpr int Threads = 128;

__device__ float sigmoid(float x) {
    return x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x));
}

__device__ float source_value(float x) { return x; }
__device__ float source_value(half x) { return __half2float(x); }

template<typename T>
__global__ void residual_norm(const T* x, const half* w, half* out, int width,
                              int streams, float eps) {
    const size_t at = size_t(blockIdx.x) * width;
    const half* weight = w + (blockIdx.x % streams) * width;
    float sum = 0;
    for (int c = threadIdx.x; c < width; c += Threads) {
        const float v = source_value(x[at + c]);
        sum = fmaf(v, v, sum);
    }
    using Reduce = cub::BlockReduce<float, Threads>;
    __shared__ typename Reduce::TempStorage reduction;
    __shared__ float scale;
    sum = Reduce(reduction).Sum(sum);
    if (!threadIdx.x) scale = rsqrtf(sum / width + eps);
    __syncthreads();
    for (int c = threadIdx.x; c < width; c += Threads)
        out[at + c] = __float2half_rn(source_value(x[at + c]) * scale * (1.f + __half2float(weight[c])));
}

__global__ void draft_join(const half* hidden, const half* embed, float* streams,
                           size_t count, int width, int n_streams) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    const size_t word = (i / (width * n_streams)) * width + i % width;
    streams[i] = __half2float(hidden[i]) + __half2float(embed[word]);
}

__global__ void round_draft_stack(float* x, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count) x[i] = __half2float(__float2half_rn(x[i]));
}

__global__ void vision_expand(const half* values, float* residual, size_t count, int hidden, int streams) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const size_t input = i / (hidden * streams) * hidden + i % hidden;
        residual[i] = __half2float(values[input]);
    }
}

__global__ void to_half(const float* x, half* y, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) y[i] = __float2half_rn(x[i]);
}

__global__ void residual_latent(const float* dots, half* latent, float* inject, int rank,
                                int streams) {
    const int row = blockIdx.x;
    const float* in = dots + size_t(row) * (rank + (inject ? streams : 0));
    for (int k = threadIdx.x; k < rank; k += Threads) {
        const float x = in[k] / streams;
        latent[size_t(row) * rank + k] = __float2half_rn(x * sigmoid(x));
    }
    if (inject && threadIdx.x < streams) {
        const int h = threadIdx.x;
        inject[size_t(row) * streams + h] = 2.f * sigmoid(in[rank + h] / streams);
    }
}

__global__ void residual_mix(const half* normalized, const float* mix_logits, half* out,
                             int rows, int streams, int width) {
    const size_t at = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (at >= size_t(rows) * width) return;
    const size_t row = at / width;
    const int c = at % width;
    float mixed = 0.f;
    for (int h = 0; h < streams; ++h) {
        const size_t i = (row * streams + h) * width + c;
        mixed = fmaf(sigmoid(mix_logits[i]), __half2float(normalized[i]), mixed);
    }
    out[at] = __float2half_rn(mixed / streams);
}

constexpr int CollapseWidth = 2048, CollapseStreams = 4;

__device__ __forceinline__ float collapse_sigmoid(float x) {
    const float y = expf(-fabsf(x));
    return (x >= 0.f ? 1.f : y) / (1.f + y);
}

template<int Vector>
__global__ void collapse_qwen4(const half* normalized, const float* logits,
        half* out, int rows) {
    const size_t base = (size_t(blockIdx.x) * Threads + threadIdx.x) * Vector;
    if (base >= size_t(rows) * CollapseWidth) return;
    const size_t row = base / CollapseWidth;
    const int col = base % CollapseWidth;
    float mixed[Vector]{};
    #pragma unroll
    for (int h = 0; h < CollapseStreams; ++h) {
        const size_t at = (row * CollapseStreams + h) * CollapseWidth + col;
        if constexpr (Vector == 4) {
            const auto score = *reinterpret_cast<const float4*>(logits + at);
            const auto words = *reinterpret_cast<const uint2*>(normalized + at);
            mixed[0] = fmaf(collapse_sigmoid(score.x), __half2float(__ushort_as_half(uint16_t(words.x))), mixed[0]);
            mixed[1] = fmaf(collapse_sigmoid(score.y), __half2float(__ushort_as_half(uint16_t(words.x >> 16))), mixed[1]);
            mixed[2] = fmaf(collapse_sigmoid(score.z), __half2float(__ushort_as_half(uint16_t(words.y))), mixed[2]);
            mixed[3] = fmaf(collapse_sigmoid(score.w), __half2float(__ushort_as_half(uint16_t(words.y >> 16))), mixed[3]);
        } else if constexpr (Vector == 2) {
            const auto score = *reinterpret_cast<const float2*>(logits + at);
            const auto words = __half22float2(*reinterpret_cast<const half2*>(normalized + at));
            mixed[0] = fmaf(collapse_sigmoid(score.x), words.x, mixed[0]);
            mixed[1] = fmaf(collapse_sigmoid(score.y), words.y, mixed[1]);
        } else {
            mixed[0] = fmaf(collapse_sigmoid(logits[at]), __half2float(normalized[at]), mixed[0]);
        }
    }
    if constexpr (Vector >= 2) {
        auto* dst = reinterpret_cast<half2*>(out + base);
        dst[0] = __floats2half2_rn(mixed[0] / CollapseStreams, mixed[1] / CollapseStreams);
        if constexpr (Vector == 4)
            dst[1] = __floats2half2_rn(mixed[2] / CollapseStreams, mixed[3] / CollapseStreams);
    } else {
        out[base] = __float2half_rn(mixed[0] / CollapseStreams);
    }
}

template<int Vector>
int launch_collapse(cudaStream_t stream, const half* x, const float* scores, half* out, int rows) {
    const int blocks = (rows * CollapseWidth + Vector * Threads - 1) / (Vector * Threads);
    collapse_qwen4<Vector><<<blocks, Threads, 0, stream>>>(x, scores, out, rows);
    return cudaPeekAtLastError();
}

__global__ void residual_add(float* x, const float* update, const float* inject,
                             size_t elements, int streams, int width) {
    const size_t at = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (at >= elements) return;
    const size_t head = at / width;
    x[at] = fmaf(inject[head], update[(head / streams) * width + at % width], x[at]);
}

struct Ple {
    const half *key, *value, *kernel;
    const __nv_bfloat16 *norm_key, *norm_query, *norm_conv;
    float *state;
    float *gate;
    half *current, *history;
    int rows, streams, hidden, taps, dilation, position, ring;
    float eps;
};

struct PleStats {
    float key, query, dot, value;
};

struct AddStats {
    __device__ PleStats operator()(const PleStats& a, const PleStats& b) const {
        return {a.key + b.key, a.query + b.query, a.dot + b.dot, a.value + b.value};
    }
};

__global__ void ple_gate(Ple p) {
    const int stream = blockIdx.x % p.streams;
    const int row = blockIdx.x / p.streams;
    const int weight = stream * p.hidden;
    const size_t at = size_t(blockIdx.x) * p.hidden;
    PleStats result{};
    for (int c = threadIdx.x; c < p.hidden; c += Threads) {
        const float k = __half2float(p.key[at + c]);
        const float q = p.state[at + c];
        const float v = __half2float(p.value[size_t(row) * p.hidden + c]);
        const float nk = 1.f + __bfloat162float(p.norm_key[weight + c]);
        const float nq = 1.f + __bfloat162float(p.norm_query[weight + c]);
        result.key = fmaf(k, k, result.key);
        result.query = fmaf(q, q, result.query);
        result.dot = fmaf(k * nk, q * nq, result.dot);
        result.value = fmaf(v, v, result.value);
    }
    using Reduce = cub::BlockReduce<PleStats, Threads>;
    __shared__ typename Reduce::TempStorage reduction;
    __shared__ float rescale;
    result = Reduce(reduction).Reduce(result, AddStats{});
    if (!threadIdx.x) {
        const float k = rsqrtf(result.key / p.hidden + p.eps);
        const float q = rsqrtf(result.query / p.hidden + p.eps);
        const float dot = result.dot * k * q * rsqrtf(float(p.hidden));
        const float gate = sigmoid(copysignf(sqrtf(fabsf(dot)), dot));
        p.gate[blockIdx.x] = gate;
        rescale = gate * rsqrtf(result.value * gate * gate / p.hidden + p.eps);
    }
    __syncthreads();
    for (int c = threadIdx.x; c < p.hidden; c += Threads) {
        const float v = __half2float(p.value[size_t(row) * p.hidden + c]);
        const float norm = 1.f + __bfloat162float(p.norm_conv[weight + c]);
        p.current[at + c] = __float2half_rn(v * rescale * norm);
    }
}

__global__ void ple_conv_add(Ple p) {
    const size_t width = p.streams * p.hidden;
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= size_t(p.rows) * width) return;
    const int row = i / width, c = i % width;
    const int window = (p.taps - 1) * p.dilation;
    float conv = 0.f;
    for (int tap = 0; tap < p.taps; ++tap) {
        const int r = row - window + tap * p.dilation;
        if (p.position + r < 0) continue;
        const half value = r >= 0
            ? p.current[size_t(r) * width + c]
            : p.history[size_t((p.position + r) % p.ring) * width + c];
        conv = fmaf(__half2float(value), __half2float(p.kernel[size_t(c) * p.taps + tap]), conv);
    }
    // The convolution and its activation both have FP16 output in the source.
    conv = __half2float(__float2half_rn(conv));
    const float silu = __half2float(__float2half_rn(conv * sigmoid(conv)));
    const float v = __half2float(p.value[size_t(row) * p.hidden + c % p.hidden]);
    p.state[i] += v * p.gate[i / p.hidden] + silu;
}

__global__ void ple_commit(Ple p, int first, int count) {
    const size_t width = p.streams * p.hidden;
    const size_t at = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (at >= size_t(count) * width) return;
    const int row = first + at / width, c = at % width;
    p.history[size_t((p.position + row) % p.ring) * width + c] = p.current[size_t(row) * width + c];
}

template<int Bits>
__global__ void expand(const uint16_t* rows, const uint32_t* inverse, const half* bias,
                       half* out, int width, int heads, int stride) {
    const size_t row = blockIdx.x;
    const uint16_t* packed = rows + size_t(inverse[row]) * stride;
    const float scale = __half2float(__ushort_as_half(packed[0]));
    const half* add = bias + (row % heads) * width;
    ++packed;
    for (int channel = threadIdx.x; channel < width; channel += blockDim.x) {
        // The 16-bit state continues across channels and wraps at the start.
        uint32_t state = 0;
        #pragma unroll
        for (int bit = 0; bit < 16; bit += Bits) {
            int col = channel - bit / Bits;
            if (col < 0) col += width;
            const int start = col * Bits;
            const int word = start / 16;
            const int shift = start % 16;
            uint32_t chunk = packed[word];
            if (shift + Bits > 16) chunk |= uint32_t(packed[word + 1]) << 16;
            state |= ((chunk >> shift) & ((1u << Bits) - 1)) << bit;
        }
        const uint32_t product = (state & 65535u) * 0x83dcd12du;
        const auto sum = (product & 255u) + ((product >> 8) & 255u)
                       + ((product >> 16) & 255u) + (product >> 24);
        const half value = __float2half_rn(fmaf(1024.f + sum,
            __half2float(__ushort_as_half(0x1eee)), __half2float(__ushort_as_half(0xc931))));
        out[row * width + channel] = __float2half_rn(
            __fadd_rn(__fmul_rn(__half2float(value), scale), __half2float(add[channel])));
    }
}
} // namespace

extern "C" int ampweave_flash_next_ple(cudaStream_t stream, const Ple* call) {
    if (!stream || !call) return cudaErrorInvalidValue;
    const Ple p = *call;
    if (!p.key || !p.value || !p.kernel || !p.norm_key || !p.norm_query || !p.norm_conv ||
        !p.state || !p.gate || !p.current || !p.history ||
        p.rows < 1 || p.rows > 4096 || p.streams < 1 || p.streams > 8 ||
        p.hidden < 1 || p.hidden > 16384 || p.taps < 2 || p.taps > 16 ||
        p.dilation < 1 || p.dilation > 16 || p.position < 0 || p.position > INT32_MAX - p.rows ||
        !(p.eps > 0.f)) return cudaErrorInvalidValue;
    const int width = p.streams * p.hidden;
    const int window = (p.taps - 1) * p.dilation;
    if (p.ring < window || p.ring > window + 32) return cudaErrorInvalidValue;
    const int count = min(p.rows, p.ring);
    ple_gate<<<p.rows * p.streams, Threads, 0, stream>>>(p);
    ple_conv_add<<<(size_t(p.rows) * width + Threads - 1) / Threads, Threads, 0, stream>>>(p);
    ple_commit<<<(size_t(count) * width + Threads - 1) / Threads, Threads, 0, stream>>>(
        p, p.rows - count, count);
    return cudaGetLastError();
}

extern "C" int ampweave_flash_next_residual_norm(cudaStream_t stream, const float* x,
    const half* w, half* out, int rows, int streams, int width, float eps) {
    residual_norm<<<rows * streams, Threads, 0, stream>>>(x, w, out, width, streams, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_flash_next_draft_norm(cudaStream_t stream, const half* x,
    const half* w, half* out, int rows, int streams, int width, float eps) {
    residual_norm<<<rows * streams, Threads, 0, stream>>>(x, w, out, width, streams, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_flash_next_draft_join(cudaStream_t stream, const half* x,
    const half* embed, float* out, int rows, int streams, int width) {
    const size_t count = size_t(rows) * streams * width;
    draft_join<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        x, embed, out, count, width, streams);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_flash_next_draft_round(cudaStream_t stream, float* x, size_t count) {
    round_draft_stack<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(x, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_flash_next_vision_expand(cudaStream_t stream, const half* values,
    float* residual, int rows, int hidden, int streams) {
    if (!stream || !values || !residual || rows < 1 || rows > 4096 || hidden < 1 ||
        hidden > 16384 || streams < 1 || streams > 8) return cudaErrorInvalidValue;
    const size_t count = size_t(rows) * hidden * streams;
    vision_expand<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        values, residual, count, hidden, streams);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_flash_next_to_half(cudaStream_t stream, const float* x, half* y, size_t count) {
    if (!stream || !x || !y || !count) return cudaErrorInvalidValue;
    to_half<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(x, y, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_flash_next_residual_latent(cudaStream_t stream, const float* dots,
    half* latent, float* inject, int rows, int rank, int streams) {
    residual_latent<<<rows, Threads, 0, stream>>>(dots, latent, inject, rank, streams);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_flash_next_residual_mix(cudaStream_t stream, const half* normalized,
    const float* logits, half* out, int rows, int streams, int width) {
    if (width == CollapseWidth && streams == CollapseStreams && rows >= 128
        && ((uintptr_t(normalized) | uintptr_t(logits) | uintptr_t(out)) & 15) == 0) {
        if (rows < 256) return launch_collapse<2>(stream, normalized, logits, out, rows);
        return launch_collapse<4>(stream, normalized, logits, out, rows);
    }
    const int elements = rows * width;
    residual_mix<<<(elements + Threads - 1) / Threads, Threads, 0, stream>>>(
        normalized, logits, out, rows, streams, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_flash_next_residual_add(cudaStream_t stream, float* x,
    const float* update, const float* inject, int rows, int streams, int width) {
    const size_t elements = size_t(rows) * streams * width;
    residual_add<<<(elements + Threads - 1) / Threads, Threads, 0, stream>>>(
        x, update, inject, elements, streams, width);
    return cudaPeekAtLastError();
}

__global__ void gather_ngram_bf16(const nv_bfloat16* rows, const uint32_t* inverse, half* out,
                                  int width) {
    const auto* input = rows + size_t(inverse[blockIdx.x]) * width;
    for (int col = threadIdx.x; col < width; col += blockDim.x)
        out[size_t(blockIdx.x) * width + col] = __float2half_rn(__bfloat162float(input[col]));
}

extern "C" int ampweave_flash_next_expand(cudaStream_t stream, const uint16_t* rows,
        const uint32_t* inverse, const half* bias, half* out, int count, int width, int heads,
        int bits) {
    if (!stream || !rows || !inverse || !out || count <= 0 || heads <= 0 ||
        width < 16 || width > 4096 || count % heads)
        return cudaErrorInvalidValue;
    if (bits == 16) {
        gather_ngram_bf16<<<count, 128, 0, stream>>>(
            reinterpret_cast<const nv_bfloat16*>(rows), inverse, out, width);
        return cudaPeekAtLastError();
    }
    if (!bias || bits < 2 || bits > 8) return cudaErrorInvalidValue;
    const int stride = 1 + (bits * width + 15) / 16;
    #define AMPWEAVE_EXPAND(B) case B: expand<B><<<count, 128, 0, stream>>>(rows, inverse, bias, out, width, heads, stride); break
    switch (bits) {
        AMPWEAVE_EXPAND(2); AMPWEAVE_EXPAND(3); AMPWEAVE_EXPAND(4); AMPWEAVE_EXPAND(5);
        AMPWEAVE_EXPAND(6); AMPWEAVE_EXPAND(7); AMPWEAVE_EXPAND(8);
        default: return cudaErrorInvalidValue;
    }
    #undef AMPWEAVE_EXPAND
    return cudaPeekAtLastError();
}

namespace {
template<int Width>
__global__ void residual_add_norm(float* x, const float* update, const float* inject,
        const half* weights, half* normalized, int streams, float eps) {
    const size_t base = size_t(blockIdx.x) * Width;
    const size_t update_base = size_t(blockIdx.x / streams) * Width;
    const auto* w = weights + (blockIdx.x % streams) * Width;
    const float gate = inject[blockIdx.x];
    const int t = threadIdx.x;
    float values[Width / Threads];
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < Width / Threads; ++i) {
        const int c = t + i * Threads;
        const float v = fmaf(gate, update[update_base + c], x[base + c]);
        x[base + c] = v;
        values[i] = v;
        sum = fmaf(v, v, sum);
    }
    using Reduce = cub::BlockReduce<float, Threads>;
    __shared__ typename Reduce::TempStorage reduction;
    __shared__ float scale;
    sum = Reduce(reduction).Sum(sum);
    if (!t) scale = rsqrtf(sum / Width + eps);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Width / Threads; ++i) {
        const int c = t + i * Threads;
        normalized[base + c] = __float2half_rn(values[i] * scale * (1.f + __half2float(w[c])));
    }
}
}

extern "C" int ampweave_flash_next_residual_add_norm(cudaStream_t stream, float* x,
        const float* update, const float* inject, const half* weights, half* normalized,
        int rows, int streams, int width, float eps) {
    if (width != 2048) return cudaErrorInvalidValue;
    residual_add_norm<2048><<<rows * streams, Threads, 0, stream>>>(
        x, update, inject, weights, normalized, streams, eps);
    return cudaPeekAtLastError();
}
