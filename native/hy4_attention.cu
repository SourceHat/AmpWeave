#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

extern "C" int ampweave_stable_bf16_gemm(cudaStream_t, const __nv_bfloat16*, const __nv_bfloat16*,
    void*, int, int, int, int, int, int, size_t, size_t, size_t);
extern "C" int ampweave_stable_fp16_batched_f32(cudaStream_t, const half*, const half*, float*,
    int, int, int, int, bool, int, size_t, size_t, size_t);

namespace {
using Bf = __nv_bfloat16;
constexpr int Latent = 512, Rope = 64, Key = Latent + Rope, Threads = 128;
constexpr float InvH32 = 0.1767766952966369f;

struct Row {
    uint8_t codes[Latent];
    half scales[Latent / 32];
    Bf rope[Rope];
};
static_assert(sizeof(Row) == 672);

struct Phase {
    float frequency;
    int axis;
};

struct Geometry {
    int rows, projection_rows, heads, nope, value, keys, tile, selection_stride;
};

struct Attention {
    const Row* cache;
    const int* selected;
    const half* private_keys;
    const Bf *query, *projection;
    const float* sink;
    const half* phases;
    Bf *headwise, *latent;
    half *rotated, *gathered, *prob;
    float *scores, *weighted;
};

struct Correction {
    const int* slots;
    const Bf* gate;
    const float *sink, *relative_bias, *gate_bias;
    float* weighted;
    int keys, step;
};

__device__ float butterfly(float x) {
    for (int bit = 1; bit < 32; bit *= 2) {
        const float y = __shfl_xor_sync(0xffffffff, x, bit);
        x = (threadIdx.x & bit) ? y - x : x + y;
    }
    return x;
}

__device__ float sum_block(float x, float* buf) {
    buf[threadIdx.x] = x;
    __syncthreads();
    for (int d = Threads / 2; d; d /= 2) {
        if (threadIdx.x < d) buf[threadIdx.x] += buf[threadIdx.x + d];
        __syncthreads();
    }
    return buf[0];
}

__device__ Bf rotate(const Bf* x, const half* phase, int d) {
    // Phases are rounded to BF16 before being used; FP16 would lose small angles.
    const auto p = reinterpret_cast<const Bf*>(phase);
    const float u = __bfloat162float(x[d]);
    const float v = __bfloat162float(x[d ^ 1]);
    return __float2bfloat16_rn(__fadd_rn(
        __fmul_rn(u, __bfloat162float(p[d / 2])),
        __fmul_rn((d & 1) ? v : -v, __bfloat162float(p[Rope / 2 + d / 2]))));
}

__global__ void make_phases(const uint32_t* positions, const Phase* table, Bf* out) {
    const int i = threadIdx.x, row = blockIdx.x;
    const Phase p = table[i];
    float s, c;
    sincosf(float(positions[size_t(row) * 3 + p.axis]) * p.frequency, &s, &c);
    out[size_t(row) * Rope + i] = __float2bfloat16_rn(c);
    out[size_t(row) * Rope + Rope / 2 + i] = __float2bfloat16_rn(s);
}

__global__ void pack_cache(const Bf* raw, const Bf* weight, const half* phases,
        const int* slots, Row* pool, float eps) {
    const int row = blockIdx.x, t = threadIdx.x;
    const Bf* x = raw + size_t(row) * Key;
    Row& dst = pool[slots[row]];
    __shared__ float partial[Threads];
    float sum = 0.f;
    for (int d = t; d < Latent; d += Threads) {
        const float u = __bfloat162float(x[d]);
        sum = fmaf(u, u, sum);
    }
    const float rms = rsqrtf(sum_block(sum, partial) / Latent + eps);
    for (int d = t; d < Latent; d += Threads) {
        const float norm = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[d]) * rms));
        const float y = __bfloat162float(__float2bfloat16_rn(norm * __bfloat162float(weight[d])));
        // The original EXL3 cache takes FP16 latents before applying H32.
        const float rotated = butterfly(__half2float(__float2half_rn(y))) * InvH32;
        float peak = fabsf(rotated) + 1e-10f;
        for (int bit = 1; bit < 32; bit *= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, bit));
        const int code = __float2int_rd(fmaf(rotated * (1.f / peak), 128.f, 128.f));
        dst.codes[d] = uint8_t(max(0, min(255, code)));
        if (!(d & 31)) dst.scales[d / 32] = __float2half_rn(peak);
    }
    if (t < Rope) dst.rope[t] = rotate(x + Latent, phases + size_t(row) * Rope, t);
}

__global__ void copy_rows(Row* pool, const int2* pairs) {
    const auto p = pairs[blockIdx.x];
    const auto* src = reinterpret_cast<const uint4*>(pool + p.x);
    auto* dst = reinterpret_cast<uint4*>(pool + p.y);
    if (threadIdx.x < sizeof(Row) / sizeof(uint4)) dst[threadIdx.x] = src[threadIdx.x];
}

__global__ void prepare_private_keys(const Bf* raw, const Bf* weight, const half* phases,
        half* keys, float eps) {
    const int row = blockIdx.x, t = threadIdx.x;
    const Bf* x = raw + size_t(row) * Key;
    half* dst = keys + size_t(row) * Key;
    __shared__ float partial[Threads];
    float sum = 0.f;
    for (int d = t; d < Latent; d += Threads) {
        const float v = __bfloat162float(x[d]);
        sum = fmaf(v, v, sum);
    }
    const float rms = rsqrtf(sum_block(sum, partial) / Latent + eps);
    for (int d = t; d < Latent; d += Threads) {
        const Bf n = __float2bfloat16_rn(__bfloat162float(x[d]) * rms);
        const Bf y = __float2bfloat16_rn(__bfloat162float(n) * __bfloat162float(weight[d]));
        dst[d] = __float2half_rn(butterfly(__bfloat162float(y)) * InvH32);
    }
    if (t < Rope)
        dst[Latent + t] = __float2half_rn(__bfloat162float(rotate(x + Latent,
            phases + size_t(row) * Rope, t)));
}

__global__ void draft_selection(const int* recall, int width, int* selected,
        int stride, int first, bool causal) {
    const int row = blockIdx.x;
    int* dst = selected + size_t(first + row) * stride;
    for (int i = threadIdx.x; i < stride; i += blockDim.x) {
        // Nonnegative entries are target pages. -1 is padding; other negatives
        // refer to the private draft plane and never address a target page.
        dst[i] = i < width ? recall[i]
            : causal && i - width <= row ? -2 - (first + i - width) : -1;
    }
}

__global__ void gather_keys(Attention a, const int* selected, int keys, int stride) {
    const int slot = selected[size_t(blockIdx.y) * stride + blockIdx.x];
    half* out = a.gathered + (size_t(blockIdx.y) * keys + blockIdx.x) * Key;
    if (a.private_keys && slot < -1) {
        const half* src = a.private_keys + size_t(-2 - slot) * Key;
        for (int d = threadIdx.x; d < Key; d += Threads) out[d] = src[d];
        return;
    }
    for (int d = threadIdx.x; d < Latent; d += Threads) {
        float value = 0.f;
        if (slot >= 0) {
            const Row& row = a.cache[slot];
            value = (float(row.codes[d]) - 127.5f) * (__half2float(row.scales[d / 32]) / 128.f);
        }
        out[d] = __float2half_rn(value);
    }
    if (threadIdx.x < Rope) {
        const float r = slot >= 0 ? __bfloat162float(a.cache[slot].rope[threadIdx.x]) : 0.f;
        out[Latent + threadIdx.x] = __float2half_rn(r);
    }
}

__global__ void gather_keys_by_warp(Attention a, const int* selected, int keys, int stride) {
    const int i = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (i >= keys) return;
    const int slot = selected[size_t(blockIdx.y) * stride + i];
    half* out = a.gathered + (size_t(blockIdx.y) * keys + i) * Key;
    if (slot < 0) {
        constexpr int vectors = Key * sizeof(half) / sizeof(uint4);
        auto* dst = reinterpret_cast<uint4*>(out);
        if (a.private_keys && slot < -1) {
            const auto* src = reinterpret_cast<const uint4*>(
                a.private_keys + size_t(-2 - slot) * Key);
            for (int j = lane; j < vectors; j += 32) dst[j] = src[j];
        } else {
            for (int j = lane; j < vectors; j += 32) dst[j] = uint4{};
        }
        return;
    }
    const Row& row = a.cache[slot];
    const auto* codes = reinterpret_cast<const uint32_t*>(row.codes);
    auto* pairs = reinterpret_cast<half2*>(out);
    for (int d = lane; d < Latent / 4; d += 32) {
        const auto word = codes[d];
        const float scale = __half2float(row.scales[d / 8]) / 128.f;
        pairs[2 * d] = __floats2half2_rn((float(word & 255) - 127.5f) * scale,
            (float((word >> 8) & 255) - 127.5f) * scale);
        pairs[2 * d + 1] = __floats2half2_rn((float((word >> 16) & 255) - 127.5f) * scale,
            (float(word >> 24) - 127.5f) * scale);
    }
    const auto xy = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row.rope)[lane]);
    pairs[Latent / 2 + lane] = __floats2half2_rn(xy.x, xy.y);
}

__global__ void split_query(Attention a, Geometry g) {
    const int row = blockIdx.x / g.heads, head = blockIdx.x % g.heads;
    Bf* out = a.headwise + (size_t(head) * g.projection_rows + row) * g.nope;
    if (row >= g.rows) {
        for (int d = threadIdx.x; d < g.nope; d += Threads) out[d] = __float2bfloat16_rn(0.f);
        return;
    }
    const Bf* q = a.query + size_t(blockIdx.x) * (g.nope + Rope);
    for (int d = threadIdx.x; d < g.nope; d += Threads) out[d] = q[d];
    if (threadIdx.x < Rope) {
        const Bf x = rotate(q + g.nope, a.phases + size_t(row) * Rope, threadIdx.x);
        a.rotated[size_t(blockIdx.x) * Key + Latent + threadIdx.x] =
            __float2half_rn(__bfloat162float(x));
    }
}

__global__ void rotate_query(Attention a, Geometry g) {
    const int row = blockIdx.x / g.heads, head = blockIdx.x % g.heads;
    const Bf* q = a.latent + (size_t(head) * g.projection_rows + row) * Latent;
    half* out = a.rotated + size_t(blockIdx.x) * Key;
    const float scale = __half2float(__float2half_rn(InvH32));
    for (int d = threadIdx.x; d < Latent; d += Threads) {
        const float x = __half2float(__float2half_rn(__bfloat162float(q[d])));
        out[d] = __float2half_rn(butterfly(x) * scale);
    }
}

template<bool ScaleScores>
__global__ void sink_softmax(Attention a, const int* selected, Geometry g,
        int selected_stride, const float* relative_bias, int step, float scale) {
    const int head = blockIdx.x % g.heads, row = blockIdx.x / g.heads;
    const int t = threadIdx.x;
    const float sink = a.sink[head];
    const float* scores = a.scores + size_t(blockIdx.x) * g.keys;
    const int* keys = selected + size_t(row) * selected_stride;
    half* out = a.prob + size_t(blockIdx.x) * g.keys;
    __shared__ float partial[Threads];
    float peak = sink;
    const float* bias = relative_bias ? relative_bias + head * 16 : nullptr;
    auto score = [&](int i) {
        const float value = ScaleScores ? __fmul_rn(scores[i], scale) : scores[i];
        return value + (bias ? bias[step - i] : 0.f);
    };
    for (int i = t; i < g.keys; i += Threads)
        if (keys[i] != -1) peak = fmaxf(peak, score(i));
    partial[t] = peak;
    __syncthreads();
    for (int d = Threads / 2; d; d /= 2) {
        if (t < d) partial[t] = fmaxf(partial[t], partial[t + d]);
        __syncthreads();
    }
    peak = partial[0];
    __syncthreads(); // Preserve the max until every thread reads it.
    float mass = t == 0 ? expf(sink - peak) : 0.f;
    for (int i = t; i < g.keys; i += Threads)
        if (keys[i] != -1) mass += expf(score(i) - peak);
    const float inv = 1.f / sum_block(mass, partial);
    for (int i = t; i < g.keys; i += Threads)
        out[i] = __float2half_rn(keys[i] == -1 ? 0.f :
            expf(score(i) - peak) * inv);
}

__global__ void inverse_h32(Attention a, Geometry g, int start) {
    const int head = blockIdx.x % g.heads, row = start + blockIdx.x / g.heads;
    const float* src = a.weighted + size_t(blockIdx.x) * Latent;
    Bf* dst = a.latent + (size_t(head) * g.projection_rows + row) * Latent;
    const float scale = __half2float(__float2half_rn(InvH32));
    for (int d = threadIdx.x; d < Latent; d += Threads) {
        const float x = __half2float(__float2half_rn(src[d]));
        dst[d] = __float2bfloat16_rn(__half2float(__float2half_rn(butterfly(x) * scale)));
    }
}

__global__ void corrected_inverse(Attention a, Correction c, Geometry g, int start) {
    const int head = blockIdx.x % g.heads, row = start + blockIdx.x / g.heads;
    const size_t index = size_t(blockIdx.x) * Latent;
    const float mix = tanhf(__bfloat162float(c.gate[row * g.heads + head]) +
        c.gate_bias[head * 16 + c.step]);
    Bf* dst = a.latent + (size_t(head) * g.projection_rows + row) * Latent;
    for (int d = threadIdx.x; d < Latent; d += Threads) {
        const float y = fmaf(c.weighted[index + d], mix, a.weighted[index + d]);
        dst[d] = __float2bfloat16_rn(butterfly(y) * InvH32);
    }
}

template <bool Gated>
__global__ void copy_heads(Bf* output, const Bf* headwise, int rows, int stride, int heads, int value) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * heads * value) return;
    const int h = i / value % heads, r = i / value / heads, d = i % value;
    const Bf x = headwise[(size_t(h) * stride + r) * value + d];
    if constexpr (Gated) {
        const Bf g = __float2bfloat16_rn(1.f / (1.f + expf(-__bfloat162float(output[i]))));
        output[i] = __float2bfloat16_rn(__bfloat162float(g) * __bfloat162float(x));
    } else {
        output[i] = x;
    }
}
}

extern "C" int ampweave_hy4_cache_write(cudaStream_t s, const Bf* raw, const Bf* weight,
        const uint32_t* positions, const Phase* table, half* phases, const int* slots,
        Row* pool, int rows, float eps) {
    if (!s || !raw || !weight || !positions || !table || !phases || !slots || !pool ||
        rows < 1 || !(eps > 0.f)) return cudaErrorInvalidValue;
    make_phases<<<rows, Rope / 2, 0, s>>>(positions, table, reinterpret_cast<Bf*>(phases));
    pack_cache<<<rows, Threads, 0, s>>>(raw, weight, phases, slots, pool, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_cache_copy(cudaStream_t s, Row* pool, const int2* pairs, int count) {
    if (!s || !pool || !pairs || count < 1) return cudaErrorInvalidValue;
    copy_rows<<<count, 64, 0, s>>>(pool, pairs);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_draft_keys(cudaStream_t s, const Bf* raw, const Bf* weight,
        const uint32_t* positions, const Phase* table, half* phases, half* keys,
        int rows, float eps) {
    if (!s || !raw || !weight || !positions || !table || !phases || !keys || rows < 1 || !(eps > 0.f))
        return cudaErrorInvalidValue;
    make_phases<<<rows, Rope / 2, 0, s>>>(positions, table, reinterpret_cast<Bf*>(phases));
    prepare_private_keys<<<rows, Threads, 0, s>>>(raw, weight, phases, keys, eps);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_draft_selection(cudaStream_t s, const int* recall, int width,
        int* selected, int stride, int first, int rows, int causal) {
    if (!s || !recall || !selected || width < 1 || rows < 1 ||
        stride < width + (causal ? rows : 0) || first < 0)
        return cudaErrorInvalidValue;
    draft_selection<<<rows, Threads, 0, s>>>(recall, width, selected, stride, first, causal != 0);
    return cudaPeekAtLastError();
}

static int read_attention(cudaStream_t s, cublasHandle_t h, const Attention* args,
        const Geometry* geom, const Correction* correction, const int32_t* row_keys,
        bool stable_projections, bool stable_reads) {
    if (!s || !h || !args || !geom) return cudaErrorInvalidValue;
    const auto a = *args;
    const auto g = *geom;
    if (g.rows < 1 || g.projection_rows < g.rows || g.heads < 1 ||
        g.nope < 1 || g.value < 1 || g.keys < 1 || g.tile < 1 || g.selection_stride < g.keys)
        return cudaErrorInvalidValue;
    if (row_keys && !stable_reads && g.tile != 1) return cudaErrorInvalidValue;
    if (correction && (!a.private_keys || !correction->slots || !correction->gate ||
            !correction->sink || !correction->relative_bias || !correction->gate_bias ||
            !correction->weighted || correction->keys != 16 || g.keys < correction->keys ||
            correction->step < 0 || correction->step >= 16)) return cudaErrorInvalidValue;
    const float one = 1.f, zero = 0.f, scale = 1.f / sqrtf(float(g.nope + Rope));
    const long long projection_step = (g.nope + g.value) * Latent;
    const int rows = g.projection_rows;
    const long long latent_step = rows * Latent;
    split_query<<<rows * g.heads, Threads, 0, s>>>(a, g);
    cublasStatus_t rc;
    if (stable_projections) {
        const int status = ampweave_stable_bf16_gemm(s, a.headwise, a.projection, a.latent,
            rows, g.nope, Latent, 0, 0, g.heads, size_t(rows) * g.nope, projection_step, latent_step);
        if (status) return status;
    } else {
        rc = cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, Latent, rows, g.nope,
            &one, a.projection, CUDA_R_16BF, Latent, projection_step,
            a.headwise, CUDA_R_16BF, g.nope, rows * g.nope,
            &zero, a.latent, CUDA_R_16BF, Latent, latent_step, g.heads,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) return -300 - int(rc);
    }
    rotate_query<<<g.rows * g.heads, Threads, 0, s>>>(a, g);
    const long long query_step = g.heads * Key;
    auto tile_read = [&](Attention p, Geometry geom, const int* slots, int stride, int start, int n,
            const float* relative, int step) -> int {
        const long long key_step = geom.keys * Key, score_step = geom.heads * geom.keys;
        const int count = n * geom.keys;
        constexpr int keys_per_block = Threads / 32;
        if (count >= 2048) {
            const dim3 grid((geom.keys + keys_per_block - 1) / keys_per_block, n);
            gather_keys_by_warp<<<grid, Threads, 0, s>>>(p, slots, geom.keys, stride);
        } else {
            gather_keys<<<dim3(geom.keys, n), Threads, 0, s>>>(p, slots, geom.keys, stride);
        }
        const auto* queries = p.rotated + size_t(start) * query_step;
        if (stable_reads) {
            auto status = ampweave_stable_fp16_batched_f32(s, queries, p.gathered, p.scores,
                geom.heads, Key, geom.keys, Key, true, n, query_step, key_step, score_step);
            if (status) return status;
            sink_softmax<true><<<n * geom.heads, Threads, 0, s>>>(p, slots, geom, stride, relative, step, scale);
            return ampweave_stable_fp16_batched_f32(s, p.prob, p.gathered, p.weighted,
                geom.heads, geom.keys, Latent, Key, false, n, score_step, key_step, geom.heads * Latent);
        }
        auto code = cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
            geom.keys, geom.heads, Key, &scale, p.gathered, CUDA_R_16F, Key, key_step,
            queries, CUDA_R_16F, Key, query_step,
            &zero, p.scores, CUDA_R_32F, geom.keys, score_step, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (code != CUBLAS_STATUS_SUCCESS) return -300 - int(code);
        sink_softmax<false><<<n * geom.heads, Threads, 0, s>>>(p, slots, geom, stride, relative, step, 1.f);
        code = cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N,
            Latent, geom.heads, geom.keys, &one, p.gathered, CUDA_R_16F, Key, key_step,
            p.prob, CUDA_R_16F, geom.keys, score_step, &zero, p.weighted, CUDA_R_32F,
            Latent, geom.heads * Latent, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return code == CUBLAS_STATUS_SUCCESS ? 0 : -300 - int(code);
    };
    for (int start = 0; start < g.rows; start += g.tile) {
        const int n = min(g.rows - start, g.tile);
        auto shape = g;
        if (row_keys) {
            // Fixed-order reads can omit trailing zero columns without
            // changing the reduction over the selected keys.
            shape.keys = 0;
            for (int i = 0; i < n; ++i) {
                const int keys = row_keys[start + i];
                if (keys < 16 || keys > g.keys || keys % 16) return cudaErrorInvalidValue;
                shape.keys = max(shape.keys, keys);
            }
        }
        int status = tile_read(a, shape, a.selected + size_t(start) * g.selection_stride,
            g.selection_stride, start, n, nullptr, 0);
        if (status) return status;
        if (correction) {
            const auto c = *correction;
            auto local = a;
            local.sink = c.sink;
            local.weighted = c.weighted;
            auto shape = g;
            shape.keys = c.keys;
            status = tile_read(local, shape, c.slots + size_t(start) * c.keys, c.keys, start, n,
                c.relative_bias, c.step);
            if (status) return status;
            corrected_inverse<<<n * g.heads, Threads, 0, s>>>(a, c, g, start);
        } else {
            inverse_h32<<<n * g.heads, Threads, 0, s>>>(a, g, start);
        }
    }
    if (stable_projections) {
        return ampweave_stable_bf16_gemm(s, a.latent, a.projection + g.nope * Latent, a.headwise,
            rows, Latent, g.value, 1, 0, g.heads, latent_step, projection_step, size_t(rows) * g.value);
    }
    rc = cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, g.value, rows, Latent,
        &one, a.projection + g.nope * Latent, CUDA_R_16BF, Latent, projection_step,
        a.latent, CUDA_R_16BF, Latent, latent_step,
        &zero, a.headwise, CUDA_R_16BF, g.value, rows * g.value, g.heads,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) return -300 - int(rc);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_attention(cudaStream_t s, cublasHandle_t h, const Attention* args,
        const Geometry* geom, const int32_t* row_keys, bool stable_projections, bool stable_reads) {
    return read_attention(s, h, args, geom, nullptr, row_keys, stable_projections, stable_reads);
}

extern "C" int ampweave_hy4_correct_attention(cudaStream_t s, cublasHandle_t h,
        const Attention* args, const Geometry* geom, const Correction* correction) {
    return correction ? read_attention(s, h, args, geom, correction, nullptr, false, false)
                      : cudaErrorInvalidValue;
}

extern "C" int ampweave_hy4_gate(cudaStream_t s, Bf* gate, const Bf* headwise,
        int rows, int stride, int heads, int value) {
    if (!s || !gate || !headwise || rows < 1 || stride < rows || heads < 1 || value < 1)
        return cudaErrorInvalidValue;
    const auto n = size_t(rows) * heads * value;
    copy_heads<true><<<(n + 255) / 256, 256, 0, s>>>(gate, headwise, rows, stride, heads, value);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_copy_heads(cudaStream_t s, Bf* out, const Bf* headwise,
        int rows, int heads, int value) {
    if (!s || !out || !headwise || rows < 1 || heads < 1 || value < 1)
        return cudaErrorInvalidValue;
    const auto n = size_t(rows) * heads * value;
    copy_heads<false><<<(n + 255) / 256, 256, 0, s>>>(out, headwise, rows, rows, heads, value);
    return cudaPeekAtLastError();
}
