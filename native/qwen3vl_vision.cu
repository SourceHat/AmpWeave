#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <type_traits>

namespace {
using Bf = nv_bfloat16;
constexpr int Threads = 128;
constexpr int Padded = 128;
constexpr int PatchProjection = 3;

__device__ float value(float x) { return x; }
__device__ float value(Bf x) { return __bfloat162float(x); }

template<typename T>
__device__ T narrow(float x) {
    if constexpr (std::is_same_v<T, float>) return x;
    else return __float2bfloat16_rn(x);
}

__device__ float bf16_round(float x) { return value(narrow<Bf>(x)); }

__device__ float sum_warp(float v) {
    for (int n = 16; n; n /= 2) v += __shfl_xor_sync(0xffffffff, v, n);
    return v;
}

template<typename T>
__global__ void layer_norm(const T* x, const Bf* gamma, const Bf* beta, T* y, int width) {
    __shared__ float partial[Threads / 32], result;
    const size_t base = size_t(blockIdx.x) * width;
    const int t = threadIdx.x, lane = t % 32;
    float total = 0.f;
    for (int k = t; k < width; k += Threads) total += value(x[base + k]);
    total = sum_warp(total);
    if (!lane) partial[t / 32] = total;
    __syncthreads();
    if (t < 32) {
        total = sum_warp(t < Threads / 32 ? partial[t] : 0.f);
        if (!t) result = total / width;
    }
    __syncthreads();
    const float mean = result;
    float sq = 0.f;
    for (int k = t; k < width; k += Threads) {
        const float d = value(x[base + k]) - mean;
        sq = fmaf(d, d, sq);
    }
    sq = sum_warp(sq);
    if (!lane) partial[t / 32] = sq;
    __syncthreads();
    if (t < 32) {
        sq = sum_warp(t < Threads / 32 ? partial[t] : 0.f);
        if (!t) result = rsqrtf(sq / width + 1e-6f);
    }
    __syncthreads();
    const float inv = result;
    for (int k = t; k < width; k += Threads) {
        const float d = (value(x[base + k]) - mean) * inv;
        y[base + k] = narrow<T>(fmaf(d, value(gamma[k]), value(beta[k])));
    }
}

template<typename T>
__global__ void epilogue(const float* x, const Bf* bias, T* y, int width, size_t count, int mode) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    float v = x[i];
    if constexpr (!std::is_same_v<T, float>) {
        if (mode == PatchProjection) v = bf16_round(v);
    }
    v += value(bias[i % width]);
    if (mode == 1 || mode == 2) {
        if constexpr (!std::is_same_v<T, float>) v = bf16_round(v);
        v *= 0.5f * (1.f + (mode == 1
            ? tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))
            : erff(0.7071067811865475f * v)));
    }
    y[i] = narrow<T>(v);
}

template<bool Patch>
__global__ void split_activation(const float* x, Bf* high, Bf* low, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    float v = x[i];
    if constexpr (Patch) {
        // Match the MiniMax reference's TF32 Conv3d input, with ties away from zero.
        if (isfinite(v)) v = __uint_as_float((__float_as_uint(v) + 4096u) & ~8191u);
    }
    const Bf h = narrow<Bf>(v);
    high[i] = h;
    low[i] = narrow<Bf>(v - value(h));
}

template<typename T>
__global__ void position(T* x, const Bf* table, const int4* ids,
        const float4* weights, int width, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    const size_t row = i / width, j = i % width;
    const int4 tap = ids[row];
    const float4 w = weights[row];
    const float a = value(table[size_t(tap.x) * width + j]);
    const float b = value(table[size_t(tap.y) * width + j]);
    const float c = value(table[size_t(tap.z) * width + j]);
    const float d = value(table[size_t(tap.w) * width + j]);
    if constexpr (std::is_same_v<T, float>) {
        // MiniMax interpolates in the table's BF16 dtype before adding to the FP32 patch.
        const float ab = bf16_round(bf16_round(w.x) * a), bb = bf16_round(bf16_round(w.y) * b);
        const float cb = bf16_round(bf16_round(w.z) * c), db = bf16_round(bf16_round(w.w) * d);
        x[i] += bf16_round(bf16_round(bf16_round(ab + bb) + cb) + db);
    } else {
        const float ab = __fmul_rn(w.x, a), bb = __fmul_rn(w.y, b);
        const float cb = __fmul_rn(w.z, c), db = __fmul_rn(w.w, d);
        x[i] = narrow<T>(value(x[i]) + bf16_round((ab + bb) + (cb + db)));
    }
}

__global__ void angles(const int2* coords, const float* freq, float2* out, int half, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= n) return;
    const int2 p = coords[i / half];
    const int d = i % half, quarter = half / 2;
    const float a = float(d < quarter ? p.x : p.y) * freq[d % quarter];
    float s, c;
    sincosf(a, &s, &c);
    out[i] = make_float2(c, s);
}

template<typename T>
__device__ T rotate(const T* src, int d, int half, float2 f) {
    const int other = d < half ? d + half : d - half;
    const float neighbor = value(src[other]) * (d < half ? -1.f : 1.f);
    return narrow<T>(__fmul_rn(value(src[d]), f.x) + __fmul_rn(neighbor, f.y));
}

template<typename T>
__global__ void prepare_qkv(const T* source, const float2* angle, T* q, T* k, T* v,
                            int heads, int dim) {
    const size_t head = blockIdx.x, row = head / heads;
    const int d = threadIdx.x;
    const size_t dst = head * Padded + d;
    if (d >= dim) {
        q[dst] = k[dst] = v[dst] = narrow<T>(0.f);
        return;
    }
    const int width = heads * dim, half = dim / 2;
    const T* src = source + row * 3 * width + (head % heads) * dim;
    const float2 f = angle[row * half + d % half];
    q[dst] = rotate(src, d, half, f);
    k[dst] = rotate(src + width, d, half, f);
    v[dst] = src[2 * width + d];
}

// Keep both probabilities and the running value sum in FP32. Only a tile
// of scores per query lives in shared memory, including for long inputs.
template<typename T>
__global__ void precise_attention(const T* q, const T* k, const T* v,
        T* out, int rows, int heads, int kv_heads, float scale, bool causal) {
    constexpr int Tile = 16;
    const int h = blockIdx.y, row = blockIdx.x, col = threadIdx.x;
    const int lane = col % 32, warp = col / 32;
    const int kh = h / (heads / kv_heads);
    const int end = causal ? row + 1 : rows;
    const size_t query = (size_t(row) * heads + h) * Padded;
    float qv[4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) qv[d] = value(q[query + lane + 32 * d]);
    __shared__ float probs[Tile], keep, denominator, maximum;
    if (col == 0) {
        denominator = 0.0f;
        maximum = -CUDART_INF_F;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int start = 0; start < end; start += Tile) {
        const int n = min(Tile, end - start);
        for (int i = warp; i < n; i += Threads / 32) {
            const size_t key = (size_t(start + i) * kv_heads + kh) * Padded;
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                dot = fmaf(qv[d], value(k[key + lane + 32 * d]), dot);
            }
            dot = sum_warp(dot);
            if (lane == 0) probs[i] = dot * scale;
        }
        __syncthreads();
        if (col == 0) {
            float next = maximum;
            for (int i = 0; i < n; ++i) next = fmaxf(next, probs[i]);
            keep = expf(maximum - next);
            maximum = next;
            denominator *= keep;
            for (int i = 0; i < n; ++i) {
                probs[i] = expf(probs[i] - next);
                denominator += probs[i];
            }
        }
        __syncthreads();
        sum *= keep;
        for (int i = 0; i < n; ++i) {
            const size_t vi = (size_t(start + i) * kv_heads + kh) * Padded + col;
            sum = fmaf(probs[i], value(v[vi]), sum);
        }
        __syncthreads();
    }
    out[query + col] = narrow<T>(sum / denominator);
}

__global__ void trim_f32(const float* x, float* out, size_t count, int dim) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count) out[i] = x[(i / dim) * Padded + i % dim];
}
}  // namespace

extern "C" int ampweave_qwen3vl_vision_norm(cudaStream_t s, const void* x, const Bf* w,
        const Bf* b, void* y, int rows, int width, bool fp32) {
    if (fp32) layer_norm<<<rows, Threads, 0, s>>>(
        static_cast<const float*>(x), w, b, static_cast<float*>(y), width);
    else layer_norm<<<rows, Threads, 0, s>>>(
        static_cast<const Bf*>(x), w, b, static_cast<Bf*>(y), width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen3vl_vision_epilogue(cudaStream_t s, const float* x, const Bf* bias,
        Bf* y, int rows, int width, int mode) {
    const size_t count = size_t(rows) * width;
    epilogue<<<(count + Threads - 1) / Threads, Threads, 0, s>>>(x, bias, y, width, count, mode);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen3vl_vision_project_f32(cudaStream_t s, cublasHandle_t blas,
        const float* x, const Bf* w, const Bf* bias, Bf* high, Bf* low,
        float* out, int rows, int k, int n, int tile_rows, int mode) {
    if (!s || !blas || !x || !w || !bias || !high || !low || !out
            || rows < 1 || k < 1 || n < 1 || tile_rows < 1 || mode < 0 || mode > 3) {
        return cudaErrorInvalidValue;
    }
    const float one = 1.f, zero = 0.f;
    for (int row = 0; row < rows; row += tile_rows) {
        const int m = min(tile_rows, rows - row);
        const size_t count = size_t(m) * k;
        const size_t blocks = (count + Threads - 1) / Threads;
        const float* tile = x + size_t(row) * k;
        if (mode == PatchProjection) split_activation<true><<<blocks, Threads, 0, s>>>(
            tile, high, low, count);
        else split_activation<false><<<blocks, Threads, 0, s>>>(tile, high, low, count);
        if (auto err = cudaPeekAtLastError(); err != cudaSuccess) return err;
        float* y = out + size_t(row) * n;
        for (int part = 0; part < 2; ++part) {
            const auto err = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                &one, w, CUDA_R_16BF, k, part ? low : high, CUDA_R_16BF, k,
                part ? &one : &zero, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (err != CUBLAS_STATUS_SUCCESS) return -300 - int(err);
        }
        const size_t outputs = size_t(m) * n;
        epilogue<<<(outputs + Threads - 1) / Threads, Threads, 0, s>>>(y, bias, y, n, outputs, mode);
        if (auto err = cudaPeekAtLastError(); err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

extern "C" int ampweave_qwen3vl_vision_position(cudaStream_t s, void* x, const Bf* table,
        const int4* ids, const float4* weights, int rows, int width, bool fp32) {
    const size_t count = size_t(rows) * width;
    const size_t blocks = (count + Threads - 1) / Threads;
    if (fp32) position<<<blocks, Threads, 0, s>>>(
        static_cast<float*>(x), table, ids, weights, width, count);
    else position<<<blocks, Threads, 0, s>>>(static_cast<Bf*>(x), table, ids, weights, width, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen3vl_vision_angles(cudaStream_t s, const int2* coords, const float* inv,
        float2* out, int rows, int dim) {
    const size_t n = size_t(rows) * (dim / 2);
    angles<<<(n + Threads - 1) / Threads, Threads, 0, s>>>(coords, inv, out, dim / 2, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen3vl_vision_qkv(cudaStream_t s, const void* x, const float2* angle,
        void* q, void* k, void* v, int rows, int heads, int dim, bool fp32) {
    if (fp32) prepare_qkv<<<rows * heads, Padded, 0, s>>>(static_cast<const float*>(x),
        angle, static_cast<float*>(q), static_cast<float*>(k), static_cast<float*>(v), heads, dim);
    else prepare_qkv<<<rows * heads, Padded, 0, s>>>(static_cast<const Bf*>(x),
        angle, static_cast<Bf*>(q), static_cast<Bf*>(k), static_cast<Bf*>(v), heads, dim);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen3vl_precise_attention(cudaStream_t s, const Bf* q, const Bf* k,
        const Bf* v, Bf* out, int rows, int heads, int kv_heads, int dim, int causal) {
    if (!s || !q || !k || !v || !out || rows < 1 || rows > 65536
            || heads < 1 || heads > 64 || kv_heads < 1 || heads % kv_heads
            || dim < 4 || dim > Padded || (causal != 0 && causal != 1)) {
        return cudaErrorInvalidValue;
    }
    precise_attention<<<dim3(rows, heads), Threads, 0, s>>>(
        q, k, v, out, rows, heads, kv_heads, 1.f / sqrtf(float(dim)), causal != 0);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen3vl_precise_attention_f32(cudaStream_t s,
        const float* q, const float* k, const float* v, float* out,
        int rows, int heads, int kv_heads, int dim, int causal) {
    if (!s || !q || !k || !v || !out || rows < 1 || rows > 65536 ||
        heads < 1 || heads > 64 || kv_heads < 1 || heads % kv_heads ||
        dim < 4 || dim > Padded || (causal != 0 && causal != 1))
        return cudaErrorInvalidValue;
    precise_attention<<<dim3(rows, heads), Threads, 0, s>>>(
        q, k, v, out, rows, heads, kv_heads, 1.f / sqrtf(float(dim)), causal != 0);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen3vl_vision_trim_f32(cudaStream_t s,
        const float* x, float* out, int count, int dim) {
    trim_f32<<<(count + Threads - 1) / Threads, Threads, 0, s>>>(x, out, count, dim);
    return cudaPeekAtLastError();
}
