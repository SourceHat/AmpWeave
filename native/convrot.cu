#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include <type_traits>

namespace {
using Bf = nv_bfloat16;
constexpr int Threads = 256;

struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

template<typename T> __device__ float read(T x) {
    if constexpr (std::is_same_v<T, float>) return x;
    else return __bfloat162float(x);
}

template<typename T> __device__ T cast(float x) {
    if constexpr (std::is_same_v<T, float>) return x;
    else return __float2bfloat16_rn(x);
}

template<typename T, bool Split = false, bool SwiGlu = false>
__global__ void rotate(const T* x, float* out, Bf* high, Bf* low, int size, int width = 0,
                       const float* scale = nullptr, bool vector_scale = false) {
    __shared__ float values[Threads];
    const int t = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * size + t;
    float v;
    if constexpr (std::is_same_v<T, int8_t>) {
        v = float(x[at]) * scale[vector_scale ? at / width : 0];
    } else if constexpr (SwiGlu) {
        const size_t from = at + (at / width) * width;
        const float gate = read(x[from]);
        v = __fdividef(gate, 1.f + __expf(-gate)) * read(x[from + width]);
    } else {
        v = read(x[at]);
    }
    // Each row of the regular 4-by-4 Hadamard factor has one minus sign.
    for (int stride = 1; stride < size; stride *= 4) {
        values[t] = v;
        __syncthreads();
        const int digit = (t / stride) % 4;
        const int base = t - digit * stride;
        const int minus = digit ^ 3;
        float a = values[base], b = values[base + stride];
        float c = values[base + 2 * stride], d = values[base + 3 * stride];
        if (minus == 0) a = -a;
        if (minus == 1) b = -b;
        if (minus == 2) c = -c;
        if (minus == 3) d = -d;
        v = 0.5f * (((a + b) + c) + d);
        __syncthreads();
    }
    if constexpr (Split) {
        const Bf h = cast<Bf>(v);
        high[at] = h;
        low[at] = cast<Bf>(v - read(h));
    } else {
        out[at] = v;
    }
}

template<typename T>
__global__ void quantize(const float* x, int8_t* out, float* scales, int width) {
    const int t = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * width;
    using Reduce = cub::BlockReduce<float, Threads>;
    __shared__ Reduce::TempStorage reduce;
    __shared__ float scale;
    float peak = 0.f;
    for (int i = t; i < width; i += Threads) peak = fmaxf(peak, fabsf(x[at + i]));
    peak = Reduce(reduce).Reduce(peak, Maximum{});
    constexpr float largest = std::is_same_v<T, float> ? FLT_MAX : 3.38953139e38f;
    if (!t) scales[blockIdx.x] = scale = fmaxf(fminf(peak, largest) * (1.0f / 127.f), 1.e-30f);
    __syncthreads();
    const float divisor = read(cast<T>(scale));
    for (int i = t; i < width; i += Threads) {
        // Keep the original activation dtype's division and retain the FP32 scale.
        const int rounded = __float2int_rn(read(cast<T>(__fdiv_rn(read(cast<T>(x[at + i])), divisor))));
        out[at + i] = int8_t(max(-128, min(127, rounded)));
    }
}

template<typename T>
__device__ T store(int32_t dot, float x, float w, const Bf* bias, int col, bool vector_scale) {
    // Match the original per-output-channel epilogue's FP32 multiply order.
    const T value = cast<T>(vector_scale ? (float(dot) * x) * w : float(dot) * (x * w));
    return bias ? cast<T>(read(value) + read(bias[col])) : value;
}

template<bool Pair, typename T>
__global__ void gemv(const int* x, const int* weight, const float* xs, const float* ws,
                     const Bf* bias, T* out, int words, int width, bool vector_scale) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    if (col >= width) return;
    weight += size_t(col) * words;
    int dot = 0, other = 0;
    for (int i = lane; i < words; i += 32) {
        const int w = weight[i];
        dot = __dp4a(x[i], w, dot);
        if constexpr (Pair) other = __dp4a(x[words + i], w, other);
    }
    for (int n = 16; n > 0; n /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, n);
        if constexpr (Pair) other += __shfl_down_sync(0xffffffff, other, n);
    }
    if (!lane) {
        const float scale = ws[vector_scale ? col : 0];
        out[col] = store<T>(dot, xs[0], scale, bias, col, vector_scale);
        if constexpr (Pair) out[width + col] = store<T>(other, xs[1], scale, bias, col, vector_scale);
    }
}

__device__ int decode_w4a8(uint16_t word, const int8_t* table) {
    uint32_t result = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t code = uint8_t(table[(word >> (4 * i)) & 15]);
        result |= uint32_t(code) << (8 * i);
    }
    return int(result);
}

template<bool Pair>
__global__ void w4a8_gemv(const int* x, const uint16_t* weight, const uint8_t* relative,
        const int8_t* table, const float* xs, const float* ws, const Bf* bias, Bf* out,
        int words, int width, int group_words) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    if (col >= width) return;
    weight += size_t(col) * words;
    relative += size_t(col) * (words / group_words);
    int dot = 0, other = 0;
    for (int i = lane; i < words; i += 32) {
        const int w = decode_w4a8(weight[i], table + 16 * relative[i / group_words]);
        dot = __dp4a(x[i], w, dot);
        if constexpr (Pair) other = __dp4a(x[words + i], w, other);
    }
    for (int stride = 16; stride > 0; stride /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, stride);
        if constexpr (Pair) other += __shfl_down_sync(0xffffffff, other, stride);
    }
    if (!lane) {
        out[col] = store<Bf>(dot, xs[0], ws[col], bias, col, true);
        if constexpr (Pair) out[width + col] = store<Bf>(other, xs[1], ws[col], bias, col, true);
    }
}

__global__ void expand_w4a8_tile(const uint16_t* weight, const uint8_t* relative,
        const int8_t* table, int* expanded, size_t count, int group_words) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count)
        expanded[i] = decode_w4a8(weight[i], table + 16 * relative[i / group_words]);
}

template<typename T>
__global__ void dequantize(const int32_t* x, const float* xs, const float* ws,
                          const Bf* bias, T* out, size_t count, int width, bool vector_scale) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= count) return;
    const int col = i % width;
    out[i] = store<T>(x[i], xs[i / width], ws[vector_scale ? col : 0], bias, col, vector_scale);
}

template<typename T>
__global__ void gather_embedding(const int* ids, const int8_t* weight,
        T* out, int width, float scale) {
    const size_t row = blockIdx.x;
    const size_t at = size_t(ids[row]) * width;
    for (int i = threadIdx.x; i < width; i += Threads) {
        // H3 decodes its table in the checkpoint's BF16 dtype before promotion.
        const Bf entry = cast<Bf>(float(weight[at + i]) * scale);
        out[row * width + i] = cast<T>(read(entry));
    }
}

template<typename T>
int project(cudaStream_t stream, cublasHandle_t blas,
        const int8_t* codes, const float* row_scale, const int8_t* weight,
        const float* scale, const Bf* bias, T* out, int32_t* acc,
        int rows, int k, int n, bool is_vector) {
    if (rows <= 2) {
        const auto* input = reinterpret_cast<const int*>(codes);
        const auto* packed = reinterpret_cast<const int*>(weight);
        if (rows == 2) {
            gemv<true><<<(n + 7) / 8, Threads, 0, stream>>>(
                input, packed, row_scale, scale, bias, out, k / 4, n, is_vector);
        } else {
            gemv<false><<<(n + 7) / 8, Threads, 0, stream>>>(
                input, packed, row_scale, scale, bias, out, k / 4, n, is_vector);
        }
    } else {
        const int32_t alpha = 1, beta = 0;
        const auto err = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
            &alpha, weight, CUDA_R_8I, k, codes, CUDA_R_8I, k,
            &beta, acc, CUDA_R_32I, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (err != CUBLAS_STATUS_SUCCESS) return -300 - int(err);
        const size_t count = size_t(rows) * n;
        dequantize<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
            acc, row_scale, scale, bias, out, count, n, is_vector);
    }
    return cudaPeekAtLastError();
}

template<bool Pair>
__global__ void weight_gemv(const float* x, const int8_t* w, const float* scale,
        const Bf* bias, float* out, int k, int n, bool vector_scale) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    if (col >= n) return;
    w += size_t(col) * k;
    float dot = 0.f, other = 0.f;
    for (int i = lane; i < k; i += 32) {
        const float code = float(w[i]);
        dot = fmaf(x[i], code, dot);
        if constexpr (Pair) other = fmaf(x[k + i], code, other);
    }
    for (int step = 16; step > 0; step /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, step);
        if constexpr (Pair) other += __shfl_down_sync(0xffffffff, other, step);
    }
    if (!lane) {
        const float s = scale[vector_scale ? col : 0];
        const float b = bias ? read(bias[col]) : 0.f;
        out[col] = dot * s + b;
        if constexpr (Pair) out[n + col] = other * s + b;
    }
}

__global__ void unpack_tile(const int8_t* w, Bf* out, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count) out[i] = cast<Bf>(float(w[i]));
}

__global__ void unpack_scaled(const int8_t* w, const float* scale, float* out,
        size_t count, int width, bool vector_scale) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count) out[i] = float(w[i]) * scale[vector_scale ? i / width : 0];
}

__global__ void bias_f32(float* out, const Bf* bias, int width, size_t count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < count) out[i] += read(bias[i % width]);
}

__global__ void scale_tile(float* out, const float* scale, const Bf* bias,
        int rows, int width, int stride, bool vector_scale) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= size_t(rows) * width) return;
    const int col = i % width;
    auto& value = out[(i / width) * stride + col];
    value = value * scale[vector_scale ? col : 0] + (bias ? read(bias[col]) : 0.f);
}
}  // namespace

extern "C" int ampweave_h3_gather_int8_embedding(cudaStream_t stream,
        const int* ids, const int8_t* weight, void* out, int rows, int width, float scale, bool fp32) {
    if (!stream || !ids || !weight || !out || rows < 1 || width < 1 ||
        !isfinite(scale) || scale <= 0.f)
        return cudaErrorInvalidValue;
    if (fp32) gather_embedding<<<rows, Threads, 0, stream>>>(ids, weight, static_cast<float*>(out), width, scale);
    else gather_embedding<<<rows, Threads, 0, stream>>>(ids, weight, static_cast<Bf*>(out), width, scale);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_convrot_prepare(cudaStream_t stream, const Bf* x,
        float* rotated, int8_t* codes, float* row_scale, int rows, int k, int group) {
    if (!stream || !x || !rotated || !codes || !row_scale || rows < 1 || k < 1 ||
        (group != 4 && group != 16 && group != 64 && group != 256) || k % group)
        return cudaErrorInvalidValue;
    rotate<<<rows * (k / group), group, 0, stream>>>(x, rotated, nullptr, nullptr, group);
    quantize<Bf><<<rows, Threads, 0, stream>>>(rotated, codes, row_scale, k);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_convrot_prepare_swiglu(cudaStream_t stream, const Bf* x,
        float* rotated, int8_t* codes, float* row_scale, int rows, int k, int group) {
    if (!stream || !x || !rotated || !codes || !row_scale || rows < 1 || k < 1 ||
        (group != 4 && group != 16 && group != 64 && group != 256) || k % group)
        return cudaErrorInvalidValue;
    rotate<Bf, false, true><<<rows * (k / group), group, 0, stream>>>(
        x, rotated, nullptr, nullptr, group, k);
    quantize<Bf><<<rows, Threads, 0, stream>>>(rotated, codes, row_scale, k);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_convrot_project(cudaStream_t stream, cublasHandle_t blas,
        const int8_t* codes, const float* row_scale, const int8_t* weight,
        const float* scale, const Bf* bias, Bf* out, int32_t* acc,
        int rows, int k, int n, bool is_vector) {
    if (!stream || !blas || !codes || !row_scale || !weight || !scale || !out ||
        rows < 1 || k < 1 || n < 1 || k % 4 || n % 4 || (rows > 2 && !acc))
        return cudaErrorInvalidValue;
    return project(stream, blas, codes, row_scale, weight, scale, bias, out, acc, rows, k, n, is_vector);
}

extern "C" int ampweave_convrot_w4a8(cudaStream_t stream, cublasHandle_t blas,
        const int8_t* codes, const float* row_scale, const uint16_t* weight,
        const uint8_t* relative, const int8_t* table, const float* scale,
        const Bf* bias, Bf* out, int32_t* acc, int* unpacked, int columns,
        int rows, int k, int n, int group) {
    if (!stream || !blas || !codes || !row_scale || !weight || !relative || !table
            || !scale || !out || rows < 1 || k < 4 || n < 4 || n % 4
            || group < 4 || group % 4 || k % group)
        return cudaErrorInvalidValue;
    const int words = k / 4, group_words = group / 4;
    if (rows <= 2) {
        const auto* input = reinterpret_cast<const int*>(codes);
        if (rows == 2)
            w4a8_gemv<true><<<(n + 7) / 8, Threads, 0, stream>>>(
                input, weight, relative, table, row_scale, scale, bias, out, words, n, group_words);
        else
            w4a8_gemv<false><<<(n + 7) / 8, Threads, 0, stream>>>(
                input, weight, relative, table, row_scale, scale, bias, out, words, n, group_words);
        return cudaPeekAtLastError();
    }
    if (!acc || !unpacked || columns < 4 || columns % 4) return cudaErrorInvalidValue;
    const int32_t alpha = 1, beta = 0;
    for (int first = 0; first < n; first += columns) {
        const int width = min(columns, n - first);
        const size_t count = size_t(width) * words;
        expand_w4a8_tile<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
            weight + size_t(first) * words, relative + size_t(first) * (k / group),
            table, unpacked, count, group_words);
        if (auto rc = cudaPeekAtLastError(); rc != cudaSuccess) return rc;
        const auto err = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, rows, k,
            &alpha, unpacked, CUDA_R_8I, k, codes, CUDA_R_8I, k,
            &beta, acc + first, CUDA_R_32I, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (err != CUBLAS_STATUS_SUCCESS) return -300 - int(err);
    }
    const size_t count = size_t(rows) * n;
    dequantize<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
        acc, row_scale, scale, bias, out, count, n, true);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_convrot_weight_prepare(cudaStream_t stream, const float* x,
        float* rotated, Bf* high, Bf* low, int rows, int k, int group) {
    if (!stream || !x || rows < 1 || k < 1 ||
        (group != 4 && group != 16 && group != 64 && group != 256) || k % group)
        return cudaErrorInvalidValue;
    const int blocks = rows * (k / group);
    if (rotated && rows <= 2 && !high && !low) {
        rotate<<<blocks, group, 0, stream>>>(x, rotated, nullptr, nullptr, group);
    } else if (!rotated && high && low) {
        rotate<float, true><<<blocks, group, 0, stream>>>(x, nullptr, high, low, group);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_convrot_weight_project(cudaStream_t stream, cublasHandle_t blas,
        const float* rotated, const Bf* high, const Bf* low, const int8_t* w,
        const float* scale, const Bf* bias, float* out, Bf* tile,
        int rows, int k, int n, int columns, bool vector_scale) {
    if (!stream || !blas || !w || !scale || !out ||
        rows < 1 || k < 1 || n < 1 || k % 4 || n % 4)
        return cudaErrorInvalidValue;
    if (rotated) {
        if (rows > 2) return cudaErrorInvalidValue;
        if (rows == 2) {
            weight_gemv<true><<<(n + 7) / 8, Threads, 0, stream>>>(
                rotated, w, scale, bias, out, k, n, vector_scale);
        } else {
            weight_gemv<false><<<(n + 7) / 8, Threads, 0, stream>>>(
                rotated, w, scale, bias, out, k, n, vector_scale);
        }
        return cudaPeekAtLastError();
    }
    if (!high || !low || !tile || columns < 4 || columns % 4)
        return cudaErrorInvalidValue;
    // INT8 expands exactly to BF16. Two BF16 passes retain the rotated FP32 signal.
    const float one = 1.f, zero = 0.f;
    for (int col = 0; col < n; col += columns) {
        const int width = min(columns, n - col);
        const size_t count = size_t(width) * k;
        unpack_tile<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
            w + size_t(col) * k, tile, count);
        if (auto err = cudaPeekAtLastError(); err != cudaSuccess) return err;
        for (int part = 0; part < 2; ++part) {
            const auto err = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, rows, k,
                &one, tile, CUDA_R_16BF, k, part ? low : high, CUDA_R_16BF, k,
                part ? &one : &zero, out + col, CUDA_R_32F, n,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (err != CUBLAS_STATUS_SUCCESS) return -300 - int(err);
        }
        scale_tile<<<(size_t(rows) * width + Threads - 1) / Threads, Threads, 0, stream>>>(
            out + col, scale + (vector_scale ? col : 0), bias ? bias + col : nullptr,
            rows, width, n, vector_scale);
        if (auto err = cudaPeekAtLastError(); err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

extern "C" int ampweave_convrot_reference_f32(cudaStream_t stream, cublasHandle_t blas,
        const float* x, const int8_t* weight, const float* scale, const Bf* bias,
        float* out, float* scratch, size_t scratch_words, float* unpacked, size_t unpacked_words,
        const float* basis,
        int rows, int k, int n, int group, bool vector_scale) {
    if (!stream || !blas || !x || !weight || !scale || !out || !scratch ||
            rows < 1 || k < 1 || n < 1 || group != 256 || k % group || scratch_words < size_t(k))
        return cudaErrorInvalidValue;
    int panel = int(min(size_t(n), scratch_words / k));
    if (panel < n && panel >= 128) panel = panel / 128 * 128;
    const float one = 1.f, zero = 0.f;
    for (int first = 0; first < n; first += panel) {
        const int width = min(panel, n - first);
        const int8_t* panel_weight = weight + size_t(first) * k;
        const float* panel_scale = vector_scale ? scale + first : scale;
        if (k <= 16384) {
            rotate<<<size_t(width) * (k / group), group, 0, stream>>>(
                panel_weight, scratch, nullptr, nullptr, group, k, panel_scale, vector_scale);
        } else {
            if (!unpacked || !basis || unpacked_words < size_t(k)) return cudaErrorInvalidValue;
            int tile = int(min(size_t(width), unpacked_words / k));
            if (tile < width && tile >= 128) tile = tile / 128 * 128;
            for (int col = 0; col < width; col += tile) {
                const int columns = min(tile, width - col);
                const size_t offset = size_t(col) * k;
                const size_t count = size_t(columns) * k;
                unpack_scaled<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(
                    panel_weight + offset, vector_scale ? panel_scale + col : panel_scale,
                    unpacked, count, k, vector_scale);
                if (auto rc = cudaPeekAtLastError(); rc != cudaSuccess) return rc;
                const auto rc = cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                    group, columns * (k / group), group, &one, basis, group, unpacked, group,
                    &zero, scratch + offset, group);
                if (rc != CUBLAS_STATUS_SUCCESS) return -300 - int(rc);
            }
        }
        if (auto rc = cudaPeekAtLastError(); rc != cudaSuccess) return rc;
        const auto rc = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, rows, k,
            &one, scratch, k, x, k, &zero, out + first, n);
        if (rc != CUBLAS_STATUS_SUCCESS) return -300 - int(rc);
    }
    const size_t count = size_t(rows) * n;
    if (bias) bias_f32<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(out, bias, n, count);
    return cudaPeekAtLastError();
}
