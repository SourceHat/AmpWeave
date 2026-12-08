#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
using Bf = nv_bfloat16;
constexpr int Threads = 256;

int blocks(size_t n) { return int((n + Threads - 1) / Threads); }

__device__ float sum_block(float x) {
    __shared__ float parts[Threads / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    for (int n = 16; n; n /= 2) x += __shfl_xor_sync(0xffffffff, x, n);
    if (!lane) parts[warp] = x;
    __syncthreads();
    if (!warp) {
        x = lane < Threads / 32 ? parts[lane] : 0.f;
        for (int n = 16; n; n /= 2) x += __shfl_xor_sync(0xffffffff, x, n);
    }
    __syncthreads();  // All warps must finish reading the partials before reusing them.
    if (!threadIdx.x) parts[0] = x;
    __syncthreads();
    return parts[0];
}

__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__global__ void normalized(const Bf* x, const Bf* gamma, Bf* y, int channels, float scale,
                           bool silu) {
    const size_t row = size_t(blockIdx.x) * channels;
    float squares = 0.f;
    for (int c = threadIdx.x; c < channels; c += Threads) {
        const float a = __bfloat162float(x[row + c]);
        squares += a * a;
    }
    const float norm = fmaxf(sqrtf(sum_block(squares)), 1e-12f);
    for (int c = threadIdx.x; c < channels; c += Threads) {
        float a = bf(bf(__bfloat162float(x[row + c]) / norm) * scale);
        a = bf(a * __bfloat162float(gamma[c]));
        if (silu) a /= 1.f + expf(-a);
        y[row + c] = __float2bfloat16_rn(a);
    }
}

// Materialize just one GEMM tile. Upsampling reads the nearest input
// directly rather than allocating another high resolution image.
__global__ void neighborhoods(const Bf* x, Bf* col, int height, int width, int channels,
        int dst_width, int kernel, int resample, int first, int count) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= size_t(count)) return;
    const int c = i % channels;
    const int tap = i / channels % (kernel * kernel);
    const int row = first + i / (channels * kernel * kernel);
    const int stride = resample == 2 ? 2 : 1;
    const int pad = resample == 2 ? 0 : kernel / 2;
    const int y = row / dst_width * stride + tap / kernel - pad;
    const int z = row % dst_width * stride + tap % kernel - pad;
    const int scale = resample == 1 ? 2 : 1;
    col[i] = (y < 0 || y >= scale * height || z < 0 || z >= scale * width)
        ? __ushort_as_bfloat16(0) : x[(size_t(y / scale) * width + z / scale) * channels + c];
}

__global__ void conv_bias(const float* x, const Bf* bias, Bf* out, int c, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    // The reference rounds the convolution to BF16 before the bias addition.
    if (i < n) out[i] = __float2bfloat16_rn(bf(x[i]) + __bfloat162float(bias[i % c]));
}

__global__ void add_residual(Bf* x, const Bf* residual, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(residual[i]));
}

__global__ void add_upsampled(Bf* x, const Bf* low, int out_channels, int in_channels,
        int width, int temporal, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= n) return;
    const int c = i % out_channels;
    const size_t pixel = i / out_channels;
    const int y = pixel / (2 * width);
    const int z = pixel % (2 * width);
    const int repeats = out_channels * temporal * 4 / in_channels;
    // Single-frame decoding keeps the last temporal lane of the first chunk.
    const int src_c = ((c * temporal + temporal - 1) * 4 + (y % 2) * 2 + z % 2) / repeats;
    const Bf v = low[(size_t(y / 2) * width + z / 2) * in_channels + src_c];
    x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(v));
}

__global__ void add_downsampled(Bf* x, const Bf* high, int out_channels, int in_channels,
        int width, int spatial, int temporal, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= n) return;
    const int area = spatial * spatial;
    const int factor = temporal * area;
    const int group = (in_channels * factor) / out_channels;
    const int c = i % out_channels;
    const size_t pixel = i / out_channels;
    const int dst_width = width / spatial;
    const int y = (pixel / dst_width) * spatial;
    const int z = (pixel % dst_width) * spatial;
    float sum = 0.f;
    for (int a = 0; a < group; ++a) {
        const int index = c * group + a;
        const int t = index % factor;
        if (t / area < temporal - 1) continue;  // The first temporal lane is zero-padded.
        const int yy = y + t % area / spatial;
        const int zz = z + t % spatial;
        sum += __bfloat162float(high[(size_t(yy) * width + zz) * in_channels + index / factor]);
    }
    x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + bf(sum / group));
}

__global__ void posterior_mode(const Bf* moments, const Bf* mean, const Bf* std,
                               Bf* out, int channels, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= n) return;
    const int c = i % channels;
    const float raw = __bfloat162float(moments[2 * (i - c) + c]);
    out[i] = __float2bfloat16_rn(bf(raw - __bfloat162float(mean[c])) / __bfloat162float(std[c]));
}

__global__ void denormalize(Bf* latent, const Bf* mean, const Bf* std, int channels, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i >= n) return;
    const int c = i % channels;
    const float scaled = bf(__bfloat162float(latent[i]) * __bfloat162float(std[c]));
    latent[i] = __float2bfloat16_rn(scaled + __bfloat162float(mean[c]));
}

__global__ void clamp_pixels(Bf* x, size_t n) {
    const size_t i = size_t(blockIdx.x) * Threads + threadIdx.x;
    if (i < n) {
        const float a = __bfloat162float(x[i]);
        x[i] = __float2bfloat16_rn(a < -1.f ? -1.f : a > 1.f ? 1.f : a);
    }
}

__global__ void softmax(const float* scores, Bf* weights, int keys) {
    __shared__ float maxima[Threads];
    const size_t start = size_t(blockIdx.x) * keys;
    float top = -CUDART_INF_F;
    for (int k = threadIdx.x; k < keys; k += Threads) top = fmaxf(top, scores[start + k]);
    maxima[threadIdx.x] = top;
    __syncthreads();
    for (int n = Threads / 2; n; n /= 2) {
        if (threadIdx.x < n) maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + n]);
        __syncthreads();
    }
    float sum = 0.f;
    for (int k = threadIdx.x; k < keys; k += Threads) sum += expf(scores[start + k] - maxima[0]);
    const float inv = 1.f / sum_block(sum);
    for (int k = threadIdx.x; k < keys; k += Threads)
        weights[start + k] = __float2bfloat16_rn(expf(scores[start + k] - maxima[0]) * inv);
}

int blas_error(cublasStatus_t code) { return -300 - int(code); }
}

extern "C" int ampweave_qwen_image_vae_norm(cudaStream_t stream, const Bf* x, const Bf* gamma,
        Bf* out, int rows, int channels, int silu) {
    if (!stream || !x || !gamma || !out || rows < 1 || channels < 1) return cudaErrorInvalidValue;
    normalized<<<rows, Threads, 0, stream>>>(x, gamma, out, channels, sqrtf(float(channels)), silu != 0);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_vae_convolve(cudaStream_t stream, void* blas,
        const Bf* x, const Bf* weights, const Bf* bias, Bf* out, Bf* col, float* gemm,
        int h, int w, int in_c, int out_c, int kernel, int resample, int tile) {
    if (!stream || !blas || !x || !weights || !bias || !out || !gemm ||
        h < 1 || w < 1 || in_c < 1 || out_c < 1 || tile < 1 ||
        (kernel != 1 && kernel != 3) || (resample && kernel != 3) ||
        resample < 0 || resample > 2 || (resample == 2 && (h % 2 || w % 2)) ||
        (kernel == 3 && !col)) return cudaErrorInvalidValue;
    const int dst_w = resample == 2 ? w / 2 : w * (resample ? 2 : 1);
    const int dst_h = resample == 2 ? h / 2 : h * (resample ? 2 : 1);
    const int rows = dst_h * dst_w;
    const int k = in_c * kernel * kernel;
    const float one = 1.f, zero = 0.f;
    for (int at = 0; at < rows;) {
        const int m = min(rows - at, tile);
        const Bf* in = kernel == 3 ? col : x + size_t(at) * in_c;
        if (kernel == 3) {
            neighborhoods<<<blocks(size_t(m) * k), Threads, 0, stream>>>(
                x, col, h, w, in_c, dst_w, kernel, resample, at, m * k);
        }
        const auto code = cublasGemmEx(static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N,
            out_c, m, k, &one, weights, CUDA_R_16BF, k, in, CUDA_R_16BF, k, &zero,
            gemm, CUDA_R_32F, out_c, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (code != CUBLAS_STATUS_SUCCESS) return blas_error(code);
        conv_bias<<<blocks(size_t(m) * out_c), Threads, 0, stream>>>(
            gemm, bias, out + size_t(at) * out_c, out_c, size_t(m) * out_c);
        at += m;
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_vae_attention(cudaStream_t stream, void* blas,
        const Bf* qkv, Bf* out, float* scores, Bf* probs, int rows, int channels, int tile) {
    if (!stream || !blas || !qkv || !out || !scores || !probs ||
        rows < 1 || channels < 1 || tile < 1) return cudaErrorInvalidValue;
    const float scale = 1.f / sqrtf(float(channels)), one = 1.f, zero = 0.f;
    const int stride = 3 * channels;
    for (int at = 0; at < rows;) {
        const int m = min(rows - at, tile);
        auto code = cublasGemmEx(static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N,
            rows, m, channels, &scale, qkv + channels, CUDA_R_16BF, stride,
            qkv + size_t(at) * stride, CUDA_R_16BF, stride, &zero, scores, CUDA_R_32F, rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (code != CUBLAS_STATUS_SUCCESS) return blas_error(code);
        softmax<<<m, Threads, 0, stream>>>(scores, probs, rows);
        code = cublasGemmEx(static_cast<cublasHandle_t>(blas), CUBLAS_OP_N, CUBLAS_OP_N,
            channels, m, rows, &one, qkv + 2 * channels, CUDA_R_16BF, stride,
            probs, CUDA_R_16BF, rows, &zero, out + size_t(at) * channels, CUDA_R_16BF, channels,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (code != CUBLAS_STATUS_SUCCESS) return blas_error(code);
        at += m;
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_vae_add(cudaStream_t stream, Bf* out, const Bf* residual,
        size_t n) {
    if (!stream || !out || !residual || n < 1) return cudaErrorInvalidValue;
    add_residual<<<blocks(n), Threads, 0, stream>>>(out, residual, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_vae_add_up(cudaStream_t stream, Bf* out, const Bf* low,
        int out_c, int in_c, int width, int temporal, size_t n) {
    if (!stream || !out || !low || out_c < 1 || in_c < 1 || width < 1 || n < 1 ||
        (temporal != 1 && temporal != 2) || (out_c * temporal * 4) % in_c)
        return cudaErrorInvalidValue;
    add_upsampled<<<blocks(n), Threads, 0, stream>>>(out, low, out_c, in_c, width, temporal, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_vae_add_down(cudaStream_t stream, Bf* out, const Bf* high,
        int out_c, int in_c, int width, int spatial, int temporal, size_t n) {
    if (!stream || !out || !high || out_c < 1 || in_c < 1 || width < 1 || n < 1 ||
        (spatial != 1 && spatial != 2) || (temporal != 1 && temporal != 2) || width % spatial ||
        (in_c * spatial * spatial * temporal) % out_c) return cudaErrorInvalidValue;
    add_downsampled<<<blocks(n), Threads, 0, stream>>>(out, high, out_c, in_c, width, spatial, temporal, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_vae_mode(cudaStream_t stream, const Bf* moments,
        const Bf* mean, const Bf* std, Bf* out, int channels, size_t n) {
    if (!stream || !moments || !mean || !std || !out || channels < 1 || n < 1)
        return cudaErrorInvalidValue;
    posterior_mode<<<blocks(n), Threads, 0, stream>>>(moments, mean, std, out, channels, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_vae_denormalize(cudaStream_t stream, Bf* latent,
        const Bf* mean, const Bf* std, int channels, size_t n) {
    if (!stream || !latent || !mean || !std || channels < 1 || n < 1 || n % channels)
        return cudaErrorInvalidValue;
    denormalize<<<blocks(n), Threads, 0, stream>>>(latent, mean, std, channels, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_image_vae_clamp(cudaStream_t stream, Bf* out, size_t n) {
    if (!stream || !out || n < 1) return cudaErrorInvalidValue;
    clamp_pixels<<<blocks(n), Threads, 0, stream>>>(out, n);
    return cudaPeekAtLastError();
}
