#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <curand_kernel.h>
#include <cstdint>
#include <type_traits>

namespace {
using Bf = nv_bfloat16;
constexpr int Hidden = 5376, Heads = 56, Head = 128, Inner = Heads * Head;
constexpr int Pairs = 48, Mlp = 14336, Threads = 128, TimeDim = 8;

struct AffineDescriptors {
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t weight{}, input{}, output{};
    cublasLtMatmulPreference_t preference{};
    ~AffineDescriptors() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (output) cublasLtMatrixLayoutDestroy(output);
        if (input) cublasLtMatrixLayoutDestroy(input);
        if (weight) cublasLtMatrixLayoutDestroy(weight);
        if (operation) cublasLtMatmulDescDestroy(operation);
    }
};

uint32_t alignment(const void* p) {
    const auto value = reinterpret_cast<uintptr_t>(p);
    const auto low_bit = value & (0 - value);
    return low_bit < 256 ? uint32_t(low_bit) : 256;
}

__device__ float f(Bf v) { return __bfloat162float(v); }
__device__ Bf bf(float v) { return __float2bfloat16_rn(v); }
__device__ float round_bf(float v) { return f(bf(v)); }

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

template <typename Bias, int Width>
__global__ void adaptive(const float* time, const half* w, const Bias* b, float* out, int states) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, state = blockIdx.y;
    if (col >= Width || state >= states) return;
    float value = 0.f;
    #pragma unroll
    // The mixed precision loader materializes untagged weights at BF16,
    // then widens them for the FP32 time embedding.
    for (int i = 0; i < TimeDim; ++i)
        value = fmaf(time[state * TimeDim + i], round_bf(__half2float(w[col * TimeDim + i])), value);
    float bias;
    if constexpr (std::is_same_v<Bias, Bf>) bias = f(b[col]);
    else bias = round_bf(__half2float(b[col]));
    out[size_t(state) * Width + col] = value + bias;
}

__global__ void rotary(const float* position, const float* frequency, Bf* output, int rows) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * Pairs) return;
    int axis = i % Pairs / 16, lane = i % 16;
    float sine, cosine;
    sincosf(position[3 * (i / Pairs) + axis] * frequency[lane], &sine, &cosine);
    output[2 * i] = bf(cosine);
    output[2 * i + 1] = bf(sine);
}

template <typename Out>
__global__ void normalize(const Bf* x, const Bf* gamma, const float* mod,
        const int* map, Out* out, int stage) {
    constexpr bool Final = std::is_same_v<Out, float>;
    int row = blockIdx.x, t = threadIdx.x, lane = t % 32;
    size_t first = size_t(row) * Hidden;
    __shared__ float partial[Threads / 32], inv;
    float sum = 0.f;
    // Match ATen's four-element lane groups before the warp reductions.
    for (int i = 4 * t; i < Hidden; i += 4 * Threads) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = f(x[first + i + j]);
            sum = fmaf(v, v, sum);
        }
    }
    sum = warp_sum(sum);
    if (!lane) partial[t / 32] = sum;
    __syncthreads();
    if (t < 32) {
        sum = warp_sum(t < Threads / 32 ? partial[t] : 0.f);
        if (!t) inv = rsqrtf(__fdiv_rn(sum, float(Hidden)) + 1e-5f);
    }
    __syncthreads();
    const float* m = nullptr;
    if (mod) {
        const size_t id = map[row];
        m = mod + (Final ? (id / 3) * 2 : id * 6 + stage * 3) * Hidden;
    }
    for (int i = t; i < Hidden; i += Threads) {
        float v = round_bf((f(x[first + i]) * inv) * f(gamma[i]));
        if constexpr (Final) {
            // The final layer widens the BF16 norm and applies FP32 shift/scale.
            out[first + i] = __fadd_rn(__fmul_rn(v, 1.f + m[i + Hidden]), m[i]);
        } else {
            if (m) {
                const float scale = round_bf(1.f + round_bf(m[i + Hidden]));
                v = round_bf(v * scale) + round_bf(m[i]);
            }
            out[first + i] = bf(v);
        }
    }
}

__global__ void blend_head(const Bf* bank, const float* coeff, float* out,
        size_t elements, int heads) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    float correction = 0.f;
    for (int h = 1; h < heads; ++h) {
        if (coeff[h] != 0.f) correction = fmaf(coeff[h], f(bank[h * elements + i]), correction);
    }
    out[i] = f(bank[i]) + correction;
}

__global__ void head_bias(float* x, const float* bias, size_t elements, int width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) x[i] += bias[i % width];
}

__global__ void cast_affine(const float* x, const float* bias, Bf* out,
        size_t elements, int width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) out[i] = bias ? bf(x[i] + bias[i % width]) : bf(x[i]);
}

__global__ void model_input(const float* x, float* out, size_t count, float carry) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = round_bf(round_bf(x[i]) * carry);
}

__global__ void scale_sample(float* x, size_t count, float gain) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] *= gain;
}

__global__ void reference_noise(float* x, const float* noise, size_t count, float strength, float gain) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        x[i] = __fadd_rn(x[i] * strength, noise[i] * gain);
}

__global__ void stereo_noise(float* visual, float* stereo, size_t visual_n, size_t count,
        uint64_t seed, uint64_t counter) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t span = size_t(gridDim.x) * blockDim.x;
    if (index >= count) return;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, index, counter, &state);
    for (size_t base = index; base < count; base += span * 4) {
        const float4 sample = curand_normal4(&state);
        const float word[] = {sample.x, sample.y, sample.z, sample.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const size_t i = base + span * j;
            if (i < visual_n) visual[i] = word[j];
            else if (i < count) stereo[i - visual_n] = word[j];
        }
    }
}

__global__ void sampler_step(float* sample, const float* head, const float* noise,
        size_t count, float sigma, float next, float carry, float source_scale,
        float velocity_scale, bool euler) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float state = sample[i];
    float velocity = -round_bf(head[i]);
    if (source_scale != 0.f) {
        const float carried = round_bf(round_bf(state) * carry);
        const float source_term = round_bf(source_scale * carried);
        velocity = round_bf(source_term + round_bf(velocity_scale * velocity));
    }
    const float x0 = __fsub_rn(state, __fmul_rn(sigma, velocity));
    if (euler) {
        const float derivative = __fdiv_rn(state - x0, sigma);
        sample[i] = __fadd_rn(state, __fmul_rn(derivative, next - sigma));
    } else {
        sample[i] = noise ? __fadd_rn((1.f - next) * x0, next * noise[i]) : x0;
    }
}

__global__ void add(Bf* x, const Bf* branch, const float* mod, const int* map,
        int width, int stage, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float gate = 1.f;
    if (mod) gate = round_bf(mod[(size_t(map[i / width]) * 6 + stage * 3 + 2) * width + i % width]);
    x[i] = bf(fmaf(f(branch[i]), gate, f(x[i])));
}

__global__ void pack(const Bf* qkv, const Bf* qw, const Bf* kw, const Bf* rotary,
                     Bf* q, Bf* k, Bf* v) {
    int row = blockIdx.x / Heads, head = blockIdx.x % Heads, t = threadIdx.x, lane = t % 32;
    const Bf* head_q = qkv + size_t(row) * 3 * Inner + head * Head;
    __shared__ float qs[Head], ks[Head], inv[2];
    if (t < 64) {
        const int which = t / 32;
        const Bf* x = head_q + which * Inner;
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < Head / 32; ++i) {
            // The non-rotary refiner calls ATen's separate head RMSNorm.
            const float elem = f(x[rotary ? lane + i * 32 : lane * (Head / 32) + i]);
            sum = fmaf(elem, elem, sum);
        }
        sum = warp_sum(sum);
        if (!lane) inv[which] = rsqrtf(sum / Head + 1e-5f);
    }
    __syncthreads();
    float qi = (f(head_q[t]) * inv[0]) * f(qw[t]);
    float ki = (f(head_q[Inner + t]) * inv[1]) * f(kw[t]);
    if (rotary) {
        qi = round_bf(qi);
        ki = round_bf(ki);
        qs[t] = qi;
        ks[t] = ki;
        __syncthreads();
        if (t < 2 * Pairs) {
            int j = t < Pairs ? t + Pairs : t - Pairs;
            size_t r = (size_t(row) * Pairs + t % Pairs) * 2;
            float c = f(rotary[r]), s = f(rotary[r + 1]) * (t < Pairs ? -1.f : 1.f);
            qi = fmaf(s, qs[j], qi * c);
            ki = fmaf(s, ks[j], ki * c);
        }
    }
    size_t dest = size_t(blockIdx.x) * Head + t;
    q[dest] = bf(qi); k[dest] = bf(ki); v[dest] = head_q[2 * Inner + t];
}

__global__ void swiglu(const Bf* x, Bf* out, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    size_t p = (i / Mlp) * (2 * Mlp) + i % Mlp;
    float gate = f(x[p]);
    const float silu = round_bf(gate / (1.f + expf(-gate)));
    out[i] = bf(silu * f(x[p + Mlp]));
}

template <bool Inverse>
__global__ void video_latents(const float* in, float* out, int t, int h, int w,
                             int patch_h, int patch_w, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr int Patch = 96;
    int feature = i % Patch, channel = feature / 4;
    size_t row = i / Patch;
    int x = 2 * (row % patch_w) + (feature % 2);
    int y = 2 * ((row / patch_w) % patch_h) + ((feature / 2) % 2);
    if constexpr (Inverse) {
        if (x >= w || y >= h) return;
    } else {
        // The checkpoint uses one circular padded row or column for odd sides.
        if (x == w) x = 0;
        if (y == h) y = 0;
    }
    size_t frame = row / (size_t(patch_h) * patch_w);
    size_t original = ((size_t(channel) * t + frame) * h + y) * w + x;
    if constexpr (Inverse) out[original] = in[i];
    else out[i] = in[original];
}

template <bool Inverse>
__global__ void audio_latents(const float* in, float* out, int frames, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    size_t original = (i % 32) * (2 * size_t(frames)) + i / 32;
    if constexpr (Inverse) out[original] = in[i];
    else out[i] = in[original];
}
} // namespace

extern "C" int ampweave_h3_adaptive(cudaStream_t s, const float* time, const half* w,
        const void* bias, float* out, int states, bool half_bias, bool final) {
    if (!s || !time || !w || !bias || !out || states < 1 || states > 65535)
        return cudaErrorInvalidValue;
    constexpr int Block = 3 * 6 * Hidden, Final = 2 * Hidden;
    if (final) {
        const dim3 grid((Final + Threads - 1) / Threads, states);
        if (half_bias) adaptive<half, Final><<<grid, Threads, 0, s>>>(
            time, w, static_cast<const half*>(bias), out, states);
        else adaptive<Bf, Final><<<grid, Threads, 0, s>>>(
            time, w, static_cast<const Bf*>(bias), out, states);
    } else {
        const dim3 grid((Block + Threads - 1) / Threads, states);
        if (half_bias) adaptive<half, Block><<<grid, Threads, 0, s>>>(
            time, w, static_cast<const half*>(bias), out, states);
        else adaptive<Bf, Block><<<grid, Threads, 0, s>>>(
            time, w, static_cast<const Bf*>(bias), out, states);
    }
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_rotary(cudaStream_t s, const float* positions, const float* freq,
        Bf* out, int rows) {
    rotary<<<(size_t(rows) * Pairs + Threads - 1) / Threads, Threads, 0, s>>>(positions, freq, out, rows);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_normalize(cudaStream_t s, const Bf* x, const Bf* gamma,
        const float* mod, const int* map, Bf* out, int rows, int stage) {
    normalize<<<rows, Threads, 0, s>>>(x, gamma, mod, map, out, stage);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_normalize_output(cudaStream_t s, const Bf* x, const Bf* gamma,
        const float* mod, const int* map, float* out, int rows) {
    normalize<<<rows, Threads, 0, s>>>(x, gamma, mod, map, out, 0);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_blend_head(cudaStream_t s, const Bf* bank, const float* coeff,
        float* out, int width, int heads) {
    const size_t elements = size_t(width) * (Hidden + 1);
    blend_head<<<(elements + Threads - 1) / Threads, Threads, 0, s>>>(
        bank, coeff, out, elements, heads);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_head_bias(cudaStream_t s, float* x, const float* bias,
        int rows, int width) {
    const size_t elements = size_t(rows) * width;
    head_bias<<<(elements + Threads - 1) / Threads, Threads, 0, s>>>(x, bias, elements, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_cast_affine(cudaStream_t s, const float* x,
        const float* bias, Bf* out, int rows, int width) {
    const size_t elements = size_t(rows) * width;
    cast_affine<<<(elements + Threads - 1) / Threads, Threads, 0, s>>>(
        x, bias, out, elements, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_model_input(cudaStream_t s, const float* x, float* out,
        int count, float carry) {
    model_input<<<(size_t(count) + Threads - 1) / Threads, Threads, 0, s>>>(x, out, count, carry);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_scale_sample(cudaStream_t s, float* x, int count, float gain) {
    scale_sample<<<(size_t(count) + Threads - 1) / Threads, Threads, 0, s>>>(x, count, gain);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_reference_noise(cudaStream_t s, float* x, const float* noise,
        size_t count, float strength, float gain) {
    reference_noise<<<(count + Threads - 1) / Threads, Threads, 0, s>>>(
        x, noise, count, strength, gain);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_stereo_noise(cudaStream_t s, float* visual, float* stereo,
        size_t visual_n, size_t stereo_n, uint64_t seed, uint64_t* counter) {
    constexpr size_t threads = 256;
    if (!s || !visual || !stereo || !counter || !visual_n || !stereo_n)
        return cudaErrorInvalidValue;
    int d, sms, per_sm;
    auto rc = cudaGetDevice(&d);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, d);
    if (rc != cudaSuccess) return rc;
    const size_t count = visual_n + stereo_n;
    const size_t blocks = min((count + threads - 1) / threads, size_t(sms) * (per_sm / threads));
    if (!blocks) return cudaErrorNotSupported;
    const size_t advance = ((count - 1) / (blocks * threads * 4) + 1) * 4;
    if (*counter > UINT64_MAX - advance) return cudaErrorInvalidValue;
    stereo_noise<<<blocks, threads, 0, s>>>(visual, stereo, visual_n, count, seed, *counter);
    rc = cudaPeekAtLastError();
    if (rc == cudaSuccess) *counter += advance;
    return rc;
}

extern "C" int ampweave_h3_sampler_step(cudaStream_t s, float* sample, const float* head,
        const float* noise, int count, float sigma, float next, float carry,
        float source_scale, float velocity_scale, bool euler) {
    sampler_step<<<(size_t(count) + Threads - 1) / Threads, Threads, 0, s>>>(
        sample, head, noise, count, sigma, next, carry, source_scale, velocity_scale, euler);
    return cudaPeekAtLastError();
}

namespace {
int affine(cudaStream_t s, void* handle, const void* x, const void* w, const void* bias,
        void* y, void* work, size_t work_size, int rows, int width, int columns,
        cudaDataType_t dtype, bool fp32_reduce = false) {
    if (!s || !handle || !x || !w || !bias || !y || !work || !work_size ||
            rows < 1 || width < 1 || columns < 1)
        return cudaErrorInvalidValue;
    const auto lt = static_cast<cublasLtHandle_t>(handle);
    const auto trans = CUBLAS_OP_T;
    const auto epilogue = CUBLASLT_EPILOGUE_BIAS;
    AffineDescriptors d;
#define AW_LT(call) do { const auto rc = (call); if (rc != CUBLAS_STATUS_SUCCESS) return -300 - int(rc); } while (0)
    AW_LT(cublasLtMatmulDescCreate(&d.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    AW_LT(cublasLtMatmulDescSetAttribute(d.operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    AW_LT(cublasLtMatmulDescSetAttribute(d.operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    AW_LT(cublasLtMatmulDescSetAttribute(d.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    AW_LT(cublasLtMatrixLayoutCreate(&d.weight, dtype, width, columns, width));
    AW_LT(cublasLtMatrixLayoutCreate(&d.input, dtype, width, rows, width));
    AW_LT(cublasLtMatrixLayoutCreate(&d.output, dtype, columns, rows, columns));
    AW_LT(cublasLtMatmulPreferenceCreate(&d.preference));
    AW_LT(cublasLtMatmulPreferenceSetAttribute(d.preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &work_size, sizeof(work_size)));
    if (fp32_reduce) {
        const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        AW_LT(cublasLtMatmulPreferenceSetAttribute(d.preference, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
            &reduction, sizeof(reduction)));
    }
    const uint32_t a = alignment(w), b = alignment(x), c = alignment(y);
    AW_LT(cublasLtMatmulPreferenceSetAttribute(d.preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &a, sizeof(a)));
    AW_LT(cublasLtMatmulPreferenceSetAttribute(d.preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &b, sizeof(b)));
    AW_LT(cublasLtMatmulPreferenceSetAttribute(d.preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &c, sizeof(c)));
    AW_LT(cublasLtMatmulPreferenceSetAttribute(d.preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &c, sizeof(c)));
    cublasLtMatmulHeuristicResult_t heuristic;
    int returned = 0;
    AW_LT(cublasLtMatmulAlgoGetHeuristic(lt, d.operation, d.weight, d.input, d.output, d.output,
        d.preference, 1, &heuristic, &returned));
    if (!returned) return -300 - int(CUBLAS_STATUS_NOT_SUPPORTED);
    constexpr float alpha = 1.f, beta = 0.f;
    AW_LT(cublasLtMatmul(lt, d.operation, &alpha, w, d.weight, x, d.input, &beta, y, d.output,
        y, d.output, &heuristic.algo, work, work_size, s));
#undef AW_LT
    return 0;
}
} // namespace

extern "C" int ampweave_bf16_linear_bias(cudaStream_t s, void* handle, const void* x,
        const void* w, const void* bias, void* y, void* work, size_t work_size,
        int rows, int width, int columns) {
    return affine(s, handle, x, w, bias, y, work, work_size, rows, width, columns, CUDA_R_16BF);
}

extern "C" int ampweave_bf16_linear_bias_fp32_reduce(cudaStream_t s, void* handle, const void* x,
        const void* w, const void* bias, void* y, void* work, size_t work_size,
        int rows, int width, int columns) {
    return affine(s, handle, x, w, bias, y, work, work_size, rows, width, columns, CUDA_R_16BF, true);
}

extern "C" int ampweave_h3_text_linear(cudaStream_t s, void* handle, const Bf* x,
        const Bf* w, const Bf* bias, Bf* y, void* work, size_t work_size, int rows, int width) {
    return ampweave_bf16_linear_bias(s, handle, x, w, bias, y, work, work_size,
        rows, width, Hidden);
}

extern "C" int ampweave_h3_fp32_linear(cudaStream_t s, void* handle, const float* x,
        const float* w, const float* bias, float* y, void* work, size_t work_size,
        int rows, int width, int columns) {
    return affine(s, handle, x, w, bias, y, work, work_size, rows, width, columns, CUDA_R_32F);
}

extern "C" int ampweave_h3_vae_linear(cudaStream_t s, void* handle, const half* x,
        const half* w, const half* bias, half* y, void* work, size_t work_size,
        int rows, int width, int columns) {
    return affine(s, handle, x, w, bias, y, work, work_size, rows, width, columns, CUDA_R_16F);
}

extern "C" int ampweave_h3_add(cudaStream_t s, Bf* x, const Bf* b, const float* mod,
        const int* map, int rows, int width, int stage) {
    const size_t count = size_t(rows) * width;
    add<<<(count + Threads - 1) / Threads, Threads, 0, s>>>(x, b, mod, map, width, stage, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_pack(cudaStream_t s, const Bf* qkv, const Bf* qw,
        const Bf* kw, const Bf* rotary, Bf* q, Bf* k, Bf* v, int rows) {
    pack<<<rows * Heads, Head, 0, s>>>(qkv, qw, kw, rotary, q, k, v);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_swiglu(cudaStream_t s, const Bf* x, Bf* out, int rows) {
    const size_t count = size_t(rows) * Mlp;
    swiglu<<<(count + Threads - 1) / Threads, Threads, 0, s>>>(x, out, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_video_latents(cudaStream_t s, const float* in, float* out,
        int t, int h, int w, bool inverse) {
    int ph = (h + 1) / 2, pw = (w + 1) / 2;
    size_t count = size_t(t) * ph * pw * 96;
    size_t blocks = (count + Threads - 1) / Threads;
    if (inverse) video_latents<true><<<blocks, Threads, 0, s>>>(in, out, t, h, w, ph, pw, count);
    else video_latents<false><<<blocks, Threads, 0, s>>>(in, out, t, h, w, ph, pw, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_h3_audio_latents(cudaStream_t s, const float* in, float* out,
        int frames, bool inverse) {
    size_t count = size_t(frames) * 64;
    size_t blocks = (count + Threads - 1) / Threads;
    if (inverse) audio_latents<true><<<blocks, Threads, 0, s>>>(in, out, frames, count);
    else audio_latents<false><<<blocks, Threads, 0, s>>>(in, out, frames, count);
    return cudaPeekAtLastError();
}
