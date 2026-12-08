#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Threads = 256;

__device__ float rounded(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

__global__ void gather(const int32_t* ids, const int8_t* packed, const half* scales,
        half* out, int hidden, int vocab) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (d >= hidden) return;
    const int id = ids[row];
    const float v = id >= 0 && id < vocab
        ? rounded(float(packed[size_t(id) * hidden + d]) * __half2float(scales[id])) : 0.f;
    out[size_t(row) * hidden + d] = __float2half_rn(v);
}

template<bool ToBf>
__global__ void cast(const void* from, void* to, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if constexpr (ToBf)
        static_cast<Bf*>(to)[i] = __float2bfloat16_rn(__half2float(static_cast<const half*>(from)[i]));
    else
        static_cast<float*>(to)[i] = __bfloat162float(static_cast<const Bf*>(from)[i]);
}

template<bool Enter>
__global__ void transition(void* hidden, void* residual, int width, int streams) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (d >= width) return;
    auto* x = static_cast<half*>(hidden) + size_t(r) * width + d;
    auto* v = static_cast<Bf*>(residual) + size_t(r) * width * streams + d;
    if constexpr (Enter) {
        Bf value = __float2bfloat16_rn(__half2float(*x));
        for (int s = 0; s < streams; ++s) v[s * width] = value;
    } else {
        float sum = 0;
        for (int s = 0; s < streams; ++s) sum += __bfloat162float(v[s * width]);
        *x = __float2half_rn(rounded(sum / streams));
    }
}

__global__ void normalize(const Bf* residual, float* out, int width) {
    const int t = threadIdx.x;
    const size_t off = size_t(blockIdx.x) * width;
    float sum = 0;
    for (int i = t; i < width; i += Threads) {
        const float v = __bfloat162float(residual[off + i]);
        sum = fmaf(v, v, sum);
    }
    for (int shift = 16; shift; shift /= 2) sum += __shfl_down_sync(0xffffffff, sum, shift);
    __shared__ float sums[Threads / 32];
    __shared__ float scale;
    if (t % 32 == 0) sums[t / 32] = sum;
    __syncthreads();
    if (t == 0) {
        sum = 0;
        for (float w : sums) sum += w;
        scale = rsqrtf(sum / width + 1e-6f);
    }
    __syncthreads();
    for (int i = t; i < width; i += Threads)
        out[off + i] = __bfloat162float(residual[off + i]) * scale;
}

template<int S>
__device__ void normalize_log(float* a, int stride) {
    float hi = a[0];
    #pragma unroll
    for (int i = 1; i < S; ++i) hi = fmaxf(hi, a[i * stride]);
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < S; ++i) sum += expf(a[i * stride] - hi);
    const float log_sum = hi + logf(sum);
    #pragma unroll
    for (int i = 0; i < S; ++i) a[i * stride] -= log_sum;
}

template<int S>
constexpr int coefficient_count = 2 * S + S * S;

template<int S>
__global__ void coefficients(const float* logits, const float* bias, Bf* out, int rows,
        int iterations, bool fixed_identity) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = logits + size_t(r) * (fixed_identity ? 2 * S : coefficient_count<S>);
    Bf* c = out + size_t(r) * coefficient_count<S>;
    #pragma unroll
    for (int i = 0; i < 2 * S; ++i)
        c[i] = __float2bfloat16_rn((i < S ? 1.f : 2.f) / (1.f + expf(-(x[i] + bias[i]))));
    float a[S * S];
    #pragma unroll
    for (int i = 0; i < S * S; ++i)
        a[i] = fixed_identity ? (i / S == i % S ? 1.f : 0.f) : x[2 * S + i] + bias[2 * S + i];
    if (!fixed_identity) {
        for (int j = 0; j < iterations; ++j) {
            #pragma unroll
            for (int i = 0; i < S; ++i) normalize_log<S>(a + i * S, 1);
            #pragma unroll
            for (int i = 0; i < S; ++i) normalize_log<S>(a + i, S);
        }
    }
    #pragma unroll
    for (int i = 0; i < S * S; ++i)
        c[2 * S + i] = __float2bfloat16_rn(fixed_identity ? a[i] : expf(a[i]));
}

template<int S>
__global__ void branch(const Bf* residual, const Bf* coeff, half* out, int hidden, float scale) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (d >= hidden) return;
    const Bf* v = residual + size_t(r) * S * hidden + d;
    const Bf* c = coeff + size_t(r) * coefficient_count<S>;
    float y = 0;
    #pragma unroll
    for (int s = 0; s < S; ++s) y = fmaf(__bfloat162float(c[s]), __bfloat162float(v[s * hidden]), y);
    out[size_t(r) * hidden + d] = __float2half_rn(rounded(rounded(y) * scale));
}

template<int S>
__global__ void merge(Bf* residual, const Bf* coeff, const half* update, int hidden) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (d >= hidden) return;
    Bf* v = residual + size_t(r) * S * hidden + d;
    const Bf* c = coeff + size_t(r) * coefficient_count<S> + S;
    const float p = rounded(__half2float(update[size_t(r) * hidden + d]));
    float old[S];
    #pragma unroll
    for (int i = 0; i < S; ++i) old[i] = __bfloat162float(v[i * hidden]);
    #pragma unroll
    for (int s = 0; s < S; ++s) {
        float y = 0;
        #pragma unroll
        for (int i = 0; i < S; ++i) y = fmaf(__bfloat162float(c[S + s * S + i]), old[i], y);
        v[s * hidden] = __float2bfloat16_rn(rounded(y) + rounded(__bfloat162float(c[s]) * p));
    }
}

bool geometry(int rows, int hidden, int streams) {
    return rows >= 1 && rows <= 4096 && hidden >= 1 && hidden <= 16384 && (streams == 2 || streams == 4);
}

template<int S>
int make_branch(cudaStream_t stream, const Bf* r, const float* logits, const float* bias,
        Bf* c, half* out, int rows, int hidden, int iterations, bool fixed_identity, float scale) {
    coefficients<S><<<(rows + 63) / 64, 64, 0, stream>>>(logits, bias, c, rows, iterations, fixed_identity);
    auto rc = cudaPeekAtLastError();
    if (rc != cudaSuccess) return rc;
    branch<S><<<dim3((hidden + Threads - 1) / Threads, rows), Threads, 0, stream>>>(r, c, out, hidden, scale);
    return cudaPeekAtLastError();
}
}

extern "C" int ampweave_sense_gather(cudaStream_t stream, const int32_t* ids, const int8_t* weight,
        const void* scales, void* out, int rows, int hidden, int vocab) {
    if (!stream || !ids || !weight || !scales || !out || !geometry(rows, hidden, 2) || vocab <= 0)
        return cudaErrorInvalidValue;
    gather<<<dim3((hidden + Threads - 1) / Threads, rows), Threads, 0, stream>>>(
        ids, weight, static_cast<const half*>(scales), static_cast<half*>(out), hidden, vocab);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_sense_cast(cudaStream_t stream, const void* from, void* to, size_t count, int to_bf) {
    if (!stream || !from || !to || !count || count > size_t(0x7fffffff) * Threads) return cudaErrorInvalidValue;
    auto grid = (count + Threads - 1) / Threads;
    if (to_bf) cast<true><<<grid, Threads, 0, stream>>>(from, to, count);
    else cast<false><<<grid, Threads, 0, stream>>>(from, to, count);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mhc_transition(cudaStream_t stream, void* hidden, void* residual,
        int rows, int width, int streams, int enter) {
    if (!stream || !hidden || !residual || !geometry(rows, width, streams)) return cudaErrorInvalidValue;
    dim3 grid((width + Threads - 1) / Threads, rows);
    if (enter) transition<true><<<grid, Threads, 0, stream>>>(hidden, residual, width, streams);
    else transition<false><<<grid, Threads, 0, stream>>>(hidden, residual, width, streams);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mhc_normalize(cudaStream_t stream, const void* r, float* out,
        int rows, int width, int streams) {
    if (!stream || !r || !out || !geometry(rows, width, streams)) return cudaErrorInvalidValue;
    normalize<<<rows, Threads, 0, stream>>>(static_cast<const Bf*>(r), out, width * streams);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_mhc_branch(cudaStream_t stream, const void* r, const float* logits, const float* bias,
        void* coeff, void* out, int rows, int width, int streams, int iterations, int identity, float scale) {
    if (!stream || !r || !logits || !bias || !coeff || !out || !geometry(rows, width, streams)
        || iterations < 1 || iterations > 64 || !(scale > 0))
        return cudaErrorInvalidValue;
    const auto* in = static_cast<const Bf*>(r);
    auto* c = static_cast<Bf*>(coeff);
    auto* x = static_cast<half*>(out);
    return streams == 2
        ? make_branch<2>(stream, in, logits, bias, c, x, rows, width, iterations, identity, scale)
        : make_branch<4>(stream, in, logits, bias, c, x, rows, width, iterations, identity, scale);
}

extern "C" int ampweave_mhc_merge(cudaStream_t stream, void* r, const void* coeff, const void* update,
        int rows, int width, int streams) {
    if (!stream || !r || !coeff || !update || !geometry(rows, width, streams)) return cudaErrorInvalidValue;
    auto* resid = static_cast<Bf*>(r);
    const auto* c = static_cast<const Bf*>(coeff);
    const auto* x = static_cast<const half*>(update);
    dim3 grid((width + Threads - 1) / Threads, rows);
    if (streams == 2) merge<2><<<grid, Threads, 0, stream>>>(resid, c, x, width);
    else merge<4><<<grid, Threads, 0, stream>>>(resid, c, x, width);
    return cudaPeekAtLastError();
}
