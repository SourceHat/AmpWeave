#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using Bf = __nv_bfloat16;
constexpr int Threads = 256;

struct Experts {
    const Bf *input, *gate_up, *down;
    const int* ids;
    const float* weights;
    Bf *gate_values, *activated, *routed, *output;
    const void **matrices, **inputs;
    void** outputs;
    int rows, latent, middle, experts, routes;
    float clamp;
};

__global__ void convert(const Bf* src, float* dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void seed(Bf* embeddings, const Bf* delta, const Bf* gate, int rows,
        int hidden, int width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * hidden) return;
    const size_t at = (i / hidden) * width * hidden + i % hidden;
    const Bf d = __float2bfloat16_rn(__bfloat162float(delta[i]) *
        __bfloat162float(gate[i % hidden]));
    embeddings[at] = __float2bfloat16_rn(__bfloat162float(embeddings[at]) + __bfloat162float(d));
}

__global__ void set_tables(Experts x, bool down) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= x.rows * x.routes) return;
    const int id = max(0, min(x.experts - 1, x.ids[r]));
    if (!down) {
        x.matrices[r] = x.gate_up + size_t(id) * 2 * x.middle * x.latent;
        x.inputs[r] = x.input + size_t(r / x.routes) * x.latent;
        x.outputs[r] = x.gate_values + size_t(r) * 2 * x.middle;
    } else {
        x.matrices[r] = x.down + size_t(id) * x.latent * x.middle;
        x.inputs[r] = x.activated + size_t(r) * x.middle;
        x.outputs[r] = x.routed + size_t(r) * x.latent;
    }
}

__global__ void activate(Experts x) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(x.rows) * x.routes * x.middle) return;
    const size_t at = (i / x.middle) * 2 * x.middle + i % x.middle;
    const float gate = fminf(x.clamp, __bfloat162float(x.gate_values[at]));
    const float up = fmaxf(-x.clamp, fminf(x.clamp, __bfloat162float(x.gate_values[at + x.middle])));
    const Bf silu = __float2bfloat16_rn(gate / (1.f + expf(-gate)));
    x.activated[i] = __float2bfloat16_rn(__bfloat162float(silu) * up);
}

__global__ void merge(Experts x) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(x.rows) * x.latent) return;
    const int r = i / x.latent, col = i % x.latent;
    float out = 0.f;
    for (int j = 0; j < x.routes; ++j) {
        const int k = r * x.routes + j;
        if (x.ids[k] < 0 || x.ids[k] >= x.experts) continue;
        const Bf w = __float2bfloat16_rn(x.weights[k]);
        const Bf a = x.routed[size_t(k) * x.latent + col];
        out += __bfloat162float(__float2bfloat16_rn(__bfloat162float(w) * __bfloat162float(a)));
    }
    x.output[i] = __float2bfloat16_rn(out);
}
}

extern "C" int ampweave_hy4_draft_float(cudaStream_t s, const Bf* src, float* dst, size_t n) {
    if (!s || !src || !dst || n < 1) return cudaErrorInvalidValue;
    convert<<<(n + Threads - 1) / Threads, Threads, 0, s>>>(src, dst, n);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_draft_seed(cudaStream_t s, Bf* out, const Bf* delta, const Bf* gate,
        int rows, int hidden, int width) {
    if (!s || !out || !delta || !gate || rows < 1 || hidden < 1 || width < 2)
        return cudaErrorInvalidValue;
    seed<<<(size_t(rows) * hidden + Threads - 1) / Threads, Threads, 0, s>>>(
        out, delta, gate, rows, hidden, width);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_hy4_draft_experts(cudaStream_t s, cublasHandle_t h, const Experts* args) {
    if (!s || !h || !args || !args->input || !args->gate_up || !args->down || !args->ids
        || !args->weights || !args->gate_values || !args->activated || !args->routed
        || !args->output || !args->matrices || !args->inputs || !args->outputs
        || args->rows < 1 || args->latent < 1 || args->middle < 1 || args->experts < 1
        || args->routes < 1 || !(args->clamp > 0.f)) return cudaErrorInvalidValue;
    const auto x = *args;
    const int n = x.rows * x.routes;
    const int blocks = (n + Threads - 1) / Threads;
    const float one = 1.f, zero = 0.f;
    auto mm = [&](int k, int m) {
        return cublasGemmBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, 1, k,
            &one, x.matrices, CUDA_R_16BF, k, x.inputs, CUDA_R_16BF, k,
            &zero, x.outputs, CUDA_R_16BF, m, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    };
    set_tables<<<blocks, Threads, 0, s>>>(x, false);
    auto rc = mm(x.latent, 2 * x.middle);
    if (rc != CUBLAS_STATUS_SUCCESS) return -300 - int(rc);
    activate<<<(size_t(n) * x.middle + Threads - 1) / Threads, Threads, 0, s>>>(x);
    set_tables<<<blocks, Threads, 0, s>>>(x, true);
    rc = mm(x.middle, x.latent);
    if (rc != CUBLAS_STATUS_SUCCESS) return -300 - int(rc);
    merge<<<(size_t(x.rows) * x.latent + Threads - 1) / Threads, Threads, 0, s>>>(x);
    return cudaPeekAtLastError();
}
