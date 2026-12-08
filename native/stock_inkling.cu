#include "abi.h"
#include "quant/reconstruct.cuh"
#include <cuda_bf16.h>

#define CEIL_DIVIDE(x, d) (((x) + (d) - 1) / (d))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#include "quant/exl3_gemm_inner.cuh"
#undef MAX
#undef CEIL_DIVIDE

namespace {
using Bf = __nv_bfloat16;
using Bank = AmpWeaveStockBank;
struct Group { int expert, first; };

int tile_rows(int rows) { return rows <= 2 ? rows : rows <= 4 ? 4 : 16; }

struct Scratch {
    int *counts, *pairs, *total;
    Group* groups;
    half *input, *rotated, *values, *down;
    int* locks;
    int capacity;
    size_t bytes;
};

bool valid(int rows, int e, int h, int i, int top) {
    return rows >= 1 && rows <= 4096 && e >= 1 && e <= 512
        && h >= 128 && h <= 16384 && h % 128 == 0
        && i >= 128 && i <= 8192 && i % 128 == 0
        && top >= 1 && top <= 16 && top <= e;
}

Scratch layout(void* workspace, int rows, int e, int h, int i, int top) {
    int m = tile_rows(rows);
    int pairs = rows * top;
    int groups = min(pairs, e + (pairs + m - 1) / m);
    size_t offset = 0;
    auto take = [&](size_t bytes) {
        auto* p = workspace ? static_cast<char*>(workspace) + offset : nullptr;
        offset += (bytes + 255) & ~size_t(255);
        return p;
    };
    Scratch s;
    s.counts = reinterpret_cast<int*>(take(e * sizeof(int)));
    s.pairs = reinterpret_cast<int*>(take(size_t(e) * rows * sizeof(int)));
    s.total = reinterpret_cast<int*>(take(sizeof(int)));
    s.groups = reinterpret_cast<Group*>(take(groups * sizeof(Group)));
    const size_t input_words = size_t(groups) * m * max(h, i);
    s.input = reinterpret_cast<half*>(take(input_words * sizeof(half)));
    s.rotated = reinterpret_cast<half*>(take(input_words * sizeof(half)));
    s.values = reinterpret_cast<half*>(take(size_t(groups) * m * max(h, 2*i) * sizeof(half)));
    s.down = reinterpret_cast<half*>(take(size_t(pairs) * h * sizeof(half)));
    s.locks = reinterpret_cast<int*>(take(size_t(groups) * (max(h, 2*i) / 16) * sizeof(int)));
    s.capacity = groups;
    s.bytes = offset;
    return s;
}

__global__ void assign(Scratch s, const int* ids, int rows, int e, int top) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= rows * top) return;
    const int expert = ids[pair];
    if (expert < 0 || expert >= e) return;
    const int idx = atomicAdd(s.counts + expert, 1);
    if (idx < rows) s.pairs[size_t(expert) * rows + idx] = pair;
}

template<int M>
__global__ void schedule(Scratch s, int rows, int e) {
    const int expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= e) return;
    const int length = min(s.counts[expert], rows);
    if (!length) return;
    const int n = (length + M - 1) / M;
    const int first = atomicAdd(s.total, n);
    for (int i = 0; i < n && first + i < s.capacity; ++i)
        s.groups[first + i] = Group{expert, i * M};
}

template<int M>
__global__ void gather(Scratch s, Bank w, const Bf* input, int rows, int h, int top) {
    const int g = blockIdx.z;
    if (g >= *s.total) return;
    const Group group = s.groups[g];
    const int slot = group.first + blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h) return;
    const int pair = slot < min(s.counts[group.expert], rows)
        ? s.pairs[size_t(group.expert) * rows + slot] : -1;
    const half a = pair < 0 ? __float2half_rn(0)
        : __float2half_rn(__bfloat162float(input[size_t(pair / top) * h + col]));
    const half scale = reinterpret_cast<const half*>(w.suh)[size_t(group.expert) * h + col];
    s.input[(size_t(g) * M + blockIdx.y) * h + col] = __hmul(a, scale);
}

template<int M>
__global__ void rotate(Scratch s, int width) {
    const int g = blockIdx.z;
    const int chunk = blockIdx.x * 4 + threadIdx.x / 32;
    if (g >= *s.total || chunk >= M * width / 128) return;
    const size_t start = size_t(g) * M * width + chunk * 128;
    had_hf_r_128_inner<false, false>(
        s.input + start, s.rotated + start, nullptr, 0.08838834764831845f);
}

constexpr int K = 32, N = 128, STAGES = 4, FRAGS = 3;
constexpr int Shared = exl3_gemm_smem_bytes(16, K, N, STAGES, FRAGS, 8, false, true);
static_assert(Shared <= 48 * 1024);

template<int M>
__global__ __launch_bounds__(512) void project(Bank w, Scratch s, int rows, int k, int n) {
    const int g = blockIdx.z;
    if (g >= *s.total) return;
    const Group group = s.groups[g];
    const int len = min(M, min(s.counts[group.expert], rows) - group.first);
    const size_t stride = (size_t(k) / 16) * (n / 16) * 128;
    // Each block owns all K tiles for one 128-column output tile. The EXL3
    // epilogue applies the output rotation before this matrix reaches the router.
    exl3_gemm_kernel_inner<8, false, false, 2, 16, K, N, STAGES, FRAGS, true>(
        s.rotated + size_t(g) * M * k, w.packed + group.expert * stride,
        s.values + size_t(g) * M * n, len, k, n, s.locks + size_t(g) * (n / 16),
        reinterpret_cast<const half*>(w.svh) + size_t(group.expert) * n);
}

template<int M>
__global__ void gate(Scratch s, Bank down, int rows, int i, float gate_cap, float up_cap) {
    const int g = blockIdx.z;
    if (g >= *s.total) return;
    const Group group = s.groups[g];
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= i) return;
    const size_t row = size_t(g) * M + blockIdx.y;
    if (group.first + int(blockIdx.y) >= min(s.counts[group.expert], rows)) {
        s.input[row * i + col] = __float2half_rn(0.f);
        return;
    }
    const half* values = s.values + row * (2*i);
    const float a = __half2float(values[col]);
    const float b = __half2float(values[col + i]);
    const float act = gate_cap * tanhf(a / gate_cap) / (1.f + expf(-a)) * up_cap * tanhf(b / up_cap);
    const half scale = reinterpret_cast<const half*>(down.suh)[size_t(group.expert) * i + col];
    s.input[row * i + col] = __hmul(__float2half_rn(act), scale);
}

template<int M>
__global__ void scatter(Scratch s, int rows, int h) {
    const int g = blockIdx.z;
    if (g >= *s.total) return;
    const Group group = s.groups[g];
    const int slot = group.first + blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h || slot >= min(s.counts[group.expert], rows)) return;
    const int pair = s.pairs[size_t(group.expert) * rows + slot];
    const size_t row = size_t(g) * M + blockIdx.y;
    s.down[size_t(pair) * h + col] = s.values[row * h + col];
}

__global__ void combine(Scratch s, const int* ids, const float* route, Bf* out, int h, int e, int top) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h) return;
    const int first = blockIdx.y * top;
    float mix = 0;
    for (int p = first; p < first + top; ++p) {
        if (ids[p] >= 0 && ids[p] < e)
            mix = fmaf(__half2float(s.down[size_t(p) * h + col]), route[p], mix);
    }
    out[size_t(blockIdx.y) * h + col] = __float2bfloat16_rn(mix);
}

template<int M>
void run(cudaStream_t stream, Bank gu, Bank dn, const Bf* x, Scratch s,
    int rows, int e, int h, int i, int top, float gc, float uc) {
    schedule<M><<<(e + 127) / 128, 128, 0, stream>>>(s, rows, e);
    gather<M><<<dim3(h / 128, M, s.capacity), 128, 0, stream>>>(s, gu, x, rows, h, top);
    rotate<M><<<dim3((M * h / 128 + 3) / 4, 1, s.capacity), 128, 0, stream>>>(s, h);
    project<M><<<dim3(2 * i / N, 1, s.capacity), 512, Shared, stream>>>(gu, s, rows, h, 2*i);
    gate<M><<<dim3(i / 128, M, s.capacity), 128, 0, stream>>>(s, dn, rows, i, gc, uc);
    rotate<M><<<dim3((M * i / 128 + 3) / 4, 1, s.capacity), 128, 0, stream>>>(s, i);
    project<M><<<dim3(h / N, 1, s.capacity), 512, Shared, stream>>>(dn, s, rows, i, h);
    scatter<M><<<dim3(h / 128, M, s.capacity), 128, 0, stream>>>(s, rows, h);
}
}

extern "C" size_t ampweave_stock_expert_workspace(int rows, int e, int h, int i, int top) {
    return valid(rows,e,h,i,top) ? layout(nullptr,rows,e,h,i,top).bytes : 0;
}

extern "C" int ampweave_stock_experts(cudaStream_t stream, const Bank* gu, const Bank* dn,
    const void* x, const int* ids, const float* route, void* out, void* workspace,
    size_t bytes, int rows, int e, int h, int i, int top, float gc, float uc) {
    if (!valid(rows,e,h,i,top) || !stream || !gu || !dn || !x || !ids || !route || !out || !workspace
        || !gu->packed || !gu->suh || !gu->svh || !dn->packed || !dn->suh || !dn->svh
        || !(gc > 0) || !(uc > 0)) return cudaErrorInvalidValue;
    auto s = layout(workspace, rows, e, h, i, top);
    if (bytes < s.bytes) return cudaErrorInvalidValue;
    auto error = cudaMemsetAsync(s.counts, 0, e * sizeof(int), stream);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(s.total, 0, sizeof(int), stream);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(s.locks, 0, size_t(s.capacity) * (max(h, 2*i) / 16) * sizeof(int), stream);
    if (error != cudaSuccess) return error;
    assign<<<(rows * top + 127) / 128, 128, 0, stream>>>(s, ids, rows, e, top);
    const auto* input = static_cast<const Bf*>(x);
    #define RUN(m) run<m>(stream, *gu, *dn, input, s, rows, e, h, i, top, gc, uc)
    switch (tile_rows(rows)) {
        case 1: RUN(1); break;
        case 2: RUN(2); break;
        case 4: RUN(4); break;
        case 16: RUN(16); break;
    }
    #undef RUN
    combine<<<dim3(h / 128, rows), 128, 0, stream>>>(s, ids, route, static_cast<Bf*>(out), h, e, top);
    return cudaGetLastError();
}
