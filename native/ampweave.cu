#include "ampweave.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

namespace {
using Bf = __nv_bfloat16;
namespace wmma = nvcuda::wmma;
constexpr int Tile = 32;
constexpr int GroupRows = 16;

struct Group { int expert, start; };

bool valid(int rows, int experts, int hidden, int intermediate, int top_k) {
    return rows >= 1 && rows <= 4096 && experts >= 1 && experts <= 512 &&
        hidden >= 64 && hidden <= 16384 && hidden % Tile == 0 &&
        intermediate >= Tile && intermediate <= 16384 && intermediate % Tile == 0 &&
        top_k >= 1 && top_k <= 16 && top_k <= experts;
}

size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

int group_limit(int pairs, int experts) {
    return min(pairs, experts + (pairs + GroupRows - 1) / GroupRows);
}

struct Scratch {
    int *counts, *assignment, *group_count;
    Group *groups;
    Bf *packed, *activated;
    float *down;
    int8_t *hi, *lo;
    float *scale;
    size_t end;
};

Scratch scratch(void *data, int rows, int experts, int hidden, int intermediate, int top_k) {
    size_t offset = 0;
    int pairs = rows * top_k;
    auto take = [&](size_t bytes) -> void * {
        auto *start = data ? static_cast<char *>(data) + offset : nullptr;
        offset += align256(bytes);
        return start;
    };
    Scratch s;
    s.counts = static_cast<int *>(take(experts * sizeof(int)));
    s.assignment = static_cast<int *>(take(size_t(experts) * rows * sizeof(int)));
    s.group_count = static_cast<int *>(take(sizeof(int)));
    s.groups = static_cast<Group *>(take(group_limit(pairs, experts) * sizeof(Group)));
    s.packed = static_cast<Bf *>(take(size_t(rows) * hidden * sizeof(Bf)));
    s.activated = static_cast<Bf *>(take(size_t(pairs) * intermediate * sizeof(Bf)));
    s.down = static_cast<float *>(take(size_t(pairs) * hidden * sizeof(float)));
    size_t quantized = max(size_t(rows) * hidden, size_t(pairs) * intermediate);
    s.hi = static_cast<int8_t *>(take(quantized));
    s.lo = static_cast<int8_t *>(take(quantized));
    s.scale = static_cast<float *>(take(pairs * sizeof(float)));
    s.end = offset;
    return s;
}

__global__ void assign(const int *ids, int *counts, int *pairs, int rows, int experts, int top_k) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= rows * top_k) return;
    int expert = ids[pair];
    if (expert < 0 || expert >= experts) return;
    // A top-k route contains each expert at most once per input row.
    int slot = atomicAdd(counts + expert, 1);
    if (slot < rows) pairs[size_t(expert) * rows + slot] = pair;
}

__global__ void schedule_groups(const int *counts, Group *groups, int *total, int rows, int experts, int capacity) {
    int expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= experts) return;
    int length = min(counts[expert], rows);
    if (!length) return;
    int n = (length + GroupRows - 1) / GroupRows;
    int first = atomicAdd(total, n);
    for (int i = 0; i < n && first + i < capacity; ++i)
        groups[first + i] = Group{expert, i * GroupRows};
}

__global__ void gather_columns(const Bf *x, const uint32_t *columns, Bf *output, int hidden) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < hidden) output[size_t(blockIdx.y) * hidden + col] = x[size_t(blockIdx.y) * hidden + columns[col]];
}

// Two signed digits keep the activation error below a single INT8 rounding
// step. The digits are ephemeral and share the same weight bytes.
__global__ void quantize_rows(const Bf *input, int8_t *hi, int8_t *lo, float *scales, int width, int stride) {
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float largest[256];
    float maximum = 0;
    for (int i = t; i < width; i += blockDim.x)
        maximum = fmaxf(maximum, fabsf(__bfloat162float(input[size_t(row) * stride + i])));
    largest[t] = maximum;
    __syncthreads();
    for (int distance = blockDim.x / 2; distance; distance >>= 1) {
        if (t < distance) largest[t] = fmaxf(largest[t], largest[t + distance]);
        __syncthreads();
    }
    float scale = largest[0] > 0 ? largest[0] / 127.0f : 1.0f;
    float inv = 1.0f / scale;
    if (t == 0) scales[row] = scale;
    for (int i = t; i < width; i += blockDim.x) {
        float n = __bfloat162float(input[size_t(row) * stride + i]) * inv;
        int a = min(127, max(-127, __float2int_rn(n)));
        int b = min(127, max(-127, __float2int_rn((n - float(a)) * 128.0f)));
        size_t offset = size_t(row) * width + i;
        hi[offset] = int8_t(a);
        lo[offset] = int8_t(b);
    }
}

__device__ __forceinline__ size_t at_tile(int n, int k, int width) {
    return ((size_t(n / Tile) * (width / Tile) + k / Tile) * Tile + n % Tile) * Tile + k % Tile;
}

__device__ __forceinline__ float activate(float gate, float up, float gc, float uc) {
    return gc * tanhf(gate / gc) * (1.0f / (1.0f + expf(-gate))) * uc * tanhf(up / uc);
}

template<bool Gate, bool One = false>
__global__ void direct(AmpWeaveWeights w, Scratch s, int rows, int h, int i, int top_k,
                       float gc, float uc, const int32_t *ids, int experts) {
    if (!One && int(blockIdx.y) >= *s.group_count) return;
    Group g = One ? Group{ids[blockIdx.y], 0} : s.groups[blockIdx.y];
    if (g.expert < 0 || g.expert >= experts) return;
    int m = One ? 1 : min(s.counts[g.expert], rows);
    int a = One ? int(blockIdx.y) : s.assignment[size_t(g.expert) * rows];
    int b = m == 2 ? s.assignment[size_t(g.expert) * rows + 1] : a;
    int n = blockIdx.x * Tile + threadIdx.x / 8;
    int lane = threadIdx.x % 8;
    int width = Gate ? h - Tile : i;
    int output = Gate ? i : h;
    auto *qa = (Gate ? w.gate_up : w.down) + size_t(g.expert) * output * width * (Gate ? 2 : 1);
    auto *qb = qa + size_t(output) * width;
    auto *sc = (Gate ? w.gate_up_scale : w.down_scale) + size_t(g.expert) * output * (Gate ? 2 : 1);
    const Bf *xa = Gate ? s.packed + size_t(a / top_k) * h : s.activated + size_t(a) * i;
    const Bf *xb = Gate ? s.packed + size_t(b / top_k) * h : s.activated + size_t(b) * i;
    float first_a = 0.0f, first_b = 0.0f, second_a = 0.0f, second_b = 0.0f;
    for (int k = 0; k < width; k += Tile) {
        int col = k + lane * 4;
        size_t off = at_tile(n, col, width);
        uint32_t pa = __ldg(reinterpret_cast<const uint32_t *>(qa + off));
        uint32_t pb = Gate ? __ldg(reinterpret_cast<const uint32_t *>(qb + off)) : 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __bfloat162float(xa[col + j]);
            float q = float(static_cast<int8_t>(pa >> (j * 8)));
            first_a = fmaf(q, x, first_a);
            if (Gate) second_a = fmaf(float(static_cast<int8_t>(pb >> (j * 8))), x, second_a);
            if (m == 2) {
                float y = __bfloat162float(xb[col + j]);
                first_b = fmaf(q, y, first_b);
                if (Gate) second_b = fmaf(float(static_cast<int8_t>(pb >> (j * 8))), y, second_b);
            }
        }
    }
    first_a *= sc[n];
    first_b *= sc[n];
    if (Gate) {
        second_a *= sc[n + output];
        second_b *= sc[n + output];
        auto *keep = static_cast<const Bf *>(w.kept_bf16) + (size_t(g.expert) * 2 * output + n) * Tile;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = lane * 4 + j;
            float x = __bfloat162float(xa[width + k]);
            float ka = __bfloat162float(keep[k]);
            float kb = __bfloat162float(keep[size_t(output) * Tile + k]);
            first_a = fmaf(x, ka, first_a);
            second_a = fmaf(x, kb, second_a);
            if (m == 2) {
                float y = __bfloat162float(xb[width + k]);
                first_b = fmaf(y, ka, first_b);
                second_b = fmaf(y, kb, second_b);
            }
        }
    }
    #pragma unroll
    for (int step = 4; step; step /= 2) {
        first_a += __shfl_xor_sync(0xffffffff, first_a, step, 8);
        if (Gate) second_a += __shfl_xor_sync(0xffffffff, second_a, step, 8);
        if (m == 2) {
            first_b += __shfl_xor_sync(0xffffffff, first_b, step, 8);
            if (Gate) second_b += __shfl_xor_sync(0xffffffff, second_b, step, 8);
        }
    }
    if (lane != 0) return;
    if constexpr (Gate) {
        s.activated[size_t(a) * i + n] = __float2bfloat16_rn(activate(first_a, second_a, gc, uc));
        if (m == 2) s.activated[size_t(b) * i + n] = __float2bfloat16_rn(activate(first_b, second_b, gc, uc));
    } else {
        s.down[size_t(a) * h + n] = first_a;
        if (m == 2) s.down[size_t(b) * h + n] = first_b;
    }
}

template<bool Gate, bool One = false>
__global__ void tensor_core(AmpWeaveWeights w, Scratch s, int rows, int h, int i, int top_k,
                            float gc, float uc, const int32_t *ids, int experts) {
    if (!One && int(blockIdx.y) >= *s.group_count) return;
    Group g = One ? Group{ids[blockIdx.y], 0} : s.groups[blockIdx.y];
    if (One && (g.expert < 0 || g.expert >= experts)) return;
    int m = One ? 1 : min(min(s.counts[g.expert], rows) - g.start, GroupRows);
    int t = threadIdx.x;
    int warp = t / 32;
    int width = Gate ? h - Tile : i;
    int input = Gate ? h : i;
    int output = Gate ? i : h;
    int n0 = blockIdx.x * Tile;
    auto *qa = (Gate ? w.gate_up : w.down) + size_t(g.expert) * output * width * (Gate ? 2 : 1);
    auto *qb = qa + size_t(output) * width;
    auto *sc = (Gate ? w.gate_up_scale : w.down_scale) + size_t(g.expert) * output * (Gate ? 2 : 1);
    auto *kept = static_cast<const Bf *>(w.kept_bf16) + size_t(g.expert) * 2 * output * Tile;
    auto *pairs = s.assignment + size_t(g.expert) * rows + g.start;
    __shared__ __align__(32) Bf shared_x[GroupRows * Tile];
    __shared__ __align__(32) Bf shared_w[Tile * Tile];
    __shared__ __align__(32) Bf shared_up[Gate ? Tile * Tile : 1];
    __shared__ __align__(32) float quantized[GroupRows * Tile];
    __shared__ __align__(32) float quantized_up[Gate ? GroupRows * Tile : 1];
    __shared__ __align__(32) float protected_gate[Gate ? GroupRows * Tile : 1];
    __shared__ __align__(32) float protected_up[Gate ? GroupRows * Tile : 1];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> a, b, ka, kb;
    wmma::fill_fragment(a, 0.0f);
    if constexpr (Gate) {
        wmma::fill_fragment(b, 0.0f);
        wmma::fill_fragment(ka, 0.0f);
        wmma::fill_fragment(kb, 0.0f);
    }
    for (int k = 0; k < input; k += Tile) {
        bool protect = Gate && k >= width;
        for (int idx = t; idx < GroupRows * Tile; idx += blockDim.x) {
            int row = idx / Tile;
            int pair = row < m ? (One ? int(blockIdx.y) : pairs[row]) : 0;
            auto *x = Gate ? s.packed + size_t(pair / top_k) * h : s.activated + size_t(pair) * i;
            shared_x[idx] = row < m ? x[k + idx % Tile] : __float2bfloat16_rn(0.0f);
        }
        size_t base = at_tile(n0, protect ? 0 : k, width);
        for (int idx = t * 4; idx < Tile * Tile; idx += blockDim.x * 4) {
            if (protect) {
                size_t p = size_t(n0) * Tile + idx;
                *reinterpret_cast<uint2 *>(shared_w + idx) = *reinterpret_cast<const uint2 *>(kept + p);
                if constexpr (Gate)
                    *reinterpret_cast<uint2 *>(shared_up + idx) =
                        *reinterpret_cast<const uint2 *>(kept + size_t(output) * Tile + p);
            } else {
                uint32_t word = __ldg(reinterpret_cast<const uint32_t *>(qa + base + idx));
                uint32_t up = Gate ? __ldg(reinterpret_cast<const uint32_t *>(qb + base + idx)) : 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    shared_w[idx + j] = __float2bfloat16_rn(float(static_cast<int8_t>(word >> (j * 8))));
                    if constexpr (Gate)
                        shared_up[idx + j] = __float2bfloat16_rn(float(static_cast<int8_t>(up >> (j * 8))));
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int half = 0; half < Tile; half += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, Bf, wmma::row_major> xmat;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, Bf, wmma::col_major> wmat;
            wmma::load_matrix_sync(xmat, shared_x + half, Tile);
            wmma::load_matrix_sync(wmat, shared_w + warp * 16 * Tile + half, Tile);
            if (protect) wmma::mma_sync(ka, xmat, wmat, ka);
            else wmma::mma_sync(a, xmat, wmat, a);
            if constexpr (Gate) {
                wmma::load_matrix_sync(wmat, shared_up + warp * 16 * Tile + half, Tile);
                if (protect) wmma::mma_sync(kb, xmat, wmat, kb);
                else wmma::mma_sync(b, xmat, wmat, b);
            }
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(quantized + warp * 16, a, Tile, wmma::mem_row_major);
    if constexpr (Gate) {
        wmma::store_matrix_sync(quantized_up + warp * 16, b, Tile, wmma::mem_row_major);
        wmma::store_matrix_sync(protected_gate + warp * 16, ka, Tile, wmma::mem_row_major);
        wmma::store_matrix_sync(protected_up + warp * 16, kb, Tile, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = t; idx < m * Tile; idx += blockDim.x) {
        int n = n0 + idx % Tile;
        int pair = One ? int(blockIdx.y) : pairs[idx / Tile];
        float v = quantized[idx] * sc[n];
        if constexpr (Gate) {
            float up = fmaf(quantized_up[idx], sc[n + output], protected_up[idx]);
            s.activated[size_t(pair) * i + n] = __float2bfloat16_rn(activate(v + protected_gate[idx], up, gc, uc));
        } else {
            s.down[size_t(pair) * h + n] = v;
        }
    }
}

template<bool Gate>
__global__ void integer_core(AmpWeaveWeights w, Scratch s, int rows, int h, int i, int top_k,
                             float gc, float uc) {
    if (int(blockIdx.y) >= *s.group_count) return;
    Group g = s.groups[blockIdx.y];
    int m = min(min(s.counts[g.expert], rows) - g.start, GroupRows);
    int t = threadIdx.x;
    int warp = t / 32;
    int width = Gate ? h - Tile : i;
    int output = Gate ? i : h;
    int n0 = blockIdx.x * Tile;
    auto *qa = (Gate ? w.gate_up : w.down) + size_t(g.expert) * output * width * (Gate ? 2 : 1);
    auto *qb = qa + size_t(output) * width;
    auto *sc = (Gate ? w.gate_up_scale : w.down_scale) + size_t(g.expert) * output * (Gate ? 2 : 1);
    auto *pairs = s.assignment + size_t(g.expert) * rows + g.start;
    __shared__ int input_rows[GroupRows];
    __shared__ __align__(32) int8_t shared_hi[GroupRows * Tile];
    __shared__ __align__(32) int8_t shared_lo[GroupRows * Tile];
    __shared__ __align__(32) int8_t shared_w[Tile * Tile];
    __shared__ __align__(32) int8_t shared_up[Gate ? Tile * Tile : 1];
    __shared__ __align__(32) int hi[GroupRows * Tile], lo[GroupRows * Tile];
    __shared__ __align__(32) int hi_up[Gate ? GroupRows * Tile : 1], lo_up[Gate ? GroupRows * Tile : 1];
    __shared__ __align__(32) float kept_gate[Gate ? GroupRows * Tile : 1], kept_up[Gate ? GroupRows * Tile : 1];
    using IntAcc = wmma::fragment<wmma::accumulator, 16, 16, 16, int>;
    IntAcc g_hi, g_lo, u_hi, u_lo;
    wmma::fill_fragment(g_hi, 0);
    wmma::fill_fragment(g_lo, 0);
    if constexpr (Gate) { wmma::fill_fragment(u_hi, 0); wmma::fill_fragment(u_lo, 0); }

    if (t < GroupRows) input_rows[t] = t < m ? (Gate ? pairs[t] / top_k : pairs[t]) : 0;
    __syncthreads();
    for (int k = 0; k < width; k += Tile) {
        for (int idx = t * 4; idx < GroupRows * Tile; idx += blockDim.x * 4) {
            int row = idx / Tile;
            int dst = (idx % Tile / 16) * GroupRows * 16 + row * 16 + idx % 16;
            size_t off = size_t(input_rows[row]) * width + k + idx % Tile;
            *reinterpret_cast<uint32_t *>(shared_hi + dst) =
                row < m ? __ldg(reinterpret_cast<const uint32_t *>(s.hi + off)) : 0;
            *reinterpret_cast<uint32_t *>(shared_lo + dst) =
                row < m ? __ldg(reinterpret_cast<const uint32_t *>(s.lo + off)) : 0;
        }
        size_t base = at_tile(n0, k, width);
        for (int idx = t * 4; idx < Tile * Tile; idx += blockDim.x * 4) {
            int dst = (idx % Tile / 16) * Tile * 16 + idx / Tile * 16 + idx % 16;
            *reinterpret_cast<uint32_t *>(shared_w + dst) =
                __ldg(reinterpret_cast<const uint32_t *>(qa + base + idx));
            if constexpr (Gate)
                *reinterpret_cast<uint32_t *>(shared_up + dst) =
                    __ldg(reinterpret_cast<const uint32_t *>(qb + base + idx));
        }
        __syncthreads();
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> xh, xl;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::col_major> b;
            wmma::load_matrix_sync(xh, shared_hi + half * GroupRows * 16, 16);
            wmma::load_matrix_sync(xl, shared_lo + half * GroupRows * 16, 16);
            wmma::load_matrix_sync(b, shared_w + (half * Tile + warp * 16) * 16, 16);
            wmma::mma_sync(g_hi, xh, b, g_hi);
            wmma::mma_sync(g_lo, xl, b, g_lo);
            if constexpr (Gate) {
                wmma::load_matrix_sync(b, shared_up + (half * Tile + warp * 16) * 16, 16);
                wmma::mma_sync(u_hi, xh, b, u_hi);
                wmma::mma_sync(u_lo, xl, b, u_lo);
            }
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(hi + warp * 16, g_hi, Tile, wmma::mem_row_major);
    wmma::store_matrix_sync(lo + warp * 16, g_lo, Tile, wmma::mem_row_major);
    if constexpr (Gate) {
        wmma::store_matrix_sync(hi_up + warp * 16, u_hi, Tile, wmma::mem_row_major);
        wmma::store_matrix_sync(lo_up + warp * 16, u_lo, Tile, wmma::mem_row_major);
        auto *kept = static_cast<const Bf *>(w.kept_bf16) + (size_t(g.expert) * 2 * output + n0) * Tile;
        __shared__ __align__(32) Bf x_keep[GroupRows * Tile];
        __shared__ __align__(32) Bf g_keep[Tile * Tile], u_keep[Tile * Tile];
        for (int idx = t; idx < GroupRows * Tile; idx += blockDim.x) {
            int r = idx / Tile;
            x_keep[idx] = r < m ? s.packed[size_t(input_rows[r]) * h + width + idx % Tile] : __float2bfloat16_rn(0.0f);
        }
        for (int idx = t * 4; idx < Tile * Tile; idx += blockDim.x * 4) {
            *reinterpret_cast<uint2 *>(g_keep + idx) = *reinterpret_cast<const uint2 *>(kept + idx);
            *reinterpret_cast<uint2 *>(u_keep + idx) = *reinterpret_cast<const uint2 *>(kept + size_t(output) * Tile + idx);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> gacc, uacc;
        wmma::fill_fragment(gacc, 0.0f);
        wmma::fill_fragment(uacc, 0.0f);
        #pragma unroll
        for (int half = 0; half < Tile; half += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, Bf, wmma::row_major> x;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, Bf, wmma::col_major> b;
            wmma::load_matrix_sync(x, x_keep + half, Tile);
            wmma::load_matrix_sync(b, g_keep + warp * 16 * Tile + half, Tile);
            wmma::mma_sync(gacc, x, b, gacc);
            wmma::load_matrix_sync(b, u_keep + warp * 16 * Tile + half, Tile);
            wmma::mma_sync(uacc, x, b, uacc);
        }
        wmma::store_matrix_sync(kept_gate + warp * 16, gacc, Tile, wmma::mem_row_major);
        wmma::store_matrix_sync(kept_up + warp * 16, uacc, Tile, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = t; idx < m * Tile; idx += blockDim.x) {
        int n = n0 + idx % Tile;
        int pair = pairs[idx / Tile];
        float xs = s.scale[input_rows[idx / Tile]];
        float gate = (float(hi[idx]) + float(lo[idx]) * (1.f / 128.f)) * xs * sc[n];
        if constexpr (Gate) {
            float up = (float(hi_up[idx]) + float(lo_up[idx]) * (1.f / 128.f)) * xs * sc[n + output];
            s.activated[size_t(pair) * i + n] =
                __float2bfloat16_rn(activate(gate + kept_gate[idx], up + kept_up[idx], gc, uc));
        } else {
            s.down[size_t(pair) * h + n] = gate;
        }
    }
}

__global__ void reduce(const float *down, const float *route, const int *ids,
                       Bf *output, int hidden, int top_k, int experts) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    int base = blockIdx.y * top_k;
    float value = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int pair = base + k;
        if (ids[pair] >= 0 && ids[pair] < experts)
            value = fmaf(down[size_t(pair) * hidden + col], route[pair], value);
    }
    output[size_t(blockIdx.y) * hidden + col] = __float2bfloat16_rn(value);
}
}

extern "C" size_t ampweave_expert_workspace(int rows, int experts, int hidden, int intermediate, int top_k) {
    if (!valid(rows, experts, hidden, intermediate, top_k)) return 0;
    return scratch(nullptr, rows, experts, hidden, intermediate, top_k).end;
}

extern "C" int ampweave_experts(void *raw_stream, const AmpWeaveWeights *weights,
    const void *input, const int32_t *ids, const float *route, void *output, void *workspace,
    size_t bytes, int rows, int experts, int h, int i, int top_k, float gc, float uc, int path) {
    if (!valid(rows, experts, h, i, top_k) || !weights || !input || !ids || !route || !output || !workspace ||
        !(gc > 0) || !(uc > 0) || path < 0 || path > 3 || (path == 1 && rows > 2))
        return cudaErrorInvalidValue;
    auto s = scratch(workspace, rows, experts, h, i, top_k);
    if (s.end > bytes) return cudaErrorInvalidValue;
    auto stream = static_cast<cudaStream_t>(raw_stream);
    bool single = rows == 1 && (path == 0 || path == 1);
    bool single_tensor = rows == 1 && path == 2;
    int pairs = rows * top_k;
    int groups = group_limit(pairs, experts);
    if (!single && !single_tensor) {
        auto ret = cudaMemsetAsync(s.counts, 0, experts * sizeof(int), stream);
        if (ret != cudaSuccess) return ret;
        ret = cudaMemsetAsync(s.group_count, 0, sizeof(int), stream);
        if (ret != cudaSuccess) return ret;
        assign<<<(pairs + 127) / 128, 128, 0, stream>>>(ids, s.counts, s.assignment, rows, experts, top_k);
        schedule_groups<<<(experts + 127) / 128, 128, 0, stream>>>(s.counts, s.groups, s.group_count, rows, experts, groups);
    }
    gather_columns<<<dim3((h + 127) / 128, rows), 128, 0, stream>>>(static_cast<const Bf *>(input), weights->columns, s.packed, h);
    if (single) {
        direct<true,true><<<dim3(i / Tile, top_k), 256, 0, stream>>>(*weights,s,rows,h,i,top_k,gc,uc,ids,experts);
        direct<false,true><<<dim3(h / Tile, top_k), 256, 0, stream>>>(*weights,s,rows,h,i,top_k,gc,uc,ids,experts);
    } else if (single_tensor) {
        tensor_core<true,true><<<dim3(i / Tile, top_k), 64, 0, stream>>>(*weights,s,rows,h,i,top_k,gc,uc,ids,experts);
        tensor_core<false,true><<<dim3(h / Tile, top_k), 64, 0, stream>>>(*weights,s,rows,h,i,top_k,gc,uc,ids,experts);
    } else if (path == 1 || (path == 0 && rows <= 2)) {
        direct<true><<<dim3(i / Tile, groups), 256, 0, stream>>>(*weights,s,rows,h,i,top_k,gc,uc,ids,experts);
        direct<false><<<dim3(h / Tile, groups), 256, 0, stream>>>(*weights,s,rows,h,i,top_k,gc,uc,ids,experts);
    } else if (path == 3) {
        quantize_rows<<<rows, 256, 0, stream>>>(s.packed, s.hi, s.lo, s.scale, h - Tile, h);
        integer_core<true><<<dim3(i / Tile, groups), 64, 0, stream>>>(*weights, s, rows, h, i, top_k, gc, uc);
        quantize_rows<<<pairs, 256, 0, stream>>>(s.activated, s.hi, s.lo, s.scale, i, i);
        integer_core<false><<<dim3(h / Tile, groups), 64, 0, stream>>>(*weights, s, rows, h, i, top_k, gc, uc);
    } else {
        tensor_core<true><<<dim3(i / Tile, groups), 64, 0, stream>>>(*weights,s,rows,h,i,top_k,gc,uc,ids,experts);
        tensor_core<false><<<dim3(h / Tile, groups), 64, 0, stream>>>(*weights,s,rows,h,i,top_k,gc,uc,ids,experts);
    }
    reduce<<<dim3((h + 127) / 128, rows), 128, 0, stream>>>(s.down, route, ids, static_cast<Bf *>(output), h, top_k, experts);
    return cudaGetLastError();
}
