// Included by exl3_moe.cu after the common routing and reduction kernels.
namespace {
struct Int8Experts {
    const uint2 *gate_up, *down;
    const float *gate_up_scales, *down_scales;
};

struct Int8Scratch {
    Scratch routes;
    uint32_t *input, *activated;
    float *input_scales, *activated_scales;
    size_t bytes;
};

Int8Scratch int8_layout(void* memory, Shape p) {
    auto routes = layout(memory, p);
    const size_t input_bytes = size_t(p.rows) * p.hidden;
    const size_t mid_bytes = size_t(routes.capacity) * routes.tile * p.intermediate;
    char* input = memory ? static_cast<char*>(memory) + routes.bytes : nullptr;
    auto* mid = reinterpret_cast<char*>(routes.gate);
    // The dense path only needs the legacy gate storage for INT8 data and scales.
    return {routes, reinterpret_cast<uint32_t*>(input), reinterpret_cast<uint32_t*>(mid),
            input ? reinterpret_cast<float*>(input + input_bytes) : nullptr,
            mid ? reinterpret_cast<float*>(mid + mid_bytes) : nullptr,
            routes.bytes + input_bytes + p.rows * sizeof(float)};
}

__device__ unsigned pack_i8x4(const half* src, float peak) {
    unsigned bits = 0;
    if (!(peak > 0.f && isfinite(peak))) return bits;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = __float2int_rn((__half2float(src[i]) * 127.f) / peak);
        bits |= unsigned(uint8_t(max(-127, min(127, q)))) << (8 * i);
    }
    return bits;
}

__device__ int expert_rows(Scratch s, Shape p, Group group) {
    return min(s.tile, min(s.counts[group.expert], p.rows) - group.first);
}

template<bool Grouped>
__global__ void int8_activations(Int8Scratch w, const half* x, Shape p) {
    const int row = blockIdx.x, t = threadIdx.x;
    const int width = Grouped ? p.intermediate : p.hidden;
    if constexpr (Grouped) {
        const auto s = w.routes;
        const int group = row / s.tile;
        if (group >= *s.total) return;
        const auto g = s.groups[group];
        if (g.expert < 0 || row % s.tile >= expert_rows(s, p, g)) return;
        x = s.rotated;
    }
    const half* src = x + size_t(row) * width;
    __shared__ float peaks[Threads / 32];
    float peak = 0.f;
    for (int i = t; i < width; i += Threads) {
        const float v = __half2float(src[i]);
        peak = fmaxf(peak, isfinite(v) ? fabsf(v) : CUDART_INF_F);
    }
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (!(t % 32)) peaks[t / 32] = peak;
    __syncthreads();
    for (int i = 0; i < Threads / 32; ++i) peak = fmaxf(peak, peaks[i]);
    auto* codes = (Grouped ? w.activated : w.input) + size_t(row) * (width / 4);
    auto* scales = Grouped ? w.activated_scales : w.input_scales;
    if (!t) scales[row] = peak / 127.f;
    for (int i = t; i < width / 4; i += Threads) codes[i] = pack_i8x4(src + 4 * i, peak);
}

__device__ void i8_accumulate(int (&a)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
}

template<bool Gate, int Tiles, bool Wide = false>
__global__ void int8_expert_project(Int8Scratch w, Int8Experts bank, Shape p) {
    const Scratch s = w.routes;
    const int group = blockIdx.y;
    if (group >= *s.total) return;
    const auto g = s.groups[group];
    if (g.expert < 0) return;
    const int lane = threadIdx.x % 32, pair = lane % 4, r = lane / 4;
    const int width = Gate ? p.hidden : p.intermediate;
    const int n = Gate ? p.intermediate : p.hidden;
    const int tile = (blockIdx.x * (Threads / 32) + threadIdx.x / 32) * Tiles;
    const int count = expert_rows(s, p, g);
    const size_t output = size_t(group) * s.tile;
    const auto row_input = [&](int local) -> size_t {
        if constexpr (Gate) {
            if (local < count) return s.pairs[size_t(g.expert) * p.rows + g.first + local] / p.top;
        }
        return output + local;
    };
    const size_t row0 = row_input(r), row1 = Wide ? row_input(r + 8) : 0;
    const auto* input = (Gate ? w.input : w.activated);
    const auto* xs = Gate ? w.input_scales : w.activated_scales;
    const size_t base = size_t(g.expert) * n * (Gate ? 2 : 1);
    const int chunks = width / 32;
    const auto* packed = (Gate ? bank.gate_up : bank.down) + base * (width / 8);
    const auto* scales = (Gate ? bank.gate_up_scales : bank.down_scales) + base;
    int first[Tiles][4] = {}, second[Tiles][4] = {};
    for (int k = 0; k < chunks; ++k) {
        const uint32_t* x = r < count ? input + row0 * (width / 4) + 8 * k : nullptr;
        const uint32_t* y = Wide && r + 8 < count ? input + row1 * (width / 4) + 8 * k : nullptr;
        const unsigned a0 = x ? x[pair] : 0, a2 = x ? x[pair + 4] : 0;
        const unsigned a1 = y ? y[pair] : 0, a3 = y ? y[pair + 4] : 0;
        #pragma unroll
        for (int j = 0; j < Tiles; ++j) {
            const size_t at = (size_t(tile + j) * chunks + k) * 32 + lane;
            i8_accumulate(first[j], a0, a1, a2, a3, packed[at]);
            if constexpr (Gate)
                i8_accumulate(second[j], a0, a1, a2, a3, packed[at + size_t(n) * (width / 8)]);
        }
    }
    #pragma unroll
    for (int half = 0; half < (Wide ? 2 : 1); ++half) {
        const int row = r + 8 * half;
        if (row >= count) continue;
        const float scale = xs[half ? row1 : row0];
        #pragma unroll
        for (int j = 0; j < Tiles; ++j) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int c = (tile + j) * 8 + pair * 2 + i;
                const size_t at = (output + row) * n + c;
                const float a = (float(first[j][2 * half + i]) * scale) * scales[c];
                if constexpr (Gate) {
                    const float b = (float(second[j][2 * half + i]) * scale) * scales[n + c];
                    s.rotated[at] = activation(__half2float(__float2half_rn(a)),
                                               __half2float(__float2half_rn(b)), p.limit);
                } else {
                    s.values[at] = a;
                }
            }
        }
    }
}
}

extern "C" size_t ampweave_int8_moe_workspace(const Shape* shape) {
    return shape && valid(*shape) ? int8_layout(nullptr, *shape).bytes : 0;
}

template<bool Wide>
static void run_int8_experts(cudaStream_t stream, const Int8Experts& bank, Shape p, Int8Scratch w,
        const half* x) {
    int8_activations<false><<<p.rows, Threads, 0, stream>>>(w, x, p);
    int8_expert_project<true, 1, Wide><<<dim3(p.intermediate / (8 * (Threads / 32)), w.routes.capacity),
                                         Threads, 0, stream>>>(w, bank, p);
    int8_activations<true><<<w.routes.capacity * w.routes.tile, Threads, 0, stream>>>(w, nullptr, p);
    int8_expert_project<false, 2, Wide><<<dim3(p.hidden / (16 * (Threads / 32)), w.routes.capacity),
                                          Threads, 0, stream>>>(w, bank, p);
}

extern "C" int ampweave_int8_moe(cudaStream_t stream, const Int8Experts* bank, const Shape* shape,
    const half* x, const int* ids, const float* route, const float* shared_gate, float* out,
    void* workspace, size_t bytes) {
    const size_t need = ampweave_int8_moe_workspace(shape);
    if (!stream || !bank || !bank->gate_up || !bank->down || !bank->gate_up_scales || !bank->down_scales
        || !x || !ids || !route || !out || !workspace || !need || bytes < need)
        return cudaErrorInvalidValue;
    const auto p = *shape;
    const auto w = int8_layout(workspace, p);
    auto rc = group_routes(stream, w.routes, ids, p);
    if (rc != cudaSuccess) return rc;
    // Each expert tile has sixteen row slots. For a wide batch, use both
    // eight-row halves of the MMA instead of replaying the weight tile.
    if (p.rows > 8) run_int8_experts<true>(stream, *bank, p, w, x);
    else run_int8_experts<false>(stream, *bank, p, w, x);
    combine<<<dim3(p.hidden / Threads, p.rows), Threads, 0, stream>>>(w.routes, ids, route, shared_gate, out, p);
    return cudaPeekAtLastError();
}
