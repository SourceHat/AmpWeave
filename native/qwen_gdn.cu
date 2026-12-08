#include "qwen_gdn.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace {

constexpr int ShortRows = 5;

__device__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ float warp_sum(float v) {
    for (int distance = 16; distance > 0; distance /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, distance);
    }
    return v;
}

__device__ float block_sum(float x, float* scratch) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    return scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

template<bool Channelwise>
using HistoryWord = std::conditional_t<Channelwise, half, __nv_bfloat16>;

template<bool Channelwise>
__device__ float history_float(HistoryWord<Channelwise> x) {
    if constexpr (Channelwise) return __half2float(x);
    else return __bfloat162float(x);
}

template<bool Channelwise>
__device__ HistoryWord<Channelwise> history_word(float x) {
    if constexpr (Channelwise) return __float2half(x);
    else return __float2bfloat16(x);
}

template<bool Record, bool Channelwise, bool Capture = false, bool FuseQk = false>
__device__ __forceinline__ void convolve_one(
        const AmpWeaveGdn& g, int width, AmpWeaveGdnSavedRows saved = {}) {
    const int col = blockIdx.x * 128 + threadIdx.x;
    if (col >= width) return;
    auto state = reinterpret_cast<HistoryWord<Channelwise>*>(g.conv_state);
    auto input = reinterpret_cast<const half*>(g.input);
    auto out = reinterpret_cast<__nv_bfloat16*>(g.convolved);
    const int taps = FuseQk ? 4 : g.conv_taps;
    const bool qk = FuseQk && blockIdx.x < 2 * g.key_heads;
    __shared__ float norms[FuseQk ? ShortRows * 4 : 1];
    float cooked[FuseQk ? ShortRows : 1];
    float history[7] = {};
    float coeff[8] = {};
    for (int i = 0; i < taps; ++i) {
        const int j = col * taps + i;
        if constexpr (Channelwise) coeff[i] = static_cast<const float*>(g.conv_weight)[j];
        else coeff[i] = __bfloat162float(static_cast<const __nv_bfloat16*>(g.conv_weight)[j]);
        if (i < taps - 1)
            history[i] = history_float<Channelwise>(state[i * width + col]);
    }
    auto row_step = [&](int row) {
        const size_t i = size_t(row) * width + col;
        const half raw = input[i];
        if constexpr (Capture) {
            // Checkpoint row zero is already committed; the final row never needs replay.
            if (saved.input && row > 0 && row + 1 < g.rows) {
                saved.input[i - width] = __half_as_ushort(raw);
                if (col < g.value_heads) {
                    const int j = row * g.value_heads + col;
                    saved.a[j - g.value_heads] = g.a[j];
                    saved.b[j - g.value_heads] = g.b[j];
                }
            }
        }
        const float x = history_float<Channelwise>(history_word<Channelwise>(__half2float(raw)));
        float sum = 0.0f;
        for (int j = 0; j < taps - 1; ++j)
            sum = fmaf(history[j], coeff[j], sum);
        sum = fmaf(x, coeff[taps - 1], sum);
        const auto word = __float2bfloat16(silu(sum));
        if (qk) {
            // The separate normalization reads the rounded convolution value.
            const float v = __bfloat162float(word);
            cooked[row] = v;
            const float dot = warp_sum(v * v);
            if (threadIdx.x % 32 == 0) norms[4 * row + threadIdx.x / 32] = dot;
        } else {
            out[i] = word;
        }
        for (int j = 0; j < taps - 2; ++j) history[j] = history[j + 1];
        history[taps - 2] = x;
        if constexpr (Record) {
            if (row < g.checkpoint_rows) {
                auto checkpoint = reinterpret_cast<HistoryWord<Channelwise>*>(g.conv_checkpoints)
                    + size_t(row) * (taps - 1) * width + col;
                for (int j = 0; j < taps - 1; ++j)
                    checkpoint[j * width] = history_word<Channelwise>(history[j]);
            }
        }
    };
    if constexpr (FuseQk) {
        #pragma unroll
        for (int row = 0; row < ShortRows; ++row)
            if (row < g.rows) row_step(row);
        if (qk) {
            __syncthreads();
            const float scale = blockIdx.x < g.key_heads ? rsqrtf(float(g.key_dim)) : 1.0f;
            #pragma unroll
            for (int row = 0; row < ShortRows; ++row) if (row < g.rows) {
                const auto* r = norms + 4 * row;
                const float norm = rsqrtf(r[0] + r[1] + r[2] + r[3] + 1e-6f);
                g.normalized_qk[size_t(row) * 2 * g.key_heads * g.key_dim + col] =
                    cooked[row] * norm * scale;
            }
        }
    } else {
        for (int row = 0; row < g.rows; ++row) row_step(row);
    }
    for (int i = 0; i < taps - 1; ++i)
        state[i * width + col] = history_word<Channelwise>(history[i]);
}

template<bool Record, bool Channelwise>
__global__ void convolve(AmpWeaveGdn g, int width) {
    convolve_one<Record, Channelwise>(g, width);
}

__global__ void convolve_capture(AmpWeaveGdn g, int width, AmpWeaveGdnSavedRows saved) {
    convolve_one<true, false, true>(g, width, saved);
}

__device__ void prepare_short_gates(const AmpWeaveGdn& g) {
    const int head = threadIdx.x;
    if (blockIdx.x != 0 || head >= g.value_heads) return;
    // The fused scan no longer needs the leading Q/K words of the convolution buffer.
    static_assert(ShortRows * 32 * sizeof(float2) <= 2 * 16 * 128 * sizeof(uint16_t));
    auto* gates = reinterpret_cast<float2*>(g.convolved);
    const float rate = expf(g.a_log[head]);
    for (int row = 0; row < g.rows; ++row) {
        const int i = row * g.value_heads + head;
        const float a = g.a[i] + g.dt_bias[head];
        const float decay = expf(-rate * (a > 20.f ? a : log1pf(expf(a))));
        const float beta = __bfloat162float(__float2bfloat16(1.f / (1.f + expf(-g.b[i]))));
        gates[i] = make_float2(decay, beta);
    }
}

__global__ void convolve_short_qk(AmpWeaveGdn g, int width, AmpWeaveGdnSavedRows saved) {
    convolve_one<true, false, true, true>(g, width, saved);
    prepare_short_gates(g);
}

// Each of the eight warps handles distinct rows for the same channel tile.
// The initial history is shared so the final state can be written in place.
__global__ void prefill_conv4(AmpWeaveGdn g, int width) {
    constexpr int Columns = 32, Rows = 8, Taps = 4, History = Taps - 1;
    const int col = blockIdx.x * Columns + threadIdx.x;
    const int row_lane = threadIdx.y;
    const unsigned lane = threadIdx.x;
    auto* state = reinterpret_cast<__nv_bfloat16*>(g.conv_state);
    const auto* weight = static_cast<const __nv_bfloat16*>(g.conv_weight);
    const auto* input = reinterpret_cast<const half*>(g.input);
    auto* out = reinterpret_cast<__nv_bfloat16*>(g.convolved);
    __shared__ float past[History][Columns], coeff[Taps][Columns];
    if (col < width && row_lane < Taps) {
        coeff[row_lane][lane] = __bfloat162float(weight[col * Taps + row_lane]);
        if (row_lane < History) {
            past[row_lane][lane] = __bfloat162float(state[row_lane * width + col]);
        }
    }
    __syncthreads();
    if (col >= width) return;
    for (int row = row_lane; row < g.rows; row += Rows) {
        float sum = 0.f;
        #pragma unroll
        for (int t = 0; t < Taps; ++t) {
            const int source = row + t - History;
            const float x = source < 0 ? past[source + History][lane] :
                __bfloat162float(__float2bfloat16(__half2float(input[size_t(source) * width + col])));
            sum = fmaf(x, coeff[t][lane], sum);
        }
        out[size_t(row) * width + col] = __float2bfloat16(silu(sum));
    }
    if (row_lane < History) {
        const size_t last = g.rows - History + row_lane;
        state[row_lane * width + col] = __float2bfloat16(__half2float(input[last * width + col]));
    }
}

__device__ void prepare_prompt_gate(const AmpWeaveGdn& g, float2* prepared, int row, int head) {
    const size_t gate = size_t(row) * g.value_heads + head;
    const float a = g.a[gate] + g.dt_bias[head], rate = expf(g.a_log[head]);
    const float decay = expf(-rate * (a > 20.f ? a : log1pf(expf(a))));
    const float beta = __bfloat162float(__float2bfloat16(1.f / (1.f + expf(-g.b[gate]))));
    prepared[gate] = make_float2(decay, beta);
}

template<int Rows, int Columns, bool Qk>
__global__ void prefill_conv4_tiled(AmpWeaveGdn g, int width, int first_column, float2* prepared) {
    constexpr int Taps = 4, History = Taps - 1, Threads = 256;
    const int first = blockIdx.y * Rows, column = first_column + blockIdx.x * Columns;
    const auto* input = reinterpret_cast<const half*>(g.input);
    auto* state = reinterpret_cast<__nv_bfloat16*>(g.conv_state);
    const auto* weight = static_cast<const __nv_bfloat16*>(g.conv_weight);
    auto* out = reinterpret_cast<__nv_bfloat16*>(g.convolved);
    __shared__ float samples[Rows + History][Columns], coeff[Taps][Columns];
    for (int i = threadIdx.x; i < (Rows + History) * Columns; i += Threads) {
        const int col = column + i % Columns, row = first + i / Columns - History;
        float value = 0.f;
        if (row < 0) {
            value = __bfloat162float(state[size_t(row + History) * width + col]);
        } else if (row < g.rows) {
            value = __bfloat162float(__float2bfloat16(__half2float(input[size_t(row) * width + col])));
        }
        samples[i / Columns][i % Columns] = value;
    }
    for (int i = threadIdx.x; i < Columns * Taps; i += Threads)
        coeff[i / Columns][i % Columns] = __bfloat162float(weight[(column + i % Columns) * Taps + i / Columns]);
    __syncthreads();
    auto convolve = [&](int r, int c) {
        float sum = 0.f;
        #pragma unroll
        for (int tap = 0; tap < Taps; ++tap)
            sum = fmaf(samples[r + tap][c], coeff[tap][c], sum);
        const auto word = __float2bfloat16(silu(sum));
        out[size_t(first + r) * width + column + c] = word;
        return word;
    };
    if constexpr (Qk) {
        static_assert(Columns == 128);
        const int lane = threadIdx.x % 32, head = blockIdx.x;
        const float scale = head < g.key_heads ? rsqrtf(float(g.key_dim)) : 1.f;
        for (int r = threadIdx.x / 32; r < Rows && first + r < g.rows; r += Threads / 32) {
            float x[4], sums[4];
            // Each warp owns one row. Keep the four original warp reductions.
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                x[w] = __bfloat162float(convolve(r, 32 * w + lane));
                sums[w] = warp_sum(x[w] * x[w]);
            }
            const float norm = rsqrtf(sums[0] + sums[1] + sums[2] + sums[3] + 1e-6f);
            auto* dst = g.normalized_qk + (size_t(first + r) * 2 * g.key_heads + head) * Columns;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int c = 32 * w + lane;
                dst[(c % 4) * 32 + c / 4] = x[w] * norm * scale;
            }
            if (lane == 0) prepare_prompt_gate(g, prepared, first + r, head);
        }
    } else {
        for (int i = threadIdx.x; i < Rows * Columns; i += Threads) {
            if (first + i / Columns >= g.rows) break;
            convolve(i / Columns, i % Columns);
        }
    }
    // The first tile is the only reader of the saved history. By this point
    // the block has copied it to shared memory.
    if (blockIdx.y == 0) {
        for (int i = threadIdx.x; i < History * Columns; i += Threads) {
            const int row = i / Columns, col = column + i % Columns;
            const half x = input[size_t(g.rows - History + row) * width + col];
            state[size_t(row) * width + col] = __float2bfloat16(__half2float(x));
        }
    }
}

template<int Rows, int Columns, bool Qk = false>
void launch_conv4_tiles(cudaStream_t stream, const AmpWeaveGdn& g, int width,
        int first_column = 0, int columns = 0, float2* prepared = nullptr) {
    const dim3 grid((columns ? columns : width) / Columns, (g.rows + Rows - 1) / Rows);
    prefill_conv4_tiled<Rows, Columns, Qk><<<grid, 256, 0, stream>>>(g, width, first_column, prepared);
}

__global__ void kda_decay(float* f, const float* log_rate, const float* bias,
        size_t count, int width, int dim, float lower_bound) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int channel = i % width;
    const float a = f[i] + bias[channel], rate = expf(log_rate[channel / dim]);
    const float log_decay = lower_bound < 0.f
        ? lower_bound / (1.f + expf(-rate * a))
        : -rate * (a > 20.f ? a : log1pf(expf(a)));
    f[i] = expf(log_decay);
}

template<bool LaneMajor = false>
__device__ __forceinline__ void normalize_qk_one(const AmpWeaveGdn& g, int conv_width) {
    const int qk_head = blockIdx.x;
    const int row = blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = size_t(row) * conv_width + qk_head * g.key_dim;
    const auto convolved = reinterpret_cast<const __nv_bfloat16*>(g.convolved);
    const float x = d < g.key_dim ? __bfloat162float(convolved[base + d]) : 0.0f;
    __shared__ float scratch[4];
    const float norm = rsqrtf(block_sum(x * x, scratch) + 1e-6f);
    const float scale = qk_head < g.key_heads ? rsqrtf(float(g.key_dim)) : 1.0f;
    // A paired scan lane traverses every fourth key dimension.
    const int column = LaneMajor ? (d % 4) * 32 + d / 4 : d;
    if (d < g.key_dim)
        g.normalized_qk[(size_t(row) * 2 * g.key_heads + qk_head) * g.key_dim + column] =
            x * norm * scale;
}

__global__ void normalize_qk(AmpWeaveGdn g, int conv_width) {
    normalize_qk_one(g, conv_width);
}

// Decay and beta depend on row and head, not the value dimension.
template<bool LaneMajor>
__global__ void normalize_prompt(AmpWeaveGdn g, int conv_width, float2* prepared) {
    normalize_qk_one<LaneMajor>(g, conv_width);
    if (threadIdx.x != 0) return;
    const int row = blockIdx.y;
    for (int head = blockIdx.x; head < g.value_heads; head += gridDim.x)
        prepare_prompt_gate(g, prepared, row, head);
}

// Four groups of eight lanes in each warp reduce the key dimension while
// reading adjacent values from the FP32 state. Keep that state in registers
// across the consecutive rows of one request.
template<int K, bool Record, bool Channelwise, bool Prepared = false>
__device__ __forceinline__ void scan_one(const AmpWeaveGdn& g, int conv_width,
        const float2* prepared = nullptr) {
    const int head = blockIdx.y;
    const int group = g.tiled_heads ? head % g.key_heads : head / (g.value_heads / g.key_heads);
    const int v = blockIdx.x * 32 + (threadIdx.x / 32) * 8 + threadIdx.x % 8;
    const int lane = (threadIdx.x % 32) / 8;
    auto* states = g.delta_state + size_t(head) * K * g.value_dim + v;
    auto x = reinterpret_cast<const __nv_bfloat16*>(g.convolved);
    auto out = reinterpret_cast<__nv_bfloat16*>(g.reduced);
    float state[K / 4];
    #pragma unroll
    for (int i = 0; i < K / 4; ++i) state[i] = states[(i * 4 + lane) * g.value_dim];
    const float rate = Channelwise || Prepared ? 0.f : expf(g.a_log[head]);
    for (int row = 0; row < g.rows; ++row) {
        const size_t gate = size_t(row) * g.value_heads + head;
        float decay = 0.f, beta;
        if constexpr (Prepared) {
            const float2 gates = prepared[gate];
            decay = gates.x;
            beta = gates.y;
        } else {
            if constexpr (!Channelwise) {
                const float a = g.a[gate] + g.dt_bias[head];
                decay = expf(-rate * (a > 20.0f ? a : log1pf(expf(a))));
            }
            const float beta_logit = Channelwise ? g.b[gate] * g.beta_scale : g.b[gate];
            beta = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-beta_logit))));
        }
        const auto q = g.normalized_qk + (size_t(row) * 2 * g.key_heads + group) * K;
        const auto k = q + g.key_heads * K;
        float known = 0.0f;
        #pragma unroll
        for (int i = 0; i < K / 4; ++i) {
            const int d = i * 4 + lane;
            if constexpr (Channelwise) state[i] *= g.a[gate * K + d];
            else state[i] *= decay;
            known = fmaf(state[i], k[i * 4 + lane], known);
        }
        known += __shfl_xor_sync(0xffffffff, known, 8);
        known += __shfl_xor_sync(0xffffffff, known, 16);
        const int col = head * g.value_dim + v;
        const float delta = beta * (__bfloat162float(x[size_t(row) * conv_width + 2 * g.key_heads * K + col]) - known);
        float y = 0.0f;
        #pragma unroll
        for (int i = 0; i < K / 4; ++i) {
            state[i] = fmaf(k[i * 4 + lane], delta, state[i]);
            y = fmaf(state[i], q[i * 4 + lane], y);
        }
        if constexpr (Record) {
            if (row < g.checkpoint_rows) {
                float* checkpoint = g.delta_checkpoints
                    + (size_t(row) * g.value_heads + head) * K * g.value_dim + v;
                #pragma unroll
                for (int i = 0; i < K / 4; ++i)
                    checkpoint[(i * 4 + lane) * g.value_dim] = state[i];
            }
        }
        y += __shfl_xor_sync(0xffffffff, y, 8);
        y += __shfl_xor_sync(0xffffffff, y, 16);
        if (lane == 0)
            out[size_t(row) * g.value_heads * g.value_dim + col] = __float2bfloat16(y);
    }
    #pragma unroll
    for (int i = 0; i < K / 4; ++i) states[(i * 4 + lane) * g.value_dim] = state[i];
}

template<int K, bool Record, bool Channelwise>
__global__ void scan(AmpWeaveGdn g, int conv_width) {
    scan_one<K, Record, Channelwise>(g, conv_width);
}

template<int K>
__global__ void scan_prefill(AmpWeaveGdn g, int conv_width, const float2* prepared) {
    scan_one<K, false, false, true>(g, conv_width, prepared);
}

// Each lane holds two adjacent independent value columns. Their dot
// products still reduce the same four key lanes in the same order.
__global__ __launch_bounds__(64) void scan_prefill_pair(
        AmpWeaveGdn g, int width, const float2* prepared) {
    constexpr int K = 128;
    const int head = blockIdx.y;
    const int group = g.tiled_heads ? head % g.key_heads : head / (g.value_heads / g.key_heads);
    const int col = blockIdx.x * 16 + (threadIdx.x / 32) * 8 + threadIdx.x % 8;
    const int lane = (threadIdx.x % 32) / 8;
    auto states = reinterpret_cast<float2*>(g.delta_state + size_t(head) * K * g.value_dim) + col;
    auto x = reinterpret_cast<const __nv_bfloat162*>(g.convolved);
    auto out = reinterpret_cast<__nv_bfloat162*>(g.reduced);
    const int stride = g.value_dim / 2, values = g.value_heads * stride;
    const int dst = head * stride + col;
    float2 state[K / 4];
    #pragma unroll
    for (int i = 0; i < K / 4; ++i) state[i] = states[(i * 4 + lane) * stride];
    for (int row = 0; row < g.rows; ++row) {
        const auto gates = prepared[size_t(row) * g.value_heads + head];
        const auto q = g.normalized_qk + (size_t(row) * 2 * g.key_heads + group) * K;
        const auto k = q + g.key_heads * K;
        float2 known{0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < K / 4; ++i) {
            const float key = k[i * 4 + lane];
            state[i].x *= gates.x;
            state[i].y *= gates.x;
            known.x = fmaf(state[i].x, key, known.x);
            known.y = fmaf(state[i].y, key, known.y);
        }
        known.x += __shfl_xor_sync(0xffffffff, known.x, 8);
        known.y += __shfl_xor_sync(0xffffffff, known.y, 8);
        known.x += __shfl_xor_sync(0xffffffff, known.x, 16);
        known.y += __shfl_xor_sync(0xffffffff, known.y, 16);
        const auto v = __bfloat1622float2(x[size_t(row) * (width / 2) + g.key_heads * K + dst]);
        const float2 delta{gates.y * (v.x - known.x), gates.y * (v.y - known.y)};
        float2 y{0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < K / 4; ++i) {
            const int d = i * 4 + lane;
            const float key = k[d], query = q[d];
            state[i].x = fmaf(key, delta.x, state[i].x);
            state[i].y = fmaf(key, delta.y, state[i].y);
            y.x = fmaf(state[i].x, query, y.x);
            y.y = fmaf(state[i].y, query, y.y);
        }
        y.x += __shfl_xor_sync(0xffffffff, y.x, 8);
        y.y += __shfl_xor_sync(0xffffffff, y.y, 8);
        y.x += __shfl_xor_sync(0xffffffff, y.x, 16);
        y.y += __shfl_xor_sync(0xffffffff, y.y, 16);
        if (lane == 0) out[size_t(row) * values + dst] = __floats2bfloat162_rn(y.x, y.y);
    }
    #pragma unroll
    for (int i = 0; i < K / 4; ++i) states[(i * 4 + lane) * stride] = state[i];
}

template<int Bytes>
__device__ __forceinline__ void copy_scan_async(void* target, const void* source, bool active) {
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(target));
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;"
        :: "r"(address), "l"(source), "n"(Bytes), "r"(active ? Bytes : 0) : "memory");
}

// Stage the exact FP32 Q/K words. Another tile can load while the warp
// updates its existing state and reduces in the original order.
__device__ __forceinline__ void stage_scan_rows(AmpWeaveGdn g, const float2* prepared,
        float4* dest, float2* gate_dst, uint16_t* value_dst, int first, int group,
        int head, int first_value) {
    constexpr int Tile = 8, K = 128, H = 16, Heads = 32, V = 128, Width = 8192, Values = Heads * V;
    const auto* qk = reinterpret_cast<const float4*>(g.normalized_qk);
    for (int i = threadIdx.x; i < Tile * 2 * (K / 4); i += 32) {
        const int row = first + i / (2 * (K / 4)), part = i / (K / 4) % 2, d = i % (K / 4);
        const bool live = row < g.rows;
        copy_scan_async<16>(dest + i,
            live ? qk + (size_t(row) * 2 * H + group + part * H) * (K / 4) + d : qk, live);
    }
    for (int i = threadIdx.x; i < 2 * Tile; i += 32) {
        const int row = first + i / 2;
        const bool live = row < g.rows;
        copy_scan_async<16>(value_dst + i * 8,
            live ? g.convolved + size_t(row) * Width + Values + first_value + (i % 2) * 8
                 : g.convolved, live);
    }
    if (threadIdx.x < Tile) {
        const int row = first + threadIdx.x;
        const bool live = row < g.rows;
        copy_scan_async<8>(gate_dst + threadIdx.x, live ? prepared + size_t(row) * Heads + head
                                                        : prepared, live);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__global__ __launch_bounds__(32) void scan_prefill_warp(AmpWeaveGdn g, const float2* prepared) {
    constexpr int Tile = 8, K = 128, H = 16, Heads = 32, V = 128, Vectors = Heads * V, Values = 2;
    const int head = blockIdx.y, t = threadIdx.x;
    const int group = g.tiled_heads ? head % H : head / 2;
    const int column = (blockIdx.x * 8 + t % 8) * Values;
    const int lane = (t % 32) / 8;
    const size_t value = head * V + column;
    auto* state_column = g.delta_state + size_t(head) * K * V + column;
    auto* out = reinterpret_cast<__nv_bfloat16*>(g.reduced);
    float state[K / 4][Values];
    #pragma unroll
    for (int i = 0; i < K / 4; ++i) {
        #pragma unroll
        for (int v = 0; v < Values; ++v) state[i][v] = state_column[(i * 4 + lane) * V + v];
    }
    __shared__ __align__(16) float4 qk[2][Tile * 2 * (K / 4)];
    __shared__ __align__(16) float2 local_gates[2][Tile];
    __shared__ __align__(16) uint16_t local_values[2][Tile * 16];
    const auto issue = [&](int buf, int first) {
        stage_scan_rows(g, prepared, qk[buf], local_gates[buf], local_values[buf],
            first, group, head, head * V + blockIdx.x * 16);
    };
    issue(0, 0);
    for (int first = 0, buf = 0; first < g.rows; first += Tile, buf ^= 1) {
        if (first + Tile < g.rows) {
            issue(buf ^ 1, first + Tile);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncwarp();
        for (int i = 0, count = min(Tile, g.rows - first); i < count; ++i) {
            const int row = first + i;
            const auto gates = local_gates[buf][i];
            const auto* q = qk[buf] + i * 2 * (K / 4) + lane * (K / 16);
            const auto* k = q + K / 4;
            float known[Values]{};
            #pragma unroll
            for (int i = 0; i < K / 16; ++i) {
                const float4 pack = k[i];
                const float key[4] = {pack.x, pack.y, pack.z, pack.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (int v = 0; v < Values; ++v) {
                        auto& item = state[4 * i + j][v];
                        item *= gates.x;
                        known[v] = fmaf(item, key[j], known[v]);
                    }
                }
            }
                float delta[Values];
            #pragma unroll
            for (int v = 0; v < Values; ++v) {
                float f = known[v];
                f += __shfl_xor_sync(0xffffffff, f, 8);
                f += __shfl_xor_sync(0xffffffff, f, 16);
                const auto x = reinterpret_cast<const __nv_bfloat16*>(local_values[buf])[i * 16 + (t % 8) * 2 + v];
                delta[v] = gates.y * (__bfloat162float(x) - f);
            }
            float y[Values]{};
            #pragma unroll
            for (int i = 0; i < K / 16; ++i) {
                const float4 kp = k[i], qp = q[i];
                const float key[4] = {kp.x, kp.y, kp.z, kp.w}, query[4] = {qp.x, qp.y, qp.z, qp.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (int v = 0; v < Values; ++v) {
                        auto& item = state[4 * i + j][v];
                        item = fmaf(key[j], delta[v], item);
                        y[v] = fmaf(item, query[j], y[v]);
                    }
                }
            }
            #pragma unroll
            for (int v = 0; v < Values; ++v) {
                float a = y[v];
                a += __shfl_xor_sync(0xffffffff, a, 8);
                a += __shfl_xor_sync(0xffffffff, a, 16);
                if (lane == 0) out[size_t(row) * Vectors + value + v] = __float2bfloat16_rn(a);
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int i = 0; i < K / 4; ++i) {
        #pragma unroll
        for (int v = 0; v < Values; ++v) state_column[(i * 4 + lane) * V + v] = state[i][v];
    }
}

__global__ void scan_short(AmpWeaveGdn g, int width) {
    scan_one<128, true, false, true>(g, width, reinterpret_cast<const float2*>(g.convolved));
}

template<bool Channelwise>
__device__ __forceinline__ void norm_gate_one(const AmpWeaveGdn& g) {
    const int d = threadIdx.x;
    const size_t i = (size_t(blockIdx.y) * g.value_heads + blockIdx.x) * g.value_dim + d;
    const auto reduced = reinterpret_cast<const __nv_bfloat16*>(g.reduced);
    auto out = reinterpret_cast<half*>(g.output);
    const float x = d < g.value_dim ? __bfloat162float(reduced[i]) : 0.0f;
    __shared__ float scratch[4];
    const float scale = rsqrtf(block_sum(x * x, scratch) / g.value_dim + g.norm_eps);
    if (d < g.value_dim) {
        float v;
        if constexpr (Channelwise) v = 1.f / (1.f + expf(-static_cast<const float*>(g.gate)[i]));
        else {
            const float z = __half2float(static_cast<const half*>(g.gate)[i]);
            v = g.sigmoid_output ? 1.f / (1.f + expf(-z)) : silu(z);
        }
        out[i] = __float2half(x * scale * g.norm_weight[d] * v);
    }
}

template<bool Channelwise>
__global__ void norm_gate(AmpWeaveGdn g) {
    norm_gate_one<Channelwise>(g);
}

// Pass the descriptors in launch parameters; no device staging or
// synchronization is needed. Each z-plane owns disjoint buffers.
constexpr int BatchLanes = 8;
struct GdnBatch {
    AmpWeaveGdn lanes[BatchLanes];
};
struct CaptureBatch {
    AmpWeaveGdnSavedRows lanes[BatchLanes];
};
static_assert(sizeof(GdnBatch) + sizeof(CaptureBatch) + 2 * sizeof(int) <= 4096);

__global__ void batch_conv(__grid_constant__ const GdnBatch batch, int width) {
    convolve_one<true, false>(batch.lanes[blockIdx.z], width);
}

__global__ void batch_conv_capture(__grid_constant__ const GdnBatch batch, int width,
                                   __grid_constant__ const CaptureBatch saved) {
    convolve_one<true, false, true>(batch.lanes[blockIdx.z], width, saved.lanes[blockIdx.z]);
}

__global__ void batch_conv_short_qk(__grid_constant__ const GdnBatch batch, int width,
                                   __grid_constant__ const CaptureBatch saved) {
    const auto& g = batch.lanes[blockIdx.z];
    convolve_one<true, false, true, true>(g, width, saved.lanes[blockIdx.z]);
    prepare_short_gates(g);
}

__global__ void batch_normalize(__grid_constant__ const GdnBatch batch, int width) {
    const auto& g = batch.lanes[blockIdx.z];
    if (blockIdx.y < g.rows) normalize_qk_one(g, width);
}

template<int K>
__global__ void batch_scan(__grid_constant__ const GdnBatch batch, int width) {
    scan_one<K, true, false>(batch.lanes[blockIdx.z], width);
}

__global__ void batch_scan_short(__grid_constant__ const GdnBatch batch, int width) {
    const auto& g = batch.lanes[blockIdx.z];
    scan_one<128, true, false, true>(g, width, reinterpret_cast<const float2*>(g.convolved));
}

__global__ void batch_gate(__grid_constant__ const GdnBatch batch) {
    const auto& g = batch.lanes[blockIdx.z];
    if (blockIdx.y < g.rows) norm_gate_one<false>(g);
}

bool short_qk_shape(const AmpWeaveGdn& g) {
    return g.key_heads == 16 && g.value_heads == 32 && g.key_dim == 128 &&
        g.value_dim == 128 && g.conv_taps == 4 && g.rows <= ShortRows &&
        uintptr_t(g.convolved) % alignof(float2) == 0;
}

template<bool Channelwise, bool ParallelPrompt = false, bool Prepared = false, bool PairedValues = false>
int launch(cudaStream_t stream, const AmpWeaveGdn& g, float2* prepared = nullptr,
           AmpWeaveGdnSavedRows saved = {}) {
    const int channels = 2 * g.key_heads * g.key_dim + g.value_heads * g.value_dim;
    const bool short_qk = !Channelwise && !Prepared && short_qk_shape(g);
    const bool paired_shape = g.key_heads == 16 && g.value_heads == 32
        && g.key_dim == 128 && g.value_dim == 128;
    const bool pairable = PairedValues && paired_shape
        && uintptr_t(g.delta_state) % alignof(float2) == 0
        && uintptr_t(g.convolved) % alignof(__nv_bfloat162) == 0
        && uintptr_t(g.reduced) % alignof(__nv_bfloat162) == 0;
    const bool paired = pairable && g.rows >= 512;
    const bool lane_major = pairable && g.rows >= 128
        && (uintptr_t(g.normalized_qk) | uintptr_t(g.convolved)) % alignof(float4) == 0;
    bool fused_qk = false;
    if (short_qk) {
        convolve_short_qk<<<(channels + 127) / 128, 128, 0, stream>>>(g, channels, saved);
    } else if (saved.input) {
        convolve_capture<<<(channels + 127) / 128, 128, 0, stream>>>(g, channels, saved);
    } else if (ParallelPrompt && !Channelwise && g.rows >= 64 && g.conv_taps == 4 && !g.conv_checkpoints) {
        if (Prepared && lane_major) {
            constexpr int Qk = 2 * 16 * 128, V = 32 * 128;
            launch_conv4_tiles<32, 128, true>(stream, g, channels, 0, Qk, prepared);
            if (const auto error = cudaPeekAtLastError(); error != cudaSuccess) return error;
            launch_conv4_tiles<64, 64>(stream, g, channels, Qk, V);
            fused_qk = true;
        } else if (PairedValues && channels == 8192 && g.rows >= 128) {
            if (g.rows >= 1024) launch_conv4_tiles<64, 64>(stream, g, channels);
            else launch_conv4_tiles<32, 64>(stream, g, channels);
        } else {
            prefill_conv4<<<(channels + 31) / 32, dim3(32, 8), 0, stream>>>(g, channels);
        }
    } else if (g.conv_checkpoints) convolve<true, Channelwise><<<(channels + 127) / 128, 128, 0, stream>>>(g, channels);
    else convolve<false, Channelwise><<<(channels + 127) / 128, 128, 0, stream>>>(g, channels);
    auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    if (!short_qk && !fused_qk) {
        const dim3 qk_grid(2 * g.key_heads, g.rows);
        if constexpr (Prepared) {
            if (lane_major)
                normalize_prompt<true><<<qk_grid, 128, 0, stream>>>(g, channels, prepared);
            else
                normalize_prompt<false><<<qk_grid, 128, 0, stream>>>(g, channels, prepared);
        } else normalize_qk<<<qk_grid, 128, 0, stream>>>(g, channels);
        error = cudaPeekAtLastError();
        if (error != cudaSuccess) return error;
    }
    const dim3 grid(g.value_dim / 32, g.value_heads);
    if constexpr (Prepared) {
        if (lane_major)
            scan_prefill_warp<<<dim3(8, 32), 32, 0, stream>>>(g, prepared);
        else if (paired)
            scan_prefill_pair<<<grid, 64, 0, stream>>>(g, channels, prepared);
        else if (g.key_dim == 128)
            scan_prefill<128><<<grid, 128, 0, stream>>>(g, channels, prepared);
        else scan_prefill<64><<<grid, 128, 0, stream>>>(g, channels, prepared);
    } else if (short_qk) {
        scan_short<<<grid, 128, 0, stream>>>(g, channels);
    } else if (g.delta_checkpoints) {
        if (g.key_dim == 128) scan<128, true, Channelwise><<<grid, 128, 0, stream>>>(g, channels);
        else scan<64, true, Channelwise><<<grid, 128, 0, stream>>>(g, channels);
    } else {
        if (g.key_dim == 128) scan<128, false, Channelwise><<<grid, 128, 0, stream>>>(g, channels);
        else scan<64, false, Channelwise><<<grid, 128, 0, stream>>>(g, channels);
    }
    error = cudaPeekAtLastError();
    if (error != cudaSuccess || !g.output) return error;
    norm_gate<Channelwise><<<dim3(g.value_heads, g.rows), 128, 0, stream>>>(g);
    return cudaPeekAtLastError();
}

bool valid(const AmpWeaveGdn& g) {
    return g.input && (bool(g.gate) == bool(g.output)) && g.a && g.b && g.conv_weight &&
        g.a_log && g.dt_bias && g.norm_weight && g.conv_state && g.delta_state && g.convolved &&
        g.normalized_qk && g.reduced && g.rows >= 1 && g.rows <= 65535 &&
        g.key_heads >= 1 && g.value_heads >= 1 && g.value_heads <= 128 &&
        !(g.value_heads % g.key_heads) && (g.key_dim == 64 || g.key_dim == 128) &&
        (g.value_dim == 64 || g.value_dim == 128) && g.conv_taps >= 2 && g.conv_taps <= 8 &&
        (!g.channelwise || (g.key_heads == g.value_heads && g.key_dim == g.value_dim &&
                            g.beta_scale > 0.f)) &&
        (bool(g.conv_checkpoints) == bool(g.delta_checkpoints)) &&
        (bool(g.delta_checkpoints) == (g.checkpoint_rows > 0)) &&
        g.checkpoint_rows >= 0 && g.checkpoint_rows < g.rows && g.norm_eps > 0.f;
}
}

extern "C" int ampweave_kda_prepare_decay(cudaStream_t stream, float* forget,
        const float* log_rate, const float* bias, int rows, int heads, int dim, float bound) {
    if (!stream || !forget || !log_rate || !bias || rows < 1 || rows > 65535 ||
        heads < 1 || heads > 128 || (dim != 64 && dim != 128) || !(bound <= 0.f))
        return cudaErrorInvalidValue;
    const size_t count = size_t(rows) * heads * dim;
    kda_decay<<<(count + 127) / 128, 128, 0, stream>>>(forget, log_rate, bias, count, heads * dim, dim, bound);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_qwen_gdn(cudaStream_t stream, const AmpWeaveGdn* args) {
    if (!stream || !args || !valid(*args)) return cudaErrorInvalidValue;
    const auto& g = *args;
    return g.channelwise ? launch<true>(stream, g) : launch<false>(stream, g);
}

extern "C" int ampweave_qwen_gdn_prefill(cudaStream_t stream, const AmpWeaveGdn* args) {
    if (!stream || !args || !valid(*args) || args->channelwise) return cudaErrorInvalidValue;
    return launch<false, true>(stream, *args);
}

namespace {
template<bool PairedValues>
int launch_prompt_gates(cudaStream_t stream, const AmpWeaveGdn* args, float* workspace, size_t words) {
    if (!stream || !args || !valid(*args) || args->channelwise || args->delta_checkpoints
        || !workspace || uintptr_t(workspace) % alignof(float2)
        || words < 2 * size_t(args->rows) * args->value_heads) return cudaErrorInvalidValue;
    return launch<false, true, true, PairedValues>(stream, *args, reinterpret_cast<float2*>(workspace));
}
}

extern "C" int ampweave_qwen_gdn_prefill_gates(cudaStream_t stream,
        const AmpWeaveGdn* args, float* workspace, size_t words) {
    return launch_prompt_gates<false>(stream, args, workspace, words);
}

extern "C" int ampweave_qwen_gdn_prefill_gates_sm80(cudaStream_t stream,
        const AmpWeaveGdn* args, float* workspace, size_t words) {
    return launch_prompt_gates<true>(stream, args, workspace, words);
}

namespace {
bool valid_capture(const AmpWeaveGdn& g, const AmpWeaveGdnSavedRows& s) {
    const bool needed = g.checkpoint_rows == 1 && g.rows > 2;
    return g.checkpoint_rows <= 1 && bool(s.input) == needed && bool(s.a) == needed
        && bool(s.b) == needed;
}

int launch_batch(cudaStream_t stream, const AmpWeaveGdn* args, int count,
                 const AmpWeaveGdnSavedRows* destinations) {
    if (!stream || !args || count < 2 || count > BatchLanes) return cudaErrorInvalidValue;
    const auto& shape = args[0];
    const bool emit = shape.output != nullptr;
    GdnBatch batch{};
    CaptureBatch saved{};
    bool capture = false, short_qk = true;
    int rows = 0;
    for (int i = 0; i < count; ++i) {
        const auto& g = args[i];
        if (!valid(g) || g.channelwise || bool(g.output) != emit || g.rows > ShortRows ||
            g.key_heads != shape.key_heads || g.value_heads != shape.value_heads ||
            g.key_dim != shape.key_dim || g.value_dim != shape.value_dim ||
            g.conv_taps != shape.conv_taps)
            return cudaErrorInvalidValue;
        if (destinations) {
            if (!valid_capture(g, destinations[i])) return cudaErrorInvalidValue;
            saved.lanes[i] = destinations[i];
            capture |= saved.lanes[i].input != nullptr;
        }
        short_qk &= short_qk_shape(g);
        rows = rows < g.rows ? g.rows : rows;
        batch.lanes[i] = g;
    }
    const int channels = 2 * shape.key_heads * shape.key_dim + shape.value_heads * shape.value_dim;
    const dim3 conv((channels + 127) / 128, 1, count);
    if (short_qk) batch_conv_short_qk<<<conv, 128, 0, stream>>>(batch, channels, saved);
    else if (capture) batch_conv_capture<<<conv, 128, 0, stream>>>(batch, channels, saved);
    else batch_conv<<<conv, 128, 0, stream>>>(batch, channels);
    auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    if (!short_qk) {
        batch_normalize<<<dim3(2 * shape.key_heads, rows, count), 128, 0, stream>>>(batch, channels);
        error = cudaPeekAtLastError();
        if (error != cudaSuccess) return error;
    }
    const dim3 grid(shape.value_dim / 32, shape.value_heads, count);
    if (short_qk) batch_scan_short<<<grid, 128, 0, stream>>>(batch, channels);
    else if (shape.key_dim == 128) batch_scan<128><<<grid, 128, 0, stream>>>(batch, channels);
    else batch_scan<64><<<grid, 128, 0, stream>>>(batch, channels);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess || !emit) return error;
    batch_gate<<<dim3(shape.value_heads, rows, count), 128, 0, stream>>>(batch);
    return cudaPeekAtLastError();
}
}

extern "C" int ampweave_qwen_gdn_batch(cudaStream_t stream, const AmpWeaveGdn* args, int count) {
    return launch_batch(stream, args, count, nullptr);
}

extern "C" int ampweave_qwen_gdn_capture(cudaStream_t stream, const AmpWeaveGdn* args,
        int count, const AmpWeaveGdnSavedRows* saved) {
    if (!saved) return cudaErrorInvalidValue;
    if (count != 1) return launch_batch(stream, args, count, saved);
    if (!stream || !args || !valid(*args) || args->channelwise || !valid_capture(*args, *saved))
        return cudaErrorInvalidValue;
    return launch<false>(stream, *args, nullptr, *saved);
}
