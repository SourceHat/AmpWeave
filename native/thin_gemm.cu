#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
constexpr int TileK = 256, TileN = 8, Pack = 8;

__device__ __forceinline__ unsigned shared_addr(const half* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

template<int CopyWarps>
__device__ __forceinline__ void projection_barrier() {
    if constexpr (CopyWarps == 1) __syncwarp();
    else __syncthreads();
}

template<int CopyWarps, int K, int FixedK>
__device__ __forceinline__ void stage_rows(
    half* dst, const half* src, int rows, int k, int start) {
    static_assert(FixedK % K == 0);
    constexpr int Pitch = K + 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int row = warp; row < rows; row += CopyWarps) {
        #pragma unroll
        for (int base = 0; base < K; base += 32 * Pack) {
            const int col = base + lane * Pack;
            auto addr = shared_addr(dst + row * Pitch + col);
            // Fixed widths contain whole tiles, so their copies need no zero padding.
            if constexpr (FixedK != 0) {
                const auto* ptr = src + size_t(row) * FixedK + start + col;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                    :: "r"(addr), "l"(ptr) : "memory");
            } else {
                const bool valid = start + col < k;
                const auto* ptr = valid ? src + size_t(row) * k + start + col : src;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                    :: "r"(addr), "l"(ptr), "r"(valid ? 16 : 0) : "memory");
            }
        }
    }
}

template<bool Mixer, typename Out>
__device__ __forceinline__ void store_result(
        Out* out, float* inject, int row, int col, int n, float value) {
    if constexpr (Mixer) {
        const float x = value * 0.25f;
        const float gate = x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x));
        if (col < 256) out[size_t(row) * 256 + col] = __float2half_rn(x * gate);
        else inject[size_t(row) * 4 + col - 256] = 2.f * gate;
    } else {
        out[size_t(row) * n + col] = Out(value);
    }
}

enum class Epilogue { Plain, RouterGate, SwiGlu };

template<int Rows, typename Out, bool Paired = false, bool TileRows = false,
         int Columns = TileN, bool Mixer = false, Epilogue E = Epilogue::Plain, int CopyWarps = 1,
         int FixedK = 0, int K = TileK, bool Compact = false, int Stages = 2>
__global__ void project(const half* a, const half* w, Out* out, int m, int k, int n,
                        const half* second = nullptr, Out* out_second = nullptr,
                        float* inject = nullptr) {
    static_assert(!Mixer || (!Paired && !TileRows));
    static_assert(E == Epilogue::Plain || (!Paired && !Mixer));
    constexpr bool Fused = E == Epilogue::SwiGlu;
    constexpr int Pitch = K + 8;
    if constexpr (FixedK != 0) k = FixedK;
    // The final column tile writes the shared expert's scalar gate to its own buffer.
    const bool gate = E == Epilogue::RouterGate && blockIdx.x + 1 == gridDim.x;
    if (gate) {
        w = second;
        out = out_second;
        n = 1;
    }
    if constexpr (Paired) {
        if (blockIdx.y) {
            w = second;
            out = out_second;
        }
    }
    if constexpr (TileRows) {
        const int first_row = int(blockIdx.z) * Rows;
        a += size_t(first_row) * k;
        out += size_t(first_row) * n;
        m = min(m - first_row, Rows);
    }
    __shared__ __align__(32) half inputs[Stages][Rows * Pitch];
    __shared__ __align__(32) half weights[Stages][(Fused ? 2 * Columns : Compact ? Columns : TileN) * Pitch];
    __shared__ __align__(16) half zero[Pack];
    const int lane = threadIdx.x % 32;
    if (threadIdx.x == 0) *reinterpret_cast<uint4*>(zero) = uint4{};
    projection_barrier<CopyWarps>();

    const int first = gate ? 0 : blockIdx.x * Columns;
    const int cols = min(Columns, n - first);
    w += size_t(first) * k;
    if constexpr (Fused) second += size_t(first) * k;
    float sum[4] = {}, up_sum[4] = {};
    auto stage = [&](int buf, int start) {
        stage_rows<CopyWarps, K, FixedK>(inputs[buf], a, m, k, start);
        stage_rows<CopyWarps, K, FixedK>(weights[buf], w, cols, k, start);
        if constexpr (Fused) stage_rows<CopyWarps, K, FixedK>(weights[buf] + Columns * Pitch, second, cols, k, start);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if constexpr (Stages == 2) stage(0, 0);
    else {
        static_assert(FixedK >= (Stages - 1) * K);
        #pragma unroll
        for (int i = 0; i < Stages - 1; ++i) stage(i, i * K);
    }
    for (int start = 0, buf = 0; start < k; start += K) {
        if constexpr (Stages == 2) {
            if (start + K < k) {
                stage(buf ^ 1, start + K);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
        } else {
            const int next = start + (Stages - 1) * K;
            if (next < k) {
                stage(buf ? buf - 1 : Stages - 1, next);
                asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 1) : "memory");
            } else if constexpr (Stages == 4) {
                if (start + 2 * K < k) asm volatile("cp.async.wait_group 2;" ::: "memory");
                else if (start + K < k) asm volatile("cp.async.wait_group 1;" ::: "memory");
                else asm volatile("cp.async.wait_group 0;" ::: "memory");
            } else {
                if (start + K < k) asm volatile("cp.async.wait_group 1;" ::: "memory");
                else asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
        }
        projection_barrier<CopyWarps>();
        if (CopyWarps == 1 || threadIdx.x < 32) {
            const int ar = lane % Rows, ac = (lane / Rows) % 2 * Pack;
            const int wr = lane % TileN, wc = (lane / TileN) % 2 * Pack;
            const auto* ap = inputs[buf] + ar * Pitch + ac;
            #pragma unroll 4
            for (int col = 0; col < K && (FixedK || start + col < k); col += 16) {
                unsigned ax = shared_addr(ar < m ? ap + col : zero);
                unsigned a0, a1 = 0, a2, a3 = 0;
                if constexpr (Rows == 8) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                        : "=r"(a0), "=r"(a2) : "r"(ax) : "memory");
                } else {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ax) : "memory");
                }
                auto multiply = [&](const half* tile, float* acc) {
                    unsigned b0, b1;
                    const unsigned bx = shared_addr(wr < cols ? tile + wr * Pitch + wc + col : zero);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b0), "=r"(b1) : "r"(bx) : "memory");
                    // Each accumulator visits the original sequence of K16 slices.
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                };
                multiply(weights[buf], sum);
                if constexpr (Fused) multiply(weights[buf] + Columns * Pitch, up_sum);
            }
        }
        projection_barrier<CopyWarps>();
        if constexpr (Stages == 2) buf ^= 1;
        else buf = buf + 1 == Stages ? 0 : buf + 1;
    }
    if (CopyWarps > 1 && threadIdx.x >= 32) return;
    const int row = lane / 4, col = (lane % 4) * 2;
    auto store = [&](int r, int c, int at) {
        if constexpr (Fused) {
            // Round both projection results to FP16 before the original SwiGLU.
            const half x = __float2half_rn(sum[at]), u = __float2half_rn(up_sum[at]);
            const half g = __hmul(x, hrcp(__hadd(__float2half_rn(1.f), hexp(__hneg(x)))));
            out[size_t(r) * n + c] = __hmul(g, u);
        } else {
            store_result<Mixer>(out, inject, r, c, n, sum[at]);
        }
    };
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (col + i < cols) {
            if (row < m) store(row, first + col + i, i);
            if constexpr (Rows == 16)
                if (row + 8 < m)
                    store(row + 8, first + col + i, i + 2);
        }
    }
}
}

namespace {
template<int Columns, typename Out>
void launch_thin(cudaStream_t stream, const half* input, const half* weight, Out* output,
                 int rows, int k, int n) {
    const int columns = (n + Columns - 1) / Columns;
    // The Qwen4 index projection has complete 2,048-wide input tiles.
    if constexpr (sizeof(Out) == sizeof(half)) {
        if (k == 2048 && n == 640) {
            if (rows <= 8)
                project<8, Out, false, false, Columns, false, Epilogue::Plain, 1, 2048, 512>
                    <<<columns, 32, 0, stream>>>(input, weight, output, rows, k, n);
            else if (rows <= 16)
                project<16, Out, false, false, Columns, false, Epilogue::Plain, 1, 2048>
                    <<<columns, 32, 0, stream>>>(input, weight, output, rows, k, n);
            else
                project<16, Out, false, true, Columns, false, Epilogue::Plain, 1, 2048>
                    <<<dim3(columns, 1, (rows + 15) / 16), 32, 0, stream>>>(
                        input, weight, output, rows, k, n);
            return;
        }
    }
    if (rows <= 8) {
        if (Columns == 4 && k == 8192 && n == 260)
            project<8, Out, false, false, Columns, false, Epilogue::Plain, 1, 8192, 512>
                <<<columns, 32, 0, stream>>>(input, weight, output, rows, k, n);
        else if (Columns == 4 && k == 2048 && n == 256)
            project<8, Out, false, false, Columns, false, Epilogue::Plain, 1, 2048, 512>
                <<<columns, 32, 0, stream>>>(input, weight, output, rows, k, n);
        else
            project<8, Out, false, false, Columns><<<columns, 32, 0, stream>>>(input, weight, output, rows, k, n);
    } else if (rows <= 16) {
        // The SM80 four-column callers use cooperative staging for these deeper panels.
        if (Columns == 4 && k == 8192 && n == 260)
            project<16, Out, false, false, Columns, false, Epilogue::Plain, 4, 8192>
                <<<columns, 128, 0, stream>>>(input, weight, output, rows, k, n);
        else if (Columns == 4 && k == 2048 && n == 256)
            project<16, Out, false, false, Columns, false, Epilogue::Plain, 4, 2048>
                <<<columns, 128, 0, stream>>>(input, weight, output, rows, k, n);
        else
            project<16, Out, false, false, Columns><<<columns, 32, 0, stream>>>(input, weight, output, rows, k, n);
    }
    else {
        const dim3 grid(columns, 1, (rows + 15) / 16);
        project<16, Out, false, true, Columns><<<grid, 32, 0, stream>>>(input, weight, output, rows, k, n);
    }
}

template<int Columns>
int thin_gemm(cudaStream_t stream, const half* a, const half* w,
        void* out, int m, int k, int n, int transposed, int fp32) {
    const bool indexer = k == 2048 && n == 640 && !fp32 && m <= 80;
    if (!stream || !a || !w || !out || !transposed || m < 1 || m > 512 ||
            k < 2048 || k > 16384 || k % 16 || n < 48 || (n > 512 && !indexer))
        return cudaErrorInvalidValue;
    if (fp32) launch_thin<Columns>(stream, a, w, static_cast<float*>(out), m, k, n);
    else launch_thin<Columns>(stream, a, w, static_cast<half*>(out), m, k, n);
    return cudaPeekAtLastError();
}

template<typename Out, int N>
int pair_projection(cudaStream_t stream, const half* a, const half* wa, const half* wb,
        Out* oa, Out* ob, int rows) {
    constexpr int H = 2048;
    const dim3 grid(N / TileN, 2);
    // The 512-column cache and shared expert callers already select the SM80 path.
    constexpr int FixedK = N == 512 ? H : 0;
    if (rows <= 8)
        project<8, Out, true, false, TileN, false, Epilogue::Plain, 1, FixedK, FixedK ? 512 : TileK>
            <<<grid, 32, 0, stream>>>(a, wa, oa, rows, H, N, wb, ob);
    else if (rows <= 16)
        project<16, Out, true, false, TileN, false, Epilogue::Plain, 1, FixedK>
            <<<grid, 32, 0, stream>>>(a, wa, oa, rows, H, N, wb, ob);
    else {
        const dim3 tiles(grid.x, grid.y, (rows + 15) / 16);
        project<16, Out, true, true, TileN, false, Epilogue::Plain, 1, FixedK>
            <<<tiles, 32, 0, stream>>>(a, wa, oa, rows, H, N, wb, ob);
    }
    return cudaPeekAtLastError();
}
}

extern "C" int ampweave_thin_fp16_gemm(cudaStream_t stream, const half* a, const half* w,
        void* out, int m, int k, int n, int transposed, int fp32) {
    return thin_gemm<TileN>(stream, a, w, out, m, k, n, transposed, fp32);
}

extern "C" int ampweave_thin_fp16_gemm_cols4(cudaStream_t stream, const half* a, const half* w,
        void* out, int m, int k, int n, int transposed, int fp32) {
    return thin_gemm<4>(stream, a, w, out, m, k, n, transposed, fp32);
}

extern "C" int ampweave_flash_next_mixer_down(cudaStream_t stream, const half* a, const half* w,
        half* latent, float* inject, int rows) {
    if (!stream || !a || !w || !latent || !inject || rows < 1 || rows > 16)
        return cudaErrorInvalidValue;
    constexpr int K = 8192, N = 260, Columns = 4, Grid = N / Columns;
    if (rows == 3)
        project<8, half, false, false, Columns, true, Epilogue::Plain, 1, K, 512, true, 3>
            <<<Grid, 32, 0, stream>>>(a, w, latent, rows, K, N, nullptr, nullptr, inject);
    else if (rows <= 8)
        project<8, half, false, false, Columns, true, Epilogue::Plain, 1, K, 512><<<Grid, 32, 0, stream>>>(
            a, w, latent, rows, K, N, nullptr, nullptr, inject);
    else
        project<16, half, false, false, Columns, true, Epilogue::Plain, 4, K>
            <<<Grid, 128, 0, stream>>>(a, w, latent, rows, K, N, nullptr, nullptr, inject);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_gdn_pair_projection(cudaStream_t stream, const half* a,
        const half* wa, const half* wb, float* oa, float* ob, int rows) {
    if (!stream || !a || !wa || !wb || !oa || !ob || rows < 1 || rows > 4096)
        return cudaErrorInvalidValue;
    return pair_projection<float, 32>(stream, a, wa, wb, oa, ob, rows);
}

extern "C" int ampweave_qwen4_cache_inputs(cudaStream_t stream, const half* a,
        const half* wk, const half* wv, half* k, half* v, int rows) {
    if (!stream || !a || !wk || !wv || !k || !v || rows < 1 || rows > 32)
        return cudaErrorInvalidValue;
    return pair_projection<half, 512>(stream, a, wk, wv, k, v, rows);
}

extern "C" int ampweave_qwen4_route_with_shared_gate(cudaStream_t stream, const half* input,
        const half* router, const half* gate, float* logits, float* gate_logit, int rows) {
    if (!stream || !input || !router || !gate || !logits || !gate_logit || rows < 1 || rows > 48)
        return cudaErrorInvalidValue;
    constexpr int H = 2048, N = 256, Columns = 4, Tiles = N / Columns + 1;
    if (rows <= 8)
        project<8, float, false, false, Columns, false, Epilogue::RouterGate, 1, H, 512><<<Tiles, 32, 0, stream>>>(
            input, router, logits, rows, H, N, gate, gate_logit);
    else if (rows <= 16)
        project<16, float, false, false, Columns, false, Epilogue::RouterGate, 4, H>
            <<<Tiles, 128, 0, stream>>>(input, router, logits, rows, H, N, gate, gate_logit);
    else
        project<16, float, false, true, Columns, false, Epilogue::RouterGate><<<dim3(Tiles, 1, (rows + 15) / 16), 32, 0, stream>>>(
            input, router, logits, rows, H, N, gate, gate_logit);
    return cudaPeekAtLastError();
}

namespace {
template<int Columns>
int shared_swiglu(cudaStream_t stream, const half* input, const half* gate, const half* up,
                  half* out, int rows) {
    constexpr int H = 2048, N = 512, Tiles = N / Columns;
    if (rows <= 8)
        project<8, half, false, false, Columns, false, Epilogue::SwiGlu><<<Tiles, 32, 0, stream>>>(
            input, gate, out, rows, H, N, up);
    else if (rows <= 16)
        project<16, half, false, false, Columns, false, Epilogue::SwiGlu, 1, H><<<Tiles, 32, 0, stream>>>(
            input, gate, out, rows, H, N, up);
    else
        project<16, half, false, true, Columns, false, Epilogue::SwiGlu, 1, H>
            <<<dim3(Tiles, 1, (rows + 15) / 16), 32, 0, stream>>>(
                input, gate, out, rows, H, N, up);
    return cudaPeekAtLastError();
}
}

extern "C" int ampweave_glm5_swiglu(cudaStream_t, half*, const half*, int, int, float);

extern "C" int ampweave_qwen4_shared_swiglu(cudaStream_t stream, const half* input,
        const half* gate, const half* up, half* out, half* tmp, int rows) {
    if (!stream || !input || !gate || !up || !out || !tmp || rows < 1 || rows > 64)
        return cudaErrorInvalidValue;
    if (rows <= 8) return shared_swiglu<4>(stream, input, gate, up, out, rows);
    if (rows > 32) return shared_swiglu<8>(stream, input, gate, up, out, rows);
    // Independent tiles keep more warps active in the middle of the range.
    const int code = pair_projection<half, 512>(stream, input, gate, up, out, tmp, rows);
    return code ? code : ampweave_glm5_swiglu(stream, out, tmp, rows, 512, 0.f);
}

extern "C" int ampweave_gdn_pair_projection_sm80(cudaStream_t stream, const half* input, const half* wa, const half* wb,
        float* a, float* b, int rows) {
    if (!stream || !input || !wa || !wb || !a || !b || rows < 1 || rows > 4096)
        return cudaErrorInvalidValue;
    constexpr int Width = 2048, Outputs = 32, Columns = TileN, ShortK = 512;
    const dim3 grid(Outputs / Columns, 2);
    if (rows <= 8)
        project<8, float, true, false, Columns, false, Epilogue::Plain, 1, Width, ShortK>
            <<<grid, 32, 0, stream>>>(input, wa, a, rows, Width, Outputs, wb, b);
    else if (rows <= 16)
        project<16, float, true, false, Columns, false, Epilogue::Plain, 1, Width>
            <<<grid, 32, 0, stream>>>(input, wa, a, rows, Width, Outputs, wb, b);
    else
        project<16, float, true, true, Columns, false, Epilogue::Plain, 1, Width>
            <<<dim3(grid.x, grid.y, (rows + 15) / 16), 32, 0, stream>>>(
                input, wa, a, rows, Width, Outputs, wb, b);
    return cudaPeekAtLastError();
}
