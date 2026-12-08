#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>

namespace {
namespace mma = nvcuda::wmma;
constexpr int Vector = 8;
constexpr int Qwen4Query = 8192, Qwen4KeyValue = 512;
enum class Banks { Single, Recurrent, Attention, RecurrentWithGates };
struct RecurrentGates {
    const half *a, *b;
    float *alpha, *beta;
};

template<typename Word>
__device__ __forceinline__ void copy_vector(Word* shared, const Word* global, bool valid) {
    const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(global), "r"(valid ? 16 : 0) : "memory");
}

template<typename Word>
__device__ __forceinline__ void copy_complete(Word* shared, const Word* global) {
    const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
        :: "r"(dst), "l"(global) : "memory");
}

template<int M, int N, int K, int Pitch, int CompleteWidth = 0, typename Word>
__device__ __forceinline__ void stage(
    Word* a_stage, Word* w_stage, const Word* a, const Word* w,
    int row0, int col0, int first, int m, int k, int n
) {
    constexpr int threads = 2 * N;
    const int t = threadIdx.x;
    for (int i = Vector * t; i < M * K; i += Vector * threads) {
        const int r = row0 + i / K, c = first + i % K;
        auto* dst = a_stage + i / K * Pitch + i % K;
        if constexpr (CompleteWidth) {
            copy_complete(dst, a + size_t(r) * CompleteWidth + c);
        } else {
            const bool valid = r < m && c < k;
            copy_vector(dst, valid ? a + size_t(r) * k + c : a, valid);
        }
    }
    for (int i = Vector * t; i < N * K; i += Vector * threads) {
        const int r = col0 + i / K, c = first + i % K;
        auto* dst = w_stage + i / K * Pitch + i % K;
        if constexpr (CompleteWidth) {
            copy_complete(dst, w + size_t(r) * CompleteWidth + c);
        } else {
            const bool valid = r < n && c < k;
            copy_vector(dst, valid ? w + size_t(r) * k + c : w, valid);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int M, int N, int BaseK, int Skew, int Sm80K = BaseK, typename Word, typename Out,
         Banks Layout = Banks::Single>
__global__ void project(const Word* a, const Word* w, Out* out, int m, int k, int n,
        const Word* second = nullptr, Out* second_out = nullptr,
        const Word* third = nullptr, Out* third_out = nullptr, RecurrentGates gates = {}) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    constexpr int K = Sm80K;
#else
    constexpr int K = BaseK;
#endif
    constexpr int Pitch = K + Skew;
    __shared__ __align__(32) Word input[2][M * Pitch];
    __shared__ __align__(32) Word weights[2][N * Pitch];
    __shared__ __align__(32) float result[M * N];
    const int row0 = blockIdx.y * M;
    int column = blockIdx.x;
    float* gate_out = nullptr;
    if constexpr (Layout == Banks::RecurrentWithGates) {
        // Queue the narrow projections before the larger banks.
        if (column < 2) {
            w = column ? gates.b : gates.a;
            gate_out = column ? gates.beta : gates.alpha;
            n = 32;
            column = 0;
        } else {
            column -= 2;
        }
    }
    if constexpr (Layout == Banks::Recurrent || Layout == Banks::RecurrentWithGates) {
        if (!gate_out) {
            // Interleave two QKV tiles with one Z tile.
            if (column % 3 == 2) {
                w = second;
                out = second_out;
                n /= 2;
                column /= 3;
            } else {
                column -= column / 3;
            }
        }
    } else if constexpr (Layout == Banks::Attention) {
        // Q includes the gate. Each bank retains its own output stride.
        if (column >= Qwen4Query / N) {
            column -= Qwen4Query / N;
            const bool value = column >= Qwen4KeyValue / N;
            w = value ? third : second;
            out = value ? third_out : second_out;
            n = Qwen4KeyValue;
            column %= Qwen4KeyValue / N;
        }
    }
    const int col0 = column * N;
    const int t = threadIdx.x, warp_col = (t / 32) * 16;
    mma::fragment<mma::accumulator, 16, 16, 16, float> sum[M / 16];
    #pragma unroll
    for (auto& tile : sum) mma::fill_fragment(tile, 0.f);
    stage<M, N, K, Pitch>(input[0], weights[0], a, w, row0, col0, 0, m, k, n);
    for (int start = 0, buf = 0; start < k; start += K, buf ^= 1) {
        if (start + K < k) {
            stage<M, N, K, Pitch>(input[buf ^ 1], weights[buf ^ 1], a, w, row0, col0, start + K, m, k, n);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        // Keep exactly the original sequence of FP32 tensor-core accumulations.
        #pragma unroll
        for (int c = 0; c < K; c += 16) {
            if (start + c >= k) break;
            mma::fragment<mma::matrix_b, 16, 16, 16, Word, mma::col_major> qb;
            mma::load_matrix_sync(qb, weights[buf] + warp_col * Pitch + c, Pitch);
            #pragma unroll
            for (int tile = 0; tile < M / 16; ++tile) {
                mma::fragment<mma::matrix_a, 16, 16, 16, Word, mma::row_major> qa;
                mma::load_matrix_sync(qa, input[buf] + tile * 16 * Pitch + c, Pitch);
                mma::mma_sync(sum[tile], qa, qb, sum[tile]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int tile = 0; tile < M / 16; ++tile)
        mma::store_matrix_sync(result + tile * 16 * N + warp_col, sum[tile], N, mma::mem_row_major);
    __syncthreads();
    for (int i = t; i < M * N; i += 2 * N) {
        const int r = row0 + i / N, c = col0 + i % N;
        if (r < m && c < n) {
            if (gate_out) gate_out[size_t(r) * n + c] = result[i];
            else out[size_t(r) * n + c] = Out(result[i]);
        }
    }
}

template<int N, int K, int Skew, int ShortK = K, int LongK = K, typename Word, typename Out>
int launch(cudaStream_t stream, const Word* a, const Word* w, Out* out, int m, int k, int n) {
    if (m <= 16) {
        const dim3 grid((n + N - 1) / N, (m + 15) / 16);
        project<16, N, K, Skew, ShortK><<<grid, 2 * N, 0, stream>>>(a, w, out, m, k, n);
    } else {
        const dim3 grid((n + N - 1) / N, (m + 31) / 32);
        project<32, N, K, Skew, LongK><<<grid, 2 * N, 0, stream>>>(a, w, out, m, k, n);
    }
    return cudaPeekAtLastError();
}

// Give each warp two input and two weight fragments per K slice.
// The four accumulators still visit the same 16-wide K slices in order.
template<int M, int N, int K, typename Word, typename Out, int CompleteWidth = 0>
__device__ __forceinline__ void project_wide_tile(const Word* a, const Word* w,
        Out* out, int m, int k, int n, int row0, int col0) {
    static_assert(CompleteWidth % K == 0);
    if constexpr (CompleteWidth) k = CompleteWidth;
    constexpr int Pitch = K + 8, Threads = 2 * N, WarpCols = N / 32, RowParts = M / 32;
    constexpr int InBytes = 2 * (M + N) * Pitch * sizeof(Word), OutBytes = M * N * sizeof(float);
    __shared__ __align__(32) unsigned char storage[InBytes > OutBytes ? InBytes : OutBytes];
    auto* input = reinterpret_cast<Word*>(storage);
    auto* weights = input + 2 * M * Pitch;
    const int t = threadIdx.x, warp = t / 32;
    const int warp_row = warp / WarpCols * (M / 2), warp_col = warp % WarpCols * 32;
    mma::fragment<mma::accumulator, 16, 16, 16, float> sum[RowParts][2];
    #pragma unroll
    for (auto& row : sum)
        for (auto& tile : row) mma::fill_fragment(tile, 0.f);
    stage<M, N, K, Pitch, CompleteWidth>(input, weights, a, w, row0, col0, 0, m, k, n);
    for (int start = 0, buf = 0; start < k; start += K, buf ^= 1) {
        if (start + K < k) {
            stage<M, N, K, Pitch, CompleteWidth>(input + (buf ^ 1) * M * Pitch,
                weights + (buf ^ 1) * N * Pitch, a, w, row0, col0, start + K, m, k, n);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        #pragma unroll
        for (int c = 0; c < K; c += 16) {
            if constexpr (!CompleteWidth) {
                if (start + c >= k) break;
            }
            mma::fragment<mma::matrix_b, 16, 16, 16, Word, mma::col_major> qb[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                mma::load_matrix_sync(qb[j], weights + (buf * N + warp_col + j * 16) * Pitch + c, Pitch);
            #pragma unroll
            for (int i = 0; i < RowParts; ++i) {
                mma::fragment<mma::matrix_a, 16, 16, 16, Word, mma::row_major> qa;
                mma::load_matrix_sync(qa, input + (buf * M + warp_row + i * 16) * Pitch + c, Pitch);
                #pragma unroll
                for (int j = 0; j < 2; ++j) mma::mma_sync(sum[i][j], qa, qb[j], sum[i][j]);
            }
        }
        __syncthreads();
    }
    // Reuse the input storage after the last K slice finishes.
    auto* result = reinterpret_cast<float*>(storage);
    #pragma unroll
    for (int i = 0; i < RowParts; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            mma::store_matrix_sync(result + (warp_row + i * 16) * N + warp_col + j * 16,
                sum[i][j], N, mma::mem_row_major);
    }
    __syncthreads();
    for (int i = t; i < M * N; i += Threads) {
        const int r = row0 + i / N, c = col0 + i % N;
        if (CompleteWidth || (r < m && c < n)) out[size_t(r) * n + c] = Out(result[i]);
    }
}

// Eight successive rows use separate banks for each 16-byte vector.
template<int K>
__device__ __forceinline__ int shared_col(int r, int c) {
    constexpr int vectors = K / Vector;
    static_assert(vectors == 8);
    return Vector * (c / Vector ^ (r & (vectors - 1)));
}

template<int Rows, int K, int Width>
__device__ __forceinline__ void stage_swizzled(half* dest, const half* src, int row, int first) {
    for (int i = Vector * threadIdx.x; i < Rows * K; i += Vector * 128) {
        const int r = i / K, c = i % K;
        copy_complete(dest + r * K + shared_col<K>(r, c),
            src + size_t(row + r) * Width + first + c);
    }
}

// Each warp retains its 64x32 output tile and visits K16 slices in order.
struct TensorWords { unsigned x, y, z, w; };

__device__ __forceinline__ TensorWords load_tensor_words(const half* row) {
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(row));
    TensorWords r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(address) : "memory");
    return r;
}

__device__ __forceinline__ void tensor_product(
    float (&sum)[4], TensorWords a, unsigned b0, unsigned b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void store_pair(float* out, float a, float b) {
    *reinterpret_cast<float2*>(out) = make_float2(a, b);
}

__device__ __forceinline__ void store_pair(half* out, float a, float b) {
    *reinterpret_cast<half2*>(out) = __floats2half2_rn(a, b);
}

template<int M, int N, int K, int Width, typename Out>
__device__ __forceinline__ void project_register_tile(const half* a, const half* w,
        Out* out, int n, int row0, int col0) {
    static_assert(M == 128 && N == 64 && K == 64 && Width > 0 && Width % K == 0);
    constexpr int Pitch = K, RowParts = M / 32;
    __shared__ __align__(32) half input[2][M * Pitch], weights[2][N * Pitch];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int warp_row = warp / 2 * (M / 2), warp_col = warp % 2 * 32;
    const int ar = warp_row + lane % 16, ac = 8 * (lane / 16);
    const int br = warp_col + 8 * (lane / 16) + lane % 8, bc = 8 * (lane / 8 % 2);
    float sum[RowParts][4][4] = {};
    auto issue = [&](int buf, int first) {
        stage_swizzled<M, K, Width>(input[buf], a, row0, first);
        stage_swizzled<N, K, Width>(weights[buf], w, col0, first);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    issue(0, 0);
    for (int start = 0, buf = 0; start < Width; start += K, buf ^= 1) {
        if (start + K < Width) {
            issue(buf ^ 1, start + K);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < K; k += 16) {
            const int load_b = br * Pitch + shared_col<K>(br, bc + k);
            const auto b0 = load_tensor_words(weights[buf] + load_b);
            const auto b1 = load_tensor_words(weights[buf] + load_b + 16 * Pitch);
            const int load_a = ar * Pitch + shared_col<K>(ar, ac + k);
            #pragma unroll
            for (int i = 0; i < RowParts; ++i) {
                const auto regs = load_tensor_words(input[buf] + load_a + i * 16 * Pitch);
                tensor_product(sum[i][0], regs, b0.x, b0.y);
                tensor_product(sum[i][1], regs, b0.z, b0.w);
                tensor_product(sum[i][2], regs, b1.x, b1.y);
                tensor_product(sum[i][3], regs, b1.z, b1.w);
            }
        }
        __syncthreads();
    }
    const int row = row0 + warp_row + lane / 4, col = col0 + warp_col + (lane % 4) * 2;
    #pragma unroll
    for (int i = 0; i < RowParts; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto* dst = out + size_t(row + 16 * i) * n + col + 8 * j;
            const auto& values = sum[i][j];
            store_pair(dst, values[0], values[1]);
            store_pair(dst + 8 * n, values[2], values[3]);
        }
    }
}

template<int M, int N, int K, typename Word, typename Out, int RowGroup = 1, int CompleteWidth = 0, bool RegisterOutput = false>
__global__ void project_wide(const Word* a, const Word* w, Out* out, int m, int k, int n) {
    int row_tile = blockIdx.y, col_tile = blockIdx.x;
    if constexpr (RowGroup > 1) {
        // Visit neighboring row tiles together so they can reuse the same weights in L2.
        const int m_tiles = (m + M - 1) / M, n_tiles = (n + N - 1) / N;
        const int start = int(blockIdx.x) / (RowGroup * n_tiles) * RowGroup;
        const int count = min(RowGroup, m_tiles - start);
        const int within = int(blockIdx.x) - start * n_tiles;
        if (count == RowGroup) {
            col_tile = within / RowGroup;
            row_tile = start + within % RowGroup;
        } else {
            col_tile = within / count;
            row_tile = start + within % count;
        }
    }
    if constexpr (RegisterOutput) {
        project_register_tile<M, N, K, CompleteWidth>(a, w, out, n, row_tile * M, col_tile * N);
    } else {
        project_wide_tile<M, N, K, Word, Out, CompleteWidth>(a, w, out, m, k, n, row_tile * M, col_tile * N);
    }
}

constexpr int Qwen4RouterWidth = 2048, Qwen4Experts = 256;

template<int M, int N, int K>
__global__ void project_prefill_router(const half* a, const half* router, const half* gate,
        float* scores, float* gate_score, int rows) {
    // The last tile writes the shared expert's scalar gate separately.
    const bool scalar = blockIdx.x == Qwen4Experts / N;
    project_wide_tile<M, N, K>(a, scalar ? gate : router, scalar ? gate_score : scores,
        rows, Qwen4RouterWidth, scalar ? 1 : Qwen4Experts,
        blockIdx.y * M, scalar ? 0 : blockIdx.x * N);
}

template<int M, int N, int K>
int launch_prefill_router(cudaStream_t stream, const half* a, const half* router, const half* gate,
        float* scores, float* gate_score, int rows) {
    const dim3 grid(Qwen4Experts / N + 1, (rows + M - 1) / M);
    project_prefill_router<M, N, K><<<grid, 2 * N, 0, stream>>>(
        a, router, gate, scores, gate_score, rows);
    return cudaPeekAtLastError();
}

template<int M, int N, int K, int RowGroup = 1, int CompleteWidth = 0, bool RegisterOutput = false, typename Word>
int launch_wide(cudaStream_t stream, const Word* a, const Word* w,
        void* out, int m, int k, int n, int fp32) {
    const int mx = (m + M - 1) / M, nx = (n + N - 1) / N;
    const dim3 grid = RowGroup == 1 ? dim3(nx, mx) : dim3(nx * mx);
    if (fp32) project_wide<M, N, K, Word, float, RowGroup, CompleteWidth, RegisterOutput><<<grid, 2 * N, 0, stream>>>(a, w,
        static_cast<float*>(out), m, k, n);
    else project_wide<M, N, K, Word, Word, RowGroup, CompleteWidth, RegisterOutput><<<grid, 2 * N, 0, stream>>>(a, w,
        static_cast<Word*>(out), m, k, n);
    return cudaPeekAtLastError();
}

template<bool Tall>
int prefetch_fp16_gemm(cudaStream_t stream, const half* a, const half* w,
    void* out, int m, int k, int n, int transposed, int fp32) {
    if (!stream || !a || !w || !out || !transposed || m < 1 || m > 4096 ||
        k < 256 || k > 16384 || k % 16 || n < 48 || n > 262144)
        return cudaErrorInvalidValue;
    const bool aligned = k % 64 == 0 && n % 64 == 0;
    if constexpr (Tall) {
        // Smaller column tiles keep the narrow Qwen4 prompt projections busy.
        if (fp32 && k == 8192 && (n == 256 || n == 260) && m >= 512) {
            if (m < 1536) return launch_wide<32, 32, 128>(stream, a, w, out, m, k, n, fp32);
            return launch_wide<64, 64, 64>(stream, a, w, out, m, k, n, fp32);
        }
        if (!fp32 && k == 2048 && ((n == 512 && m >= 384) || (n == 640 && m > 80))) {
            if (m < 512 || (n == 512 && m == 512))
                return launch_wide<32, 32, 128>(stream, a, w, out, m, k, n, fp32);
            return launch_wide<64, 64, 64>(stream, a, w, out, m, k, n, fp32);
        }
        // These shapes fill every row, column and K tile.
        if (m >= 1024 && m % 128 == 0 && std::uintptr_t(out) % (fp32 ? 8 : 4) == 0) {
            if (k == 2048 && (n == 8192 || n == 4096))
                return launch_wide<128, 64, 64, 4, 2048, true>(stream, a, w, out, m, k, n, fp32);
            if (k == 256 && n == 8192)
                return launch_wide<128, 64, 64, 4, 256, true>(stream, a, w, out, m, k, n, fp32);
            if (m >= 1536 && k == 4096 && n == 2048)
                return launch_wide<128, 64, 64, 4, 4096, true>(stream, a, w, out, m, k, n, fp32);
        }
        if (m >= 512 && m % 128 == 0) {
            if (k == 2048 && (n == 8192 || n == 4096))
                return launch_wide<128, 64, 32, 4, 2048>(stream, a, w, out, m, k, n, fp32);
            if (k == 256 && n == 8192)
                return launch_wide<128, 64, 32, 4, 256>(stream, a, w, out, m, k, n, fp32);
            if (m >= 640 && k == 4096 && n == 2048)
                return launch_wide<128, 64, 32, 4, 4096>(stream, a, w, out, m, k, n, fp32);
        }
    }
    // Deeper staging reduces barriers on SM80 for the recurrent Z and output projections.
    if (m <= 32 && ((k == 2048 && n == 4096) || (k == 4096 && n == 2048)))
        return fp32 ? launch<64, 64, 8, 128, 96>(stream, a, w, static_cast<float*>(out), m, k, n)
                    : launch<64, 64, 8, 128, 96>(stream, a, w, static_cast<half*>(out), m, k, n);
    // Split medium panels into 32 rows for deep projections. The 64-row
    // tile better reuses the weights of the shallow mixer.
    if (n >= 2048 && (m <= 32 || (m < 64 && k >= 2048 && aligned)))
        return fp32 ? launch<64, 64, 8>(stream, a, w, static_cast<float*>(out), m, k, n)
                    : launch<64, 64, 8>(stream, a, w, static_cast<half*>(out), m, k, n);
    if (m > 32 && n >= 2048 && aligned)
        return launch_wide<64, 64, 64>(stream, a, w, out, m, k, n, fp32);
    if (m > 512 || k < 2048 || n > 512)
        return cudaErrorInvalidValue;
    return fp32 ? launch<32, 128, 0>(stream, a, w, static_cast<float*>(out), m, k, n)
                : launch<32, 128, 0>(stream, a, w, static_cast<half*>(out), m, k, n);
}
}

extern "C" int ampweave_prefetch_fp16_gemm(cudaStream_t stream, const half* a, const half* w,
        void* out, int m, int k, int n, int transposed, int fp32) {
    return prefetch_fp16_gemm<false>(stream, a, w, out, m, k, n, transposed, fp32);
}

extern "C" int ampweave_prefetch_fp16_gemm_sm80(cudaStream_t stream, const half* a, const half* w,
        void* out, int m, int k, int n, int transposed, int fp32) {
    return prefetch_fp16_gemm<true>(stream, a, w, out, m, k, n, transposed, fp32);
}

extern "C" int ampweave_qwen4_prefill_route_with_shared_gate(cudaStream_t stream, const half* a,
        const half* router, const half* gate, float* scores, float* gate_score, int rows) {
    if (!stream || !a || !router || !gate || !scores || !gate_score || rows < 65 || rows > 4096)
        return cudaErrorInvalidValue;
    if (rows < 1536)
        return launch_prefill_router<32, 32, 128>(stream, a, router, gate, scores, gate_score, rows);
    return launch_prefill_router<64, 64, 64>(stream, a, router, gate, scores, gate_score, rows);
}

extern "C" int ampweave_prefetch_qkv_z(cudaStream_t stream, const half* a, const half* wq,
        const half* wz, half* qkv, half* z, int rows) {
    if (!stream || !a || !wq || !wz || !qkv || !z || rows < 1 || rows > 32)
        return cudaErrorInvalidValue;
    constexpr int Qkv = 8192, Z = 4096, Width = 2048, Grid = (Qkv + Z) / 64;
    if (rows <= 16)
        project<16, 64, 64, 8, 64, half, half, Banks::Recurrent><<<Grid, 128, 0, stream>>>(
            a, wq, qkv, rows, Width, Qkv, wz, z);
    else
        project<32, 64, 64, 8, 64, half, half, Banks::Recurrent><<<Grid, 128, 0, stream>>>(
            a, wq, qkv, rows, Width, Qkv, wz, z);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_prefetch_qwen4_attention_inputs(cudaStream_t stream, const half* a,
        const half* wq, const half* wk, const half* wv, half* q, half* k, half* v, int rows) {
    if (!stream || !a || !wq || !wk || !wv || !q || !k || !v || rows < 1 || rows > 32)
        return cudaErrorInvalidValue;
    constexpr int Width = 2048, Grid = (Qwen4Query + 2 * Qwen4KeyValue) / 64;
    if (rows <= 16)
        project<16, 64, 64, 8, 64, half, half, Banks::Attention><<<Grid, 128, 0, stream>>>(
            a, wq, q, rows, Width, Qwen4Query, wk, k, wv, v);
    else
        project<32, 64, 64, 8, 64, half, half, Banks::Attention><<<Grid, 128, 0, stream>>>(
            a, wq, q, rows, Width, Qwen4Query, wk, k, wv, v);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_prefetch_bf16_gemm(cudaStream_t stream, const __nv_bfloat16* a,
        const __nv_bfloat16* w, void* out, int m, int k, int n, int fp32) {
    // Keep smaller tiles where a wider tile would leave too few blocks.
    if (m >= 128 && k >= 2048 && n >= 3072 && k % 64 == 0 && n % 64 == 0)
        return launch_wide<64, 64, 64>(stream, a, w, out, m, k, n, fp32);
    // Narrow outputs benefit from more blocks. The wider tile reuses A for
    // more columns. Skew both shared operands to spread matrix loads across banks.
    if (n <= 1024)
        return fp32 ? launch<32, 128, 8>(stream, a, w, static_cast<float*>(out), m, k, n)
                    : launch<32, 128, 8>(stream, a, w, static_cast<__nv_bfloat16*>(out), m, k, n);
    return fp32 ? launch<64, 64, 8>(stream, a, w, static_cast<float*>(out), m, k, n)
                : launch<64, 64, 8>(stream, a, w, static_cast<__nv_bfloat16*>(out), m, k, n);
}


extern "C" int ampweave_qwen4_recurrent_inputs(cudaStream_t stream, const half* input,
        const half* wq, const half* wz, const half* wa, const half* wb,
        half* qkv, half* z, float* a, float* b, int rows) {
    if (!stream || !input || !wq || !wz || !wa || !wb || !qkv || !z || !a || !b
        || rows < 1 || rows > 32)
        return cudaErrorInvalidValue;
    constexpr int Qkv = 8192, Z = 4096, Width = 2048, Grid = (Qkv + Z) / 64 + 2;
    const RecurrentGates gates{wa, wb, a, b};
    if (rows <= 16)
        project<16, 64, 64, 8, 64, half, half, Banks::RecurrentWithGates><<<Grid, 128, 0, stream>>>(
            input, wq, qkv, rows, Width, Qkv, wz, z, nullptr, nullptr, gates);
    else
        project<32, 64, 64, 8, 64, half, half, Banks::RecurrentWithGates><<<Grid, 128, 0, stream>>>(
            input, wq, qkv, rows, Width, Qkv, wz, z, nullptr, nullptr, gates);
    return cudaPeekAtLastError();
}
