#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

extern "C" int ampweave_prefetch_bf16_gemm(cudaStream_t, const __nv_bfloat16*,
        const __nv_bfloat16*, void*, int, int, int, int);

namespace {
namespace mma = nvcuda::wmma;
constexpr int N = 64, K = 64, Threads = 128, Vec = 8, Partition = 512;

// Keep every output tile's FP32 sum in registers from the first to last
// K slice. Neither padding rows nor changing the batch can change its order.
template<int M, bool Transposed, bool Aligned, typename Word, typename Out,
        bool Split = false, bool MixStreams = false>
__global__ void gemm(const Word* a, const Word* w, Out* out, int rows, int width, int columns,
        int weight_pitch, size_t input_stride, size_t weight_stride, size_t output_stride,
        const half* normalized = nullptr) {
    constexpr int WarpN = 16, Streams = N / WarpN;
    static_assert(!MixStreams || (Transposed && !Split && Streams == 4));
    __shared__ __align__(32) Word inputs[M * K];
    __shared__ __align__(32) Word weights[K * N];
    __shared__ __align__(32) float values[M * N];
    const int t = threadIdx.x;
    const int row0 = blockIdx.y * M, col0 = blockIdx.x * (MixStreams ? WarpN : N);
    const int warp_col = (t / 32) * WarpN;
    const int hidden = columns / Streams;
    mma::fragment<mma::accumulator, 16, 16, 16, float> sum[M / 16];
    #pragma unroll
    for (auto& tile : sum) mma::fill_fragment(tile, 0.f);
    const int begin = Split ? int(blockIdx.z) * Partition : 0;
    const int end = Split ? min(width, begin + Partition) : width;
    if constexpr (Split) {
        out += size_t(blockIdx.z) * rows * columns;
    } else {
        a += size_t(blockIdx.z) * input_stride;
        w += size_t(blockIdx.z) * weight_stride;
        out += size_t(blockIdx.z) * output_stride;
    }
    for (int start = begin; start < end; start += K) {
        for (int i = Vec * t; i < M * K; i += Vec * Threads) {
            const int row = row0 + i / K, k = start + i % K;
            const auto pack = row < rows && k < width
                ? *reinterpret_cast<const uint4*>(a + size_t(row) * width + k)
                : uint4{};
            *reinterpret_cast<uint4*>(inputs + i) = pack;
        }
        if constexpr (Transposed) {
            for (int i = Vec * t; i < K * N; i += Vec * Threads) {
                const int lane_col = i / K, k = start + i % K;
                const int col = MixStreams
                    ? col0 + lane_col % WarpN + lane_col / WarpN * hidden
                    : col0 + lane_col;
                const auto pack = col < columns && k < width
                    ? *reinterpret_cast<const uint4*>(w + size_t(col) * weight_pitch + k)
                    : uint4{};
                *reinterpret_cast<uint4*>(weights + i) = pack;
            }
        } else if constexpr (Aligned) {
            for (int i = Vec * t; i < K * N; i += Vec * Threads) {
                const int k = start + i / N, col = col0 + i % N;
                const auto pack = col < columns && k < width
                    ? *reinterpret_cast<const uint4*>(w + size_t(k) * weight_pitch + col)
                    : uint4{};
                *reinterpret_cast<uint4*>(weights + i) = pack;
            }
        } else {
            for (int i = t; i < K * N; i += Threads) {
                const int k = start + i / N, col = col0 + i % N;
                weights[i] = col < columns && k < width
                    ? w[size_t(k) * weight_pitch + col] : Word(0.f);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < K; k += 16) {
            if (start + k >= width) break;
            using BLayout = std::conditional_t<Transposed, mma::col_major, mma::row_major>;
            mma::fragment<mma::matrix_b, 16, 16, 16, Word, BLayout> qb;
            if constexpr (Transposed)
                mma::load_matrix_sync(qb, weights + warp_col * K + k, K);
            else
                mma::load_matrix_sync(qb, weights + k * N + warp_col, N);
            #pragma unroll
            for (int tile = 0; tile < M / 16; ++tile) {
                mma::fragment<mma::matrix_a, 16, 16, 16, Word, mma::row_major> qa;
                mma::load_matrix_sync(qa, inputs + tile * 16 * K + k, K);
                mma::mma_sync(sum[tile], qa, qb, sum[tile]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int tile = 0; tile < M / 16; ++tile)
        mma::store_matrix_sync(values + tile * 16 * N + warp_col, sum[tile], N, mma::mem_row_major);
    __syncthreads();
    if constexpr (MixStreams) {
        // Each warp produced one stream for the same 16 output features.
        // Consume all four FP32 tiles in their original stream order.
        for (int i = t; i < M * WarpN; i += Threads) {
            const int local_row = i / WarpN, c = i % WarpN;
            const int row = row0 + local_row, col = col0 + c;
            if (row >= rows) break;
            float mixed = 0.f;
            #pragma unroll
            for (int h = 0; h < Streams; ++h) {
                const float x = values[local_row * N + h * WarpN + c];
                const float gate =
                    x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x));
                const size_t at = size_t(row) * columns + h * hidden + col;
                mixed = fmaf(gate, __half2float(normalized[at]), mixed);
            }
            out[size_t(row) * hidden + col] = Out(mixed / Streams);
        }
    } else {
        for (int i = t; i < M * N; i += Threads) {
            const int row = row0 + i / N, col = col0 + i % N;
            if (row < rows && col < columns)
                out[size_t(row) * columns + col] = Out(values[i]);
        }
    }
}

template<int M, typename Word, typename Out>
int dispatch(cudaStream_t stream, const Word* a, const Word* w, Out* out,
        int rows, int width, int columns, bool transposed,
        int batches, size_t input_stride, size_t weight_stride, size_t output_stride,
        int weight_pitch) {
    const dim3 grid((columns + N - 1) / N, (rows + M - 1) / M, batches);
    if (transposed) gemm<M, true, true><<<grid, Threads, 0, stream>>>(a, w, out, rows, width, columns,
        weight_pitch, input_stride, weight_stride, output_stride);
    else if (columns % Vec == 0 && weight_pitch % Vec == 0)
        gemm<M, false, true><<<grid, Threads, 0, stream>>>(a, w, out, rows, width, columns,
            weight_pitch, input_stride, weight_stride, output_stride);
    else gemm<M, false, false><<<grid, Threads, 0, stream>>>(a, w, out, rows, width, columns,
            weight_pitch, input_stride, weight_stride, output_stride);
    return cudaPeekAtLastError();
}

template<typename Word, typename Out>
int dispatch_rows(cudaStream_t stream, const Word* a, const Word* w, Out* out,
        int rows, int width, int columns, bool transposed, int batches = 1,
        size_t input_stride = 0, size_t weight_stride = 0, size_t output_stride = 0,
        int weight_pitch = 0) {
    if (!weight_pitch) weight_pitch = transposed ? width : columns;
    // Small batches keep the 16-row grid; wider batches share loaded weights
    // between two row fragments without changing either fragment's K order.
    if (rows <= 16) return dispatch<16>(stream, a, w, out, rows, width, columns, transposed,
        batches, input_stride, weight_stride, output_stride, weight_pitch);
    return dispatch<32>(stream, a, w, out, rows, width, columns, transposed,
        batches, input_stride, weight_stride, output_stride, weight_pitch);
}

template<typename Out>
__global__ void fold_partitions(const float* partial, Out* out, int words, int splits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    float sum = partial[i];
    for (int s = 1; s < splits; ++s) sum += partial[size_t(s) * words + i];
    out[i] = Out(sum);
}

template<typename Out>
int dispatch_partitions(cudaStream_t stream, const half* a, const half* w, Out* out,
    float* partial, size_t scratch_words, int rows, int width, int columns) {
    const int splits = (width + Partition - 1) / Partition;
    const size_t available = scratch_words / (columns * splits);
    if (available == 0) return cudaErrorInvalidValue;
    const int panel = available < size_t(rows) ? int(available) : rows;
    for (int start = 0; start < rows; start += panel) {
        const int m = min(panel, rows - start);
        const int tile = m <= 16 ? 16 : 32;
        const dim3 grid((columns + N - 1) / N, (m + tile - 1) / tile, splits);
        const auto* x = a + size_t(start) * width;
        if (tile == 16) gemm<16, true, true, half, float, true><<<grid, Threads, 0, stream>>>(x, w, partial, m, width, columns, width, 0, 0, 0);
        else gemm<32, true, true, half, float, true><<<grid, Threads, 0, stream>>>(x, w, partial, m, width, columns, width, 0, 0, 0);
        auto code = cudaPeekAtLastError();
        if (code != cudaSuccess) return code;
        const int words = m * columns;
        fold_partitions<<<(words + Threads - 1) / Threads, Threads, 0, stream>>>(
            partial, out + size_t(start) * columns, words, splits);
        code = cudaPeekAtLastError();
        if (code != cudaSuccess) return code;
    }
    return cudaSuccess;
}
}

extern "C" int ampweave_stable_fp16_gemm(cudaStream_t stream, const half* a, const half* w,
        void* out, int rows, int width, int columns, int transposed, int fp32) {
    if (!stream || !a || !w || !out || rows < 1 || rows > 65536 || width < 16 || width % 16 ||
        width > 262144 || columns < 1 || columns > 262144) return cudaErrorInvalidValue;
    return fp32 ? dispatch_rows(stream, a, w, static_cast<float*>(out), rows, width, columns, transposed)
                : dispatch_rows(stream, a, w, static_cast<half*>(out), rows, width, columns, transposed);
}

extern "C" int ampweave_flash_next_residual_mix_fixed(cudaStream_t stream, const half* a,
        const half* w, const half* normalized, half* out, int rows, int rank, int hidden) {
    if (!stream || !a || !w || !normalized || !out || rows < 1 || rows > 65536 ||
            rank < 16 || rank > 262144 || rank % 16 || hidden < 16 || hidden > 65536 ||
            hidden % 16) return cudaErrorInvalidValue;
    const int columns = 4 * hidden;
    const dim3 grid(hidden / 16, rows <= 16 ? 1 : (rows + 31) / 32);
    if (rows <= 16)
        gemm<16, true, true, half, half, false, true><<<grid, Threads, 0, stream>>>(
            a, w, out, rows, rank, columns, rank, 0, 0, 0, normalized);
    else
        gemm<32, true, true, half, half, false, true><<<grid, Threads, 0, stream>>>(
            a, w, out, rows, rank, columns, rank, 0, 0, 0, normalized);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_stable_bf16_gemm(cudaStream_t stream, const __nv_bfloat16* a,
        const __nv_bfloat16* w, void* out, int rows, int width, int columns, int transposed, int fp32,
        int batches, size_t input_stride, size_t weight_stride, size_t output_stride) {
    if (!stream || !a || !w || !out || rows < 1 || rows > 65536 || width < 16 || width % 16 ||
        width > 262144 || columns < 1 || columns > 262144 || batches < 1 || batches > 65535)
        return cudaErrorInvalidValue;
    if (batches == 1 && transposed && width >= 1024 && columns >= 512)
        return ampweave_prefetch_bf16_gemm(stream, a, w, out, rows, width, columns, fp32);
    return fp32 ? dispatch_rows(stream, a, w, static_cast<float*>(out), rows, width, columns, transposed,
                      batches, input_stride, weight_stride, output_stride)
                : dispatch_rows(stream, a, w, static_cast<__nv_bfloat16*>(out), rows, width, columns, transposed,
                      batches, input_stride, weight_stride, output_stride);
}

extern "C" int ampweave_stable_fp16_batched_f32(cudaStream_t stream, const half* a,
        const half* w, float* out, int rows, int width, int columns, int weight_pitch,
        bool transposed, int batches, size_t input_stride, size_t weight_stride,
        size_t output_stride) {
    if (!stream || !a || !w || !out || rows < 1 || rows > 65536 || width < 16 ||
        width % 16 || width > 262144 || columns < 1 || columns > 262144 ||
        weight_pitch < (transposed ? width : columns) ||
        (transposed && weight_pitch % Vec) || batches < 1 || batches > 65535)
        return cudaErrorInvalidValue;
    return dispatch_rows(stream, a, w, out, rows, width, columns, transposed, batches,
        input_stride, weight_stride, output_stride, weight_pitch);
}

extern "C" int ampweave_partitioned_fp16_gemm(cudaStream_t stream, const half* a, const half* w,
    void* out, float* partial, size_t scratch_words, int rows, int width, int columns, int fp32) {
    if (!stream || !a || !w || !out || !partial || rows < 1 || rows > 65536 ||
        width < 2048 || width > 16384 || width % 16 || columns < 48 || columns > 512)
        return cudaErrorInvalidValue;
    return fp32 ? dispatch_partitions(stream, a, w, static_cast<float*>(out), partial, scratch_words, rows, width, columns)
                : dispatch_partitions(stream, a, w, static_cast<half*>(out), partial, scratch_words, rows, width, columns);
}
