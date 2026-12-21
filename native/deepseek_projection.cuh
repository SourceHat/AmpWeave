#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace deepseek_projection {
// Four warps cooperate on a 64-column tile. Swizzling avoids conflicts
// when ldmatrix reads it transposed. Keep the K16 accumulation order
// and defer rounding until the entire dot product has been accumulated.
__device__ __forceinline__ void store(float* out, float a, float b) {
    *reinterpret_cast<float2*>(out) = make_float2(a, b);
}
__device__ __forceinline__ void store(half* out, float a, float b) {
    *reinterpret_cast<half2*>(out) = __floats2half2_rn(a, b);
}
template <int M, class Out> __global__ void project(const half* a, const half* w, Out* out, int m, int k, int n) {
    constexpr int N = 64, K = 64, Stages = 2;
    __shared__ __align__(128) half x[Stages][M * K], weights[Stages][K * N];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int row0 = blockIdx.y * M, col0 = blockIdx.x * N;
    a += size_t(blockIdx.z) * m * k;
    w += size_t(blockIdx.z) * k * n;
    out += size_t(blockIdx.z) * m * n;
    const int wr = warp / 2 * (M / 2), wc = warp % 2 * 32;
    auto load = [&](int buf, int first) {
#pragma unroll
        for (int i = t * 8; i < M * K; i += 128 * 8) {
            int row = i / K, c = i % K;
            auto dest = __cvta_generic_to_shared(x[buf] + row * K + (c ^ ((row * 8) % K)));
            const half* source = a + size_t(row0 + row < m ? row0 + row : 0) * k + first + c;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(unsigned(dest)),
                         "l"(source), "r"(row0 + row < m ? 16 : 0)
                         : "memory");
        }
#pragma unroll
        for (int i = t * 8; i < K * N; i += 128 * 8) {
            int row = i / N, c = i % N;
            auto dest = __cvta_generic_to_shared(weights[buf] + row * N + (c ^ ((row * 8) % N)));
            const half* source = w + size_t(first + row) * n + col0 + c;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(unsigned(dest)), "l"(source)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float sum[M / 32][4][4] = {};
#pragma unroll
    for (int i = 0; i < Stages - 1; i++)
        load(i, i * K);
    for (int first = 0, buf = 0; first < k; first += K, buf = (buf + 1) % Stages) {
        const int next = first + (Stages - 1) * K;
        if (next < k) {
            load((buf + Stages - 1) % Stages, next);
            asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 1) : "memory");
        } else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int d = 0; d < K; d += 16) {
            unsigned b[8];
#pragma unroll
            for (int t0 = 0; t0 < 2; t0++) {
                int row = d + lane % 16, c = wc + 16 * t0 + 8 * (lane / 16);
                unsigned addr = __cvta_generic_to_shared(weights[buf] + row * N + (c ^ ((row * 8) % N)));
                auto* p = b + 4 * t0;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(p[0]), "=r"(p[1]), "=r"(p[2]), "=r"(p[3])
                             : "r"(addr)
                             : "memory");
            }
#pragma unroll
            for (int i = 0; i < M / 32; i++) {
                int row = wr + 16 * i + lane % 16, c = d + 8 * (lane / 16);
                unsigned addr = __cvta_generic_to_shared(x[buf] + row * K + (c ^ ((row * 8) % K)));
                unsigned a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(addr)
                             : "memory");
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    auto& s = sum[i][j];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[2 * j]), "r"(b[2 * j + 1]));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < M / 32; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int row = row0 + wr + i * 16 + lane / 4, col = col0 + wc + j * 8 + lane % 4 * 2;
            auto& v = sum[i][j];
            if (row < m)
                store(out + size_t(row) * n + col, v[0], v[1]);
            if (row + 8 < m)
                store(out + size_t(row + 8) * n + col, v[2], v[3]);
        }
    }
}

// One output warp per 16 columns; multiple warps coalesce the loads from
// each reconstructed row. Each warp reads the same K16 input fragments.
template <int K, int Stages, class Out>
__global__ void project_short(const half *a, const half *w, Out *out, int m, int k, int n) {
    constexpr int Warps = 4, N = 16 * Warps;
    __shared__ __align__(128) half weights[Stages][K * N];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int col0 = blockIdx.x * N, row = lane / 4;
    a += size_t(blockIdx.z) * m * k;
    w += size_t(blockIdx.z) * k * n + col0;
    out += size_t(blockIdx.z) * m * n + col0 + warp * 16;
    auto load = [&](int stage, int first) {
#pragma unroll
        for (int i = threadIdx.x * 8; i < K * N; i += Warps * 32 * 8) {
            int r = i / N, c = i % N;
            unsigned dst = __cvta_generic_to_shared(weights[stage] + r * N + (c ^ ((r * 8) % N)));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(w + size_t(first + r) * n + c)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float sum[2][4] = {};
#pragma unroll
    for (int i = 0; i < Stages - 1; i++)
        load(i, i * K);
    for (int at = 0, s = 0; at < k; at += K, s = (s + 1) % Stages) {
        int next = at + (Stages - 1) * K;
        if (next < k) {
            load((s + Stages - 1) % Stages, next);
            asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 1) : "memory");
        } else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int d = 0; d < K; d += 16) {
            int r = d + lane % 16, c = warp * 16 + 8 * (lane / 16);
            unsigned src = __cvta_generic_to_shared(weights[s] + r * N + (c ^ ((r * 8) % N)));
            unsigned b[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                         : "r"(src)
                         : "memory");
            auto read = [&](int i, int j) {
                return i < m ? *reinterpret_cast<const unsigned *>(a + size_t(i) * k + at + d + lane % 4 * 2 + j)
                             : 0u;
            };
            unsigned a0 = read(row, 0), a1 = read(row + 8, 0), a2 = read(row, 8), a3 = read(row + 8, 8);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                auto &v = sum[j];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[2 * j]), "r"(b[2 * j + 1]));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int c = lane % 4 * 2 + j * 8;
        if (row < m)
            store(out + size_t(row) * n + c, sum[j][0], sum[j][1]);
        if (row + 8 < m)
            store(out + size_t(row + 8) * n + c, sum[j][2], sum[j][3]);
    }
}

template <class Out> inline cudaError_t launch(cudaStream_t stream, const half* x, const half* weights, Out* out, int m,
                          int k, int n, int groups) {
    if (m <= 8 && groups == 1 && k == 1280 && n == 32768) {
        project_short<32, 4><<<n / 64, 128, 0, stream>>>(x, weights, out, m, k, n);
    } else if (m <= 8 && groups == 1 && k == 5120 && (n == 1280 || n == 512)) {
        project_short<64, 2><<<n / 64, 128, 0, stream>>>(x, weights, out, m, k, n);
    } else if (m > 128 && (groups > 1 || n >= 16384)) {
        project<128>
            <<<dim3(n / 64, (m + 127) / 128, groups), 128, 0, stream>>>(x, weights, out, m, k, n);
    } else {
        project<64><<<dim3(n / 64, (m + 63) / 64, groups), 128, 0, stream>>>(x, weights, out, m, k, n);
    }
    return cudaPeekAtLastError();
}
} // namespace deepseek_projection
