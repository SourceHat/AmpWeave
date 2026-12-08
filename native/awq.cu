#include "abi.h"
#include "kernel.h"
#include "marlin_template.h"
#include "repack.cuh"

extern "C" int ampweave_marlin_repack(cudaStream_t stream, const uint32_t* in, uint32_t* out,
                                    int k, int n) {
    if (!stream || !in || !out || k <= 0 || n <= 0 || k % 128 || n % 64)
        return cudaErrorInvalidValue;
    int device, sms;
    auto err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (err != cudaSuccess) return err;
    constexpr size_t shared = marlin::repack_stages * marlin::tile_k_size *
                              marlin::tile_n_size / 2;
    marlin::awq_marlin_repack_kernel<marlin::repack_threads, 4>
        <<<sms, marlin::repack_threads, shared, stream>>>(in, out, k, n);
    return cudaPeekAtLastError();
}

template <int m_blocks, bool m8>
static cudaError_t marlin_slice(cudaStream_t stream, const int4* a, const void* w,
                               const void* s, const void* z, int4* out, void* reduce,
                               int* locks, int m, int k, int n, int sms, int shared) {
    auto kernel = marlin::Marlin<vllm::kBFloat16.id(), vllm::kU4.id(),
                                 vllm::kBFloat16.id(), vllm::kBFloat16.id(),
                                 128, m_blocks, 4, 8, m8, 4, 8, false>;
    auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
    if (err != cudaSuccess) return err;
    kernel<<<sms, 128, shared, stream>>>(
        a, static_cast<const int4*>(w), out,
        static_cast<int4*>(reduce), nullptr, static_cast<const int4*>(s), nullptr,
        static_cast<const int4*>(z), m, n, k, k, locks, false, false, true, shared);
    return cudaPeekAtLastError();
}

extern "C" int ampweave_marlin_bf16(cudaStream_t stream, const void* a, const void* w,
                                   const void* s, const void* z, void* out, void* reduce,
                                   int* locks, int m, int k, int n, int sms, int shared) {
    if (!stream || !a || !w || !s || !z || !out || !reduce || !locks ||
        m < 1 || m > 1028 || k <= 0 || n <= 0 || k % 128 || n % 64 ||
        sms <= 0 || shared < 84000)
        return cudaErrorInvalidValue;
    auto a_rows = static_cast<const int4*>(a);
    auto o_rows = static_cast<int4*>(out);
    // Marlin only accepts multiples of 64 in the part that tiles M in parallel.
    int grouped = m / 64 * 64;
    if (grouped) {
        auto err = marlin_slice<4, false>(stream, a_rows, w, s, z, o_rows, reduce,
                                         locks, grouped, k, n, sms, shared);
        if (err != cudaSuccess) return err;
        a_rows += grouped * (k / 8);
        o_rows += grouped * (n / 8);
        m -= grouped;
    }
    if (!m) return cudaSuccess;
    if (m <= 8) return marlin_slice<1, true>(stream, a_rows, w, s, z, o_rows, reduce, locks, m, k, n, sms, shared);
    if (m <= 16) return marlin_slice<1, false>(stream, a_rows, w, s, z, o_rows, reduce, locks, m, k, n, sms, shared);
    if (m <= 32) return marlin_slice<2, false>(stream, a_rows, w, s, z, o_rows, reduce, locks, m, k, n, sms, shared);
    if (m <= 48) return marlin_slice<3, false>(stream, a_rows, w, s, z, o_rows, reduce, locks, m, k, n, sms, shared);
    return marlin_slice<4, false>(stream, a_rows, w, s, z, o_rows, reduce, locks, m, k, n, sms, shared);
}
