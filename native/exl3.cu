#include "abi.h"
#include "quant/reconstruct.cuh"

template<int bits, int cb>
int run_had(cudaStream_t stream, const uint16_t* packed, const uint16_t* su, const uint16_t* sv,
            uint16_t* w, int k, int n) {
    reconstruct_had_kernel<bits, cb><<<dim3(n / 128, k / 128), RH_THREADS, 0, stream>>>(
        reinterpret_cast<half*>(w), packed, reinterpret_cast<const half*>(su),
        reinterpret_cast<const half*>(sv), n / 16, 0);
    return cudaPeekAtLastError();
}

extern "C" int meshify_exl3_reconstruct(cudaStream_t stream, const uint16_t* packed,
    const uint16_t* su, const uint16_t* sv, uint16_t* w, int k, int n, int bits, int codebook) {
    if (!stream || !packed || !su || !sv || !w || k < 128 || n < 128 || k % 128 || n % 128)
        return cudaErrorInvalidValue;
    if (codebook != 0) return cudaErrorNotSupported;
    if (bits == 4) return run_had<4, 0>(stream, packed, su, sv, w, k, n);
    if (bits == 6) return run_had<6, 0>(stream, packed, su, sv, w, k, n);
    return cudaErrorNotSupported;
}

extern "C" int meshify_exl3_rotated_prefix(cudaStream_t stream, const uint16_t* packed,
    uint16_t* w, int k, int n, int codebook) {
    if (!stream || !packed || !w || k < 128 || n < 128 || k % 128 || n % 128 || codebook != 0)
        return cudaErrorInvalidValue;
    reconstruct_kernel<4, 0><<<dim3(1, k / 16), 256, 0, stream>>>(
        reinterpret_cast<half*>(w), packed, n / 16, 0);
    return cudaPeekAtLastError();
}
