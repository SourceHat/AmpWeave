// FITQ 2.0, Morrowmake (FORMAT.md sections 2 and 3, CC BY 4.0).
// Host compilation exercises the same tile decoder against independent fixtures.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define AW_FQ_INLINE __host__ __device__ __forceinline__
#else
#define AW_FQ_INLINE inline
#endif

namespace fitq {
AW_FQ_INLINE uint32_t nibbles(uint32_t x) {
    return x - 15u * ((x >> 4) & 0x0f0f0f0fu);
}

// Four adjacent unsigned weights. "words" is the exact size of a 16x16 tile.
AW_FQ_INLINE uint32_t quad(const uint32_t* w, int words, int q) {
    const int v = words <= 6 ? 16 : words <= 12 ? 8 : 4;
    const int t = q / (v/4);
    const int sub = q % (v/4);
    const int len = words == 28 || words == 44 ? 24 : 32;
    const int stride = words <= 6 ? words*2 : words <= 12 ? words :
        words == 14 ? 7 : words == 20 || words == 36 ? 10 : len == 24 ? 6 : 8;
    const int wc = (256/v)*stride/32;
    // The end of this state is already inside the ring. Only the first
    // few states can cross the beginning, so no dynamic division is needed.
    const int start = (t+1)*stride - len;
    const int bit = start < 0 ? start + 32*wc : start;
    const int i = bit/32;
    const uint32_t next = w[i+1 == wc ? 0 : i+1];
#ifdef __CUDA_ARCH__
    const uint32_t s = __funnelshift_l(next,w[i],bit) >> (32-len);
#else
    const uint64_t window = (uint64_t(w[i]) << 32) | next;
    const uint32_t s = uint32_t((window << (bit%32)) >> (64-len));
#endif
    constexpr uint32_t k0[] = {0xa4b0a0d3,0x56a38bfb,0x67bc822d,0xed744423};
    constexpr uint32_t k1[] = {0xca260199,0xe0a3bae7,0x30541ca5,0x6764aa37};
    uint32_t a=s*k0[t%4], b=s*k1[t%4];
    if (v == 16) {
        if (words == 6) a -= (a>>1)&0x55555555u;
        return (a >> (2*sub)) & 0x03030303u;
    }
    if (words == 8) return (a >> (4*sub)) & 0x0f0f0f0fu;
    uint32_t base = nibbles(sub ? b : a);
    if (words == 48) base += nibbles(b);
    else if (words >= 16 && words != 24 && words != 28) base += b & 0x0f0f0f0fu;
    if (words < 24) return base;
    const uint32_t* f=w+wc;
    if (words == 24) return base + 8*((f[t/8]>>(t%8)) & 0x01010101u);
    if (words <= 36) return base + 4*((f[t/4]>>(2*(t%4))) & 0x03030303u);
    if (words == 40) {
        f += 3*(t/8);
        const int j=t%8;
        const uint32_t fine = j==6 ? ((f[0]>>6)&0x03030303u)|((f[1]>>4)&0x04040404u) :
            j==7 ? ((f[1]>>7)&0x01010101u)|((f[2]>>5)&0x06060606u) :
            (f[j/2]>>(3*(j%2)))&0x07070707u;
        return 4*base+7*fine;
    }
    return 3*base+4*((f[t/2]>>(4*(t%2)))&0x0f0f0f0fu);
}
}
#undef AW_FQ_INLINE
