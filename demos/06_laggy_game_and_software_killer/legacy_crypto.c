// Phase v2.5B Flagship Demo 6C — Legacy Compiled C Bitwise Crypto/Hash + Fixed-Point DSP Module
// Compiled with:
//   clang -O2 -mcpu=native -S -emit-llvm legacy_crypto.c -o legacy_crypto.ll
//   clang -O2 -mcpu=native -c legacy_crypto.c -o legacy_crypto.o
// Lifted & verified bit-exact with:
//   phasec lift legacy_crypto.ll -o lifted_crypto.ph --verify-equiv
//   phasec lift legacy_crypto.o  -o lifted_crypto_arm64.ph --verify-equiv
#include <stdint.h>

uint32_t legacy_chacha_digest(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    a += 0x61707865u;
    b += 0x3320646eu;
    c += 0x79622d32u;
    d += 0x6b206574u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        a += b; d ^= a; d = (d << 16) | (d >> 16);
        c += d; b ^= c; b = (b << 12) | (b >> 20);
        a += b; d ^= a; d = (d << 8)  | (d >> 24);
        c += d; b ^= c; b = (b << 7)  | (b >> 25);
    }
    uint32_t folded = (a ^ b) + (c ^ d);
    return __builtin_bswap32(folded) + (uint32_t)__builtin_clz(a | 1u);
}

uint32_t legacy_dsp_crc_filter(uint32_t sample, uint32_t state, uint32_t coeff) {
    uint32_t acc = sample ^ (state * 2654435761u);
    uint32_t filt = coeff | 1u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t tap = (acc * filt) + (state ^ (k * 0x9e3779b9u));
        acc = ((tap << 5) | (tap >> 27)) ^ (tap >> 11);
        if (acc & 1u) {
            acc = (acc >> 1) ^ 0xedb88320u;
        } else {
            acc = acc >> 1;
        }
        filt = (filt + 0x7feb352du) ^ (acc >> 3);
    }
    return __builtin_bswap32(acc) ^ (uint32_t)__builtin_clz(filt | 1u);
}
