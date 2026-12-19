#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_sec_crypto.h"

#include <math.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PHASE_SEC_HAS_NEON 1
#endif

static inline uint32_t load32_le(const uint8_t *p) {
    return ((uint32_t)p[0])
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline void store32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t rotl32(uint32_t v, int c) {
    return (v << c) | (v >> (32 - c));
}

bool phase_ct_eq(const uint8_t *a, const uint8_t *b, size_t n) {
    if (n == 0u) return true;
    if (a == NULL || b == NULL) return false;
    volatile uint8_t diff = 0u;
    for (size_t i = 0u; i < n; ++i) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u;
}

uint64_t phase_ct_select_u64(uint64_t cond_nonzero, uint64_t a, uint64_t b) {
    uint64_t mask = (uint64_t)(-(int64_t)(cond_nonzero != 0ULL));
    return (a & mask) | (b & ~mask);
}

void phase_ct_zero(void *buf, size_t n) {
    if (buf == NULL || n == 0u) return;
    volatile uint8_t *p = (volatile uint8_t *)buf;
    for (size_t i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

#define QR(x, a, b, c, d) do { \
    x[a] += x[b]; x[d] ^= x[a]; x[d] = rotl32(x[d], 16); \
    x[c] += x[d]; x[b] ^= x[c]; x[b] = rotl32(x[b], 12); \
    x[a] += x[b]; x[d] ^= x[a]; x[d] = rotl32(x[d], 8);  \
    x[c] += x[d]; x[b] ^= x[c]; x[b] = rotl32(x[b], 7);  \
} while (0)

static void chacha20_block(const uint32_t state[16], uint8_t out[64]) {
    uint32_t x[16];
    memcpy(x, state, sizeof(x));
    for (int i = 0; i < 10; ++i) {
        QR(x, 0, 4,  8, 12);
        QR(x, 1, 5,  9, 13);
        QR(x, 2, 6, 10, 14);
        QR(x, 3, 7, 11, 15);
        QR(x, 0, 5, 10, 15);
        QR(x, 1, 6, 11, 12);
        QR(x, 2, 7,  8, 13);
        QR(x, 3, 4,  9, 14);
    }
    for (int i = 0; i < 16; ++i) {
        store32_le(out + (size_t)i * 4u, x[i] + state[i]);
    }
}

#if defined(PHASE_SEC_HAS_NEON)
#define ROTL32Q(v, c) vorrq_u32(vshlq_n_u32((v), (c)), vshrq_n_u32((v), 32 - (c)))
#define ROTL32Q_16(v) vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(v)))

#define QR_NEON(v, a, b, c, d) do { \
    v[a] = vaddq_u32(v[a], v[b]); v[d] = veorq_u32(v[d], v[a]); v[d] = ROTL32Q_16(v[d]); \
    v[c] = vaddq_u32(v[c], v[d]); v[b] = veorq_u32(v[b], v[c]); v[b] = ROTL32Q(v[b], 12); \
    v[a] = vaddq_u32(v[a], v[b]); v[d] = veorq_u32(v[d], v[a]); v[d] = ROTL32Q(v[d], 8);  \
    v[c] = vaddq_u32(v[c], v[d]); v[b] = veorq_u32(v[b], v[c]); v[b] = ROTL32Q(v[b], 7);  \
} while (0)

/* Branchless, constant-time 4-block parallel ChaCha20 (256 bytes/iter). */
static void chacha20_xor_4blocks_neon(
    const uint32_t state[16],
    const uint8_t *in,
    uint8_t *out
) {
    uint32x4_t init[16];
    uint32x4_t v[16];
    for (int i = 0; i < 16; ++i) {
        init[i] = vdupq_n_u32(state[i]);
    }
    const uint32_t ctrs[4] = {
        state[12], state[12] + 1u, state[12] + 2u, state[12] + 3u
    };
    init[12] = vld1q_u32(ctrs);
    for (int i = 0; i < 16; ++i) {
        v[i] = init[i];
    }
    for (int r = 0; r < 10; ++r) {
        QR_NEON(v, 0, 4,  8, 12);
        QR_NEON(v, 1, 5,  9, 13);
        QR_NEON(v, 2, 6, 10, 14);
        QR_NEON(v, 3, 7, 11, 15);
        QR_NEON(v, 0, 5, 10, 15);
        QR_NEON(v, 1, 6, 11, 12);
        QR_NEON(v, 2, 7,  8, 13);
        QR_NEON(v, 3, 4,  9, 14);
    }
    for (int i = 0; i < 16; ++i) {
        v[i] = vaddq_u32(v[i], init[i]);
    }
    uint32_t tmp[16];
    for (int g = 0; g < 4; ++g) {
        int k = g * 4;
        uint32x4x4_t q = {{ v[k], v[k + 1], v[k + 2], v[k + 3] }};
        vst4q_u32(tmp, q);
        for (int b = 0; b < 4; ++b) {
            size_t off = (size_t)b * 64u + (size_t)g * 16u;
            uint8x16_t ks = vreinterpretq_u8_u32(vld1q_u32(tmp + (size_t)b * 4u));
            vst1q_u8(out + off, veorq_u8(vld1q_u8(in + off), ks));
        }
    }
    phase_ct_zero(tmp, sizeof(tmp));
}
#endif

void phase_chacha20_xor(
    const uint8_t key[32],
    const uint8_t nonce[12],
    uint32_t counter,
    const uint8_t *in,
    uint8_t *out,
    size_t len
) {
    uint32_t state[16];
    state[0] = 0x61707865u;
    state[1] = 0x3320646eu;
    state[2] = 0x79622d32u;
    state[3] = 0x6b206574u;
    for (int i = 0; i < 8; ++i) {
        state[4 + i] = load32_le(key + (size_t)i * 4u);
    }
    state[12] = counter;
    state[13] = load32_le(nonce);
    state[14] = load32_le(nonce + 4);
    state[15] = load32_le(nonce + 8);

    size_t pos = 0u;
#if defined(PHASE_SEC_HAS_NEON)
    while (len - pos >= 256u) {
        chacha20_xor_4blocks_neon(state, in + pos, out + pos);
        state[12] += 4u;
        pos += 256u;
    }
#endif
    uint8_t ks[64];
    while (pos < len) {
        chacha20_block(state, ks);
        size_t chunk = (len - pos < 64u) ? (len - pos) : 64u;
        for (size_t i = 0u; i < chunk; ++i) {
            out[pos + i] = (uint8_t)(in[pos + i] ^ ks[i]);
        }
        state[12] += 1u;
        pos += chunk;
    }
    phase_ct_zero(ks, sizeof(ks));
    phase_ct_zero(state, sizeof(state));
}

bool phase_add_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (out == NULL) return false;
    return !__builtin_add_overflow(a, b, out);
}

bool phase_mul_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (out == NULL) return false;
    return !__builtin_mul_overflow(a, b, out);
}

bool phase_f32_finite_checked(float v) {
    return isfinite(v) != 0;
}

phase_cap_token_t phase_cap_mint(uint32_t rights, uint64_t scope_hash) {
    phase_cap_token_t cap;
    cap.rights = rights;
    cap.generation = 1u;
    cap.scope_hash = scope_hash;
    return cap;
}

bool phase_cap_attenuate(phase_cap_token_t *cap, uint32_t keep_mask, uint32_t requested_rights) {
    if (cap == NULL) return false;
    uint32_t next = requested_rights & keep_mask;
    /* Monotonic attenuation: cannot grant any right not already held */
    if ((next & ~cap->rights) != 0u) return false;
    cap->rights = next;
    cap->generation += 1u;
    return true;
}

bool phase_cap_check(const phase_cap_token_t *cap, uint32_t required_rights, uint64_t scope_hash) {
    if (cap == NULL) return false;
    if (cap->scope_hash != scope_hash) return false;
    return (cap->rights & required_rights) == required_rights;
}

/* 5. RFC 8439 Poly1305 (public-domain 5x26-bit radix, branchless reduction, zero alloc) */
static inline uint32_t p1305_load32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline void p1305_store32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void p1305_block(
    uint32_t h[5],
    const uint32_t r[5],
    const uint32_t s[4],
    const uint8_t m[16],
    uint32_t hibit
) {
    uint32_t t0 = p1305_load32_le(m + 0);
    uint32_t t1 = p1305_load32_le(m + 4);
    uint32_t t2 = p1305_load32_le(m + 8);
    uint32_t t3 = p1305_load32_le(m + 12);

    h[0] += t0 & 0x03ffffffu;
    h[1] += ((t0 >> 26) | (t1 << 6)) & 0x03ffffffu;
    h[2] += ((t1 >> 20) | (t2 << 12)) & 0x03ffffffu;
    h[3] += ((t2 >> 14) | (t3 << 18)) & 0x03ffffffu;
    h[4] += (t3 >> 8) | hibit;

    uint64_t d0 = (uint64_t)h[0] * r[0] + (uint64_t)h[1] * s[3] + (uint64_t)h[2] * s[2] + (uint64_t)h[3] * s[1] + (uint64_t)h[4] * s[0];
    uint64_t d1 = (uint64_t)h[0] * r[1] + (uint64_t)h[1] * r[0] + (uint64_t)h[2] * s[3] + (uint64_t)h[3] * s[2] + (uint64_t)h[4] * s[1];
    uint64_t d2 = (uint64_t)h[0] * r[2] + (uint64_t)h[1] * r[1] + (uint64_t)h[2] * r[0] + (uint64_t)h[3] * s[3] + (uint64_t)h[4] * s[2];
    uint64_t d3 = (uint64_t)h[0] * r[3] + (uint64_t)h[1] * r[2] + (uint64_t)h[2] * r[1] + (uint64_t)h[3] * r[0] + (uint64_t)h[4] * s[3];
    uint64_t d4 = (uint64_t)h[0] * r[4] + (uint64_t)h[1] * r[3] + (uint64_t)h[2] * r[2] + (uint64_t)h[3] * r[1] + (uint64_t)h[4] * r[0];

    uint32_t c;
    c = (uint32_t)(d0 >> 26); h[0] = (uint32_t)d0 & 0x03ffffffu; d1 += c;
    c = (uint32_t)(d1 >> 26); h[1] = (uint32_t)d1 & 0x03ffffffu; d2 += c;
    c = (uint32_t)(d2 >> 26); h[2] = (uint32_t)d2 & 0x03ffffffu; d3 += c;
    c = (uint32_t)(d3 >> 26); h[3] = (uint32_t)d3 & 0x03ffffffu; d4 += c;
    c = (uint32_t)(d4 >> 26); h[4] = (uint32_t)d4 & 0x03ffffffu; h[0] += c * 5u;
    c = h[0] >> 26;           h[0] &= 0x03ffffffu;               h[1] += c;
}

void phase_poly1305_mac(
    const uint8_t key[32],
    const uint8_t *msg,
    size_t len,
    uint8_t tag[16]
) {
    uint32_t r[5], s[4], h[5] = {0u, 0u, 0u, 0u, 0u};
    uint32_t pad[4];

    r[0] = (p1305_load32_le(key + 0)) & 0x03ffffffu;
    r[1] = (p1305_load32_le(key + 3) >> 2) & 0x03ffff03u;
    r[2] = (p1305_load32_le(key + 6) >> 4) & 0x03ffc0ffu;
    r[3] = (p1305_load32_le(key + 9) >> 6) & 0x03f03fffu;
    r[4] = (p1305_load32_le(key + 12) >> 8) & 0x000fffffu;

    s[0] = r[1] * 5u;
    s[1] = r[2] * 5u;
    s[2] = r[3] * 5u;
    s[3] = r[4] * 5u;

    pad[0] = p1305_load32_le(key + 16);
    pad[1] = p1305_load32_le(key + 20);
    pad[2] = p1305_load32_le(key + 24);
    pad[3] = p1305_load32_le(key + 28);

    size_t off = 0u;
    while (len - off >= 16u) {
        p1305_block(h, r, s, msg + off, 1u << 24);
        off += 16u;
    }
    if (off < len) {
        uint8_t last[16] = {0};
        size_t rem = len - off;
        for (size_t i = 0; i < rem; ++i) last[i] = msg[off + i];
        last[rem] = 1u;
        p1305_block(h, r, s, last, 0u);
        phase_ct_zero(last, sizeof(last));
    }

    /* Full carry + constant-time mod (2^130 - 5) */
    uint32_t c;
    c = h[1] >> 26; h[1] &= 0x03ffffffu; h[2] += c;
    c = h[2] >> 26; h[2] &= 0x03ffffffu; h[3] += c;
    c = h[3] >> 26; h[3] &= 0x03ffffffu; h[4] += c;
    c = h[4] >> 26; h[4] &= 0x03ffffffu; h[0] += c * 5u;
    c = h[0] >> 26; h[0] &= 0x03ffffffu; h[1] += c;

    uint32_t g[5];
    g[0] = h[0] + 5u; c = g[0] >> 26; g[0] &= 0x03ffffffu;
    g[1] = h[1] + c;  c = g[1] >> 26; g[1] &= 0x03ffffffu;
    g[2] = h[2] + c;  c = g[2] >> 26; g[2] &= 0x03ffffffu;
    g[3] = h[3] + c;  c = g[3] >> 26; g[3] &= 0x03ffffffu;
    g[4] = h[4] + c - (1u << 26);

    uint32_t mask = (g[4] >> 31) - 1u;
    for (int i = 0; i < 5; ++i) {
        h[i] = (g[i] & mask) | (h[i] & ~mask);
    }

    uint32_t f0 = (h[0]) | (h[1] << 26);
    uint32_t f1 = (h[1] >> 6) | (h[2] << 20);
    uint32_t f2 = (h[2] >> 12) | (h[3] << 14);
    uint32_t f3 = (h[3] >> 18) | (h[4] << 8);

    uint64_t a;
    a = (uint64_t)f0 + pad[0];            p1305_store32_le(tag + 0,  (uint32_t)a);
    a = (uint64_t)f1 + pad[1] + (a >> 32); p1305_store32_le(tag + 4,  (uint32_t)a);
    a = (uint64_t)f2 + pad[2] + (a >> 32); p1305_store32_le(tag + 8,  (uint32_t)a);
    a = (uint64_t)f3 + pad[3] + (a >> 32); p1305_store32_le(tag + 12, (uint32_t)a);

    phase_ct_zero(r, sizeof(r));
    phase_ct_zero(s, sizeof(s));
    phase_ct_zero(h, sizeof(h));
    phase_ct_zero(pad, sizeof(pad));
}
