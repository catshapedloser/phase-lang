#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_json_simd.h"

#include <string.h>

#if defined(__AVX512BW__) && defined(__AVX512F__)
#define PHASE_JSON_ISA_AVX512 1
#include <immintrin.h>
#elif defined(__AVX2__)
#define PHASE_JSON_ISA_AVX2 1
#include <immintrin.h>
#elif defined(__ARM_NEON)
#define PHASE_JSON_ISA_NEON 1
#include <arm_neon.h>
#else
#define PHASE_JSON_ISA_SCALAR 1
#endif

#if defined(__APPLE__)
#include <pthread.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#define PHASE_JSON_USE_GCD 1
#else
#include <pthread.h>
#include <unistd.h>
#define PHASE_JSON_USE_PTHREAD 1
#endif

#define PHASE_JSON_FNV1A_OFFSET 14695981039346656037ULL
#define PHASE_JSON_FNV1A_PRIME  1099511628211ULL

#define PHASE_JSON_MAX_THREADS  64u
#define PHASE_NDJSON_MAX_CHUNKS 1024u
#define PHASE_NDJSON_BASE_CHUNK (256u * 1024u)

const char *phase_json_simd_isa_name(void) {
#if defined(PHASE_JSON_ISA_AVX512)
    return "AVX-512BW/F";
#elif defined(PHASE_JSON_ISA_AVX2)
    return "AVX2";
#elif defined(PHASE_JSON_ISA_NEON)
    return "ARM64-NEON";
#else
    return "Scalar";
#endif
}

static inline uint64_t fnv1a_update_u32(uint64_t h, uint32_t v) {
    h ^= (uint64_t)(v & 0xFFu);
    h *= PHASE_JSON_FNV1A_PRIME;
    h ^= (uint64_t)((v >> 8) & 0xFFu);
    h *= PHASE_JSON_FNV1A_PRIME;
    h ^= (uint64_t)((v >> 16) & 0xFFu);
    h *= PHASE_JSON_FNV1A_PRIME;
    h ^= (uint64_t)((v >> 24) & 0xFFu);
    h *= PHASE_JSON_FNV1A_PRIME;
    return h;
}

static inline uint64_t fnv1a_update_u64(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFULL;
        h *= PHASE_JSON_FNV1A_PRIME;
    }
    return h;
}

uint64_t phase_json_fnv1a_u32(const uint32_t *data, size_t count) {
    uint64_t h = PHASE_JSON_FNV1A_OFFSET;
    if (!data) {
        return h;
    }
    for (size_t i = 0; i < count; ++i) {
        h = fnv1a_update_u32(h, data[i]);
    }
    return h;
}

/* ============================================================================
 * Kernel A helpers: simdjson-style backslash escape & prefix-XOR string masks
 * ============================================================================ */

static inline int is_json_structural_byte(uint8_t c) {
    uint8_t lc = (uint8_t)(c | 0x20u);
    return (lc == 0x7Bu) || (lc == 0x7Du) || (c == (uint8_t)':') || (c == (uint8_t)',');
}

/*
 * Computes a 64-bit mask where bit i is 1 iff byte i is preceded by an odd
 * number of consecutive backslashes (within the block + carry from previous
 * block). Updates `*prev_escaped` to 1 iff bit 64 (byte 0 of next block) is
 * escaped.
 *
 * Since a backslash ('\') is never a quote ('"'), we only need accurate
 * escape bits at positions immediately following a maximal backslash run
 * (plus bit 0 when `*prev_escaped` was 1).
 */
#if defined(PHASE_JSON_ISA_AVX512) || defined(PHASE_JSON_ISA_AVX2) || defined(PHASE_JSON_ISA_NEON)
static inline uint64_t find_escaped_quote_candidates(uint64_t backslashes, uint64_t *prev_escaped) {
    const uint64_t even_bits = 0x5555555555555555ULL;
    const uint64_t odd_bits  = 0xAAAAAAAAAAAAAAAAULL;

    uint64_t prev = *prev_escaped;
    /* If byte 0 is already escaped by previous block, a '\' at byte 0 is an
       escaped backslash and does not start a new escape run. */
    uint64_t bs = backslashes & ~prev;
    uint64_t starts = bs & ~(bs << 1);
    uint64_t even_starts = starts & even_bits;
    uint64_t odd_starts  = starts & odd_bits;

    uint64_t even_plus = bs + even_starts;
    uint64_t odd_plus  = bs + odd_starts;

    uint64_t even_ends = even_plus & ~bs;
    uint64_t odd_ends  = odd_plus & ~bs;

    /* Run starting at even s ends at odd s+L iff L is odd.
       Run starting at odd s ends at even s+L iff L is odd. */
    uint64_t escaped_ends = (even_ends & odd_bits) | (odd_ends & even_bits) | prev;

    /* Overflow past bit 63 means a run reached the end of the 64-byte block.
       From an odd start s, length L = 64 - s is odd. */
    *prev_escaped = (odd_plus < bs) ? 1ULL : 0ULL;

    return escaped_ends;
}

static inline uint64_t prefix_xor64(uint64_t x) {
    x ^= x << 1;
    x ^= x << 2;
    x ^= x << 4;
    x ^= x << 8;
    x ^= x << 16;
    x ^= x << 32;
    return x;
}

static inline size_t emit_mask_indices(
    uint64_t mask,
    uint32_t base_offset,
    uint32_t *out_indices,
    size_t out_count,
    size_t max_out
) {
    if (!out_indices || out_count >= max_out) {
        return out_count + (size_t)__builtin_popcountll(mask);
    }
    size_t avail = max_out - out_count;
    size_t n = (size_t)__builtin_popcountll(mask);
    if (n <= avail) {
        uint32_t *dst = out_indices + out_count;
        while (mask) {
            uint32_t tz = (uint32_t)__builtin_ctzll(mask);
            *dst++ = base_offset + tz;
            mask &= mask - 1ULL;
        }
        return out_count + n;
    }
    while (mask) {
        uint32_t tz = (uint32_t)__builtin_ctzll(mask);
        if (out_count < max_out) {
            out_indices[out_count] = base_offset + tz;
        }
        out_count++;
        mask &= mask - 1ULL;
    }
    return out_count;
}

static inline uint64_t hash_mask_indices(uint64_t mask, uint32_t base_offset, uint64_t h, uint64_t *tok_count) {
    while (mask) {
        uint32_t tz = (uint32_t)__builtin_ctzll(mask);
        h = fnv1a_update_u32(h, base_offset + tz);
        (*tok_count)++;
        mask &= mask - 1ULL;
    }
    return h;
}
#endif

/* ============================================================================
 * Kernel A: Scalar Reference
 * ============================================================================ */

static size_t json_index_structural_scalar_range(
    const uint8_t *buf,
    size_t start,
    size_t end,
    uint32_t *out_indices,
    size_t max_out,
    size_t out_count,
    uint64_t *in_string_io,
    uint64_t *escaped_io
) {
    uint64_t in_string = *in_string_io;
    uint64_t escaped = *escaped_io;

    for (size_t i = start; i < end; ++i) {
        uint8_t c = buf[i];
        if (escaped) {
            escaped = 0;
            continue;
        }
        if (c == (uint8_t)'\\') {
            escaped = 1;
            continue;
        }
        if (c == (uint8_t)'"') {
            if (out_indices && out_count < max_out) {
                out_indices[out_count] = (uint32_t)i;
            }
            out_count++;
            in_string ^= 1ULL;
            continue;
        }
        if (!in_string && is_json_structural_byte(c)) {
            if (out_indices && out_count < max_out) {
                out_indices[out_count] = (uint32_t)i;
            }
            out_count++;
        }
    }

    *in_string_io = in_string;
    *escaped_io = escaped;
    return out_count;
}

static void json_hash_structural_scalar_range(
    const uint8_t *buf,
    size_t start,
    size_t end,
    uint64_t *tok_count_out,
    uint64_t *hash_out
) {
    uint64_t in_string = 0;
    uint64_t escaped = 0;
    uint64_t tok_count = 0;
    uint64_t h = PHASE_JSON_FNV1A_OFFSET;

    for (size_t i = start; i < end; ++i) {
        uint8_t c = buf[i];
        if (escaped) {
            escaped = 0;
            continue;
        }
        if (c == (uint8_t)'\\') {
            escaped = 1;
            continue;
        }
        if (c == (uint8_t)'"') {
            h = fnv1a_update_u32(h, (uint32_t)i);
            tok_count++;
            in_string ^= 1ULL;
            continue;
        }
        if (!in_string && is_json_structural_byte(c)) {
            h = fnv1a_update_u32(h, (uint32_t)i);
            tok_count++;
        }
    }

    *tok_count_out = tok_count;
    *hash_out = h;
}

size_t phase_json_index_structural_ref(
    const uint8_t *buf,
    size_t len,
    uint32_t *out_indices,
    size_t max_out
) {
    if (!buf || len == 0) {
        return 0;
    }
    uint64_t in_string = 0;
    uint64_t escaped = 0;
    return json_index_structural_scalar_range(buf, 0, len, out_indices, max_out, 0, &in_string, &escaped);
}

/* ============================================================================
 * Kernel A: SIMD Block Scanners (64 bytes -> backslash, quote, structural)
 * ============================================================================ */

#if defined(PHASE_JSON_ISA_AVX512)
static inline void scan_json_block64(
    const uint8_t *p,
    uint64_t *out_bs,
    uint64_t *out_q,
    uint64_t *out_struct
) {
    __m512i v = _mm512_loadu_si512((const void *)p);
    __m512i v_lc = _mm512_or_si512(v, _mm512_set1_epi8(0x20));

    __mmask64 m_bs    = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('\\'));
    __mmask64 m_q     = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('"'));
    __mmask64 m_open  = _mm512_cmpeq_epi8_mask(v_lc, _mm512_set1_epi8(0x7B));
    __mmask64 m_close = _mm512_cmpeq_epi8_mask(v_lc, _mm512_set1_epi8(0x7D));
    __mmask64 m_colon = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(':'));
    __mmask64 m_comma = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(','));

    *out_bs = (uint64_t)m_bs;
    *out_q = (uint64_t)m_q;
    *out_struct = (uint64_t)(m_open | m_close | m_colon | m_comma);
}
#elif defined(PHASE_JSON_ISA_AVX2)
static inline void scan_json_block64(
    const uint8_t *p,
    uint64_t *out_bs,
    uint64_t *out_q,
    uint64_t *out_struct
) {
    __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)p);
    __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(p + 32));
    __m256i m20 = _mm256_set1_epi8(0x20);
    __m256i v0_lc = _mm256_or_si256(v0, m20);
    __m256i v1_lc = _mm256_or_si256(v1, m20);

    __m256i c_bs    = _mm256_set1_epi8('\\');
    __m256i c_q     = _mm256_set1_epi8('"');
    __m256i c_open  = _mm256_set1_epi8(0x7B);
    __m256i c_close = _mm256_set1_epi8(0x7D);
    __m256i c_colon = _mm256_set1_epi8(':');
    __m256i c_comma = _mm256_set1_epi8(',');

    uint32_t bs0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, c_bs));
    uint32_t bs1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, c_bs));
    uint32_t q0  = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, c_q));
    uint32_t q1  = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, c_q));

    __m256i s0 = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpeq_epi8(v0_lc, c_open), _mm256_cmpeq_epi8(v0_lc, c_close)),
        _mm256_or_si256(_mm256_cmpeq_epi8(v0, c_colon), _mm256_cmpeq_epi8(v0, c_comma))
    );
    __m256i s1 = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpeq_epi8(v1_lc, c_open), _mm256_cmpeq_epi8(v1_lc, c_close)),
        _mm256_or_si256(_mm256_cmpeq_epi8(v1, c_colon), _mm256_cmpeq_epi8(v1, c_comma))
    );
    uint32_t st0 = (uint32_t)_mm256_movemask_epi8(s0);
    uint32_t st1 = (uint32_t)_mm256_movemask_epi8(s1);

    *out_bs = (uint64_t)bs0 | ((uint64_t)bs1 << 32);
    *out_q = (uint64_t)q0 | ((uint64_t)q1 << 32);
    *out_struct = (uint64_t)st0 | ((uint64_t)st1 << 32);
}
#elif defined(PHASE_JSON_ISA_NEON)
static inline uint64_t neon_movemask64(uint8x16_t b0, uint8x16_t b1, uint8x16_t b2, uint8x16_t b3) {
    static const uint8_t bit_mask_arr[16] = {
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128
    };
    uint8x16_t bm = vld1q_u8(bit_mask_arr);
    uint8x16_t t0 = vandq_u8(b0, bm);
    uint8x16_t t1 = vandq_u8(b1, bm);
    uint8x16_t t2 = vandq_u8(b2, bm);
    uint8x16_t t3 = vandq_u8(b3, bm);

    uint8x16_t sum0 = vpaddq_u8(t0, t1);
    uint8x16_t sum1 = vpaddq_u8(t2, t3);
    sum0 = vpaddq_u8(sum0, sum1);
    sum0 = vpaddq_u8(sum0, sum0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(sum0), 0);
}

static inline void scan_json_block64(
    const uint8_t *p,
    uint64_t *out_bs,
    uint64_t *out_q,
    uint64_t *out_struct
) {
    uint8x16_t v0 = vld1q_u8(p);
    uint8x16_t v1 = vld1q_u8(p + 16);
    uint8x16_t v2 = vld1q_u8(p + 32);
    uint8x16_t v3 = vld1q_u8(p + 48);

    uint8x16_t m20 = vdupq_n_u8(0x20);
    uint8x16_t c_bs    = vdupq_n_u8('\\');
    uint8x16_t c_q     = vdupq_n_u8('"');
    uint8x16_t c_open  = vdupq_n_u8(0x7B);
    uint8x16_t c_close = vdupq_n_u8(0x7D);
    uint8x16_t c_colon = vdupq_n_u8(':');
    uint8x16_t c_comma = vdupq_n_u8(',');

    uint8x16_t bs0 = vceqq_u8(v0, c_bs);
    uint8x16_t bs1 = vceqq_u8(v1, c_bs);
    uint8x16_t bs2 = vceqq_u8(v2, c_bs);
    uint8x16_t bs3 = vceqq_u8(v3, c_bs);

    uint8x16_t q0 = vceqq_u8(v0, c_q);
    uint8x16_t q1 = vceqq_u8(v1, c_q);
    uint8x16_t q2 = vceqq_u8(v2, c_q);
    uint8x16_t q3 = vceqq_u8(v3, c_q);

    uint8x16_t l0 = vorrq_u8(v0, m20);
    uint8x16_t l1 = vorrq_u8(v1, m20);
    uint8x16_t l2 = vorrq_u8(v2, m20);
    uint8x16_t l3 = vorrq_u8(v3, m20);

    uint8x16_t s0 = vorrq_u8(vorrq_u8(vceqq_u8(l0, c_open), vceqq_u8(l0, c_close)),
                             vorrq_u8(vceqq_u8(v0, c_colon), vceqq_u8(v0, c_comma)));
    uint8x16_t s1 = vorrq_u8(vorrq_u8(vceqq_u8(l1, c_open), vceqq_u8(l1, c_close)),
                             vorrq_u8(vceqq_u8(v1, c_colon), vceqq_u8(v1, c_comma)));
    uint8x16_t s2 = vorrq_u8(vorrq_u8(vceqq_u8(l2, c_open), vceqq_u8(l2, c_close)),
                             vorrq_u8(vceqq_u8(v2, c_colon), vceqq_u8(v2, c_comma)));
    uint8x16_t s3 = vorrq_u8(vorrq_u8(vceqq_u8(l3, c_open), vceqq_u8(l3, c_close)),
                             vorrq_u8(vceqq_u8(v3, c_colon), vceqq_u8(v3, c_comma)));

    *out_bs = neon_movemask64(bs0, bs1, bs2, bs3);
    *out_q = neon_movemask64(q0, q1, q2, q3);
    *out_struct = neon_movemask64(s0, s1, s2, s3);
}
#endif

size_t phase_json_index_structural(
    const uint8_t *buf,
    size_t len,
    uint32_t *out_indices,
    size_t max_out
) {
    if (!buf || len == 0) {
        return 0;
    }
#if defined(PHASE_JSON_ISA_SCALAR)
    return phase_json_index_structural_ref(buf, len, out_indices, max_out);
#else
    uint64_t prev_escaped = 0;
    uint64_t prev_in_string = 0;
    size_t out_count = 0;
    size_t i = 0;

    while (i + 64u <= len) {
        uint64_t bs_mask = 0;
        uint64_t q_mask = 0;
        uint64_t st_mask = 0;
        scan_json_block64(buf + i, &bs_mask, &q_mask, &st_mask);

        uint64_t esc_mask = 0;
        if (bs_mask | prev_escaped) {
            esc_mask = find_escaped_quote_candidates(bs_mask, &prev_escaped);
        }
        uint64_t real_quotes = q_mask & ~esc_mask;
        uint64_t in_string = prefix_xor64(real_quotes) ^ prev_in_string;
        prev_in_string = (uint64_t)((int64_t)in_string >> 63);

        uint64_t emit_mask = (st_mask & ~in_string) | real_quotes;
        out_count = emit_mask_indices(emit_mask, (uint32_t)i, out_indices, out_count, max_out);
        i += 64u;
    }

    if (i < len) {
        uint64_t in_str_flag = prev_in_string & 1ULL;
        out_count = json_index_structural_scalar_range(
            buf, i, len, out_indices, max_out, out_count, &in_str_flag, &prev_escaped
        );
    }

    return out_count;
#endif
}

static void json_hash_structural_simd_range(
    const uint8_t *buf,
    size_t start,
    size_t end,
    uint64_t *tok_count_out,
    uint64_t *hash_out
) {
#if defined(PHASE_JSON_ISA_SCALAR)
    json_hash_structural_scalar_range(buf, start, end, tok_count_out, hash_out);
#else
    uint64_t prev_escaped = 0;
    uint64_t prev_in_string = 0;
    uint64_t tok_count = 0;
    uint64_t h = PHASE_JSON_FNV1A_OFFSET;
    size_t i = start;

    while (i + 64u <= end) {
        uint64_t bs_mask = 0;
        uint64_t q_mask = 0;
        uint64_t st_mask = 0;
        scan_json_block64(buf + i, &bs_mask, &q_mask, &st_mask);

        uint64_t esc_mask = 0;
        if (bs_mask | prev_escaped) {
            esc_mask = find_escaped_quote_candidates(bs_mask, &prev_escaped);
        }
        uint64_t real_quotes = q_mask & ~esc_mask;
        uint64_t in_string = prefix_xor64(real_quotes) ^ prev_in_string;
        prev_in_string = (uint64_t)((int64_t)in_string >> 63);

        uint64_t emit_mask = (st_mask & ~in_string) | real_quotes;
        h = hash_mask_indices(emit_mask, (uint32_t)i, h, &tok_count);
        i += 64u;
    }

    if (i < end) {
        uint64_t in_string = prev_in_string & 1ULL;
        uint64_t escaped = prev_escaped;
        for (; i < end; ++i) {
            uint8_t c = buf[i];
            if (escaped) {
                escaped = 0;
                continue;
            }
            if (c == (uint8_t)'\\') {
                escaped = 1;
                continue;
            }
            if (c == (uint8_t)'"') {
                h = fnv1a_update_u32(h, (uint32_t)i);
                tok_count++;
                in_string ^= 1ULL;
                continue;
            }
            if (!in_string && is_json_structural_byte(c)) {
                h = fnv1a_update_u32(h, (uint32_t)i);
                tok_count++;
            }
        }
    }

    *tok_count_out = tok_count;
    *hash_out = h;
#endif
}

/* ============================================================================
 * Kernel B: RFC 3629 UTF-8 Validator with SIMD ASCII Fast-Path
 * ============================================================================ */

static inline int is_cont_byte(uint8_t b) {
    return (b & 0xC0u) == 0x80u;
}

/* Validates a single multi-byte sequence starting at buf[i] (where buf[i] >= 0x80).
   Advances *idx_io to the next byte index on success and returns 1, else 0. */
static inline int utf8_validate_multibyte_step(const uint8_t *buf, size_t len, size_t *idx_io) {
    size_t i = *idx_io;
    uint8_t b0 = buf[i];

    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (i + 1u >= len) {
            return 0;
        }
        uint8_t b1 = buf[i + 1u];
        if (!is_cont_byte(b1)) {
            return 0;
        }
        *idx_io = i + 2u;
        return 1;
    }

    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (i + 2u >= len) {
            return 0;
        }
        uint8_t b1 = buf[i + 1u];
        uint8_t b2 = buf[i + 2u];
        if (!is_cont_byte(b1) || !is_cont_byte(b2)) {
            return 0;
        }
        /* Reject overlong 3-byte sequences (< U+0800). */
        if (b0 == 0xE0u && b1 < 0xA0u) {
            return 0;
        }
        /* Reject UTF-16 surrogates U+D800..U+DFFF. */
        if (b0 == 0xEDu && b1 >= 0xA0u) {
            return 0;
        }
        *idx_io = i + 3u;
        return 1;
    }

    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (i + 3u >= len) {
            return 0;
        }
        uint8_t b1 = buf[i + 1u];
        uint8_t b2 = buf[i + 2u];
        uint8_t b3 = buf[i + 3u];
        if (!is_cont_byte(b1) || !is_cont_byte(b2) || !is_cont_byte(b3)) {
            return 0;
        }
        /* Reject overlong 4-byte sequences (< U+10000). */
        if (b0 == 0xF0u && b1 < 0x90u) {
            return 0;
        }
        /* Reject codepoints > U+10FFFF. */
        if (b0 == 0xF4u && b1 > 0x8Fu) {
            return 0;
        }
        *idx_io = i + 4u;
        return 1;
    }

    /* 0x80..0xC1 and 0xF5..0xFF are invalid leading bytes. */
    return 0;
}

static int utf8_validate_ref_range(const uint8_t *buf, size_t start, size_t end) {
    size_t i = start;
    while (i < end) {
        uint8_t b0 = buf[i];
        if (b0 < 0x80u) {
            i++;
            continue;
        }
        if (!utf8_validate_multibyte_step(buf, end, &i)) {
            return 0;
        }
    }
    return 1;
}

int phase_utf8_validate_ref(const uint8_t *buf, size_t len) {
    if (!buf) {
        return (len == 0) ? 1 : 0;
    }
    return utf8_validate_ref_range(buf, 0, len);
}

static int utf8_validate_simd_range(const uint8_t *buf, size_t start, size_t end) {
    size_t i = start;

    while (i < end) {
#if defined(PHASE_JSON_ISA_AVX512)
        while (i + 64u <= end) {
            __m512i v = _mm512_loadu_si512((const void *)(buf + i));
            __mmask64 hi = _mm512_movepi8_mask(v);
            if (hi == 0) {
                i += 64u;
            } else {
                i += (size_t)__builtin_ctzll((unsigned long long)hi);
                break;
            }
        }
#elif defined(PHASE_JSON_ISA_AVX2)
        while (i + 32u <= end) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
            uint32_t hi = (uint32_t)_mm256_movemask_epi8(v);
            if (hi == 0) {
                i += 32u;
            } else {
                i += (size_t)__builtin_ctz(hi);
                break;
            }
        }
#elif defined(PHASE_JSON_ISA_NEON)
        while (i + 64u <= end) {
            uint8x16_t v0 = vld1q_u8(buf + i);
            uint8x16_t v1 = vld1q_u8(buf + i + 16);
            uint8x16_t v2 = vld1q_u8(buf + i + 32);
            uint8x16_t v3 = vld1q_u8(buf + i + 48);
            uint8x16_t any = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
            if (vmaxvq_u8(any) < 0x80u) {
                i += 64u;
            } else {
                break;
            }
        }
#else
        while (i + 8u <= end) {
            uint64_t w;
            memcpy(&w, buf + i, 8u);
            if ((w & 0x8080808080808080ULL) == 0ULL) {
                i += 8u;
            } else {
                break;
            }
        }
#endif
        /* Skip any ASCII bytes before the non-ASCII byte, then validate sequence. */
        while (i < end && buf[i] < 0x80u) {
            i++;
        }
        if (i < end) {
            if (!utf8_validate_multibyte_step(buf, end, &i)) {
                return 0;
            }
            /* Drain adjacent multi-byte sequences without restarting SIMD unnecessarily. */
            while (i < end && buf[i] >= 0x80u) {
                if (!utf8_validate_multibyte_step(buf, end, &i)) {
                    return 0;
                }
            }
        }
    }

    return 1;
}

int phase_utf8_validate(const uint8_t *buf, size_t len) {
    if (!buf) {
        return (len == 0) ? 1 : 0;
    }
    return utf8_validate_simd_range(buf, 0, len);
}

/* ============================================================================
 * Kernel C: Zero-Alloc Multi-Core Chunked NDJSON Stream Indexer
 * ============================================================================ */

typedef struct ndjson_chunk {
    size_t start;
    size_t end;
    uint64_t tokens;
    uint64_t hash;
    int utf8_ok;
} ndjson_chunk_t;

static ndjson_chunk_t g_ndjson_chunks[PHASE_NDJSON_MAX_CHUNKS];

static size_t ndjson_build_chunks(const uint8_t *buf, size_t len) {
    if (len == 0) {
        return 0;
    }
    size_t target = PHASE_NDJSON_BASE_CHUNK;
    if (len > target * (size_t)PHASE_NDJSON_MAX_CHUNKS) {
        target = (len + (size_t)PHASE_NDJSON_MAX_CHUNKS - 1u) / (size_t)PHASE_NDJSON_MAX_CHUNKS;
    }

    size_t n_chunks = 0;
    size_t pos = 0;
    while (pos < len && n_chunks < (size_t)PHASE_NDJSON_MAX_CHUNKS) {
        size_t end = pos + target;
        if (end >= len || n_chunks + 1u == (size_t)PHASE_NDJSON_MAX_CHUNKS) {
            end = len;
        } else {
            const uint8_t *nl = (const uint8_t *)memchr(buf + end, '\n', len - end);
            if (nl) {
                end = (size_t)(nl - buf) + 1u;
            } else {
                end = len;
            }
        }
        g_ndjson_chunks[n_chunks].start = pos;
        g_ndjson_chunks[n_chunks].end = end;
        g_ndjson_chunks[n_chunks].tokens = 0;
        g_ndjson_chunks[n_chunks].hash = PHASE_JSON_FNV1A_OFFSET;
        g_ndjson_chunks[n_chunks].utf8_ok = 1;
        n_chunks++;
        pos = end;
    }
    return n_chunks;
}

static void ndjson_process_chunk_simd(const uint8_t *buf, ndjson_chunk_t *c) {
    c->utf8_ok = utf8_validate_simd_range(buf, c->start, c->end);
    json_hash_structural_simd_range(buf, c->start, c->end, &c->tokens, &c->hash);
}

static void ndjson_reduce_chunks(size_t n_chunks, phase_ndjson_batch_result_t *out_result) {
    uint64_t total_tokens = 0;
    int all_valid = 1;
    uint64_t combined_hash = PHASE_JSON_FNV1A_OFFSET;

    for (size_t i = 0; i < n_chunks; ++i) {
        total_tokens += g_ndjson_chunks[i].tokens;
        all_valid &= g_ndjson_chunks[i].utf8_ok;
        combined_hash = fnv1a_update_u64(combined_hash, g_ndjson_chunks[i].tokens);
        combined_hash = fnv1a_update_u64(combined_hash, g_ndjson_chunks[i].hash);
    }

    out_result->total_tokens = total_tokens;
    out_result->utf8_valid = all_valid;
    out_result->checksum = combined_hash;
}

static uint32_t detect_hw_threads(void) {
#if defined(PHASE_JSON_USE_GCD)
    int ncpu = 1;
    size_t sz = sizeof(ncpu);
    if (sysctlbyname("hw.activecpu", &ncpu, &sz, NULL, 0) != 0 || ncpu < 1) {
        long sc = sysconf(_SC_NPROCESSORS_ONLN);
        ncpu = (sc > 0) ? (int)sc : 1;
    }
#else
    long sc = sysconf(_SC_NPROCESSORS_ONLN);
    int ncpu = (sc > 0) ? (int)sc : 1;
#endif
    if (ncpu > (int)PHASE_JSON_MAX_THREADS) {
        ncpu = (int)PHASE_JSON_MAX_THREADS;
    }
    return (uint32_t)ncpu;
}

#if defined(PHASE_JSON_USE_GCD)
typedef struct ndjson_gcd_ctx {
    const uint8_t *buf;
} ndjson_gcd_ctx_t;

static void ndjson_gcd_worker(void *ctx_ptr, size_t idx) {
    ndjson_gcd_ctx_t *ctx = (ndjson_gcd_ctx_t *)ctx_ptr;
    ndjson_process_chunk_simd(ctx->buf, &g_ndjson_chunks[idx]);
}

static pthread_mutex_t g_ndjson_call_mu = PTHREAD_MUTEX_INITIALIZER;
#endif

#if defined(PHASE_JSON_USE_PTHREAD)
static pthread_mutex_t g_ndjson_call_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_pool_work_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_pool_done_cv = PTHREAD_COND_INITIALIZER;
static pthread_t       g_pool_threads[PHASE_JSON_MAX_THREADS];
static uint32_t        g_pool_spawned = 0;

static const uint8_t  *g_job_buf = NULL;
static size_t          g_job_n_chunks = 0;
static size_t          g_job_next_chunk = 0;
static uint64_t        g_job_gen = 0;
static uint32_t        g_job_active_workers = 0;

static void *ndjson_pool_worker(void *arg) {
    (void)arg;
    uint64_t seen_gen = 0;

    for (;;) {
        pthread_mutex_lock(&g_pool_mu);
        while (g_job_gen == seen_gen) {
            pthread_cond_wait(&g_pool_work_cv, &g_pool_mu);
        }
        seen_gen = g_job_gen;
        const uint8_t *buf = g_job_buf;
        size_t n_chunks = g_job_n_chunks;
        pthread_mutex_unlock(&g_pool_mu);

        for (;;) {
            size_t idx = __atomic_fetch_add(&g_job_next_chunk, 1u, __ATOMIC_RELAXED);
            if (idx >= n_chunks) {
                break;
            }
            ndjson_process_chunk_simd(buf, &g_ndjson_chunks[idx]);
        }

        pthread_mutex_lock(&g_pool_mu);
        g_job_active_workers--;
        if (g_job_active_workers == 0) {
            pthread_cond_signal(&g_pool_done_cv);
        }
        pthread_mutex_unlock(&g_pool_mu);
    }
    return NULL;
}

static void ensure_pool_threads(uint32_t want_workers) {
    if (want_workers <= 1u) {
        return;
    }
    uint32_t need_spawn = want_workers - 1u;
    if (need_spawn > PHASE_JSON_MAX_THREADS - 1u) {
        need_spawn = PHASE_JSON_MAX_THREADS - 1u;
    }
    while (g_pool_spawned < need_spawn) {
        if (pthread_create(&g_pool_threads[g_pool_spawned], NULL, ndjson_pool_worker, NULL) != 0) {
            break;
        }
        g_pool_spawned++;
    }
}
#endif

void phase_ndjson_batch_index(
    const uint8_t *buf,
    size_t len,
    uint32_t num_threads,
    phase_ndjson_batch_result_t *out_result
) {
    if (!out_result) {
        return;
    }
    out_result->total_tokens = 0;
    out_result->utf8_valid = 1;
    out_result->checksum = PHASE_JSON_FNV1A_OFFSET;

    if (!buf || len == 0) {
        return;
    }

    uint32_t threads = (num_threads == 0) ? detect_hw_threads() : num_threads;
    if (threads > PHASE_JSON_MAX_THREADS) {
        threads = PHASE_JSON_MAX_THREADS;
    }

    pthread_mutex_lock(&g_ndjson_call_mu);

    size_t n_chunks = ndjson_build_chunks(buf, len);
    if (n_chunks <= 1u || threads <= 1u) {
        for (size_t i = 0; i < n_chunks; ++i) {
            ndjson_process_chunk_simd(buf, &g_ndjson_chunks[i]);
        }
        ndjson_reduce_chunks(n_chunks, out_result);
        pthread_mutex_unlock(&g_ndjson_call_mu);
        return;
    }

#if defined(PHASE_JSON_USE_GCD)
    ndjson_gcd_ctx_t ctx;
    ctx.buf = buf;
    dispatch_apply_f(
        n_chunks,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &ctx,
        ndjson_gcd_worker
    );
#else
    uint32_t target_workers = (threads < (uint32_t)n_chunks) ? threads : (uint32_t)n_chunks;
    ensure_pool_threads(target_workers);
    if (g_pool_spawned == 0) {
        for (size_t i = 0; i < n_chunks; ++i) {
            ndjson_process_chunk_simd(buf, &g_ndjson_chunks[i]);
        }
    } else {
        pthread_mutex_lock(&g_pool_mu);
        g_job_buf = buf;
        g_job_n_chunks = n_chunks;
        __atomic_store_n(&g_job_next_chunk, 0u, __ATOMIC_RELAXED);
        g_job_active_workers = g_pool_spawned;
        g_job_gen++;
        pthread_cond_broadcast(&g_pool_work_cv);
        pthread_mutex_unlock(&g_pool_mu);

        /* Calling thread participates as a worker. */
        for (;;) {
            size_t idx = __atomic_fetch_add(&g_job_next_chunk, 1u, __ATOMIC_RELAXED);
            if (idx >= n_chunks) {
                break;
            }
            ndjson_process_chunk_simd(buf, &g_ndjson_chunks[idx]);
        }

        pthread_mutex_lock(&g_pool_mu);
        while (g_job_active_workers > 0) {
            pthread_cond_wait(&g_pool_done_cv, &g_pool_mu);
        }
        pthread_mutex_unlock(&g_pool_mu);
    }
#endif

    ndjson_reduce_chunks(n_chunks, out_result);
    pthread_mutex_unlock(&g_ndjson_call_mu);
}

void phase_ndjson_batch_index_ref(
    const uint8_t *buf,
    size_t len,
    phase_ndjson_batch_result_t *out_result
) {
    if (!out_result) {
        return;
    }
    out_result->total_tokens = 0;
    out_result->utf8_valid = 1;
    out_result->checksum = PHASE_JSON_FNV1A_OFFSET;

    if (!buf || len == 0) {
        return;
    }

    pthread_mutex_lock(&g_ndjson_call_mu);
    size_t n_chunks = ndjson_build_chunks(buf, len);
    for (size_t i = 0; i < n_chunks; ++i) {
        g_ndjson_chunks[i].utf8_ok = utf8_validate_ref_range(
            buf, g_ndjson_chunks[i].start, g_ndjson_chunks[i].end
        );
        json_hash_structural_scalar_range(
            buf,
            g_ndjson_chunks[i].start,
            g_ndjson_chunks[i].end,
            &g_ndjson_chunks[i].tokens,
            &g_ndjson_chunks[i].hash
        );
    }
    ndjson_reduce_chunks(n_chunks, out_result);
    pthread_mutex_unlock(&g_ndjson_call_mu);
}
