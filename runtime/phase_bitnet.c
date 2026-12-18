#define _DARWIN_C_SOURCE
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "phase_bitnet.h"

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if !defined(__APPLE__) && (defined(__unix__) || defined(__linux__))
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(__ARM_FEATURE_SME2) && !defined(PHASE_DISABLE_SME2)
#define PHASE_BITNET_USE_SME2 1
#include <arm_sme.h>
#else
#define PHASE_BITNET_USE_SME2 0
#endif
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Deterministic Allocation-Balance Tracker & Helpers
 * ============================================================================ */
static _Atomic int64_t g_bitnet_live_allocs = 0;
static _Atomic int64_t g_bitnet_live_bytes = 0;

static inline size_t bitnet_round128(size_t bytes) {
    if (bytes > SIZE_MAX - 127u) {
        return 0u;
    }
    size_t sz = (bytes + 127u) & ~(size_t)127u;
    return sz == 0u ? 128u : sz;
}

static inline int bitnet_checked_mul(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

int64_t phase_bitnet_cpu_live_allocs(void) {
    return atomic_load_explicit(&g_bitnet_live_allocs, memory_order_seq_cst);
}

int64_t phase_bitnet_cpu_live_bytes(void) {
    return atomic_load_explicit(&g_bitnet_live_bytes, memory_order_seq_cst);
}

void *phase_bitnet_cpu_alloc128(size_t bytes) {
    size_t sz = bitnet_round128(bytes);
    if (sz == 0u) return NULL;
    void *p = NULL;
    if (posix_memalign(&p, 128u, sz) != 0 || p == NULL) {
        return NULL;
    }
    memset(p, 0, sz);
    atomic_fetch_add_explicit(&g_bitnet_live_allocs, 1, memory_order_seq_cst);
    atomic_fetch_add_explicit(&g_bitnet_live_bytes, (int64_t)sz, memory_order_seq_cst);
    return p;
}

void phase_bitnet_cpu_free(void *ptr, size_t bytes) {
    if (ptr == NULL) return;
    size_t sz = bitnet_round128(bytes);
    if (sz == 0u) {
        free(ptr);
        return;
    }
    atomic_fetch_sub_explicit(&g_bitnet_live_allocs, 1, memory_order_seq_cst);
    atomic_fetch_sub_explicit(&g_bitnet_live_bytes, (int64_t)sz, memory_order_seq_cst);
    free(ptr);
}

static inline uint64_t bitnet_splitmix64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Exact unbiased rejection sampling in 0..242 (3^5 = 243; zero modulo/folding bias!) */
uint8_t phase_bitnet_cpu_draw_trit5_unbiased(uint64_t *rng_state) {
    for (;;) {
        uint64_t r = bitnet_splitmix64(rng_state);
        for (int j = 0; j < 8; j++) {
            uint8_t b = (uint8_t)((r >> (j * 8)) & 0xFFu);
            if (b < 243u) {
                return b;
            }
        }
    }
}

/* Clamped 256-entry 5-trit decode LUT (indices 243..255 safely clamp to 121 = {0,0,0,0,0}) */
typedef struct {
    int8_t w[5];
    int8_t pad[3];
} BitNetTrit5Lut;

#if defined(__APPLE__)
static dispatch_once_t g_bitnet_init_once;
#else
static _Atomic int g_bitnet_init_done = 0;
#endif
static BitNetTrit5Lut g_trit5_lut[256];
static int g_bitnet_has_sme2 = 0;

static void bitnet_cpu_init_once(void *unused) {
    (void)unused;
    for (int b = 0; b < 256; b++) {
        int v = (b < 243) ? b : 121;
        for (int j = 0; j < 5; j++) {
            g_trit5_lut[b].w[j] = (int8_t)((v % 3) - 1);
            v /= 3;
        }
        g_trit5_lut[b].pad[0] = 0;
        g_trit5_lut[b].pad[1] = 0;
        g_trit5_lut[b].pad[2] = 0;
    }
#if PHASE_BITNET_USE_SME2 && defined(__APPLE__)
    int sme = 0, sme2 = 0;
    size_t sz = sizeof(int);
    if (sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &sz, NULL, 0) != 0) sme = 0;
    sz = sizeof(int);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &sz, NULL, 0) != 0) sme2 = 0;
    g_bitnet_has_sme2 = (sme && sme2) ? 1 : 0;
#else
    g_bitnet_has_sme2 = 0;
#endif
}

static inline void bitnet_ensure_init(void) {
#if defined(__APPLE__)
    dispatch_once_f(&g_bitnet_init_once, NULL, bitnet_cpu_init_once);
#else
    if (atomic_load_explicit(&g_bitnet_init_done, memory_order_acquire) == 0) {
        bitnet_cpu_init_once(NULL);
        atomic_store_explicit(&g_bitnet_init_done, 1, memory_order_release);
    }
#endif
}

/* ============================================================================
 * Packed Ternary (`t2`, 1.58-bit) & Binary (`b1`, 1-bit) Tensor Definitions
 * ============================================================================ */
struct phase_bitnet_t2 {
    size_t M;
    size_t K;
    size_t K32;
    size_t n_grp5;      /* ceil(M / 5) */
    size_t n_blk16;     /* ceil(M / 16) */
    size_t bytes_160m5; /* n_grp5 * K_pad16 */
    size_t bytes_200rm; /* M * K32 * 8 */
    size_t bytes_blk16; /* n_blk16 * K32 * 32 * 4 */
    size_t bytes_rsum;  /* M * 4 */
    size_t K_pad16;     /* ceil(K / 16) * 16 for M5-One16 uint4 loads */
    uint8_t *w160_m5;   /* [n_grp5][K_pad16] M-axis 5-rows/byte (1.6000 bpw) */
    uint32_t *w200_rm;  /* [M][K32][2] row-major (wp, wn) (2.0000 bpw) */
    uint32_t *w200_blk16; /* [n_blk16][K32][32] SME2 block-16 ([0..15]=wp, [16..31]=wn) */
    int32_t *row_net_sum; /* [M] = popcount(wp) - popcount(wn) */
};

struct phase_bitnet_b1 {
    size_t M;
    size_t K;
    size_t K32;
    size_t n_blk16;     /* ceil(M / 16) */
    size_t bytes_100rm; /* M * K32 * 4 */
    size_t bytes_blk16; /* n_blk16 * K32 * 16 * 4 */
    size_t bytes_rneg;  /* M * 4 */
    uint32_t *w100_rm;    /* [M][K32] row-major 1-bit (+1=1, -1=0) */
    uint32_t *w100_blk16; /* [n_blk16][K32][16] SME2 block-16 (tail bits padded with 1) */
    int32_t *row_neg_cnt; /* [M] = count of -1 weights in 0..K */
};

static void t2_build_layouts_from_w200rm(phase_bitnet_t2_t *t) {
    const size_t M = t->M;
    const size_t K = t->K;
    const size_t K32 = t->K32;
    const size_t K_pad16 = t->K_pad16;
    const size_t n_grp5 = t->n_grp5;

    /* 1. Build SME2 block-16 layout `[n_blk16][K32][32]` and `row_net_sum[M]` */
    for (size_t m = 0; m < M; m++) {
        size_t blk = m >> 4;
        size_t r = m & 15u;
        const uint32_t *src = t->w200_rm + (m * K32) * 2u;
        int32_t net = 0;
        for (size_t k32 = 0; k32 < K32; k32++) {
            uint32_t wp = src[k32 * 2u + 0u];
            uint32_t wn = src[k32 * 2u + 1u];
            /* Enforce strict disjointness */
            wn &= ~wp;
            uint32_t *dst = t->w200_blk16 + (blk * K32 + k32) * 32u;
            dst[r] = wp;
            dst[16u + r] = wn;
            net += __builtin_popcount(wp) - __builtin_popcount(wn);
        }
        t->row_net_sum[m] = net;
    }

    /* 2. Build M-axis 1.6000 bpw `[n_grp5][K_pad16]` (5 rows/byte, zero-padded to K_pad16) */
    for (size_t g = 0; g < n_grp5; g++) {
        uint8_t *dst = t->w160_m5 + g * K_pad16;
        for (size_t k = 0; k < K; k++) {
            size_t k32 = k >> 5;
            uint32_t bit = (uint32_t)(k & 31u);
            int code = 0, mult = 1;
            for (size_t j = 0; j < 5u; j++) {
                size_t m = g * 5u + j;
                int w = 0;
                if (m < M) {
                    const uint32_t *src = t->w200_rm + (m * K32) * 2u;
                    if ((src[k32 * 2u + 0u] >> bit) & 1u) w = 1;
                    else if ((src[k32 * 2u + 1u] >> bit) & 1u) w = -1;
                }
                code += (w + 1) * mult;
                mult *= 3;
            }
            dst[k] = (uint8_t)code;
        }
        for (size_t k = K; k < K_pad16; k++) {
            dst[k] = 121u; /* (0, 0, 0, 0, 0) */
        }
    }
}

phase_bitnet_t2_t *phase_bitnet_cpu_t2_new_seeded(size_t M, size_t K, uint64_t seed) {
    bitnet_ensure_init();
    if (M > SIZE_MAX - 31u || K > SIZE_MAX - 31u) return NULL;
    phase_bitnet_t2_t *t = (phase_bitnet_t2_t *)phase_bitnet_cpu_alloc128(sizeof(phase_bitnet_t2_t));
    if (t == NULL) return NULL;
    if (M == 0u || K == 0u) {
        /* Strictly zeroed empty descriptor (rows=0, cols=0, all pointers NULL) */
        return t;
    }

    size_t K32 = (K + 31u) >> 5;
    size_t n_grp5 = (M + 4u) / 5u;
    size_t n_blk16 = (M + 15u) >> 4;
    size_t K_pad16 = (K + 15u) & ~(size_t)15u;
    size_t bytes_160m5 = 0u, bytes_200rm = 0u, bytes_blk16 = 0u, bytes_rsum = 0u, tmp = 0u;
    if (!bitnet_checked_mul(n_grp5, K_pad16, &bytes_160m5)
        || !bitnet_checked_mul(M, K32, &tmp) || !bitnet_checked_mul(tmp, 8u, &bytes_200rm)
        || !bitnet_checked_mul(n_blk16, K32, &tmp) || !bitnet_checked_mul(tmp, 32u * 4u, &bytes_blk16)
        || !bitnet_checked_mul(M, sizeof(int32_t), &bytes_rsum)) {
        phase_bitnet_cpu_free(t, sizeof(phase_bitnet_t2_t));
        return NULL;
    }

    t->M = M;
    t->K = K;
    t->K32 = K32;
    t->n_grp5 = n_grp5;
    t->n_blk16 = n_blk16;
    t->K_pad16 = K_pad16;
    t->bytes_160m5 = bytes_160m5;
    t->bytes_200rm = bytes_200rm;
    t->bytes_blk16 = bytes_blk16;
    t->bytes_rsum  = bytes_rsum;

    t->w160_m5     = (uint8_t *)phase_bitnet_cpu_alloc128(t->bytes_160m5);
    t->w200_rm     = (uint32_t *)phase_bitnet_cpu_alloc128(t->bytes_200rm);
    t->w200_blk16  = (uint32_t *)phase_bitnet_cpu_alloc128(t->bytes_blk16);
    t->row_net_sum = (int32_t *)phase_bitnet_cpu_alloc128(t->bytes_rsum);
    if (!t->w160_m5 || !t->w200_rm || !t->w200_blk16 || !t->row_net_sum) {
        phase_bitnet_cpu_t2_free(t);
        return NULL;
    }

    /* Generate unbiased uniform {-1, 0, +1} via exact rejection sampling 0..242! */
    uint64_t rng = seed ^ 0xB17E715800000001ULL;
    for (size_t g = 0; g < t->n_grp5; g++) {
        uint8_t *dst160 = t->w160_m5 + g * t->K_pad16;
        for (size_t k = 0; k < K; k++) {
            uint8_t code = phase_bitnet_cpu_draw_trit5_unbiased(&rng);
            /* Zero out out-of-range rows in the tail 5-row group so 1.60b == 2.00b exactly */
            if (g * 5u + 5u > M) {
                int v = code;
                int clean_code = 0, mult = 1;
                for (size_t j = 0; j < 5u; j++) {
                    int tr = (v % 3) - 1;
                    v /= 3;
                    if (g * 5u + j >= M) tr = 0;
                    clean_code += (tr + 1) * mult;
                    mult *= 3;
                }
                code = (uint8_t)clean_code;
            }
            dst160[k] = code;
            const BitNetTrit5Lut *e = &g_trit5_lut[code];
            size_t k32 = k >> 5;
            uint32_t mask = 1u << (uint32_t)(k & 31u);
            for (size_t j = 0; j < 5u; j++) {
                size_t m = g * 5u + j;
                if (m >= M) break;
                uint32_t *rm = t->w200_rm + (m * t->K32 + k32) * 2u;
                if (e->w[j] > 0) rm[0] |= mask;
                else if (e->w[j] < 0) rm[1] |= mask;
            }
        }
        for (size_t k = K; k < t->K_pad16; k++) {
            dst160[k] = 121u;
        }
    }

    /* Populate SME2 block-16 layout and row_net_sum from exact same w200_rm */
    for (size_t m = 0; m < M; m++) {
        size_t blk = m >> 4;
        size_t r = m & 15u;
        const uint32_t *src = t->w200_rm + (m * t->K32) * 2u;
        int32_t net = 0;
        for (size_t k32 = 0; k32 < t->K32; k32++) {
            uint32_t wp = src[k32 * 2u + 0u];
            uint32_t wn = src[k32 * 2u + 1u];
            uint32_t *dst = t->w200_blk16 + (blk * t->K32 + k32) * 32u;
            dst[r] = wp;
            dst[16u + r] = wn;
            net += __builtin_popcount(wp) - __builtin_popcount(wn);
        }
        t->row_net_sum[m] = net;
    }
    return t;
}

phase_bitnet_t2_t *phase_bitnet_cpu_t2_pack_i8(const int8_t *trits, size_t M, size_t K) {
    bitnet_ensure_init();
    if (M > SIZE_MAX - 31u || K > SIZE_MAX - 31u) return NULL;
    if (trits == NULL && (M > 0u || K > 0u)) return NULL;
    phase_bitnet_t2_t *t = (phase_bitnet_t2_t *)phase_bitnet_cpu_alloc128(sizeof(phase_bitnet_t2_t));
    if (t == NULL) return NULL;
    if (M == 0u || K == 0u || trits == NULL) {
        return t;
    }

    size_t K32 = (K + 31u) >> 5;
    size_t n_grp5 = (M + 4u) / 5u;
    size_t n_blk16 = (M + 15u) >> 4;
    size_t K_pad16 = (K + 15u) & ~(size_t)15u;
    size_t bytes_160m5 = 0u, bytes_200rm = 0u, bytes_blk16 = 0u, bytes_rsum = 0u, tmp = 0u;
    if (!bitnet_checked_mul(M, K, &tmp)
        || !bitnet_checked_mul(n_grp5, K_pad16, &bytes_160m5)
        || !bitnet_checked_mul(M, K32, &tmp) || !bitnet_checked_mul(tmp, 8u, &bytes_200rm)
        || !bitnet_checked_mul(n_blk16, K32, &tmp) || !bitnet_checked_mul(tmp, 32u * 4u, &bytes_blk16)
        || !bitnet_checked_mul(M, sizeof(int32_t), &bytes_rsum)) {
        phase_bitnet_cpu_free(t, sizeof(phase_bitnet_t2_t));
        return NULL;
    }

    t->M = M;
    t->K = K;
    t->K32 = K32;
    t->n_grp5 = n_grp5;
    t->n_blk16 = n_blk16;
    t->K_pad16 = K_pad16;
    t->bytes_160m5 = bytes_160m5;
    t->bytes_200rm = bytes_200rm;
    t->bytes_blk16 = bytes_blk16;
    t->bytes_rsum  = bytes_rsum;

    t->w160_m5     = (uint8_t *)phase_bitnet_cpu_alloc128(t->bytes_160m5);
    t->w200_rm     = (uint32_t *)phase_bitnet_cpu_alloc128(t->bytes_200rm);
    t->w200_blk16  = (uint32_t *)phase_bitnet_cpu_alloc128(t->bytes_blk16);
    t->row_net_sum = (int32_t *)phase_bitnet_cpu_alloc128(t->bytes_rsum);
    if (!t->w160_m5 || !t->w200_rm || !t->w200_blk16 || !t->row_net_sum) {
        phase_bitnet_cpu_t2_free(t);
        return NULL;
    }

    for (size_t m = 0; m < M; m++) {
        const int8_t *row = trits + m * K;
        uint32_t *rm = t->w200_rm + (m * t->K32) * 2u;
        for (size_t k = 0; k < K; k++) {
            int8_t v = row[k];
            size_t k32 = k >> 5;
            uint32_t mask = 1u << (uint32_t)(k & 31u);
            if (v > 0) rm[k32 * 2u + 0u] |= mask;
            else if (v < 0) rm[k32 * 2u + 1u] |= mask;
        }
    }
    t2_build_layouts_from_w200rm(t);
    return t;
}

void phase_bitnet_cpu_t2_free(phase_bitnet_t2_t *t) {
    if (t == NULL) return;
    if (t->w160_m5)     phase_bitnet_cpu_free(t->w160_m5, t->bytes_160m5);
    if (t->w200_rm)     phase_bitnet_cpu_free(t->w200_rm, t->bytes_200rm);
    if (t->w200_blk16)  phase_bitnet_cpu_free(t->w200_blk16, t->bytes_blk16);
    if (t->row_net_sum) phase_bitnet_cpu_free(t->row_net_sum, t->bytes_rsum);
    phase_bitnet_cpu_free(t, sizeof(phase_bitnet_t2_t));
}

size_t phase_bitnet_cpu_t2_rows(const phase_bitnet_t2_t *t) { return t ? t->M : 0u; }
size_t phase_bitnet_cpu_t2_cols(const phase_bitnet_t2_t *t) { return t ? t->K : 0u; }
size_t phase_bitnet_cpu_t2_bytes_160bpw(const phase_bitnet_t2_t *t) { return t ? t->bytes_160m5 : 0u; }
size_t phase_bitnet_cpu_t2_bytes_200bpw(const phase_bitnet_t2_t *t) { return t ? t->bytes_200rm : 0u; }
const uint8_t *phase_bitnet_cpu_t2_data_160m5(const phase_bitnet_t2_t *t) { return t ? t->w160_m5 : NULL; }
const uint32_t *phase_bitnet_cpu_t2_data_200rm(const phase_bitnet_t2_t *t) { return t ? t->w200_rm : NULL; }

phase_bitnet_b1_t *phase_bitnet_cpu_b1_new_seeded(size_t M, size_t K, uint64_t seed) {
    bitnet_ensure_init();
    if (M > SIZE_MAX - 31u || K > SIZE_MAX - 31u) return NULL;
    phase_bitnet_b1_t *b = (phase_bitnet_b1_t *)phase_bitnet_cpu_alloc128(sizeof(phase_bitnet_b1_t));
    if (b == NULL) return NULL;
    if (M == 0u || K == 0u) {
        return b;
    }

    size_t K32 = (K + 31u) >> 5;
    size_t n_blk16 = (M + 15u) >> 4;
    size_t bytes_100rm = 0u, bytes_blk16 = 0u, bytes_rneg = 0u, tmp = 0u;
    if (!bitnet_checked_mul(M, K32, &tmp) || !bitnet_checked_mul(tmp, 4u, &bytes_100rm)
        || !bitnet_checked_mul(n_blk16, K32, &tmp) || !bitnet_checked_mul(tmp, 16u * 4u, &bytes_blk16)
        || !bitnet_checked_mul(M, sizeof(int32_t), &bytes_rneg)) {
        phase_bitnet_cpu_free(b, sizeof(phase_bitnet_b1_t));
        return NULL;
    }

    b->M = M;
    b->K = K;
    b->K32 = K32;
    b->n_blk16 = n_blk16;
    b->bytes_100rm = bytes_100rm;
    b->bytes_blk16 = bytes_blk16;
    b->bytes_rneg  = bytes_rneg;

    b->w100_rm     = (uint32_t *)phase_bitnet_cpu_alloc128(b->bytes_100rm);
    b->w100_blk16  = (uint32_t *)phase_bitnet_cpu_alloc128(b->bytes_blk16);
    b->row_neg_cnt = (int32_t *)phase_bitnet_cpu_alloc128(b->bytes_rneg);
    if (!b->w100_rm || !b->w100_blk16 || !b->row_neg_cnt) {
        phase_bitnet_cpu_b1_free(b);
        return NULL;
    }

    uint64_t rng = seed ^ 0xB100000100000007ULL;
    uint32_t tail_mask = (K & 31u) ? ((1u << (uint32_t)(K & 31u)) - 1u) : 0xFFFFFFFFu;
    for (size_t m = 0; m < M; m++) {
        size_t blk = m >> 4;
        size_t r = m & 15u;
        int32_t negs = 0;
        for (size_t k32 = 0; k32 < b->K32; k32++) {
            uint32_t w = (uint32_t)bitnet_splitmix64(&rng);
            uint32_t valid_bits = (k32 + 1u == b->K32 && (K & 31u) != 0u) ? (uint32_t)(K & 31u) : 32u;
            uint32_t vm = (k32 + 1u == b->K32) ? tail_mask : 0xFFFFFFFFu;
            uint32_t w_valid = w & vm;
            /* Pad tail bits >= K with 1 (+1) so SME2 row_neg_cnt counts only valid -1s */
            uint32_t w_sme = w_valid | ~vm;
            b->w100_rm[m * b->K32 + k32] = w_valid;
            b->w100_blk16[(blk * b->K32 + k32) * 16u + r] = w_sme;
            negs += (int32_t)valid_bits - __builtin_popcount(w_valid);
        }
        b->row_neg_cnt[m] = negs;
    }
    return b;
}

phase_bitnet_b1_t *phase_bitnet_cpu_b1_pack_i8(const int8_t *bits, size_t M, size_t K) {
    bitnet_ensure_init();
    if (M > SIZE_MAX - 31u || K > SIZE_MAX - 31u) return NULL;
    if (bits == NULL && (M > 0u || K > 0u)) return NULL;
    phase_bitnet_b1_t *b = (phase_bitnet_b1_t *)phase_bitnet_cpu_alloc128(sizeof(phase_bitnet_b1_t));
    if (b == NULL) return NULL;
    if (M == 0u || K == 0u || bits == NULL) {
        return b;
    }

    size_t K32 = (K + 31u) >> 5;
    size_t n_blk16 = (M + 15u) >> 4;
    size_t bytes_100rm = 0u, bytes_blk16 = 0u, bytes_rneg = 0u, tmp = 0u;
    if (!bitnet_checked_mul(M, K, &tmp)
        || !bitnet_checked_mul(M, K32, &tmp) || !bitnet_checked_mul(tmp, 4u, &bytes_100rm)
        || !bitnet_checked_mul(n_blk16, K32, &tmp) || !bitnet_checked_mul(tmp, 16u * 4u, &bytes_blk16)
        || !bitnet_checked_mul(M, sizeof(int32_t), &bytes_rneg)) {
        phase_bitnet_cpu_free(b, sizeof(phase_bitnet_b1_t));
        return NULL;
    }

    b->M = M;
    b->K = K;
    b->K32 = K32;
    b->n_blk16 = n_blk16;
    b->bytes_100rm = bytes_100rm;
    b->bytes_blk16 = bytes_blk16;
    b->bytes_rneg  = bytes_rneg;

    b->w100_rm     = (uint32_t *)phase_bitnet_cpu_alloc128(b->bytes_100rm);
    b->w100_blk16  = (uint32_t *)phase_bitnet_cpu_alloc128(b->bytes_blk16);
    b->row_neg_cnt = (int32_t *)phase_bitnet_cpu_alloc128(b->bytes_rneg);
    if (!b->w100_rm || !b->w100_blk16 || !b->row_neg_cnt) {
        phase_bitnet_cpu_b1_free(b);
        return NULL;
    }

    uint32_t tail_mask = (K & 31u) ? ((1u << (uint32_t)(K & 31u)) - 1u) : 0xFFFFFFFFu;
    for (size_t m = 0; m < M; m++) {
        size_t blk = m >> 4;
        size_t r = m & 15u;
        const int8_t *row = bits + m * K;
        int32_t negs = 0;
        for (size_t k32 = 0; k32 < b->K32; k32++) {
            uint32_t w_valid = 0u;
            size_t base = k32 << 5;
            size_t cnt = (base + 32u <= K) ? 32u : (K - base);
            for (size_t j = 0; j < cnt; j++) {
                if (row[base + j] >= 0) {
                    w_valid |= (1u << (uint32_t)j);
                } else {
                    negs++;
                }
            }
            uint32_t vm = (k32 + 1u == b->K32) ? tail_mask : 0xFFFFFFFFu;
            b->w100_rm[m * b->K32 + k32] = w_valid;
            b->w100_blk16[(blk * b->K32 + k32) * 16u + r] = w_valid | ~vm;
        }
        b->row_neg_cnt[m] = negs;
    }
    return b;
}

void phase_bitnet_cpu_b1_free(phase_bitnet_b1_t *b) {
    if (b == NULL) return;
    if (b->w100_rm)     phase_bitnet_cpu_free(b->w100_rm, b->bytes_100rm);
    if (b->w100_blk16)  phase_bitnet_cpu_free(b->w100_blk16, b->bytes_blk16);
    if (b->row_neg_cnt) phase_bitnet_cpu_free(b->row_neg_cnt, b->bytes_rneg);
    phase_bitnet_cpu_free(b, sizeof(phase_bitnet_b1_t));
}

size_t phase_bitnet_cpu_b1_rows(const phase_bitnet_b1_t *b) { return b ? b->M : 0u; }
size_t phase_bitnet_cpu_b1_cols(const phase_bitnet_b1_t *b) { return b ? b->K : 0u; }
size_t phase_bitnet_cpu_b1_bytes_100bpw(const phase_bitnet_b1_t *b) { return b ? b->bytes_100rm : 0u; }
const uint32_t *phase_bitnet_cpu_b1_data_100rm(const phase_bitnet_b1_t *b) { return b ? b->w100_rm : NULL; }

/* ============================================================================
 * Activation Quantization FP32 -> INT8 & Bitplanes (`x_bp16[K32][16]`)
 * NEON-vectorized 32-wide bitplane pack (bit-exact with scalar `rintf` ref).
 * ============================================================================ */
#if defined(__ARM_NEON)
/* Pack 32 INT8 activations (u0, u1) into 8 x u32 bitplanes using pure NEON vpaddq_u8 tree
 * (ZERO vaddv_u8, ZERO SIMD->GPR crossings, 2 x 128-bit vector stores, bit-exact). */
static inline void bitnet_neon_pack_32x8_bp(
    uint8x16_t u0,
    uint8x16_t u1,
    uint32_t *bp,
    uint8x16_t v_bpow
) {
#define BITNET_BP_P1(BIT)                                                                   \
    vpaddq_u8(                                                                              \
        vandq_u8(vtstq_u8(u0, vdupq_n_u8((uint8_t)(1u << (BIT)))), v_bpow),                 \
        vandq_u8(vtstq_u8(u1, vdupq_n_u8((uint8_t)(1u << (BIT)))), v_bpow)                  \
    )
    uint8x16_t p01 = vpaddq_u8(BITNET_BP_P1(0), BITNET_BP_P1(1));
    uint8x16_t p23 = vpaddq_u8(BITNET_BP_P1(2), BITNET_BP_P1(3));
    vst1q_u32(bp, vreinterpretq_u32_u8(vpaddq_u8(p01, p23)));

    uint8x16_t p45 = vpaddq_u8(BITNET_BP_P1(4), BITNET_BP_P1(5));
    uint8x16_t p67 = vpaddq_u8(BITNET_BP_P1(6), BITNET_BP_P1(7));
    vst1q_u32(bp + 4u, vreinterpretq_u32_u8(vpaddq_u8(p45, p67)));
#undef BITNET_BP_P1
}
#endif

static float bitnet_quant_act_core(
    const float *x,
    size_t K,
    int8_t *q_out,
    uint32_t *bp_dst,
    size_t bp_stride_u32,
    size_t lane_off,
    bool zero_other_half
) {
    if (x == NULL || K == 0u) return 0.0f;
    float mx = 1e-8f;
#if defined(__ARM_NEON) || defined(__AVX512F__) || defined(__AVX2__)
    bool all_clean = true;
#endif
    size_t k = 0u;
#if defined(__ARM_NEON)
    float32x4_t v_max0 = vdupq_n_f32(1e-8f);
    float32x4_t v_max1 = vdupq_n_f32(1e-8f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_fmax = vdupq_n_f32(FLT_MAX);
    uint32x4_t v_fin = vdupq_n_u32(0xFFFFFFFFu);
    for (; k + 8u <= K; k += 8u) {
        float32x4_t a0 = vabsq_f32(vld1q_f32(x + k));
        float32x4_t a1 = vabsq_f32(vld1q_f32(x + k + 4u));
        uint32x4_t f0 = vcleq_f32(a0, v_fmax);
        uint32x4_t f1 = vcleq_f32(a1, v_fmax);
        v_fin = vandq_u32(v_fin, vandq_u32(f0, f1));
        v_max0 = vmaxq_f32(v_max0, vbslq_f32(f0, a0, v_zero));
        v_max1 = vmaxq_f32(v_max1, vbslq_f32(f1, a1, v_zero));
    }
    for (; k + 4u <= K; k += 4u) {
        float32x4_t a0 = vabsq_f32(vld1q_f32(x + k));
        uint32x4_t f0 = vcleq_f32(a0, v_fmax);
        v_fin = vandq_u32(v_fin, f0);
        v_max0 = vmaxq_f32(v_max0, vbslq_f32(f0, a0, v_zero));
    }
    mx = vmaxvq_f32(vmaxq_f32(v_max0, v_max1));
    all_clean = (vminvq_u32(v_fin) == 0xFFFFFFFFu);
#elif defined(__AVX512F__)
    {
        __m512 v_max0 = _mm512_set1_ps(1e-8f);
        __m512 v_max1 = _mm512_set1_ps(1e-8f);
        const __m512 v_zero = _mm512_setzero_ps();
        const __m512 v_fmax = _mm512_set1_ps(FLT_MAX);
        const __m512i v_abs = _mm512_set1_epi32(0x7FFFFFFF);
        __mmask16 m_clean = 0xFFFFu;
        for (; k + 32u <= K; k += 32u) {
            __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + k)), v_abs));
            __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + k + 16u)), v_abs));
            __mmask16 f0 = _mm512_cmp_ps_mask(a0, v_fmax, _CMP_LE_OQ);
            __mmask16 f1 = _mm512_cmp_ps_mask(a1, v_fmax, _CMP_LE_OQ);
            m_clean = (__mmask16)(m_clean & f0 & f1);
            v_max0 = _mm512_max_ps(v_max0, _mm512_mask_mov_ps(v_zero, f0, a0));
            v_max1 = _mm512_max_ps(v_max1, _mm512_mask_mov_ps(v_zero, f1, a1));
        }
        for (; k + 16u <= K; k += 16u) {
            __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + k)), v_abs));
            __mmask16 f0 = _mm512_cmp_ps_mask(a0, v_fmax, _CMP_LE_OQ);
            m_clean = (__mmask16)(m_clean & f0);
            v_max0 = _mm512_max_ps(v_max0, _mm512_mask_mov_ps(v_zero, f0, a0));
        }
        mx = _mm512_reduce_max_ps(_mm512_max_ps(v_max0, v_max1));
        all_clean = (m_clean == 0xFFFFu);
    }
#elif defined(__AVX2__)
    {
        __m256 v_max0 = _mm256_set1_ps(1e-8f);
        __m256 v_max1 = _mm256_set1_ps(1e-8f);
        const __m256 v_fmax = _mm256_set1_ps(FLT_MAX);
        const __m256 v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        int clean_mask = 0xFF;
        for (; k + 16u <= K; k += 16u) {
            __m256 a0 = _mm256_and_ps(_mm256_loadu_ps(x + k), v_abs);
            __m256 a1 = _mm256_and_ps(_mm256_loadu_ps(x + k + 8u), v_abs);
            __m256 f0 = _mm256_cmp_ps(a0, v_fmax, _CMP_LE_OQ);
            __m256 f1 = _mm256_cmp_ps(a1, v_fmax, _CMP_LE_OQ);
            clean_mask &= _mm256_movemask_ps(f0) & _mm256_movemask_ps(f1);
            v_max0 = _mm256_max_ps(v_max0, _mm256_and_ps(f0, a0));
            v_max1 = _mm256_max_ps(v_max1, _mm256_and_ps(f1, a1));
        }
        for (; k + 8u <= K; k += 8u) {
            __m256 a0 = _mm256_and_ps(_mm256_loadu_ps(x + k), v_abs);
            __m256 f0 = _mm256_cmp_ps(a0, v_fmax, _CMP_LE_OQ);
            clean_mask &= _mm256_movemask_ps(f0);
            v_max0 = _mm256_max_ps(v_max0, _mm256_and_ps(f0, a0));
        }
        __m256 vm = _mm256_max_ps(v_max0, v_max1);
        __m128 vlo = _mm256_castps256_ps128(vm);
        __m128 vhi = _mm256_extractf128_ps(vm, 1);
        __m128 v4 = _mm_max_ps(vlo, vhi);
        v4 = _mm_max_ps(v4, _mm_movehl_ps(v4, v4));
        v4 = _mm_max_ss(v4, _mm_shuffle_ps(v4, v4, 1));
        mx = _mm_cvtss_f32(v4);
        all_clean = (clean_mask == 0xFF);
    }
#endif
    for (; k < K; ++k) {
        float xk = x[k];
        if (!isfinite(xk)) {
#if defined(__ARM_NEON) || defined(__AVX512F__) || defined(__AVX2__)
            all_clean = false;
#endif
            xk = 0.0f;
        }
        float a = fabsf(xk);
        if (a > mx) mx = a;
    }

    float inv_q = 127.0f / mx;
    float scale = mx / 127.0f;
    size_t K32 = (K + 31u) >> 5;
    size_t k_full = K & ~(size_t)31u;

#if defined(__ARM_NEON)
    const float32x4_t v_invq = vdupq_n_f32(inv_q);
    const float32x4_t v_p127 = vdupq_n_f32(127.0f);
    const float32x4_t v_n127 = vdupq_n_f32(-127.0f);
    static const uint8_t kBitPow[16] = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
    };
    const uint8x16_t v_bpow = vld1q_u8(kBitPow);
    const uint32x4_t v_z32 = vdupq_n_u32(0u);
    bool fast_path = all_clean && isfinite(inv_q) && mx > 1e-30f && mx < 1e35f;

    for (size_t base = 0u; base < k_full; base += 32u) {
        int8x16_t q0, q1;
        if (fast_path) {
            const float *x0 = x + base;
            int32x4_t a0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x0 + 0u), v_invq), v_n127), v_p127));
            int32x4_t a1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x0 + 4u), v_invq), v_n127), v_p127));
            int32x4_t a2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x0 + 8u), v_invq), v_n127), v_p127));
            int32x4_t a3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x0 + 12u), v_invq), v_n127), v_p127));
            q0 = vcombine_s8(
                vqmovn_s16(vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1))),
                vqmovn_s16(vcombine_s16(vqmovn_s32(a2), vqmovn_s32(a3)))
            );
            int32x4_t b0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x0 + 16u), v_invq), v_n127), v_p127));
            int32x4_t b1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x0 + 20u), v_invq), v_n127), v_p127));
            int32x4_t b2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x0 + 24u), v_invq), v_n127), v_p127));
            int32x4_t b3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x0 + 28u), v_invq), v_n127), v_p127));
            q1 = vcombine_s8(
                vqmovn_s16(vcombine_s16(vqmovn_s32(b0), vqmovn_s32(b1))),
                vqmovn_s16(vcombine_s16(vqmovn_s32(b2), vqmovn_s32(b3)))
            );
        } else {
            int8x16_t qs[2];
            for (int half = 0; half < 2; ++half) {
                const float *xh = x + base + (size_t)half * 16u;
                int32x4_t q32[4];
                for (int c = 0; c < 4; ++c) {
                    float32x4_t vx = vld1q_f32(xh + c * 4);
                    uint32x4_t fin_x = vcleq_f32(vabsq_f32(vx), v_fmax);
                    vx = vbslq_f32(fin_x, vx, v_zero);
                    float32x4_t vs = vmulq_f32(vx, v_invq);
                    uint32x4_t fin_s = vcleq_f32(vabsq_f32(vs), v_fmax);
                    vs = vbslq_f32(fin_s, vs, v_zero);
                    vs = vminq_f32(vmaxq_f32(vs, v_n127), v_p127);
                    q32[c] = vcvtnq_s32_f32(vs);
                }
                int16x8_t q16_0 = vcombine_s16(vqmovn_s32(q32[0]), vqmovn_s32(q32[1]));
                int16x8_t q16_1 = vcombine_s16(vqmovn_s32(q32[2]), vqmovn_s32(q32[3]));
                qs[half] = vcombine_s8(vqmovn_s16(q16_0), vqmovn_s16(q16_1));
            }
            q0 = qs[0];
            q1 = qs[1];
        }
        if (q_out) {
            vst1q_s8(q_out + base, q0);
            vst1q_s8(q_out + base + 16u, q1);
        }
        if (bp_dst) {
            uint32_t *bp_row = bp_dst + (base >> 5) * bp_stride_u32;
            bitnet_neon_pack_32x8_bp(
                vreinterpretq_u8_s8(q0), vreinterpretq_u8_s8(q1), bp_row + lane_off, v_bpow
            );
            if (zero_other_half) {
                uint32_t *other = bp_row + (lane_off ^ 8u);
                vst1q_u32(other, v_z32);
                vst1q_u32(other + 4u, v_z32);
            }
        }
    }
    if (bp_dst && k_full < K) {
        uint32_t *bp_row = bp_dst + (K32 - 1u) * bp_stride_u32;
        uint32_t *bp = bp_row + lane_off;
        vst1q_u32(bp, v_z32);
        vst1q_u32(bp + 4u, v_z32);
        if (zero_other_half) {
            uint32_t *other = bp_row + (lane_off ^ 8u);
            vst1q_u32(other, v_z32);
            vst1q_u32(other + 4u, v_z32);
        }
    }
#elif defined(__AVX512F__)
    if (bp_dst == NULL && q_out != NULL && all_clean && isfinite(inv_q) && mx > 1e-30f && mx < 1e35f) {
        const __m512 v_invq = _mm512_set1_ps(inv_q);
        const __m512 v_p127 = _mm512_set1_ps(127.0f);
        const __m512 v_n127 = _mm512_set1_ps(-127.0f);
        size_t k_vec = K & ~(size_t)15u;
        for (size_t base = 0u; base < k_vec; base += 16u) {
            __m512 vs = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(x + base), v_invq), v_n127), v_p127);
            __m128i vq = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(vs));
            _mm_storeu_si128((__m128i *)(q_out + base), vq);
        }
        k_full = k_vec;
    } else {
        k_full = 0u;
        if (bp_dst) {
            for (size_t c = 0u; c < K32; ++c) {
                uint32_t *bp_row = bp_dst + c * bp_stride_u32;
                for (int bit = 0; bit < 8; ++bit) bp_row[lane_off + (size_t)bit] = 0u;
                if (zero_other_half) {
                    for (int bit = 0; bit < 8; ++bit) bp_row[(lane_off ^ 8u) + (size_t)bit] = 0u;
                }
            }
        }
    }
#elif defined(__AVX2__)
    if (bp_dst == NULL && q_out != NULL && all_clean && isfinite(inv_q) && mx > 1e-30f && mx < 1e35f) {
        const __m256 v_invq = _mm256_set1_ps(inv_q);
        const __m256 v_p127 = _mm256_set1_ps(127.0f);
        const __m256 v_n127 = _mm256_set1_ps(-127.0f);
        size_t k_vec = K & ~(size_t)15u;
        for (size_t base = 0u; base < k_vec; base += 16u) {
            __m256 s0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + base), v_invq), v_n127), v_p127);
            __m256 s1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + base + 8u), v_invq), v_n127), v_p127);
            __m256i i0 = _mm256_cvtps_epi32(s0);
            __m256i i1 = _mm256_cvtps_epi32(s1);
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i vq = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128((__m128i *)(q_out + base), vq);
        }
        k_full = k_vec;
    } else {
        k_full = 0u;
        if (bp_dst) {
            for (size_t c = 0u; c < K32; ++c) {
                uint32_t *bp_row = bp_dst + c * bp_stride_u32;
                for (int bit = 0; bit < 8; ++bit) bp_row[lane_off + (size_t)bit] = 0u;
                if (zero_other_half) {
                    for (int bit = 0; bit < 8; ++bit) bp_row[(lane_off ^ 8u) + (size_t)bit] = 0u;
                }
            }
        }
    }
#else
    k_full = 0u;
    if (bp_dst) {
        for (size_t c = 0u; c < K32; ++c) {
            uint32_t *bp_row = bp_dst + c * bp_stride_u32;
            for (int bit = 0; bit < 8; ++bit) bp_row[lane_off + (size_t)bit] = 0u;
            if (zero_other_half) {
                for (int bit = 0; bit < 8; ++bit) bp_row[(lane_off ^ 8u) + (size_t)bit] = 0u;
            }
        }
    }
#endif

    for (size_t i = k_full; i < K; ++i) {
        float xk = isfinite(x[i]) ? x[i] : 0.0f;
        float v = xk * inv_q;
        if (!isfinite(v)) v = 0.0f;
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        int8_t qi = (int8_t)((int)rintf(v));
        if (q_out) q_out[i] = qi;
        if (bp_dst) {
            uint8_t u = (uint8_t)qi;
            size_t k32 = i >> 5;
            uint32_t mask = 1u << (uint32_t)(i & 31u);
            uint32_t *bp = bp_dst + k32 * bp_stride_u32 + lane_off;
            for (int bit = 0; bit < 8; ++bit) {
                if ((u >> bit) & 1u) bp[bit] |= mask;
            }
        }
    }
    return scale;
}

float phase_bitnet_cpu_quant_act_f32_to_i8(
    const float *x,
    size_t K,
    int8_t *q_out,
    uint32_t *x_bp16_out
) {
    return bitnet_quant_act_core(x, K, q_out, x_bp16_out, 16u, 0u, true);
}

/* ============================================================================
 * Hoisted-Streaming ARMv9 SME2 `BMOPA` / `BMOPS` Ternary (`t2`) & Binary (`b1`)
 *
 * Key V2.2 Upgrade:
 *   1. `__arm_locally_streaming __arm_new("za")` is hoisted OUTSIDE the entire
 *      block & K loops -> ONE single `SMSTART` on worker entry, ONE `SMSTOP` on
 *      exit (ZERO per-tile or per-block streaming mode transitions!).
 *   2. Uses BOTH `svbmopa_za32_u32_m` (wp) AND `svbmops_za32_u32_m` (wn) into
 *      the SAME `ZA` tile -> 2x ZA register capacity, processing 64 rows at a
 *      time (`ZA0..ZA3`) with 4x `vx` activation register reuse!
 * ============================================================================ */

static inline float bitnet_safe_scale_f32(int32_t acc, float fscale, double dscale) {
    if (isfinite(fscale)) {
        float v = (float)acc * fscale;
        if (isfinite(v)) return v;
    }
    if (!isfinite(dscale)) return 0.0f;
    double dv = (double)acc * dscale;
    if (!isfinite(dv)) return 0.0f;
    if (dv > (double)FLT_MAX) return FLT_MAX;
    if (dv < -(double)FLT_MAX) return -FLT_MAX;
    return (float)dv;
}

#if PHASE_BITNET_USE_SME2
__attribute__((always_inline))
static inline float bitnet_safe_scale_f32_sme2(int32_t acc, float fscale, double dscale)
    __arm_streaming_compatible __arm_preserves("za")
{
    if (fscale == fscale && fscale <= FLT_MAX && fscale >= -FLT_MAX) {
        float v = (float)acc * fscale;
        if (v == v && v <= FLT_MAX && v >= -FLT_MAX) return v;
    }
    if (!(dscale == dscale && dscale <= DBL_MAX && dscale >= -DBL_MAX)) return 0.0f;
    double dv = (double)acc * dscale;
    if (!(dv == dv && dv <= DBL_MAX && dv >= -DBL_MAX)) return 0.0f;
    if (dv > (double)FLT_MAX) return FLT_MAX;
    if (dv < -(double)FLT_MAX) return -FLT_MAX;
    return (float)dv;
}
#endif

#if PHASE_BITNET_USE_SME2
__attribute__((always_inline))
static inline void sme2_t2_store_ver_vec(
    int32_t *acc_tmp,
    size_t rbase,
    size_t M,
    float *y,
    float sc,
    double dsc,
    svint32_t acc_even,
    svint32_t vrn,
    svbool_t prows,
    bool fast_scale
) __arm_streaming __arm_preserves("za") {
    const svbool_t pt = svptrue_b32();
    /* s = 2 * dot(w, x_q) is guaranteed even, so arithmetic shift right by 1 == exact s / 2. */
    svint32_t vdot = svasr_n_s32_x(pt, svsub_s32_x(pt, acc_even, vrn), 1);
    if (fast_scale) {
        svfloat32_t vf = svmul_n_f32_x(pt, svcvt_f32_s32_x(pt, vdot), sc);
        svst1_f32(prows, y + rbase, vf);
    } else {
        svst1_s32(pt, acc_tmp, vdot);
        for (size_t r = 0; r < 16u && rbase + r < M; ++r) {
            y[rbase + r] = bitnet_safe_scale_f32_sme2(acc_tmp[r], sc, dsc);
        }
    }
}

/* SME2 4-vector vertical ZA read (`MOVA {Zt0.S-Zt3.S}, ZA{t}V.S[w, 0:3]`):
 * 4x fewer MOVA instructions than scalar vertical reads, ZERO stack spills, hoisted `vrn`. */
#define SME2_VG4_REDUCE_STORE(T_LO, T_HI, VRN, PROWS, BASE_ROW, Y0, SC0, DSC0, FAST0)            \
    do {                                                                                         \
        svint32_t _s01 = svadd_s32_x(pt, svget4_s32((T_LO), 0), svlsl_n_s32_x(pt, svget4_s32((T_LO), 1), 1u)); \
        svint32_t _s23 = svadd_s32_x(pt, svget4_s32((T_LO), 2), svlsl_n_s32_x(pt, svget4_s32((T_LO), 3), 1u)); \
        svint32_t _s45 = svadd_s32_x(pt, svget4_s32((T_HI), 0), svlsl_n_s32_x(pt, svget4_s32((T_HI), 1), 1u)); \
        svint32_t _s67 = svsub_s32_x(pt, svget4_s32((T_HI), 2), svlsl_n_s32_x(pt, svget4_s32((T_HI), 3), 1u)); \
        svint32_t _s03 = svadd_s32_x(pt, _s01, svlsl_n_s32_x(pt, _s23, 2u));                     \
        svint32_t _s47 = svadd_s32_x(pt, _s45, svlsl_n_s32_x(pt, _s67, 2u));                     \
        svint32_t _a0  = svadd_s32_x(pt, _s03, svlsl_n_s32_x(pt, _s47, 4u));                     \
        sme2_t2_store_ver_vec(acc_tmp, (BASE_ROW), M, (Y0), (SC0), (DSC0), _a0, (VRN), (PROWS), (FAST0)); \
    } while (0)

#define SME2_READ_VER_SINGLE(TILE_ID, BASE_ROW, Y0, SC0, DSC0, FAST0)                            \
    do {                                                                                         \
        size_t _rb = (BASE_ROW);                                                                 \
        svbool_t _pr = svwhilelt_b32((uint64_t)_rb, (uint64_t)M);                                \
        svint32_t _vrn = svld1_s32(_pr, row_net_sum + _rb);                                      \
        svint32x4_t _lo = svread_ver_za32_s32_vg4((TILE_ID), 0u);                                \
        svint32x4_t _hi = svread_ver_za32_s32_vg4((TILE_ID), 4u);                                \
        SME2_VG4_REDUCE_STORE(_lo, _hi, _vrn, _pr, _rb, (Y0), (SC0), (DSC0), (FAST0));           \
    } while (0)

__arm_locally_streaming
__arm_new("za")
static void sme2_t2_worker_hoisted(
    const uint32_t *restrict W_blk16,
    const int32_t *restrict row_net_sum,
    const uint32_t *restrict x_bp16,
    float *restrict Y,
    float scale,
    double dscale,
    size_t M,
    size_t K32,
    size_t b0,
    size_t b1
) {
    const svbool_t pt = svptrue_b32();
    const bool fast_sc = (scale == scale && scale <= 1e25f && scale >= -1e25f);
    int32_t acc_tmp[16] __attribute__((aligned(64)));

    size_t b = b0;
    while (b < b1) {
        size_t n_tiles = b1 - b;
        if (n_tiles > 4u) n_tiles = 4u;
        svzero_za();

        const uint32_t *w0 = W_blk16 + (b + 0u) * K32 * 32u;
        const uint32_t *w1 = (n_tiles > 1u) ? (W_blk16 + (b + 1u) * K32 * 32u) : w0;
        const uint32_t *w2 = (n_tiles > 2u) ? (W_blk16 + (b + 2u) * K32 * 32u) : w0;
        const uint32_t *w3 = (n_tiles > 3u) ? (W_blk16 + (b + 3u) * K32 * 32u) : w0;

        if (n_tiles == 4u) {
            for (size_t k = 0; k < K32; k++) {
                svuint32_t vx = svld1_u32(pt, x_bp16 + k * 16u);
                const size_t off = k * 32u;
                svbmopa_za32_u32_m(0, pt, pt, svld1_u32(pt, w0 + off), vx);
                svbmops_za32_u32_m(0, pt, pt, svld1_u32(pt, w0 + off + 16u), vx);
                svbmopa_za32_u32_m(1, pt, pt, svld1_u32(pt, w1 + off), vx);
                svbmops_za32_u32_m(1, pt, pt, svld1_u32(pt, w1 + off + 16u), vx);
                svbmopa_za32_u32_m(2, pt, pt, svld1_u32(pt, w2 + off), vx);
                svbmops_za32_u32_m(2, pt, pt, svld1_u32(pt, w2 + off + 16u), vx);
                svbmopa_za32_u32_m(3, pt, pt, svld1_u32(pt, w3 + off), vx);
                svbmops_za32_u32_m(3, pt, pt, svld1_u32(pt, w3 + off + 16u), vx);
            }
            SME2_READ_VER_SINGLE(0, (b + 0u) * 16u, Y, scale, dscale, fast_sc);
            SME2_READ_VER_SINGLE(1, (b + 1u) * 16u, Y, scale, dscale, fast_sc);
            SME2_READ_VER_SINGLE(2, (b + 2u) * 16u, Y, scale, dscale, fast_sc);
            SME2_READ_VER_SINGLE(3, (b + 3u) * 16u, Y, scale, dscale, fast_sc);
        } else {
            for (size_t k = 0; k < K32; k++) {
                svuint32_t vx = svld1_u32(pt, x_bp16 + k * 16u);
                const size_t off = k * 32u;
                svbmopa_za32_u32_m(0, pt, pt, svld1_u32(pt, w0 + off), vx);
                svbmops_za32_u32_m(0, pt, pt, svld1_u32(pt, w0 + off + 16u), vx);
                if (n_tiles > 1u) {
                    svbmopa_za32_u32_m(1, pt, pt, svld1_u32(pt, w1 + off), vx);
                    svbmops_za32_u32_m(1, pt, pt, svld1_u32(pt, w1 + off + 16u), vx);
                }
                if (n_tiles > 2u) {
                    svbmopa_za32_u32_m(2, pt, pt, svld1_u32(pt, w2 + off), vx);
                    svbmops_za32_u32_m(2, pt, pt, svld1_u32(pt, w2 + off + 16u), vx);
                }
            }
            SME2_READ_VER_SINGLE(0, (b + 0u) * 16u, Y, scale, dscale, fast_sc);
            if (n_tiles > 1u) SME2_READ_VER_SINGLE(1, (b + 1u) * 16u, Y, scale, dscale, fast_sc);
            if (n_tiles > 2u) SME2_READ_VER_SINGLE(2, (b + 2u) * 16u, Y, scale, dscale, fast_sc);
        }
        b += n_tiles;
    }
}
#undef SME2_READ_VER_SINGLE

#if defined(__APPLE__)
typedef struct {
    const phase_bitnet_t2_t *w;
    const uint32_t *x_bp16;
    float *Y;
    float scale;
    double dscale;
    size_t chunks;
} Sme2T2Ctx;

static void sme2_t2_gcd_worker(void *vctx, size_t c) {
    const Sme2T2Ctx *ctx = (const Sme2T2Ctx *)vctx;
    size_t b0 = c * ctx->w->n_blk16 / ctx->chunks;
    size_t b1 = (c + 1u) * ctx->w->n_blk16 / ctx->chunks;
    if (b0 < b1) {
        sme2_t2_worker_hoisted(
            ctx->w->w200_blk16,
            ctx->w->row_net_sum,
            ctx->x_bp16,
            ctx->Y,
            ctx->scale,
            ctx->dscale,
            ctx->w->M,
            ctx->w->K32,
            b0,
            b1
        );
    }
}
#endif
#endif /* PHASE_BITNET_USE_SME2 */

void phase_bitnet_cpu_ref_gemv_t2(
    const phase_bitnet_t2_t *w,
    const float *x,
    float *y,
    float w_scale
) {
    bitnet_ensure_init();
    if (w == NULL || x == NULL || y == NULL || w->M == 0u || w->K == 0u || !w->w200_rm) return;
    if (!isfinite(w_scale)) {
        memset(y, 0, w->M * sizeof(float));
        return;
    }
    int8_t *xq = (int8_t *)phase_bitnet_cpu_alloc128(w->K);
    if (xq == NULL) return;
    float act_sc = phase_bitnet_cpu_quant_act_f32_to_i8(x, w->K, xq, NULL);
    float scale = act_sc * w_scale;
    double dscale = (double)act_sc * (double)w_scale;
    const size_t K32 = w->K32;
    for (size_t m = 0; m < w->M; m++) {
        const uint32_t *rm = w->w200_rm + (m * K32) * 2u;
        int32_t acc = 0;
        for (size_t k = 0; k < w->K; k++) {
            size_t k32 = k >> 5;
            uint32_t bit = (uint32_t)(k & 31u);
            if ((rm[k32 * 2u + 0u] >> bit) & 1u) acc += (int32_t)xq[k];
            else if ((rm[k32 * 2u + 1u] >> bit) & 1u) acc -= (int32_t)xq[k];
        }
        y[m] = bitnet_safe_scale_f32(acc, scale, dscale);
    }
    phase_bitnet_cpu_free(xq, w->K);
}


/* ============================================================================
 * High-Speed Zero-Alloc CPU SIMD Ternary (1.58-bit `t2`) Fast Paths
 *   - x86_64 AVX-512F + AVX-512BW: 16-row blocked `__mmask32` int16 add/sub
 *   - x86_64 AVX-512F (no BW):     8-row blocked `__mmask16` int32 add/sub
 *   - x86_64 AVX2:                 4-row blocked bit-unpack + vpsignb/vpmaddubsw
 *   - ARM64 NEON (non-SME2):       4-row blocked vtst/vand/vsub/vpadalq_s8
 *   - Portable Scalar fallback:    4-row blocked LUT-4 (TL1-style) branchless
 *   - Multi-threading:             GCD on macOS, zero-alloc pthread pool on Linux
 * ============================================================================ */

typedef void (*bitnet_par_fn)(void *ctx, size_t tid, size_t n_threads);

#if defined(__APPLE__)
typedef struct {
    bitnet_par_fn fn;
    void *ctx;
    size_t n_threads;
} BitNetGcdParCtx;

static void bitnet_gcd_par_trampoline(void *raw, size_t tid) {
    const BitNetGcdParCtx *p = (const BitNetGcdParCtx *)raw;
    p->fn(p->ctx, tid, p->n_threads);
}

static size_t bitnet_cpu_hw_threads(void) {
    int ncpu = 1;
    size_t sz = sizeof(ncpu);
    if (sysctlbyname("hw.activecpu", &ncpu, &sz, NULL, 0) != 0 || ncpu < 1) {
        ncpu = 1;
    }
    if (ncpu > 16) ncpu = 16;
    return (size_t)ncpu;
}

static void bitnet_parallel_run(size_t n_threads, bitnet_par_fn fn, void *ctx) {
    if (n_threads <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    BitNetGcdParCtx p = { fn, ctx, n_threads };
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply_f(n_threads, q, &p, bitnet_gcd_par_trampoline);
}
#elif defined(__unix__) || defined(__linux__)
#define BITNET_MAX_POOL_WORKERS 15u

static pthread_mutex_t g_pool_dispatch_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pool_cv_start = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_pool_cv_done = PTHREAD_COND_INITIALIZER;
static pthread_t g_pool_threads[BITNET_MAX_POOL_WORKERS];
static size_t g_pool_wids[BITNET_MAX_POOL_WORKERS];
static size_t g_pool_n_workers = 0u;
static int g_pool_initialized = 0;
static int g_pool_shutdown = 0;
static uint64_t g_pool_epoch = 0u;
static bitnet_par_fn g_pool_fn = NULL;
static void *g_pool_ctx = NULL;
static size_t g_pool_active_threads = 1u;
static size_t g_pool_done_workers = 0u;

static void *bitnet_pool_worker_main(void *arg) {
    size_t wid = *(const size_t *)arg;
    uint64_t my_epoch = 0u;
    for (;;) {
        pthread_mutex_lock(&g_pool_mu);
        while (g_pool_epoch == my_epoch && !g_pool_shutdown) {
            pthread_cond_wait(&g_pool_cv_start, &g_pool_mu);
        }
        if (g_pool_shutdown) {
            pthread_mutex_unlock(&g_pool_mu);
            return NULL;
        }
        my_epoch = g_pool_epoch;
        bitnet_par_fn fn = g_pool_fn;
        void *ctx = g_pool_ctx;
        size_t nt = g_pool_active_threads;
        pthread_mutex_unlock(&g_pool_mu);

        if (wid < nt && fn != NULL) {
            fn(ctx, wid, nt);
            pthread_mutex_lock(&g_pool_mu);
            g_pool_done_workers++;
            if (g_pool_done_workers + 1u == nt) {
                pthread_cond_signal(&g_pool_cv_done);
            }
            pthread_mutex_unlock(&g_pool_mu);
        }
    }
}

static void bitnet_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool_mu);
    if (!g_pool_initialized || g_pool_shutdown) {
        pthread_mutex_unlock(&g_pool_mu);
        return;
    }
    g_pool_shutdown = 1;
    pthread_cond_broadcast(&g_pool_cv_start);
    size_t nw = g_pool_n_workers;
    pthread_mutex_unlock(&g_pool_mu);
    for (size_t i = 0u; i < nw; ++i) {
        pthread_join(g_pool_threads[i], NULL);
    }
}

static size_t bitnet_cpu_hw_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > (long)(BITNET_MAX_POOL_WORKERS + 1u)) {
        n = (long)(BITNET_MAX_POOL_WORKERS + 1u);
    }
    return (size_t)n;
}

static void bitnet_pool_ensure_init(void) {
    if (g_pool_initialized) return;
    size_t hw = bitnet_cpu_hw_threads();
    size_t want = (hw > 1u) ? (hw - 1u) : 0u;
    size_t created = 0u;
    for (size_t i = 0u; i < want; ++i) {
        g_pool_wids[i] = i + 1u;
        if (pthread_create(&g_pool_threads[i], NULL, bitnet_pool_worker_main, &g_pool_wids[i]) == 0) {
            created++;
        } else {
            break;
        }
    }
    g_pool_n_workers = created;
    g_pool_initialized = 1;
    if (created > 0u) {
        atexit(bitnet_pool_shutdown);
    }
}

static void bitnet_parallel_run(size_t n_threads, bitnet_par_fn fn, void *ctx) {
    if (n_threads <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    pthread_mutex_lock(&g_pool_dispatch_mu);
    bitnet_pool_ensure_init();
    size_t max_t = g_pool_n_workers + 1u;
    if (n_threads > max_t) n_threads = max_t;
    if (n_threads <= 1u) {
        pthread_mutex_unlock(&g_pool_dispatch_mu);
        fn(ctx, 0u, 1u);
        return;
    }

    pthread_mutex_lock(&g_pool_mu);
    g_pool_fn = fn;
    g_pool_ctx = ctx;
    g_pool_active_threads = n_threads;
    g_pool_done_workers = 0u;
    g_pool_epoch++;
    pthread_cond_broadcast(&g_pool_cv_start);
    pthread_mutex_unlock(&g_pool_mu);

    fn(ctx, 0u, n_threads);

    pthread_mutex_lock(&g_pool_mu);
    while (g_pool_done_workers + 1u < n_threads) {
        pthread_cond_wait(&g_pool_cv_done, &g_pool_mu);
    }
    pthread_mutex_unlock(&g_pool_mu);
    pthread_mutex_unlock(&g_pool_dispatch_mu);
}
#else
static size_t bitnet_cpu_hw_threads(void) { return 1u; }
static void bitnet_parallel_run(size_t n_threads, bitnet_par_fn fn, void *ctx) {
    (void)n_threads;
    fn(ctx, 0u, 1u);
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
/* ---- x86_64 AVX-512F + AVX-512BW 16-row blocked int16 masked add/sub ---- */
static void t2_avx512bw_gemv_blocks(
    const uint32_t *restrict W_blk16,
    const int16_t *restrict xq16,
    float *restrict y,
    float scale,
    double dscale,
    size_t M,
    size_t K32,
    size_t b0,
    size_t b1
) {
    const __m512i v_ones16 = _mm512_set1_epi16(1);
    const bool fast_sc = isfinite(scale) && scale <= 1e25f && scale >= -1e25f;
    const __m512 v_scale = _mm512_set1_ps(scale);

    for (size_t b = b0; b < b1; ++b) {
        const uint32_t *w_blk = W_blk16 + b * K32 * 32u;
        int32_t totals[16] = {0};

        for (size_t k0 = 0u; k0 < K32; k0 += 256u) {
            size_t k1 = k0 + 256u;
            if (k1 > K32) k1 = K32;

            __m512i a0  = _mm512_setzero_si512();
            __m512i a1  = _mm512_setzero_si512();
            __m512i a2  = _mm512_setzero_si512();
            __m512i a3  = _mm512_setzero_si512();
            __m512i a4  = _mm512_setzero_si512();
            __m512i a5  = _mm512_setzero_si512();
            __m512i a6  = _mm512_setzero_si512();
            __m512i a7  = _mm512_setzero_si512();
            __m512i a8  = _mm512_setzero_si512();
            __m512i a9  = _mm512_setzero_si512();
            __m512i a10 = _mm512_setzero_si512();
            __m512i a11 = _mm512_setzero_si512();
            __m512i a12 = _mm512_setzero_si512();
            __m512i a13 = _mm512_setzero_si512();
            __m512i a14 = _mm512_setzero_si512();
            __m512i a15 = _mm512_setzero_si512();

            for (size_t k = k0; k < k1; ++k) {
                __m512i vx = _mm512_load_si512((const void *)(xq16 + k * 32u));
                const uint32_t *wp = w_blk + k * 32u;
                const uint32_t *wn = wp + 16u;

                a0  = _mm512_mask_add_epi16(a0,  (__mmask32)wp[0],  a0,  vx);
                a0  = _mm512_mask_sub_epi16(a0,  (__mmask32)wn[0],  a0,  vx);
                a1  = _mm512_mask_add_epi16(a1,  (__mmask32)wp[1],  a1,  vx);
                a1  = _mm512_mask_sub_epi16(a1,  (__mmask32)wn[1],  a1,  vx);
                a2  = _mm512_mask_add_epi16(a2,  (__mmask32)wp[2],  a2,  vx);
                a2  = _mm512_mask_sub_epi16(a2,  (__mmask32)wn[2],  a2,  vx);
                a3  = _mm512_mask_add_epi16(a3,  (__mmask32)wp[3],  a3,  vx);
                a3  = _mm512_mask_sub_epi16(a3,  (__mmask32)wn[3],  a3,  vx);
                a4  = _mm512_mask_add_epi16(a4,  (__mmask32)wp[4],  a4,  vx);
                a4  = _mm512_mask_sub_epi16(a4,  (__mmask32)wn[4],  a4,  vx);
                a5  = _mm512_mask_add_epi16(a5,  (__mmask32)wp[5],  a5,  vx);
                a5  = _mm512_mask_sub_epi16(a5,  (__mmask32)wn[5],  a5,  vx);
                a6  = _mm512_mask_add_epi16(a6,  (__mmask32)wp[6],  a6,  vx);
                a6  = _mm512_mask_sub_epi16(a6,  (__mmask32)wn[6],  a6,  vx);
                a7  = _mm512_mask_add_epi16(a7,  (__mmask32)wp[7],  a7,  vx);
                a7  = _mm512_mask_sub_epi16(a7,  (__mmask32)wn[7],  a7,  vx);
                a8  = _mm512_mask_add_epi16(a8,  (__mmask32)wp[8],  a8,  vx);
                a8  = _mm512_mask_sub_epi16(a8,  (__mmask32)wn[8],  a8,  vx);
                a9  = _mm512_mask_add_epi16(a9,  (__mmask32)wp[9],  a9,  vx);
                a9  = _mm512_mask_sub_epi16(a9,  (__mmask32)wn[9],  a9,  vx);
                a10 = _mm512_mask_add_epi16(a10, (__mmask32)wp[10], a10, vx);
                a10 = _mm512_mask_sub_epi16(a10, (__mmask32)wn[10], a10, vx);
                a11 = _mm512_mask_add_epi16(a11, (__mmask32)wp[11], a11, vx);
                a11 = _mm512_mask_sub_epi16(a11, (__mmask32)wn[11], a11, vx);
                a12 = _mm512_mask_add_epi16(a12, (__mmask32)wp[12], a12, vx);
                a12 = _mm512_mask_sub_epi16(a12, (__mmask32)wn[12], a12, vx);
                a13 = _mm512_mask_add_epi16(a13, (__mmask32)wp[13], a13, vx);
                a13 = _mm512_mask_sub_epi16(a13, (__mmask32)wn[13], a13, vx);
                a14 = _mm512_mask_add_epi16(a14, (__mmask32)wp[14], a14, vx);
                a14 = _mm512_mask_sub_epi16(a14, (__mmask32)wn[14], a14, vx);
                a15 = _mm512_mask_add_epi16(a15, (__mmask32)wp[15], a15, vx);
                a15 = _mm512_mask_sub_epi16(a15, (__mmask32)wn[15], a15, vx);
            }

            totals[0]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a0,  v_ones16));
            totals[1]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a1,  v_ones16));
            totals[2]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a2,  v_ones16));
            totals[3]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a3,  v_ones16));
            totals[4]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a4,  v_ones16));
            totals[5]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a5,  v_ones16));
            totals[6]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a6,  v_ones16));
            totals[7]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a7,  v_ones16));
            totals[8]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a8,  v_ones16));
            totals[9]  += _mm512_reduce_add_epi32(_mm512_madd_epi16(a9,  v_ones16));
            totals[10] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a10, v_ones16));
            totals[11] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a11, v_ones16));
            totals[12] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a12, v_ones16));
            totals[13] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a13, v_ones16));
            totals[14] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a14, v_ones16));
            totals[15] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a15, v_ones16));
        }

        size_t rbase = b * 16u;
        if (fast_sc && rbase + 16u <= M) {
            __m512i vt = _mm512_loadu_si512((const void *)totals);
            __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(vt), v_scale);
            _mm512_storeu_ps(y + rbase, vf);
        } else {
            for (size_t r = 0u; r < 16u && rbase + r < M; ++r) {
                y[rbase + r] = bitnet_safe_scale_f32(totals[r], scale, dscale);
            }
        }
    }
}

/* Weight-stationary 4-token x 4-row AVX-512BW GEMM kernel (4x weight reuse) */
static void t2_avx512bw_gemm4_blocks(
    const uint32_t *restrict W_blk16,
    const int16_t *const *xq16_ptrs,
    size_t nt,
    float *const *y_ptrs,
    const float *fsc,
    const double *dsc,
    size_t M,
    size_t K32,
    size_t b0,
    size_t b1
) {
    if (nt == 1u) {
        t2_avx512bw_gemv_blocks(W_blk16, xq16_ptrs[0], y_ptrs[0], fsc[0], dsc[0], M, K32, b0, b1);
        return;
    }
    const __m512i v_ones16 = _mm512_set1_epi16(1);
    const int16_t *x0 = xq16_ptrs[0];
    const int16_t *x1 = xq16_ptrs[1];
    const int16_t *x2 = (nt > 2u) ? xq16_ptrs[2] : x0;
    const int16_t *x3 = (nt > 3u) ? xq16_ptrs[3] : x0;

    for (size_t b = b0; b < b1; ++b) {
        const uint32_t *w_blk = W_blk16 + b * K32 * 32u;
        size_t rbase = b * 16u;

        if (nt == 4u) {
            for (size_t r0 = 0u; r0 < 16u && rbase + r0 < M; r0 += 4u) {
                int32_t tot[4][4] = {{0}};
                for (size_t k0 = 0u; k0 < K32; k0 += 256u) {
                    size_t k1 = k0 + 256u;
                    if (k1 > K32) k1 = K32;
                    __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
                    __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(), a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
                    __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512(), a22 = _mm512_setzero_si512(), a23 = _mm512_setzero_si512();
                    __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512(), a32 = _mm512_setzero_si512(), a33 = _mm512_setzero_si512();

                    for (size_t k = k0; k < k1; ++k) {
                        __m512i vx0 = _mm512_load_si512((const void *)(x0 + k * 32u));
                        __m512i vx1 = _mm512_load_si512((const void *)(x1 + k * 32u));
                        __m512i vx2 = _mm512_load_si512((const void *)(x2 + k * 32u));
                        __m512i vx3 = _mm512_load_si512((const void *)(x3 + k * 32u));
                        const uint32_t *wp = w_blk + k * 32u + r0;
                        const uint32_t *wn = wp + 16u;

                        __mmask32 mp0 = (__mmask32)wp[0], mn0 = (__mmask32)wn[0];
                        a00 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a00, mp0, a00, vx0), mn0, a00, vx0);
                        a01 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a01, mp0, a01, vx1), mn0, a01, vx1);
                        a02 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a02, mp0, a02, vx2), mn0, a02, vx2);
                        a03 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a03, mp0, a03, vx3), mn0, a03, vx3);

                        __mmask32 mp1 = (__mmask32)wp[1], mn1 = (__mmask32)wn[1];
                        a10 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a10, mp1, a10, vx0), mn1, a10, vx0);
                        a11 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a11, mp1, a11, vx1), mn1, a11, vx1);
                        a12 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a12, mp1, a12, vx2), mn1, a12, vx2);
                        a13 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a13, mp1, a13, vx3), mn1, a13, vx3);

                        __mmask32 mp2 = (__mmask32)wp[2], mn2 = (__mmask32)wn[2];
                        a20 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a20, mp2, a20, vx0), mn2, a20, vx0);
                        a21 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a21, mp2, a21, vx1), mn2, a21, vx1);
                        a22 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a22, mp2, a22, vx2), mn2, a22, vx2);
                        a23 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a23, mp2, a23, vx3), mn2, a23, vx3);

                        __mmask32 mp3 = (__mmask32)wp[3], mn3 = (__mmask32)wn[3];
                        a30 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a30, mp3, a30, vx0), mn3, a30, vx0);
                        a31 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a31, mp3, a31, vx1), mn3, a31, vx1);
                        a32 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a32, mp3, a32, vx2), mn3, a32, vx2);
                        a33 = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(a33, mp3, a33, vx3), mn3, a33, vx3);
                    }
                    tot[0][0] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a00, v_ones16));
                    tot[0][1] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a01, v_ones16));
                    tot[0][2] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a02, v_ones16));
                    tot[0][3] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a03, v_ones16));
                    tot[1][0] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a10, v_ones16));
                    tot[1][1] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a11, v_ones16));
                    tot[1][2] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a12, v_ones16));
                    tot[1][3] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a13, v_ones16));
                    tot[2][0] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a20, v_ones16));
                    tot[2][1] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a21, v_ones16));
                    tot[2][2] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a22, v_ones16));
                    tot[2][3] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a23, v_ones16));
                    tot[3][0] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a30, v_ones16));
                    tot[3][1] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a31, v_ones16));
                    tot[3][2] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a32, v_ones16));
                    tot[3][3] += _mm512_reduce_add_epi32(_mm512_madd_epi16(a33, v_ones16));
                }
                for (size_t r = 0u; r < 4u && rbase + r0 + r < M; ++r) {
                    size_t row = rbase + r0 + r;
                    for (size_t t = 0u; t < 4u; ++t) {
                        y_ptrs[t][row] = bitnet_safe_scale_f32(tot[r][t], fsc[t], dsc[t]);
                    }
                }
            }
        } else {
            for (size_t t = 0u; t < nt; ++t) {
                t2_avx512bw_gemv_blocks(W_blk16, xq16_ptrs[t], y_ptrs[t], fsc[t], dsc[t], M, K32, b, b + 1u);
            }
        }
    }
}

#elif defined(__AVX512F__)
/* ---- x86_64 AVX-512F (without AVX-512BW) 8-row blocked int32 masked add/sub ---- */
static void t2_avx512f_gemv_blocks(
    const uint32_t *restrict W_blk16,
    const int32_t *restrict xq32,
    float *restrict y,
    float scale,
    double dscale,
    size_t M,
    size_t K32,
    size_t b0,
    size_t b1
) {
    for (size_t b = b0; b < b1; ++b) {
        const uint32_t *w_blk = W_blk16 + b * K32 * 32u;
        size_t rbase = b * 16u;
        for (size_t r0 = 0u; r0 < 16u && rbase + r0 < M; r0 += 8u) {
            __m512i a[8];
            for (int r = 0; r < 8; ++r) a[r] = _mm512_setzero_si512();
            for (size_t k = 0u; k < K32; ++k) {
                __m512i vlo = _mm512_load_si512((const void *)(xq32 + k * 32u));
                __m512i vhi = _mm512_load_si512((const void *)(xq32 + k * 32u + 16u));
                const uint32_t *wp = w_blk + k * 32u + r0;
                const uint32_t *wn = wp + 16u;
                for (int r = 0; r < 8; ++r) {
                    uint32_t p = wp[r], n = wn[r];
                    a[r] = _mm512_mask_add_epi32(a[r], (__mmask16)(p & 0xFFFFu), a[r], vlo);
                    a[r] = _mm512_mask_sub_epi32(a[r], (__mmask16)(n & 0xFFFFu), a[r], vlo);
                    a[r] = _mm512_mask_add_epi32(a[r], (__mmask16)(p >> 16), a[r], vhi);
                    a[r] = _mm512_mask_sub_epi32(a[r], (__mmask16)(n >> 16), a[r], vhi);
                }
            }
            for (size_t r = 0u; r < 8u && rbase + r0 + r < M; ++r) {
                int32_t acc = _mm512_reduce_add_epi32(a[r]);
                y[rbase + r0 + r] = bitnet_safe_scale_f32(acc, scale, dscale);
            }
        }
    }
}

#elif defined(__AVX2__)
/* ---- x86_64 AVX2 4-row blocked bit-unpack + vpsignb / vpmaddubsw ---- */
static inline int32_t avx2_hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

static void t2_avx2_gemv_blocks(
    const uint32_t *restrict W_blk16,
    const int8_t *restrict xq,
    float *restrict y,
    float scale,
    double dscale,
    size_t M,
    size_t K32,
    size_t b0,
    size_t b1
) {
    const __m256i shuf_byte = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
    );
    const __m256i bit_mask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)0x80, 1,2,4,8,16,32,64,(char)0x80,
        1,2,4,8,16,32,64,(char)0x80, 1,2,4,8,16,32,64,(char)0x80
    );
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    for (size_t b = b0; b < b1; ++b) {
        const uint32_t *w_blk = W_blk16 + b * K32 * 32u;
        size_t rbase = b * 16u;
        for (size_t r0 = 0u; r0 < 16u && rbase + r0 < M; r0 += 4u) {
            __m256i acc32_0 = _mm256_setzero_si256();
            __m256i acc32_1 = _mm256_setzero_si256();
            __m256i acc32_2 = _mm256_setzero_si256();
            __m256i acc32_3 = _mm256_setzero_si256();

            for (size_t k0 = 0u; k0 < K32; k0 += 128u) {
                size_t k1 = k0 + 128u;
                if (k1 > K32) k1 = K32;
                __m256i acc16_0 = _mm256_setzero_si256();
                __m256i acc16_1 = _mm256_setzero_si256();
                __m256i acc16_2 = _mm256_setzero_si256();
                __m256i acc16_3 = _mm256_setzero_si256();

                for (size_t k = k0; k < k1; ++k) {
                    __m256i vx = _mm256_load_si256((const __m256i *)(xq + k * 32u));
                    const uint32_t *wp = w_blk + k * 32u + r0;
                    const uint32_t *wn = wp + 16u;

#define AVX2_T2_STEP(ACC16, IDX)                                                                       \
    do {                                                                                               \
        __m256i _bp = _mm256_shuffle_epi8(_mm256_set1_epi32((int)wp[(IDX)]), shuf_byte);               \
        __m256i _bn = _mm256_shuffle_epi8(_mm256_set1_epi32((int)wn[(IDX)]), shuf_byte);               \
        __m256i _mp = _mm256_cmpeq_epi8(_mm256_and_si256(_bp, bit_mask), bit_mask);                    \
        __m256i _mn = _mm256_cmpeq_epi8(_mm256_and_si256(_bn, bit_mask), bit_mask);                    \
        __m256i _wi = _mm256_sub_epi8(_mn, _mp);                                                       \
        __m256i _pr = _mm256_sign_epi8(vx, _wi);                                                       \
        (ACC16) = _mm256_add_epi16((ACC16), _mm256_maddubs_epi16(ones_u8, _pr));                       \
    } while (0)
                    AVX2_T2_STEP(acc16_0, 0);
                    AVX2_T2_STEP(acc16_1, 1);
                    AVX2_T2_STEP(acc16_2, 2);
                    AVX2_T2_STEP(acc16_3, 3);
#undef AVX2_T2_STEP
                }
                acc32_0 = _mm256_add_epi32(acc32_0, _mm256_madd_epi16(acc16_0, ones_i16));
                acc32_1 = _mm256_add_epi32(acc32_1, _mm256_madd_epi16(acc16_1, ones_i16));
                acc32_2 = _mm256_add_epi32(acc32_2, _mm256_madd_epi16(acc16_2, ones_i16));
                acc32_3 = _mm256_add_epi32(acc32_3, _mm256_madd_epi16(acc16_3, ones_i16));
            }
            int32_t res[4] = {
                avx2_hsum_epi32(acc32_0),
                avx2_hsum_epi32(acc32_1),
                avx2_hsum_epi32(acc32_2),
                avx2_hsum_epi32(acc32_3)
            };
            for (size_t r = 0u; r < 4u && rbase + r0 + r < M; ++r) {
                y[rbase + r0 + r] = bitnet_safe_scale_f32(res[r], scale, dscale);
            }
        }
    }
}

#elif defined(__ARM_NEON)
/* ---- ARM64 NEON 4-row blocked bit-unpack + vand/vsub/vpadalq_s8 ---- */
static void t2_neon_gemv_blocks(
    const uint32_t *restrict W_blk16,
    const int8_t *restrict xq,
    float *restrict y,
    float scale,
    double dscale,
    size_t M,
    size_t K32,
    size_t b0,
    size_t b1
) {
    static const uint8_t kShufLo[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    static const uint8_t kShufHi[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const uint8_t kBitMask[16] = {
        1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u
    };
    const uint8x16_t v_slo = vld1q_u8(kShufLo);
    const uint8x16_t v_shi = vld1q_u8(kShufHi);
    const uint8x16_t v_bm  = vld1q_u8(kBitMask);

    for (size_t b = b0; b < b1; ++b) {
        const uint32_t *w_blk = W_blk16 + b * K32 * 32u;
        size_t rbase = b * 16u;
        for (size_t r0 = 0u; r0 < 16u && rbase + r0 < M; r0 += 4u) {
            int32x4_t acc32[4];
            for (int r = 0; r < 4; ++r) acc32[r] = vdupq_n_s32(0);

            for (size_t k0 = 0u; k0 < K32; k0 += 64u) {
                size_t k1 = k0 + 64u;
                if (k1 > K32) k1 = K32;
                int16x8_t acc16[4];
                for (int r = 0; r < 4; ++r) acc16[r] = vdupq_n_s16(0);

                for (size_t k = k0; k < k1; ++k) {
                    int8x16_t vx0 = vld1q_s8(xq + k * 32u);
                    int8x16_t vx1 = vld1q_s8(xq + k * 32u + 16u);
                    const uint32_t *wp = w_blk + k * 32u + r0;
                    const uint32_t *wn = wp + 16u;
                    for (int r = 0; r < 4; ++r) {
                        uint8x16_t vp = vreinterpretq_u8_u32(vdupq_n_u32(wp[r]));
                        uint8x16_t vn = vreinterpretq_u8_u32(vdupq_n_u32(wn[r]));
                        int8x16_t mp0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vp, v_slo), v_bm));
                        int8x16_t mn0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vn, v_slo), v_bm));
                        int8x16_t c0  = vsubq_s8(vandq_s8(vx0, mp0), vandq_s8(vx0, mn0));
                        acc16[r] = vpadalq_s8(acc16[r], c0);

                        int8x16_t mp1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vp, v_shi), v_bm));
                        int8x16_t mn1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vn, v_shi), v_bm));
                        int8x16_t c1  = vsubq_s8(vandq_s8(vx1, mp1), vandq_s8(vx1, mn1));
                        acc16[r] = vpadalq_s8(acc16[r], c1);
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    acc32[r] = vpadalq_s16(acc32[r], acc16[r]);
                }
            }
            for (size_t r = 0u; r < 4u && rbase + r0 + r < M; ++r) {
                int32_t acc = vaddvq_s32(acc32[r]);
                y[rbase + r0 + r] = bitnet_safe_scale_f32(acc, scale, dscale);
            }
        }
    }
}

#else
/* ---- Portable Scalar LUT-4 (TL1-style) 4-row blocked branchless fallback ---- */
static void t2_build_lut4(const int8_t *xq, size_t K32, int16_t *lut) {
    for (size_t k = 0u; k < K32; ++k) {
        const int8_t *xk = xq + k * 32u;
        for (size_t nib = 0u; nib < 8u; ++nib) {
            int16_t x0 = (int16_t)xk[nib * 4u + 0u];
            int16_t x1 = (int16_t)xk[nib * 4u + 1u];
            int16_t x2 = (int16_t)xk[nib * 4u + 2u];
            int16_t x3 = (int16_t)xk[nib * 4u + 3u];
            int16_t *L = lut + (k * 8u + nib) * 16u;
            L[0]  = 0;
            L[1]  = x0;
            L[2]  = x1;
            L[3]  = (int16_t)(x0 + x1);
            L[4]  = x2;
            L[5]  = (int16_t)(x0 + x2);
            L[6]  = (int16_t)(x1 + x2);
            L[7]  = (int16_t)(x0 + x1 + x2);
            L[8]  = x3;
            L[9]  = (int16_t)(x0 + x3);
            L[10] = (int16_t)(x1 + x3);
            L[11] = (int16_t)(x0 + x1 + x3);
            L[12] = (int16_t)(x2 + x3);
            L[13] = (int16_t)(x0 + x2 + x3);
            L[14] = (int16_t)(x1 + x2 + x3);
            L[15] = (int16_t)(x0 + x1 + x2 + x3);
        }
    }
}

static void t2_scalar_lut4_gemv_blocks(
    const uint32_t *restrict W_blk16,
    const int16_t *restrict lut,
    float *restrict y,
    float scale,
    double dscale,
    size_t M,
    size_t K32,
    size_t b0,
    size_t b1
) {
    for (size_t b = b0; b < b1; ++b) {
        const uint32_t *w_blk = W_blk16 + b * K32 * 32u;
        size_t rbase = b * 16u;
        for (size_t r0 = 0u; r0 < 16u && rbase + r0 < M; r0 += 4u) {
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (size_t k = 0u; k < K32; ++k) {
                const int16_t *L = lut + k * 128u;
                const uint32_t *wp = w_blk + k * 32u + r0;
                const uint32_t *wn = wp + 16u;

#define LUT4_ACC(ACC, P, N)                                                            \
    do {                                                                               \
        uint32_t _p = (P), _n = (N);                                                   \
        (ACC) += (int32_t)L[0u   + (_p & 15u)]        - (int32_t)L[0u   + (_n & 15u)]  \
               + (int32_t)L[16u  + ((_p >> 4) & 15u)] - (int32_t)L[16u  + ((_n >> 4) & 15u)]  \
               + (int32_t)L[32u  + ((_p >> 8) & 15u)] - (int32_t)L[32u  + ((_n >> 8) & 15u)]  \
               + (int32_t)L[48u  + ((_p >> 12) & 15u)]- (int32_t)L[48u  + ((_n >> 12) & 15u)] \
               + (int32_t)L[64u  + ((_p >> 16) & 15u)]- (int32_t)L[64u  + ((_n >> 16) & 15u)] \
               + (int32_t)L[80u  + ((_p >> 20) & 15u)]- (int32_t)L[80u  + ((_n >> 20) & 15u)] \
               + (int32_t)L[96u  + ((_p >> 24) & 15u)]- (int32_t)L[96u  + ((_n >> 24) & 15u)] \
               + (int32_t)L[112u + ((_p >> 28) & 15u)]- (int32_t)L[112u + ((_n >> 28) & 15u)]; \
    } while (0)
                LUT4_ACC(a0, wp[0], wn[0]);
                LUT4_ACC(a1, wp[1], wn[1]);
                LUT4_ACC(a2, wp[2], wn[2]);
                LUT4_ACC(a3, wp[3], wn[3]);
#undef LUT4_ACC
            }
            int32_t res[4] = { a0, a1, a2, a3 };
            for (size_t r = 0u; r < 4u && rbase + r0 + r < M; ++r) {
                y[rbase + r0 + r] = bitnet_safe_scale_f32(res[r], scale, dscale);
            }
        }
    }
}
#endif

typedef struct {
    const phase_bitnet_t2_t *w;
    const void *x_prep;
    float *y;
    float scale;
    double dscale;
} T2SimdGemvCtx;

static void t2_simd_gemv_par_worker(void *raw, size_t tid, size_t n_threads) {
    const T2SimdGemvCtx *c = (const T2SimdGemvCtx *)raw;
    size_t b0 = (tid * c->w->n_blk16) / n_threads;
    size_t b1 = ((tid + 1u) * c->w->n_blk16) / n_threads;
    if (b0 >= b1) return;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    t2_avx512bw_gemv_blocks(
        c->w->w200_blk16, (const int16_t *)c->x_prep, c->y,
        c->scale, c->dscale, c->w->M, c->w->K32, b0, b1
    );
#elif defined(__AVX512F__)
    t2_avx512f_gemv_blocks(
        c->w->w200_blk16, (const int32_t *)c->x_prep, c->y,
        c->scale, c->dscale, c->w->M, c->w->K32, b0, b1
    );
#elif defined(__AVX2__)
    t2_avx2_gemv_blocks(
        c->w->w200_blk16, (const int8_t *)c->x_prep, c->y,
        c->scale, c->dscale, c->w->M, c->w->K32, b0, b1
    );
#elif defined(__ARM_NEON)
    t2_neon_gemv_blocks(
        c->w->w200_blk16, (const int8_t *)c->x_prep, c->y,
        c->scale, c->dscale, c->w->M, c->w->K32, b0, b1
    );
#else
    t2_scalar_lut4_gemv_blocks(
        c->w->w200_blk16, (const int16_t *)c->x_prep, c->y,
        c->scale, c->dscale, c->w->M, c->w->K32, b0, b1
    );
#endif
}

static size_t t2_choose_threads(size_t M, size_t K, size_t n_blk16, size_t batch_mult) {
    size_t hw = bitnet_cpu_hw_threads();
    if (hw <= 1u || n_blk16 < 8u) return 1u;
    size_t work = 0u;
    if (!bitnet_checked_mul(M, K, &work) || !bitnet_checked_mul(work, batch_mult, &work)) {
        return 1u;
    }
    if (work < 1500000u) return 1u;
    size_t nt = hw;
    if (nt > n_blk16 / 4u) nt = n_blk16 / 4u;
    if (nt < 1u) nt = 1u;
    return nt;
}

static void t2_simd_gemv_dispatch(
    const phase_bitnet_t2_t *w,
    const float *x,
    float *y,
    float w_scale
) {
    const size_t K = w->K;
    const size_t K32 = w->K32;
    const size_t K_pad = K32 * 32u;

    int8_t xq_stack[16384] __attribute__((aligned(64)));
    bool xq_heap = (K_pad > sizeof(xq_stack));
    int8_t *xq = xq_heap ? (int8_t *)phase_bitnet_cpu_alloc128(K_pad) : xq_stack;
    if (xq == NULL) return;

    float act_sc = phase_bitnet_cpu_quant_act_f32_to_i8(x, K, xq, NULL);
    if (K < K_pad) {
        memset(xq + K, 0, K_pad - K);
    }
    float scale = act_sc * w_scale;
    double dscale = (double)act_sc * (double)w_scale;
    size_t n_threads = t2_choose_threads(w->M, K, w->n_blk16, 1u);

#if defined(__AVX512F__) && defined(__AVX512BW__)
    int16_t x16_stack[16384] __attribute__((aligned(64)));
    bool x16_heap = (K_pad > 16384u);
    int16_t *xq16 = x16_heap ? (int16_t *)phase_bitnet_cpu_alloc128(K_pad * sizeof(int16_t)) : x16_stack;
    if (xq16 == NULL) {
        if (xq_heap) phase_bitnet_cpu_free(xq, K_pad);
        return;
    }
    for (size_t k = 0u; k < K_pad; k += 32u) {
        __m256i v8 = _mm256_load_si256((const __m256i *)(xq + k));
        _mm512_store_si512((void *)(xq16 + k), _mm512_cvtepi8_epi16(v8));
    }
    T2SimdGemvCtx ctx = { w, xq16, y, scale, dscale };
    bitnet_parallel_run(n_threads, t2_simd_gemv_par_worker, &ctx);
    if (x16_heap) phase_bitnet_cpu_free(xq16, K_pad * sizeof(int16_t));
#elif defined(__AVX512F__)
    int32_t x32_stack[8192] __attribute__((aligned(64)));
    bool x32_heap = (K_pad > 8192u);
    int32_t *xq32 = x32_heap ? (int32_t *)phase_bitnet_cpu_alloc128(K_pad * sizeof(int32_t)) : x32_stack;
    if (xq32 == NULL) {
        if (xq_heap) phase_bitnet_cpu_free(xq, K_pad);
        return;
    }
    for (size_t k = 0u; k < K_pad; k += 16u) {
        __m128i v8 = _mm_load_si128((const __m128i *)(xq + k));
        _mm512_store_si512((void *)(xq32 + k), _mm512_cvtepi8_epi32(v8));
    }
    T2SimdGemvCtx ctx = { w, xq32, y, scale, dscale };
    bitnet_parallel_run(n_threads, t2_simd_gemv_par_worker, &ctx);
    if (x32_heap) phase_bitnet_cpu_free(xq32, K_pad * sizeof(int32_t));
#elif defined(__AVX2__) || defined(__ARM_NEON)
    T2SimdGemvCtx ctx = { w, xq, y, scale, dscale };
    bitnet_parallel_run(n_threads, t2_simd_gemv_par_worker, &ctx);
#else
    size_t lut_elems = K32 * 128u;
    int16_t lut_stack[16384] __attribute__((aligned(64)));
    bool lut_heap = (lut_elems > 16384u);
    int16_t *lut = lut_heap ? (int16_t *)phase_bitnet_cpu_alloc128(lut_elems * sizeof(int16_t)) : lut_stack;
    if (lut == NULL) {
        if (xq_heap) phase_bitnet_cpu_free(xq, K_pad);
        return;
    }
    t2_build_lut4(xq, K32, lut);
    T2SimdGemvCtx ctx = { w, lut, y, scale, dscale };
    bitnet_parallel_run(n_threads, t2_simd_gemv_par_worker, &ctx);
    if (lut_heap) phase_bitnet_cpu_free(lut, lut_elems * sizeof(int16_t));
#endif

    if (xq_heap) {
        phase_bitnet_cpu_free(xq, K_pad);
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
typedef struct {
    const phase_bitnet_t2_t *w;
    const int16_t *xq16_ptrs[4];
    size_t nt;
    float *y_ptrs[4];
    float fsc[4];
    double dsc[4];
} T2Avx512Gemm4Ctx;

static void t2_avx512bw_gemm4_par_worker(void *raw, size_t tid, size_t n_threads) {
    const T2Avx512Gemm4Ctx *c = (const T2Avx512Gemm4Ctx *)raw;
    size_t b0 = (tid * c->w->n_blk16) / n_threads;
    size_t b1 = ((tid + 1u) * c->w->n_blk16) / n_threads;
    if (b0 >= b1) return;
    t2_avx512bw_gemm4_blocks(
        c->w->w200_blk16, c->xq16_ptrs, c->nt, c->y_ptrs, c->fsc, c->dsc,
        c->w->M, c->w->K32, b0, b1
    );
}
#endif

void phase_bitnet_cpu_gemv_t2(
    const phase_bitnet_t2_t *w,
    const float *x,
    float *y,
    float w_scale
) {
    bitnet_ensure_init();
    if (w == NULL || x == NULL || y == NULL || w->M == 0u || w->K == 0u || !w->w200_blk16) return;
    if (!isfinite(w_scale)) {
        memset(y, 0, w->M * sizeof(float));
        return;
    }
#if PHASE_BITNET_USE_SME2
    if (!g_bitnet_has_sme2) {
        t2_simd_gemv_dispatch(w, x, y, w_scale);
        return;
    }
    size_t bp_u32 = 0u, bp_bytes = 0u;
    if (!bitnet_checked_mul(w->K32, 16u, &bp_u32) ||
        !bitnet_checked_mul(bp_u32, sizeof(uint32_t), &bp_bytes)) {
        return;
    }
    uint32_t stack_bp[4096] __attribute__((aligned(64)));
    bool use_heap = (bp_u32 > 4096u);
    uint32_t *x_bp16 = use_heap
        ? (uint32_t *)phase_bitnet_cpu_alloc128(bp_bytes)
        : stack_bp;
    if (x_bp16 == NULL) return;
    float act_sc = phase_bitnet_cpu_quant_act_f32_to_i8(x, w->K, NULL, x_bp16);
    float scale = act_sc * w_scale;
    double dscale = (double)act_sc * (double)w_scale;

#if defined(__APPLE__)
    size_t work = 0u;
    size_t chunks = 1u;
    if (w->n_blk16 >= 64u && bitnet_checked_mul(w->M, w->K, &work) && work >= 8000000u) {
        chunks = 4u;
    }
    if (chunks == 1u) {
        sme2_t2_worker_hoisted(
            w->w200_blk16, w->row_net_sum, x_bp16, y, scale, dscale, w->M, w->K32, 0u, w->n_blk16
        );
    } else {
        Sme2T2Ctx ctx = { w, x_bp16, y, scale, dscale, chunks };
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply_f(chunks, q, &ctx, sme2_t2_gcd_worker);
    }
#else
    sme2_t2_worker_hoisted(
        w->w200_blk16, w->row_net_sum, x_bp16, y, scale, dscale, w->M, w->K32, 0u, w->n_blk16
    );
#endif
    if (use_heap) {
        phase_bitnet_cpu_free(x_bp16, bp_bytes);
    }
#else
    t2_simd_gemv_dispatch(w, x, y, w_scale);
#endif
}

void phase_bitnet_cpu_matmul_t2(
    const phase_bitnet_t2_t *w,
    const float *X,
    float *Y,
    size_t N,
    float w_scale
) {
    if (w == NULL || X == NULL || Y == NULL || w->M == 0u || w->K == 0u || N == 0u) return;
    if (N == 1u) {
        phase_bitnet_cpu_gemv_t2(w, X, Y, w_scale);
        return;
    }
    const size_t M = w->M;
    const size_t K = w->K;
    const size_t tile_n = (N < 4u) ? N : 4u;
    size_t x_elems = 0u, y_elems = 0u;
    if (!bitnet_checked_mul(tile_n, K, &x_elems) || !bitnet_checked_mul(tile_n, M, &y_elems)) {
        return;
    }
    float x_stack[16384] __attribute__((aligned(64)));
    float y_stack[16384] __attribute__((aligned(64)));
    bool x_heap = (x_elems > 16384u);
    bool y_heap = (y_elems > 16384u);
    float *x_tile = x_heap ? (float *)phase_bitnet_cpu_alloc128(x_elems * sizeof(float)) : x_stack;
    float *y_tile = y_heap ? (float *)phase_bitnet_cpu_alloc128(y_elems * sizeof(float)) : y_stack;
    if (!x_tile || !y_tile) {
        if (x_heap) phase_bitnet_cpu_free(x_tile, x_elems * sizeof(float));
        if (y_heap) phase_bitnet_cpu_free(y_tile, y_elems * sizeof(float));
        return;
    }
    for (size_t n0 = 0u; n0 < N; n0 += tile_n) {
        size_t nc = N - n0;
        if (nc > tile_n) nc = tile_n;
        for (size_t k = 0u; k < K; ++k) {
            const float *xk = X + k * N + n0;
            for (size_t t = 0u; t < nc; ++t) {
                x_tile[t * K + k] = xk[t];
            }
        }
        (void)phase_bitnet_cpu_gemm_t2(w, x_tile, nc * K, y_tile, nc * M, nc, w_scale);
        for (size_t m = 0u; m < M; ++m) {
            float *ym = Y + m * N + n0;
            for (size_t t = 0u; t < nc; ++t) {
                ym[t] = y_tile[t * M + m];
            }
        }
    }
    if (x_heap) phase_bitnet_cpu_free(x_tile, x_elems * sizeof(float));
    if (y_heap) phase_bitnet_cpu_free(y_tile, y_elems * sizeof(float));
}

#if PHASE_BITNET_USE_SME2
/* Macro to vertically extract 2 packed tokens (16 rows x 8 bitplanes each) from a compile-time
 * constant ZA tile via SME2 4-vector `svread_ver_za32_s32_vg4` using hoisted `vrn` & `prows`. */
#define SME2_READ_VER_PAIR(TILE_ID, BASE_ROW, VRN, PROWS, Y0, SC0, DSC0, F0, Y1, SC1, DSC1, F1)  \
    do {                                                                                         \
        svint32x4_t _alo = svread_ver_za32_s32_vg4((TILE_ID), 0u);                               \
        svint32x4_t _ahi = svread_ver_za32_s32_vg4((TILE_ID), 4u);                               \
        SME2_VG4_REDUCE_STORE(_alo, _ahi, (VRN), (PROWS), (BASE_ROW), (Y0), (SC0), (DSC0), (F0));\
        if ((Y1) != NULL) {                                                                      \
            svint32x4_t _blo = svread_ver_za32_s32_vg4((TILE_ID), 8u);                           \
            svint32x4_t _bhi = svread_ver_za32_s32_vg4((TILE_ID), 12u);                          \
            SME2_VG4_REDUCE_STORE(_blo, _bhi, (VRN), (PROWS), (BASE_ROW), (Y1), (SC1), (DSC1), (F1)); \
        }                                                                                        \
    } while (0)

/* Dual-Token Packed Weight-Stationary SME2 BMOPA/BMOPS GEMM kernel with SME2 VG4 Extraction:
 * Packs 2 tokens per 16-lane `vx` vector (lanes 0..7 = token 2p, lanes 8..15 = token 2p+1) in
 * contiguous interleaved `[K32][np][16]` order, saturates all 4 ZA tiles, and extracts 16 rows
 * via 4-vector `svread_ver_za32_s32_vg4` with hoisted `row_net_sum` (0.0 bit-exact parity). */
__arm_locally_streaming
__arm_new("za")
static void sme2_t2_gemm_pairs_hoisted(
    const uint32_t *restrict W_blk16,
    const int32_t *restrict row_net_sum,
    const uint32_t *restrict bp_interleaved,
    size_t np,
    float *const *y_ptrs,
    const float *fsc,
    const double *dsc,
    size_t M,
    size_t K32,
    size_t b0,
    size_t b1
) {
    const svbool_t pt = svptrue_b32();
    int32_t acc_tmp[16] __attribute__((aligned(64)));
    bool fast[8];
    for (size_t i = 0u; i < 8u; ++i) {
        fast[i] = (y_ptrs[i] != NULL && fsc[i] == fsc[i] && fsc[i] <= 1e25f && fsc[i] >= -1e25f);
    }

    if (np == 4u) {
        for (size_t b = b0; b < b1; ++b) {
            svzero_za();
            const uint32_t *w0 = W_blk16 + b * K32 * 32u;
            const uint32_t *bp = bp_interleaved;
            for (size_t k = 0; k < K32; ++k) {
                const size_t woff = k * 32u;
                svuint32_t wp = svld1_u32(pt, w0 + woff);
                svuint32_t wn = svld1_u32(pt, w0 + woff + 16u);
                svuint32_t vx0 = svld1_u32(pt, bp + 0u);
                svuint32_t vx1 = svld1_u32(pt, bp + 16u);
                svuint32_t vx2 = svld1_u32(pt, bp + 32u);
                svuint32_t vx3 = svld1_u32(pt, bp + 48u);
                bp += 64u;
                svbmopa_za32_u32_m(0, pt, pt, wp, vx0);
                svbmops_za32_u32_m(0, pt, pt, wn, vx0);
                svbmopa_za32_u32_m(1, pt, pt, wp, vx1);
                svbmops_za32_u32_m(1, pt, pt, wn, vx1);
                svbmopa_za32_u32_m(2, pt, pt, wp, vx2);
                svbmops_za32_u32_m(2, pt, pt, wn, vx2);
                svbmopa_za32_u32_m(3, pt, pt, wp, vx3);
                svbmops_za32_u32_m(3, pt, pt, wn, vx3);
            }
            size_t rbase = b * 16u;
            svbool_t pr = svwhilelt_b32((uint64_t)rbase, (uint64_t)M);
            svint32_t vrn = svld1_s32(pr, row_net_sum + rbase);
            SME2_READ_VER_PAIR(0, rbase, vrn, pr, y_ptrs[0], fsc[0], dsc[0], fast[0], y_ptrs[1], fsc[1], dsc[1], fast[1]);
            SME2_READ_VER_PAIR(1, rbase, vrn, pr, y_ptrs[2], fsc[2], dsc[2], fast[2], y_ptrs[3], fsc[3], dsc[3], fast[3]);
            SME2_READ_VER_PAIR(2, rbase, vrn, pr, y_ptrs[4], fsc[4], dsc[4], fast[4], y_ptrs[5], fsc[5], dsc[5], fast[5]);
            SME2_READ_VER_PAIR(3, rbase, vrn, pr, y_ptrs[6], fsc[6], dsc[6], fast[6], y_ptrs[7], fsc[7], dsc[7], fast[7]);
        }
    } else if (np == 2u) {
        size_t b = b0;
        while (b + 1u < b1) {
            svzero_za();
            const uint32_t *w0 = W_blk16 + b * K32 * 32u;
            const uint32_t *w1 = W_blk16 + (b + 1u) * K32 * 32u;
            const uint32_t *bp = bp_interleaved;
            for (size_t k = 0; k < K32; ++k) {
                const size_t woff = k * 32u;
                svuint32_t vx0 = svld1_u32(pt, bp + 0u);
                svuint32_t vx1 = svld1_u32(pt, bp + 16u);
                bp += 32u;
                svuint32_t wp0 = svld1_u32(pt, w0 + woff);
                svuint32_t wn0 = svld1_u32(pt, w0 + woff + 16u);
                svbmopa_za32_u32_m(0, pt, pt, wp0, vx0);
                svbmops_za32_u32_m(0, pt, pt, wn0, vx0);
                svbmopa_za32_u32_m(1, pt, pt, wp0, vx1);
                svbmops_za32_u32_m(1, pt, pt, wn0, vx1);
                svuint32_t wp1 = svld1_u32(pt, w1 + woff);
                svuint32_t wn1 = svld1_u32(pt, w1 + woff + 16u);
                svbmopa_za32_u32_m(2, pt, pt, wp1, vx0);
                svbmops_za32_u32_m(2, pt, pt, wn1, vx0);
                svbmopa_za32_u32_m(3, pt, pt, wp1, vx1);
                svbmops_za32_u32_m(3, pt, pt, wn1, vx1);
            }
            size_t rb0 = b * 16u;
            size_t rb1 = (b + 1u) * 16u;
            svbool_t pr0 = svwhilelt_b32((uint64_t)rb0, (uint64_t)M);
            svbool_t pr1 = svwhilelt_b32((uint64_t)rb1, (uint64_t)M);
            svint32_t vrn0 = svld1_s32(pr0, row_net_sum + rb0);
            svint32_t vrn1 = svld1_s32(pr1, row_net_sum + rb1);
            SME2_READ_VER_PAIR(0, rb0, vrn0, pr0, y_ptrs[0], fsc[0], dsc[0], fast[0], y_ptrs[1], fsc[1], dsc[1], fast[1]);
            SME2_READ_VER_PAIR(1, rb0, vrn0, pr0, y_ptrs[2], fsc[2], dsc[2], fast[2], y_ptrs[3], fsc[3], dsc[3], fast[3]);
            SME2_READ_VER_PAIR(2, rb1, vrn1, pr1, y_ptrs[0], fsc[0], dsc[0], fast[0], y_ptrs[1], fsc[1], dsc[1], fast[1]);
            SME2_READ_VER_PAIR(3, rb1, vrn1, pr1, y_ptrs[2], fsc[2], dsc[2], fast[2], y_ptrs[3], fsc[3], dsc[3], fast[3]);
            b += 2u;
        }
        if (b < b1) {
            svzero_za();
            const uint32_t *w0 = W_blk16 + b * K32 * 32u;
            const uint32_t *bp = bp_interleaved;
            for (size_t k = 0; k < K32; ++k) {
                const size_t woff = k * 32u;
                svuint32_t wp0 = svld1_u32(pt, w0 + woff);
                svuint32_t wn0 = svld1_u32(pt, w0 + woff + 16u);
                svuint32_t vx0 = svld1_u32(pt, bp + 0u);
                svuint32_t vx1 = svld1_u32(pt, bp + 16u);
                bp += 32u;
                svbmopa_za32_u32_m(0, pt, pt, wp0, vx0);
                svbmops_za32_u32_m(0, pt, pt, wn0, vx0);
                svbmopa_za32_u32_m(1, pt, pt, wp0, vx1);
                svbmops_za32_u32_m(1, pt, pt, wn0, vx1);
            }
            size_t rb0 = b * 16u;
            svbool_t pr0 = svwhilelt_b32((uint64_t)rb0, (uint64_t)M);
            svint32_t vrn0 = svld1_s32(pr0, row_net_sum + rb0);
            SME2_READ_VER_PAIR(0, rb0, vrn0, pr0, y_ptrs[0], fsc[0], dsc[0], fast[0], y_ptrs[1], fsc[1], dsc[1], fast[1]);
            SME2_READ_VER_PAIR(1, rb0, vrn0, pr0, y_ptrs[2], fsc[2], dsc[2], fast[2], y_ptrs[3], fsc[3], dsc[3], fast[3]);
        }
    } else if (np == 3u) {
        for (size_t b = b0; b < b1; ++b) {
            svzero_za();
            const uint32_t *w0 = W_blk16 + b * K32 * 32u;
            const uint32_t *bp = bp_interleaved;
            for (size_t k = 0; k < K32; ++k) {
                const size_t woff = k * 32u;
                svuint32_t wp = svld1_u32(pt, w0 + woff);
                svuint32_t wn = svld1_u32(pt, w0 + woff + 16u);
                svuint32_t vx0 = svld1_u32(pt, bp + 0u);
                svuint32_t vx1 = svld1_u32(pt, bp + 16u);
                svuint32_t vx2 = svld1_u32(pt, bp + 32u);
                bp += 48u;
                svbmopa_za32_u32_m(0, pt, pt, wp, vx0);
                svbmops_za32_u32_m(0, pt, pt, wn, vx0);
                svbmopa_za32_u32_m(1, pt, pt, wp, vx1);
                svbmops_za32_u32_m(1, pt, pt, wn, vx1);
                svbmopa_za32_u32_m(2, pt, pt, wp, vx2);
                svbmops_za32_u32_m(2, pt, pt, wn, vx2);
            }
            size_t rbase = b * 16u;
            svbool_t pr = svwhilelt_b32((uint64_t)rbase, (uint64_t)M);
            svint32_t vrn = svld1_s32(pr, row_net_sum + rbase);
            SME2_READ_VER_PAIR(0, rbase, vrn, pr, y_ptrs[0], fsc[0], dsc[0], fast[0], y_ptrs[1], fsc[1], dsc[1], fast[1]);
            SME2_READ_VER_PAIR(1, rbase, vrn, pr, y_ptrs[2], fsc[2], dsc[2], fast[2], y_ptrs[3], fsc[3], dsc[3], fast[3]);
            SME2_READ_VER_PAIR(2, rbase, vrn, pr, y_ptrs[4], fsc[4], dsc[4], fast[4], y_ptrs[5], fsc[5], dsc[5], fast[5]);
        }
    } else {
        size_t b = b0;
        while (b < b1) {
            size_t n_tiles = b1 - b;
            if (n_tiles > 4u) n_tiles = 4u;
            svzero_za();
            const uint32_t *w0 = W_blk16 + (b + 0u) * K32 * 32u;
            const uint32_t *w1 = (n_tiles > 1u) ? (W_blk16 + (b + 1u) * K32 * 32u) : w0;
            const uint32_t *w2 = (n_tiles > 2u) ? (W_blk16 + (b + 2u) * K32 * 32u) : w0;
            const uint32_t *w3 = (n_tiles > 3u) ? (W_blk16 + (b + 3u) * K32 * 32u) : w0;
            for (size_t k = 0; k < K32; ++k) {
                svuint32_t vx = svld1_u32(pt, bp_interleaved + k * 16u);
                const size_t off = k * 32u;
                svbmopa_za32_u32_m(0, pt, pt, svld1_u32(pt, w0 + off), vx);
                svbmops_za32_u32_m(0, pt, pt, svld1_u32(pt, w0 + off + 16u), vx);
                if (n_tiles > 1u) {
                    svbmopa_za32_u32_m(1, pt, pt, svld1_u32(pt, w1 + off), vx);
                    svbmops_za32_u32_m(1, pt, pt, svld1_u32(pt, w1 + off + 16u), vx);
                }
                if (n_tiles > 2u) {
                    svbmopa_za32_u32_m(2, pt, pt, svld1_u32(pt, w2 + off), vx);
                    svbmops_za32_u32_m(2, pt, pt, svld1_u32(pt, w2 + off + 16u), vx);
                }
                if (n_tiles > 3u) {
                    svbmopa_za32_u32_m(3, pt, pt, svld1_u32(pt, w3 + off), vx);
                    svbmops_za32_u32_m(3, pt, pt, svld1_u32(pt, w3 + off + 16u), vx);
                }
            }
            size_t rb0 = (b + 0u) * 16u;
            svbool_t pr0 = svwhilelt_b32((uint64_t)rb0, (uint64_t)M);
            svint32_t vrn0 = svld1_s32(pr0, row_net_sum + rb0);
            SME2_READ_VER_PAIR(0, rb0, vrn0, pr0, y_ptrs[0], fsc[0], dsc[0], fast[0], y_ptrs[1], fsc[1], dsc[1], fast[1]);
            if (n_tiles > 1u) {
                size_t rb1 = (b + 1u) * 16u;
                svbool_t pr1 = svwhilelt_b32((uint64_t)rb1, (uint64_t)M);
                svint32_t vrn1 = svld1_s32(pr1, row_net_sum + rb1);
                SME2_READ_VER_PAIR(1, rb1, vrn1, pr1, y_ptrs[0], fsc[0], dsc[0], fast[0], y_ptrs[1], fsc[1], dsc[1], fast[1]);
            }
            if (n_tiles > 2u) {
                size_t rb2 = (b + 2u) * 16u;
                svbool_t pr2 = svwhilelt_b32((uint64_t)rb2, (uint64_t)M);
                svint32_t vrn2 = svld1_s32(pr2, row_net_sum + rb2);
                SME2_READ_VER_PAIR(2, rb2, vrn2, pr2, y_ptrs[0], fsc[0], dsc[0], fast[0], y_ptrs[1], fsc[1], dsc[1], fast[1]);
            }
            if (n_tiles > 3u) {
                size_t rb3 = (b + 3u) * 16u;
                svbool_t pr3 = svwhilelt_b32((uint64_t)rb3, (uint64_t)M);
                svint32_t vrn3 = svld1_s32(pr3, row_net_sum + rb3);
                SME2_READ_VER_PAIR(3, rb3, vrn3, pr3, y_ptrs[0], fsc[0], dsc[0], fast[0], y_ptrs[1], fsc[1], dsc[1], fast[1]);
            }
            b += n_tiles;
        }
    }
}
#undef SME2_READ_VER_PAIR
#undef SME2_VG4_REDUCE_STORE

#if defined(__APPLE__)
typedef struct {
    const phase_bitnet_t2_t *w;
    const uint32_t *bp_interleaved;
    size_t np;
    float *y_ptrs[8];
    float fsc[8];
    double dsc[8];
    size_t chunks;
} Sme2T2GemmPairsCtx;

static void sme2_t2_gemm_pairs_gcd_worker(void *raw, size_t cid) {
    const Sme2T2GemmPairsCtx *c = (const Sme2T2GemmPairsCtx *)raw;
    size_t b0 = (cid * c->w->n_blk16) / c->chunks;
    size_t b1 = ((cid + 1u) * c->w->n_blk16) / c->chunks;
    if (b0 < b1) {
        sme2_t2_gemm_pairs_hoisted(
            c->w->w200_blk16, c->w->row_net_sum, c->bp_interleaved, c->np,
            c->y_ptrs, c->fsc, c->dsc, c->w->M, c->w->K32, b0, b1
        );
    }
}
#endif
#endif /* PHASE_BITNET_USE_SME2 */

int32_t phase_bitnet_cpu_gemm_t2(
    const phase_bitnet_t2_t *w,
    const float *x_batch,
    size_t x_len,
    float *y_batch,
    size_t y_len,
    size_t batch,
    float w_scale
) {
    bitnet_ensure_init();
    if (w == NULL || w->M == 0u || w->K == 0u || !w->w200_blk16) {
        return -1;
    }
    if (batch == 0u) {
        return 0;
    }
    if (x_batch == NULL || y_batch == NULL) {
        return -1;
    }
    size_t need_x = 0u, need_y = 0u;
    if (!bitnet_checked_mul(batch, w->K, &need_x) ||
        !bitnet_checked_mul(batch, w->M, &need_y) ||
        x_len < need_x || y_len < need_y) {
        return -2;
    }
    if (!isfinite(w_scale)) {
        memset(y_batch, 0, need_y * sizeof(float));
        return 0;
    }
    if (batch == 1u) {
        phase_bitnet_cpu_gemv_t2(w, x_batch, y_batch, w_scale);
        return 0;
    }
#if PHASE_BITNET_USE_SME2
    if (g_bitnet_has_sme2) {
        size_t bp_u32 = 0u;
        if (!bitnet_checked_mul(w->K32, 16u, &bp_u32)) {
            return -3;
        }
        size_t max_pairs = (batch >= 8u) ? 4u : ((batch + 1u) / 2u);
        size_t pool_u32 = 0u, pool_bytes = 0u;
        if (!bitnet_checked_mul(max_pairs, bp_u32, &pool_u32) ||
            !bitnet_checked_mul(pool_u32, sizeof(uint32_t), &pool_bytes)) {
            return -3;
        }
        uint32_t stack_bp[16384] __attribute__((aligned(64)));
        bool use_heap = (pool_u32 > 16384u);
        uint32_t *bp_pool = use_heap
            ? (uint32_t *)phase_bitnet_cpu_alloc128(pool_bytes)
            : stack_bp;
        if (!bp_pool) {
            return -4;
        }

        for (size_t tok0 = 0u; tok0 < batch; tok0 += 8u) {
            size_t n_tok = batch - tok0;
            if (n_tok > 8u) n_tok = 8u;
            size_t np = (n_tok + 1u) / 2u;
            size_t stride_u32 = np * 16u;
            float *y_ptrs[8] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };
            float fsc[8] = { 0 };
            double dsc[8] = { 0 };
            for (size_t p = 0u; p < np; ++p) {
                size_t t0 = p * 2u;
                bool has_second = (t0 + 1u < n_tok);
                float act0 = bitnet_quant_act_core(
                    x_batch + (tok0 + t0) * w->K, w->K, NULL,
                    bp_pool, stride_u32, p * 16u + 0u, !has_second
                );
                y_ptrs[t0] = y_batch + (tok0 + t0) * w->M;
                fsc[t0] = act0 * w_scale;
                dsc[t0] = (double)act0 * (double)w_scale;
                if (has_second) {
                    size_t t1 = t0 + 1u;
                    float act1 = bitnet_quant_act_core(
                        x_batch + (tok0 + t1) * w->K, w->K, NULL,
                        bp_pool, stride_u32, p * 16u + 8u, false
                    );
                    y_ptrs[t1] = y_batch + (tok0 + t1) * w->M;
                    fsc[t1] = act1 * w_scale;
                    dsc[t1] = (double)act1 * (double)w_scale;
                }
            }

#if defined(__APPLE__)
            size_t work = 0u;
            size_t chunks = 1u;
            /* Dispatch 4 threads across Apple M5 Pro's dual SME2 clusters only when total MAC work
             * exceeds the GCD wakeup crossover (~25M MACs) with >= 32 row-blocks (no false sharing). */
            if (w->n_blk16 >= 32u &&
                bitnet_checked_mul(w->M, w->K, &work) &&
                bitnet_checked_mul(work, n_tok, &work) &&
                work >= 25000000u) {
                chunks = 4u;
            }
            if (chunks == 1u) {
                sme2_t2_gemm_pairs_hoisted(
                    w->w200_blk16, w->row_net_sum, bp_pool, np,
                    y_ptrs, fsc, dsc, w->M, w->K32, 0u, w->n_blk16
                );
            } else {
                Sme2T2GemmPairsCtx ctx;
                ctx.w = w;
                ctx.bp_interleaved = bp_pool;
                ctx.np = np;
                ctx.chunks = chunks;
                for (size_t i = 0u; i < 8u; ++i) {
                    ctx.y_ptrs[i] = y_ptrs[i];
                    ctx.fsc[i] = fsc[i];
                    ctx.dsc[i] = dsc[i];
                }
                dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
                dispatch_apply_f(chunks, q, &ctx, sme2_t2_gemm_pairs_gcd_worker);
            }
#else
            sme2_t2_gemm_pairs_hoisted(
                w->w200_blk16, w->row_net_sum, bp_pool, np,
                y_ptrs, fsc, dsc, w->M, w->K32, 0u, w->n_blk16
            );
#endif
        }

        if (use_heap) {
            phase_bitnet_cpu_free(bp_pool, pool_bytes);
        }
        return 0;
    }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
    {
        const size_t K = w->K;
        const size_t K32 = w->K32;
        const size_t K_pad = K32 * 32u;
        int8_t xq_stack[16384] __attribute__((aligned(64)));
        bool xq_heap = (K_pad > sizeof(xq_stack));
        int8_t *xq = xq_heap ? (int8_t *)phase_bitnet_cpu_alloc128(K_pad) : xq_stack;
        int16_t x16_stack[4 * 4096] __attribute__((aligned(64)));
        size_t pool16_elems = 0u;
        if (!xq || !bitnet_checked_mul(4u, K_pad, &pool16_elems)) {
            if (xq_heap) phase_bitnet_cpu_free(xq, K_pad);
            return -4;
        }
        bool x16_heap = (pool16_elems > 16384u);
        int16_t *x16_pool = x16_heap
            ? (int16_t *)phase_bitnet_cpu_alloc128(pool16_elems * sizeof(int16_t))
            : x16_stack;
        if (!x16_pool) {
            if (xq_heap) phase_bitnet_cpu_free(xq, K_pad);
            return -4;
        }
        for (size_t b0 = 0u; b0 < batch; b0 += 4u) {
            size_t nt = batch - b0;
            if (nt > 4u) nt = 4u;
            T2Avx512Gemm4Ctx ctx;
            ctx.w = w;
            ctx.nt = nt;
            for (size_t t = 0u; t < nt; ++t) {
                float act_sc = phase_bitnet_cpu_quant_act_f32_to_i8(x_batch + (b0 + t) * K, K, xq, NULL);
                if (K < K_pad) memset(xq + K, 0, K_pad - K);
                int16_t *dst16 = x16_pool + t * K_pad;
                for (size_t k = 0u; k < K_pad; k += 32u) {
                    __m256i v8 = _mm256_load_si256((const __m256i *)(xq + k));
                    _mm512_store_si512((void *)(dst16 + k), _mm512_cvtepi8_epi16(v8));
                }
                ctx.xq16_ptrs[t] = dst16;
                ctx.y_ptrs[t] = y_batch + (b0 + t) * w->M;
                ctx.fsc[t] = act_sc * w_scale;
                ctx.dsc[t] = (double)act_sc * (double)w_scale;
            }
            size_t n_threads = t2_choose_threads(w->M, K, w->n_blk16, nt);
            bitnet_parallel_run(n_threads, t2_avx512bw_gemm4_par_worker, &ctx);
        }
        if (x16_heap) phase_bitnet_cpu_free(x16_pool, pool16_elems * sizeof(int16_t));
        if (xq_heap) phase_bitnet_cpu_free(xq, K_pad);
        return 0;
    }
#else
    for (size_t b = 0u; b < batch; ++b) {
        t2_simd_gemv_dispatch(w, x_batch + b * w->K, y_batch + b * w->M, w_scale);
    }
    return 0;
#endif
}

/* Hoisted-Streaming ARMv9 SME2 `BMOPA` Binary (`b1`, 1.00 bpw) — ONE `BMOPA` per 16 rows per k32! */
#if PHASE_BITNET_USE_SME2
__arm_locally_streaming
__arm_new("za")
static void sme2_b1_worker_hoisted(
    const uint32_t *restrict W_blk16,
    const int32_t *restrict row_neg_cnt,
    const uint32_t *restrict x_bp16,
    float *restrict Y,
    float scale,
    double dscale,
    size_t M,
    size_t K32,
    size_t b0,
    size_t b1
) {
    const svbool_t pt = svptrue_b32();
    int32_t za[4][16 * 16] __attribute__((aligned(64)));

    size_t b = b0;
    while (b < b1) {
        size_t n_tiles = b1 - b;
        if (n_tiles > 4u) n_tiles = 4u;
        svzero_za();

        const uint32_t *w0 = W_blk16 + (b + 0u) * K32 * 16u;
        const uint32_t *w1 = (n_tiles > 1u) ? (W_blk16 + (b + 1u) * K32 * 16u) : w0;
        const uint32_t *w2 = (n_tiles > 2u) ? (W_blk16 + (b + 2u) * K32 * 16u) : w0;
        const uint32_t *w3 = (n_tiles > 3u) ? (W_blk16 + (b + 3u) * K32 * 16u) : w0;

        if (n_tiles == 4u) {
            for (size_t k = 0; k < K32; k++) {
                svuint32_t vx = svld1_u32(pt, x_bp16 + k * 16u);
                const size_t off = k * 16u;
                svbmopa_za32_u32_m(0, pt, pt, svld1_u32(pt, w0 + off), vx);
                svbmopa_za32_u32_m(1, pt, pt, svld1_u32(pt, w1 + off), vx);
                svbmopa_za32_u32_m(2, pt, pt, svld1_u32(pt, w2 + off), vx);
                svbmopa_za32_u32_m(3, pt, pt, svld1_u32(pt, w3 + off), vx);
            }
            for (uint32_t r = 0; r < 16u; r++) {
                svst1_hor_za32(0, r, pt, za[0] + r * 16u);
                svst1_hor_za32(1, r, pt, za[1] + r * 16u);
                svst1_hor_za32(2, r, pt, za[2] + r * 16u);
                svst1_hor_za32(3, r, pt, za[3] + r * 16u);
            }
        } else {
            for (size_t k = 0; k < K32; k++) {
                svuint32_t vx = svld1_u32(pt, x_bp16 + k * 16u);
                const size_t off = k * 16u;
                svbmopa_za32_u32_m(0, pt, pt, svld1_u32(pt, w0 + off), vx);
                if (n_tiles > 1u) svbmopa_za32_u32_m(1, pt, pt, svld1_u32(pt, w1 + off), vx);
                if (n_tiles > 2u) svbmopa_za32_u32_m(2, pt, pt, svld1_u32(pt, w2 + off), vx);
            }
            for (uint32_t r = 0; r < 16u; r++) {
                svst1_hor_za32(0, r, pt, za[0] + r * 16u);
                if (n_tiles > 1u) svst1_hor_za32(1, r, pt, za[1] + r * 16u);
                if (n_tiles > 2u) svst1_hor_za32(2, r, pt, za[2] + r * 16u);
            }
        }

        for (size_t ti = 0; ti < n_tiles; ti++) {
            size_t rbase = (b + ti) * 16u;
            for (size_t r = 0; r < 16u && rbase + r < M; r++) {
                const int32_t *p = za[ti] + r * 16u;
                int32_t s = p[0] + p[1] * 2 + p[2] * 4 + p[3] * 8
                          + p[4] * 16 + p[5] * 32 + p[6] * 64 - p[7] * 128
                          + row_neg_cnt[rbase + r];
                Y[rbase + r] = bitnet_safe_scale_f32_sme2(s, scale, dscale);
            }
        }
        b += n_tiles;
    }
}

#if defined(__APPLE__)
typedef struct {
    const phase_bitnet_b1_t *w;
    const uint32_t *x_bp16;
    float *Y;
    float scale;
    double dscale;
    size_t chunks;
} Sme2B1Ctx;

static void sme2_b1_gcd_worker(void *vctx, size_t c) {
    const Sme2B1Ctx *ctx = (const Sme2B1Ctx *)vctx;
    size_t b0 = c * ctx->w->n_blk16 / ctx->chunks;
    size_t b1 = (c + 1u) * ctx->w->n_blk16 / ctx->chunks;
    if (b0 < b1) {
        sme2_b1_worker_hoisted(
            ctx->w->w100_blk16,
            ctx->w->row_neg_cnt,
            ctx->x_bp16,
            ctx->Y,
            ctx->scale,
            ctx->dscale,
            ctx->w->M,
            ctx->w->K32,
            b0,
            b1
        );
    }
}
#endif
#endif /* PHASE_BITNET_USE_SME2 */

void phase_bitnet_cpu_ref_gemv_b1(
    const phase_bitnet_b1_t *w,
    const float *x,
    float *y,
    float w_scale
) {
    bitnet_ensure_init();
    if (w == NULL || x == NULL || y == NULL || w->M == 0u || w->K == 0u || !w->w100_rm) return;
    if (!isfinite(w_scale)) {
        memset(y, 0, w->M * sizeof(float));
        return;
    }
    int8_t *xq = (int8_t *)phase_bitnet_cpu_alloc128(w->K);
    if (xq == NULL) return;
    float act_sc = phase_bitnet_cpu_quant_act_f32_to_i8(x, w->K, xq, NULL);
    float scale = act_sc * w_scale;
    double dscale = (double)act_sc * (double)w_scale;
    const size_t K32 = w->K32;
    for (size_t m = 0; m < w->M; m++) {
        const uint32_t *rm = w->w100_rm + m * K32;
        int32_t acc = 0;
        for (size_t k = 0; k < w->K; k++) {
            size_t k32 = k >> 5;
            uint32_t bit = (uint32_t)(k & 31u);
            if ((rm[k32] >> bit) & 1u) acc += (int32_t)xq[k];
            else acc -= (int32_t)xq[k];
        }
        y[m] = bitnet_safe_scale_f32(acc, scale, dscale);
    }
    phase_bitnet_cpu_free(xq, w->K);
}

void phase_bitnet_cpu_gemv_b1(
    const phase_bitnet_b1_t *w,
    const float *x,
    float *y,
    float w_scale
) {
    bitnet_ensure_init();
    if (w == NULL || x == NULL || y == NULL || w->M == 0u || w->K == 0u || !w->w100_blk16) return;
    if (!isfinite(w_scale)) {
        memset(y, 0, w->M * sizeof(float));
        return;
    }
#if PHASE_BITNET_USE_SME2
    if (!g_bitnet_has_sme2) {
        phase_bitnet_cpu_ref_gemv_b1(w, x, y, w_scale);
        return;
    }
    size_t bp_bytes = w->K32 * 16u * sizeof(uint32_t);
    uint32_t *x_bp16 = (uint32_t *)phase_bitnet_cpu_alloc128(bp_bytes);
    if (x_bp16 == NULL) return;
    float act_sc = phase_bitnet_cpu_quant_act_f32_to_i8(x, w->K, NULL, x_bp16);
    float scale = act_sc * w_scale;
    double dscale = (double)act_sc * (double)w_scale;

#if defined(__APPLE__)
    if (w->n_blk16 <= 8u) {
        sme2_b1_worker_hoisted(
            w->w100_blk16, w->row_neg_cnt, x_bp16, y, scale, dscale, w->M, w->K32, 0u, w->n_blk16
        );
    } else {
        size_t chunks = (w->n_blk16 >= 10u) ? 10u : w->n_blk16;
        Sme2B1Ctx ctx = { w, x_bp16, y, scale, dscale, chunks };
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply_f(chunks, q, &ctx, sme2_b1_gcd_worker);
    }
#else
    sme2_b1_worker_hoisted(
        w->w100_blk16, w->row_neg_cnt, x_bp16, y, scale, dscale, w->M, w->K32, 0u, w->n_blk16
    );
#endif
    phase_bitnet_cpu_free(x_bp16, bp_bytes);
#else
    phase_bitnet_cpu_ref_gemv_b1(w, x, y, w_scale);
#endif
}

void phase_bitnet_cpu_matmul_b1(
    const phase_bitnet_b1_t *w,
    const float *X,
    float *Y,
    size_t N,
    float w_scale
) {
    if (w == NULL || X == NULL || Y == NULL || w->M == 0u || w->K == 0u || N == 0u) return;
    if (N == 1u) {
        phase_bitnet_cpu_gemv_b1(w, X, Y, w_scale);
        return;
    }
    float *col_x = (float *)phase_bitnet_cpu_alloc128(w->K * sizeof(float));
    float *col_y = (float *)phase_bitnet_cpu_alloc128(w->M * sizeof(float));
    if (!col_x || !col_y) {
        phase_bitnet_cpu_free(col_x, w->K * sizeof(float));
        phase_bitnet_cpu_free(col_y, w->M * sizeof(float));
        return;
    }
    for (size_t n = 0; n < N; n++) {
        for (size_t k = 0; k < w->K; k++) col_x[k] = X[k * N + n];
        phase_bitnet_cpu_gemv_b1(w, col_x, col_y, w_scale);
        for (size_t m = 0; m < w->M; m++) Y[m * N + n] = col_y[m];
    }
    phase_bitnet_cpu_free(col_x, w->K * sizeof(float));
    phase_bitnet_cpu_free(col_y, w->M * sizeof(float));
}

/* ============================================================================
 * Exact CPU Generalized GQA Attention Reference (`head_dim <= 256` Guarded)
 * ============================================================================ */
int64_t phase_bitnet_cpu_flash_gqa_decode(
    const float *q,
    const float *k_cache,
    const float *v_cache,
    float *out,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t seq_len,
    size_t kv_stride,
    size_t pos
) {
    (void)pos;
    if (q == NULL || k_cache == NULL || v_cache == NULL || out == NULL) return -1;
    if (n_heads == 0u || n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u) return -2;
    if (head_dim == 0u || head_dim > 256u || (head_dim & 3u) != 0u) return -3;
    if (seq_len == 0u || kv_stride < seq_len) return -4;

    const size_t kv_ratio = n_heads / n_kv_heads;
    const float scale = 1.0f / sqrtf((float)head_dim);
    float acc[256];

    for (size_t h = 0; h < n_heads; h++) {
        const size_t kvh = h / kv_ratio;
        const float *qh = q + h * head_dim;
        const float *kh_base = k_cache + kvh * kv_stride * head_dim;
        const float *vh_base = v_cache + kvh * kv_stride * head_dim;

        float m_cur = -1e30f;
        float l_cur = 0.0f;
        for (size_t d = 0; d < head_dim; d++) acc[d] = 0.0f;

        for (size_t s = 0; s < seq_len; s++) {
            const float *ks = kh_base + s * head_dim;
            const float *vs = vh_base + s * head_dim;
            float dot = 0.0f;
            for (size_t d = 0; d < head_dim; d++) {
                float qv = isfinite(qh[d]) ? qh[d] : 0.0f;
                float kv = isfinite(ks[d]) ? ks[d] : 0.0f;
                dot += qv * kv;
            }
            float sc = dot * scale;
            if (isnan(sc)) sc = 0.0f;
            else if (sc > 1e30f) sc = 1e30f;
            else if (sc < -1e30f) sc = -1e30f;
            float nm = (sc > m_cur) ? sc : m_cur;
            float eo = expf(m_cur - nm);
            float ec = expf(sc - nm);
            if (!isfinite(eo)) eo = 0.0f;
            if (!isfinite(ec)) ec = 0.0f;
            l_cur = l_cur * eo + ec;
            if (!isfinite(l_cur)) l_cur = 0.0f;
            for (size_t d = 0; d < head_dim; d++) {
                float vv = isfinite(vs[d]) ? vs[d] : 0.0f;
                float nv = acc[d] * eo + vv * ec;
                acc[d] = isfinite(nv) ? nv : 0.0f;
            }
            m_cur = nm;
        }
        float inv_l = (isfinite(l_cur) && l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        if (!isfinite(inv_l)) inv_l = 0.0f;
        float *oh = out + h * head_dim;
        for (size_t d = 0; d < head_dim; d++) {
            float ov = acc[d] * inv_l;
            oh[d] = isfinite(ov) ? ov : 0.0f;
        }
    }
    return 0;
}

/* ============================================================================
 * Deterministic Vocabulary Tokenizer / Detokenizer (1,024-token vocabulary)
 * ============================================================================ */
static const char *const kBitNetVocabRoots[64] = {
    "phase", "silicon", "sme2", "metal4", "ternary", "binary", "quantum", "tensor",
    "egraph", "kernel", "memory", "cache", "region", "vector", "matrix", "stream",
    "decode", "neural", "engine", "physics", "swarm", "photon", "qubit", "clifford",
    "lattice", "fusion", "tile", "zero", "copy", "exact", "fast", "loop",
    "frame", "splitk", "flash", "rope", "swiglu", "rmsnorm", "bitnet", "trit",
    "slab", "arena", "borrow", "linear", "affine", "noalias", "aligned", "cold",
    "hot", "column", "table", "graph", "verify", "proof", "witness", "dispatch",
    "simd", "thread", "warp", "lane", "vocab", "logit", "argmax", "token"
};

static const char *const kBitNetVocabSuffix[16] = {
    "", "_v2", "_gpu", "_cpu", "_soa", "_t2", "_b1", "_m5",
    "_l1", "_160", "_200", "_kv", "_opt", "_rt", "_ir", "_ok"
};

uint32_t phase_bitnet_cpu_vocab_encode(const char *word, size_t len) {
    if (word == NULL || len == 0u) return 0u;
    for (uint32_t i = 0u; i < 64u; i++) {
        if (strlen(kBitNetVocabRoots[i]) == len && memcmp(word, kBitNetVocabRoots[i], len) == 0) {
            return i;
        }
    }
    /* Deterministic FNV-1a fallback mapped cleanly into 0..1023 */
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)word[i];
        h *= 16777619u;
    }
    return h & 1023u;
}

const char *phase_bitnet_cpu_vocab_decode(uint32_t tok_id) {
    return kBitNetVocabRoots[tok_id & 63u];
}

void phase_bitnet_cpu_vocab_print(uint32_t tok_id) {
    const char *root = kBitNetVocabRoots[tok_id & 63u];
    const char *sfx = kBitNetVocabSuffix[(tok_id >> 6) & 15u];
    printf("%s%s(%u) ", root, sfx, tok_id);
}
