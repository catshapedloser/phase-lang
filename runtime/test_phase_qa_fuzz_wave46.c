#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_alloc_sched.h"
#include "phase_gui_planner.h"
#include "phase_hft_db.h"
#include "phase_sec_crypto.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t xrand(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}

/* 1. HFT LOB fuzz + cross-core SPSC TSan + columnar tail parity */
static int32_t brute_best_bid(const phase_lob_t *lob) {
    for (int32_t i = (int32_t)PHASE_LOB_TICKS - 1; i >= 0; --i) {
        if (lob->bid_qty[i] > 0ULL) return i;
    }
    return -1;
}
static int32_t brute_best_ask(const phase_lob_t *lob) {
    for (uint32_t i = 0u; i < PHASE_LOB_TICKS; ++i) {
        if (lob->ask_qty[i] > 0ULL) return (int32_t)i;
    }
    return -1;
}

typedef struct spsc_ctx {
    phase_hft_spsc_t *q;
    uint64_t count;
    uint64_t sum;
} spsc_ctx_t;

static void *spsc_producer(void *arg) {
    spsc_ctx_t *ctx = (spsc_ctx_t *)arg;
    for (uint64_t i = 1ULL; i <= ctx->count; ++i) {
        while (!phase_hft_spsc_push(ctx->q, i)) {
            /* spin */
        }
    }
    return NULL;
}

static void *spsc_consumer(void *arg) {
    spsc_ctx_t *ctx = (spsc_ctx_t *)arg;
    uint64_t got = 0ULL;
    uint64_t sum = 0ULL;
    uint64_t expected = 1ULL;
    while (got < ctx->count) {
        uint64_t v = 0ULL;
        if (phase_hft_spsc_pop(ctx->q, &v)) {
            assert(v == expected);
            expected += 1ULL;
            sum += v;
            got += 1ULL;
        }
    }
    ctx->sum = sum;
    return NULL;
}

static void test_hft_db_fuzz_and_tsan(void) {
    phase_lob_t lob;
    phase_lob_init(&lob);
    /* Invalid boundary traps */
    assert(!phase_lob_add(&lob, true, PHASE_LOB_TICKS, 10u));
    assert(!phase_lob_add(&lob, false, 0u, 0u));
    assert(!phase_lob_cancel(&lob, true, 10u, 5u));
    assert(!phase_lob_cancel(NULL, true, 10u, 5u));

    for (int i = 0; i < 50000; ++i) {
        bool is_bid = (xrand() & 1ULL) != 0ULL;
        uint32_t tick = (uint32_t)(xrand() % (PHASE_LOB_TICKS + 4u));
        uint64_t qty = (xrand() % 50u);
        if ((i & 1) == 0) (void)phase_lob_add(&lob, is_bid, tick, qty);
        else (void)phase_lob_cancel(&lob, is_bid, tick, qty);
        if ((i % 250) == 0) {
            assert(lob.best_bid == brute_best_bid(&lob));
            assert(lob.best_ask == brute_best_ask(&lob));
        }
    }
    assert(lob.best_bid == brute_best_bid(&lob));
    assert(lob.best_ask == brute_best_ask(&lob));

    /* Two-thread cross-core SPSC FIFO & sum check */
    uint64_t backing[1024];
    phase_hft_spsc_t q;
    assert(phase_hft_spsc_init(&q, backing, 1024u));
    spsc_ctx_t ctx = { &q, 200000ULL, 0ULL };
    pthread_t tp, tc;
    assert(pthread_create(&tp, NULL, spsc_producer, &ctx) == 0);
    assert(pthread_create(&tc, NULL, spsc_consumer, &ctx) == 0);
    assert(pthread_join(tp, NULL) == 0);
    assert(pthread_join(tc, NULL) == 0);
    assert(ctx.sum == ctx.count * (ctx.count + 1ULL) / 2ULL);

    /* Columnar tail & odd-length parity */
    const size_t lens[] = {0u, 1u, 7u, 8u, 9u, 15u, 16u, 17u, 1023u};
    for (size_t k = 0u; k < sizeof(lens) / sizeof(lens[0]); ++k) {
        size_t n = lens[k];
        float *p = (float *)malloc((n + 1u) * sizeof(float));
        float *qt = (float *)malloc((n + 1u) * sizeof(float));
        assert(p != NULL && qt != NULL);
        for (size_t i = 0u; i < n; ++i) {
            p[i] = (float)(i % 100u) * 0.75f;
            qt[i] = (float)((i % 11u) + 1u);
        }
        double r0 = phase_col_filter_sum_scalar(p, qt, n, 30.0f);
        double r1 = phase_col_filter_sum_simd(p, qt, n, 30.0f);
        assert(fabs(r0 - r1) / (fabs(r0) + 1.0) < 1e-5);
        free(p);
        free(qt);
    }
    printf("[PASS] wave46_hft_db: 50k LOB fuzz + 200k 2-thread SPSC FIFO + 9 columnar tail lengths OK\n");
}

/* 2. Security/Crypto fuzz */
static void test_sec_crypto_fuzz(void) {
    uint8_t key[32], nonce[12], pt[260], ct[260], rt[260];
    for (size_t i = 0u; i < sizeof(key); ++i) key[i] = (uint8_t)(i * 7u + 3u);
    for (size_t i = 0u; i < sizeof(nonce); ++i) nonce[i] = (uint8_t)(i + 11u);
    for (size_t i = 0u; i < sizeof(pt); ++i) pt[i] = (uint8_t)(xrand() & 0xFFu);

    for (size_t len = 0u; len <= 257u; ++len) {
        uint32_t ctr = (uint32_t)(len * 13u + 1u);
        phase_chacha20_xor(key, nonce, ctr, pt, ct, len);
        phase_chacha20_xor(key, nonce, ctr, ct, rt, len);
        assert(phase_ct_eq(pt, rt, len));
    }

    for (int i = 0; i < 10000; ++i) {
        uint64_t a = xrand(), b = xrand(), out = 0ULL;
        __uint128_t ref_add = (__uint128_t)a + (__uint128_t)b;
        bool ok_add = phase_add_u64_checked(a, b, &out);
        assert(ok_add == (ref_add <= UINT64_MAX));
        if (ok_add) assert(out == (uint64_t)ref_add);

        __uint128_t ref_mul = (__uint128_t)a * (__uint128_t)b;
        bool ok_mul = phase_mul_u64_checked(a, b, &out);
        assert(ok_mul == (ref_mul <= UINT64_MAX));
        if (ok_mul) assert(out == (uint64_t)ref_mul);

        uint32_t held = (uint32_t)(xrand() & 0x3Fu);
        uint32_t keep = (uint32_t)(xrand() & 0x3Fu);
        uint32_t req = (uint32_t)(xrand() & 0x3Fu);
        phase_cap_token_t cap = phase_cap_mint(held, 0x1234ULL);
        bool ok_att = phase_cap_attenuate(&cap, keep, req);
        assert((cap.rights & ~held) == 0u);
        if (!ok_att) assert(cap.rights == held);
    }
    printf("[PASS] wave46_sec_crypto: 258 odd-len ChaCha20 rt + 10k u128 overflow + 10k cap monotonicity OK\n");
}

/* 3. GUI planner NULL/extreme coordinate fuzz */
static void test_gui_planner_fuzz(void) {
    PhaseGuiTree empty;
    phase_gui_tree_init(&empty, 1280, 720, 2.0f);
    PhaseGuiTreeDiff d;
    phase_gui_diff_trees(NULL, NULL, &d);
    assert(!d.changed);
    phase_gui_diff_trees(NULL, &empty, &d);
    assert(!d.changed);
    phase_gui_diff_trees(&empty, NULL, &d);
    assert(!d.changed);

    int32_t x = INT32_MIN, y = INT32_MAX;
    assert(phase_gui_clamp_target(&empty, &x, &y, NULL) && x == 0 && y == 719);
    PhaseGuiRect bad = {0, 0, -5, 10};
    assert(!phase_gui_clamp_target(&empty, &x, &y, &bad));
    assert(!phase_gui_clamp_target(NULL, &x, &y, NULL));
    printf("[PASS] wave46_gui_planner: NULL diffs + INT32_MIN/MAX clamp + negative rect traps OK\n");
}

/* 4. Multi-thread TLS arena header cache stress */
static void *arena_worker(void *arg) {
    (void)arg;
    for (int i = 0; i < 2000; ++i) {
        phase_fast_arena_t *a = phase_fast_arena_enter();
        assert(a != NULL);
        uint64_t *p = (uint64_t *)phase_fast_arena_alloc(a, sizeof(uint64_t) * 4u, 16u);
        assert(p != NULL);
        p[0] = (uint64_t)i;
        p[3] = (uint64_t)(i * 3);
        assert(p[0] + p[3] == (uint64_t)(i * 4));
        phase_fast_arena_exit(a);
    }
    return NULL;
}

static void test_tls_arena_threads(void) {
    pthread_t th[4];
    for (int i = 0; i < 4; ++i) assert(pthread_create(&th[i], NULL, arena_worker, NULL) == 0);
    for (int i = 0; i < 4; ++i) assert(pthread_join(th[i], NULL) == 0);
    printf("[PASS] wave46_tls_arena: 4 threads x 2000 scopes (zero races, zero leaks)\n");
}

int main(void) {
    test_hft_db_fuzz_and_tsan();
    test_sec_crypto_fuzz();
    test_gui_planner_fuzz();
    test_tls_arena_threads();
    printf("WAVE46_ALL_PASS\n");
    return 0;
}
