#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_hft_db.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t g_rng = 0x123456789ABCDEF0ULL;
static uint64_t xrand(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}

int main(void) {
    /* 1. L2 Limit Order Book: correctness + 1,000,000 op latency */
    phase_lob_t lob;
    phase_lob_init(&lob);
    assert(phase_lob_spread(&lob) == -1);
    assert(phase_lob_add(&lob, true, 1000u, 50u));
    assert(phase_lob_add(&lob, true, 1005u, 25u));
    assert(phase_lob_add(&lob, false, 1010u, 40u));
    assert(phase_lob_add(&lob, false, 1008u, 10u));
    assert(lob.best_bid == 1005 && lob.best_ask == 1008 && phase_lob_spread(&lob) == 3);
    assert(phase_lob_cancel(&lob, true, 1005u, 25u));
    assert(lob.best_bid == 1000 && phase_lob_spread(&lob) == 8);
    assert(phase_lob_cancel(&lob, false, 1008u, 10u));
    assert(lob.best_ask == 1010 && phase_lob_spread(&lob) == 10);

    const int LOB_OPS = 1000000;
    int64_t spread_acc = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < LOB_OPS; ++i) {
        uint32_t tk = (uint32_t)(xrand() % 512u);
        bool is_bid = (tk < 256u);
        if ((i & 3) == 0) phase_lob_cancel(&lob, is_bid, 1500u + tk, 10u);
        else phase_lob_add(&lob, is_bid, 1500u + tk, 10u);
        spread_acc += phase_lob_spread(&lob);
    }
    uint64_t lob_ns = now_ns() - t0;
    printf("[PASS] lob: %d ops in %.2f ms (%.2f ns/op, spread_chk=%lld)\n",
           LOB_OPS, (double)lob_ns / 1e6, (double)lob_ns / (double)LOB_OPS, (long long)spread_acc);

    /* 2. Lock-free SPSC queue: 1,000,000 roundtrips */
    uint64_t backing[1024];
    phase_hft_spsc_t q;
    assert(phase_hft_spsc_init(&q, backing, 1024u));
    const uint64_t Q_OPS = 1000000ULL;
    uint64_t sum = 0ULL;
    t0 = now_ns();
    for (uint64_t i = 1ULL; i <= Q_OPS; ++i) {
        assert(phase_hft_spsc_push(&q, i));
        uint64_t v = 0ULL;
        assert(phase_hft_spsc_pop(&q, &v));
        sum += v;
    }
    uint64_t q_ns = now_ns() - t0;
    assert(sum == Q_OPS * (Q_OPS + 1ULL) / 2ULL);
    printf("[PASS] hft_spsc: %llu push+pop in %.2f ms (%.2f ns/rt, %.1f M/s, exact_sum=OK)\n",
           (unsigned long long)Q_OPS, (double)q_ns / 1e6, (double)q_ns / (double)Q_OPS,
           ((double)Q_OPS / ((double)q_ns / 1e9)) / 1e6);

    /* 3. Vectorized columnar filter-sum query (16M rows = 128 MB SoA scan) */
    const size_t N = 16777216u;
    float *price = (float *)malloc(N * sizeof(float));
    float *qty = (float *)malloc(N * sizeof(float));
    assert(price != NULL && qty != NULL);
    for (size_t i = 0u; i < N; ++i) {
        price[i] = (float)(i % 200u) * 0.5f;
        qty[i] = (float)((i % 17u) + 1u);
    }
    t0 = now_ns();
    double s_ref = phase_col_filter_sum_scalar(price, qty, N, 50.0f);
    uint64_t sc_ns = now_ns() - t0;

    t0 = now_ns();
    double s_simd = phase_col_filter_sum_simd(price, qty, N, 50.0f);
    uint64_t sm_ns = now_ns() - t0;

    double rel_err = fabs(s_simd - s_ref) / (fabs(s_ref) + 1.0);
    double gb_s = ((double)N * 8.0 / 1e9) / ((double)sm_ns / 1e9);
    assert(rel_err < 1e-4);
    printf("[PASS] columnar_query (N=%zu, 128MB): scalar=%.2fms simd=%.2fms (%.2fx, %.1f GB/s, rel_err=%.2e)\n",
           N, (double)sc_ns / 1e6, (double)sm_ns / 1e6,
           (double)sc_ns / (double)sm_ns, gb_s, rel_err);
    free(price);
    free(qty);
    return 0;
}
