#include <string.h>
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
    {
        enum { BATCH = 64, N_ITERS = 200000 };
        static uint64_t bbuf[1024];
        uint64_t src[BATCH], dst[BATCH];
        phase_hft_spsc_t bq;
        assert(phase_hft_spsc_init(&bq, bbuf, 1024));
        for (size_t i = 0; i < BATCH; ++i) src[i] = (uint64_t)i + 1ULL;
        uint64_t sum = 0ULL;
        struct timespec bt0, bt1;
        clock_gettime(CLOCK_MONOTONIC, &bt0);
        for (size_t it = 0; it < N_ITERS; ++it) {
            size_t pw = phase_hft_spsc_push_batch(&bq, src, BATCH);
            size_t pr = phase_hft_spsc_pop_batch(&bq, dst, BATCH);
            assert(pw == BATCH && pr == BATCH);
            sum += dst[0] + dst[BATCH - 1];
        }
        clock_gettime(CLOCK_MONOTONIC, &bt1);
        double bms = (double)(bt1.tv_sec - bt0.tv_sec) * 1e3 + (double)(bt1.tv_nsec - bt0.tv_nsec) * 1e-6;
        uint64_t msgs = (uint64_t)N_ITERS * BATCH;
        assert(sum == (uint64_t)N_ITERS * (1ULL + BATCH));
        /* Partial-full wrap guard */
        assert(phase_hft_spsc_push_batch(&bq, src, BATCH) == BATCH);
        assert(phase_hft_spsc_pop_batch(&bq, dst, BATCH) == BATCH);
        printf("[PASS] hft_spsc_batch (64-msg): %llu msgs in %.2f ms (%.3f ns/msg, %.1f M/s, wrap=OK, exact_chk=OK)\n",
               (unsigned long long)msgs, bms, (bms * 1e6) / (double)msgs, ((double)msgs / (bms * 1e-3)) / 1e6);
    }
    {
        /* Microprice + Imbalance + IOC aggressive matcher across multi-level book */
        phase_lob_t book;
        phase_lob_init(&book);
        assert(phase_lob_add(&book, true,  100u, 300u));
        assert(phase_lob_add(&book, true,   99u, 200u));
        assert(phase_lob_add(&book, false, 102u, 100u));
        assert(phase_lob_add(&book, false, 103u, 150u));
        double mp = 0.0, imb = 0.0;
        assert(phase_lob_microprice_imbalance(&book, &mp, &imb));
        /* microprice = (100*100 + 102*300)/400 = 101.5, imbalance = (300-100)/400 = +0.5 */
        assert(fabs(mp - 101.5) < 1e-12 && fabs(imb - 0.5) < 1e-12);
        uint64_t notional = 0u;
        /* Buy 180 IOC up to 103 -> fills 100@102 + 80@103 = 18440, leaves 70@103 */
        uint64_t f = phase_lob_match_ioc(&book, true, 103u, 180u, &notional);
        assert(f == 180u && notional == 18440u);
        assert(book.best_ask == 103 && book.ask_qty[103] == 70u && book.ask_qty[102] == 0u);
        /* Sell 350 IOC down to 100 -> fills only 300@100 = 30000, leaves 200@99 */
        uint64_t snot = 0u;
        uint64_t sf = phase_lob_match_ioc(&book, false, 100u, 350u, &snot);
        assert(sf == 300u && snot == 30000u && book.best_bid == 99 && book.bid_qty[99] == 200u);
        printf("[PASS] lob_match_ioc: mp=%.2f imb=%+.2f buy_fill=%llu(not=%llu) sell_fill=%llu(not=%llu)\n",
               mp, imb, (unsigned long long)f, (unsigned long long)notional,
               (unsigned long long)sf, (unsigned long long)snot);
    }
    {
        /* Zero-alloc ITCH 5.0 binary decoder + 1M-op IOC & ITCH throughput benchmarks */
        phase_lob_t book;
        phase_lob_init(&book);
        uint8_t msg_a[36];
        memset(msg_a, 0, sizeof(msg_a));
        msg_a[0] = 'A'; msg_a[19] = 'S';
        msg_a[23] = 100u; /* shares = 100 */
        msg_a[35] = 105u; /* tick = 105 */
        assert(phase_itch5_dispatch(&book, msg_a, sizeof(msg_a), NULL));
        assert(book.best_ask == 105 && book.ask_qty[105] == 100u);
        /* Truncated & invalid message guards */
        assert(!phase_itch5_dispatch(&book, msg_a, 20u, NULL));
        uint8_t msg_bad[36];
        memcpy(msg_bad, msg_a, sizeof(msg_bad));
        msg_bad[0] = 'Z';
        assert(!phase_itch5_dispatch(&book, msg_bad, sizeof(msg_bad), NULL));
        /* Cancel 40@105 via 'X' */
        uint8_t msg_x[23];
        memset(msg_x, 0, sizeof(msg_x));
        msg_x[0] = 'X'; msg_x[11] = 'S';
        msg_x[15] = 40u; msg_x[22] = 105u;
        assert(phase_itch5_dispatch(&book, msg_x, sizeof(msg_x), NULL));
        assert(book.ask_qty[105] == 60u);
        /* Execute Buy 50 IOC up to 105 via 'E' */
        uint8_t msg_e[31];
        memset(msg_e, 0, sizeof(msg_e));
        msg_e[0] = 'E'; msg_e[11] = 'B';
        msg_e[15] = 50u; msg_e[30] = 105u;
        uint64_t enot = 0u;
        assert(phase_itch5_dispatch(&book, msg_e, sizeof(msg_e), &enot));
        assert(enot == 5250u && book.ask_qty[105] == 10u);

        /* 1M-op ITCH 5.0 add+cancel round-trip + 1M-op IOC match benchmarks */
        const size_t N_OPS = 1000000u;
        phase_lob_init(&book);
        struct timespec it0, it1;
        clock_gettime(CLOCK_MONOTONIC, &it0);
        uint64_t ichk = 0u;
        for (size_t i = 0; i < N_OPS; ++i) {
            uint32_t tk = 100u + (uint32_t)(i & 1023u);
            msg_a[0] = 'A'; msg_a[19] = 'S';
            msg_a[20] = 0; msg_a[21] = 0; msg_a[22] = 0; msg_a[23] = 10u;
            msg_a[32] = (uint8_t)(tk >> 24); msg_a[33] = (uint8_t)(tk >> 16);
            msg_a[34] = (uint8_t)(tk >> 8);  msg_a[35] = (uint8_t)(tk);
            (void)phase_itch5_dispatch(&book, msg_a, sizeof(msg_a), NULL);
            msg_e[0] = 'E'; msg_e[11] = 'B';
            msg_e[12] = 0; msg_e[13] = 0; msg_e[14] = 0; msg_e[15] = 10u;
            msg_e[27] = (uint8_t)(tk >> 24); msg_e[28] = (uint8_t)(tk >> 16);
            msg_e[29] = (uint8_t)(tk >> 8);  msg_e[30] = (uint8_t)(tk);
            uint64_t n = 0u;
            (void)phase_itch5_dispatch(&book, msg_e, sizeof(msg_e), &n);
            ichk += n;
        }
        clock_gettime(CLOCK_MONOTONIC, &it1);
        double ims = (double)(it1.tv_sec - it0.tv_sec) * 1e3 + (double)(it1.tv_nsec - it0.tv_nsec) * 1e-6;
        uint64_t expected_chk = 0u;
        for (size_t i = 0; i < N_OPS; ++i) expected_chk += 10u * (100u + (uint64_t)(i & 1023u));
        assert(ichk == expected_chk);

        /* Pure 1M-op phase_lob_match_ioc() benchmark (pre-seeded single level) */
        phase_lob_init(&book);
        assert(phase_lob_add(&book, false, 200u, (uint64_t)N_OPS));
        struct timespec mt0, mt1;
        clock_gettime(CLOCK_MONOTONIC, &mt0);
        uint64_t mchk = 0u;
        for (size_t i = 0; i < N_OPS; ++i) {
            uint64_t n = 0u;
            mchk += phase_lob_match_ioc(&book, true, 200u, 1u, &n);
        }
        clock_gettime(CLOCK_MONOTONIC, &mt1);
        double mms = (double)(mt1.tv_sec - mt0.tv_sec) * 1e3 + (double)(mt1.tv_nsec - mt0.tv_nsec) * 1e-6;
        assert(mchk == (uint64_t)N_OPS && book.best_ask == -1);
        printf("[PASS] itch5_dispatch (1M A+E rt): %.2f ms (%.2f ns/rt, %.1f M_msgs/s, guards=OK, chk=OK)\n",
               ims, (ims * 1e6) / (double)N_OPS, (2.0 * (double)N_OPS / (ims * 1e-3)) / 1e6);
        printf("[PASS] lob_match_ioc_bench (1M ops): %.2f ms (%.2f ns/op, %.1f M_fills/s, book_empty=OK)\n",
               mms, (mms * 1e6) / (double)N_OPS, ((double)N_OPS / (mms * 1e-3)) / 1e6);
    }
    {
        /* Multi-level VWAP & depth-sweep estimator (clzll/ctzll occupied-only scan) */
        phase_lob_t book;
        phase_lob_init(&book);
        uint64_t f = 0u, n = 0u;
        uint32_t lv = 0u;
        double vwap = 0.0;
        assert(!phase_lob_vwap_depth(&book, true, 100u, &f, &n, &lv, &vwap));
        assert(!phase_lob_vwap_depth(&book, false, 0u, &f, &n, &lv, &vwap));
        assert(phase_lob_add(&book, true, 100u, 50u));
        assert(phase_lob_add(&book, true, 98u, 150u));
        assert(phase_lob_add(&book, false, 102u, 40u));
        assert(phase_lob_add(&book, false, 105u, 60u));
        /* Bid sweep for 150: 50@100 + 100@98 = 14800 / 150 = 98.666667 */
        assert(phase_lob_vwap_depth(&book, true, 150u, &f, &n, &lv, &vwap));
        assert(f == 150u && n == 14800u && lv == 2u && fabs(vwap - (14800.0 / 150.0)) < 1e-9);
        /* Ask sweep exceeding total depth (200 > 100): 40@102 + 60@105 = 10380 */
        assert(phase_lob_vwap_depth(&book, false, 200u, &f, &n, &lv, &vwap));
        assert(f == 100u && n == 10380u && lv == 2u && fabs(vwap - 103.8) < 1e-9);

        /* 1M-op VWAP sweep benchmark */
        const uint64_t iters = 1000000ull;
        double sink = 0.0;
        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        for (uint64_t i = 0u; i < iters; ++i) {
            phase_lob_vwap_depth(&book, (i & 1u) != 0u, 80u, &f, &n, &lv, &vwap);
            sink += vwap;
        }
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double ms = (double)(ts1.tv_sec - ts0.tv_sec) * 1e3 + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
        assert(sink > 0.0);
        printf("[PASS] lob_vwap_depth (1M sweeps): %.2f ms (%.2f ns/op, %.1f M/s, guards=OK)\n",
               ms, (ms * 1e6) / (double)iters, (double)iters / (ms * 1e3));
    }
    {
        /* O(1) mid-price, tick spread, and relative spread in bps + guards */
        phase_lob_t mb;
        phase_lob_init(&mb);
        double mid = 0.0, bps = 0.0;
        int32_t sp = 0;
        assert(!phase_lob_mid_spread_bps(NULL, &mid, &sp, &bps));
        assert(!phase_lob_mid_spread_bps(&mb, &mid, &sp, &bps));
        phase_lob_add(&mb, true, 99u, 100u);
        assert(!phase_lob_mid_spread_bps(&mb, &mid, &sp, &bps)); /* missing ask */
        phase_lob_add(&mb, false, 99u, 50u);
        assert(!phase_lob_mid_spread_bps(&mb, &mid, &sp, &bps)); /* locked book */
        phase_lob_cancel(&mb, false, 99u, 50u);
        phase_lob_add(&mb, false, 101u, 100u);
        assert(phase_lob_mid_spread_bps(&mb, &mid, &sp, &bps));
        assert(sp == 2 && mid == 100.0 && bps > 199.9 && bps < 200.1);
        double acc = 0.0;
        uint64_t t0 = now_ns();
        for (int i = 0; i < 1000000; ++i) {
            (void)phase_lob_mid_spread_bps(&mb, &mid, &sp, &bps);
            acc += bps;
        }
        double dt = (double)(now_ns() - t0) / 1e6;
        assert(acc > 0.0);
        printf("[PASS] lob_mid_spread_bps (1M ops): %.2f ms (%.2f ns/op, mid=%.1f sp=%d bps=%.1f, guards=OK)\n",
               dt, dt * 1000000.0 / 1000000.0, mid, sp, bps);
    }
    {
        /* O(1) Stoikov microprice, imbalance & skew benchmark + guards */
        phase_lob_t book;
        phase_lob_init(&book);
        double mp = 0.0, imb = 0.0, skew = 0.0;
        assert(!phase_lob_microprice_skew(NULL, &mp, &imb, &skew));
        assert(!phase_lob_microprice_skew(&book, &mp, &imb, &skew));
        phase_lob_add(&book, true, 99u, 300u);
        phase_lob_add(&book, false, 101u, 100u);
        /* mp = (101*300 + 99*100)/400 = 40200/400 = 100.5, imb = +0.5, skew = +0.5 */
        assert(phase_lob_microprice_skew(&book, &mp, &imb, &skew));
        assert(fabs(mp - 100.5) < 1e-12);
        assert(fabs(imb - 0.5) < 1e-12);
        assert(fabs(skew - 0.5) < 1e-12);
        /* locked book must fail */
        phase_lob_add(&book, true, 101u, 50u);
        assert(!phase_lob_microprice_skew(&book, &mp, &imb, &skew));
        phase_lob_cancel(&book, true, 101u, 50u);
        /* 1M-op latency bench */
        double acc = 0.0;
        uint64_t t0 = now_ns();
        for (int i = 0; i < 1000000; ++i) {
            (void)phase_lob_microprice_skew(&book, &mp, &imb, &skew);
            acc += mp;
        }
        double dt = (double)(now_ns() - t0) / 1e6;
        assert(acc > 0.0);
        printf("[PASS] lob_microprice_skew (1M ops): %.2f ms (%.2f ns/op, mp=%.1f imb=%+.1f skew=%+.1f, guards=OK)\n",
               dt, dt * 1000000.0 / 1000000.0, mp, imb, skew);
    }
    {
        /* O(occupied levels) top-N cumulative depth imbalance + guards + 1M-op bench */
        phase_lob_t db;
        phase_lob_init(&db);
        uint64_t bs = 0u, as = 0u;
        double imb = 0.0;
        assert(!phase_lob_depth_imbalance(NULL, 3u, &bs, &as, &imb));
        assert(!phase_lob_depth_imbalance(&db, 0u, &bs, &as, &imb));
        assert(!phase_lob_depth_imbalance(&db, 3u, &bs, &as, &imb));
        /* 4 bid levels (100, 99, 98, 97) and 4 ask levels (101, 102, 103, 104) */
        phase_lob_add(&db, true, 100u, 300u);
        phase_lob_add(&db, true,  99u, 200u);
        phase_lob_add(&db, true,  98u, 100u);
        phase_lob_add(&db, true,  97u, 999u); /* excluded at top_n=3 */
        phase_lob_add(&db, false, 101u, 100u);
        phase_lob_add(&db, false, 102u, 100u);
        phase_lob_add(&db, false, 103u, 200u);
        phase_lob_add(&db, false, 104u, 999u); /* excluded at top_n=3 */
        /* top_n=3: bid=600, ask=400 -> imb=(600-400)/1000=+0.2 */
        assert(phase_lob_depth_imbalance(&db, 3u, &bs, &as, &imb));
        assert(bs == 600u && as == 400u && fabs(imb - 0.2) < 1e-12);
        /* top_n=1 matches L1 imbalance: bid=300, ask=100 -> imb=+0.5 */
        assert(phase_lob_depth_imbalance(&db, 1u, &bs, &as, &imb));
        assert(bs == 300u && as == 100u && fabs(imb - 0.5) < 1e-12);
        double acc = 0.0;
        uint64_t t0 = now_ns();
        for (int i = 0; i < 1000000; ++i) {
            (void)phase_lob_depth_imbalance(&db, 3u, &bs, &as, &imb);
            acc += imb;
        }
        double dt = (double)(now_ns() - t0) / 1e6;
        assert(acc > 0.0);
        printf("[PASS] lob_depth_imbalance (1M ops, top3): %.2f ms (%.2f ns/op, b=%llu a=%llu imb=%+.2f, guards=OK)\n",
               dt, dt * 1000000.0 / 1000000.0, (unsigned long long)bs, (unsigned long long)as, imb);
    }
    return 0;
}
