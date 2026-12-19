#include <string.h>
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_llm_moe.h"

#include <assert.h>
#include <inttypes.h>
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

static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static float rand_f32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return (float)((x * 2685821657736338717ULL) >> 40) / (float)(1u << 24) * 2.0f - 1.0f;
}

static void test_aux_loss_free_balance(void) {
    enum { E = 8, K = 2, D = 64, STEPS = 40, BATCH = 128 };
    float gate_w[E * D];
    for (int i = 0; i < E * D; ++i) gate_w[i] = rand_f32() * 0.2f;
    /* Intentionally skew expert 0 and 1 strongly to induce collapse without balancing */
    for (int d = 0; d < D; ++d) {
        gate_w[0 * D + d] += 0.6f;
        gate_w[1 * D + d] += 0.5f;
    }

    phase_moe_router_t r_nobias, r_bal;
    assert(phase_moe_router_init(&r_nobias, E, K, D, 0.0f, gate_w));
    assert(phase_moe_router_init(&r_bal, E, K, D, 0.05f, gate_w));

    float x[D];
    phase_moe_route_t route;
    for (int s = 0; s < STEPS; ++s) {
        for (int b = 0; b < BATCH; ++b) {
            for (int d = 0; d < D; ++d) x[d] = 0.35f + 0.5f * rand_f32();
            phase_moe_router_route(&r_nobias, x, &route);
            phase_moe_router_route(&r_bal, x, &route);
        }
        phase_moe_router_update_bias(&r_bal);
    }

    phase_moe_balance_stats_t sb = phase_moe_router_stats(&r_nobias);
    phase_moe_balance_stats_t sa = phase_moe_router_stats(&r_bal);
    assert(sa.dead_experts == 0u);
    assert(sa.max_over_mean < sb.max_over_mean);
    printf("[PASS] moe_balance (E=%d, top-%d): max/mean %.2fx (dead=%u) -> %.2fx (dead=%u)\n",
           E, K, sb.max_over_mean, sb.dead_experts, sa.max_over_mean, sa.dead_experts);
}

static void test_kl_grad_fd(void) {
    enum { V = 16 };
    float t_logits[V], s_logits[V], grad[V];
    for (int i = 0; i < V; ++i) {
        t_logits[i] = rand_f32() * 2.0f;
        s_logits[i] = rand_f32() * 2.0f;
    }
    float T = 2.0f;
    double kl = phase_moe_kl_distill(t_logits, s_logits, V, T, grad);
    assert(kl > 0.0);

    float eps = 1e-3f;
    double max_err = 0.0;
    for (int i = 0; i < V; ++i) {
        float orig = s_logits[i];
        s_logits[i] = orig + eps;
        double lp = phase_moe_kl_distill(t_logits, s_logits, V, T, NULL);
        s_logits[i] = orig - eps;
        double lm = phase_moe_kl_distill(t_logits, s_logits, V, T, NULL);
        s_logits[i] = orig;
        double fd = (lp - lm) / (2.0 * (double)eps);
        double err = fabs((double)grad[i] - fd);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-3);
    printf("[PASS] kl_distill (T=%.1f): KL=%.6f, max |analytic - fd| = %.2e\n", T, kl, max_err);
}

static void test_early_exit(void) {
    float easy[8] = { 6.0f, 0.2f, -0.5f, 0.1f, -0.2f, 0.0f, 0.3f, -0.1f };
    float hard[8] = { 1.1f, 1.05f, 0.9f, 0.8f, 0.7f, 0.5f, 0.4f, 0.3f };
    float p_easy = 0.0f, p_hard = 0.0f;
    assert(phase_moe_early_exit_check(easy, 8u, 0.75f, &p_easy) == true);
    assert(phase_moe_early_exit_check(hard, 8u, 0.75f, &p_hard) == false);
    printf("[PASS] early_exit: easy p1=%.4f (EXIT), hard p1=%.4f (CONTINUE)\n", p_easy, p_hard);
}

static void bench_sparse_vs_dense(void) {
    enum { E = 8, K = 2, D = 128, TOKENS = 20000 };
    float gate_w[E * D];
    for (int i = 0; i < E * D; ++i) gate_w[i] = rand_f32() * 0.25f;

    int8_t *w_all = (int8_t *)malloc((size_t)(E + 1) * D * D);
    assert(w_all != NULL);
    for (size_t i = 0u; i < (size_t)(E + 1) * D * D; ++i) {
        int r = (int)((rng_state = rng_state * 6364136223846793005ULL + 1ULL) >> 62);
        w_all[i] = (int8_t)((r % 3) - 1);
    }

    phase_moe_ternary_expert_t shared = { D, D, 1.0f / (float)D, w_all };
    phase_moe_ternary_expert_t experts[E];
    for (int e = 0; e < E; ++e) {
        experts[e].d_in = D;
        experts[e].d_out = D;
        experts[e].scale = 1.0f / (float)D;
        experts[e].w = w_all + (size_t)(e + 1) * D * D;
    }

    phase_moe_router_t router;
    assert(phase_moe_router_init(&router, E, K, D, 0.01f, gate_w));

    float x[D], out[D], scratch[D];
    for (int d = 0; d < D; ++d) x[d] = rand_f32();

    /* Warmup */
    for (int i = 0; i < 20; ++i) {
        phase_moe_ffn_sparse(&router, &shared, experts, x, out, scratch);
        phase_moe_ffn_dense(&shared, experts, E, x, out, scratch);
    }

    volatile float sink = 0.0f;
    uint64_t t0 = now_ns();
    for (int i = 0; i < TOKENS; ++i) {
        phase_moe_ffn_dense(&shared, experts, E, x, out, scratch);
        sink += out[i & (D - 1)];
    }
    uint64_t dt_dense = now_ns() - t0;

    t0 = now_ns();
    for (int i = 0; i < TOKENS; ++i) {
        phase_moe_ffn_sparse(&router, &shared, experts, x, out, scratch);
        sink += out[i & (D - 1)];
    }
    uint64_t dt_sparse = now_ns() - t0;

    double dense_tps = (double)TOKENS / ((double)dt_dense / 1e9);
    double sparse_tps = (double)TOKENS / ((double)dt_sparse / 1e9);
    {
        float t_log[8] = { 2.4f, 0.8f, -0.5f, 1.3f, 0.1f, -1.2f, 0.6f, 1.7f };
        float s_log[8] = { 1.1f, 1.4f, -0.2f, 0.5f, -0.4f, -0.8f, 1.0f, 0.9f };
        float grad[8];
        float T = 2.0f;
        double jsd = phase_moe_jsd_distill(t_log, s_log, 8u, T, grad);
        double jsd_self = phase_moe_jsd_distill(t_log, t_log, 8u, T, NULL);
        double jsd_sym = phase_moe_jsd_distill(s_log, t_log, 8u, T, NULL);
        assert(jsd >= 0.0 && jsd <= log(2.0) * (double)T * (double)T + 1e-9);
        assert(fabs(jsd_self) < 1e-12);
        assert(fabs(jsd - jsd_sym) < 1e-12);
        double max_err = 0.0;
        float eps = 1e-3f;
        for (size_t i = 0u; i < 8u; ++i) {
            float orig = s_log[i];
            s_log[i] = orig + eps;
            double lp = phase_moe_jsd_distill(t_log, s_log, 8u, T, NULL);
            s_log[i] = orig - eps;
            double lm = phase_moe_jsd_distill(t_log, s_log, 8u, T, NULL);
            s_log[i] = orig;
            double fd = (lp - lm) / (2.0 * (double)eps);
            double e = fabs((double)grad[i] - fd);
            if (e > max_err) max_err = e;
        }
        assert(max_err < 1e-4);
        printf("[PASS] jsd_distill (T=%.1f): JSD=%.6f sym_err=%.2e max |analytic - fd| = %.2e\n",
               (double)T, jsd, fabs(jsd - jsd_sym), max_err);
    }
    printf("BitNet MoE FFN (D=%d, 1 shared + %d/%d routed, %d tok, sink=%.3f):\n",
           D, K, E, TOKENS, sink);
    printf("  Dense  (9/9 active) : %.2f ms  (%.0f tok/s)\n", (double)dt_dense / 1e6, dense_tps);
    printf("  Sparse (3/9 active) : %.2f ms  (%.0f tok/s) [%.2fx speedup]\n",
           (double)dt_sparse / 1e6, sparse_tps, (double)dt_dense / (double)dt_sparse);

    free(w_all);
}

int main(void) {
    test_aux_loss_free_balance();
    test_kl_grad_fd();
    test_early_exit();
    if (getenv("PHASE_SKIP_BENCH") == NULL) {
        bench_sparse_vs_dense();
    }
    {
        /* Cosine hidden-state distillation: scale invariance, zero-norm safety, analytic vs FD grad */
        const float ht[8] = { 1.2f, -0.5f, 0.8f, 0.3f, -1.1f, 0.6f, 0.9f, -0.4f };
        float hs[8]       = { 0.4f, -0.9f, 1.3f, -0.2f, -0.7f, 1.1f, 0.2f, 0.5f };
        float grad[8];
        double loss = phase_moe_cosine_distill(ht, hs, 8u, grad);
        assert(loss > 0.0 && loss < 2.0);
        /* Scale invariance: 7.5 * hs has identical loss */
        float hs_scaled[8];
        for (size_t i = 0; i < 8u; ++i) hs_scaled[i] = hs[i] * 7.5f;
        double loss_s = phase_moe_cosine_distill(ht, hs_scaled, 8u, NULL);
        assert(fabs(loss - loss_s) < 1e-6);
        /* Identical -> 0.0, opposite -> 2.0, zero -> 0.0 (no NaN) */
        assert(fabs(phase_moe_cosine_distill(ht, ht, 8u, NULL)) < 1e-12);
        float ht_neg[8], zeros[8] = {0};
        for (size_t i = 0; i < 8u; ++i) ht_neg[i] = -ht[i];
        assert(fabs(phase_moe_cosine_distill(ht, ht_neg, 8u, NULL) - 2.0) < 1e-12);
        double zloss = phase_moe_cosine_distill(zeros, hs, 8u, grad);
        assert(zloss == 0.0 && grad[0] == 0.0f && isfinite(zloss));
        /* Central finite-difference gradient check */
        double max_err = 0.0;
        const float eps = 1e-3f;
        (void)phase_moe_cosine_distill(ht, hs, 8u, grad);
        for (size_t i = 0; i < 8u; ++i) {
            float orig = hs[i];
            hs[i] = orig + eps;
            double lp = phase_moe_cosine_distill(ht, hs, 8u, NULL);
            hs[i] = orig - eps;
            double lm = phase_moe_cosine_distill(ht, hs, 8u, NULL);
            hs[i] = orig;
            double fd = (lp - lm) / (2.0 * (double)eps);
            double err = fabs((double)grad[i] - fd);
            if (err > max_err) max_err = err;
        }
        assert(max_err < 5e-4);
        printf("[PASS] cosine_distill: loss=%.6f scale_inv=OK zero_safe=OK max|a-fd|=%.2e\n", loss, max_err);
    }
    {
        /* Huber (Smooth-L1) distillation: quadratic + linear outlier clamp + FD grad check */
        const size_t hn = 6u;
        const float t_vec[6] = {0.1f, -0.5f, 2.0f, 0.0f, -3.5f, 1.2f};
        float s_vec[6]       = {0.3f, -0.2f, 5.5f, -4.0f, -3.1f, 1.2f};
        float g_vec[6]       = {0};
        const float delta = 1.0f;
        double hloss = phase_moe_huber_distill(t_vec, s_vec, hn, delta, g_vec);
        assert(hloss > 0.0);
        assert(phase_moe_huber_distill(t_vec, t_vec, hn, delta, NULL) == 0.0);
        assert(phase_moe_huber_distill(t_vec, s_vec, hn, 0.0f, g_vec) == 0.0);
        /* Reload student after zero-delta test and verify finite-difference gradient */
        float g_check[6] = {0};
        (void)phase_moe_huber_distill(t_vec, s_vec, hn, delta, g_check);
        double max_err = 0.0;
        const float eps = 1e-3f;
        for (size_t i = 0u; i < hn; ++i) {
            float orig = s_vec[i];
            s_vec[i] = orig + eps;
            double lp = phase_moe_huber_distill(t_vec, s_vec, hn, delta, NULL);
            s_vec[i] = orig - eps;
            double lm = phase_moe_huber_distill(t_vec, s_vec, hn, delta, NULL);
            s_vec[i] = orig;
            double fd = (lp - lm) / (2.0 * (double)eps);
            double err = fabs((double)g_check[i] - fd);
            if (err > max_err) max_err = err;
        }
        assert(max_err < 1e-4);
        /* Outlier grad must be clamped to +-delta/n */
        assert(fabs((double)g_check[2] - (double)(delta / (float)hn)) < 1e-6);
        assert(fabs((double)g_check[3] + (double)(delta / (float)hn)) < 1e-6);
        printf("[PASS] huber_distill (d=1.0): loss=%.6f clamp=OK max|a-fd|=%.2e\n", hloss, max_err);
    }
    {
        /* Mode-seeking Reverse-KL distillation + finite-difference gradient check */
        const float t_log[5] = { 2.1f, -0.5f, 1.0f, 0.3f, -1.2f };
        const float s_log[5] = { 0.4f,  0.8f, -0.2f, 1.5f,  0.1f };
        const float T = 2.0f;
        float g[5] = {0};
        double rkl = phase_moe_reverse_kl_distill(t_log, s_log, 5u, T, g);
        assert(rkl > 0.0);
        /* Identical distribution gives ~0 loss */
        double rkl_same = phase_moe_reverse_kl_distill(t_log, t_log, 5u, T, NULL);
        assert(fabs(rkl_same) < 1e-12);
        /* Invalid args return 0 cleanly */
        float gz[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        assert(phase_moe_reverse_kl_distill(NULL, s_log, 5u, T, gz) == 0.0 && gz[0] == 0.0f);
        assert(phase_moe_reverse_kl_distill(t_log, s_log, 5u, 0.0f, gz) == 0.0 && gz[1] == 0.0f);
        /* Central finite-difference check */
        const float eps = 1e-3f;
        double max_err = 0.0;
        for (size_t i = 0u; i < 5u; ++i) {
            float sp[5], sm[5];
            memcpy(sp, s_log, sizeof(s_log));
            memcpy(sm, s_log, sizeof(s_log));
            sp[i] += eps;
            sm[i] -= eps;
            double fd = (phase_moe_reverse_kl_distill(t_log, sp, 5u, T, NULL) -
                         phase_moe_reverse_kl_distill(t_log, sm, 5u, T, NULL)) / (2.0 * (double)eps);
            double err = fabs((double)g[i] - fd);
            if (err > max_err) max_err = err;
        }
        assert(max_err < 1e-3);
        printf("[PASS] reverse_kl_distill (T=%.1f): RKL=%.6f same=%.2e max|a-fd|=%.2e\n",
               T, rkl, rkl_same, max_err);
    }
    {
        /* MSE hidden-state distillation: exactness, zero-error identity, FD grad, guards */
        const float t_h[4] = { 1.0f, -2.0f, 0.5f, 3.0f };
        const float s_h[4] = { 1.5f, -1.0f, 0.5f, 1.0f };
        float g[4] = { 0 };
        double loss = phase_moe_mse_distill(t_h, s_h, 4u, g);
        /* ((0.5)^2 + (1)^2 + 0 + (-2)^2) / 4 = 5.25 / 4 = 1.3125 */
        assert(fabs(loss - 1.3125) < 1e-12);
        assert(fabs(phase_moe_mse_distill(t_h, t_h, 4u, NULL)) < 1e-12);
        assert(phase_moe_mse_distill(NULL, s_h, 4u, g) == 0.0);
        assert(phase_moe_mse_distill(t_h, NULL, 4u, g) == 0.0);
        assert(phase_moe_mse_distill(t_h, s_h, 0u, g) == 0.0);
        double max_err = 0.0;
        const float eps = 1e-3f;
        for (size_t i = 0u; i < 4u; ++i) {
            float sp[4], sm[4];
            memcpy(sp, s_h, sizeof(sp));
            memcpy(sm, s_h, sizeof(sm));
            sp[i] += eps;
            sm[i] -= eps;
            double fd = (phase_moe_mse_distill(t_h, sp, 4u, NULL) -
                         phase_moe_mse_distill(t_h, sm, 4u, NULL)) / (2.0 * (double)eps);
            double err = fabs((double)g[i] - fd);
            if (err > max_err) max_err = err;
        }
        assert(max_err < 1e-4);
        printf("[PASS] mse_distill: loss=%.6f zero_id=OK guards=3/3 max|a-fd|=%.2e\n", loss, max_err);
    }
    {
        /* Log-Cosh distillation: exact-match=0, symmetry, overflow-safety, guards, FD grad check */
        const float t[5] = { 1.0f, -0.5f, 0.25f, 2.0f, -1.5f };
        const float s[5] = { 1.4f, -0.5f, -0.75f, 0.5f, -1.0f };
        float g[5] = {0};
        assert(phase_moe_logcosh_distill(NULL, s, 5u, g) == 0.0);
        assert(phase_moe_logcosh_distill(t, NULL, 5u, g) == 0.0);
        assert(phase_moe_logcosh_distill(t, s, 0u, g) == 0.0);
        assert(phase_moe_logcosh_distill(t, t, 5u, g) == 0.0);
        for (size_t i = 0u; i < 5u; ++i) assert(fabsf(g[i]) < 1e-7f);
        double l_ts = phase_moe_logcosh_distill(t, s, 5u, g);
        double l_st = phase_moe_logcosh_distill(s, t, 5u, NULL);
        assert(l_ts > 0.0 && fabs(l_ts - l_st) < 1e-12);
        /* Overflow-safety on large outlier residual (|d| = 200) */
        const float big_t[1] = { -100.0f };
        const float big_s[1] = {  100.0f };
        float big_g[1] = {0};
        double l_big = phase_moe_logcosh_distill(big_t, big_s, 1u, big_g);
        assert(isfinite(l_big) && fabs(l_big - (200.0 - 0.6931471805599453)) < 1e-9);
        assert(fabsf(big_g[0] - 1.0f) < 1e-6f);
        /* Central finite-difference gradient check */
        const float eps = 1e-3f;
        float max_fd_err = 0.0f;
        for (size_t i = 0u; i < 5u; ++i) {
            float sp[5], sm[5];
            memcpy(sp, s, sizeof(s));
            memcpy(sm, s, sizeof(s));
            sp[i] += eps;
            sm[i] -= eps;
            double fd = (phase_moe_logcosh_distill(t, sp, 5u, NULL) -
                         phase_moe_logcosh_distill(t, sm, 5u, NULL)) / (2.0 * (double)eps);
            float err = fabsf((float)fd - g[i]);
            if (err > max_fd_err) max_fd_err = err;
        }
        assert(max_fd_err < 1e-4f);
        printf("[PASS] moe_logcosh_distill: loss=%.6f big=%.4f max_fd_err=%.2e (sym+overflow+guards=OK)\n",
               l_ts, l_big, max_fd_err);
    }
    return 0;
}
