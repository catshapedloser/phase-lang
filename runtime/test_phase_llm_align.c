#include "phase_llm_align.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static void test_chat_template_and_loss_mask(void) {
    const char *sys_txt = "You write verified Phase code.";
    const char *usr_txt = "Write add(a, b).";
    const char *ast_txt = "fn add(a: i32, b: i32) -> i32 { return a + b }";
    const char *tc_txt  = "phasec check add.ph";
    const char *tr_txt  = "OK";

    phase_align_turn_t turns[5] = {
        { PHASE_ROLE_SYSTEM,      sys_txt, strlen(sys_txt) },
        { PHASE_ROLE_USER,        usr_txt, strlen(usr_txt) },
        { PHASE_ROLE_ASSISTANT,   ast_txt, strlen(ast_txt) },
        { PHASE_ROLE_TOOL_CALL,   tc_txt,  strlen(tc_txt)  },
        { PHASE_ROLE_TOOL_RESULT, tr_txt,  strlen(tr_txt)  }
    };
    char buf[512];
    uint8_t mask[512];
    int n = phase_align_format_chat(turns, 5u, buf, mask, sizeof(buf));
    assert(n > 0 && n < (int)sizeof(buf));
    buf[n] = '\0';

    size_t masked_ones = 0u;
    for (int i = 0; i < n; ++i) {
        if (mask[i] == 1u) masked_ones++;
    }
    /* Exactly assistant payload bytes receive loss=1 */
    assert(masked_ones == strlen(ast_txt));
    assert(strstr(buf, "<|system|>\nYou write verified Phase code.<|end|>\n") != NULL);
    assert(strstr(buf, "<|assistant|>\nfn add(a: i32, b: i32) -> i32 { return a + b }<|end|>\n") != NULL);

    /* Reject undersized buffer */
    assert(phase_align_format_chat(turns, 5u, buf, mask, 10u) == -1);
    printf("[PASS] chat_template_mask: total_bytes=%d assistant_loss_bytes=%zu (0 prompt leak)\n",
           n, masked_ones);
}

static void test_dpo_finite_diff(void) {
    const double lw = -12.4, ll = -18.9, rw = -13.1, rl = -17.0, beta = 0.1;
    const double eps = 1e-6;
    phase_align_pref_out_t out = phase_align_dpo_loss(lw, ll, rw, rl, beta);
    double lp = phase_align_dpo_loss(lw + eps, ll, rw, rl, beta).loss;
    double lm = phase_align_dpo_loss(lw - eps, ll, rw, rl, beta).loss;
    double fd_w = (lp - lm) / (2.0 * eps);

    double lp2 = phase_align_dpo_loss(lw, ll + eps, rw, rl, beta).loss;
    double lm2 = phase_align_dpo_loss(lw, ll - eps, rw, rl, beta).loss;
    double fd_l = (lp2 - lm2) / (2.0 * eps);

    double err_w = fabs(out.grad_logp_w - fd_w);
    double err_l = fabs(out.grad_logp_l - fd_l);
    assert(err_w < 1e-9 && err_l < 1e-9);
    assert(out.win == true);
    printf("[PASS] dpo_loss_grad: loss=%.6f margin=%.4f max|a-fd|=%.2e\n",
           out.loss, out.margin, fmax(err_w, err_l));
}

static void test_simpo_finite_diff(void) {
    const double lw = -42.0, ll = -90.0, beta = 2.0, gamma = 0.5;
    const size_t nw = 30u, nl = 45u;
    const double eps = 1e-6;
    phase_align_pref_out_t out = phase_align_simpo_loss(lw, nw, ll, nl, beta, gamma);
    double lp = phase_align_simpo_loss(lw + eps, nw, ll, nl, beta, gamma).loss;
    double lm = phase_align_simpo_loss(lw - eps, nw, ll, nl, beta, gamma).loss;
    double fd_w = (lp - lm) / (2.0 * eps);

    double lp2 = phase_align_simpo_loss(lw, nw, ll + eps, nl, beta, gamma).loss;
    double lm2 = phase_align_simpo_loss(lw, nw, ll - eps, nl, beta, gamma).loss;
    double fd_l = (lp2 - lm2) / (2.0 * eps);

    double err_w = fabs(out.grad_logp_w - fd_w);
    double err_l = fabs(out.grad_logp_l - fd_l);
    assert(err_w < 1e-9 && err_l < 1e-9);
    assert(out.win == true);
    printf("[PASS] simpo_loss_grad: loss=%.6f margin=%.4f max|a-fd|=%.2e (ref-free)\n",
           out.loss, out.margin, fmax(err_w, err_l));
}

static void bench_pref_losses(void) {
    struct timespec t0, t1;
    volatile double sink = 0.0;
    const uint64_t iters = 1000000ULL;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint64_t i = 0; i < iters; ++i) {
        double x = (double)(i % 100u) * -0.1;
        phase_align_pref_out_t r = phase_align_dpo_loss(x - 10.0, x - 15.0, -11.0, -14.0, 0.1);
        sink += r.loss + r.grad_logp_w;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dpo_ns = ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / (double)iters;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint64_t i = 0; i < iters; ++i) {
        double x = (double)(i % 100u) * -0.1;
        phase_align_pref_out_t r = phase_align_simpo_loss(x - 30.0, 30u, x - 60.0, 40u, 2.0, 0.5);
        sink += r.loss + r.grad_logp_w;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double simpo_ns = ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / (double)iters;

    /* Stability check at extreme margins (no NaN/Inf) */
    phase_align_pref_out_t hi = phase_align_dpo_loss(1000.0, -1000.0, 0.0, 0.0, 1.0);
    phase_align_pref_out_t lo = phase_align_dpo_loss(-1000.0, 1000.0, 0.0, 0.0, 1.0);
    assert(isfinite(hi.loss) && isfinite(lo.loss) && isfinite(sink));
    printf("[PASS] pref_bench (1M ops): dpo=%.2f ns/op simpo=%.2f ns/op extreme_finite=OK\n",
           dpo_ns, simpo_ns);
}

int main(void) {
    test_chat_template_and_loss_mask();
    test_dpo_finite_diff();
    test_simpo_finite_diff();
    bench_pref_losses();
    {
        double lw = -1.2, ll = -2.5, rw = -1.4, rl = -2.2, beta = 0.5;
        double eps = 1e-6;
        phase_align_pref_out_t o = phase_align_ipo_loss(lw, ll, rw, rl, beta);
        double fd_w = (phase_align_ipo_loss(lw + eps, ll, rw, rl, beta).loss -
                       phase_align_ipo_loss(lw - eps, ll, rw, rl, beta).loss) / (2.0 * eps);
        double fd_l = (phase_align_ipo_loss(lw, ll + eps, rw, rl, beta).loss -
                       phase_align_ipo_loss(lw, ll - eps, rw, rl, beta).loss) / (2.0 * eps);
        double err_w = fabs(o.grad_logp_w - fd_w);
        double err_l = fabs(o.grad_logp_l - fd_l);
        double max_err = (err_w > err_l) ? err_w : err_l;
        assert(o.win && max_err < 1e-9);
        printf("[PASS] ipo_loss_grad: loss=%.6f margin=%.4f max|a-fd|=%.2e (zero-exp)\n",
               o.loss, o.margin, max_err);
        /* 1M-op timing */
        volatile double sink = 0.0;
        struct timespec it0, it1;
        clock_gettime(CLOCK_MONOTONIC, &it0);
        for (int k = 0; k < 1000000; ++k) {
            phase_align_pref_out_t r = phase_align_ipo_loss(lw + 1e-7 * (double)(k & 7), ll, rw, rl, beta);
            sink += r.loss;
        }
        clock_gettime(CLOCK_MONOTONIC, &it1);
        double ins = ((double)(it1.tv_sec - it0.tv_sec) * 1e9 + (double)(it1.tv_nsec - it0.tv_nsec)) / 1e6;
        assert(isfinite(sink));
        printf("[PASS] ipo_bench (1M ops): ipo=%.2f ns/op (zero-exp quadratic)\n", ins);
    }
    {
        double lp = -1.4, rp = -1.8, zref = 0.1, beta = 0.5, lam = 1.0, eps = 1e-6;
        /* Desirable (phasec PASS) */
        phase_align_pref_out_t od = phase_align_kto_loss(lp, rp, zref, beta, lam, true);
        double fd_d = (phase_align_kto_loss(lp + eps, rp, zref, beta, lam, true).loss -
                       phase_align_kto_loss(lp - eps, rp, zref, beta, lam, true).loss) / (2.0 * eps);
        double err_d = fabs(od.grad_logp_w - fd_d);
        assert(od.win && err_d < 1e-9);
        /* Undesirable (phasec FAIL) */
        double lp_u = -2.1, rp_u = -1.5;
        phase_align_pref_out_t ou = phase_align_kto_loss(lp_u, rp_u, zref, beta, lam, false);
        double fd_u = (phase_align_kto_loss(lp_u + eps, rp_u, zref, beta, lam, false).loss -
                       phase_align_kto_loss(lp_u - eps, rp_u, zref, beta, lam, false).loss) / (2.0 * eps);
        double err_u = fabs(ou.grad_logp_l - fd_u);
        assert(ou.win && err_u < 1e-9);
        /* Extreme margins remain finite */
        phase_align_pref_out_t ox = phase_align_kto_loss(1e4, 0.0, 0.0, 1.0, 1.0, true);
        phase_align_pref_out_t on = phase_align_kto_loss(-1e4, 0.0, 0.0, 1.0, 1.0, false);
        assert(isfinite(ox.loss) && isfinite(ox.grad_logp_w) && isfinite(on.loss) && isfinite(on.grad_logp_l));
        double max_err = (err_d > err_u) ? err_d : err_u;
        printf("[PASS] kto_loss_grad: d_loss=%.6f u_loss=%.6f max|a-fd|=%.2e (unpaired, extreme_finite=OK)\n",
               od.loss, ou.loss, max_err);
        /* 1M-op timing */
        volatile double sink = 0.0;
        struct timespec kt0, kt1;
        clock_gettime(CLOCK_MONOTONIC, &kt0);
        for (int k = 0; k < 1000000; ++k) {
            phase_align_pref_out_t r = phase_align_kto_loss(lp + 1e-7 * (double)(k & 7), rp, zref, beta, lam, (k & 1) == 0);
            sink += r.loss;
        }
        clock_gettime(CLOCK_MONOTONIC, &kt1);
        double kns = ((double)(kt1.tv_sec - kt0.tv_sec) * 1e9 + (double)(kt1.tv_nsec - kt0.tv_nsec)) / 1e6;
        assert(isfinite(sink));
        printf("[PASS] kto_bench (1M ops): kto=%.2f ns/op (unpaired binary)\n", kns);
    }
    {
        /* ORPO odds-ratio loss + analytic gradient vs central finite difference */
        double lw = -0.35, ll = -0.95, lam = 0.5, gw = 0.0, gl = 0.0, delta = 0.0;
        double loss = phase_orpo_loss_grad(lw, ll, lam, &gw, &gl, &delta);
        double eps = 1e-6;
        double fdw = (phase_orpo_loss_grad(lw + eps, ll, lam, NULL, NULL, NULL) -
                      phase_orpo_loss_grad(lw - eps, ll, lam, NULL, NULL, NULL)) / (2.0 * eps);
        double fdl = (phase_orpo_loss_grad(lw, ll + eps, lam, NULL, NULL, NULL) -
                      phase_orpo_loss_grad(lw, ll - eps, lam, NULL, NULL, NULL)) / (2.0 * eps);
        double err_w = fabs(gw - fdw);
        double err_l = fabs(gl - fdl);
        double max_err = err_w > err_l ? err_w : err_l;
        assert(isfinite(loss) && isfinite(gw) && isfinite(gl) && delta > 0.0);
        assert(max_err < 1e-8);
        /* Extreme finite boundary safety */
        double egw = 0.0, egl = 0.0, ed = 0.0;
        double eloss = phase_orpo_loss_grad(-1000.0, -1e-12, lam, &egw, &egl, &ed);
        assert(isfinite(eloss) && isfinite(egw) && isfinite(egl) && isfinite(ed));
        printf("[PASS] orpo_loss_grad: loss=%.6f log_or=%.4f max|a-fd|=%.2e (ref-free, extreme_finite=OK)\n",
               loss, delta, max_err);
        /* 1M-op ORPO throughput benchmark */
        struct timespec ot0, ot1;
        clock_gettime(CLOCK_MONOTONIC, &ot0);
        volatile double osink = 0.0;
        for (int k = 0; k < 1000000; ++k) {
            double o_gw = 0.0, o_gl = 0.0;
            osink += phase_orpo_loss_grad(-0.35 - 1e-7 * (double)(k & 255), -0.95, lam, &o_gw, &o_gl, NULL);
        }
        clock_gettime(CLOCK_MONOTONIC, &ot1);
        double ons = ((double)(ot1.tv_sec - ot0.tv_sec) * 1e9 + (double)(ot1.tv_nsec - ot0.tv_nsec)) / 1e6;
        (void)osink;
        printf("[PASS] orpo_bench (1M ops): orpo=%.2f ns/op (ref-free odds-ratio)\n", ons);
    }
    {
        /* CPO (ref-free + NLL anchor): analytic vs FD grad + extreme finiteness + 1M-op bench */
        double lw = -18.4, ll = -21.9, beta = 0.1, lam = 1.0;
        size_t len_w = 16u;
        phase_align_pref_out_t r = phase_align_cpo_loss(lw, len_w, ll, beta, lam);
        double eps = 1e-6;
        double fdw = (phase_align_cpo_loss(lw + eps, len_w, ll, beta, lam).loss -
                      phase_align_cpo_loss(lw - eps, len_w, ll, beta, lam).loss) / (2.0 * eps);
        double fdl = (phase_align_cpo_loss(lw, len_w, ll + eps, beta, lam).loss -
                      phase_align_cpo_loss(lw, len_w, ll - eps, beta, lam).loss) / (2.0 * eps);
        double err = fmax(fabs(r.grad_logp_w - fdw), fabs(r.grad_logp_l - fdl));
        assert(r.win && isfinite(r.loss) && err < 1e-9);
        /* Extreme margin finiteness */
        phase_align_pref_out_t hi = phase_align_cpo_loss(-1.0, 4u, -1e5, 0.5, 1.0);
        phase_align_pref_out_t lo = phase_align_cpo_loss(-1e5, 4u, -1.0, 0.5, 1.0);
        assert(isfinite(hi.loss) && isfinite(hi.grad_logp_w) && isfinite(lo.loss) && isfinite(lo.grad_logp_l));
        printf("[PASS] cpo_loss_grad: loss=%.6f margin=%.4f max|a-fd|=%.2e (ref-free+NLL, extreme_finite=OK)\n",
               r.loss, r.margin, err);
        struct timespec t0, t1;
        volatile double sink = 0.0;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (uint64_t i = 0; i < 1000000ULL; ++i) {
            phase_align_pref_out_t p = phase_align_cpo_loss(lw - (double)(i & 7u) * 0.01, len_w, ll, beta, lam);
            sink += p.loss + p.grad_logp_w;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ns = ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / 1000000.0;
        (void)sink;
        printf("[PASS] cpo_bench (1M ops): cpo=%.2f ns/op (ref-free + NLL anchor)\n", ns);
    }
    {
        /* GRPO group-relative advantages: zero-mean, unit-scale, zero-var safe, 1M-op bench */
        const double rw[4] = {1.0, 0.0, 1.0, 0.0};
        double adv[4] = {0};
        assert(phase_align_grpo_advantages(rw, 4u, 1e-6, adv));
        double mean_a = 0.0, var_a = 0.0;
        for (size_t i = 0u; i < 4u; ++i) mean_a += adv[i];
        mean_a /= 4.0;
        for (size_t i = 0u; i < 4u; ++i) var_a += (adv[i] - mean_a) * (adv[i] - mean_a);
        var_a /= 4.0;
        assert(fabs(mean_a) < 1e-12);
        assert(fabs(sqrt(var_a) - 1.0) < 1e-5);
        assert(adv[0] > 0.99 && adv[1] < -0.99);

        /* Zero-variance tie group must yield exact zeros (zero NaN/Inf) */
        const double ties[4] = {1.0, 1.0, 1.0, 1.0};
        assert(phase_align_grpo_advantages(ties, 4u, 1e-6, adv));
        for (size_t i = 0u; i < 4u; ++i) assert(adv[i] == 0.0);
        assert(!phase_align_grpo_advantages(NULL, 4u, 1e-6, adv));
        assert(!phase_align_grpo_advantages(rw, 0u, 1e-6, adv));
        assert(!phase_align_grpo_advantages(rw, 4u, -1.0, adv));

        const uint64_t iters = 1000000ull;
        double sink = 0.0;
        struct timespec g0, g1;
        clock_gettime(CLOCK_MONOTONIC, &g0);
        for (uint64_t i = 0u; i < iters; ++i) {
            phase_align_grpo_advantages(rw, 4u, 1e-6, adv);
            sink += adv[i & 3u];
        }
        clock_gettime(CLOCK_MONOTONIC, &g1);
        double ns = ((double)(g1.tv_sec - g0.tv_sec) * 1e9 + (double)(g1.tv_nsec - g0.tv_nsec)) / (double)iters;
        assert(isfinite(sink));
        printf("[PASS] grpo_advantages (G=4, 1M ops): %.2f ns/op (zero_mean=OK, tie_zero=OK, guards=OK)\n", ns);
    }
    {
        /* SLiC-HF hinge + NLL calibration: active hinge, saturated margin, guard, FD check */
        phase_align_pref_out_t act = phase_align_slic_loss(-2.0, 4u, -2.5, 1.0, 0.4);
        assert(!act.win && fabs(act.loss - 0.70) < 1e-12);
        const double eps = 1e-6;
        double fdw = (phase_align_slic_loss(-2.0 + eps, 4u, -2.5, 1.0, 0.4).loss -
                      phase_align_slic_loss(-2.0 - eps, 4u, -2.5, 1.0, 0.4).loss) / (2.0 * eps);
        double fdl = (phase_align_slic_loss(-2.0, 4u, -2.5 + eps, 1.0, 0.4).loss -
                      phase_align_slic_loss(-2.0, 4u, -2.5 - eps, 1.0, 0.4).loss) / (2.0 * eps);
        double max_err = fmax(fabs(act.grad_logp_w - fdw), fabs(act.grad_logp_l - fdl));
        assert(max_err < 1e-8);
        phase_align_pref_out_t sat = phase_align_slic_loss(-1.0, 4u, -3.0, 1.0, 0.4);
        assert(sat.win && fabs(sat.loss - 0.10) < 1e-12 && sat.grad_logp_l == 0.0);
        phase_align_pref_out_t bad = phase_align_slic_loss(-1.0, 0u, -3.0, 1.0, 0.4);
        assert(bad.loss == 0.0 && !bad.win);
        printf("[PASS] slic_loss_grad: act=%.4f sat=%.4f max|a-fd|=%.2e (zero-exp hinge+NLL, guards=OK)\n",
               act.loss, sat.loss, max_err);
        volatile double sink = 0.0;
        struct timespec st0, st1;
        clock_gettime(CLOCK_MONOTONIC, &st0);
        for (int i = 0; i < 1000000; ++i) {
            phase_align_pref_out_t r = phase_align_slic_loss(-2.0 - 1e-7 * (double)i, 4u, -2.5, 1.0, 0.4);
            sink += r.loss;
        }
        clock_gettime(CLOCK_MONOTONIC, &st1);
        double ns = ((double)(st1.tv_sec - st0.tv_sec) * 1e9 + (double)(st1.tv_nsec - st0.tv_nsec)) / 1000000.0;
        assert(sink > 0.0);
        printf("[PASS] slic_bench (1M ops): slic=%.2f ns/op (ref-free zero-exp)\n", ns);
    }
    {
        /* RLOO (REINFORCE Leave-One-Out) exactness, zero-mean, tie-zero, guards + 1M bench */
        const double rw[4] = { 1.0, 0.0, 0.0, 0.0 };
        double adv[4] = { 0 };
        assert(phase_align_rloo_advantages(rw, 4u, adv));
        assert(fabs(adv[0] - 1.0) < 1e-12);
        assert(fabs(adv[1] - (-1.0 / 3.0)) < 1e-12);
        double sm = adv[0] + adv[1] + adv[2] + adv[3];
        assert(fabs(sm) < 1e-12);
        /* All tied -> exact 0 */
        const double tie[4] = { 0.5, 0.5, 0.5, 0.5 };
        assert(phase_align_rloo_advantages(tie, 4u, adv));
        for (size_t i = 0u; i < 4u; ++i) assert(fabs(adv[i]) < 1e-12);
        /* Guards: n<2, NULL, NaN */
        assert(!phase_align_rloo_advantages(rw, 1u, adv));
        assert(!phase_align_rloo_advantages(rw, 0u, adv));
        assert(!phase_align_rloo_advantages(NULL, 4u, adv));
        assert(!phase_align_rloo_advantages(rw, 4u, NULL));
        const double bad[2] = { 1.0, NAN };
        assert(!phase_align_rloo_advantages(bad, 2u, adv));
        /* 1M-op bench */
        const double b_rw[4] = { 1.0, 0.25, 0.0, 0.75 };
        volatile double sink = 0.0;
        struct timespec _ts0, _ts1; clock_gettime(CLOCK_MONOTONIC, &_ts0);
        for (int it = 0; it < 1000000; ++it) {
            phase_align_rloo_advantages(b_rw, 4u, adv);
            sink += adv[0];
        }
        clock_gettime(CLOCK_MONOTONIC, &_ts1); double ns_op = ((double)(_ts1.tv_sec - _ts0.tv_sec) * 1e9 + (double)(_ts1.tv_nsec - _ts0.tv_nsec)) / 1e6;
        (void)sink;
        printf("[PASS] rloo_advantages (G=4, 1M ops): %.2f ns/op (zero_mean=OK, tie_zero=OK, guards=5/5)\n", ns_op);
    }
    printf("ALL_ALIGN_TESTS=PASS\n");
    {
        /* cDPO: eps=0 matches DPO, exact finite min at z*=log((1-eps)/eps), FD<1e-8, guards */
        const double lw = -1.7, ll = -3.2, rw = -2.0, rl = -2.8, beta = 0.5, eps = 0.1;
        const double h = 1e-6;
        phase_align_pref_out_t d0 = phase_align_dpo_loss(lw, ll, rw, rl, beta);
        phase_align_pref_out_t c0 = phase_align_cdpo_loss(lw, ll, rw, rl, beta, 0.0);
        assert(fabs(c0.loss - d0.loss) < 1e-12);
        assert(fabs(c0.grad_logp_w - d0.grad_logp_w) < 1e-12);

        phase_align_pref_out_t o  = phase_align_cdpo_loss(lw, ll, rw, rl, beta, eps);
        phase_align_pref_out_t wp = phase_align_cdpo_loss(lw + h, ll, rw, rl, beta, eps);
        phase_align_pref_out_t wm = phase_align_cdpo_loss(lw - h, ll, rw, rl, beta, eps);
        phase_align_pref_out_t lp = phase_align_cdpo_loss(lw, ll + h, rw, rl, beta, eps);
        phase_align_pref_out_t lm = phase_align_cdpo_loss(lw, ll - h, rw, rl, beta, eps);
        double ew = fabs(o.grad_logp_w - (wp.loss - wm.loss) / (2.0 * h));
        double el = fabs(o.grad_logp_l - (lp.loss - lm.loss) / (2.0 * h));
        assert(ew < 1e-8 && el < 1e-8 && o.win);

        /* Exact finite stationary point z* = log(0.9 / 0.1) */
        double z_star = log((1.0 - eps) / eps);
        phase_align_pref_out_t opt = phase_align_cdpo_loss(z_star / beta, 0.0, 0.0, 0.0, beta, eps);
        assert(fabs(opt.grad_logp_w) < 1e-12);

        /* Invalid eps/beta guards */
        assert(phase_align_cdpo_loss(lw, ll, rw, rl, beta, 0.5).loss == 0.0);
        assert(phase_align_cdpo_loss(lw, ll, rw, rl, beta, -0.01).loss == 0.0);
        assert(phase_align_cdpo_loss(lw, ll, rw, rl, 0.0, eps).loss == 0.0);
        printf("[PASS] cdpo_loss: loss=%.5f fd_w=%.2e fd_l=%.2e dpo0=EXACT z_star_grad=%.2e guards=3/3\n",
               o.loss, ew, el, opt.grad_logp_w);
    }
    return 0;
}
