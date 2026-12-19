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
    printf("ALL_ALIGN_TESTS=PASS\n");
    return 0;
}
