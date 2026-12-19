#include <assert.h>
#include "phase_gpu_kernel_simd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void fill_det(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)((int32_t)(s >> 8) - (1 << 23))) / (float)(1 << 23);
    }
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}


static void bench_absmean_quant_i8(void) {
    const size_t rows = 64u, cols = 65536u, n = rows * cols;
    float *x = (float *)malloc(n * sizeof(float));
    int8_t *qs = (int8_t *)malloc(n);
    int8_t *qv = (int8_t *)malloc(n);
    float *ss = (float *)malloc(rows * sizeof(float));
    float *sv = (float *)malloc(rows * sizeof(float));
    for (size_t i = 0u; i < n; ++i) {
        x[i] = (float)((int)(i % 251u) - 125) * 0.02f;
    }
    double t0 = now_ms();
    uint64_t cs = phase_gpu_absmean_quant_i8_scalar(x, qs, ss, rows, cols);
    double ts = now_ms() - t0;

    t0 = now_ms();
    uint64_t cv = phase_gpu_absmean_quant_i8_simd(x, qv, sv, rows, cols);
    double tv = now_ms() - t0;

    int max_diff = 0;
    for (size_t i = 0u; i < n; ++i) {
        int d = abs((int)qs[i] - (int)qv[i]);
        if (d > max_diff) max_diff = d;
    }
    t0 = now_ms();
    uint64_t cp = phase_gpu_absmean_quant_i8_par(x, qv, sv, rows, cols);
    double tp = now_ms() - t0;
    assert(cp == cv);

    double gbps = ((double)n * (sizeof(float) + 1.0)) / (tv * 1e6);
    double gbps_p = ((double)n * (sizeof(float) + 1.0)) / (tp * 1e6);
    printf("BENCH absmean_quant_i8 64x65536 scalar=%.3fms simd=%.3fms (%.2fx, %.1f GB/s) par=%.3fms (%.2fx, %.1f GB/s) max_i8_err=%d chk=%016llx\n",
           ts, tv, ts / tv, gbps, tp, ts / tp, gbps_p, max_diff, (unsigned long long)cp);
    (void)cs;
    assert(max_diff <= 1);
    free(x); free(qs); free(qv); free(ss); free(sv);
}

int main(void) {
    printf("phase_gpu_kernel_simd ISA=%s\n", phase_gpu_simd_isa_name());

    const size_t edges[] = { 0, 1, 3, 7, 15, 16, 17, 255, 1025 };
    for (size_t ei = 0; ei < sizeof(edges) / sizeof(edges[0]); ++ei) {
        size_t n = edges[ei];
        size_t alloc_n = n ? n : 1;
        float *x = (float *)malloc(alloc_n * sizeof(float));
        float *b = (float *)malloc(alloc_n * sizeof(float));
        float *y_ref = (float *)malloc(alloc_n * sizeof(float));
        float *y_simd = (float *)malloc(alloc_n * sizeof(float));
        fill_det(x, n, 123u + (uint32_t)ei);
        fill_det(b, n, 456u + (uint32_t)ei);

        double r_ref = phase_gpu_saxpy_relu_l2_scalar(x, b, y_ref, n, 1.25f, 0.01f);
        double r_simd = phase_gpu_saxpy_relu_l2_simd(x, b, y_simd, n, 1.25f, 0.01f);
        float err = max_abs_diff(y_ref, y_simd, n);
        if (err > 1e-6f || fabs(r_ref - r_simd) > 1e-3) {
            fprintf(stderr, "FAIL saxpy edge n=%zu err=%g l2_diff=%g\n", n, err, fabs(r_ref - r_simd));
            return 1;
        }
        free(x); free(b); free(y_ref); free(y_simd);
    }
    printf("PASS saxpy_relu_l2 edge_parity (9/9 sizes)\n");

    const size_t N = 16777216;
    float *x = (float *)malloc(N * sizeof(float));
    float *b = (float *)malloc(N * sizeof(float));
    float *y_ref = (float *)malloc(N * sizeof(float));
    float *y_simd = (float *)malloc(N * sizeof(float));
    float *y_par = (float *)malloc(N * sizeof(float));
    fill_det(x, N, 1337u);
    fill_det(b, N, 7331u);

    double l2_ref = phase_gpu_saxpy_relu_l2_scalar(x, b, y_ref, N, 1.25f, 0.01f);
    double l2_simd = phase_gpu_saxpy_relu_l2_simd(x, b, y_simd, N, 1.25f, 0.01f);
    double l2_par = phase_gpu_saxpy_relu_l2_par(x, b, y_par, N, 1.25f, 0.01f);
    uint64_t chk_ref = phase_gpu_checksum_f32(y_ref, N);
    uint64_t chk_simd = phase_gpu_checksum_f32(y_simd, N);
    uint64_t chk_par = phase_gpu_checksum_f32(y_par, N);
    if (chk_ref != chk_simd || chk_ref != chk_par) {
        fprintf(stderr, "FAIL saxpy chk mismatch\n");
        return 1;
    }

    const int iters = 7;
    double ts[7], tv[7], tp[7];
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ms();
        (void)phase_gpu_saxpy_relu_l2_scalar(x, b, y_ref, N, 1.25f, 0.01f);
        ts[it] = now_ms() - t0;
        t0 = now_ms();
        (void)phase_gpu_saxpy_relu_l2_simd(x, b, y_simd, N, 1.25f, 0.01f);
        tv[it] = now_ms() - t0;
        t0 = now_ms();
        (void)phase_gpu_saxpy_relu_l2_par(x, b, y_par, N, 1.25f, 0.01f);
        tp[it] = now_ms() - t0;
    }
    qsort(ts, iters, sizeof(double), cmp_double);
    qsort(tv, iters, sizeof(double), cmp_double);
    qsort(tp, iters, sizeof(double), cmp_double);
    printf("BENCH saxpy_relu_l2 N=%zu scalar=%.3fms simd=%.3fms (%.2fx) par=%.3fms (%.2fx) chk=%016llx l2_err=%.2e\n",
           N, ts[3], tv[3], ts[3] / tv[3], tp[3], ts[3] / tp[3],
           (unsigned long long)chk_par, fabs(l2_ref - l2_par) + fabs(l2_ref - l2_simd));
    free(x); free(b); free(y_ref); free(y_simd); free(y_par);

    const size_t rows = 64, cols = 65536, MN = rows * cols;
    float *rx = (float *)malloc(MN * sizeof(float));
    float *rw = (float *)malloc(cols * sizeof(float));
    float *ry0 = (float *)malloc(MN * sizeof(float));
    float *ry1 = (float *)malloc(MN * sizeof(float));
    float *ry2 = (float *)malloc(MN * sizeof(float));
    fill_det(rx, MN, 42u);
    fill_det(rw, cols, 99u);
    double s0 = phase_gpu_rmsnorm_hsilu_scalar(rx, rw, ry0, rows, cols, 1e-6f);
    double s1 = phase_gpu_rmsnorm_hsilu_simd(rx, rw, ry1, rows, cols, 1e-6f);
    double s2 = phase_gpu_rmsnorm_hsilu_par(rx, rw, ry2, rows, cols, 1e-6f);
    uint64_t rchk0 = phase_gpu_checksum_f32(ry0, MN);
    uint64_t rchk1 = phase_gpu_checksum_f32(ry1, MN);
    uint64_t rchk2 = phase_gpu_checksum_f32(ry2, MN);
    if (rchk0 != rchk1 || rchk0 != rchk2) {
        fprintf(stderr, "FAIL rmsnorm chk mismatch\n");
        return 1;
    }
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ms();
        (void)phase_gpu_rmsnorm_hsilu_scalar(rx, rw, ry0, rows, cols, 1e-6f);
        ts[it] = now_ms() - t0;
        t0 = now_ms();
        (void)phase_gpu_rmsnorm_hsilu_simd(rx, rw, ry1, rows, cols, 1e-6f);
        tv[it] = now_ms() - t0;
        t0 = now_ms();
        (void)phase_gpu_rmsnorm_hsilu_par(rx, rw, ry2, rows, cols, 1e-6f);
        tp[it] = now_ms() - t0;
    }
    qsort(ts, iters, sizeof(double), cmp_double);
    qsort(tv, iters, sizeof(double), cmp_double);
    qsort(tp, iters, sizeof(double), cmp_double);
    printf("BENCH rmsnorm_hsilu %zux%zu scalar=%.3fms simd=%.3fms (%.2fx) par=%.3fms (%.2fx) chk=%016llx sum_err=%.2e\n",
           rows, cols, ts[3], tv[3], ts[3] / tv[3], tp[3], ts[3] / tp[3],
           (unsigned long long)rchk2, fabs(s0 - s1) + fabs(s0 - s2));
    free(rx); free(rw); free(ry0); free(ry1); free(ry2);

    const size_t H = 1024, W = 1024, HW = H * W;
    float *ga = (float *)malloc(HW * sizeof(float));
    float *gb = (float *)malloc(HW * sizeof(float));
    float *gc = (float *)malloc(HW * sizeof(float));
    fill_det(ga, HW, 2026u);
    phase_gpu_stencil2d_5pt_scalar(ga, gb, H, W);
    phase_gpu_stencil2d_5pt_par(ga, gc, H, W);
    uint64_t schk0 = phase_gpu_checksum_f32(gb, HW);
    uint64_t schk1 = phase_gpu_checksum_f32(gc, HW);
    if (schk0 != schk1) {
        fprintf(stderr, "FAIL stencil chk mismatch\n");
        return 1;
    }
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ms();
        phase_gpu_stencil2d_5pt_scalar(ga, gb, H, W);
        ts[it] = now_ms() - t0;
        t0 = now_ms();
        phase_gpu_stencil2d_5pt_simd(ga, gc, H, W);
        tv[it] = now_ms() - t0;
        t0 = now_ms();
        phase_gpu_stencil2d_5pt_par(ga, gc, H, W);
        tp[it] = now_ms() - t0;
    }
    qsort(ts, iters, sizeof(double), cmp_double);
    qsort(tv, iters, sizeof(double), cmp_double);
    qsort(tp, iters, sizeof(double), cmp_double);
    printf("BENCH stencil2d_5pt %zux%zu scalar=%.3fms simd=%.3fms (%.2fx) par=%.3fms (%.2fx) chk=%016llx\n",
           H, W, ts[3], tv[3], ts[3] / tv[3], tp[3], ts[3] / tp[3], (unsigned long long)schk1);
    free(ga); free(gb); free(gc);

    bench_absmean_quant_i8();
    {
        /* Fused ReLU^2 forward+backward parity & bandwidth benchmark */
        size_t nr = 16777216u;
        float *rx  = (float *)malloc(nr * sizeof(float));
        float *rdy = (float *)malloc(nr * sizeof(float));
        float *ry0 = (float *)malloc(nr * sizeof(float));
        float *rd0 = (float *)malloc(nr * sizeof(float));
        float *ry1 = (float *)malloc(nr * sizeof(float));
        float *rd1 = (float *)malloc(nr * sizeof(float));
        assert(rx && rdy && ry0 && rd0 && ry1 && rd1);
        for (size_t i = 0; i < nr; ++i) {
            rx[i] = ((float)((int)(i % 2001u) - 1000)) * 0.002f;
            rdy[i] = ((float)((int)(i % 503u) - 251)) * 0.01f;
        }
        double t0 = now_ms();
        (void)phase_gpu_relu2_fwd_bwd_scalar(rx, rdy, ry0, rd0, nr);
        double ms_sc = now_ms() - t0;

        t0 = now_ms();
        (void)phase_gpu_relu2_fwd_bwd_simd(rx, rdy, ry1, rd1, nr);
        double ms_si = now_ms() - t0;

        float max_ey = 0.0f, max_ed = 0.0f;
        for (size_t i = 0; i < nr; i += 64u) {
            float ey = fabsf(ry0[i] - ry1[i]);
            float ed = fabsf(rd0[i] - rd1[i]);
            if (ey > max_ey) max_ey = ey;
            if (ed > max_ed) max_ed = ed;
        }
        assert(max_ey < 1e-6f && max_ed < 1e-6f);

        t0 = now_ms();
        (void)phase_gpu_relu2_fwd_bwd_par(rx, rdy, ry1, rd1, nr);
        double ms_pa = now_ms() - t0;

        uint64_t ch_y = phase_gpu_checksum_f32(ry1, nr);
        double bytes = (double)nr * 4.0 * 4.0; /* read x,dy + write y,dx */
        double gbs_pa = bytes / (ms_pa * 1e6);
        printf("BENCH relu2_fwd_bwd N=%zu scalar=%.3fms simd=%.3fms (%.2fx) par=%.3fms (%.2fx, %.1f GB/s) max_err=(%.2e,%.2e) chk=%016llx\n",
               nr, ms_sc, ms_si, ms_sc / ms_si, ms_pa, ms_sc / ms_pa, gbs_pa,
               max_ey, max_ed, (unsigned long long)ch_y);
        free(rx); free(rdy); free(ry0); free(rd0); free(ry1); free(rd1);
    }
    {
        /* Fused Hard-SwiGLU (zero-exp, ARM64-NEON + 8-thread par) parity + 201 MB roofline bench */
        const size_t n = 16777216u;
        float *gate = (float *)malloc(n * sizeof(float));
        float *up   = (float *)malloc(n * sizeof(float));
        float *y_sc = (float *)malloc(n * sizeof(float));
        float *y_si = (float *)malloc(n * sizeof(float));
        float *y_pa = (float *)malloc(n * sizeof(float));
        assert(gate && up && y_sc && y_si && y_pa);
        for (size_t i = 0; i < n; ++i) {
            gate[i] = (float)((int)(i % 1021u) - 510) * 0.015f;
            up[i]   = (float)((int)(i % 997u) - 498) * 0.01f;
        }
        double t0, t1;
        t0 = now_ms();
        (void)phase_gpu_hswiglu_scalar(gate, up, y_sc, n);
        t1 = now_ms();
        double ms_sc = t1 - t0;

        t0 = now_ms();
        (void)phase_gpu_hswiglu_simd(gate, up, y_si, n);
        t1 = now_ms();
        double ms_si = t1 - t0;

        t0 = now_ms();
        (void)phase_gpu_hswiglu_par(gate, up, y_pa, n);
        t1 = now_ms();
        double ms_pa = t1 - t0;

        float max_e = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float e1 = fabsf(y_sc[i] - y_si[i]);
            float e2 = fabsf(y_sc[i] - y_pa[i]);
            if (e1 > max_e) max_e = e1;
            if (e2 > max_e) max_e = e2;
        }
        assert(max_e == 0.0f);
        uint64_t chk_sc = phase_gpu_checksum_f32(y_sc, n);
        uint64_t chk_pa = phase_gpu_checksum_f32(y_pa, n);
        assert(chk_sc == chk_pa);
        double gbps_pa = (3.0 * (double)n * 4.0) / (ms_pa * 1e6);
        printf("BENCH hswiglu N=%zu scalar=%.3fms simd=%.3fms (%.2fx) par=%.3fms (%.2fx, %.1f GB/s) max_err=%.2e chk=%016llx\n",
               n, ms_sc, ms_si, ms_sc / ms_si, ms_pa, ms_sc / ms_pa, gbps_pa, (double)max_e, (unsigned long long)chk_pa);
        free(gate); free(up); free(y_sc); free(y_si); free(y_pa);
    }
    {
        /* Fused Hard-SwiGLU fwd+bwd parity & bandwidth bench (N=16M floats, 6 arrays = 24 B/elem) */
        const size_t N = 16777216u;
        float *g  = (float *)malloc(N * sizeof(float));
        float *u  = (float *)malloc(N * sizeof(float));
        float *dy = (float *)malloc(N * sizeof(float));
        float *y0 = (float *)malloc(N * sizeof(float));
        float *dg0 = (float *)malloc(N * sizeof(float));
        float *du0 = (float *)malloc(N * sizeof(float));
        float *y1 = (float *)malloc(N * sizeof(float));
        float *dg1 = (float *)malloc(N * sizeof(float));
        float *du1 = (float *)malloc(N * sizeof(float));
        for (size_t i = 0u; i < N; ++i) {
            g[i]  = -4.0f + 8.0f * (float)(i & 1023u) / 1023.0f;
            u[i]  = -1.0f + 2.0f * (float)((i * 7u) & 255u) / 255.0f;
            dy[i] = 0.5f + (float)((i * 13u) & 63u) / 63.0f;
        }
        /* Pre-fault all output buffers equally so timings measure compute/BW, not page faults */
        phase_gpu_hswiglu_fwd_bwd_scalar(g, u, dy, y0, dg0, du0, N);
        phase_gpu_hswiglu_fwd_bwd_simd(g, u, dy, y1, dg1, du1, N);
        double t0 = now_ms();
        phase_gpu_hswiglu_fwd_bwd_scalar(g, u, dy, y0, dg0, du0, N);
        double ms_sc = now_ms() - t0;
        t0 = now_ms();
        phase_gpu_hswiglu_fwd_bwd_simd(g, u, dy, y1, dg1, du1, N);
        double ms_sd = now_ms() - t0;
        double ey = 0.0, edg = 0.0, edu = 0.0;
        for (size_t i = 0u; i < N; ++i) {
            double a = fabs((double)(y1[i] - y0[i]));
            double b = fabs((double)(dg1[i] - dg0[i]));
            double c = fabs((double)(du1[i] - du0[i]));
            if (a > ey) ey = a;
            if (b > edg) edg = b;
            if (c > edu) edu = c;
        }
        t0 = now_ms();
        phase_gpu_hswiglu_fwd_bwd_par(g, u, dy, y1, dg1, du1, N);
        double ms_pr = now_ms() - t0;
        uint64_t chk = 14695981039346656037ULL; { const uint8_t *bp = (const uint8_t *)y1; for (size_t i = 0u; i < N * sizeof(float); ++i) { chk ^= (uint64_t)bp[i]; chk *= 1099511628211ULL; } }
        double gb_par = (6.0 * (double)N * 4.0) / (ms_pr * 1e6);
        assert(ey < 1e-5 && edg < 1e-5 && edu < 1e-5);
        printf("BENCH hswiglu_fwd_bwd N=%zu scalar=%.3fms simd=%.3fms (%.2fx) par=%.3fms (%.2fx, %.1f GB/s) max_err=(%.2e,%.2e,%.2e) chk=%016llx\n",
               N, ms_sc, ms_sd, ms_sc / ms_sd, ms_pr, ms_sc / ms_pr, gb_par, ey, edg, edu, (unsigned long long)chk);
        free(g); free(u); free(dy); free(y0); free(dg0); free(du0); free(y1); free(dg1); free(du1);
    }
    printf("ALL_TESTS=PASS\n");
    {
        const size_t ln = 4000000u;
        const float alpha = 0.01f;
        float *lx = (float *)malloc(ln * sizeof(float));
        float *ys = (float *)malloc(ln * sizeof(float));
        float *yv = (float *)malloc(ln * sizeof(float));
        assert(lx && ys && yv);
        for (size_t i = 0u; i < ln; ++i) {
            int32_t m = (int32_t)(i % 201u) - 100;
            lx[i] = (float)m * 0.01f;
        }
        assert(phase_gpu_leaky_relu_l2_scalar(NULL, ys, alpha, ln) == 0.0);
        assert(phase_gpu_leaky_relu_l2_simd(lx, NULL, alpha, ln) == 0.0);
        assert(phase_gpu_leaky_relu_l2_simd(lx, yv, alpha, 0u) == 0.0);
        double t0 = now_ms();
        double l2_s = phase_gpu_leaky_relu_l2_scalar(lx, ys, alpha, ln);
        double t1 = now_ms();
        double l2_v = phase_gpu_leaky_relu_l2_simd(lx, yv, alpha, ln);
        double t2 = now_ms();
        uint64_t cs = phase_gpu_checksum_f32(ys, ln);
        uint64_t cv = phase_gpu_checksum_f32(yv, ln);
        double rel = fabs(l2_s - l2_v) / (fabs(l2_s) + 1e-12);
        assert(cs == cv && rel < 1e-5);
        double gb = (double)(ln * 2u * sizeof(float)) / 1e9;
        printf("[PASS] leaky_relu_l2 (4M f32, %s): l2=%.4f rel=%.2e cksum=0x%016llx scalar=%.2fms simd=%.2fms (%.1f GB/s)\n",
               phase_gpu_simd_isa_name(), l2_v, rel, (unsigned long long)cv,
               t1 - t0, t2 - t1, gb / ((t2 - t1) / 1e3 + 1e-9));
        free(lx); free(ys); free(yv);
    }
    return 0;
}
