#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_robo_quant_simd.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static double rand_f64(uint64_t *state) {
    return (double)(xorshift64(state) & 0x001FFFFFFFFFFFFFULL) / (double)(1ULL << 53) * 2.0 - 1.0;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median5(double v[5]) {
    qsort(v, 5, sizeof(double), cmp_double);
    return v[2];
}

/* ============================================================================
 * Edge-Case Correctness Tests
 * ============================================================================ */

static int test_fk6_edges(void) {
    static const size_t sizes[] = { 0, 1, 3, 7, 15, 16, 17, 65 };
    const float a[6] = { 0.0f, -0.425f, -0.3922f, 0.0f, 0.0f, 0.0f };
    const float d[6] = { 0.1625f, 0.0f, 0.0f, 0.1333f, 0.0997f, 0.0996f };
    uint64_t rng = 0x123456789ABCDEF0ULL;
    double worst = 0.0;

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        size_t n = sizes[si];
        size_t alloc_n = (n == 0) ? 1 : n;
        float *sb[6], *cb[6];
        const float *s_ptrs[6], *c_ptrs[6];

        for (int j = 0; j < 6; ++j) {
            sb[j] = (float *)malloc(alloc_n * sizeof(float));
            cb[j] = (float *)malloc(alloc_n * sizeof(float));
            for (size_t i = 0; i < n; ++i) {
                double th = rand_f64(&rng) * 3.14159265358979323846;
                sb[j][i] = (float)sin(th);
                cb[j][i] = (float)cos(th);
            }
            s_ptrs[j] = sb[j];
            c_ptrs[j] = cb[j];
        }

        float *ex_ref = (float *)calloc(alloc_n, sizeof(float));
        float *ey_ref = (float *)calloc(alloc_n, sizeof(float));
        float *ez_ref = (float *)calloc(alloc_n, sizeof(float));
        float *zx_ref = (float *)calloc(alloc_n, sizeof(float));
        float *zy_ref = (float *)calloc(alloc_n, sizeof(float));
        float *zz_ref = (float *)calloc(alloc_n, sizeof(float));

        float *ex_opt = (float *)calloc(alloc_n, sizeof(float));
        float *ey_opt = (float *)calloc(alloc_n, sizeof(float));
        float *ez_opt = (float *)calloc(alloc_n, sizeof(float));
        float *zx_opt = (float *)calloc(alloc_n, sizeof(float));
        float *zy_opt = (float *)calloc(alloc_n, sizeof(float));
        float *zz_opt = (float *)calloc(alloc_n, sizeof(float));

        phase_robo_fk6_batch_scalar(s_ptrs, c_ptrs, a, d,
                                    ex_ref, ey_ref, ez_ref, zx_ref, zy_ref, zz_ref, n);
        phase_robo_fk6_batch_f32(s_ptrs, c_ptrs, a, d,
                                 ex_opt, ey_opt, ez_opt, zx_opt, zy_opt, zz_opt, n);

        double max_err = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double e0 = fabs((double)ex_ref[i] - (double)ex_opt[i]);
            double e1 = fabs((double)ey_ref[i] - (double)ey_opt[i]);
            double e2 = fabs((double)ez_ref[i] - (double)ez_opt[i]);
            double e3 = fabs((double)zx_ref[i] - (double)zx_opt[i]);
            double e4 = fabs((double)zy_ref[i] - (double)zy_opt[i]);
            double e5 = fabs((double)zz_ref[i] - (double)zz_opt[i]);
            double m = fmax(fmax(fmax(e0, e1), fmax(e2, e3)), fmax(e4, e5));
            if (m > max_err) max_err = m;
        }
        if (max_err > worst) worst = max_err;

        for (int j = 0; j < 6; ++j) {
            free(sb[j]);
            free(cb[j]);
        }
        free(ex_ref); free(ey_ref); free(ez_ref);
        free(zx_ref); free(zy_ref); free(zz_ref);
        free(ex_opt); free(ey_opt); free(ez_opt);
        free(zx_opt); free(zy_opt); free(zz_opt);

        if (max_err >= 1e-4) {
            fprintf(stderr, "FAIL FK6 edge N=%zu max_err=%.3e\n", n, max_err);
            return 1;
        }
    }
    printf("PASS FK6 edge tests (worst max_abs_err=%.3e)\n", worst);
    return 0;
}

static int test_quant_edges(void) {
    static const uint32_t qs[] = { 1, 2, 4, 8 };
    static const uint32_t tqs[] = { 0, 1, 2, 7 };
    uint64_t rng = 0xCAFEBABE11223344ULL;

    /* General unitary gate: R_y(theta) * Phase(phi) */
    double th = 0.73;
    double ph = 0.41;
    double ct = cos(th * 0.5), st = sin(th * 0.5);
    double cp = cos(ph), sp = sin(ph);
    double u00_r = ct,        u00_i = 0.0;
    double u01_r = -st * cp,  u01_i = -st * sp;
    double u10_r = st,        u10_i = 0.0;
    double u11_r = ct * cp,   u11_i = ct * sp;

    double worst = 0.0;
    for (size_t qi = 0; qi < sizeof(qs) / sizeof(qs[0]); ++qi) {
        uint32_t nq = qs[qi];
        size_t n = (size_t)1 << nq;
        double *re_init = (double *)malloc(n * sizeof(double));
        double *im_init = (double *)malloc(n * sizeof(double));
        double *re_ref = (double *)malloc(n * sizeof(double));
        double *im_ref = (double *)malloc(n * sizeof(double));
        double *re_opt = (double *)malloc(n * sizeof(double));
        double *im_opt = (double *)malloc(n * sizeof(double));

        for (size_t i = 0; i < n; ++i) {
            re_init[i] = rand_f64(&rng);
            im_init[i] = rand_f64(&rng);
        }

        for (size_t ti = 0; ti < sizeof(tqs) / sizeof(tqs[0]); ++ti) {
            uint32_t tq = tqs[ti];
            if (tq >= nq) continue;

            memcpy(re_ref, re_init, n * sizeof(double));
            memcpy(im_ref, im_init, n * sizeof(double));
            memcpy(re_opt, re_init, n * sizeof(double));
            memcpy(im_opt, im_init, n * sizeof(double));

            phase_quant_u2_scalar(re_ref, im_ref, nq, tq,
                                  u00_r, u00_i, u01_r, u01_i,
                                  u10_r, u10_i, u11_r, u11_i);
            phase_quant_u2_f64(re_opt, im_opt, nq, tq,
                               u00_r, u00_i, u01_r, u01_i,
                               u10_r, u10_i, u11_r, u11_i);

            double max_err = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double er = fabs(re_ref[i] - re_opt[i]);
                double ei = fabs(im_ref[i] - im_opt[i]);
                double m = fmax(er, ei);
                if (m > max_err) max_err = m;
            }
            if (max_err > worst) worst = max_err;
            if (max_err >= 1e-11) {
                fprintf(stderr, "FAIL Quantum edge Q=%u target_q=%u max_err=%.3e\n", nq, tq, max_err);
                free(re_init); free(im_init);
                free(re_ref); free(im_ref);
                free(re_opt); free(im_opt);
                return 1;
            }
        }
        free(re_init); free(im_init);
        free(re_ref); free(im_ref);
        free(re_opt); free(im_opt);
    }
    printf("PASS Quantum U2 edge tests (worst max_abs_err=%.3e)\n", worst);
    return 0;
}

static int test_stencil_edges(void) {
    static const size_t ws[] = { 5, 17, 65 };
    static const size_t hs[] = { 5, 9, 19 };
    const float alpha = 0.125f;
    uint64_t rng = 0x55AA55AA00FF00FFULL;
    double worst = 0.0;

    for (size_t si = 0; si < sizeof(ws) / sizeof(ws[0]); ++si) {
        size_t w = ws[si], h = hs[si];
        size_t n = w * h;
        float *u = (float *)malloc(n * sizeof(float));
        float *out_ref = (float *)malloc(n * sizeof(float));
        float *out_opt = (float *)malloc(n * sizeof(float));

        for (size_t i = 0; i < n; ++i) {
            u[i] = (float)rand_f64(&rng) * 10.0f;
        }
        memset(out_ref, 0, n * sizeof(float));
        memset(out_opt, 0, n * sizeof(float));

        phase_sci_stencil2d_scalar(u, out_ref, w, h, alpha);
        phase_sci_stencil2d_f32(u, out_opt, w, h, alpha);

        double max_err = 0.0;
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < w; ++x) {
                size_t idx = y * w + x;
                double e = fabs((double)out_ref[idx] - (double)out_opt[idx]);
                if (e > max_err) max_err = e;
                if (y == 0 || y == h - 1 || x == 0 || x == w - 1) {
                    if (out_opt[idx] != u[idx]) {
                        fprintf(stderr, "FAIL Stencil boundary (%zu,%zu) %zux%zu\n", x, y, w, h);
                        free(u); free(out_ref); free(out_opt);
                        return 1;
                    }
                }
            }
        }
        if (max_err > worst) worst = max_err;
        free(u); free(out_ref); free(out_opt);
        if (max_err >= 1e-4) {
            fprintf(stderr, "FAIL Stencil edge %zux%zu max_err=%.3e\n", w, h, max_err);
            return 1;
        }
    }
    printf("PASS Stencil2D edge tests (worst max_abs_err=%.3e)\n", worst);
    return 0;
}

/* ============================================================================
 * 5-Run Median Benchmarks
 * ============================================================================ */

static int bench_fk6(void) {
    const size_t n = 262144;
    const float a[6] = { 0.0f, -0.425f, -0.3922f, 0.0f, 0.0f, 0.0f };
    const float d[6] = { 0.1625f, 0.0f, 0.0f, 0.1333f, 0.0997f, 0.0996f };
    uint64_t rng = 0x1111222233334444ULL;

    float *sb[6], *cb[6];
    const float *s_ptrs[6], *c_ptrs[6];
    for (int j = 0; j < 6; ++j) {
        sb[j] = (float *)malloc(n * sizeof(float));
        cb[j] = (float *)malloc(n * sizeof(float));
        for (size_t i = 0; i < n; ++i) {
            double th = rand_f64(&rng) * 3.14159265358979323846;
            sb[j][i] = (float)sin(th);
            cb[j][i] = (float)cos(th);
        }
        s_ptrs[j] = sb[j];
        c_ptrs[j] = cb[j];
    }

    float *ex_ref = (float *)malloc(n * sizeof(float));
    float *ey_ref = (float *)malloc(n * sizeof(float));
    float *ez_ref = (float *)malloc(n * sizeof(float));
    float *zx_ref = (float *)malloc(n * sizeof(float));
    float *zy_ref = (float *)malloc(n * sizeof(float));
    float *zz_ref = (float *)malloc(n * sizeof(float));

    float *ex_opt = (float *)malloc(n * sizeof(float));
    float *ey_opt = (float *)malloc(n * sizeof(float));
    float *ez_opt = (float *)malloc(n * sizeof(float));
    float *zx_opt = (float *)malloc(n * sizeof(float));
    float *zy_opt = (float *)malloc(n * sizeof(float));
    float *zz_opt = (float *)malloc(n * sizeof(float));

    /* Warmup */
    phase_robo_fk6_batch_scalar(s_ptrs, c_ptrs, a, d, ex_ref, ey_ref, ez_ref, zx_ref, zy_ref, zz_ref, n);
    phase_robo_fk6_batch_f32(s_ptrs, c_ptrs, a, d, ex_opt, ey_opt, ez_opt, zx_opt, zy_opt, zz_opt, n);

    double t_scalar[5], t_opt[5];
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        phase_robo_fk6_batch_scalar(s_ptrs, c_ptrs, a, d, ex_ref, ey_ref, ez_ref, zx_ref, zy_ref, zz_ref, n);
        t_scalar[r] = now_ms() - t0;

        t0 = now_ms();
        phase_robo_fk6_batch_f32(s_ptrs, c_ptrs, a, d, ex_opt, ey_opt, ez_opt, zx_opt, zy_opt, zz_opt, n);
        t_opt[r] = now_ms() - t0;
    }

    double max_err = 0.0;
    double cksum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e0 = fabs((double)ex_ref[i] - (double)ex_opt[i]);
        double e1 = fabs((double)ey_ref[i] - (double)ey_opt[i]);
        double e2 = fabs((double)ez_ref[i] - (double)ez_opt[i]);
        double e3 = fabs((double)zx_ref[i] - (double)zx_opt[i]);
        double e4 = fabs((double)zy_ref[i] - (double)zy_opt[i]);
        double e5 = fabs((double)zz_ref[i] - (double)zz_opt[i]);
        double m = fmax(fmax(fmax(e0, e1), fmax(e2, e3)), fmax(e4, e5));
        if (m > max_err) max_err = m;
        cksum += (double)ex_opt[i] + (double)ey_opt[i] + (double)ez_opt[i]
               + (double)zx_opt[i] + (double)zy_opt[i] + (double)zz_opt[i];
    }

    double ms_scalar = median5(t_scalar);
    double ms_opt = median5(t_opt);
    double mposes_scalar = ((double)n / 1e6) / (ms_scalar / 1e3);
    double mposes_opt = ((double)n / 1e6) / (ms_opt / 1e3);
    double speedup = ms_scalar / ms_opt;

    printf("BENCH FK6 (N=%zu): scalar=%.3f ms (%.2f Mposes/s) | simd=%.3f ms (%.2f Mposes/s) | speedup=%.2fx | max_abs_err=%.3e | checksum=%.6f\n",
           n, ms_scalar, mposes_scalar, ms_opt, mposes_opt, speedup, max_err, cksum);

    for (int j = 0; j < 6; ++j) {
        free(sb[j]);
        free(cb[j]);
    }
    free(ex_ref); free(ey_ref); free(ez_ref);
    free(zx_ref); free(zy_ref); free(zz_ref);
    free(ex_opt); free(ey_opt); free(ez_opt);
    free(zx_opt); free(zy_opt); free(zz_opt);

    return (max_err < 1e-4) ? 0 : 1;
}

static int bench_quant(void) {
    const uint32_t nq = 20;
    const uint32_t tq = 4;
    const size_t n = (size_t)1 << nq; /* 1,048,576 */
    uint64_t rng = 0x9999888877776666ULL;

    /* General unitary matrix (Hadamard-phase) */
    const double s2 = 0.70710678118654752440;
    double u00_r = s2, u00_i = 0.0;
    double u01_r = s2, u01_i = 0.0;
    double u10_r = s2, u10_i = 0.0;
    double u11_r = -s2 * cos(0.35), u11_i = -s2 * sin(0.35);

    double *re_init = (double *)malloc(n * sizeof(double));
    double *im_init = (double *)malloc(n * sizeof(double));
    double *re_ref = (double *)malloc(n * sizeof(double));
    double *im_ref = (double *)malloc(n * sizeof(double));
    double *re_opt = (double *)malloc(n * sizeof(double));
    double *im_opt = (double *)malloc(n * sizeof(double));

    for (size_t i = 0; i < n; ++i) {
        re_init[i] = rand_f64(&rng) * 0.001;
        im_init[i] = rand_f64(&rng) * 0.001;
    }

    /* Warmup */
    memcpy(re_ref, re_init, n * sizeof(double));
    memcpy(im_ref, im_init, n * sizeof(double));
    memcpy(re_opt, re_init, n * sizeof(double));
    memcpy(im_opt, im_init, n * sizeof(double));
    phase_quant_u2_scalar(re_ref, im_ref, nq, tq, u00_r, u00_i, u01_r, u01_i, u10_r, u10_i, u11_r, u11_i);
    phase_quant_u2_f64(re_opt, im_opt, nq, tq, u00_r, u00_i, u01_r, u01_i, u10_r, u10_i, u11_r, u11_i);

    double t_scalar[5], t_opt[5];
    for (int r = 0; r < 5; ++r) {
        memcpy(re_ref, re_init, n * sizeof(double));
        memcpy(im_ref, im_init, n * sizeof(double));
        double t0 = now_ms();
        phase_quant_u2_scalar(re_ref, im_ref, nq, tq, u00_r, u00_i, u01_r, u01_i, u10_r, u10_i, u11_r, u11_i);
        t_scalar[r] = now_ms() - t0;

        memcpy(re_opt, re_init, n * sizeof(double));
        memcpy(im_opt, im_init, n * sizeof(double));
        t0 = now_ms();
        phase_quant_u2_f64(re_opt, im_opt, nq, tq, u00_r, u00_i, u01_r, u01_i, u10_r, u10_i, u11_r, u11_i);
        t_opt[r] = now_ms() - t0;
    }

    double max_err = 0.0;
    double cksum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double er = fabs(re_ref[i] - re_opt[i]);
        double ei = fabs(im_ref[i] - im_opt[i]);
        double m = fmax(er, ei);
        if (m > max_err) max_err = m;
        cksum += re_opt[i] + im_opt[i];
    }

    double ms_scalar = median5(t_scalar);
    double ms_opt = median5(t_opt);
    /* In-place read + write of split-complex f64 statevector: 2 * N * 16 bytes. */
    double bytes = (double)n * 32.0;
    double gbs_scalar = (bytes / 1e9) / (ms_scalar / 1e3);
    double gbs_opt = (bytes / 1e9) / (ms_opt / 1e3);
    double speedup = ms_scalar / ms_opt;

    printf("BENCH QUANTUM U2 (Q=%u, N=%zu, target_q=%u): scalar=%.3f ms (%.2f GB/s) | simd=%.3f ms (%.2f GB/s) | speedup=%.2fx | max_abs_err=%.3e | checksum=%.6f\n",
           nq, n, tq, ms_scalar, gbs_scalar, ms_opt, gbs_opt, speedup, max_err, cksum);

    free(re_init); free(im_init);
    free(re_ref); free(im_ref);
    free(re_opt); free(im_opt);

    return (max_err < 1e-11) ? 0 : 1;
}

static int bench_stencil(void) {
    const size_t w = 1024;
    const size_t h = 512;
    const size_t steps = 20;
    const float alpha = 0.125f;
    const size_t n = w * h;
    uint64_t rng = 0xABCDEF0123456789ULL;

    float *u_init = (float *)malloc(n * sizeof(float));
    float *a_ref = (float *)malloc(n * sizeof(float));
    float *b_ref = (float *)malloc(n * sizeof(float));
    float *a_opt = (float *)malloc(n * sizeof(float));
    float *b_opt = (float *)malloc(n * sizeof(float));

    for (size_t i = 0; i < n; ++i) {
        u_init[i] = (float)rand_f64(&rng) * 100.0f;
    }

    /* Warmup */
    memcpy(a_ref, u_init, n * sizeof(float));
    memcpy(a_opt, u_init, n * sizeof(float));
    phase_sci_stencil2d_scalar(a_ref, b_ref, w, h, alpha);
    phase_sci_stencil2d_f32(a_opt, b_opt, w, h, alpha);

    double t_scalar[5], t_opt[5];
    for (int r = 0; r < 5; ++r) {
        memcpy(a_ref, u_init, n * sizeof(float));
        float *src = a_ref, *dst = b_ref;
        double t0 = now_ms();
        for (size_t s = 0; s < steps; ++s) {
            phase_sci_stencil2d_scalar(src, dst, w, h, alpha);
            float *tmp = src; src = dst; dst = tmp;
        }
        t_scalar[r] = now_ms() - t0;

        memcpy(a_opt, u_init, n * sizeof(float));
        src = a_opt; dst = b_opt;
        t0 = now_ms();
        for (size_t s = 0; s < steps; ++s) {
            phase_sci_stencil2d_f32(src, dst, w, h, alpha);
            float *tmp = src; src = dst; dst = tmp;
        }
        t_opt[r] = now_ms() - t0;
    }

    /* Even steps (20) end in a_ref / a_opt. */
    double max_err = 0.0;
    double cksum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = fabs((double)a_ref[i] - (double)a_opt[i]);
        if (e > max_err) max_err = e;
        cksum += (double)a_opt[i];
    }

    double ms_scalar = median5(t_scalar);
    double ms_opt = median5(t_opt);
    double total_cells = (double)w * (double)h * (double)steps;
    double gcells_scalar = (total_cells / 1e9) / (ms_scalar / 1e3);
    double gcells_opt = (total_cells / 1e9) / (ms_opt / 1e3);
    double speedup = ms_scalar / ms_opt;

    printf("BENCH STENCIL2D (%zux%zu, %zu steps): scalar=%.3f ms (%.2f Gcells/s) | simd=%.3f ms (%.2f Gcells/s) | speedup=%.2fx | max_abs_err=%.3e | checksum=%.6f\n",
           w, h, steps, ms_scalar, gcells_scalar, ms_opt, gcells_opt, speedup, max_err, cksum);

    free(u_init);
    free(a_ref); free(b_ref);
    free(a_opt); free(b_opt);

    return (max_err < 1e-4) ? 0 : 1;
}

int main(void) {
    printf("Phase Language Wave 35 | ISA=%s | DefaultThreads=%zu\n",
           phase_robo_quant_isa_name(), phase_robo_quant_default_threads());

    if (test_fk6_edges() != 0) return 1;
    if (test_quant_edges() != 0) return 1;
    if (test_stencil_edges() != 0) return 1;

    if (bench_fk6() != 0) return 1;
    if (bench_quant() != 0) return 1;
    if (bench_stencil() != 0) return 1;

    printf("ALL TESTS PASSED\n");
    return 0;
}
