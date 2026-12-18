#define _POSIX_C_SOURCE 200809L
#include "phase_bitnet.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t splitmix64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_x_deterministic(float *x, size_t n, uint64_t seed) {
    uint64_t rng = seed ^ 0xA11CE5EED1234567ULL;
    for (size_t i = 0; i < n; i++) {
        uint64_t r = splitmix64(&rng);
        /* Uniform in [-2.0, 2.0] */
        double u = (double)(r >> 11) * (1.0 / 9007199254740992.0);
        x[i] = (float)(u * 4.0 - 2.0);
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}

static double median5(double vals[5]) {
    double tmp[5];
    memcpy(tmp, vals, sizeof(tmp));
    qsort(tmp, 5, sizeof(double), cmp_double);
    return tmp[2];
}

static uint64_t fnv1a_f32(const float *arr, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        uint32_t bits = 0;
        float v = arr[i];
        if (v == 0.0f) v = 0.0f; /* normalize -0.0f to +0.0f */
        memcpy(&bits, &v, sizeof(bits));
        h ^= (uint64_t)(bits & 0xFFu);
        h *= 1099511628211ULL;
        h ^= (uint64_t)((bits >> 8) & 0xFFu);
        h *= 1099511628211ULL;
        h ^= (uint64_t)((bits >> 16) & 0xFFu);
        h *= 1099511628211ULL;
        h ^= (uint64_t)((bits >> 24) & 0xFFu);
        h *= 1099511628211ULL;
    }
    return h;
}

static double max_abs_err_f32(const float *a, const float *b, size_t n) {
    double mx = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (isnan(a[i]) || isnan(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int check_gemv_case(
    const char *label,
    const phase_bitnet_t2_t *w,
    const float *x,
    float w_scale
) {
    size_t M = phase_bitnet_cpu_t2_rows(w);
    float *y_ref = (float *)calloc(M ? M : 1u, sizeof(float));
    float *y_opt = (float *)calloc(M ? M : 1u, sizeof(float));
    if (!y_ref || !y_opt) {
        free(y_ref);
        free(y_opt);
        return 0;
    }

    phase_bitnet_cpu_ref_gemv_t2(w, x, y_ref, w_scale);
    phase_bitnet_cpu_gemv_t2(w, x, y_opt, w_scale);

    double err = max_abs_err_f32(y_ref, y_opt, M);
    uint64_t c_ref = fnv1a_f32(y_ref, M);
    uint64_t c_opt = fnv1a_f32(y_opt, M);
    int ok = (err < 1e-4) && (c_ref == c_opt);
    printf("[TEST] %-28s M=%-4zu K=%-4zu max_abs_err=%.3e checksum=%016llx %s\n",
           label, M, phase_bitnet_cpu_t2_cols(w), err,
           (unsigned long long)c_opt, ok ? "PASS" : "FAIL");
    if (!ok) {
        printf("       ref_checksum=%016llx opt_checksum=%016llx\n",
               (unsigned long long)c_ref, (unsigned long long)c_opt);
    }
    free(y_ref);
    free(y_opt);
    return ok;
}

static int run_correctness_tests(void) {
    int all_ok = 1;

    /* 1. Edge-case random ternary shapes */
    const size_t shapes[][2] = {
        {1, 1},
        {3, 7},
        {5, 15},
        {16, 32},
        {17, 31},
        {33, 65},
        {64, 127},
        {129, 257},
        {513, 1029}
    };
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        size_t M = shapes[i][0];
        size_t K = shapes[i][1];
        phase_bitnet_t2_t *w = phase_bitnet_cpu_t2_new_seeded(M, K, 1000u + i);
        float *x = (float *)malloc(K * sizeof(float));
        fill_x_deterministic(x, K, 2000u + i);
        char name[64];
        snprintf(name, sizeof(name), "random_ternary_%zux%zu", M, K);
        if (!check_gemv_case(name, w, x, 0.375f)) all_ok = 0;
        free(x);
        phase_bitnet_cpu_t2_free(w);
    }

    /* 2. Special weight patterns: all 0, all +1, all -1, alternating */
    {
        size_t M = 77, K = 131;
        int8_t *trits = (int8_t *)malloc(M * K);
        float *x = (float *)malloc(K * sizeof(float));
        fill_x_deterministic(x, K, 9999u);

        memset(trits, 0, M * K);
        phase_bitnet_t2_t *w0 = phase_bitnet_cpu_t2_pack_i8(trits, M, K);
        if (!check_gemv_case("all_zero_weights", w0, x, 1.0f)) all_ok = 0;
        phase_bitnet_cpu_t2_free(w0);

        memset(trits, 1, M * K);
        phase_bitnet_t2_t *wp = phase_bitnet_cpu_t2_pack_i8(trits, M, K);
        if (!check_gemv_case("all_pos1_weights", wp, x, 0.5f)) all_ok = 0;
        phase_bitnet_cpu_t2_free(wp);

        memset(trits, -1, M * K);
        phase_bitnet_t2_t *wn = phase_bitnet_cpu_t2_pack_i8(trits, M, K);
        if (!check_gemv_case("all_neg1_weights", wn, x, 0.5f)) all_ok = 0;
        phase_bitnet_cpu_t2_free(wn);

        for (size_t i = 0; i < M * K; i++) {
            trits[i] = (int8_t)((i % 3u) - 1);
        }
        phase_bitnet_t2_t *wa = phase_bitnet_cpu_t2_pack_i8(trits, M, K);
        if (!check_gemv_case("alternating_ternary", wa, x, 0.25f)) all_ok = 0;

        /* 3. Non-finite activation handling */
        x[0] = NAN;
        x[K / 2] = INFINITY;
        x[K - 1] = -INFINITY;
        if (!check_gemv_case("nonfinite_activations", wa, x, 0.25f)) all_ok = 0;

        phase_bitnet_cpu_t2_free(wa);
        free(trits);
        free(x);
    }

    /* 4. Batched GEMM correctness */
    {
        size_t M = 129, K = 257;
        const size_t batches[] = {1, 3, 8, 13};
        phase_bitnet_t2_t *w = phase_bitnet_cpu_t2_new_seeded(M, K, 4242u);
        for (size_t bi = 0; bi < sizeof(batches) / sizeof(batches[0]); bi++) {
            size_t B = batches[bi];
            float *xb = (float *)malloc(B * K * sizeof(float));
            float *yb_ref = (float *)calloc(B * M, sizeof(float));
            float *yb_opt = (float *)calloc(B * M, sizeof(float));
            fill_x_deterministic(xb, B * K, 5000u + bi);

            for (size_t b = 0; b < B; b++) {
                phase_bitnet_cpu_ref_gemv_t2(w, xb + b * K, yb_ref + b * M, 0.75f);
            }
            int32_t rc = phase_bitnet_cpu_gemm_t2(w, xb, B * K, yb_opt, B * M, B, 0.75f);
            double err = max_abs_err_f32(yb_ref, yb_opt, B * M);
            uint64_t c_ref = fnv1a_f32(yb_ref, B * M);
            uint64_t c_opt = fnv1a_f32(yb_opt, B * M);
            int ok = (rc == 0) && (err < 1e-4) && (c_ref == c_opt);
            printf("[TEST] gemm_t2_batch=%-14zu M=%-4zu K=%-4zu max_abs_err=%.3e checksum=%016llx %s\n",
                   B, M, K, err, (unsigned long long)c_opt, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = 0;
            free(xb);
            free(yb_ref);
            free(yb_opt);
        }
        phase_bitnet_cpu_t2_free(w);
    }

    /* 5. MatMul [K x N] -> [M x N] correctness */
    {
        size_t M = 65, K = 131, N = 9;
        phase_bitnet_t2_t *w = phase_bitnet_cpu_t2_new_seeded(M, K, 7777u);
        float *X = (float *)malloc(K * N * sizeof(float));
        float *Y_ref = (float *)calloc(M * N, sizeof(float));
        float *Y_opt = (float *)calloc(M * N, sizeof(float));
        float *col_x = (float *)malloc(K * sizeof(float));
        float *col_y = (float *)malloc(M * sizeof(float));
        fill_x_deterministic(X, K * N, 8888u);

        for (size_t n = 0; n < N; n++) {
            for (size_t k = 0; k < K; k++) col_x[k] = X[k * N + n];
            phase_bitnet_cpu_ref_gemv_t2(w, col_x, col_y, 0.5f);
            for (size_t m = 0; m < M; m++) Y_ref[m * N + n] = col_y[m];
        }
        phase_bitnet_cpu_matmul_t2(w, X, Y_opt, N, 0.5f);
        double err = max_abs_err_f32(Y_ref, Y_opt, M * N);
        uint64_t c_ref = fnv1a_f32(Y_ref, M * N);
        uint64_t c_opt = fnv1a_f32(Y_opt, M * N);
        int ok = (err < 1e-4) && (c_ref == c_opt);
        printf("[TEST] matmul_t2_N=%-16zu M=%-4zu K=%-4zu max_abs_err=%.3e checksum=%016llx %s\n",
               N, M, K, err, (unsigned long long)c_opt, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = 0;

        free(X);
        free(Y_ref);
        free(Y_opt);
        free(col_x);
        free(col_y);
        phase_bitnet_cpu_t2_free(w);
    }

    int64_t live_a = phase_bitnet_cpu_live_allocs();
    int64_t live_b = phase_bitnet_cpu_live_bytes();
    printf("[TEST] leak_check                   live_allocs=%lld live_bytes=%lld %s\n",
           (long long)live_a, (long long)live_b,
           (live_a == 0 && live_b == 0) ? "PASS" : "FAIL");
    if (live_a != 0 || live_b != 0) all_ok = 0;

    return all_ok;
}

static void bench_gemv_shape(size_t M, size_t K, uint64_t seed) {
    phase_bitnet_t2_t *w = phase_bitnet_cpu_t2_new_seeded(M, K, seed);
    float *x = (float *)malloc(K * sizeof(float));
    float *y_ref = (float *)calloc(M, sizeof(float));
    float *y_opt = (float *)calloc(M, sizeof(float));
    fill_x_deterministic(x, K, seed + 17u);

    /* Warmup + accuracy verification */
    phase_bitnet_cpu_ref_gemv_t2(w, x, y_ref, 0.25f);
    phase_bitnet_cpu_gemv_t2(w, x, y_opt, 0.25f);
    double err = max_abs_err_f32(y_ref, y_opt, M);
    uint64_t c_ref = fnv1a_f32(y_ref, M);
    uint64_t c_opt = fnv1a_f32(y_opt, M);

    /* Determine inner iterations so each run takes enough time for accurate timing */
    int ref_iters = (M * K <= 4194304u) ? 5 : 2;
    int opt_iters = (M * K <= 4194304u) ? 40 : 10;

    double ref_runs[5];
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        for (int it = 0; it < ref_iters; it++) {
            phase_bitnet_cpu_ref_gemv_t2(w, x, y_ref, 0.25f);
        }
        ref_runs[r] = (now_ms() - t0) / (double)ref_iters;
    }

    /* Extra warmup for SIMD path */
    for (int it = 0; it < 3; it++) {
        phase_bitnet_cpu_gemv_t2(w, x, y_opt, 0.25f);
    }

    double opt_runs[5];
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        for (int it = 0; it < opt_iters; it++) {
            phase_bitnet_cpu_gemv_t2(w, x, y_opt, 0.25f);
        }
        opt_runs[r] = (now_ms() - t0) / (double)opt_iters;
    }

    double ref_med = median5(ref_runs);
    double opt_med = median5(opt_runs);
    double ops = 2.0 * (double)M * (double)K; /* effective 2*M*K ops (MAC = mul + add) */
    double ref_gops = ops / (ref_med * 1e6);
    double opt_gops = ops / (opt_med * 1e6);
    double speedup = ref_med / opt_med;

    printf("[BENCH GEMV] %4zux%-4zu | ref=%.4f ms (%.2f GOPS) | opt=%.4f ms (%.2f GOPS) | speedup=%.2fx | max_abs_err=%.3e | cksum=%016llx (ref=%016llx)\n",
           M, K, ref_med, ref_gops, opt_med, opt_gops, speedup, err,
           (unsigned long long)c_opt, (unsigned long long)c_ref);

    free(x);
    free(y_ref);
    free(y_opt);
    phase_bitnet_cpu_t2_free(w);
}

static void bench_gemm_shape(size_t M, size_t K, size_t B, uint64_t seed) {
    phase_bitnet_t2_t *w = phase_bitnet_cpu_t2_new_seeded(M, K, seed);
    float *xb = (float *)malloc(B * K * sizeof(float));
    float *yb_ref = (float *)calloc(B * M, sizeof(float));
    float *yb_opt = (float *)calloc(B * M, sizeof(float));
    fill_x_deterministic(xb, B * K, seed + 31u);

    for (size_t b = 0; b < B; b++) {
        phase_bitnet_cpu_ref_gemv_t2(w, xb + b * K, yb_ref + b * M, 0.25f);
    }
    phase_bitnet_cpu_gemm_t2(w, xb, B * K, yb_opt, B * M, B, 0.25f);
    double err = max_abs_err_f32(yb_ref, yb_opt, B * M);
    uint64_t c_ref = fnv1a_f32(yb_ref, B * M);
    uint64_t c_opt = fnv1a_f32(yb_opt, B * M);

    int ref_iters = 2;
    int opt_iters = 8;

    double ref_runs[5];
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        for (int it = 0; it < ref_iters; it++) {
            for (size_t b = 0; b < B; b++) {
                phase_bitnet_cpu_ref_gemv_t2(w, xb + b * K, yb_ref + b * M, 0.25f);
            }
        }
        ref_runs[r] = (now_ms() - t0) / (double)ref_iters;
    }

    double opt_runs[5];
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        for (int it = 0; it < opt_iters; it++) {
            phase_bitnet_cpu_gemm_t2(w, xb, B * K, yb_opt, B * M, B, 0.25f);
        }
        opt_runs[r] = (now_ms() - t0) / (double)opt_iters;
    }

    double ref_med = median5(ref_runs);
    double opt_med = median5(opt_runs);
    double ops = 2.0 * (double)M * (double)K * (double)B;
    double ref_gops = ops / (ref_med * 1e6);
    double opt_gops = ops / (opt_med * 1e6);
    double speedup = ref_med / opt_med;

    printf("[BENCH GEMM] %4zux%-4zu B=%-2zu | ref=%.4f ms (%.2f GOPS) | opt=%.4f ms (%.2f GOPS) | speedup=%.2fx | max_abs_err=%.3e | cksum=%016llx (ref=%016llx)\n",
           M, K, B, ref_med, ref_gops, opt_med, opt_gops, speedup, err,
           (unsigned long long)c_opt, (unsigned long long)c_ref);

    free(xb);
    free(yb_ref);
    free(yb_opt);
    phase_bitnet_cpu_t2_free(w);
}

int main(void) {
    printf("=== Phase BitNet 1.58-bit CPU SIMD Verification & Benchmark ===\n");
#if defined(__AVX512F__) && defined(__AVX512BW__)
    printf("ISA: x86_64 AVX-512F + AVX-512BW\n");
#elif defined(__AVX512F__)
    printf("ISA: x86_64 AVX-512F\n");
#elif defined(__AVX2__)
    printf("ISA: x86_64 AVX2\n");
#elif defined(__ARM_NEON)
    printf("ISA: ARM64 NEON\n");
#else
    printf("ISA: Portable Scalar\n");
#endif

    if (!run_correctness_tests()) {
        fprintf(stderr, "ERROR: Correctness tests FAILED!\n");
        return 1;
    }

    printf("\n--- 5-Run Median Benchmarks (GOPS = 2*M*K*B / sec) ---\n");
    bench_gemv_shape(2048, 2048, 101u);
    bench_gemv_shape(4096, 1024, 202u);
    bench_gemv_shape(4096, 4096, 303u);
    bench_gemm_shape(2048, 2048, 8, 404u);
    bench_gemm_shape(4096, 1024, 8, 505u);

    if (phase_bitnet_cpu_live_allocs() != 0 || phase_bitnet_cpu_live_bytes() != 0) {
        fprintf(stderr, "ERROR: Memory leak detected after benchmarks!\n");
        return 1;
    }
    printf("ALL TESTS PASSED (zero leaks).\n");
    return 0;
}
