#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_ai_attn_simd.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static float next_f32(float scale) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    uint32_t v = (uint32_t)((x * 0x2545f4914f6cdd1dULL) >> 40);
    float u = (float)v / (float)(1u << 24);
    return (u * 2.0f - 1.0f) * scale;
}

static void fill_rand(float *buf, size_t n, float scale) {
    for (size_t i = 0u; i < n; i++) {
        buf[i] = next_f32(scale);
    }
}

static float *alloc_f32_aligned(size_t n) {
    size_t bytes = n * sizeof(float);
    size_t rem = bytes % 64u;
    if (rem != 0u) {
        bytes += (64u - rem);
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64u, bytes) != 0 || ptr == NULL) {
        fprintf(stderr, "Allocation failed for %zu bytes\n", bytes);
        exit(1);
    }
    return (float *)ptr;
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

static double median_5(double t[5]) {
    double tmp[5];
    memcpy(tmp, t, sizeof(tmp));
    qsort(tmp, 5u, sizeof(double), cmp_double);
    return tmp[2];
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d) || d > mx) {
            mx = d;
        }
    }
    return mx;
}

static double checksum_f64(const float *a, size_t n) {
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) {
        s += (double)a[i];
    }
    return s;
}

static int test_edge_cases(void) {
    const size_t dims[] = {1u, 7u, 16u, 33u, 64u, 128u};
    const size_t n_dims = sizeof(dims) / sizeof(dims[0]);
    const size_t seqs[] = {1u, 7u, 17u, 64u};
    const size_t n_seqs = sizeof(seqs) / sizeof(seqs[0]);
    const float tol = 1e-4f;
    int fails = 0;

    printf("=== Correctness Edge Tests (tol = %.1e) ===\n", (double)tol);

    /* RMSNorm edge cases */
    for (size_t di = 0u; di < n_dims; di++) {
        size_t d = dims[di];
        size_t b = 19u;
        size_t n = b * d;
        float *x = alloc_f32_aligned(n);
        float *w = alloc_f32_aligned(d);
        float *o_ref = alloc_f32_aligned(n);
        float *o_opt = alloc_f32_aligned(n);
        fill_rand(x, n, 2.0f);
        fill_rand(w, d, 1.5f);

        phase_ai_rmsnorm_scalar(x, w, o_ref, b, d, 1e-5f);
        phase_ai_rmsnorm_f32(x, w, o_opt, b, d, 1e-5f);
        float err = max_abs_diff(o_ref, o_opt, n);
        int ok = (err < tol) && !isnan(err);
        if (!ok) {
            fails++;
        }
        printf("  RMSNorm B=%zu D=%zu max_abs_err=%.3e [%s]\n", b, d, (double)err, ok ? "PASS" : "FAIL");

        free(x);
        free(w);
        free(o_ref);
        free(o_opt);
    }

    /* RoPE edge cases */
    for (size_t si = 0u; si < n_seqs; si++) {
        size_t s = seqs[si];
        for (size_t di = 0u; di < n_dims; di++) {
            size_t d = dims[di];
            size_t h = 5u;
            size_t n = s * h * d;
            size_t half = d / 2u;
            size_t tn = (half > 0u) ? (s * half) : 1u;
            float *x = alloc_f32_aligned(n);
            float *ct = alloc_f32_aligned(tn);
            float *st = alloc_f32_aligned(tn);
            float *o_ref = alloc_f32_aligned(n);
            float *o_opt = alloc_f32_aligned(n);
            fill_rand(x, n, 2.0f);
            for (size_t p = 0u; p < s; p++) {
                for (size_t k = 0u; k < half; k++) {
                    float ang = (float)p * 0.1f + (float)k * 0.03f;
                    ct[p * half + k] = cosf(ang);
                    st[p * half + k] = sinf(ang);
                }
            }

            phase_ai_rope_scalar(x, ct, st, o_ref, s, h, d);
            phase_ai_rope_f32(x, ct, st, o_opt, s, h, d);
            float err = max_abs_diff(o_ref, o_opt, n);
            int ok = (err < tol) && !isnan(err);
            if (!ok) {
                fails++;
            }
            if (si == 1u || di == 4u || !ok) {
                printf("  RoPE S=%zu H=%zu D=%zu max_abs_err=%.3e [%s]\n", s, h, d, (double)err, ok ? "PASS" : "FAIL");
            }

            free(x);
            free(ct);
            free(st);
            free(o_ref);
            free(o_opt);
        }
    }

    /* SDPA edge cases */
    for (size_t si = 0u; si < n_seqs; si++) {
        size_t s = seqs[si];
        for (size_t di = 0u; di < n_dims; di++) {
            size_t d = dims[di];
            size_t h = 3u;
            size_t n = h * s * d;
            float *q = alloc_f32_aligned(n);
            float *k = alloc_f32_aligned(n);
            float *v = alloc_f32_aligned(n);
            float *o_ref = alloc_f32_aligned(n);
            float *o_opt = alloc_f32_aligned(n);
            fill_rand(q, n, 1.5f);
            fill_rand(k, n, 1.5f);
            fill_rand(v, n, 1.5f);

            phase_ai_sdpa_scalar(q, k, v, o_ref, h, s, d);
            phase_ai_sdpa_f32(q, k, v, o_opt, h, s, d);
            float err = max_abs_diff(o_ref, o_opt, n);
            int ok = (err < tol) && !isnan(err);
            if (!ok) {
                fails++;
            }
            if (si == 2u || di == 5u || !ok) {
                printf("  SDPA H=%zu S=%zu D=%zu max_abs_err=%.3e [%s]\n", h, s, d, (double)err, ok ? "PASS" : "FAIL");
            }

            free(q);
            free(k);
            free(v);
            free(o_ref);
            free(o_opt);
        }
    }

    printf("Edge tests total failures: %d\n\n", fails);
    return fails;
}

static int run_benchmarks(void) {
    int fails = 0;
    const float tol = 1e-4f;
    printf("=== 5-Run Median Benchmarks (ISA: %s, threads: %zu) ===\n",
           phase_ai_attn_isa_name(), phase_ai_attn_default_threads());

    /* 1. RMSNorm: B=4096, D=2048 (8.39M floats) */
    {
        const size_t B = 4096u, D = 2048u;
        const size_t N = B * D;
        float *x = alloc_f32_aligned(N);
        float *w = alloc_f32_aligned(D);
        float *o_ref = alloc_f32_aligned(N);
        float *o_opt = alloc_f32_aligned(N);
        fill_rand(x, N, 1.0f);
        fill_rand(w, D, 1.0f);

        /* Warmup */
        phase_ai_rmsnorm_scalar(x, w, o_ref, B, D, 1e-5f);
        phase_ai_rmsnorm_f32(x, w, o_opt, B, D, 1e-5f);

        double t_ref[5], t_opt[5];
        for (int r = 0; r < 5; r++) {
            double t0 = now_ms();
            phase_ai_rmsnorm_scalar(x, w, o_ref, B, D, 1e-5f);
            t_ref[r] = now_ms() - t0;

            double t1 = now_ms();
            phase_ai_rmsnorm_f32(x, w, o_opt, B, D, 1e-5f);
            t_opt[r] = now_ms() - t1;
        }
        double m_ref = median_5(t_ref);
        double m_opt = median_5(t_opt);
        /* Bytes moved: read x + write out + read weight (once per row from L1/L2) -> 2*N*4 bytes */
        double bytes = 2.0 * (double)N * 4.0;
        double gbps_ref = (bytes / 1e9) / (m_ref / 1e3);
        double gbps_opt = (bytes / 1e9) / (m_opt / 1e3);
        float err = max_abs_diff(o_ref, o_opt, N);
        double csum_ref = checksum_f64(o_ref, N);
        double csum_opt = checksum_f64(o_opt, N);
        if (err >= tol || isnan(err)) {
            fails++;
        }
        printf("RMSNorm (B=%zu, D=%zu, %.2fM floats):\n", B, D, (double)N / 1e6);
        printf("  scalar: %.3f ms | %.2f GB/s | checksum=%.6f\n", m_ref, gbps_ref, csum_ref);
        printf("  simd  : %.3f ms | %.2f GB/s | speedup=%.2fx | max_abs_err=%.3e | checksum=%.6f\n",
               m_opt, gbps_opt, m_ref / m_opt, (double)err, csum_opt);

        free(x);
        free(w);
        free(o_ref);
        free(o_opt);
    }

    /* 2. RoPE: B=1024, H=32, D_head=128 (4.19M floats) */
    {
        const size_t B = 1024u, H = 32u, D = 128u;
        const size_t N = B * H * D;
        const size_t half = D / 2u;
        float *x = alloc_f32_aligned(N);
        float *ct = alloc_f32_aligned(B * half);
        float *st = alloc_f32_aligned(B * half);
        float *o_ref = alloc_f32_aligned(N);
        float *o_opt = alloc_f32_aligned(N);
        fill_rand(x, N, 1.0f);
        for (size_t p = 0u; p < B; p++) {
            for (size_t k = 0u; k < half; k++) {
                float freq = powf(10000.0f, -2.0f * (float)k / (float)D);
                float ang = (float)p * freq;
                ct[p * half + k] = cosf(ang);
                st[p * half + k] = sinf(ang);
            }
        }

        phase_ai_rope_scalar(x, ct, st, o_ref, B, H, D);
        phase_ai_rope_f32(x, ct, st, o_opt, B, H, D);

        double t_ref[5], t_opt[5];
        for (int r = 0; r < 5; r++) {
            double t0 = now_ms();
            phase_ai_rope_scalar(x, ct, st, o_ref, B, H, D);
            t_ref[r] = now_ms() - t0;

            double t1 = now_ms();
            phase_ai_rope_f32(x, ct, st, o_opt, B, H, D);
            t_opt[r] = now_ms() - t1;
        }
        double m_ref = median_5(t_ref);
        double m_opt = median_5(t_opt);
        double bytes = 2.0 * (double)N * 4.0;
        double gbps_ref = (bytes / 1e9) / (m_ref / 1e3);
        double gbps_opt = (bytes / 1e9) / (m_opt / 1e3);
        float err = max_abs_diff(o_ref, o_opt, N);
        double csum_ref = checksum_f64(o_ref, N);
        double csum_opt = checksum_f64(o_opt, N);
        if (err >= tol || isnan(err)) {
            fails++;
        }
        printf("RoPE (B=%zu, H=%zu, D_head=%zu, %.2fM floats):\n", B, H, D, (double)N / 1e6);
        printf("  scalar: %.3f ms | %.2f GB/s | checksum=%.6f\n", m_ref, gbps_ref, csum_ref);
        printf("  simd  : %.3f ms | %.2f GB/s | speedup=%.2fx | max_abs_err=%.3e | checksum=%.6f\n",
               m_opt, gbps_opt, m_ref / m_opt, (double)err, csum_opt);

        free(x);
        free(ct);
        free(st);
        free(o_ref);
        free(o_opt);
    }

    /* 3. Flash-Style Online SDPA: H=16, seq_len=512, D_head=64 (536.9M FLOPs) */
    {
        const size_t H = 16u, S = 512u, D = 64u;
        const size_t N = H * S * D;
        float *q = alloc_f32_aligned(N);
        float *k = alloc_f32_aligned(N);
        float *v = alloc_f32_aligned(N);
        float *o_ref = alloc_f32_aligned(N);
        float *o_opt = alloc_f32_aligned(N);
        fill_rand(q, N, 1.0f);
        fill_rand(k, N, 1.0f);
        fill_rand(v, N, 1.0f);

        phase_ai_sdpa_scalar(q, k, v, o_ref, H, S, D);
        phase_ai_sdpa_f32(q, k, v, o_opt, H, S, D);

        double t_ref[5], t_opt[5];
        for (int r = 0; r < 5; r++) {
            double t0 = now_ms();
            phase_ai_sdpa_scalar(q, k, v, o_ref, H, S, D);
            t_ref[r] = now_ms() - t0;

            double t1 = now_ms();
            phase_ai_sdpa_f32(q, k, v, o_opt, H, S, D);
            t_opt[r] = now_ms() - t1;
        }
        double m_ref = median_5(t_ref);
        double m_opt = median_5(t_opt);
        /* Q*K^T (2*H*S*S*D) + P*V (2*H*S*S*D) = 4*H*S*S*D FLOPs */
        double flops = 4.0 * (double)H * (double)S * (double)S * (double)D;
        double gflops_ref = (flops / 1e9) / (m_ref / 1e3);
        double gflops_opt = (flops / 1e9) / (m_opt / 1e3);
        float err = max_abs_diff(o_ref, o_opt, N);
        double csum_ref = checksum_f64(o_ref, N);
        double csum_opt = checksum_f64(o_opt, N);
        if (err >= tol || isnan(err)) {
            fails++;
        }
        printf("SDPA (H=%zu, S=%zu, D_head=%zu, %.1fM FLOPs):\n", H, S, D, flops / 1e6);
        printf("  scalar: %.3f ms | %.2f GFLOP/s | checksum=%.6f\n", m_ref, gflops_ref, csum_ref);
        printf("  simd  : %.3f ms | %.2f GFLOP/s | speedup=%.2fx | max_abs_err=%.3e | checksum=%.6f\n",
               m_opt, gflops_opt, m_ref / m_opt, (double)err, csum_opt);

        free(q);
        free(k);
        free(v);
        free(o_ref);
        free(o_opt);
    }

    return fails;
}

int main(void) {
    int fails = 0;
    fails += test_edge_cases();
    fails += run_benchmarks();
    printf("\nRESULT: %s (failures=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
