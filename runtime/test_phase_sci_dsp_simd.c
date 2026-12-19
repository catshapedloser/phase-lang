#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_sci_dsp_simd.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    const double da = *(const double *)a;
    const double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median5(double v[5]) {
    double s[5];
    memcpy(s, v, sizeof(s));
    qsort(s, 5, sizeof(double), cmp_double);
    return s[2];
}

static uint64_t fnv1a_bytes(uint64_t hash, const void *data, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < nbytes; ++i) {
        hash ^= (uint64_t)p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t fnv1a_init(void) {
    return 14695981039346656037ULL;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_float(uint32_t *state, float lo, float hi) {
    const float u = (float)(xorshift32(state) & 0x00FFFFFFu) / (float)0x01000000u;
    return lo + (hi - lo) * u;
}

static void *alloc_aligned64(size_t bytes) {
    void *ptr = NULL;
    size_t sz = (bytes == 0u) ? 64u : ((bytes + 63u) & ~(size_t)63u);
    if (posix_memalign(&ptr, 64u, sz) != 0) {
        return NULL;
    }
    memset(ptr, 0, sz);
    return ptr;
}

static float max_abs_diff_f32(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = fabsf(a[i] - b[i]);
        if (d > mx) {
            mx = d;
        }
    }
    return mx;
}

static void init_symmetric_fir_coeffs(float coeffs[PHASE_SCI_FIR_TAPS]) {
    /* Symmetric Hann-windowed low-pass FIR filter normalized to unit DC gain. */
    const float fc = 0.15f;
    const float pi = 3.14159265358979323846f;
    const float center = 0.5f * (float)(PHASE_SCI_FIR_TAPS - 1u);
    float sum = 0.0f;
    for (uint32_t k = 0u; k < PHASE_SCI_FIR_TAPS; ++k) {
        const float x = (float)k - center;
        const float sinc = (fabsf(x) < 1e-6f) ? (2.0f * fc)
                                              : (sinf(2.0f * pi * fc * x) / (pi * x));
        const float win = 0.5f * (1.0f - cosf(2.0f * pi * (float)k / (float)(PHASE_SCI_FIR_TAPS - 1u)));
        coeffs[k] = sinc * win;
        sum += coeffs[k];
    }
    const float inv_sum = 1.0f / sum;
    for (uint32_t k = 0u; k < PHASE_SCI_FIR_TAPS; ++k) {
        coeffs[k] *= inv_sum;
    }
}

static void init_rotation_matrix(float R[9], float yaw, float pitch, float roll) {
    const float cy = cosf(yaw),   sy = sinf(yaw);
    const float cp = cosf(pitch), sp = sinf(pitch);
    const float cr = cosf(roll),  sr = sinf(roll);
    R[0] = cy * cp;
    R[1] = cy * sp * sr - sy * cr;
    R[2] = cy * sp * cr + sy * sr;
    R[3] = sy * cp;
    R[4] = sy * sp * sr + cy * cr;
    R[5] = sy * sp * cr - cy * sr;
    R[6] = -sp;
    R[7] = cp * sr;
    R[8] = cp * cr;
}

static int test_edge_cases(void) {
    const uint32_t sizes[] = {1u, 7u, 15u, 16u, 17u, 65u, 256u};
    const size_t n_sizes = sizeof(sizes) / sizeof(sizes[0]);
    const float tol = 1e-5f;
    uint32_t rng = 0x12345678u;

    float coeffs[PHASE_SCI_FIR_TAPS];
    init_symmetric_fir_coeffs(coeffs);

    float R[9];
    init_rotation_matrix(R, 0.37f, -0.21f, 0.14f);
    const float t[3] = {1.25f, -0.75f, 0.50f};
    const float min_r2 = 4.0f;
    const float max_r2 = 625.0f;

    int failures = 0;

    for (size_t idx = 0; idx < n_sizes; ++idx) {
        const uint32_t N = sizes[idx];

        /* Kernel A: FIR edge case with 5 channels */
        {
            const uint32_t n_ch = 5u;
            const uint32_t stride = (N + 15u) & ~15u;
            const size_t total = (size_t)n_ch * (size_t)stride;
            float *sig = (float *)alloc_aligned64(total * sizeof(float));
            float *out_ref = (float *)alloc_aligned64(total * sizeof(float));
            float *out_opt = (float *)alloc_aligned64(total * sizeof(float));
            if (!sig || !out_ref || !out_opt) {
                fprintf(stderr, "FAIL: allocation failed for FIR N=%u\n", N);
                free(sig); free(out_ref); free(out_opt);
                return 1;
            }
            for (uint32_t c = 0u; c < n_ch; ++c) {
                for (uint32_t s = 0u; s < N; ++s) {
                    sig[(size_t)c * stride + s] = rand_float(&rng, -2.0f, 2.0f);
                }
            }
            phase_sci_fir_batch_ref(sig, coeffs, out_ref, n_ch, N, stride);
            phase_sci_fir_batch(sig, coeffs, out_opt, n_ch, N, stride, 0u);

            float max_err = 0.0f;
            uint64_t h_ref = fnv1a_init();
            uint64_t h_opt = fnv1a_init();
            for (uint32_t c = 0u; c < n_ch; ++c) {
                const float err = max_abs_diff_f32(
                    out_ref + (size_t)c * stride,
                    out_opt + (size_t)c * stride,
                    N
                );
                if (err > max_err) max_err = err;
                h_ref = fnv1a_bytes(h_ref, out_ref + (size_t)c * stride, (size_t)N * sizeof(float));
                h_opt = fnv1a_bytes(h_opt, out_opt + (size_t)c * stride, (size_t)N * sizeof(float));
            }
            if (max_err > tol || h_ref != h_opt) {
                fprintf(stderr, "FAIL FIR N=%u: err=%g h_ref=%016llx h_opt=%016llx\n",
                        N, (double)max_err,
                        (unsigned long long)h_ref, (unsigned long long)h_opt);
                failures++;
            }
            free(sig); free(out_ref); free(out_opt);
        }

        /* Kernel B: LiDAR SE(3) + range filter edge case */
        {
            float *px = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *py = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *pz = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *ox_ref = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *oy_ref = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *oz_ref = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *ox_opt = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *oy_opt = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *oz_opt = (float *)alloc_aligned64((size_t)N * sizeof(float));
            uint8_t *m_ref = (uint8_t *)alloc_aligned64((size_t)N);
            uint8_t *m_opt = (uint8_t *)alloc_aligned64((size_t)N);
            if (!px || !py || !pz || !ox_ref || !oy_ref || !oz_ref ||
                !ox_opt || !oy_opt || !oz_opt || !m_ref || !m_opt) {
                fprintf(stderr, "FAIL: allocation failed for LiDAR N=%u\n", N);
                free(px); free(py); free(pz);
                free(ox_ref); free(oy_ref); free(oz_ref);
                free(ox_opt); free(oy_opt); free(oz_opt);
                free(m_ref); free(m_opt);
                return 1;
            }
            for (uint32_t i = 0u; i < N; ++i) {
                px[i] = rand_float(&rng, -25.0f, 25.0f);
                py[i] = rand_float(&rng, -25.0f, 25.0f);
                pz[i] = rand_float(&rng, -10.0f, 10.0f);
            }
            const uint32_t c_ref = phase_sci_lidar_transform_filter_ref(
                px, py, pz, ox_ref, oy_ref, oz_ref, m_ref, N, R, t, min_r2, max_r2
            );
            const uint32_t c_opt = phase_sci_lidar_transform_filter(
                px, py, pz, ox_opt, oy_opt, oz_opt, m_opt, N, R, t, min_r2, max_r2, 0u
            );
            float err = max_abs_diff_f32(ox_ref, ox_opt, N);
            float ey = max_abs_diff_f32(oy_ref, oy_opt, N);
            float ez = max_abs_diff_f32(oz_ref, oz_opt, N);
            if (ey > err) err = ey;
            if (ez > err) err = ez;
            const int mask_diff = memcmp(m_ref, m_opt, N);
            uint64_t h_ref = fnv1a_bytes(fnv1a_init(), ox_ref, (size_t)N * sizeof(float));
            h_ref = fnv1a_bytes(h_ref, oy_ref, (size_t)N * sizeof(float));
            h_ref = fnv1a_bytes(h_ref, oz_ref, (size_t)N * sizeof(float));
            h_ref = fnv1a_bytes(h_ref, m_ref, N);
            uint64_t h_opt = fnv1a_bytes(fnv1a_init(), ox_opt, (size_t)N * sizeof(float));
            h_opt = fnv1a_bytes(h_opt, oy_opt, (size_t)N * sizeof(float));
            h_opt = fnv1a_bytes(h_opt, oz_opt, (size_t)N * sizeof(float));
            h_opt = fnv1a_bytes(h_opt, m_opt, N);

            if (err > tol || c_ref != c_opt || mask_diff != 0 || h_ref != h_opt) {
                fprintf(stderr, "FAIL LiDAR N=%u: err=%g c_ref=%u c_opt=%u mask_diff=%d\n",
                        N, (double)err, c_ref, c_opt, mask_diff);
                failures++;
            }
            free(px); free(py); free(pz);
            free(ox_ref); free(oy_ref); free(oz_ref);
            free(ox_opt); free(oy_opt); free(oz_opt);
            free(m_ref); free(m_opt);
        }

        /* Kernel C: N-Body edge case */
        {
            float *px = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *py = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *pz = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *mass = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *ax_ref = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *ay_ref = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *az_ref = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *ax_opt = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *ay_opt = (float *)alloc_aligned64((size_t)N * sizeof(float));
            float *az_opt = (float *)alloc_aligned64((size_t)N * sizeof(float));
            if (!px || !py || !pz || !mass || !ax_ref || !ay_ref || !az_ref ||
                !ax_opt || !ay_opt || !az_opt) {
                fprintf(stderr, "FAIL: allocation failed for N-Body N=%u\n", N);
                free(px); free(py); free(pz); free(mass);
                free(ax_ref); free(ay_ref); free(az_ref);
                free(ax_opt); free(ay_opt); free(az_opt);
                return 1;
            }
            for (uint32_t i = 0u; i < N; ++i) {
                px[i] = rand_float(&rng, -10.0f, 10.0f);
                py[i] = rand_float(&rng, -10.0f, 10.0f);
                pz[i] = rand_float(&rng, -10.0f, 10.0f);
                mass[i] = rand_float(&rng, 0.1f, 5.0f);
            }
            phase_sci_nbody_accel_ref(px, py, pz, mass, ax_ref, ay_ref, az_ref, N, PHASE_SCI_NBODY_EPS2);
            phase_sci_nbody_accel(px, py, pz, mass, ax_opt, ay_opt, az_opt, N, PHASE_SCI_NBODY_EPS2, 0u);

            float err = max_abs_diff_f32(ax_ref, ax_opt, N);
            float ey = max_abs_diff_f32(ay_ref, ay_opt, N);
            float ez = max_abs_diff_f32(az_ref, az_opt, N);
            if (ey > err) err = ey;
            if (ez > err) err = ez;
            uint64_t h_ref = fnv1a_bytes(fnv1a_init(), ax_ref, (size_t)N * sizeof(float));
            h_ref = fnv1a_bytes(h_ref, ay_ref, (size_t)N * sizeof(float));
            h_ref = fnv1a_bytes(h_ref, az_ref, (size_t)N * sizeof(float));
            uint64_t h_opt = fnv1a_bytes(fnv1a_init(), ax_opt, (size_t)N * sizeof(float));
            h_opt = fnv1a_bytes(h_opt, ay_opt, (size_t)N * sizeof(float));
            h_opt = fnv1a_bytes(h_opt, az_opt, (size_t)N * sizeof(float));

            if (err > tol || h_ref != h_opt) {
                fprintf(stderr, "FAIL N-Body N=%u: err=%g h_ref=%016llx h_opt=%016llx\n",
                        N, (double)err,
                        (unsigned long long)h_ref, (unsigned long long)h_opt);
                failures++;
            }
            free(px); free(py); free(pz); free(mass);
            free(ax_ref); free(ay_ref); free(az_ref);
            free(ax_opt); free(ay_opt); free(az_opt);
        }
    }

    if (failures == 0) {
        printf("EDGE CASES: PASS (N=1,7,15,16,17,65,256 across FIR, LiDAR, N-Body; tol=%.1e)\n", (double)tol);
    }
    return failures;
}

static void bench_fir(void) {
    const uint32_t n_ch = 128u;
    const uint32_t n_samp = 16384u;
    const uint32_t stride = n_samp;
    const size_t total = (size_t)n_ch * (size_t)stride;
    const double macs = (double)n_ch * (double)n_samp * (double)PHASE_SCI_FIR_TAPS;
    uint32_t rng = 0xA5A51234u;

    float coeffs[PHASE_SCI_FIR_TAPS];
    init_symmetric_fir_coeffs(coeffs);

    float *sig = (float *)alloc_aligned64(total * sizeof(float));
    float *out_ref = (float *)alloc_aligned64(total * sizeof(float));
    float *out_opt = (float *)alloc_aligned64(total * sizeof(float));
    for (size_t i = 0; i < total; ++i) {
        sig[i] = rand_float(&rng, -1.0f, 1.0f);
    }

    double t_ref[5], t_opt[5];
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        phase_sci_fir_batch_ref(sig, coeffs, out_ref, n_ch, n_samp, stride);
        t_ref[r] = now_ms() - t0;
    }
    /* Warmup */
    phase_sci_fir_batch(sig, coeffs, out_opt, n_ch, n_samp, stride, 0u);
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        phase_sci_fir_batch(sig, coeffs, out_opt, n_ch, n_samp, stride, 0u);
        t_opt[r] = now_ms() - t0;
    }

    const double med_ref = median5(t_ref);
    const double med_opt = median5(t_opt);
    const float err = max_abs_diff_f32(out_ref, out_opt, total);
    const uint64_t h_ref = fnv1a_bytes(fnv1a_init(), out_ref, total * sizeof(float));
    const uint64_t h_opt = fnv1a_bytes(fnv1a_init(), out_opt, total * sizeof(float));
    const double ref_mmac_s = (macs / 1e6) / (med_ref / 1e3);
    const double opt_mmac_s = (macs / 1e6) / (med_opt / 1e3);

    printf("BENCH Kernel A (FIR 64-tap, %ux%u, %.2fM MACs):\n", n_ch, n_samp, macs / 1e6);
    printf("  BEFORE (scalar ref): %.3f ms (%.1f MMAC/s, %.2f GFLOP/s)\n",
           med_ref, ref_mmac_s, (2.0 * ref_mmac_s) / 1e3);
    printf("  AFTER  (SIMD + MT):  %.3f ms (%.1f MMAC/s, %.2f GFLOP/s) | speedup=%.2fx\n",
           med_opt, opt_mmac_s, (2.0 * opt_mmac_s) / 1e3, med_ref / med_opt);
    printf("  max_abs_err=%.3e | fnv1a_ref=%016llx | fnv1a_opt=%016llx | exact=%s\n",
           (double)err, (unsigned long long)h_ref, (unsigned long long)h_opt,
           (h_ref == h_opt) ? "YES" : "NO");

    free(sig); free(out_ref); free(out_opt);
}

static void bench_lidar(void) {
    const uint32_t n_pts = 524288u;
    const uint32_t n_scans = 10u;
    const double total_pts = (double)n_pts * (double)n_scans;
    uint32_t rng = 0x55AA5678u;

    float R[9];
    init_rotation_matrix(R, 0.42f, -0.18f, 0.09f);
    const float t[3] = {2.5f, -1.2f, 0.8f};
    const float min_r2 = 1.0f;
    const float max_r2 = 900.0f;

    float *px = (float *)alloc_aligned64((size_t)n_pts * sizeof(float));
    float *py = (float *)alloc_aligned64((size_t)n_pts * sizeof(float));
    float *pz = (float *)alloc_aligned64((size_t)n_pts * sizeof(float));
    float *ox_ref = (float *)alloc_aligned64((size_t)n_pts * sizeof(float));
    float *oy_ref = (float *)alloc_aligned64((size_t)n_pts * sizeof(float));
    float *oz_ref = (float *)alloc_aligned64((size_t)n_pts * sizeof(float));
    float *ox_opt = (float *)alloc_aligned64((size_t)n_pts * sizeof(float));
    float *oy_opt = (float *)alloc_aligned64((size_t)n_pts * sizeof(float));
    float *oz_opt = (float *)alloc_aligned64((size_t)n_pts * sizeof(float));
    uint8_t *m_ref = (uint8_t *)alloc_aligned64((size_t)n_pts);
    uint8_t *m_opt = (uint8_t *)alloc_aligned64((size_t)n_pts);
    for (uint32_t i = 0u; i < n_pts; ++i) {
        px[i] = rand_float(&rng, -35.0f, 35.0f);
        py[i] = rand_float(&rng, -35.0f, 35.0f);
        pz[i] = rand_float(&rng, -8.0f, 8.0f);
    }

    uint32_t valid_ref = 0u, valid_opt = 0u;
    double t_ref[5], t_opt[5];
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < n_scans; ++s) {
            acc += phase_sci_lidar_transform_filter_ref(
                px, py, pz, ox_ref, oy_ref, oz_ref, m_ref, n_pts, R, t, min_r2, max_r2
            );
        }
        t_ref[r] = now_ms() - t0;
        valid_ref = acc;
    }
    /* Warmup */
    (void)phase_sci_lidar_transform_filter(
        px, py, pz, ox_opt, oy_opt, oz_opt, m_opt, n_pts, R, t, min_r2, max_r2, 0u
    );
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < n_scans; ++s) {
            acc += phase_sci_lidar_transform_filter(
                px, py, pz, ox_opt, oy_opt, oz_opt, m_opt, n_pts, R, t, min_r2, max_r2, 0u
            );
        }
        t_opt[r] = now_ms() - t0;
        valid_opt = acc;
    }

    const double med_ref = median5(t_ref);
    const double med_opt = median5(t_opt);
    float err = max_abs_diff_f32(ox_ref, ox_opt, n_pts);
    float ey = max_abs_diff_f32(oy_ref, oy_opt, n_pts);
    float ez = max_abs_diff_f32(oz_ref, oz_opt, n_pts);
    if (ey > err) err = ey;
    if (ez > err) err = ez;
    uint64_t h_ref = fnv1a_bytes(fnv1a_init(), ox_ref, (size_t)n_pts * sizeof(float));
    h_ref = fnv1a_bytes(h_ref, oy_ref, (size_t)n_pts * sizeof(float));
    h_ref = fnv1a_bytes(h_ref, oz_ref, (size_t)n_pts * sizeof(float));
    h_ref = fnv1a_bytes(h_ref, m_ref, n_pts);
    uint64_t h_opt = fnv1a_bytes(fnv1a_init(), ox_opt, (size_t)n_pts * sizeof(float));
    h_opt = fnv1a_bytes(h_opt, oy_opt, (size_t)n_pts * sizeof(float));
    h_opt = fnv1a_bytes(h_opt, oz_opt, (size_t)n_pts * sizeof(float));
    h_opt = fnv1a_bytes(h_opt, m_opt, n_pts);

    const double ref_mpts_s = (total_pts / 1e6) / (med_ref / 1e3);
    const double opt_mpts_s = (total_pts / 1e6) / (med_opt / 1e3);

    printf("BENCH Kernel B (LiDAR SE(3)+Filter, %ux%u, %.2fM pts):\n", n_pts, n_scans, total_pts / 1e6);
    printf("  BEFORE (scalar ref): %.3f ms (%.1f M pts/s)\n", med_ref, ref_mpts_s);
    printf("  AFTER  (SIMD + MT):  %.3f ms (%.1f M pts/s) | speedup=%.2fx\n",
           med_opt, opt_mpts_s, med_ref / med_opt);
    printf("  valid_ref=%u | valid_opt=%u | max_abs_err=%.3e | fnv1a_ref=%016llx | fnv1a_opt=%016llx | exact=%s\n",
           valid_ref, valid_opt, (double)err,
           (unsigned long long)h_ref, (unsigned long long)h_opt,
           (h_ref == h_opt && valid_ref == valid_opt) ? "YES" : "NO");

    free(px); free(py); free(pz);
    free(ox_ref); free(oy_ref); free(oz_ref);
    free(ox_opt); free(oy_opt); free(oz_opt);
    free(m_ref); free(m_opt);
}

static void bench_nbody(void) {
    const uint32_t N = 4096u;
    const double interactions = (double)N * (double)N;
    /* ~20 FLOPs per pairwise interaction (3 sub, 3 mul + 3 add + 1 add eps2, 1 sqrt, 1 div, 2 mul, 1 mul, 3 mul + 3 add) */
    const double flops_per_pair = 21.0;
    uint32_t rng = 0xCAFEBABEu;

    float *px = (float *)alloc_aligned64((size_t)N * sizeof(float));
    float *py = (float *)alloc_aligned64((size_t)N * sizeof(float));
    float *pz = (float *)alloc_aligned64((size_t)N * sizeof(float));
    float *mass = (float *)alloc_aligned64((size_t)N * sizeof(float));
    float *ax_ref = (float *)alloc_aligned64((size_t)N * sizeof(float));
    float *ay_ref = (float *)alloc_aligned64((size_t)N * sizeof(float));
    float *az_ref = (float *)alloc_aligned64((size_t)N * sizeof(float));
    float *ax_opt = (float *)alloc_aligned64((size_t)N * sizeof(float));
    float *ay_opt = (float *)alloc_aligned64((size_t)N * sizeof(float));
    float *az_opt = (float *)alloc_aligned64((size_t)N * sizeof(float));
    for (uint32_t i = 0u; i < N; ++i) {
        px[i] = rand_float(&rng, -20.0f, 20.0f);
        py[i] = rand_float(&rng, -20.0f, 20.0f);
        pz[i] = rand_float(&rng, -20.0f, 20.0f);
        mass[i] = rand_float(&rng, 0.5f, 3.0f);
    }

    double t_ref[5], t_opt[5];
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        phase_sci_nbody_accel_ref(px, py, pz, mass, ax_ref, ay_ref, az_ref, N, PHASE_SCI_NBODY_EPS2);
        t_ref[r] = now_ms() - t0;
    }
    /* Warmup */
    phase_sci_nbody_accel(px, py, pz, mass, ax_opt, ay_opt, az_opt, N, PHASE_SCI_NBODY_EPS2, 0u);
    for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        phase_sci_nbody_accel(px, py, pz, mass, ax_opt, ay_opt, az_opt, N, PHASE_SCI_NBODY_EPS2, 0u);
        t_opt[r] = now_ms() - t0;
    }

    const double med_ref = median5(t_ref);
    const double med_opt = median5(t_opt);
    float err = max_abs_diff_f32(ax_ref, ax_opt, N);
    float ey = max_abs_diff_f32(ay_ref, ay_opt, N);
    float ez = max_abs_diff_f32(az_ref, az_opt, N);
    if (ey > err) err = ey;
    if (ez > err) err = ez;
    uint64_t h_ref = fnv1a_bytes(fnv1a_init(), ax_ref, (size_t)N * sizeof(float));
    h_ref = fnv1a_bytes(h_ref, ay_ref, (size_t)N * sizeof(float));
    h_ref = fnv1a_bytes(h_ref, az_ref, (size_t)N * sizeof(float));
    uint64_t h_opt = fnv1a_bytes(fnv1a_init(), ax_opt, (size_t)N * sizeof(float));
    h_opt = fnv1a_bytes(h_opt, ay_opt, (size_t)N * sizeof(float));
    h_opt = fnv1a_bytes(h_opt, az_opt, (size_t)N * sizeof(float));

    const double ref_gflops = ((interactions * flops_per_pair) / 1e9) / (med_ref / 1e3);
    const double opt_gflops = ((interactions * flops_per_pair) / 1e9) / (med_opt / 1e3);

    printf("BENCH Kernel C (N-Body Gravity, N=%u, %.2fM pairs):\n", N, interactions / 1e6);
    printf("  BEFORE (scalar ref): %.3f ms (%.2f GFLOP/s)\n", med_ref, ref_gflops);
    printf("  AFTER  (SIMD + MT):  %.3f ms (%.2f GFLOP/s) | speedup=%.2fx\n",
           med_opt, opt_gflops, med_ref / med_opt);
    printf("  max_abs_err=%.3e | fnv1a_ref=%016llx | fnv1a_opt=%016llx | exact=%s\n",
           (double)err, (unsigned long long)h_ref, (unsigned long long)h_opt,
           (h_ref == h_opt) ? "YES" : "NO");

    free(px); free(py); free(pz); free(mass);
    free(ax_ref); free(ay_ref); free(az_ref);
    free(ax_opt); free(ay_opt); free(az_opt);
}

int main(int argc, char **argv) {
    int bench = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--no-bench") == 0) {
            bench = 0;
        }
    }

    printf("Phase Sci/DSP SIMD Runtime: ISA=%s threads=%u\n",
           phase_sci_isa_name(), phase_sci_default_threads());

    if (test_edge_cases() != 0) {
        return 1;
    }

    if (bench) {
        bench_fir();
        bench_lidar();
        bench_nbody();
    }

    return 0;
}
