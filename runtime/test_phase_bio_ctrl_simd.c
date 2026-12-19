#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_bio_ctrl_simd.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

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
    qsort(v, 5, sizeof(double), cmp_double);
    return v[2];
}

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t ekf_checksum(const phase_ekf6_soa_t *s) {
    /* Quantize slightly? No, verify exact rounded float bit sum via quantized int64 for cross-ISA reproducibility. */
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < s->count; ++i) {
        int32_t qpx = (int32_t)llrintf(s->px[i] * 1024.0f);
        int32_t qpy = (int32_t)llrintf(s->py[i] * 1024.0f);
        int32_t qpz = (int32_t)llrintf(s->pz[i] * 1024.0f);
        int32_t qvx = (int32_t)llrintf(s->vx[i] * 1024.0f);
        int32_t qvy = (int32_t)llrintf(s->vy[i] * 1024.0f);
        int32_t qvz = (int32_t)llrintf(s->vz[i] * 1024.0f);
        int32_t qpp = (int32_t)llrintf(s->p_pos[i] * 1048576.0f);
        int32_t qpv = (int32_t)llrintf(s->p_vel[i] * 1048576.0f);
        h = fnv1a_update(h, &qpx, sizeof(qpx));
        h = fnv1a_update(h, &qpy, sizeof(qpy));
        h = fnv1a_update(h, &qpz, sizeof(qpz));
        h = fnv1a_update(h, &qvx, sizeof(qvx));
        h = fnv1a_update(h, &qvy, sizeof(qvy));
        h = fnv1a_update(h, &qvz, sizeof(qvz));
        h = fnv1a_update(h, &qpp, sizeof(qpp));
        h = fnv1a_update(h, &qpv, sizeof(qpv));
    }
    return h;
}

static uint64_t dna_checksum(const phase_dna_stats_t *st) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &st->count_a, sizeof(st->count_a));
    h = fnv1a_update(h, &st->count_c, sizeof(st->count_c));
    h = fnv1a_update(h, &st->count_g, sizeof(st->count_g));
    h = fnv1a_update(h, &st->count_t, sizeof(st->count_t));
    h = fnv1a_update(h, &st->count_cpg, sizeof(st->count_cpg));
    h = fnv1a_update(h, &st->kmer_xor_hash, sizeof(st->kmer_xor_hash));
    return h;
}

static uint64_t quantum_checksum(const phase_quantum_state_t *q) {
    const size_t dim = (size_t)1ULL << q->num_qubits;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < dim; ++i) {
        int64_t qr = (int64_t)llrint(q->re[i] * 1e9);
        int64_t qi = (int64_t)llrint(q->im[i] * 1e9);
        h = fnv1a_update(h, &qr, sizeof(qr));
        h = fnv1a_update(h, &qi, sizeof(qi));
    }
    return h;
}

static void init_ekf(phase_ekf6_soa_t *s, size_t n, uint64_t seed) {
    s->count = n;
    s->px = (float *)phase_aligned_alloc64(n * sizeof(float));
    s->py = (float *)phase_aligned_alloc64(n * sizeof(float));
    s->pz = (float *)phase_aligned_alloc64(n * sizeof(float));
    s->vx = (float *)phase_aligned_alloc64(n * sizeof(float));
    s->vy = (float *)phase_aligned_alloc64(n * sizeof(float));
    s->vz = (float *)phase_aligned_alloc64(n * sizeof(float));
    s->p_pos = (float *)phase_aligned_alloc64(n * sizeof(float));
    s->p_vel = (float *)phase_aligned_alloc64(n * sizeof(float));
    float *mx = (float *)phase_aligned_alloc64(n * sizeof(float));
    float *my = (float *)phase_aligned_alloc64(n * sizeof(float));
    float *mz = (float *)phase_aligned_alloc64(n * sizeof(float));
    s->dt = 0.002f;
    s->q_pos = 1e-4f;
    s->q_vel = 5e-4f;
    s->r_meas = 0.02f;

    uint64_t r = seed;
    for (size_t i = 0; i < n; ++i) {
        s->px[i] = ((float)(rng_next(&r) % 20000) - 10000.0f) * 0.01f;
        s->py[i] = ((float)(rng_next(&r) % 20000) - 10000.0f) * 0.01f;
        s->pz[i] = ((float)(rng_next(&r) % 20000) - 10000.0f) * 0.01f;
        s->vx[i] = ((float)(rng_next(&r) % 4000) - 2000.0f) * 0.01f;
        s->vy[i] = ((float)(rng_next(&r) % 4000) - 2000.0f) * 0.01f;
        s->vz[i] = ((float)(rng_next(&r) % 4000) - 2000.0f) * 0.01f;
        s->p_pos[i] = 0.05f + (float)(rng_next(&r) % 500) * 0.001f;
        s->p_vel[i] = 0.10f + (float)(rng_next(&r) % 500) * 0.001f;
        mx[i] = s->px[i] + ((float)(rng_next(&r) % 200) - 100.0f) * 0.001f;
        my[i] = s->py[i] + ((float)(rng_next(&r) % 200) - 100.0f) * 0.001f;
        mz[i] = s->pz[i] + ((float)(rng_next(&r) % 200) - 100.0f) * 0.001f;
    }
    s->mx = mx;
    s->my = my;
    s->mz = mz;
}

static void copy_ekf(phase_ekf6_soa_t *dst, const phase_ekf6_soa_t *src) {
    const size_t n = src->count;
    memcpy(dst->px, src->px, n * sizeof(float));
    memcpy(dst->py, src->py, n * sizeof(float));
    memcpy(dst->pz, src->pz, n * sizeof(float));
    memcpy(dst->vx, src->vx, n * sizeof(float));
    memcpy(dst->vy, src->vy, n * sizeof(float));
    memcpy(dst->vz, src->vz, n * sizeof(float));
    memcpy(dst->p_pos, src->p_pos, n * sizeof(float));
    memcpy(dst->p_vel, src->p_vel, n * sizeof(float));
}

static void free_ekf(phase_ekf6_soa_t *s) {
    phase_aligned_free64(s->px);
    phase_aligned_free64(s->py);
    phase_aligned_free64(s->pz);
    phase_aligned_free64(s->vx);
    phase_aligned_free64(s->vy);
    phase_aligned_free64(s->vz);
    phase_aligned_free64(s->p_pos);
    phase_aligned_free64(s->p_vel);
    phase_aligned_free64((void *)s->mx);
    phase_aligned_free64((void *)s->my);
    phase_aligned_free64((void *)s->mz);
}

static float ekf_max_err(const phase_ekf6_soa_t *a, const phase_ekf6_soa_t *b) {
    float maxe = 0.0f;
    for (size_t i = 0; i < a->count; ++i) {
        float d;
        d = fabsf(a->px[i] - b->px[i]); if (d > maxe) maxe = d;
        d = fabsf(a->py[i] - b->py[i]); if (d > maxe) maxe = d;
        d = fabsf(a->pz[i] - b->pz[i]); if (d > maxe) maxe = d;
        d = fabsf(a->vx[i] - b->vx[i]); if (d > maxe) maxe = d;
        d = fabsf(a->vy[i] - b->vy[i]); if (d > maxe) maxe = d;
        d = fabsf(a->vz[i] - b->vz[i]); if (d > maxe) maxe = d;
        d = fabsf(a->p_pos[i] - b->p_pos[i]); if (d > maxe) maxe = d;
        d = fabsf(a->p_vel[i] - b->p_vel[i]); if (d > maxe) maxe = d;
    }
    return maxe;
}

static void init_dna(uint8_t *seq, size_t n, uint64_t seed) {
    static const uint8_t lut[4] = {'A', 'C', 'G', 'T'};
    uint64_t r = seed;
    for (size_t i = 0; i < n; ++i) {
        seq[i] = lut[rng_next(&r) & 3u];
    }
}

static void init_quantum(phase_quantum_state_t *q, size_t num_qubits, uint64_t seed) {
    q->num_qubits = num_qubits;
    const size_t dim = (size_t)1ULL << num_qubits;
    q->re = (double *)phase_aligned_alloc64(dim * sizeof(double));
    q->im = (double *)phase_aligned_alloc64(dim * sizeof(double));
    uint64_t r = seed;
    const double inv_sqrt = 1.0 / sqrt((double)dim);
    for (size_t i = 0; i < dim; ++i) {
        double a = ((double)(rng_next(&r) & 0xFFFFu) / 32768.0 - 1.0);
        double b = ((double)(rng_next(&r) & 0xFFFFu) / 32768.0 - 1.0);
        q->re[i] = a * inv_sqrt;
        q->im[i] = b * inv_sqrt;
    }
}

static void init_gates(phase_cphase_gate_t *gates, size_t num_gates, size_t num_qubits, uint64_t seed) {
    uint64_t r = seed;
    for (size_t g = 0; g < num_gates; ++g) {
        size_t c = (size_t)(rng_next(&r) % num_qubits);
        size_t t = (size_t)(rng_next(&r) % (num_qubits - 1));
        if (t >= c) {
            t++;
        }
        /* Ensure we hit low-bit cases in first few gates too. */
        if (g == 0) {
            c = 0;
            t = 1;
        } else if (g == 1 && num_qubits > 3) {
            c = 0;
            t = 3;
        }
        gates[g].control_q = c;
        gates[g].target_q = t;
        gates[g].theta = 0.13 + (double)(g + 1) * 0.17;
    }
}

static double quantum_max_err(const phase_quantum_state_t *a, const phase_quantum_state_t *b) {
    const size_t dim = (size_t)1ULL << a->num_qubits;
    double maxe = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        double dr = fabs(a->re[i] - b->re[i]);
        double di = fabs(a->im[i] - b->im[i]);
        if (dr > maxe) maxe = dr;
        if (di > maxe) maxe = di;
    }
    return maxe;
}

static int run_edge_tests(void) {
    const size_t edge_n[] = {1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 257, 4097};
    const size_t num_edge_n = sizeof(edge_n) / sizeof(edge_n[0]);
    const int threads = phase_bio_ctrl_default_threads();

    printf("[edge] Testing backend=%s threads=%d\n", phase_bio_ctrl_backend_name(), threads);

    /* Kernel A edge sizes + NaN safety */
    for (size_t k = 0; k < num_edge_n; ++k) {
        size_t n = edge_n[k];
        phase_ekf6_soa_t ref, sim;
        init_ekf(&ref, n, 0x1000ULL + k);
        init_ekf(&sim, n, 0x1000ULL + k);

        if (n >= 17) {
            ref.px[3] = NAN;
            sim.px[3] = NAN;
            ref.p_pos[5] = NAN;
            sim.p_pos[5] = NAN;
        }

        phase_ekf6_batch_scalar(&ref, 10);
        phase_ekf6_batch_simd(&sim, 10, threads);

        float err = ekf_max_err(&ref, &sim);
        if (!(err < 1e-5f)) {
            fprintf(stderr, "FAIL Kernel A edge N=%zu max_abs_err=%g\n", n, (double)err);
            free_ekf(&ref);
            free_ekf(&sim);
            return 1;
        }
        free_ekf(&ref);
        free_ekf(&sim);
    }
    printf("[edge] Kernel A (EKF6): PASS (12 edge sizes, NaN-safe, max_abs_err < 1e-5)\n");

    /* Kernel B edge sizes */
    for (size_t k = 0; k < num_edge_n; ++k) {
        size_t n = edge_n[k];
        uint8_t *seq = (uint8_t *)phase_aligned_alloc64(n);
        init_dna(seq, n, 0x2000ULL + k);

        phase_dna_stats_t ref, sim;
        phase_dna_scan_scalar(seq, n, &ref);
        phase_dna_scan_simd(seq, n, &sim, threads);

        if (ref.count_a != sim.count_a ||
            ref.count_c != sim.count_c ||
            ref.count_g != sim.count_g ||
            ref.count_t != sim.count_t ||
            ref.count_cpg != sim.count_cpg ||
            ref.kmer_xor_hash != sim.kmer_xor_hash) {
            fprintf(stderr, "FAIL Kernel B edge N=%zu mismatch\n", n);
            phase_aligned_free64(seq);
            return 1;
        }
        phase_aligned_free64(seq);
    }
    printf("[edge] Kernel B (DNA Scan): PASS (12 edge sizes, exact bit parity)\n");

    /* Kernel C edge sizes Q = 4, 8, 12 */
    const size_t edge_q[] = {4, 8, 12};
    for (size_t k = 0; k < 3; ++k) {
        size_t q = edge_q[k];
        phase_quantum_state_t ref, sim;
        phase_cphase_gate_t gates[20];
        init_quantum(&ref, q, 0x3000ULL + k);
        init_quantum(&sim, q, 0x3000ULL + k);
        init_gates(gates, 20, q, 0x4000ULL + k);

        phase_quantum_cphase_scalar(&ref, gates, 20);
        phase_quantum_cphase_simd(&sim, gates, 20, threads);

        double err = quantum_max_err(&ref, &sim);
        if (!(err < 1e-13)) {
            fprintf(stderr, "FAIL Kernel C edge Q=%zu max_abs_err=%.3e\n", q, err);
            phase_aligned_free64(ref.re);
            phase_aligned_free64(ref.im);
            phase_aligned_free64(sim.re);
            phase_aligned_free64(sim.im);
            return 1;
        }
        phase_aligned_free64(ref.re);
        phase_aligned_free64(ref.im);
        phase_aligned_free64(sim.re);
        phase_aligned_free64(sim.im);
    }
    printf("[edge] Kernel C (Quantum CP): PASS (Q=4,8,12, max_abs_err < 1e-13)\n");
    return 0;
}

static int run_benchmarks(void) {
    const int threads = phase_bio_ctrl_default_threads();

    /* Benchmark A: N = 131,072 robots x 10 ticks */
    {
        const size_t n = 131072;
        const size_t ticks = 10;
        phase_ekf6_soa_t base, work_s, work_v;
        init_ekf(&base, n, 0xA1B2C3D4ULL);
        init_ekf(&work_s, n, 0xA1B2C3D4ULL);
        init_ekf(&work_v, n, 0xA1B2C3D4ULL);

        double ts[5], tv[5];
        for (int r = 0; r < 5; ++r) {
            copy_ekf(&work_s, &base);
            double t0 = now_ms();
            phase_ekf6_batch_scalar(&work_s, ticks);
            ts[r] = now_ms() - t0;

            copy_ekf(&work_v, &base);
            double t1 = now_ms();
            phase_ekf6_batch_simd(&work_v, ticks, threads);
            tv[r] = now_ms() - t1;
        }
        float err = ekf_max_err(&work_s, &work_v);
        uint64_t cs_s = ekf_checksum(&work_s);
        uint64_t cs_v = ekf_checksum(&work_v);
        double ms_s = median5(ts);
        double ms_v = median5(tv);

        printf("[bench] A EKF6 (N=%zu, ticks=%zu): scalar=%.3f ms | %s(%dt)=%.3f ms | speedup=%.2fx | max_abs_err=%.3e | csum_s=0x%016llx csum_v=0x%016llx\n",
               n, ticks, ms_s, phase_bio_ctrl_backend_name(), threads, ms_v,
               ms_s / ms_v, (double)err,
               (unsigned long long)cs_s, (unsigned long long)cs_v);

        free_ekf(&base);
        free_ekf(&work_s);
        free_ekf(&work_v);
        if (!(err < 1e-5f)) {
            return 1;
        }
    }

    /* Benchmark B: N = 33,554,432 DNA bases (32 MiB) */
    {
        const size_t n = 33554432;
        uint8_t *seq = (uint8_t *)phase_aligned_alloc64(n);
        init_dna(seq, n, 0xB2C3D4E5ULL);

        phase_dna_stats_t st_s, st_v;
        double ts[5], tv[5];
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            phase_dna_scan_scalar(seq, n, &st_s);
            ts[r] = now_ms() - t0;

            double t1 = now_ms();
            phase_dna_scan_simd(seq, n, &st_v, threads);
            tv[r] = now_ms() - t1;
        }
        int parity_ok = (st_s.count_a == st_v.count_a &&
                         st_s.count_c == st_v.count_c &&
                         st_s.count_g == st_v.count_g &&
                         st_s.count_t == st_v.count_t &&
                         st_s.count_cpg == st_v.count_cpg &&
                         st_s.kmer_xor_hash == st_v.kmer_xor_hash);
        uint64_t cs_s = dna_checksum(&st_s);
        uint64_t cs_v = dna_checksum(&st_v);
        double ms_s = median5(ts);
        double ms_v = median5(tv);
        double gbps = ((double)n / 1e9) / (ms_v / 1000.0);

        printf("[bench] B DNA (N=%zu, 32 MiB): scalar=%.3f ms | %s(%dt)=%.3f ms (%.2f GB/s) | speedup=%.2fx | parity=%s | gc=%.6f | cpg=%llu | kmer=0x%016llx | csum=0x%016llx\n",
               n, ms_s, phase_bio_ctrl_backend_name(), threads, ms_v, gbps,
               ms_s / ms_v, parity_ok ? "EXACT" : "FAIL",
               st_v.gc_fraction,
               (unsigned long long)st_v.count_cpg,
               (unsigned long long)st_v.kmer_xor_hash,
               (unsigned long long)cs_v);
        (void)cs_s;
        phase_aligned_free64(seq);
        if (!parity_ok) {
            return 1;
        }
    }

    /* Benchmark C: Q = 20 (1,048,576 complex f64) x 20 gate layers */
    {
        const size_t q = 20;
        const size_t dim = (size_t)1ULL << q;
        const size_t ng = 20;
        phase_quantum_state_t base, work_s, work_v;
        phase_cphase_gate_t gates[20];
        init_quantum(&base, q, 0xC3D4E5F6ULL);
        init_quantum(&work_s, q, 0xC3D4E5F6ULL);
        init_quantum(&work_v, q, 0xC3D4E5F6ULL);
        init_gates(gates, ng, q, 0xD4E5F607ULL);

        double ts[5], tv[5];
        for (int r = 0; r < 5; ++r) {
            memcpy(work_s.re, base.re, dim * sizeof(double));
            memcpy(work_s.im, base.im, dim * sizeof(double));
            double t0 = now_ms();
            phase_quantum_cphase_scalar(&work_s, gates, ng);
            ts[r] = now_ms() - t0;

            memcpy(work_v.re, base.re, dim * sizeof(double));
            memcpy(work_v.im, base.im, dim * sizeof(double));
            double t1 = now_ms();
            phase_quantum_cphase_simd(&work_v, gates, ng, threads);
            tv[r] = now_ms() - t1;
        }
        double err = quantum_max_err(&work_s, &work_v);
        uint64_t cs_s = quantum_checksum(&work_s);
        uint64_t cs_v = quantum_checksum(&work_v);
        double ms_s = median5(ts);
        double ms_v = median5(tv);

        printf("[bench] C Quantum CP (Q=%zu, dim=%zu, layers=%zu): scalar=%.3f ms | %s(%dt)=%.3f ms | speedup=%.2fx | max_abs_err=%.3e | csum_s=0x%016llx csum_v=0x%016llx\n",
               q, dim, ng, ms_s, phase_bio_ctrl_backend_name(), threads, ms_v,
               ms_s / ms_v, err,
               (unsigned long long)cs_s, (unsigned long long)cs_v);

        phase_aligned_free64(base.re);
        phase_aligned_free64(base.im);
        phase_aligned_free64(work_s.re);
        phase_aligned_free64(work_s.im);
        phase_aligned_free64(work_v.re);
        phase_aligned_free64(work_v.im);
        if (!(err < 1e-13)) {
            return 1;
        }
    }

    return 0;
}

int main(int argc, char **argv) {
    int skip_bench = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--edge-only") == 0) {
            skip_bench = 1;
        }
    }

    int rc = run_edge_tests();
    if (rc == 0 && !skip_bench) {
        rc = run_benchmarks();
    }

    phase_bio_ctrl_pool_shutdown();
    if (rc == 0) {
        printf("ALL TESTS PASSED\n");
    }
    return rc;
}
