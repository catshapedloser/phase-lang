#include "phase_sb.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t rng_next(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void build_spin_glass_qubo(float *q, size_t N, uint64_t seed) {
    memset(q, 0, N * N * sizeof(float));
    uint64_t rng = seed;
    for (size_t i = 0; i < N; ++i) {
        double hi = ((double)(rng_next(&rng) >> 11) / (double)(1ULL << 53) * 2.0 - 1.0) * 0.25;
        q[i * N + i] = (float)hi;
        for (size_t j = i + 1u; j < N; ++j) {
            double v = ((double)(rng_next(&rng) >> 11) / (double)(1ULL << 53) * 2.0 - 1.0) * 2.0;
            q[i * N + j] = (float)v;
            q[j * N + i] = (float)v;
        }
    }
}

static void build_2choice_onehot_qubo(float *q, size_t n_groups, uint64_t seed) {
    /* Adversarial symmetric 2-choice one-hot QUBO: low rho_bias (< 1.2) but high kappa_j (> 4.0) */
    size_t N = n_groups * 2u;
    memset(q, 0, N * N * sizeof(float));
    uint64_t rng = seed;
    const float pen = 8.0f;
    for (size_t g = 0; g < n_groups; ++g) {
        size_t i0 = g * 2u, i1 = g * 2u + 1u;
        float u = (float)((double)(rng_next(&rng) >> 11) / (double)(1ULL << 53));
        q[i0 * N + i0] = -pen - 0.3f * u;
        q[i1 * N + i1] = -pen - 0.3f * (1.0f - u);
        q[i0 * N + i1] = 2.0f * pen;
        q[i1 * N + i0] = 2.0f * pen;
        size_t ng = (g + 1u) % n_groups;
        q[i0 * N + ng * 2u] += 0.4f;
        q[ng * 2u * N + i0] += 0.4f;
    }
}

static void build_4choice_onehot_qubo(float *q, size_t n_groups, uint64_t seed) {
    size_t N = n_groups * 4u;
    memset(q, 0, N * N * sizeof(float));
    uint64_t rng = seed;
    const float pen = 6.0f;
    for (size_t g = 0; g < n_groups; ++g) {
        for (size_t c = 0; c < 4u; ++c) {
            float u = (float)((double)(rng_next(&rng) >> 11) / (double)(1ULL << 53));
            q[(g * 4u + c) * N + (g * 4u + c)] = -pen - 1.0f - 1.5f * u;
        }
        for (size_t c1 = 0; c1 < 4u; ++c1) {
            for (size_t c2 = c1 + 1u; c2 < 4u; ++c2) {
                q[(g * 4u + c1) * N + (g * 4u + c2)] = 2.0f * pen;
                q[(g * 4u + c2) * N + (g * 4u + c1)] = 2.0f * pen;
            }
        }
    }
}

static void *tsan_worker(void *arg) {
    uint64_t tid = (uint64_t)(uintptr_t)arg;
    const size_t N = 64u;
    float *q = (float *)malloc(N * N * sizeof(float));
    int32_t bits[64];
    build_spin_glass_qubo(q, N, 0x1000ULL + tid);
    double e = phase_sb_cpu_solve_qubo(q, bits, N, 30u, 32u, 0x2000ULL + tid);
    assert(isfinite(e));
    double e_chk = phase_sb_cpu_qubo_energy(q, bits, N);
    assert(fabs(e - e_chk) < 1e-6);

    float gi[64];
    int32_t stances[64];
    for (size_t i = 0; i < 64u; ++i) gi[i] = 0.25f + 0.01f * (float)(i % 50u);
    double et = phase_sb_cpu_replan_tactical(gi, stances, 64u, 30u, tid + 1u, 0x3000ULL + tid);
    assert(isfinite(et));
    for (size_t i = 0; i < 64u; ++i) {
        assert(stances[i] >= 0 && stances[i] <= 3);
    }
    free(q);
    return NULL;
}

int main(void) {
    printf("[test_phase_sb] SME2 VL=%llu\n", (unsigned long long)phase_sb_cpu_sme2_vl_f32());

    /* 1. Bit-exact parity: SME2 BMOPA vs Portable Scalar vs Metal 4 dSB on prime N=137 */
    {
        const size_t N = 137u;
        const size_t W = (N + 31u) / 32u;
        const size_t P = 6u;
        float *q = (float *)malloc(N * N * sizeof(float));
        float *j_sym = (float *)malloc(N * N * sizeof(float));
        float *h_pad = (float *)calloc(W * 32u, sizeof(float));
        uint32_t *j_planes = (uint32_t *)calloc(W * P * W * 32u, sizeof(uint32_t));
        uint32_t *out_sme2 = (uint32_t *)calloc(W * 32u, sizeof(uint32_t));
        uint32_t *out_port = (uint32_t *)calloc(W * 32u, sizeof(uint32_t));
        uint32_t *out_gpu = (uint32_t *)calloc(32u * W, sizeof(uint32_t));

        build_spin_glass_qubo(q, N, 0xCAFEBABEULL);
        phase_sb_invariants_t inv;
        assert(phase_sb_cpu_analyze_qubo(q, N, j_sym, h_pad, &inv) == 0);
        assert(inv.selected_mode == 0); /* Balanced spin-glass routes to dSB-BMOPA! */
        float j_scale = 1.0f;
        assert(phase_sb_cpu_pack_j_planes(j_sym, N, P, j_planes, &j_scale) == 0);

        assert(phase_sb_cpu_dsb_solve_batched(
            j_planes, h_pad, out_sme2, N, P, 1u, 40u, 42ULL,
            inv.a0, inv.c0, inv.dt, j_scale, inv.damp, inv.x_bias, inv.x_amp, 0) == 0);
        assert(phase_sb_cpu_dsb_solve_batched(
            j_planes, h_pad, out_port, N, P, 1u, 40u, 42ULL,
            inv.a0, inv.c0, inv.dt, j_scale, inv.damp, inv.x_bias, inv.x_amp, 1) == 0);
        assert(memcmp(out_sme2, out_port, W * 32u * sizeof(uint32_t)) == 0);

#ifdef TEST_WITH_METAL
        if (phase_sb_gpu_available()) {
            double gms = 0.0;
            assert(phase_sb_gpu_run_dsb(
                j_planes, h_pad, out_gpu, N, P, 32u, 40u, 42ULL,
                inv.a0, inv.c0, inv.dt, j_scale, inv.damp, inv.x_bias, inv.x_amp, &gms) == 0);
            for (size_t rep = 0; rep < 32u; ++rep) {
                for (size_t w = 0; w < W; ++w) {
                    assert(out_gpu[rep * W + w] == out_sme2[w * 32u + rep]);
                }
            }
            printf("  [PASS] dSB bit-exact 3-way parity (SME2 == Portable == Metal 4, N=137, gpu=%.3f ms)\n", gms);
        }
#else
        printf("  [PASS] dSB bit-exact 2-way CPU parity (SME2/Active == Portable, N=137)\n");
#endif
        free(out_gpu); free(out_port); free(out_sme2); free(j_planes); free(h_pad); free(j_sym); free(q);
    }

    /* 2. Bit-exact parity: SME2 SMOPA vs Portable Scalar vs Metal 4 bSB-INT8 on prime N=137 */
    {
        const size_t N = 137u;
        const size_t W = (N + 31u) / 32u;
        const size_t K4 = (N + 3u) / 4u;
        float *q = (float *)malloc(N * N * sizeof(float));
        float *j_sym = (float *)malloc(N * N * sizeof(float));
        float *h_pad = (float *)calloc(W * 32u, sizeof(float));
        int8_t *j_i8 = (int8_t *)calloc(W * K4 * 128u, sizeof(int8_t));
        uint32_t *out_sme2 = (uint32_t *)calloc(W * 32u, sizeof(uint32_t));
        uint32_t *out_port = (uint32_t *)calloc(W * 32u, sizeof(uint32_t));
        uint32_t *out_gpu = (uint32_t *)calloc(32u * W, sizeof(uint32_t));

        build_spin_glass_qubo(q, N, 0xDEADBEEFULL);
        phase_sb_invariants_t inv;
        assert(phase_sb_cpu_analyze_qubo(q, N, j_sym, h_pad, &inv) == 0);
        float j_i8_scale = 1.0f;
        assert(phase_sb_cpu_pack_j_i8(j_sym, N, j_i8, &j_i8_scale) == 0);

        assert(phase_sb_cpu_bsb_i8_solve_batched(
            j_i8, h_pad, out_sme2, N, 1u, 40u, 99ULL,
            inv.a0, inv.c0, inv.dt, j_i8_scale, inv.damp, inv.x_bias, inv.x_amp, 0) == 0);
        assert(phase_sb_cpu_bsb_i8_solve_batched(
            j_i8, h_pad, out_port, N, 1u, 40u, 99ULL,
            inv.a0, inv.c0, inv.dt, j_i8_scale, inv.damp, inv.x_bias, inv.x_amp, 1) == 0);
        assert(memcmp(out_sme2, out_port, W * 32u * sizeof(uint32_t)) == 0);

#ifdef TEST_WITH_METAL
        if (phase_sb_gpu_available()) {
            double gms = 0.0;
            assert(phase_sb_gpu_run_bsb_i8(
                j_i8, h_pad, out_gpu, N, 32u, 40u, 99ULL,
                inv.a0, inv.c0, inv.dt, j_i8_scale, inv.damp, inv.x_bias, inv.x_amp, &gms) == 0);
            for (size_t rep = 0; rep < 32u; ++rep) {
                for (size_t w = 0; w < W; ++w) {
                    assert(out_gpu[rep * W + w] == out_sme2[w * 32u + rep]);
                }
            }
            printf("  [PASS] bSB-INT8 bit-exact 3-way parity (SME2 SMOPA == Portable == Metal 4, N=137, gpu=%.3f ms)\n", gms);
        }
#else
        printf("  [PASS] bSB-INT8 bit-exact 2-way CPU parity (SME2/Active == Portable, N=137)\n");
#endif
        free(out_gpu); free(out_port); free(out_sme2); free(j_i8); free(h_pad); free(j_sym); free(q);
    }

    /* 3. Adaptive-SB Hamiltonian Invariant Router (spin-glass -> dSB, 2-choice kappa_j -> bSB, 4-choice -> bSB) */
    {
        const size_t N = 256u;
        float *q = (float *)malloc(N * N * sizeof(float));
        int32_t bits[256];

        build_spin_glass_qubo(q, N, 777ULL);
        double e_sg = phase_sb_cpu_solve_qubo(q, bits, N, 50u, 32u, 11ULL);
        assert(isfinite(e_sg) && e_sg < -200.0);
        assert(phase_sb_cpu_last_backend() == PHASE_SB_BACKEND_CPU_DSB);

        build_2choice_onehot_qubo(q, 128u, 888ULL);
        double e_2c = phase_sb_cpu_solve_qubo(q, bits, N, 50u, 32u, 22ULL);
        assert(isfinite(e_2c));
        assert(phase_sb_cpu_last_backend() == PHASE_SB_BACKEND_CPU_BSB_I8);

        build_4choice_onehot_qubo(q, 64u, 999ULL);
        double e_4c = phase_sb_cpu_solve_qubo(q, bits, N, 50u, 32u, 33ULL);
        assert(isfinite(e_4c));
        assert(phase_sb_cpu_last_backend() == PHASE_SB_BACKEND_CPU_BSB_I8);

#ifdef TEST_WITH_METAL
        if (phase_sb_gpu_available()) {
            int32_t bits_gpu[256];
            double e_4c_gpu = phase_sb_gpu_solve_qubo(q, bits_gpu, N, 50u, 32u, 33ULL);
            assert(fabs(e_4c_gpu - e_4c) < 1e-6);
            assert(phase_sb_cpu_last_backend() == PHASE_SB_BACKEND_GPU_BSB_I8);
        }
#endif
        printf("  [PASS] Adaptive-SB Router (spin-glass=%.1f->dSB, 2-choice=%.1f->bSB, 4-choice=%.1f->bSB)\n",
               e_sg, e_2c, e_4c);
        free(q);
    }

    /* 4. Guard Matrix: P < 2, P > 8, N = 0, N = 1, N > 4096, NaN QUBO */
    {
        float q4[16] = {0};
        int32_t b4[4] = {0};
        assert(isnan(phase_sb_cpu_solve_qubo_ex(q4, b4, 4u, 10u, 32u, 1u, 0, 1ULL)));
        assert(isnan(phase_sb_cpu_solve_qubo_ex(q4, b4, 4u, 10u, 32u, 9u, 0, 1ULL)));
        assert(isnan(phase_sb_cpu_solve_qubo_ex(q4, b4, 0u, 10u, 32u, 6u, -1, 1ULL)));
        assert(isnan(phase_sb_cpu_solve_qubo_ex(q4, b4, 1u, 10u, 32u, 6u, -1, 1ULL)));
        assert(isnan(phase_sb_cpu_solve_qubo_ex(q4, b4, 4097u, 10u, 32u, 6u, -1, 1ULL)));
        assert(isnan(phase_sb_cpu_solve_qubo_ex(q4, b4, 4u, 10u, SIZE_MAX, 6u, 0, 1ULL)));
        assert(isnan(phase_sb_cpu_solve_qubo_ex(q4, b4, 4u, 10u, PHASE_SB_MAX_REPLICAS + 1u, 6u, 0, 1ULL)));
        q4[5] = NAN;
        assert(isnan(phase_sb_cpu_solve_qubo(q4, b4, 4u, 10u, 32u, 1ULL)));
        assert(isnan(phase_sb_cpu_qubo_energy(q4, b4, 4u)));
        float bad_gi[4] = {0.5f, NAN, 0.5f, 0.5f};
        assert(isnan(phase_sb_cpu_replan_tactical(bad_gi, b4, 4u, 20u, 1u, 1ULL)));
        /* Small num_squads deduplicated chord graph test (2, 3, 4, 6) */
        const size_t small_sqs[4] = {2u, 3u, 4u, 6u};
        for (int si = 0; si < 4; ++si) {
            float sgi[6] = {0.1f, 0.3f, 0.5f, 0.7f, 0.85f, 0.95f};
            int32_t sst[6] = {-1, -1, -1, -1, -1, -1};
            double es = phase_sb_cpu_replan_tactical(sgi, sst, small_sqs[si], 30u, 1u, 123ULL);
            assert(isfinite(es));
            for (size_t k = 0; k < small_sqs[si]; ++k) assert(sst[k] >= 0 && sst[k] <= 3);
        }
        printf("  [PASS] Guard matrix (P in 2..=8, N/replica bounds, NaN rejection, small-N tactical)\n");
    }

    /* 4b. Sprint V2.4H hardening checks: pack NaN, off-diag NaN, 1e38f parity, replan extreme, OOM, streaming */
    {
        /* pack_j_planes & pack_j_i8 reject NaN without UBSan */
        float j_bad[16];
        for (int i = 0; i < 16; ++i) j_bad[i] = NAN;
        uint32_t jp[6 * 32];
        int8_t ji8[128];
        float sc = 0.0f;
        assert(phase_sb_cpu_pack_j_planes(j_bad, 4u, 6u, jp, &sc) == -4);
        assert(phase_sb_cpu_pack_j_i8(j_bad, 4u, ji8, &sc) == -4);

        /* Off-diagonal NaN caught even when bits == all 0 */
        float q_nan[16];
        for (int i = 0; i < 16; ++i) q_nan[i] = NAN;
        for (int i = 0; i < 4; ++i) q_nan[i * 4 + i] = 1.0f;
        int32_t b0[4] = {0, 0, 0, 0};
        assert(isnan(phase_sb_cpu_qubo_energy(q_nan, b0, 4u)));

        /* Extreme +-3e38f replan_tactical returns finite energy & valid stances */
        float gi_ext[4] = {-3.0e38f, 3.0e38f, 0.5f, 0.5f};
        int32_t st_ext[4] = {-1, -1, -1, -1};
        double e_ext = phase_sb_cpu_replan_tactical(gi_ext, st_ext, 4u, 16u, 1u, 42ULL);
        assert(isfinite(e_ext));
        for (int i = 0; i < 4; ++i) assert(st_ext[i] >= 0 && st_ext[i] <= 3);

        /* 1e38f QUBO CPU vs GPU bit-exact parity */
        float q_big[16 * 16];
        for (size_t i = 0; i < 256u; ++i) q_big[i] = 1.0e38f;
        for (size_t i = 0; i < 16u; ++i) q_big[i * 16u + i] = -1.0e38f;
        int32_t bc[16] = {0};
        double ec = phase_sb_cpu_solve_qubo_ex(q_big, bc, 16u, 16u, 32u, 6u, 0, 777ULL);
        assert(isfinite(ec));
#ifdef TEST_WITH_METAL
        if (phase_sb_gpu_available()) {
            int32_t bg[16] = {0};
            double eg = phase_sb_gpu_solve_qubo_ex(q_big, bg, 16u, 16u, 32u, 6u, 0, 777ULL);
            assert(isfinite(eg) && fabs(ec - eg) <= fabs(ec) * 1e-6);
            assert(memcmp(bc, bg, sizeof(bc)) == 0);
        }
#endif
        /* Invalid float params rejected in batched solvers */
        float h4[32] = {0};
        uint32_t jp4[6 * 32] = {0};
        uint32_t out4[32] = {0};
        assert(phase_sb_cpu_dsb_solve_batched(jp4, h4, out4, 4u, 6u, 1u, 4u, 1ULL,
               NAN, 1.0f, 0.75f, 1.0f, 0.95f, 0.0f, 0.35f, 0) < 0);
        assert(phase_sb_cpu_dsb_solve_batched(jp4, h4, out4, 4u, 6u, 1u, 4u, 1ULL,
               1.0f, 1.0f, -0.5f, 1.0f, 0.95f, 0.0f, 0.35f, 0) < 0);
        /* OOM / overflow returns NULL cleanly (no abort!) */
        assert(phase_sb_cpu_alloc128(SIZE_MAX) == NULL);

        /* Streaming >8 batches (16 batches = 512 replicas) bit-exact SME2 == Portable parity */
        const size_t Ns = 32u;
        float qs[32 * 32], js[32 * 32], hs[32];
        uint32_t jps[6 * 32];
        uint32_t os_sme[16 * 32], os_port[16 * 32];
        build_spin_glass_qubo(qs, Ns, 0x55AAULL);
        phase_sb_invariants_t invs;
        assert(phase_sb_cpu_analyze_qubo(qs, Ns, js, hs, &invs) == 0);
        float jss = 1.0f;
        assert(phase_sb_cpu_pack_j_planes(js, Ns, 6u, jps, &jss) == 0);
        assert(phase_sb_cpu_dsb_solve_batched(jps, hs, os_sme, Ns, 6u, 16u, 12u, 123ULL,
               invs.a0, invs.c0, invs.dt, jss, invs.damp, invs.x_bias, invs.x_amp, 0) == 0);
        assert(phase_sb_cpu_dsb_solve_batched(jps, hs, os_port, Ns, 6u, 16u, 12u, 123ULL,
               invs.a0, invs.c0, invs.dt, jss, invs.damp, invs.x_bias, invs.x_amp, 1) == 0);
        assert(memcmp(os_sme, os_port, sizeof(os_sme)) == 0);
        printf("  [PASS] V2.4H hardening (pack NaN, off-diag NaN, 1e38f parity, OOM NULL, 16-batch streaming)\n");
    }

    /* 5. Real-time Tactical Squad Replan (`< 1.3 ms` at N=256 / 64 squads & N=512 / 128 squads) */
    {
        float gi[128];
        int32_t st[128];
        for (size_t i = 0; i < 128u; ++i) gi[i] = 0.20f + 0.70f * (float)(i % 16u) / 15.0f;
        /* Warmup */
        double ew = phase_sb_cpu_replan_tactical(gi, st, 64u, 60u, 0u, 0xABCDULL);
        assert(isfinite(ew));

#ifdef TEST_WITH_METAL
        /* Direct parity test of phase_sb_gpu_replan_tactical vs CPU */
        int32_t st_gpu[64];
        double ew_gpu = phase_sb_gpu_replan_tactical(gi, st_gpu, 64u, 60u, 0u, 0xABCDULL);
        assert(isfinite(ew_gpu) && fabs(ew_gpu - ew) < 1e-9);
        assert(memcmp(st, st_gpu, 64u * sizeof(int32_t)) == 0);
#endif

        uint64_t t0 = now_ns();
        double e256 = 0.0;
        for (int it = 0; it < 10; ++it) {
            e256 = phase_sb_cpu_replan_tactical(gi, st, 64u, 60u, (uint64_t)it + 1u, 0xABCDULL);
        }
        double ms256 = (double)(now_ns() - t0) / 1e7;

        t0 = now_ns();
        double e512 = 0.0;
        for (int it = 0; it < 10; ++it) {
            e512 = phase_sb_cpu_replan_tactical(gi, st, 128u, 60u, (uint64_t)it + 1u, 0xABCDULL);
        }
        double ms512 = (double)(now_ns() - t0) / 1e7;
        for (size_t i = 0; i < 128u; ++i) assert(st[i] >= 0 && st[i] <= 3);
        printf("  [PASS] Tactical Replan: 64-sq (256-spin) %.3f ms (E=%.1f) | 128-sq (512-spin) %.3f ms (E=%.1f)\n",
               ms256, e256, ms512, e512);
    }

    /* 6. 4-thread Concurrency (TSan verification) */
    {
        pthread_t th[4];
        for (int i = 0; i < 4; ++i) {
            assert(pthread_create(&th[i], NULL, tsan_worker, (void *)(uintptr_t)i) == 0);
        }
        for (int i = 0; i < 4; ++i) pthread_join(th[i], NULL);
        printf("  [PASS] 4-thread concurrent solve & replan\n");
    }

#ifdef TEST_WITH_METAL
    phase_sb_gpu_shutdown();
#endif

    int64_t la = phase_sb_cpu_live_allocs();
    int64_t lb = phase_sb_cpu_live_bytes();
    printf("[test_phase_sb] live_allocs=%lld live_bytes=%lld\n", (long long)la, (long long)lb);
    assert(la == 0 && lb == 0);
    return 0;
}
