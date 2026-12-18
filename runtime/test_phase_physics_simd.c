#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_physics_simd.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * Deterministic PRNG & High-Resolution Timer
 * ============================================================================ */

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rand_f32(uint64_t *state, float lo, float hi) {
    uint32_t u = (uint32_t)(splitmix64(state) >> 40); /* 24-bit mantissa */
    float t = (float)u * (1.0f / 16777216.0f);
    return lo + t * (hi - lo);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double median5(double a[5]) {
    double tmp[5];
    memcpy(tmp, a, sizeof(tmp));
    for (int i = 1; i < 5; ++i) {
        double key = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > key) {
            tmp[j + 1] = tmp[j];
            j--;
        }
        tmp[j + 1] = key;
    }
    return tmp[2];
}

/* ============================================================================
 * Scene Seeding Helpers
 * ============================================================================ */

static void seed_scene(
    phase_physics_world_t *w,
    uint32_t n,
    uint64_t seed,
    const phase_physics_config_t *cfg,
    float static_fraction
) {
    uint64_t rng = seed;
    w->count = n;
    for (uint32_t i = 0u; i < n; ++i) {
        float r = rand_f32(&rng, 0.35f, 0.75f);
        w->radius[i] = r;
        w->x[i] = rand_f32(&rng, cfg->box_min[0] + r + 0.5f, cfg->box_max[0] - r - 0.5f);
        w->y[i] = rand_f32(&rng, cfg->box_min[1] + r + 0.5f, cfg->box_max[1] - r - 0.5f);
        w->z[i] = rand_f32(&rng, cfg->box_min[2] + r + 0.5f, cfg->box_max[2] - r - 0.5f);

        int is_static = (rand_f32(&rng, 0.0f, 1.0f) < static_fraction) ? 1 : 0;
        if (is_static) {
            w->inv_mass[i] = 0.0f;
            w->vx[i] = 0.0f;
            w->vy[i] = 0.0f;
            w->vz[i] = 0.0f;
            w->wx[i] = 0.0f;
            w->wy[i] = 0.0f;
            w->wz[i] = 0.0f;
        } else {
            w->inv_mass[i] = rand_f32(&rng, 0.25f, 2.0f);
            w->vx[i] = rand_f32(&rng, -8.0f, 8.0f);
            w->vy[i] = rand_f32(&rng, -4.0f, 8.0f);
            w->vz[i] = rand_f32(&rng, -8.0f, 8.0f);
            w->wx[i] = rand_f32(&rng, -3.0f, 3.0f);
            w->wy[i] = rand_f32(&rng, -3.0f, 3.0f);
            w->wz[i] = rand_f32(&rng, -3.0f, 3.0f);
        }

        /* Unit quaternion */
        float qx = rand_f32(&rng, -1.0f, 1.0f);
        float qy = rand_f32(&rng, -1.0f, 1.0f);
        float qz = rand_f32(&rng, -1.0f, 1.0f);
        float qw = rand_f32(&rng, 0.1f, 1.0f);
        float inv_len = 1.0f / sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
        w->qx[i] = qx * inv_len;
        w->qy[i] = qy * inv_len;
        w->qz[i] = qz * inv_len;
        w->qw[i] = qw * inv_len;
    }
}

/* ============================================================================
 * Unit & Parity Tests
 * ============================================================================ */

static int check_alignment(const phase_physics_world_t *w) {
    const void *ptrs[] = {
        w->x, w->y, w->z, w->vx, w->vy, w->vz, w->inv_mass, w->radius,
        w->qx, w->qy, w->qz, w->qw, w->wx, w->wy, w->wz,
        w->body_hash, w->cell_count, w->cell_offset, w->cell_cursor, w->sorted_ids,
        w->sxyr, w->cell_nonempty, w->hit_flag,
        w->acc_dvx, w->acc_dvy, w->acc_dvz,
        w->acc_dpx, w->acc_dpy, w->acc_dpz,
        w->acc_dwx, w->acc_dwy, w->acc_dwz
    };
    size_t count = sizeof(ptrs) / sizeof(ptrs[0]);
    for (size_t i = 0u; i < count; ++i) {
        if (((uintptr_t)ptrs[i] & 63u) != 0u) {
            fprintf(stderr, "FAIL: pointer %zu is not 64-byte aligned\n", i);
            return 1;
        }
    }
    return 0;
}

static int test_edge_size(uint32_t n, uint32_t ticks) {
    phase_physics_config_t cfg = phase_physics_config_default();
    cfg.box_min[0] = -12.0f; cfg.box_min[1] = 0.0f; cfg.box_min[2] = -12.0f;
    cfg.box_max[0] =  12.0f; cfg.box_max[1] = 24.0f; cfg.box_max[2] =  12.0f;
    cfg.cell_size = 1.6f;

    phase_physics_world_t w_ref, w_simd, w_1t;
    if (phase_physics_world_init(&w_ref, n, 0u) != 0 ||
        phase_physics_world_init(&w_simd, n, 0u) != 0 ||
        phase_physics_world_init(&w_1t, n, 0u) != 0) {
        fprintf(stderr, "FAIL: world init failed for N=%u\n", n);
        return 1;
    }

    if (check_alignment(&w_simd) != 0) {
        return 1;
    }

    seed_scene(&w_ref, n, 0xCAFEBABE0000ULL + (uint64_t)n, &cfg, 0.10f);
    phase_physics_world_copy(&w_simd, &w_ref);
    phase_physics_world_copy(&w_1t, &w_ref);

    phase_physics_config_t cfg_1t = cfg;
    cfg_1t.num_threads = 1u;

    for (uint32_t t = 0u; t < ticks; ++t) {
        phase_physics_step_ref(&w_ref, &cfg);
        phase_physics_step(&w_simd, &cfg);
        phase_physics_step(&w_1t, &cfg_1t);
    }

    float err = phase_physics_max_abs_err(&w_ref, &w_simd);
    uint64_t c_ref = phase_physics_checksum_fnv1a(&w_ref);
    uint64_t c_simd = phase_physics_checksum_fnv1a(&w_simd);
    uint64_t c_1t = phase_physics_checksum_fnv1a(&w_1t);

    int fail = 0;
    if (!(err < 1e-4f)) {
        fprintf(stderr, "FAIL: N=%u max_abs_err=%.6e >= 1e-4\n", n, (double)err);
        fail = 1;
    }
    if (c_simd != c_1t) {
        fprintf(stderr, "FAIL: N=%u MT determinism mismatch (1T=0x%016" PRIx64 ", MT=0x%016" PRIx64 ")\n",
                n, c_1t, c_simd);
        fail = 1;
    }

    printf("[PASS] N=%-5u ticks=%-2u | max_abs_err=%.3e | checksum_simd=0x%016" PRIx64 " | checksum_ref=0x%016" PRIx64 "\n",
           n, ticks, (double)err, c_simd, c_ref);

    phase_physics_world_destroy(&w_ref);
    phase_physics_world_destroy(&w_simd);
    phase_physics_world_destroy(&w_1t);
    return fail;
}

static int test_static_and_boundary_and_headon(void) {
    int fail = 0;

    /* 1. Head-on elastic collision + static body immutability */
    {
        phase_physics_config_t cfg = phase_physics_config_default();
        cfg.dt = 1.0f / 60.0f;
        cfg.gx = 0.0f; cfg.gy = 0.0f; cfg.gz = 0.0f;
        cfg.linear_damping = 0.0f;
        cfg.angular_damping = 0.0f;
        cfg.restitution = 1.0f;
        cfg.friction = 0.0f;
        cfg.cell_size = 2.0f;

        phase_physics_world_t w_ref, w_simd;
        phase_physics_world_init(&w_ref, 3u, 64u);
        phase_physics_world_init(&w_simd, 3u, 64u);
        w_ref.count = 3u;

        /* Body 0: moving +X toward Body 1 */
        w_ref.x[0] = -0.45f; w_ref.y[0] = 5.0f; w_ref.z[0] = 0.0f;
        w_ref.vx[0] = 3.0f;  w_ref.vy[0] = 0.0f; w_ref.vz[0] = 0.0f;
        w_ref.inv_mass[0] = 1.0f; w_ref.radius[0] = 0.5f; w_ref.qw[0] = 1.0f;

        /* Body 1: moving -X toward Body 0 */
        w_ref.x[1] = 0.45f;  w_ref.y[1] = 5.0f; w_ref.z[1] = 0.0f;
        w_ref.vx[1] = -3.0f; w_ref.vy[1] = 0.0f; w_ref.vz[1] = 0.0f;
        w_ref.inv_mass[1] = 1.0f; w_ref.radius[1] = 0.5f; w_ref.qw[1] = 1.0f;

        /* Body 2: static obstacle overlapping with Body 1 on the far side */
        w_ref.x[2] = 1.25f;  w_ref.y[2] = 5.0f; w_ref.z[2] = 0.0f;
        w_ref.vx[2] = 0.0f;  w_ref.vy[2] = 0.0f; w_ref.vz[2] = 0.0f;
        w_ref.inv_mass[2] = 0.0f; w_ref.radius[2] = 0.5f; w_ref.qw[2] = 1.0f;

        phase_physics_world_copy(&w_simd, &w_ref);
        phase_physics_step_ref(&w_ref, &cfg);
        phase_physics_step(&w_simd, &cfg);

        float err = phase_physics_max_abs_err(&w_ref, &w_simd);
        /* Body 0 must reverse to -3.0f; Body 2 (static) must stay at (1.25, 5.0, 0.0) with v=0 */
        if (fabsf(w_simd.vx[0] - (-3.0f)) > 1e-4f ||
            fabsf(w_simd.x[2] - 1.25f) > 1e-6f ||
            fabsf(w_simd.vx[2]) > 1e-6f ||
            !(err < 1e-5f)) {
            fprintf(stderr, "FAIL: head-on/static test vx0=%.4f x2=%.4f vx2=%.4f err=%.3e\n",
                    (double)w_simd.vx[0], (double)w_simd.x[2], (double)w_simd.vx[2], (double)err);
            fail = 1;
        } else {
            printf("[PASS] Head-on elastic + static body (inv_mass=0) | vx0=%.3f | x2=%.3f | max_abs_err=%.3e | checksum=0x%016" PRIx64 "\n",
                   (double)w_simd.vx[0], (double)w_simd.x[2], (double)err, phase_physics_checksum_fnv1a(&w_simd));
        }

        phase_physics_world_destroy(&w_ref);
        phase_physics_world_destroy(&w_simd);
    }

    /* 2. Ground & wall boundary bounce test */
    {
        phase_physics_config_t cfg = phase_physics_config_default();
        cfg.dt = 1.0f / 60.0f;
        cfg.gx = 0.0f; cfg.gy = -10.0f; cfg.gz = 0.0f;
        cfg.linear_damping = 0.0f;
        cfg.restitution = 0.8f;
        cfg.friction = 0.5f;
        cfg.box_min[0] = -10.0f; cfg.box_min[1] = 0.0f; cfg.box_min[2] = -10.0f;
        cfg.box_max[0] =  10.0f; cfg.box_max[1] = 20.0f; cfg.box_max[2] =  10.0f;

        phase_physics_world_t w_ref, w_simd;
        phase_physics_world_init(&w_ref, 16u, 64u);
        phase_physics_world_init(&w_simd, 16u, 64u);
        w_ref.count = 16u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            w_ref.x[i] = -9.4f + (float)i * 1.1f;
            w_ref.y[i] = 0.52f; /* just above ground for radius 0.5 */
            w_ref.z[i] = 0.0f;
            w_ref.vx[i] = 4.0f;
            w_ref.vy[i] = -6.0f;
            w_ref.vz[i] = 2.0f;
            w_ref.inv_mass[i] = 1.0f;
            w_ref.radius[i] = 0.5f;
            w_ref.qw[i] = 1.0f;
        }

        phase_physics_world_copy(&w_simd, &w_ref);
        phase_physics_step_ref(&w_ref, &cfg);
        phase_physics_step(&w_simd, &cfg);

        float err = phase_physics_max_abs_err(&w_ref, &w_simd);
        /* Verify every body bounced upward (vy > 0) and stayed clamped at y >= 0.5 */
        int bounce_ok = 1;
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (w_simd.y[i] < 0.5f - 1e-5f || w_simd.vy[i] <= 0.0f) {
                bounce_ok = 0;
            }
        }
        if (!bounce_ok || !(err < 1e-5f)) {
            fprintf(stderr, "FAIL: boundary bounce test bounce_ok=%d err=%.3e\n", bounce_ok, (double)err);
            fail = 1;
        } else {
            printf("[PASS] Ground/box boundary bounce (N=16) | y0=%.3f vy0=%.3f | max_abs_err=%.3e | checksum=0x%016" PRIx64 "\n",
                   (double)w_simd.y[0], (double)w_simd.vy[0], (double)err, phase_physics_checksum_fnv1a(&w_simd));
        }

        phase_physics_world_destroy(&w_ref);
        phase_physics_world_destroy(&w_simd);
    }

    return fail;
}

/* ============================================================================
 * 5-Run Median Benchmark Harness
 * ============================================================================ */

static int run_benchmark(const char *label, uint32_t n, uint32_t ticks, float box_half_extent) {
    phase_physics_config_t cfg = phase_physics_config_default();
    cfg.box_min[0] = -box_half_extent;
    cfg.box_min[1] = 0.0f;
    cfg.box_min[2] = -box_half_extent;
    cfg.box_max[0] = box_half_extent;
    cfg.box_max[1] = box_half_extent * 2.0f;
    cfg.box_max[2] = box_half_extent;
    cfg.cell_size = 1.6f;

    phase_physics_world_t w_init, w_ref, w_simd;
    if (phase_physics_world_init(&w_init, n, 0u) != 0 ||
        phase_physics_world_init(&w_ref, n, 0u) != 0 ||
        phase_physics_world_init(&w_simd, n, 0u) != 0) {
        fprintf(stderr, "FAIL: benchmark init failed for N=%u\n", n);
        return 1;
    }

    seed_scene(&w_init, n, 0x123456789ABCDEF0ULL ^ (uint64_t)n, &cfg, 0.05f);

    /* Warmup 1 run */
    phase_physics_world_copy(&w_simd, &w_init);
    phase_physics_step(&w_simd, &cfg);

    double ref_times[5];
    double simd_times[5];

    for (int run = 0; run < 5; ++run) {
        phase_physics_world_copy(&w_ref, &w_init);
        double t0 = now_ms();
        for (uint32_t t = 0u; t < ticks; ++t) {
            phase_physics_step_ref(&w_ref, &cfg);
        }
        double t1 = now_ms();
        ref_times[run] = t1 - t0;

        phase_physics_world_copy(&w_simd, &w_init);
        double t2 = now_ms();
        for (uint32_t t = 0u; t < ticks; ++t) {
            phase_physics_step(&w_simd, &cfg);
        }
        double t3 = now_ms();
        simd_times[run] = t3 - t2;
    }

    double med_ref = median5(ref_times);
    double med_simd = median5(simd_times);
    double total_body_steps = (double)n * (double)ticks;
    double msteps_ref = (total_body_steps / (med_ref * 1e-3)) / 1e6;
    double msteps_simd = (total_body_steps / (med_simd * 1e-3)) / 1e6;
    double speedup = med_ref / med_simd;

    float err = phase_physics_max_abs_err(&w_ref, &w_simd);
    uint64_t c_ref = phase_physics_checksum_fnv1a(&w_ref);
    uint64_t c_simd = phase_physics_checksum_fnv1a(&w_simd);

    printf("\n=== BENCHMARK: %s (N=%u x %u ticks, ISA=%s, threads=%u) ===\n",
           label, n, ticks, phase_physics_isa_name(), phase_physics_default_threads());
    printf("  BEFORE (scalar ref)   : %8.3f ms (5-run median) | %7.2f M body-steps/s | checksum=0x%016" PRIx64 "\n",
           med_ref, msteps_ref, c_ref);
    printf("  AFTER  (SIMD+parallel): %8.3f ms (5-run median) | %7.2f M body-steps/s | checksum=0x%016" PRIx64 "\n",
           med_simd, msteps_simd, c_simd);
    printf("  SPEEDUP               : %8.2fx | max_abs_err=%.3e\n", speedup, (double)err);

    int fail = (!(err < 1e-4f)) ? 1 : 0;
    if (fail) {
        fprintf(stderr, "FAIL: benchmark %s parity exceeded 1e-4 (err=%.3e)\n", label, (double)err);
    }

    phase_physics_world_destroy(&w_init);
    phase_physics_world_destroy(&w_ref);
    phase_physics_world_destroy(&w_simd);
    return fail;
}

int main(int argc, char **argv) {
    int run_bench = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--no-bench") == 0) {
            run_bench = 0;
        }
    }

    printf("Phase Language 3D Rigid-Body Physics SIMD Runtime Test Suite\n");
    printf("Active ISA: %s | Default Threads: %u\n\n",
           phase_physics_isa_name(), phase_physics_default_threads());

    int failures = 0;

    /* Edge-case sizes */
    const uint32_t edge_sizes[] = { 1u, 7u, 15u, 16u, 17u, 65u, 1024u };
    for (size_t i = 0u; i < sizeof(edge_sizes) / sizeof(edge_sizes[0]); ++i) {
        failures += test_edge_size(edge_sizes[i], 20u);
    }

    /* Physics behavior tests */
    failures += test_static_and_boundary_and_headon();

    /* 5-run median benchmarks */
    if (run_bench) {
        failures += run_benchmark("Game Engine Medium Scene", 16384u, 60u, 36.0f);
        failures += run_benchmark("Game Engine Large Crowd",  65536u, 20u, 58.0f);
    }

    phase_physics_pool_shutdown();

    if (failures != 0) {
        fprintf(stderr, "\nFAILED with %d error(s).\n", failures);
        return 1;
    }
    printf("\nALL TESTS PASSED.\n");
    return 0;
}
