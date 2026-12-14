#define _POSIX_C_SOURCE 200809L
#include "phase_quantum_rt.h"
#include "phase_rt.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double *alloc_aligned_doubles(size_t count) {
    void *p = NULL;
    size_t bytes = count * sizeof(double);
    if (bytes == 0u) bytes = 128u;
    int rc = posix_memalign(&p, 128u, bytes);
    assert(rc == 0 && p != NULL);
    memset(p, 0, bytes);
    return (double *)p;
}

static double det_angle(size_t idx, uint64_t seed) {
    uint64_t s = seed ^ ((uint64_t)idx * 0x9e3779b97f4a7c15ULL);
    uint64_t r = phase_splitmix64(&s);
    double u = (double)(r >> 11u) * 0x1.0p-53;
    return (u * 2.0 - 1.0) * 3.14159265358979323846;
}

/* Independent exact gate-by-gate dense reference matching phase_rt.c semantics */
static void ref_apply_h(double *psi, size_t n_amps, uint32_t q) {
    const double s = 0.70710678118654752440;
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0; base < n_amps; base += stride) {
        for (size_t off = 0; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double r0 = psi[2u * i0], m0 = psi[2u * i0 + 1u];
            double r1 = psi[2u * i1], m1 = psi[2u * i1 + 1u];
            psi[2u * i0]      = s * (r0 + r1);
            psi[2u * i0 + 1u] = s * (m0 + m1);
            psi[2u * i1]      = s * (r0 - r1);
            psi[2u * i1 + 1u] = s * (m0 - m1);
        }
    }
}

static void ref_apply_x(double *psi, size_t n_amps, uint32_t q) {
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0; base < n_amps; base += stride) {
        for (size_t off = 0; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double tr = psi[2u * i0], tm = psi[2u * i0 + 1u];
            psi[2u * i0]      = psi[2u * i1];
            psi[2u * i0 + 1u] = psi[2u * i1 + 1u];
            psi[2u * i1]      = tr;
            psi[2u * i1 + 1u] = tm;
        }
    }
}

static void ref_apply_y(double *psi, size_t n_amps, uint32_t q) {
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0; base < n_amps; base += stride) {
        for (size_t off = 0; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double r0 = psi[2u * i0], m0 = psi[2u * i0 + 1u];
            double r1 = psi[2u * i1], m1 = psi[2u * i1 + 1u];
            /* [[0, -i], [i, 0]] */
            psi[2u * i0]      = m1;
            psi[2u * i0 + 1u] = -r1;
            psi[2u * i1]      = -m0;
            psi[2u * i1 + 1u] = r0;
        }
    }
}

static void ref_apply_z(double *psi, size_t n_amps, uint32_t q) {
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0; base < n_amps; base += stride) {
        for (size_t off = 0; off < step; ++off) {
            size_t i1 = base + off + step;
            psi[2u * i1]      = -psi[2u * i1];
            psi[2u * i1 + 1u] = -psi[2u * i1 + 1u];
        }
    }
}

static void ref_apply_s(double *psi, size_t n_amps, uint32_t q, int dagger) {
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0; base < n_amps; base += stride) {
        for (size_t off = 0; off < step; ++off) {
            size_t i1 = base + off + step;
            double r = psi[2u * i1], m = psi[2u * i1 + 1u];
            if (dagger) {
                psi[2u * i1]      = m;
                psi[2u * i1 + 1u] = -r;
            } else {
                psi[2u * i1]      = -m;
                psi[2u * i1 + 1u] = r;
            }
        }
    }
}

static void ref_apply_ry(double *psi, size_t n_amps, uint32_t q, double theta) {
    const double c = cos(0.5 * theta);
    const double s = sin(0.5 * theta);
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0; base < n_amps; base += stride) {
        for (size_t off = 0; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double r0 = psi[2u * i0], m0 = psi[2u * i0 + 1u];
            double r1 = psi[2u * i1], m1 = psi[2u * i1 + 1u];
            psi[2u * i0]      = c * r0 - s * r1;
            psi[2u * i0 + 1u] = c * m0 - s * m1;
            psi[2u * i1]      = s * r0 + c * r1;
            psi[2u * i1 + 1u] = s * m0 + c * m1;
        }
    }
}

static void ref_apply_rz(double *psi, size_t n_amps, uint32_t q, double theta) {
    const double c = cos(0.5 * theta);
    const double s = sin(0.5 * theta);
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0; base < n_amps; base += stride) {
        for (size_t off = 0; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double r0 = psi[2u * i0], m0 = psi[2u * i0 + 1u];
            double r1 = psi[2u * i1], m1 = psi[2u * i1 + 1u];
            psi[2u * i0]      = c * r0 + s * m0;
            psi[2u * i0 + 1u] = c * m0 - s * r0;
            psi[2u * i1]      = c * r1 - s * m1;
            psi[2u * i1 + 1u] = c * m1 + s * r1;
        }
    }
}

static void ref_apply_rx(double *psi, size_t n_amps, uint32_t q, double theta) {
    const double c = cos(0.5 * theta);
    const double s = sin(0.5 * theta);
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    for (size_t base = 0; base < n_amps; base += stride) {
        for (size_t off = 0; off < step; ++off) {
            size_t i0 = base + off;
            size_t i1 = i0 + step;
            double r0 = psi[2u * i0], m0 = psi[2u * i0 + 1u];
            double r1 = psi[2u * i1], m1 = psi[2u * i1 + 1u];
            psi[2u * i0]      = c * r0 + s * m1;
            psi[2u * i0 + 1u] = c * m0 - s * r1;
            psi[2u * i1]      = c * r1 + s * m0;
            psi[2u * i1 + 1u] = c * m1 - s * r0;
        }
    }
}

static void ref_apply_cnot(double *psi, size_t n_amps, uint32_t ctrl, uint32_t targ) {
    const size_t cm = (size_t)1u << ctrl;
    const size_t tm = (size_t)1u << targ;
    for (size_t i = 0; i < n_amps; ++i) {
        if ((i & cm) != 0u && (i & tm) == 0u) {
            size_t j = i | tm;
            double tr = psi[2u * i], tm_im = psi[2u * i + 1u];
            psi[2u * i]      = psi[2u * j];
            psi[2u * i + 1u] = psi[2u * j + 1u];
            psi[2u * j]      = tr;
            psi[2u * j + 1u] = tm_im;
        }
    }
}

static void ref_apply_cz(double *psi, size_t n_amps, uint32_t a, uint32_t b) {
    const size_t m = ((size_t)1u << a) | ((size_t)1u << b);
    for (size_t i = 0; i < n_amps; ++i) {
        if ((i & m) == m) {
            psi[2u * i]      = -psi[2u * i];
            psi[2u * i + 1u] = -psi[2u * i + 1u];
        }
    }
}

static void ref_apply_swap(double *psi, size_t n_amps, uint32_t a, uint32_t b) {
    const size_t ma = (size_t)1u << a;
    const size_t mb = (size_t)1u << b;
    for (size_t i = 0; i < n_amps; ++i) {
        if ((i & ma) == 0u && (i & mb) != 0u) {
            size_t j = (i | ma) & ~mb;
            double tr = psi[2u * i], tm = psi[2u * i + 1u];
            psi[2u * i]      = psi[2u * j];
            psi[2u * i + 1u] = psi[2u * j + 1u];
            psi[2u * j]      = tr;
            psi[2u * j + 1u] = tm;
        }
    }
}

static double psi_exp_zz(const double *psi, size_t n_amps, uint32_t q0, uint32_t q1) {
    double acc = 0.0;
    for (size_t i = 0; i < n_amps; ++i) {
        uint32_t b0 = (uint32_t)((i >> q0) & 1u);
        uint32_t b1 = (uint32_t)((i >> q1) & 1u);
        double sign = (b0 == b1) ? 1.0 : -1.0;
        double re = psi[2u * i], im = psi[2u * i + 1u];
        acc += sign * (re * re + im * im);
    }
    return acc;
}

static void run_rt_vqe(phase_qreg_t *qr, uint32_t n_qubits, uint32_t layers, const double *angles) {
    if (layers == 0u) {
        for (uint32_t q = 0; q < n_qubits; ++q) {
            phase_qreg_h(qr, q);
        }
        return;
    }
    size_t aidx = 0u;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t q = 0; q < n_qubits; ++q) {
            if (l == 0u) phase_qreg_h(qr, q);
            phase_qreg_ry(qr, q, angles[aidx++]);
            phase_qreg_rz(qr, q, angles[aidx++]);
            phase_qreg_rx(qr, q, angles[aidx++]);
        }
        for (uint32_t q = 0; q + 1u < n_qubits; ++q) {
            phase_qreg_cnot(qr, q, q + 1u);
        }
    }
}

static void run_ref_vqe(double *psi, uint32_t n_qubits, uint32_t layers, const double *angles) {
    const size_t n_amps = (size_t)1u << n_qubits;
    if (layers == 0u) {
        for (uint32_t q = 0; q < n_qubits; ++q) {
            ref_apply_h(psi, n_amps, q);
        }
        return;
    }
    size_t aidx = 0u;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t q = 0; q < n_qubits; ++q) {
            if (l == 0u) ref_apply_h(psi, n_amps, q);
            ref_apply_ry(psi, n_amps, q, angles[aidx++]);
            ref_apply_rz(psi, n_amps, q, angles[aidx++]);
            ref_apply_rx(psi, n_amps, q, angles[aidx++]);
        }
        for (uint32_t q = 0; q + 1u < n_qubits; ++q) {
            ref_apply_cnot(psi, n_amps, q, q + 1u);
        }
    }
}

static void test_v4_fused_perm_small_and_edge_cases(void) {
    phase_qreg_pool_t *pool = phase_qreg_pool_create(14u, 16u);
    assert(pool != NULL);
    assert(phase_qreg_pool_create(25u, 16u) == NULL);

    for (uint32_t n = 1u; n <= 13u; ++n) {
        const size_t n_amps = (size_t)1u << n;
        double *psi = alloc_aligned_doubles(2u * n_amps);
        double *tmp = alloc_aligned_doubles(2u * n_amps);
        double *ref = alloc_aligned_doubles(2u * n_amps);

        for (uint32_t layers = 0u; layers <= 3u; ++layers) {
            size_t n_ang = (size_t)layers * n * 3u;
            double *angles = n_ang ? (double *)malloc(n_ang * sizeof(double)) : NULL;
            for (size_t i = 0; i < n_ang; ++i) {
                angles[i] = det_angle(i, 1000u + n * 31u + layers);
            }

            for (int use_gcd = 0; use_gcd <= 1; ++use_gcd) {
                memset(psi, 0, 2u * n_amps * sizeof(double));
                memset(tmp, 0, 2u * n_amps * sizeof(double));
                memset(ref, 0, 2u * n_amps * sizeof(double));
                psi[0] = 1.0;
                ref[0] = 1.0;

                phase_qreg_v4_fused_perm_pooled(psi, tmp, n, layers, angles, use_gcd, pool);
                run_ref_vqe(ref, n, layers, angles);

                double max_err = 0.0;
                for (size_t i = 0; i < 2u * n_amps; ++i) {
                    double d = fabs(psi[i] - ref[i]);
                    if (d > max_err) max_err = d;
                }
                assert(max_err < 1e-13);

                if (n >= 2u) {
                    phase_qreg_t *qr = phase_qreg_new(n);
                    run_rt_vqe(qr, n, layers, angles);
                    double zz_rt = phase_qreg_exp_zz(qr, 0u, n - 1u);
                    double zz_v4 = psi_exp_zz(psi, n_amps, 0u, n - 1u);
                    assert(fabs(zz_rt - zz_v4) < 1e-13);
                    phase_qreg_free(qr);
                }
            }
            free(angles);
        }

        free(psi);
        free(tmp);
        free(ref);
    }

    phase_qreg_pool_destroy(pool);
}

static void test_v4_fused_perm_n20_6layer_vqe(void) {
    const uint32_t n = 20u;
    const uint32_t layers = 6u;
    const size_t n_amps = (size_t)1u << n;
    const size_t n_ang = (size_t)layers * n * 3u;

    double *angles = (double *)malloc(n_ang * sizeof(double));
    assert(angles != NULL);
    for (size_t i = 0; i < n_ang; ++i) {
        angles[i] = det_angle(i, 20260414ULL);
    }

    double *psi = alloc_aligned_doubles(2u * n_amps);
    double *tmp = alloc_aligned_doubles(2u * n_amps);
    psi[0] = 1.0;

    uint64_t t0 = phase_now_ns();
    phase_qreg_v4_fused_perm(psi, tmp, n, layers, angles, 1);
    uint64_t t1 = phase_now_ns();

    /* Cross-check against phase_rt.c phase_qreg_* */
    phase_qreg_t *qr = phase_qreg_new(n);
    run_rt_vqe(qr, n, layers, angles);

    double zz_0_1_rt = phase_qreg_exp_zz(qr, 0u, 1u);
    double zz_9_10_rt = phase_qreg_exp_zz(qr, 9u, 10u);
    double zz_0_19_rt = phase_qreg_exp_zz(qr, 0u, 19u);
    phase_qreg_free(qr);

    double zz_0_1_v4 = psi_exp_zz(psi, n_amps, 0u, 1u);
    double zz_9_10_v4 = psi_exp_zz(psi, n_amps, 9u, 10u);
    double zz_0_19_v4 = psi_exp_zz(psi, n_amps, 0u, 19u);

    assert(fabs(zz_0_1_rt - zz_0_1_v4) < 1e-13);
    assert(fabs(zz_9_10_rt - zz_9_10_v4) < 1e-13);
    assert(fabs(zz_0_19_rt - zz_0_19_v4) < 1e-13);

    /* Also verify exact amplitude-by-amplitude match < 1e-13 vs gate-by-gate reference */
    double *ref = tmp;
    memset(ref, 0, 2u * n_amps * sizeof(double));
    ref[0] = 1.0;
    run_ref_vqe(ref, n, layers, angles);

    double max_amp_err = 0.0;
    double norm2 = 0.0;
    for (size_t i = 0; i < n_amps; ++i) {
        double dr = psi[2u * i] - ref[2u * i];
        double di = psi[2u * i + 1u] - ref[2u * i + 1u];
        double err = sqrt(dr * dr + di * di);
        if (err > max_amp_err) max_amp_err = err;
        norm2 += psi[2u * i] * psi[2u * i] + psi[2u * i + 1u] * psi[2u * i + 1u];
    }
    assert(max_amp_err < 1e-13);
    assert(fabs(norm2 - 1.0) < 1e-12);

    printf("  N=20 6-layer VQE FCMA v4: %.2f ms, max_amp_err=%.2e, zz_err=%.2e (PASS)\n",
           (double)(t1 - t0) / 1e6, max_amp_err, fabs(zz_0_19_rt - zz_0_19_v4));

    free(psi);
    free(tmp);
    free(angles);
}

typedef struct {
    uint32_t n;
    uint32_t layers;
    int passed;
} small_stack_arg_t;

static void *small_stack_worker(void *raw) {
    small_stack_arg_t *arg = (small_stack_arg_t *)raw;
    const size_t n_amps = (size_t)1u << arg->n;
    const size_t n_ang = (size_t)arg->layers * arg->n * 3u;
    double *angles = (double *)malloc(n_ang * sizeof(double));
    double *psi = alloc_aligned_doubles(2u * n_amps);
    double *tmp = alloc_aligned_doubles(2u * n_amps);
    for (size_t i = 0; i < n_ang; ++i) {
        angles[i] = det_angle(i, 7777u);
    }
    psi[0] = 1.0;

    /* max_slots = 1 forces concurrent GCD workers into heap fallback cleanly */
    phase_qreg_pool_t *pool = phase_qreg_pool_create(arg->n, 1u);
    assert(pool != NULL);
    phase_qreg_v4_fused_perm_pooled(psi, tmp, arg->n, arg->layers, angles, 1, pool);
    phase_qreg_pool_destroy(pool);

    double norm2 = 0.0;
    for (size_t i = 0; i < n_amps; ++i) {
        norm2 += psi[2u * i] * psi[2u * i] + psi[2u * i + 1u] * psi[2u * i + 1u];
    }
    assert(fabs(norm2 - 1.0) < 1e-12);

    free(psi);
    free(tmp);
    free(angles);
    arg->passed = 1;
    return NULL;
}

static void test_v4_64k_pthread_stack_oversub(void) {
    pthread_attr_t attr;
    assert(pthread_attr_init(&attr) == 0);
    assert(pthread_attr_setstacksize(&attr, 65536u) == 0);

    small_stack_arg_t arg = { 16u, 2u, 0 };
    pthread_t th;
    assert(pthread_create(&th, &attr, small_stack_worker, &arg) == 0);
    assert(pthread_join(th, NULL) == 0);
    pthread_attr_destroy(&attr);
    assert(arg.passed == 1);
}

static uint64_t next_u64(uint64_t *s) {
    return phase_splitmix64(s);
}

static void test_clifford_exact_vs_dense_statevector(void) {
    for (uint32_t n = 1u; n <= 7u; ++n) {
        const size_t dim = (size_t)1u << n;
        uint64_t rng = 9000ULL + (uint64_t)n * 137ULL;
        double *psi = alloc_aligned_doubles(2u * dim);

        for (int trial = 0; trial < 8; ++trial) {
            phase_clifford_t *tab = phase_clifford_new(n);
            assert(tab != NULL);
            memset(psi, 0, 2u * dim * sizeof(double));
            psi[0] = 1.0;

            for (int step = 0; step < 35; ++step) {
                uint64_t kind = next_u64(&rng) % 9u;
                uint32_t a = (uint32_t)(next_u64(&rng) % n);
                switch (kind) {
                    case 0:
                        phase_clifford_h(tab, a);
                        ref_apply_h(psi, dim, a);
                        break;
                    case 1:
                        phase_clifford_s(tab, a);
                        ref_apply_s(psi, dim, a, 0);
                        break;
                    case 2:
                        phase_clifford_sdg(tab, a);
                        ref_apply_s(psi, dim, a, 1);
                        break;
                    case 3:
                        phase_clifford_x(tab, a);
                        ref_apply_x(psi, dim, a);
                        break;
                    case 4:
                        phase_clifford_y(tab, a);
                        ref_apply_y(psi, dim, a);
                        break;
                    case 5:
                        phase_clifford_z(tab, a);
                        ref_apply_z(psi, dim, a);
                        break;
                    case 6:
                        if (n >= 2u) {
                            uint32_t b = (uint32_t)(next_u64(&rng) % (n - 1u));
                            if (b >= a) b += 1u;
                            phase_clifford_cnot(tab, a, b);
                            ref_apply_cnot(psi, dim, a, b);
                        }
                        break;
                    case 7:
                        if (n >= 2u) {
                            uint32_t b = (uint32_t)(next_u64(&rng) % (n - 1u));
                            if (b >= a) b += 1u;
                            phase_clifford_cz(tab, a, b);
                            ref_apply_cz(psi, dim, a, b);
                        }
                        break;
                    default:
                        if (n >= 2u) {
                            uint32_t b = (uint32_t)(next_u64(&rng) % (n - 1u));
                            if (b >= a) b += 1u;
                            phase_clifford_swap(tab, a, b);
                            ref_apply_swap(psi, dim, a, b);
                        }
                        break;
                }

                if (step % 7 == 6) {
                    for (uint32_t q = 0; q < n; ++q) {
                        double p1 = 0.0;
                        for (size_t i = 0; i < dim; ++i) {
                            if (((i >> q) & 1u) != 0u) {
                                double re = psi[2u * i], im = psi[2u * i + 1u];
                                p1 += re * re + im * im;
                            }
                        }
                        double dense_ez = 1.0 - 2.0 * p1;
                        double tab_ez = (double)phase_clifford_expect_z(tab, q);
                        assert(fabs(dense_ez - tab_ez) < 1e-10);
                    }

                    double p1 = 0.0;
                    for (size_t i = 0; i < dim; ++i) {
                        if (((i >> a) & 1u) != 0u) {
                            double re = psi[2u * i], im = psi[2u * i + 1u];
                            p1 += re * re + im * im;
                        }
                    }
                    bool forced = (next_u64(&rng) & 1ULL) != 0ULL;
                    bool det = false;
                    bool outcome = phase_clifford_measure_z_forced(tab, a, forced, &det);
                    if (p1 < 1e-10) {
                        assert(det && !outcome);
                    } else if (fabs(1.0 - p1) < 1e-10) {
                        assert(det && outcome);
                    } else {
                        assert(!det && outcome == forced);
                        double norm2 = 0.0;
                        for (size_t i = 0; i < dim; ++i) {
                            bool bit = ((i >> a) & 1u) != 0u;
                            if (bit != outcome) {
                                psi[2u * i] = 0.0;
                                psi[2u * i + 1u] = 0.0;
                            } else {
                                norm2 += psi[2u * i] * psi[2u * i] + psi[2u * i + 1u] * psi[2u * i + 1u];
                            }
                        }
                        double inv = 1.0 / sqrt(norm2);
                        for (size_t i = 0; i < dim; ++i) {
                            psi[2u * i] *= inv;
                            psi[2u * i + 1u] *= inv;
                        }
                    }
                }
            }
            phase_clifford_free(tab);
        }
        free(psi);
    }
}

static void test_clifford_multiword_and_ghz_1000(void) {
    const uint32_t widths[] = { 32u, 33u, 64u, 65u, 129u, 256u };
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); ++wi) {
        uint32_t n = widths[wi];
        phase_clifford_t *tab = phase_clifford_new(n);
        uint64_t rng = 0xBEEFULL + (uint64_t)n * 97ULL;
        for (uint32_t k = 0; k < 4u * n; ++k) {
            uint32_t a = (uint32_t)(next_u64(&rng) % n);
            uint32_t b = (uint32_t)(next_u64(&rng) % (n - 1u));
            if (b >= a) b += 1u;
            switch (next_u64(&rng) % 9u) {
                case 0: phase_clifford_h(tab, a); break;
                case 1: phase_clifford_s(tab, a); break;
                case 2: phase_clifford_sdg(tab, a); break;
                case 3: phase_clifford_x(tab, a); break;
                case 4: phase_clifford_y(tab, a); break;
                case 5: phase_clifford_z(tab, a); break;
                case 6: phase_clifford_cnot(tab, a, b); break;
                case 7: phase_clifford_cz(tab, a, b); break;
                default: phase_clifford_swap(tab, a, b); break;
            }
        }
        for (uint32_t s = 0; s < 16u; ++s) {
            uint32_t q = (s * 7u) % n;
            bool m1 = phase_clifford_measure_z(tab, q, &rng, NULL);
            bool det2 = false;
            bool m2 = phase_clifford_measure_z(tab, q, &rng, &det2);
            assert(det2 && m1 == m2);
            assert(phase_clifford_expect_z(tab, q) == (m1 ? -1 : 1));
        }
        phase_clifford_free(tab);
    }

    /* 1,000-qubit GHZ state */
    const uint32_t n = 1000u;
    phase_clifford_t *ghz = phase_clifford_new(n);
    phase_clifford_h(ghz, 0u);
    for (uint32_t q = 0; q + 1u < n; ++q) {
        phase_clifford_cnot(ghz, q, q + 1u);
    }
    uint64_t rng = 1001ULL;
    bool det0 = true;
    bool m0 = phase_clifford_measure_z(ghz, 0u, &rng, &det0);
    assert(!det0);
    bool det_last = false;
    bool m_last = phase_clifford_measure_z(ghz, n - 1u, &rng, &det_last);
    assert(det_last && m_last == m0);
    phase_clifford_free(ghz);
}

typedef struct {
    int is_z;
    uint32_t anc;
    uint32_t qs[4];
    uint32_t n_qs;
} stab_t;

static size_t build_rotated_surface_code(uint32_t d, stab_t **out_stabs, uint32_t **out_ancs, uint32_t *out_total_q) {
    assert(d >= 3u && (d % 2u) == 1u);
    size_t max_stabs = (size_t)d * d - 1u;
    stab_t *stabs = (stab_t *)calloc(max_stabs, sizeof(stab_t));
    uint32_t *ancs = (uint32_t *)calloc(max_stabs, sizeof(uint32_t));
    size_t count = 0u;
    uint32_t next_anc = d * d;

    for (uint32_t r = 0; r + 1u < d; ++r) {
        for (uint32_t c = 0; c + 1u < d; ++c) {
            stabs[count].is_z = (((r + c) % 2u) == 0u) ? 1 : 0;
            stabs[count].anc = next_anc;
            stabs[count].qs[0] = r * d + c;
            stabs[count].qs[1] = r * d + (c + 1u);
            stabs[count].qs[2] = (r + 1u) * d + c;
            stabs[count].qs[3] = (r + 1u) * d + (c + 1u);
            stabs[count].n_qs = 4u;
            ancs[count] = next_anc;
            ++count;
            ++next_anc;
        }
    }
    uint32_t br = (d - 1u) * d;
    for (uint32_t c = 0; c + 1u < d; c += 2u) {
        stabs[count].is_z = 1;
        stabs[count].anc = next_anc;
        stabs[count].qs[0] = c + 1u;
        stabs[count].qs[1] = c + 2u;
        stabs[count].n_qs = 2u;
        ancs[count] = next_anc;
        ++count;
        ++next_anc;

        stabs[count].is_z = 1;
        stabs[count].anc = next_anc;
        stabs[count].qs[0] = br + c;
        stabs[count].qs[1] = br + c + 1u;
        stabs[count].n_qs = 2u;
        ancs[count] = next_anc;
        ++count;
        ++next_anc;
    }
    for (uint32_t r = 0; r + 1u < d; r += 2u) {
        stabs[count].is_z = 0;
        stabs[count].anc = next_anc;
        stabs[count].qs[0] = r * d;
        stabs[count].qs[1] = (r + 1u) * d;
        stabs[count].n_qs = 2u;
        ancs[count] = next_anc;
        ++count;
        ++next_anc;

        stabs[count].is_z = 0;
        stabs[count].anc = next_anc;
        stabs[count].qs[0] = (r + 1u) * d + (d - 1u);
        stabs[count].qs[1] = (r + 2u) * d + (d - 1u);
        stabs[count].n_qs = 2u;
        ancs[count] = next_anc;
        ++count;
        ++next_anc;
    }
    assert(count == max_stabs);
    *out_stabs = stabs;
    *out_ancs = ancs;
    *out_total_q = next_anc;
    return count;
}

static void run_surface_code_round(
    phase_clifford_t *tab,
    const stab_t *stabs,
    const uint32_t *ancs,
    size_t n_stabs,
    uint64_t *rng,
    uint8_t *out_syn
) {
    for (size_t i = 0; i < n_stabs; ++i) {
        const stab_t *s = &stabs[i];
        if (s->is_z) {
            for (uint32_t k = 0; k < s->n_qs; ++k) {
                phase_clifford_cnot(tab, s->qs[k], s->anc);
            }
        } else {
            phase_clifford_h(tab, s->anc);
            for (uint32_t k = 0; k < s->n_qs; ++k) {
                phase_clifford_cnot(tab, s->anc, s->qs[k]);
            }
            phase_clifford_h(tab, s->anc);
        }
    }
    (void)phase_clifford_sample_syndrome(tab, ancs, n_stabs, rng, out_syn, true);
}

static void test_surface_code_qec_d3_d5_d23(void) {
    /* 1. d=3 exact cross-check against phase_rt.c dense statevector + exhaustive X/Z errors on d=3, d=5 */
    for (uint32_t di = 0; di < 2u; ++di) {
        uint32_t d = (di == 0u) ? 3u : 5u;
        stab_t *stabs = NULL;
        uint32_t *ancs = NULL;
        uint32_t n_tot = 0u;
        size_t n_stabs = build_rotated_surface_code(d, &stabs, &ancs, &n_tot);

        phase_clifford_t *tab = phase_clifford_new(n_tot);
        uint8_t *prev_syn = (uint8_t *)calloc(n_stabs, 1u);
        uint8_t *cur_syn = (uint8_t *)calloc(n_stabs, 1u);
        uint64_t rng = 3000ULL + d;

        run_surface_code_round(tab, stabs, ancs, n_stabs, &rng, prev_syn);

        /* On d=3 (17 qubits), also verify Z-stabilizer ancillas on phase_rt.c dense statevector! */
        if (d == 3u) {
            phase_qreg_t *qr = phase_qreg_new(n_tot);
            uint64_t rt_rng = 3000ULL + d;
            uint8_t *rt_prev = (uint8_t *)calloc(n_stabs, 1u);
            uint8_t *rt_cur = (uint8_t *)calloc(n_stabs, 1u);
            for (size_t i = 0; i < n_stabs; ++i) {
                const stab_t *s = &stabs[i];
                if (s->is_z) {
                    for (uint32_t k = 0; k < s->n_qs; ++k) phase_qreg_cnot(qr, s->qs[k], s->anc);
                } else {
                    phase_qreg_h(qr, s->anc);
                    for (uint32_t k = 0; k < s->n_qs; ++k) phase_qreg_cnot(qr, s->anc, s->qs[k]);
                    phase_qreg_h(qr, s->anc);
                }
                double u01 = (double)(phase_splitmix64(&rt_rng) >> 11u) * 0x1.0p-53;
                bool m = phase_qreg_measure_z(qr, s->anc, u01);
                rt_prev[i] = m ? 1u : 0u;
                if (m) phase_qreg_x(qr, s->anc);
            }
            /* Inject X error on center data qubit 4 and compare syndrome flip vs Clifford */
            phase_qreg_x(qr, 4u);
            phase_clifford_x(tab, 4u);
            run_surface_code_round(tab, stabs, ancs, n_stabs, &rng, cur_syn);
            for (size_t i = 0; i < n_stabs; ++i) {
                const stab_t *s = &stabs[i];
                if (s->is_z) {
                    for (uint32_t k = 0; k < s->n_qs; ++k) phase_qreg_cnot(qr, s->qs[k], s->anc);
                } else {
                    phase_qreg_h(qr, s->anc);
                    for (uint32_t k = 0; k < s->n_qs; ++k) phase_qreg_cnot(qr, s->anc, s->qs[k]);
                    phase_qreg_h(qr, s->anc);
                }
                double u01 = (double)(phase_splitmix64(&rt_rng) >> 11u) * 0x1.0p-53;
                bool m = phase_qreg_measure_z(qr, s->anc, u01);
                rt_cur[i] = m ? 1u : 0u;
                if (m) phase_qreg_x(qr, s->anc);
                assert((prev_syn[i] ^ cur_syn[i]) == (rt_prev[i] ^ rt_cur[i]));
            }
            memcpy(prev_syn, cur_syn, n_stabs);
            free(rt_prev);
            free(rt_cur);
            phase_qreg_free(qr);
        }

        for (uint32_t dq = 0; dq < d * d; ++dq) {
            for (int is_x_err = 0; is_x_err <= 1; ++is_x_err) {
                if (is_x_err) phase_clifford_x(tab, dq);
                else          phase_clifford_z(tab, dq);

                run_surface_code_round(tab, stabs, ancs, n_stabs, &rng, cur_syn);
                size_t flips = 0u;
                for (size_t i = 0; i < n_stabs; ++i) {
                    int contains = 0;
                    for (uint32_t k = 0; k < stabs[i].n_qs; ++k) {
                        if (stabs[i].qs[k] == dq) contains = 1;
                    }
                    int expected = (stabs[i].is_z == is_x_err) && contains;
                    int actual = (prev_syn[i] ^ cur_syn[i]) != 0u;
                    assert(actual == expected);
                    if (actual) ++flips;
                }
                assert(flips >= 1u);
                memcpy(prev_syn, cur_syn, n_stabs);
            }
        }

        free(prev_syn);
        free(cur_syn);
        free(stabs);
        free(ancs);
        phase_clifford_free(tab);
    }

    /* 2. d=23 rotated surface code (1,057 qubits) syndrome cycle */
    {
        const uint32_t d = 23u;
        stab_t *stabs = NULL;
        uint32_t *ancs = NULL;
        uint32_t n_tot = 0u;
        size_t n_stabs = build_rotated_surface_code(d, &stabs, &ancs, &n_tot);
        assert(n_tot == 1057u);
        assert(n_stabs == 528u);

        phase_clifford_t *tab = phase_clifford_new(n_tot);
        uint8_t *base_syn = (uint8_t *)calloc(n_stabs, 1u);
        uint8_t *new_syn = (uint8_t *)calloc(n_stabs, 1u);
        uint64_t rng = 314159ULL;

        run_surface_code_round(tab, stabs, ancs, n_stabs, &rng, base_syn);

        uint32_t x_errs[2] = { (d / 2u) * d + (d / 2u), (d / 3u) * d + (d / 3u) };
        uint32_t z_errs[2] = { (d / 2u) * d + ((d / 2u + 2u) % d), (2u * d / 3u) * d + ((d / 3u + 1u) % d) };

        uint64_t t0 = phase_now_ns();
        for (size_t e = 0; e < 2u; ++e) phase_clifford_x(tab, x_errs[e]);
        for (size_t e = 0; e < 2u; ++e) phase_clifford_z(tab, z_errs[e]);
        run_surface_code_round(tab, stabs, ancs, n_stabs, &rng, new_syn);
        uint64_t t1 = phase_now_ns();

        size_t detected_flips = 0u;
        for (size_t i = 0; i < n_stabs; ++i) {
            const uint32_t *errs = stabs[i].is_z ? x_errs : z_errs;
            size_t parity = 0u;
            for (size_t e = 0; e < 2u; ++e) {
                for (uint32_t k = 0; k < stabs[i].n_qs; ++k) {
                    if (stabs[i].qs[k] == errs[e]) parity ^= 1u;
                }
            }
            int actual = (base_syn[i] ^ new_syn[i]) != 0u;
            assert(actual == (int)parity);
            if (actual) ++detected_flips;
        }
        assert(detected_flips > 0u);
        printf("  d=23 Surface Code (N=%u, %zu stabs): %.2f ms, mem=%.1f KiB, flips=%zu (PASS)\n",
               n_tot, n_stabs, (double)(t1 - t0) / 1e6,
               (double)phase_clifford_memory_bytes(tab) / 1024.0,
               detected_flips);

        free(base_syn);
        free(new_syn);
        free(stabs);
        free(ancs);
        phase_clifford_free(tab);
    }
}

static void test_clifford_null_rng_tls_fallback(void) {
    /* Bug #7 regression: 64 |+> measurements with NULL rng_state must use advancing TLS RNG (~50% ones),
     * NOT reset to a local fallback seed returning 0/64 ones. */
    phase_clifford_t *tab = phase_clifford_new(64u);
    assert(tab != NULL);
    for (uint32_t q = 0u; q < 64u; ++q) {
        phase_clifford_h(tab, q);
    }
    size_t ones_meas = 0u;
    for (uint32_t q = 0u; q < 64u; ++q) {
        bool det = true;
        bool m = phase_clifford_measure_z(tab, q, NULL, &det);
        assert(!det);
        if (m) ++ones_meas;
    }
    assert(ones_meas >= 16u && ones_meas <= 48u);

    /* Also verify phase_clifford_sample_syndrome(..., NULL, ...) on 64 |+> qubits */
    phase_clifford_reset(tab);
    uint32_t ancs[64];
    uint8_t bits[64];
    for (uint32_t q = 0u; q < 64u; ++q) {
        phase_clifford_h(tab, q);
        ancs[q] = q;
    }
    size_t ones_syn = phase_clifford_sample_syndrome(tab, ancs, 64u, NULL, bits, true);
    assert(ones_syn >= 16u && ones_syn <= 48u);
    size_t check_sum = 0u;
    for (uint32_t q = 0u; q < 64u; ++q) {
        check_sum += bits[q];
        assert(phase_clifford_expect_z(tab, q) == 1); /* reset_ancillas=true restored |0> */
    }
    assert(check_sum == ones_syn);
    phase_clifford_free(tab);
}

static void test_sv_fcma_and_hierarchical_walker_vose_sampler(void) {
    /* 1. General ARMv8.3 FCMA statevector parity vs phase_qreg_v4_fused_perm_pooled at N=14 */
    const uint32_t n = 14u;
    const size_t n_amps = (size_t)1u << n;
    double *psi_sv = phase_sv_alloc(n);
    double *psi_v4 = phase_sv_alloc(n);
    double *tmp_v4 = phase_sv_alloc(n);
    assert(psi_sv && psi_v4 && tmp_v4);

    double angles[42];
    for (uint32_t q = 0u; q < n; ++q) {
        angles[3u * q + 0u] = 0.25 + 0.07 * (double)q;
        angles[3u * q + 1u] = -0.31 + 0.05 * (double)q;
        angles[3u * q + 2u] = 0.19 - 0.03 * (double)q;
    }
    phase_qreg_v4_fused_perm_pooled(psi_v4, tmp_v4, n, 1u, angles, 1, NULL);

    for (uint32_t q = 0u; q < n; ++q) {
        phase_sv_apply_h(psi_sv, n, q, 1);
        phase_sv_apply_ry(psi_sv, n, q, angles[3u * q + 0u], 1);
        phase_sv_apply_rz(psi_sv, n, q, angles[3u * q + 1u], 1);
        phase_sv_apply_rx(psi_sv, n, q, angles[3u * q + 2u], 1);
    }
    for (uint32_t q = 0u; q + 1u < n; ++q) {
        phase_sv_apply_cnot(psi_sv, n, q, q + 1u, 1);
    }

    double max_err = 0.0;
    for (size_t i = 0; i < 2u * n_amps; ++i) {
        double d = fabs(psi_sv[i] - psi_v4[i]);
        if (d > max_err) max_err = d;
    }
    assert(max_err < 1e-13);

    /* 2. 2-Level 16-Block Hierarchical Walker-Vose O(1) Sampler statistical equivalence */
    phase_wv_sampler_t *wv = phase_wv_sampler_build_from_psi(psi_sv, n, 1);
    assert(wv != NULL);
    const size_t n_shots = 20000u;
    uint32_t *shots = (uint32_t *)malloc(n_shots * sizeof(uint32_t));
    assert(shots != NULL);
    uint64_t rng = 0xCAFEBABE12345678ULL;
    phase_wv_sampler_draw_batch(wv, n_shots, &rng, shots);

    /* Compare sampled <Z_0 Z_13> against exact phase_sv_exp_zz */
    const double exact_zz = phase_sv_exp_zz(psi_sv, n, 0u, n - 1u);
    double est_zz = 0.0;
    for (size_t s = 0; s < n_shots; ++s) {
        int b0 = (shots[s] >> 0u) & 1;
        int b1 = (shots[s] >> (n - 1u)) & 1;
        est_zz += (b0 == b1) ? 1.0 : -1.0;
    }
    est_zz /= (double)n_shots;
    assert(fabs(est_zz - exact_zz) < 0.04);

    /* 3. Edge case: sparse basis state |0..0> (15 empty blocks in hierarchical mode!) */
    double *psi_zero = phase_sv_alloc(12u);
    assert(psi_zero != NULL);
    phase_wv_sampler_t *wv_zero = phase_wv_sampler_build_from_psi(psi_zero, 12u, 1);
    assert(wv_zero != NULL);
    for (size_t s = 0; s < 100u; ++s) {
        assert(phase_wv_sampler_draw(wv_zero, &rng) == 0u);
    }
    phase_wv_sampler_free(wv_zero);
    phase_wv_sampler_free(NULL);
    phase_sv_free(psi_zero);

    /* 4. Single-level small N=4 Bell state check */
    double *psi_bell = phase_sv_alloc(4u);
    phase_sv_apply_h(psi_bell, 4u, 0u, 0);
    phase_sv_apply_cnot(psi_bell, 4u, 0u, 3u, 0);
    phase_wv_sampler_t *wv_bell = phase_wv_sampler_build_from_psi(psi_bell, 4u, 0);
    assert(wv_bell != NULL);
    size_t c00 = 0u, c11 = 0u;
    for (size_t s = 0; s < 4000u; ++s) {
        uint64_t st = phase_wv_sampler_draw(wv_bell, &rng);
        assert(st == 0u || st == 9u);
        if (st == 0u) ++c00; else ++c11;
    }
    assert(c00 > 1800u && c11 > 1800u);
    phase_wv_sampler_free(wv_bell);
    phase_sv_free(psi_bell);

    /* 5. Clifford reset_z helper */
    phase_clifford_t *ctab = phase_clifford_new(8u);
    phase_clifford_h(ctab, 3u);
    phase_clifford_reset_z(ctab, 3u, &rng);
    assert(phase_clifford_expect_z(ctab, 3u) == 1);
    phase_clifford_free(ctab);

    free(shots);
    phase_wv_sampler_free(wv);
    phase_sv_free(psi_sv);
    phase_sv_free(psi_v4);
    phase_sv_free(tmp_v4);
}

int main(void) {
    printf("Running Phase Quantum Runtime Tests...\n");
    test_v4_fused_perm_small_and_edge_cases();
    printf("  [PASS] v4 fused_perm N=1..13 (layers=0..3, pooled/GCD/rt parity)\n");
    test_v4_fused_perm_n20_6layer_vqe();
    test_v4_64k_pthread_stack_oversub();
    printf("  [PASS] v4 64 KiB pthread stack + max_slots=1 oversubscription fallback\n");
    test_sv_fcma_and_hierarchical_walker_vose_sampler();
    printf("  [PASS] General FCMA statevector + 2-level Hierarchical Walker-Vose O(1) sampler\n");
    test_clifford_exact_vs_dense_statevector();
    printf("  [PASS] Clifford stabilizer tableau N=1..7 exact vs dense statevector\n");
    test_clifford_multiword_and_ghz_1000();
    printf("  [PASS] Clifford multi-word boundaries + N=1000 GHZ\n");
    test_clifford_null_rng_tls_fallback();
    printf("  [PASS] Clifford NULL rng_state TLS fallback (~50%% ones on 64 |+>)\n");
    test_surface_code_qec_d3_d5_d23();
    printf("  [PASS] Surface code QEC d=3, 5, 23 (N=1057)\n");
    printf("All Phase Quantum Runtime tests PASSED.\n");
    return 0;
}
