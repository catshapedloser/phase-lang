#include "phase_tensor_rt.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float det_f32(size_t i, uint64_t seed) {
    uint64_t x = seed ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
    uint64_t r = phase_splitmix64(&x);
    double u = (double)(r >> 11) * 0x1.0p-53;
    return (float)((u * 2.0 - 1.0) * 0.5);
}

static phase_c64_t c64(double re, double im) {
    phase_c64_t z = {re, im};
    return z;
}

static void gate_h(phase_c64_t u[4]) {
    double s = 0.70710678118654752440;
    u[0] = c64(s, 0.0); u[1] = c64(s, 0.0);
    u[2] = c64(s, 0.0); u[3] = c64(-s, 0.0);
}

static void gate_x(phase_c64_t u[4]) {
    u[0] = c64(0.0, 0.0); u[1] = c64(1.0, 0.0);
    u[2] = c64(1.0, 0.0); u[3] = c64(0.0, 0.0);
}

static void gate_z(phase_c64_t u[4]) {
    u[0] = c64(1.0, 0.0); u[1] = c64(0.0, 0.0);
    u[2] = c64(0.0, 0.0); u[3] = c64(-1.0, 0.0);
}

static void gate_ry(double th, phase_c64_t u[4]) {
    double c = cos(0.5 * th), s = sin(0.5 * th);
    u[0] = c64(c, 0.0); u[1] = c64(-s, 0.0);
    u[2] = c64(s, 0.0); u[3] = c64(c, 0.0);
}

static void gate_rz(double th, phase_c64_t u[4]) {
    double c = cos(0.5 * th), s = sin(0.5 * th);
    u[0] = c64(c, -s); u[1] = c64(0.0, 0.0);
    u[2] = c64(0.0, 0.0); u[3] = c64(c, s);
}

static void gate_cnot(phase_c64_t u[16]) {
    memset(u, 0, 16u * sizeof(phase_c64_t));
    u[0 * 4 + 0] = c64(1.0, 0.0);
    u[1 * 4 + 1] = c64(1.0, 0.0);
    u[2 * 4 + 3] = c64(1.0, 0.0);
    u[3 * 4 + 2] = c64(1.0, 0.0);
}

static void test_sgemm_tn_and_qr_svd(void) {
    /* Edge dims */
    phase_tensor_sgemm_tn(0, 0, NULL, NULL, NULL, 0, 8, 8);
    float c_zero[12];
    for (size_t i = 0; i < 12; ++i) c_zero[i] = 99.0f;
    phase_tensor_sgemm_tn(1, 0, NULL, NULL, c_zero, 3, 4, 0);
    for (size_t i = 0; i < 12; ++i) assert(c_zero[i] == 0.0f);

    /* All 4 transpose flags with SME2 sizes */
    const size_t M = 37, N = 41, K = 53;
    for (int ta = 0; ta <= 1; ++ta) {
        for (int tb = 0; tb <= 1; ++tb) {
            size_t a_rows = ta ? K : M, a_cols = ta ? M : K;
            size_t b_rows = tb ? N : K, b_cols = tb ? K : N;
            float *A = (float *)phase_aligned_alloc(128u, a_rows * a_cols * sizeof(float));
            float *B = (float *)phase_aligned_alloc(128u, b_rows * b_cols * sizeof(float));
            float *C = (float *)phase_aligned_alloc(128u, M * N * sizeof(float));
            assert(A && B && C);
            for (size_t i = 0; i < a_rows * a_cols; ++i) A[i] = det_f32(i, 11 + (uint64_t)ta);
            for (size_t i = 0; i < b_rows * b_cols; ++i) B[i] = det_f32(i, 22 + (uint64_t)tb);

            phase_tensor_sgemm_tn(ta, tb, A, B, C, M, N, K);
            float max_err = 0.0f;
            for (size_t i = 0; i < M; ++i) {
                for (size_t j = 0; j < N; ++j) {
                    double acc = 0.0;
                    for (size_t k = 0; k < K; ++k) {
                        double av = ta ? A[k * M + i] : A[i * K + k];
                        double bv = tb ? B[j * K + k] : B[k * N + j];
                        acc += av * bv;
                    }
                    float err = fabsf(C[i * N + j] - (float)acc);
                    if (err > max_err) max_err = err;
                }
            }
            assert(max_err < 1e-4f);
            phase_aligned_free(A);
            phase_aligned_free(B);
            phase_aligned_free(C);
        }
    }

    /* Complex QR & SVD at extreme scales */
    const size_t shapes[4][2] = {{7, 4}, {4, 7}, {1, 5}, {16, 8}};
    const double scales[3] = {1.0, 1e150, 1e-150};
    for (size_t si = 0; si < 4; ++si) {
        size_t m = shapes[si][0], n = shapes[si][1];
        size_t r = m < n ? m : n;
        for (size_t sci = 0; sci < 3; ++sci) {
            double sc = scales[sci];
            phase_c64_t *A = (phase_c64_t *)malloc(m * n * sizeof(phase_c64_t));
            phase_c64_t *Q = (phase_c64_t *)malloc(m * r * sizeof(phase_c64_t));
            phase_c64_t *R = (phase_c64_t *)malloc(r * n * sizeof(phase_c64_t));
            phase_c64_t *U = (phase_c64_t *)malloc(m * r * sizeof(phase_c64_t));
            double *S = (double *)malloc(r * sizeof(double));
            phase_c64_t *Vt = (phase_c64_t *)malloc(r * n * sizeof(phase_c64_t));
            phase_c64_t *rec = (phase_c64_t *)malloc(m * n * sizeof(phase_c64_t));
            assert(A && Q && R && U && S && Vt && rec);

            for (size_t i = 0; i < m * n; ++i) {
                A[i] = c64((((i * 7 + 1) % 13) * 0.2 - 1.0) * sc, (((i * 5 + 3) % 11) * 0.2 - 1.0) * sc);
            }
            assert(phase_tensor_c64_qr(A, m, n, Q, R) == 0);
            phase_tensor_c64_gemm(Q, R, rec, m, n, r);
            double qr_err = 0.0;
            for (size_t i = 0; i < m * n; ++i) {
                double e = hypot(A[i].re - rec[i].re, A[i].im - rec[i].im);
                if (e > qr_err) qr_err = e;
            }
            assert(qr_err / sc < 1e-12);

            assert(phase_tensor_c64_svd(A, m, n, U, S, Vt) == 0);
            double svd_err = 0.0;
            for (size_t i = 0; i < m; ++i) {
                for (size_t j = 0; j < n; ++j) {
                    double re = 0.0, im = 0.0;
                    for (size_t k = 0; k < r; ++k) {
                        phase_c64_t uk = {U[i * r + k].re * S[k], U[i * r + k].im * S[k]};
                        phase_c64_t vk = Vt[k * n + j];
                        re += uk.re * vk.re - uk.im * vk.im;
                        im += uk.re * vk.im + uk.im * vk.re;
                    }
                    double e = hypot(A[i * n + j].re - re, A[i * n + j].im - im);
                    if (e > svd_err) svd_err = e;
                }
            }
            assert(svd_err / sc < 1e-11);

            free(A); free(Q); free(R); free(U); free(S); free(Vt); free(rec);
        }
    }

    /* Regression: Subnormal SVD & QR (1e-318, mixed graded) + Rank-Deficient Unitary U^H U = I */
    {
        /* Subnormal 3x2 matrix */
        phase_c64_t sub_mat[6] = {
            c64(1e-318, -2e-318), c64(3e-318, 1e-318),
            c64(-2e-318, 1e-318), c64(1e-318, -3e-318),
            c64(4e-319, 2e-318), c64(-1e-318, 2e-318)
        };
        phase_c64_t q32[6], r22[4], u32[6], vt22[4], rec32[6];
        double s2[2];
        assert(phase_tensor_c64_qr(sub_mat, 3u, 2u, q32, r22) == 0);
        phase_tensor_c64_gemm(q32, r22, rec32, 3u, 2u, 2u);
        for (size_t i = 0u; i < 6u; ++i) {
            assert(isfinite(q32[i].re) && isfinite(q32[i].im));
            assert(isfinite(rec32[i].re) && isfinite(rec32[i].im));
            assert(hypot(sub_mat[i].re - rec32[i].re, sub_mat[i].im - rec32[i].im) < 1e-322);
        }

        assert(phase_tensor_c64_svd(sub_mat, 3u, 2u, u32, s2, vt22) == 0);
        for (size_t i = 0u; i < 2u; ++i) assert(isfinite(s2[i]) && s2[i] > 0.0);
        for (size_t i = 0u; i < 6u; ++i) assert(isfinite(u32[i].re) && isfinite(u32[i].im));
        for (size_t i = 0u; i < 4u; ++i) assert(isfinite(vt22[i].re) && isfinite(vt22[i].im));

        /* Rank-deficient 4x3 rank-1 matrix -> U^H U == I_3 AND Vt Vt^H == I_3 AND U S Vt == A */
        phase_c64_t rd[12];
        phase_c64_t row_v[3] = {c64(1.0, -0.5), c64(-2.0, 1.0), c64(0.5, 1.5)};
        phase_c64_t col_u[4] = {c64(0.5, 0.2), c64(-1.0, 0.4), c64(0.3, -0.7), c64(0.8, 0.1)};
        for (size_t i = 0u; i < 4u; ++i) {
            for (size_t j = 0u; j < 3u; ++j) {
                rd[i * 3u + j] = c64(
                    col_u[i].re * row_v[j].re - col_u[i].im * row_v[j].im,
                    col_u[i].re * row_v[j].im + col_u[i].im * row_v[j].re
                );
            }
        }
        phase_c64_t urd[12], vtrd[9];
        double srd[3];
        assert(phase_tensor_c64_svd(rd, 4u, 3u, urd, srd, vtrd) == 0);
        assert(srd[0] > 1.0 && srd[1] < 1e-12 && srd[2] < 1e-12);
        for (size_t a = 0u; a < 3u; ++a) {
            for (size_t b = 0u; b < 3u; ++b) {
                double re = 0.0, im = 0.0;
                for (size_t i = 0u; i < 4u; ++i) {
                    phase_c64_t ca = urd[i * 3u + a];
                    phase_c64_t cb = urd[i * 3u + b];
                    re += ca.re * cb.re + ca.im * cb.im;
                    im += ca.re * cb.im - ca.im * cb.re;
                }
                double tgt = (a == b) ? 1.0 : 0.0;
                assert(hypot(re - tgt, im) < 1e-12);
            }
        }

        /* High-condition-number singular values (sigma_1 / sigma_0 = 1e-20):
         * diag(1, -1e-20), diag(1, i*1e-20), and 3x2 [[1,0],[0,0],[0,1e-20]] */
        {
            phase_c64_t d_neg[4] = {c64(1.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0), c64(-1e-20, 0.0)};
            phase_c64_t u2[4], vt2[4];
            double s2d[2];
            assert(phase_tensor_c64_svd(d_neg, 2u, 2u, u2, s2d, vt2) == 0);
            assert(fabs(s2d[0] - 1.0) < 1e-12 && fabs(s2d[1] - 1e-20) < 1e-32);
            /* Reconstruct entry (1,1) = sum_k u2[1,k] * s2d[k] * vt2[k,1] -> must equal -1e-20! */
            phase_c64_t rec11 = c64(0.0, 0.0);
            for (size_t k = 0u; k < 2u; ++k) {
                phase_c64_t uk = {u2[1u * 2u + k].re * s2d[k], u2[1u * 2u + k].im * s2d[k]};
                phase_c64_t vk = vt2[k * 2u + 1u];
                rec11.re += uk.re * vk.re - uk.im * vk.im;
                rec11.im += uk.re * vk.im + uk.im * vk.re;
            }
            assert(hypot(rec11.re - (-1e-20), rec11.im) / 1e-20 < 1e-12);

            phase_c64_t d_imag[4] = {c64(1.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0), c64(0.0, 1e-20)};
            assert(phase_tensor_c64_svd(d_imag, 2u, 2u, u2, s2d, vt2) == 0);
            assert(fabs(s2d[0] - 1.0) < 1e-12 && fabs(s2d[1] - 1e-20) < 1e-32);
            rec11 = c64(0.0, 0.0);
            for (size_t k = 0u; k < 2u; ++k) {
                phase_c64_t uk = {u2[1u * 2u + k].re * s2d[k], u2[1u * 2u + k].im * s2d[k]};
                phase_c64_t vk = vt2[k * 2u + 1u];
                rec11.re += uk.re * vk.re - uk.im * vk.im;
                rec11.im += uk.re * vk.im + uk.im * vk.re;
            }
            assert(hypot(rec11.re, rec11.im - 1e-20) / 1e-20 < 1e-12);

            phase_c64_t m32[6] = {
                c64(1.0, 0.0), c64(0.0, 0.0),
                c64(0.0, 0.0), c64(0.0, 0.0),
                c64(0.0, 0.0), c64(1e-20, 0.0)
            };
            phase_c64_t u32_s[6], vt22_s[4];
            double s32_s[2];
            assert(phase_tensor_c64_svd(m32, 3u, 2u, u32_s, s32_s, vt22_s) == 0);
            assert(fabs(s32_s[0] - 1.0) < 1e-12 && fabs(s32_s[1] - 1e-20) < 1e-32);
            /* Reconstruct entry (2,1) -> must equal 1e-20 */
            phase_c64_t rec21 = c64(0.0, 0.0);
            for (size_t k = 0u; k < 2u; ++k) {
                phase_c64_t uk = {u32_s[2u * 2u + k].re * s32_s[k], u32_s[2u * 2u + k].im * s32_s[k]};
                phase_c64_t vk = vt22_s[k * 2u + 1u];
                rec21.re += uk.re * vk.re - uk.im * vk.im;
                rec21.im += uk.re * vk.im + uk.im * vk.re;
            }
            assert(hypot(rec21.re - 1e-20, rec21.im) / 1e-20 < 1e-12);
        }
    }
    printf("  [PASS] SGEMM_TN + Scale-Safe Complex QR & Jacobi SVD\n");
}

static void apply_dense_1q(phase_c64_t *st, size_t n, size_t q, const phase_c64_t u[4]) {
    size_t len = (size_t)1u << n;
    size_t step = (size_t)1u << q;
    size_t stride = step << 1u;
    for (size_t base = 0; base < len; base += stride) {
        for (size_t off = 0; off < step; ++off) {
            phase_c64_t a0 = st[base + off];
            phase_c64_t a1 = st[base + off + step];
            st[base + off] = c64(
                u[0].re * a0.re - u[0].im * a0.im + u[1].re * a1.re - u[1].im * a1.im,
                u[0].re * a0.im + u[0].im * a0.re + u[1].re * a1.im + u[1].im * a1.re
            );
            st[base + off + step] = c64(
                u[2].re * a0.re - u[2].im * a0.im + u[3].re * a1.re - u[3].im * a1.im,
                u[2].re * a0.im + u[2].im * a0.re + u[3].re * a1.im + u[3].im * a1.re
            );
        }
    }
}

static void apply_dense_cnot(phase_c64_t *st, size_t n, size_t ctrl, size_t targ) {
    size_t len = (size_t)1u << n;
    size_t cm = (size_t)1u << ctrl;
    size_t tm = (size_t)1u << targ;
    for (size_t i = 0; i < len; ++i) {
        if ((i & cm) && !(i & tm)) {
            phase_c64_t tmp = st[i];
            st[i] = st[i | tm];
            st[i | tm] = tmp;
        }
    }
}

static void test_mps_exact_entropy_and_large_n(void) {
    /* 1. 10Q exact dense parity (< 1e-12) + expectation_local + exp_zz(q,q)==+1 */
    const size_t N10 = 10u;
    phase_mps_t *mps = phase_mps_zeros(N10, 64u);
    phase_c64_t *dense = (phase_c64_t *)calloc(1u << N10, sizeof(phase_c64_t));
    assert(mps && dense);
    dense[0] = c64(1.0, 0.0);

    phase_c64_t uh[4], ucnot[16], ux[4], uz[4];
    gate_h(uh);
    gate_x(ux);
    gate_z(uz);
    gate_cnot(ucnot);

    phase_mps_apply_1q(mps, 0u, uh);
    apply_dense_1q(dense, N10, 0u, uh);
    for (size_t q = 0u; q + 1u < N10; ++q) {
        phase_mps_apply_2q_svd(mps, q, ucnot, 64u, 1e-14);
        apply_dense_cnot(dense, N10, q, q + 1u);
    }
    for (size_t layer = 0u; layer < 2u; ++layer) {
        for (size_t q = 0u; q < N10; ++q) {
            phase_c64_t ry[4], rz[4];
            gate_ry(0.31 * (double)(q + 1u) + 0.7 * (double)layer, ry);
            gate_rz(-0.23 * (double)q + 0.41 * (double)layer, rz);
            phase_mps_apply_1q(mps, q, ry);
            phase_mps_apply_1q(mps, q, rz);
            apply_dense_1q(dense, N10, q, ry);
            apply_dense_1q(dense, N10, q, rz);
        }
        for (size_t q = layer % 2u; q + 1u < N10; q += 2u) {
            phase_mps_apply_2q_svd(mps, q, ucnot, 64u, 1e-14);
            apply_dense_cnot(dense, N10, q, q + 1u);
        }
    }

    phase_c64_t *mps_dense = (phase_c64_t *)malloc((1u << N10) * sizeof(phase_c64_t));
    assert(phase_mps_to_dense(mps, mps_dense, 1u << N10) == 0);
    double max_amp_err = 0.0;
    for (size_t i = 0; i < (1u << N10); ++i) {
        double e = hypot(dense[i].re - mps_dense[i].re, dense[i].im - mps_dense[i].im);
        if (e > max_amp_err) max_amp_err = e;
    }
    assert(max_amp_err < 1e-12);

    assert(fabs(phase_mps_exp_zz(mps, 3u, 3u) - 1.0) < 1e-12);
    double z0_mps = phase_mps_expectation_local(mps, 0u, uz);
    double z0_dense = 0.0;
    for (size_t i = 0; i < (1u << N10); ++i) {
        double p = dense[i].re * dense[i].re + dense[i].im * dense[i].im;
        z0_dense += ((i & 1u) ? -1.0 : 1.0) * p;
    }
    assert(fabs(z0_mps - z0_dense) < 1e-12);

    phase_mps_free(mps);
    free(dense);
    free(mps_dense);

    /* 2. Bell-pair entanglement entropy == ln(2) */
    phase_mps_t *bell = phase_mps_zeros(2u, 4u);
    phase_mps_apply_1q(bell, 0u, uh);
    phase_mps_apply_2q_svd(bell, 0u, ucnot, 4u, 1e-14);
    double ent = phase_mps_bond_entropy(bell, 0u);
    assert(fabs(ent - log(2.0)) < 1e-12);
    phase_mps_free(bell);

    /* 3. N=26 GHZ (>= 1000x memory cut vs 1 GiB dense!) + N=64 GHZ */
    phase_mps_t *ghz26 = phase_mps_zeros(26u, 16u);
    phase_mps_apply_1q(ghz26, 0u, uh);
    for (size_t q = 0u; q < 25u; ++q) {
        phase_mps_apply_2q_svd(ghz26, q, ucnot, 16u, 1e-14);
    }
    size_t dense26_bytes = ((size_t)1u << 26u) * 16u; /* 1 GiB */
    size_t mps26_bytes = phase_mps_peak_bytes(ghz26);
    assert(dense26_bytes / mps26_bytes >= 1000u);
    assert(fabs(phase_mps_exp_zz(ghz26, 0u, 25u) - 1.0) < 1e-12);
    assert(phase_mps_truncation_error(ghz26) < 1e-12);
    phase_mps_free(ghz26);

    phase_mps_t *ghz64 = phase_mps_zeros(64u, 16u);
    phase_mps_apply_1q(ghz64, 0u, uh);
    for (size_t q = 0u; q < 63u; ++q) {
        phase_mps_apply_2q_svd(ghz64, q, ucnot, 16u, 1e-14);
    }
    assert(fabs(phase_mps_exp_zz(ghz64, 0u, 63u) - 1.0) < 1e-12);
    phase_mps_free(ghz64);
    printf("  [PASS] Mixed-Canonical MPS (10Q exact <1e-12, Bell entropy, N=26 >1000x mem cut, 64Q GHZ)\n");
}

static void test_mps_vqe_adjoint_ad_and_fallback(void) {
    phase_region_t *reg = phase_region_enter();
    assert(reg != NULL);

    /* 6-qubit parameterized VQE ansatz with Rx, Ry, Rz, CNOT, Rzz */
    const size_t N = 6u;
    double hx[6] = {0.3, -0.2, 0.4, -0.1, 0.25, -0.35};
    double hz[6] = {0.5, 0.1, -0.3, 0.2, -0.4, 0.15};
    double jzz[5] = {0.8, -0.6, 0.7, -0.5, 0.9};
    phase_ising_ham_t ham = {N, hx, hz, jzz};

    phase_vqe_gate_t gates[26];
    size_t ng = 0u;
    gates[ng++] = (phase_vqe_gate_t){PHASE_GATE_H, 0, 0, -1};
    for (size_t q = 0u; q < N; ++q) {
        gates[ng++] = (phase_vqe_gate_t){PHASE_GATE_RY, q, 0, (int32_t)q};
    }
    for (size_t q = 0u; q + 1u < N; ++q) {
        gates[ng++] = (phase_vqe_gate_t){PHASE_GATE_CNOT, q, q + 1u, -1};
    }
    for (size_t q = 0u; q < N; ++q) {
        gates[ng++] = (phase_vqe_gate_t){PHASE_GATE_RZ, q, 0, (int32_t)(N + q)};
    }
    gates[ng++] = (phase_vqe_gate_t){PHASE_GATE_RZZ, 1u, 2u, (int32_t)(2u * N)};
    gates[ng++] = (phase_vqe_gate_t){PHASE_GATE_RX, 3u, 0, (int32_t)(2u * N + 1u)};

    const size_t n_params = 2u * N + 2u;
    double theta[14];
    for (size_t i = 0u; i < n_params; ++i) {
        theta[i] = 0.27 + 0.13 * (double)i;
    }

    phase_mps_ad_result_t res;
    assert(phase_mps_vqe_grad(reg, N, 8u, gates, ng, theta, n_params, &ham, &res) == 0);
    assert(res.chi_lam >= 3u * res.chi_psi);
    assert(!res.fallback_triggered);

    /* Central finite difference verification on EVERY parameter */
    double eps = 1e-5;
    double max_err = 0.0;
    for (size_t p = 0u; p < n_params; ++p) {
        double orig = theta[p];
        phase_mps_ad_result_t rp, rm;
        theta[p] = orig + eps;
        assert(phase_mps_vqe_grad(reg, N, 8u, gates, ng, theta, n_params, &ham, &rp) == 0);
        theta[p] = orig - eps;
        assert(phase_mps_vqe_grad(reg, N, 8u, gates, ng, theta, n_params, &ham, &rm) == 0);
        theta[p] = orig;
        double fd = (rp.energy - rm.energy) / (2.0 * eps);
        double err = fabs(res.grads[p] - fd);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-4);

    /* Test auto-fallback warning/flag when chi_psi=1 forces trunc_err > 1e-4 on N <= 26 */
    phase_vqe_gate_t ent_gates[40];
    size_t neg = 0u;
    for (size_t layer = 0u; layer < 3u; ++layer) {
        for (size_t q = 0u; q < N; ++q) {
            ent_gates[neg++] = (phase_vqe_gate_t){PHASE_GATE_RY, q, 0, (int32_t)q};
        }
        for (size_t q = (layer % 2u); q + 1u < N; q += 2u) {
            ent_gates[neg++] = (phase_vqe_gate_t){PHASE_GATE_CNOT, q, q + 1u, -1};
        }
    }
    phase_mps_ad_result_t fb_res;
    assert(phase_mps_vqe_grad(reg, N, 1u, ent_gates, neg, theta, N, &ham, &fb_res) == 0);
    assert(fb_res.fallback_triggered);
    assert(fb_res.initial_trunc_err > 1e-4);
    assert(fb_res.chi_lam >= 3u * fb_res.chi_psi);
    assert(fb_res.warning[0] != '\0');

    /* Also verify backward lam truncation reporting on deep N=6 circuit at chi_psi=2 (chi_lam=6) */
    phase_vqe_gate_t deep_gates[80];
    size_t ndg = 0u;
    for (size_t layer = 0u; layer < 6u; ++layer) {
        for (size_t q = 0u; q < N; ++q) {
            deep_gates[ndg++] = (phase_vqe_gate_t){PHASE_GATE_RY, q, 0, (int32_t)q};
        }
        for (size_t q = (layer % 2u); q + 1u < N; q += 2u) {
            deep_gates[ndg++] = (phase_vqe_gate_t){PHASE_GATE_CNOT, q, q + 1u, -1};
        }
    }
    phase_mps_ad_result_t bwd_trunc_res;
    assert(phase_mps_vqe_grad(reg, N, 2u, deep_gates, ndg, theta, N, &ham, &bwd_trunc_res) == 0);
    assert(bwd_trunc_res.fallback_triggered);
    assert(bwd_trunc_res.initial_trunc_err > 1e-4);
    assert(bwd_trunc_res.chi_lam >= 3u * bwd_trunc_res.chi_psi);

    phase_region_exit(reg);
    printf("  [PASS] MPS VQE Adjoint AD (chi_lam >= 3*chi_psi, FD max_err=%.2e, N<=26 fallback)\n", max_err);
}

static void test_mpo_linear_and_ad_region(void) {
    const size_t dims[4] = {2u, 3u, 2u, 3u};
    const size_t ranks[5] = {1u, 3u, 5u, 2u, 1u};
    const size_t d_tot = 36u;

    phase_mpo_linear_t *mpo = phase_mpo_linear_create(dims, ranks, 1234ULL);
    assert(mpo != NULL);
    float *w_dense = (float *)malloc(d_tot * d_tot * sizeof(float));
    assert(w_dense != NULL);
    phase_mpo_linear_to_dense(mpo, w_dense);

    phase_region_t *reg = phase_region_enter();
    phase_mpo_ad_region_t *ad = phase_mpo_ad_region_create(reg);
    assert(reg && ad);

    const size_t batches[2] = {1u, 9u};
    for (size_t bi = 0u; bi < 2u; ++bi) {
        size_t batch = batches[bi];
        float *x = (float *)malloc(batch * d_tot * sizeof(float));
        float *dy = (float *)malloc(batch * d_tot * sizeof(float));
        float *y_fast = (float *)malloc(batch * d_tot * sizeof(float));
        float *y_tape = (float *)malloc(batch * d_tot * sizeof(float));
        assert(x && dy && y_fast && y_tape);
        for (size_t i = 0u; i < batch * d_tot; ++i) {
            x[i] = det_f32(i, 500ULL + batch);
            dy[i] = det_f32(i, 900ULL + batch);
        }

        phase_mpo_linear_forward_fast(mpo, x, y_fast, batch);
        phase_mpo_ad_forward(mpo, ad, x, y_tape, batch);

        /* Verify vs independent 4-mode dense expansion */
        float max_fwd_err = 0.0f;
        for (size_t b = 0u; b < batch; ++b) {
            for (size_t j = 0u; j < d_tot; ++j) {
                float acc = 0.0f;
                for (size_t k = 0u; k < d_tot; ++k) {
                    acc += x[b * d_tot + k] * w_dense[k * d_tot + j];
                }
                float ef = fabsf(y_fast[b * d_tot + j] - acc);
                float et = fabsf(y_tape[b * d_tot + j] - acc);
                if (ef > max_fwd_err) max_fwd_err = ef;
                if (et > max_fwd_err) max_fwd_err = et;
            }
        }
        assert(max_fwd_err < 1e-4f);

        phase_region_t *grad_reg = phase_region_enter();
        phase_mpo_grads_t grads;
        assert(phase_mpo_ad_backward(mpo, ad, grad_reg, x, dy, batch, &grads) == 0);

        /* Central finite differences on EVERY dX and dG_k */
        float eps = 1e-3f;
        float *yt = (float *)malloc(batch * d_tot * sizeof(float));
        assert(yt != NULL);

        double max_dx_err = 0.0;
        for (size_t i = 0u; i < batch * d_tot; ++i) {
            float orig = x[i];
            x[i] = orig + eps;
            phase_mpo_linear_forward_fast(mpo, x, yt, batch);
            double lp = 0.0;
            for (size_t q = 0u; q < batch * d_tot; ++q) lp += (double)yt[q] * (double)dy[q];
            x[i] = orig - eps;
            phase_mpo_linear_forward_fast(mpo, x, yt, batch);
            double lm = 0.0;
            for (size_t q = 0u; q < batch * d_tot; ++q) lm += (double)yt[q] * (double)dy[q];
            x[i] = orig;
            double fd = (lp - lm) / (2.0 * (double)eps);
            double err = fabs((double)grads.dx[i] - fd);
            if (err > max_dx_err) max_dx_err = err;
        }
        assert(max_dx_err < 1e-4);

        for (size_t k = 0u; k < 4u; ++k) {
            size_t clen = phase_mpo_linear_core_len(mpo, k);
            float *core_buf = (float *)malloc(clen * sizeof(float));
            assert(core_buf != NULL);
            phase_mpo_linear_get_core_ltr(mpo, k, core_buf);
            double max_dg_err = 0.0;
            for (size_t idx = 0u; idx < clen; ++idx) {
                float orig = core_buf[idx];
                core_buf[idx] = orig + eps;
                phase_mpo_linear_set_core_ltr(mpo, k, core_buf);
                phase_mpo_linear_forward_fast(mpo, x, yt, batch);
                double lp = 0.0;
                for (size_t q = 0u; q < batch * d_tot; ++q) lp += (double)yt[q] * (double)dy[q];

                core_buf[idx] = orig - eps;
                phase_mpo_linear_set_core_ltr(mpo, k, core_buf);
                phase_mpo_linear_forward_fast(mpo, x, yt, batch);
                double lm = 0.0;
                for (size_t q = 0u; q < batch * d_tot; ++q) lm += (double)yt[q] * (double)dy[q];

                core_buf[idx] = orig;
                phase_mpo_linear_set_core_ltr(mpo, k, core_buf);
                double fd = (lp - lm) / (2.0 * (double)eps);
                double err = fabs((double)grads.dg[k][idx] - fd);
                if (err > max_dg_err) max_dg_err = err;
            }
            assert(max_dg_err < 1e-4);
            free(core_buf);
        }

        phase_region_exit(grad_reg);
        free(yt);
        free(x);
        free(dy);
        free(y_fast);
        free(y_tape);
    }

    phase_mpo_ad_region_free(ad);
    phase_region_exit(reg);
    free(w_dense);
    phase_mpo_linear_free(mpo);

    /* 4096 -> 4096 ([8,8,8,8], chi=8, batch=4) compression + Fwd/Bwd check */
    {
        const size_t d4k[4] = {8u, 8u, 8u, 8u};
        const size_t r4k[5] = {1u, 8u, 8u, 8u, 1u};
        phase_mpo_linear_t *mpo4k = phase_mpo_linear_create(d4k, r4k, 777ULL);
        assert(mpo4k != NULL);
        assert(phase_mpo_linear_dim_total(mpo4k) == 4096u);
        assert(phase_mpo_linear_total_params(mpo4k) * 100u < 4096u * 4096u);

        phase_region_t *reg4k = phase_region_enter();
        phase_mpo_ad_region_t *ad4k = phase_mpo_ad_region_create(reg4k);
        const size_t b4k = 4u;
        float *x4 = (float *)malloc(b4k * 4096u * sizeof(float));
        float *y4 = (float *)malloc(b4k * 4096u * sizeof(float));
        float *dy4 = (float *)malloc(b4k * 4096u * sizeof(float));
        assert(x4 && y4 && dy4);
        for (size_t i = 0u; i < b4k * 4096u; ++i) {
            x4[i] = det_f32(i, 123ULL);
            dy4[i] = det_f32(i, 456ULL);
        }
        phase_mpo_ad_forward(mpo4k, ad4k, x4, y4, b4k);
        phase_mpo_grads_t g4;
        assert(phase_mpo_ad_backward(mpo4k, ad4k, reg4k, x4, dy4, b4k, &g4) == 0);
        assert(isfinite(y4[0]) && isfinite(g4.dx[0]) && isfinite(g4.dg[0][0]));

        free(x4);
        free(y4);
        free(dy4);
        phase_mpo_ad_region_free(ad4k);
        phase_region_exit(reg4k);
        phase_mpo_linear_free(mpo4k);
    }

    /* Regression: phase_mpo_ad_region_create(ext_reg) + phase_region_reset(ext_reg) + exit before free (0 UAF!) */
    {
        const size_t d_r[4] = {2u, 2u, 2u, 2u};
        const size_t r_r[5] = {1u, 2u, 2u, 2u, 1u};
        phase_mpo_linear_t *mpo_r = phase_mpo_linear_create(d_r, r_r, 321ULL);
        phase_region_t *ext_reg = phase_region_enter();
        phase_mpo_ad_region_t *ad_r = phase_mpo_ad_region_create(ext_reg);
        assert(mpo_r && ext_reg && ad_r);

        float x_r[32], y_r[32], dy_r[32];
        for (size_t i = 0u; i < 32u; ++i) {
            x_r[i] = det_f32(i, 1ULL);
            dy_r[i] = det_f32(i, 2ULL);
        }
        for (int step = 0; step < 3; ++step) {
            phase_mpo_ad_forward(mpo_r, ad_r, x_r, y_r, 2u);
            phase_mpo_grads_t gr;
            assert(phase_mpo_ad_backward(mpo_r, ad_r, NULL, x_r, dy_r, 2u, &gr) == 0);
            assert(isfinite(gr.dx[0]) && isfinite(gr.dg[0][0]));
            phase_region_reset(ext_reg);
        }
        /* Exit external region BEFORE freeing ad_r to verify zero UAF */
        phase_region_exit(ext_reg);
        phase_mpo_ad_region_free(ad_r);
        phase_mpo_linear_free(mpo_r);
    }

    printf("  [PASS] Zero-Pack RTL GCD MpoLinear + MpoAdRegion (<1e-4 vs 4-mode dense & FD)\n");
}

static void test_tensor_region_contract_and_planner(void) {
    phase_region_t *reg = phase_region_enter();
    assert(reg != NULL);

    /* Contract A[2, 3, 4] and B[4, 5, 2] over axes (2->0, 0->2) */
    size_t da[3] = {2, 3, 4};
    size_t db[3] = {4, 5, 2};
    phase_tensor_t A = phase_tensor_alloc_in_region(reg, da, 3, sizeof(float));
    phase_tensor_t B = phase_tensor_alloc_in_region(reg, db, 3, sizeof(float));
    float *af = (float *)A.data;
    float *bf = (float *)B.data;
    for (size_t i = 0; i < A.numel; ++i) af[i] = det_f32(i, 71ULL);
    for (size_t i = 0; i < B.numel; ++i) bf[i] = det_f32(i, 72ULL);

    uint32_t ax_a[2] = {2, 0};
    uint32_t ax_b[2] = {0, 2};
    phase_tensor_t C;
    assert(phase_tensor_contract_f32(reg, &A, ax_a, &B, ax_b, 2, &C) == 0);
    assert(C.rank == 2 && C.dims[0] == 3 && C.dims[1] == 5);
    const float *cf = (const float *)C.data;
    for (size_t i1 = 0; i1 < 3; ++i1) {
        for (size_t j1 = 0; j1 < 5; ++j1) {
            double ref = 0.0;
            for (size_t k0 = 0; k0 < 4; ++k0) {
                for (size_t k1 = 0; k1 < 2; ++k1) {
                    ref += (double)af[(k1 * 3 + i1) * 4 + k0] * (double)bf[(k0 * 5 + j1) * 2 + k1];
                }
            }
            assert(fabs((double)cf[i1 * 5 + j1] - ref) < 1e-5);
        }
    }

    /* Contraction planner: chain A[10, 100], B[100, 5], C[5, 50] */
    uint32_t ranks[3] = {2, 2, 2};
    uint32_t ax0[2] = {0, 1}, ax1[2] = {1, 2}, ax2[2] = {2, 3};
    const uint32_t *t_axes[3] = {ax0, ax1, ax2};
    size_t d0[2] = {10, 100}, d1[2] = {100, 5}, d2[2] = {5, 50};
    const size_t *t_dims[3] = {d0, d1, d2};
    uint32_t out_ax[2] = {0, 3};
    phase_contraction_plan_t plan;
    assert(phase_plan_contraction(reg, 3, ranks, t_axes, t_dims, out_ax, 2, 0, &plan) == 0);
    assert(plan.n_steps == 2);
    /* Optimal order contracts (0,1)->10x5 (10000 flops) then (01,2)->10x50 (5000 flops) = 15000 flops!
     * (vs bad order (1,2)->100x50 (50000 flops) + 100000 = 150000 flops!) */
    assert(plan.total_flops == 15000ULL);

    /* Regression: rank > 32 and mul overflow must fail cleanly (-1) instead of silently truncating */
    {
        uint32_t bad_ranks[2] = {33u, 2u};
        uint32_t ax_big[33];
        size_t dim_big[33];
        for (uint32_t i = 0u; i < 33u; ++i) {
            ax_big[i] = i;
            dim_big[i] = 2u;
        }
        uint32_t ax_small[2] = {0u, 1u};
        size_t dim_small[2] = {2u, 2u};
        const uint32_t *t_ax_bad[2] = {ax_big, ax_small};
        const size_t *t_dim_bad[2] = {dim_big, dim_small};
        phase_contraction_plan_t bad_plan;
        assert(phase_plan_contraction(reg, 2u, bad_ranks, t_ax_bad, t_dim_bad, ax_small, 2u, 0, &bad_plan) == -1);

        uint32_t ov_ranks[2] = {2u, 2u};
        size_t ov_d0[2] = {SIZE_MAX / 2u, 8u};
        size_t ov_d1[2] = {8u, 2u};
        const uint32_t *ov_ax[2] = {ax_small, ax_small};
        const size_t *ov_dims[2] = {ov_d0, ov_d1};
        assert(phase_plan_contraction(reg, 2u, ov_ranks, ov_ax, ov_dims, ax_small, 2u, 0, &bad_plan) == -1);
    }

    /* Regression: contract_prepare must reject K, M, N, and byte-size overflows cleanly (-1) without leaking out */
    {
        size_t dims_big_k[2] = {SIZE_MAX / 2u, 4u};
        size_t strides_dummy[2] = {4u, 1u};
        phase_tensor_t fake_a = {NULL, dims_big_k, strides_dummy, 2u, sizeof(float), 0u, 1u};
        phase_tensor_t fake_b = {NULL, dims_big_k, strides_dummy, 2u, sizeof(float), 0u, 1u};
        uint32_t c_both[2] = {0u, 1u};
        phase_tensor_t out_ov;
        memset(&out_ov, 0, sizeof(out_ov));
        /* K = (SIZE_MAX / 2) * 4 overflows -> must return -1 */
        assert(phase_tensor_contract_f32(NULL, &fake_a, c_both, &fake_b, c_both, 2u, &out_ov) == -1);
        assert(out_ov.data == NULL);

        /* M = (SIZE_MAX / 2) * 4 overflows when contracting 0 axes */
        size_t dims_big_m[3] = {SIZE_MAX / 2u, 4u, 2u};
        size_t dims_ok[1] = {2u};
        size_t strides3[3] = {8u, 2u, 1u};
        size_t strides1[1] = {1u};
        phase_tensor_t fake_am = {NULL, dims_big_m, strides3, 3u, sizeof(float), 0u, 1u};
        phase_tensor_t fake_bm = {NULL, dims_ok, strides1, 1u, sizeof(float), 0u, 1u};
        uint32_t ca1[1] = {2u}, cb1[1] = {0u};
        assert(phase_tensor_contract_f32(NULL, &fake_am, ca1, &fake_bm, cb1, 1u, &out_ov) == -1);
        assert(out_ov.data == NULL);
        /* N = (SIZE_MAX / 2) * 4 overflows */
        assert(phase_tensor_contract_f64(NULL, &fake_bm, cb1, &fake_am, ca1, 1u, &out_ov) == -1);
        assert(out_ov.data == NULL);
    }

    phase_region_exit(reg);
    printf("  [PASS] Region-Scoped Tensor Contraction & Planner\n");
}

static void test_mps_projective_measure_and_cert(void) {
    /* 1. GHZ-8 projective Z-measurement must produce correlated 00000000 or 11111111 */
    phase_mps_t *ghz = phase_mps_zeros(8u, 4u);
    const double s2 = 0.70710678118654752440;
    const phase_c64_t h_gate[4] = { {s2, 0.0}, {s2, 0.0}, {s2, 0.0}, {-s2, 0.0} };
    phase_c64_t cnot_gate[16];
    memset(cnot_gate, 0, sizeof(cnot_gate));
    cnot_gate[0].re = 1.0;
    cnot_gate[5].re = 1.0;
    cnot_gate[11].re = 1.0;
    cnot_gate[14].re = 1.0;

    phase_mps_apply_1q(ghz, 0u, h_gate);
    for (size_t q = 0u; q < 7u; ++q) {
        phase_mps_apply_2q_svd(ghz, q, cnot_gate, 4u, 1e-14);
    }
    bool b0 = phase_mps_measure_z(ghz, 0u, 0.75); /* >= 0.5 -> must collapse to |11111111> */
    assert(b0 == true);
    for (size_t q = 1u; q < 8u; ++q) {
        bool bq = phase_mps_measure_z(ghz, q, 0.1);
        assert(bq == true);
    }
    phase_mps_reset_z(ghz, 0u, 0.5);
    assert(phase_mps_measure_z(ghz, 0u, 0.99) == false);

    phase_mps_record_last_cert(phase_mps_truncation_error(ghz), phase_mps_max_bond_dim(ghz));
    assert(phase_mps_last_truncation_error() < 1e-12);
    assert(phase_mps_last_max_bond_dim() == 2u);
    phase_mps_free(ghz);
    printf("  [PASS] Mixed-Canonical MPS Projective Z-Measurement & Frobenius Cert\n");
}

typedef struct {
    int64_t handle;
    size_t d_tot;
    size_t batch;
    int tid;
} mpo_stress_arg_t;

static void *mpo_handle_stress_worker(void *raw) {
    mpo_stress_arg_t *w = (mpo_stress_arg_t *)raw;
    size_t n = w->batch * w->d_tot;
    float *x = (float *)calloc(n, sizeof(float));
    float *y = (float *)calloc(n, sizeof(float));
    float *dy = (float *)calloc(n, sizeof(float));
    float *dx = (float *)calloc(n, sizeof(float));
    assert(x && y && dy && dx);
    for (size_t i = 0u; i < n; ++i) {
        x[i] = 0.05f * (float)((i + (size_t)w->tid) % 17u);
        dy[i] = 0.01f;
    }
    for (int it = 0; it < 20; ++it) {
        (void)phase_mpo_handle_forward(w->handle, x, n, y, n, w->batch);
        (void)phase_mpo_handle_backward_adamw(w->handle, x, n, dy, n, dx, n, w->batch, 0.001f, 0.0f);
        (void)phase_mpo_handle_total_params(w->handle);
    }
    free(x);
    free(y);
    free(dy);
    free(dx);
    return NULL;
}

static void test_mpo_handle_adversarial_and_concurrent(void) {
    assert(phase_mpo_live_allocs() == 0);
    assert(phase_mpo_live_bytes() == 0);

    /* 1. Overflow dims must fail cleanly with negative error code (no SIGBUS / wrap) */
    assert(phase_mpo_handle_create((size_t)1u << 32u, (size_t)1u << 32u, 1u, 1u, 2u, 1ULL) < 0);
    assert(phase_mpo_handle_create(0u, 2u, 2u, 2u, 2u, 1ULL) < 0);
    assert(phase_mpo_handle_create(2u, 2u, 2u, 2u, 0u, 1ULL) < 0);
    assert(phase_mpo_handle_create(2u, 2u, 2u, 2u, 129u, 1ULL) < 0);

    /* 2. backward_adamw BEFORE forward must be rejected (-7.0), never reading uninitialized tape */
    int64_t h = phase_mpo_handle_create(2u, 2u, 2u, 2u, 2u, 77ULL);
    assert(h > 0);
    float x[128], y[128], dy[128], dx[128];
    for (size_t i = 0u; i < 128u; ++i) {
        x[i] = 0.5f * sinf((float)i);
        dy[i] = 0.1f * cosf((float)i);
        dx[i] = 0.0f;
    }
    assert(phase_mpo_handle_backward_adamw(h, x, 64u, dy, 64u, dx, 64u, 4u, 0.01f, 0.0f) < 0.0);

    /* 3. Mismatched batch between forward (4) and backward (8) must be rejected */
    assert(phase_mpo_handle_forward(h, x, 64u, y, 64u, 4u) == 0);
    assert(phase_mpo_handle_backward_adamw(h, x, 128u, dy, 128u, dx, 128u, 8u, 0.0f, 0.0f) < 0.0);

    /* 4. verify_fd must NOT clobber the user's live forward tape */
    int64_t h_ref = phase_mpo_handle_create(2u, 2u, 2u, 2u, 2u, 77ULL);
    assert(h_ref > 0);
    assert(phase_mpo_handle_forward(h_ref, x, 64u, y, 64u, 4u) == 0);
    float x_other[64];
    for (size_t i = 0u; i < 64u; ++i) x_other[i] = 10.0f * cosf((float)i);
    double fd_ok = phase_mpo_handle_verify_fd(h, x_other, 64u, dy, 64u, 4u, 4u);
    assert(fd_ok >= 0.0 && fd_ok < 1e-3);
    float dx_ref[64];
    double g_h = phase_mpo_handle_backward_adamw(h, x, 64u, dy, 64u, dx, 64u, 4u, 0.0f, 0.0f);
    double g_ref = phase_mpo_handle_backward_adamw(h_ref, x, 64u, dy, 64u, dx_ref, 64u, 4u, 0.0f, 0.0f);
    assert(g_h > 0.0 && fabs(g_h - g_ref) < 1e-6);

    /* 5. verify_fd with NaN input must return negative error (never 0.0!) */
    float x_nan[16];
    for (size_t i = 0u; i < 16u; ++i) x_nan[i] = NAN;
    assert(phase_mpo_handle_verify_fd(h, x_nan, 16u, dy, 16u, 1u, 2u) < 0.0);

    /* 6. Stale tape after lr > 0 weight mutation must reject a 2nd backward without new forward */
    assert(phase_mpo_handle_backward_adamw(h, x, 64u, dy, 64u, dx, 64u, 4u, 0.01f, 0.0f) >= 0.0);
    assert(phase_mpo_handle_backward_adamw(h, x, 64u, dy, 64u, dx, 64u, 4u, 0.01f, 0.0f) < 0.0);

    /* 7. Non-finite lr/weight_decay and short slices rejected */
    assert(phase_mpo_handle_forward(h, x, 64u, y, 64u, 4u) == 0);
    assert(phase_mpo_handle_backward_adamw(h, x, 64u, dy, 64u, dx, 64u, 4u, NAN, 0.0f) < 0.0);
    assert(phase_mpo_handle_backward_adamw(h, x, 64u, dy, 64u, dx, 64u, 4u, -0.1f, 0.0f) < 0.0);
    assert(phase_mpo_handle_forward(h, x, 10u, y, 64u, 4u) < 0);

    assert(phase_mpo_handle_free(h) == 0);
    assert(phase_mpo_handle_free(h_ref) == 0);

    /* 8. Multi-threaded concurrent stress + mid-flight free + generational ABA check */
    int64_t hc = phase_mpo_handle_create(2u, 2u, 2u, 2u, 2u, 555ULL);
    assert(hc > 0);
    pthread_t th[4];
    mpo_stress_arg_t args[4];
    for (int t = 0; t < 4; ++t) {
        args[t].handle = hc;
        args[t].d_tot = 16u;
        args[t].batch = 4u;
        args[t].tid = t;
        assert(pthread_create(&th[t], NULL, mpo_handle_stress_worker, &args[t]) == 0);
    }
    assert(phase_mpo_handle_free(hc) == 0);
    int64_t hc_new = phase_mpo_handle_create(2u, 2u, 2u, 2u, 2u, 666ULL);
    assert(hc_new > 0 && hc_new != hc);
    for (int t = 0; t < 4; ++t) {
        assert(pthread_join(th[t], NULL) == 0);
    }
    /* Stale handle ABA double-free must fail while new handle frees cleanly */
    assert(phase_mpo_handle_free(hc) < 0);
    assert(phase_mpo_handle_free(hc_new) == 0);
    assert(phase_mpo_live_allocs() == 0);
    assert(phase_mpo_live_bytes() == 0);
    printf("  [PASS] Generational-Handle MPO Adversarial Guards, Tape Safety & Concurrent ABA Stress\n");
}

typedef struct {
    int64_t handle;
    const float *x;
    float *y;
    size_t len;
    size_t batch;
    int iters;
    int failures;
} mpo_par_scale_arg_t;

static void *mpo_par_scale_worker(void *raw) {
    mpo_par_scale_arg_t *a = (mpo_par_scale_arg_t *)raw;
    for (int i = 0; i < a->iters; ++i) {
        if (phase_mpo_handle_forward(a->handle, a->x, a->len, a->y, a->len, a->batch) != 0) {
            a->failures++;
        }
    }
    return NULL;
}

static void test_v24_audit_regressions(void) {
    /* C-2 + L10: phase_mpo_ad_backward never allocates into tape_reg & validates tape_valid/mpo/batch */
    {
        size_t dims[4] = {4u, 4u, 4u, 4u};
        size_t ranks[5] = {1u, 4u, 4u, 4u, 1u};
        phase_mpo_linear_t *mpo1 = phase_mpo_linear_create(dims, ranks, 101ULL);
        phase_mpo_linear_t *mpo2 = phase_mpo_linear_create(dims, ranks, 202ULL);
        phase_mpo_ad_region_t *ad = phase_mpo_ad_region_create(NULL);
        phase_region_t *greg = phase_region_enter();
        assert(mpo1 && mpo2 && ad && greg);
        size_t D = 256u, B2 = 2u, B8 = 8u;
        float *x = (float *)calloc(B8 * D, sizeof(float));
        float *y = (float *)calloc(B8 * D, sizeof(float));
        float *dy = (float *)calloc(B8 * D, sizeof(float));
        assert(x && y && dy);
        for (size_t i = 0u; i < B8 * D; ++i) { x[i] = 0.25f; dy[i] = 0.1f; }

        phase_mpo_grads_t g;
        /* Missing forward tape & NULL grad_reg/ext_reg -> -1, zero UAF */
        assert(phase_mpo_ad_backward(mpo1, ad, NULL, x, dy, B2, &g) == -1);
        assert(phase_mpo_ad_backward(mpo1, ad, greg, x, dy, B2, &g) == -1);
        /* After forward(mpo1, B=2): NULL grad_reg+ext_reg still rejected (-1), wrong batch (8) rejected (-1), wrong mpo2 rejected (-1) */
        phase_mpo_ad_forward(mpo1, ad, x, y, B2);
        assert(phase_mpo_ad_backward(mpo1, ad, NULL, x, dy, B2, &g) == -1);
        assert(phase_mpo_ad_backward(mpo1, ad, greg, x, dy, B8, &g) == -1);
        assert(phase_mpo_ad_backward(mpo2, ad, greg, x, dy, B2, &g) == -1);
        /* Matching forward tape + valid grad_reg succeeds */
        assert(phase_mpo_ad_backward(mpo1, ad, greg, x, dy, B2, &g) == 0);
        assert(isfinite(g.dx[0]) && isfinite(g.dg[0][0]));

        free(x); free(y); free(dy);
        phase_region_exit(greg);
        phase_mpo_ad_region_free(ad);
        phase_mpo_linear_free(mpo1);
        phase_mpo_linear_free(mpo2);
    }

    /* C-5: phase_mps_vqe_grad upfront validation (param_idx OOB, ham mismatch, q0/q1 OOB, NULL theta, chi overflow) */
    {
        phase_region_t *reg = phase_region_enter();
        double theta[2] = {0.3, 0.5};
        double hz[2] = {1.0, 1.0};
        phase_ising_ham_t ham = {2u, NULL, hz, NULL};
        phase_ising_ham_t ham_bad = {3u, NULL, hz, NULL};
        phase_mps_ad_result_t out;
        phase_vqe_gate_t g_oob_p[1] = {{PHASE_GATE_RX, 0u, 0u, 50}};
        phase_vqe_gate_t g_oob_q0[1] = {{PHASE_GATE_RX, 2u, 0u, 0}};
        phase_vqe_gate_t g_oob_q1[1] = {{PHASE_GATE_CNOT, 0u, 2u, -1}};
        phase_vqe_gate_t g_same_q[1] = {{PHASE_GATE_CNOT, 1u, 1u, -1}};
        phase_vqe_gate_t g_ok[1] = {{PHASE_GATE_RX, 0u, 0u, 0}};

        assert(phase_mps_vqe_grad(reg, 2u, 4u, g_oob_p, 1u, theta, 2u, &ham, &out) == -1);
        assert(phase_mps_vqe_grad(reg, 2u, 4u, g_oob_q0, 1u, theta, 2u, &ham, &out) == -1);
        assert(phase_mps_vqe_grad(reg, 2u, 4u, g_oob_q1, 1u, theta, 2u, &ham, &out) == -1);
        assert(phase_mps_vqe_grad(reg, 2u, 4u, g_same_q, 1u, theta, 2u, &ham, &out) == -1);
        assert(phase_mps_vqe_grad(reg, 2u, 4u, g_ok, 1u, theta, 2u, &ham_bad, &out) == -1);
        assert(phase_mps_vqe_grad(reg, 2u, 4u, g_ok, 1u, NULL, 2u, &ham, &out) == -1);
        assert(phase_mps_vqe_grad(reg, 2u, SIZE_MAX / 2u, g_ok, 1u, theta, 2u, &ham, &out) == -1);
        phase_region_exit(reg);
    }

    /* C-5c + C-4 + reshape + n==1 ising MPO */
    {
        size_t dims[2] = {2u, 2u}, strides[2] = {2u, 1u}, bad_strides[2] = {1u, 2u};
        float bdata[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        phase_tensor_t a_null_data = {NULL, dims, strides, 2u, sizeof(float), 4u, 1u};
        phase_tensor_t a_null_str = {bdata, dims, NULL, 2u, sizeof(float), 4u, 1u};
        phase_tensor_t b_ok = {bdata, dims, strides, 2u, sizeof(float), 4u, 1u};
        uint32_t ax_a[1] = {1u}, ax_b[1] = {0u};
        phase_tensor_t out;
        assert(phase_tensor_contract_f32(NULL, &a_null_data, ax_a, &b_ok, ax_b, 1u, &out) == -1);
        phase_tensor_free(&out);
        assert(phase_tensor_contract_f32(NULL, &a_null_str, ax_a, &b_ok, ax_b, 1u, &out) == -1);
        phase_tensor_free(&out);

        phase_tensor_t bad_elem = {bdata, dims, strides, 2u, 0u, 4u, 1u};
        phase_tensor_t non_contig = {bdata, dims, bad_strides, 2u, sizeof(float), 4u, 1u};
        size_t flat[1] = {4u};
        assert(phase_tensor_reshape(&bad_elem, flat, 1u, &out) == -1);
        assert(phase_tensor_reshape(&a_null_data, flat, 1u, &out) == -1);
        assert(phase_tensor_reshape(&non_contig, flat, 1u, &out) == -1);
        assert(phase_tensor_reshape(&b_ok, flat, 1u, &out) == 0);
        assert(((float *)out.data)[3] == 4.0f);
        phase_tensor_free(&out);

        phase_c64_t dummy[1] = {{1.0, 0.0}};
        double sdummy[1] = {0.0};
        assert(phase_tensor_c64_qr(dummy, SIZE_MAX / 2u, 4u, dummy, dummy) == -1);
        assert(phase_tensor_c64_svd(dummy, SIZE_MAX / 2u, 4u, dummy, sdummy, dummy) == -1);

        /* n == 1 Ising MPO */
        double hz1[1] = {0.7}, hx1[1] = {0.3};
        phase_ising_ham_t ham1 = {1u, hx1, hz1, NULL};
        phase_mps_t *psi1 = phase_mps_zeros(1u, 2u);
        phase_mps_t *lam1 = phase_mps_apply_ising_mpo(psi1, &ham1, 6u);
        assert(lam1 != NULL);
        phase_c64_t ip1 = phase_mps_inner_product(psi1, lam1);
        assert(fabs(ip1.re - 0.7) < 1e-12);
        phase_mps_free(lam1);
        phase_mps_free(psi1);
    }

    /* L1 + L2: contraction planner dim mismatch (cross + intra), dim==0, and 40-site MPS (>64 live axes) */
    {
        phase_region_t *reg = phase_region_enter();
        uint32_t ranks2[2] = {2u, 2u};
        uint32_t ax0[2] = {0u, 1u}, ax1[2] = {1u, 2u};
        size_t dm0[2] = {4u, 8u}, dm1[2] = {999u, 4u};
        const uint32_t *axes2[2] = {ax0, ax1};
        const size_t *dims2[2] = {dm0, dm1};
        uint32_t out_ax[2] = {0u, 2u};
        phase_contraction_plan_t plan;
        assert(phase_plan_contraction(reg, 2u, ranks2, axes2, dims2, out_ax, 2u, 0, &plan) == -1);

        /* Intra-tensor duplicate axis mismatch */
        uint32_t dup_ax[2] = {5u, 5u};
        size_t dup_dm[2] = {4u, 8u};
        uint32_t ranks1[1] = {2u};
        const uint32_t *axes1[1] = {dup_ax};
        const size_t *dims1[1] = {dup_dm};
        assert(phase_plan_contraction(reg, 1u, ranks1, axes1, dims1, NULL, 0u, 0, &plan) == -1);

        /* Zero dim */
        size_t zero_dm[2] = {4u, 0u};
        const size_t *zdims[2] = {zero_dm, dm0};
        assert(phase_plan_contraction(reg, 2u, ranks2, axes2, zdims, out_ax, 2u, 0, &plan) == -1);

        /* 40-site MPS chain (79 unique axes > 64) */
        enum { NT = 40 };
        uint32_t mranks[NT];
        uint32_t maxs[NT][3];
        size_t mdms[NT][3];
        const uint32_t *paxes[NT];
        const size_t *pdims[NT];
        for (size_t i = 0u; i < NT; ++i) {
            mranks[i] = (i == 0u || i == NT - 1u) ? 2u : 3u;
            if (i == 0u) {
                maxs[i][0] = 1000u + (uint32_t)i; mdms[i][0] = 2u;
                maxs[i][1] = 2000u + (uint32_t)i; mdms[i][1] = 4u;
            } else if (i == NT - 1u) {
                maxs[i][0] = 2000u + (uint32_t)(i - 1u); mdms[i][0] = 4u;
                maxs[i][1] = 1000u + (uint32_t)i; mdms[i][1] = 2u;
            } else {
                maxs[i][0] = 2000u + (uint32_t)(i - 1u); mdms[i][0] = 4u;
                maxs[i][1] = 1000u + (uint32_t)i; mdms[i][1] = 2u;
                maxs[i][2] = 2000u + (uint32_t)i; mdms[i][2] = 4u;
            }
            paxes[i] = maxs[i];
            pdims[i] = mdms[i];
        }
        assert(phase_plan_contraction(reg, NT, mranks, paxes, pdims, NULL, 0u, 0, &plan) == 0);
        assert(plan.n_steps == NT - 1u);
        phase_region_exit(reg);
    }

    /* L3: NaN gradient in phase_mpo_handle_backward_adamw returns -8.0 without mutating dx or weights */
    {
        int64_t h = phase_mpo_handle_create(4u, 4u, 4u, 4u, 4u, 77ULL);
        assert(h > 0);
        size_t B = 4u, D = 256u, BD = B * D;
        float *x = (float *)calloc(BD, sizeof(float));
        float *y0 = (float *)calloc(BD, sizeof(float));
        float *y1 = (float *)calloc(BD, sizeof(float));
        float *dy = (float *)calloc(BD, sizeof(float));
        float *dx = (float *)calloc(BD, sizeof(float));
        assert(x && y0 && y1 && dy && dx);
        for (size_t i = 0u; i < BD; ++i) { x[i] = 0.5f; dy[i] = 0.1f; dx[i] = 42.0f; }
        dy[7] = NAN;
        assert(phase_mpo_handle_forward(h, x, BD, y0, BD, B) == 0);
        double ret = phase_mpo_handle_backward_adamw(h, x, BD, dy, BD, dx, BD, B, 0.01f, 0.001f);
        assert(!isnan(ret) && ret == -8.0);
        assert(dx[0] == 42.0f && dx[7] == 42.0f);
        /* Verify weights were NOT mutated (forward produces bit-identical output!) */
        assert(phase_mpo_handle_forward(h, x, BD, y1, BD, B) == 0);
        for (size_t i = 0u; i < BD; ++i) assert(y0[i] == y1[i]);
        assert(phase_mpo_handle_free(h) == 0);
        free(x); free(y0); free(y1); free(dy); free(dx);
    }

    /* L4 + L5: phase_mpo_live_bytes includes ad->tape_reg slabs; verify_fd denom scale invariance */
    {
        assert(phase_mpo_live_allocs() == 0 && phase_mpo_live_bytes() == 0);
        int64_t h = phase_mpo_handle_create(8u, 8u, 8u, 8u, 8u, 101ULL);
        assert(h > 0);
        int64_t before_fwd = phase_mpo_live_bytes();
        size_t B = 16u, D = 4096u, BD = B * D;
        float *x = (float *)calloc(BD, sizeof(float));
        float *y = (float *)calloc(BD, sizeof(float));
        float *dy = (float *)calloc(BD, sizeof(float));
        assert(x && y && dy);
        for (size_t i = 0u; i < BD; ++i) {
            x[i] = 0.3f * sinf((float)i * 0.01f);
            dy[i] = 0.01f * cosf((float)i * 0.03f);
        }
        assert(phase_mpo_handle_forward(h, x, BD, y, BD, B) == 0);
        int64_t after_fwd = phase_mpo_live_bytes();
        /* 1 layer at D=4096, chi=8, B=16 has ~10.5 MiB of tape+work slabs */
        assert(after_fwd > before_fwd + 8 * 1024 * 1024);

        double err1 = phase_mpo_handle_verify_fd(h, x, BD, dy, BD, B, 4u);
        for (size_t i = 0u; i < BD; ++i) dy[i] *= 1e-4f;
        double err2 = phase_mpo_handle_verify_fd(h, x, BD, dy, BD, B, 4u);
        assert(err1 >= 0.0 && err1 < 5e-3);
        assert(err2 >= 0.0 && err2 < 5e-3);
        /* Scale-invariant within a reasonable factor (no 100x artificial damping!) */
        assert(err2 > err1 * 0.1);

        assert(phase_mpo_handle_free(h) == 0);
        assert(phase_mpo_live_allocs() == 0 && phase_mpo_live_bytes() == 0);
        free(x); free(y); free(dy);
    }

    /* L6: phase_mps_from_product & phase_mps_measure_z exponent-scaled norms + isnan(u01) */
    {
        phase_c64_t big[2] = {{1e200, 0.0}, {0.0, 0.0}};
        phase_c64_t tiny[2] = {{1e-200, 0.0}, {1e-200, 0.0}};
        phase_mps_t *mb = phase_mps_from_product(1u, 2u, big);
        phase_mps_t *mt = phase_mps_from_product(1u, 2u, tiny);
        phase_c64_t ip_b = phase_mps_inner_product(mb, mb);
        phase_c64_t op_x[4] = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}};
        double ex_t = phase_mps_expectation_local(mt, 0u, op_x);
        assert(fabs(ip_b.re - 1.0) < 1e-12);
        assert(fabs(ex_t - 1.0) < 1e-12);
        /* NaN u01 guarded cleanly without crashing or corrupting state */
        (void)phase_mps_measure_z(mt, 0u, NAN);
        phase_c64_t ip_m = phase_mps_inner_product(mt, mt);
        assert(fabs(ip_m.re - 1.0) < 1e-12);
        phase_mps_free(mb);
        phase_mps_free(mt);
    }

    /* L7: Per-slot parallel MPO handles (TSan-clean concurrent execution on independent handles) */
    {
        int64_t h1 = phase_mpo_handle_create(8u, 8u, 8u, 8u, 8u, 101ULL);
        int64_t h2 = phase_mpo_handle_create(8u, 8u, 8u, 8u, 8u, 202ULL);
        assert(h1 > 0 && h2 > 0);
        size_t B = 2u, D = 4096u, BD = B * D;
        float *x1 = (float *)calloc(BD, sizeof(float));
        float *y1 = (float *)calloc(BD, sizeof(float));
        float *x2 = (float *)calloc(BD, sizeof(float));
        float *y2 = (float *)calloc(BD, sizeof(float));
        assert(x1 && y1 && x2 && y2);
        for (size_t i = 0u; i < BD; ++i) { x1[i] = 0.2f; x2[i] = 0.3f; }
        assert(phase_mpo_handle_forward(h1, x1, BD, y1, BD, B) == 0);
        assert(phase_mpo_handle_forward(h2, x2, BD, y2, BD, B) == 0);
        mpo_par_scale_arg_t a1 = {h1, x1, y1, BD, B, 20, 0};
        mpo_par_scale_arg_t a2 = {h2, x2, y2, BD, B, 20, 0};
        pthread_t t1, t2;
        assert(pthread_create(&t1, NULL, mpo_par_scale_worker, &a1) == 0);
        assert(pthread_create(&t2, NULL, mpo_par_scale_worker, &a2) == 0);
        assert(pthread_join(t1, NULL) == 0);
        assert(pthread_join(t2, NULL) == 0);
        assert(a1.failures == 0 && a2.failures == 0);
        assert(phase_mpo_handle_free(h1) == 0);
        assert(phase_mpo_handle_free(h2) == 0);
        assert(phase_mpo_live_allocs() == 0 && phase_mpo_live_bytes() == 0);
        free(x1); free(y1); free(x2); free(y2);
    }

    /* Regression: phase_tensor_reshape rank==0 with inconsistent numel != 1 must fail cleanly (-1) */
    {
        float scalar = 1.0f;
        phase_tensor_t bad_rank0;
        memset(&bad_rank0, 0, sizeof(bad_rank0));
        bad_rank0.data = &scalar;
        bad_rank0.rank = 0u;
        bad_rank0.elem_size = sizeof(float);
        bad_rank0.numel = 100u; /* inconsistent with rank==0 (product of empty dims = 1) */
        size_t target_dims[1] = {100u};
        phase_tensor_t reshaped;
        memset(&reshaped, 0, sizeof(reshaped));
        assert(phase_tensor_reshape(&bad_rank0, target_dims, 1u, &reshaped) == -1);
        assert(reshaped.data == NULL);

        /* Valid rank==0 with numel==1 reshapes cleanly to [1] */
        bad_rank0.numel = 1u;
        size_t one_dim[1] = {1u};
        assert(phase_tensor_reshape(&bad_rank0, one_dim, 1u, &reshaped) == 0);
        assert(reshaped.numel == 1u && ((float *)reshaped.data)[0] == 1.0f);
        phase_tensor_free(&reshaped);
    }

    printf("  [PASS] Track 7C V2.4 Audit Regressions (C-2/C-4/C-5/C-5c + L1..L7, L10)\n");
}

static void test_v27_neon_silu_mul_and_subnormals(void) {
    /* 1. Uniform grid across [-104.0, +100.0] covering normal + subnormal float32 exp domain */
    const size_t N = 4099u; /* non-multiple of 8 to exercise 8-wide, 4-wide, and scalar tail */
    float *g = (float *)malloc(N * sizeof(float));
    float *u = (float *)malloc(N * sizeof(float));
    float *out = (float *)malloc(N * sizeof(float));
    assert(g && u && out);
    for (size_t i = 0u; i < N; ++i) {
        g[i] = -104.0f + 204.0f * ((float)i / (float)(N - 1u));
        u[i] = 0.5f + 1.5f * sinf((float)i * 0.13f);
    }
    assert(phase_tensor_silu_mul_f32(g, N, u, N, out, N, N) == 0);
    for (size_t i = 0u; i < N; ++i) {
        float s = (g[i] >= 0.0f)
            ? (1.0f / (1.0f + expf(-g[i])))
            : (expf(g[i]) / (1.0f + expf(g[i])));
        float ref = (g[i] * s) * u[i];
        float abs_err = fabsf(out[i] - ref);
        float denom = fabsf(ref) > 1e-30f ? fabsf(ref) : 1.0f;
        assert(isfinite(out[i]) && (abs_err / denom) < 1e-5f);
    }
    free(g);
    free(u);
    free(out);

    /* 2. Subnormal exp(-87.34..-103.0) scaled by both normal 1e17f (NEON path) and extreme 1e38f (scalar path) */
    const float sg[8] = { -87.33f, -87.34f, -87.5f, -88.0f, -90.0f, -95.0f, -100.0f, -103.0f };
    const float scales[2] = { 1e17f, 1e38f };
    for (int sc = 0; sc < 2; ++sc) {
        float su[8], sout[8];
        for (int i = 0; i < 8; ++i) {
            su[i] = scales[sc];
            sout[i] = 0.0f;
        }
        assert(phase_tensor_silu_mul_f32(sg, 8u, su, 8u, sout, 8u, 8u) == 0);
        for (int i = 0; i < 8; ++i) {
            float e = expf(sg[i]);
            float ref = (sg[i] * (e / (1.0f + e))) * su[i];
            assert(isfinite(sout[i]) && fabsf(sout[i] - ref) <= 1e-5f * fabsf(ref) + 1e-30f);
        }
    }

    /* 3. FLT_MAX boundary: rc == 0 must NEVER write non-finite output */
    for (int k = 0; k < 256; ++k) {
        float gv = 0.5f + 0.02f * (float)k;
        float s_ref = 1.0f / (1.0f + expf(-gv));
        float uv = nextafterf(FLT_MAX / (gv * s_ref), 0.0f);
        float bg[4] = { gv, gv, gv, gv };
        float bu[4] = { uv, uv, uv, uv };
        float bout[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
        int32_t rc = phase_tensor_silu_mul_f32(bg, 4u, bu, 4u, bout, 4u, 4u);
        assert(rc == 0 || rc == -4);
        if (rc == 0) {
            for (int j = 0; j < 4; ++j) assert(isfinite(bout[j]));
        } else {
            for (int j = 0; j < 4; ++j) assert(bout[j] == -1.0f);
        }
    }

    /* 4. Overflow & NaN/Inf atomic non-clobber (-4) + short-slice (-2) + n=0 (0) */
    {
        float og[4] = { 1e18f, 1e20f, 1.0f, 2.0f };
        float ou[4] = { 1e21f, 1e20f, 1.0f, 2.0f };
        float oout[4] = { 77.0f, 77.0f, 77.0f, 77.0f };
        assert(phase_tensor_silu_mul_f32(og, 4u, ou, 4u, oout, 4u, 4u) == -4);
        for (int j = 0; j < 4; ++j) assert(oout[j] == 77.0f);

        float ng[4] = { 1.0f, 2.0f, NAN, 3.0f };
        float nu[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        assert(phase_tensor_silu_mul_f32(ng, 4u, nu, 4u, oout, 4u, 4u) == -4);
        for (int j = 0; j < 4; ++j) assert(oout[j] == 77.0f);

        assert(phase_tensor_silu_mul_f32(ng, 3u, nu, 4u, oout, 4u, 4u) == -2);
        assert(phase_tensor_silu_mul_f32(NULL, 0u, NULL, 0u, NULL, 0u, 0u) == 0);
    }
    printf("  [PASS] V2.7 Branchless NEON silu_mul_f32 (normal + subnormal + FLT_MAX + atomic non-clobber)\n");
}

int main(void) {
    printf("Running Stage 4 tensor runtime tests...\n");
    test_sgemm_tn_and_qr_svd();
    test_mps_exact_entropy_and_large_n();
    test_mps_projective_measure_and_cert();
    test_mps_vqe_adjoint_ad_and_fallback();
    test_mpo_linear_and_ad_region();
    test_mpo_handle_adversarial_and_concurrent();
    test_tensor_region_contract_and_planner();
    test_v24_audit_regressions();
    test_v27_neon_silu_mul_and_subnormals();
    printf("ALL STAGE 4 TENSOR RUNTIME TESTS PASSED\n");
    return 0;
}
