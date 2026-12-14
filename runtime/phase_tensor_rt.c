#define _DARWIN_C_SOURCE
#include "phase_tensor_rt.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Internal Helpers & Overflow-Safe Math
 * ========================================================================= */

static inline bool mul_overflow_size(size_t a, size_t b, size_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return false;
    }
    if (a > SIZE_MAX / b) {
        return true;
    }
    *out = a * b;
    return false;
}

static inline phase_c64_t c64_zero(void) {
    phase_c64_t z = {0.0, 0.0};
    return z;
}

static inline phase_c64_t c64_one(void) {
    phase_c64_t z = {1.0, 0.0};
    return z;
}

static inline phase_c64_t c64_new(double re, double im) {
    phase_c64_t z = {re, im};
    return z;
}

static inline phase_c64_t c64_conj(phase_c64_t a) {
    phase_c64_t z = {a.re, -a.im};
    return z;
}

static inline double c64_norm2(phase_c64_t a) {
    return a.re * a.re + a.im * a.im;
}

static inline double c64_abs(phase_c64_t a) {
    return hypot(a.re, a.im);
}

static inline phase_c64_t c64_add(phase_c64_t a, phase_c64_t b) {
    phase_c64_t z = {a.re + b.re, a.im + b.im};
    return z;
}

static inline phase_c64_t c64_sub(phase_c64_t a, phase_c64_t b) {
    phase_c64_t z = {a.re - b.re, a.im - b.im};
    return z;
}

static inline phase_c64_t c64_mul(phase_c64_t a, phase_c64_t b) {
    phase_c64_t z = {
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re
    };
    return z;
}

static inline phase_c64_t c64_scale(phase_c64_t a, double s) {
    phase_c64_t z = {a.re * s, a.im * s};
    return z;
}

static void *tensor_alloc_zero(size_t align, size_t bytes) {
    size_t eff = bytes == 0u ? align : bytes;
    void *p = phase_aligned_alloc(align, eff);
    if (p != NULL) {
        memset(p, 0, eff);
    }
    return p;
}

/* =========================================================================
 * Self-Contained FP32 Transpose + SME2 SGEMM_TN (Zero Accelerate)
 * ========================================================================= */

static void transpose_f32_blocked(const float * restrict src, float * restrict dst, size_t rows, size_t cols) {
    const size_t B = 32u;
    for (size_t r0 = 0u; r0 < rows; r0 += B) {
        size_t r_max = (r0 + B <= rows) ? (r0 + B) : rows;
        for (size_t c0 = 0u; c0 < cols; c0 += B) {
            size_t c_max = (c0 + B <= cols) ? (c0 + B) : cols;
            for (size_t r = r0; r < r_max; ++r) {
                const float *srow = src + r * cols;
                for (size_t c = c0; c < c_max; ++c) {
                    dst[c * rows + r] = srow[c];
                }
            }
        }
    }
}

void phase_tensor_sgemm_tn(
    int trans_a,
    int trans_b,
    const float *A,
    const float *B,
    float *C,
    size_t M,
    size_t N,
    size_t K
) {
    if (M == 0u || N == 0u) {
        return;
    }
    if (C == NULL) {
        phase_trap("phase_tensor_sgemm_tn: NULL C matrix pointer", __FILE__, __LINE__);
    }
    size_t mn = 0u, mn_bytes = 0u;
    if (mul_overflow_size(M, N, &mn) || mul_overflow_size(mn, sizeof(float), &mn_bytes)) {
        phase_trap("phase_tensor_sgemm_tn: M*N overflow", __FILE__, __LINE__);
    }
    if (K == 0u) {
        memset(C, 0, mn_bytes);
        return;
    }
    if (A == NULL || B == NULL) {
        phase_trap("phase_tensor_sgemm_tn: NULL A or B matrix pointer", __FILE__, __LINE__);
    }
    size_t mk = 0u, mk_bytes = 0u, kn = 0u, kn_bytes = 0u;
    if (mul_overflow_size(M, K, &mk) || mul_overflow_size(mk, sizeof(float), &mk_bytes) ||
        mul_overflow_size(K, N, &kn) || mul_overflow_size(kn, sizeof(float), &kn_bytes)) {
        phase_trap("phase_tensor_sgemm_tn: matrix size overflow", __FILE__, __LINE__);
    }

    if (!trans_a && !trans_b) {
        phase_sme2_sgemm(A, B, C, M, N, K);
        return;
    }

    /* Small workloads: direct FP32 accumulation without temporary transpose allocs */
    size_t mnk = 0u;
    if (!mul_overflow_size(mn, K, &mnk) && mnk < 8192u) {
        for (size_t i = 0u; i < M; ++i) {
            for (size_t j = 0u; j < N; ++j) {
                float acc = 0.0f;
                for (size_t k = 0u; k < K; ++k) {
                    float a = trans_a ? A[k * M + i] : A[i * K + k];
                    float b = trans_b ? B[j * K + k] : B[k * N + j];
                    acc += a * b;
                }
                C[i * N + j] = acc;
            }
        }
        return;
    }

    float *A_tmp = NULL;
    float *B_tmp = NULL;
    const float *A_use = A;
    const float *B_use = B;

    if (trans_a) {
        A_tmp = (float *)phase_aligned_alloc(128u, mk_bytes);
        if (A_tmp == NULL) {
            phase_trap("phase_tensor_sgemm_tn: OOM allocating A_tmp", __FILE__, __LINE__);
        }
        transpose_f32_blocked(A, A_tmp, K, M);
        A_use = A_tmp;
    }
    if (trans_b) {
        B_tmp = (float *)phase_aligned_alloc(128u, kn_bytes);
        if (B_tmp == NULL) {
            phase_aligned_free(A_tmp);
            phase_trap("phase_tensor_sgemm_tn: OOM allocating B_tmp", __FILE__, __LINE__);
        }
        transpose_f32_blocked(B, B_tmp, N, K);
        B_use = B_tmp;
    }

    phase_sme2_sgemm(A_use, B_use, C, M, N, K);

    phase_aligned_free(A_tmp);
    phase_aligned_free(B_tmp);
}

/* =========================================================================
 * Complex FP64 GEMM, Scale-Safe Householder QR, & Jacobi SVD
 * ========================================================================= */

void phase_tensor_c64_gemm(
    const phase_c64_t *A,
    const phase_c64_t *B,
    phase_c64_t *C,
    size_t M,
    size_t N,
    size_t K
) {
    if (M == 0u || N == 0u) {
        return;
    }
    if (C == NULL) {
        phase_trap("phase_tensor_c64_gemm: NULL C matrix pointer", __FILE__, __LINE__);
    }
    size_t mn = 0u, mn_bytes = 0u;
    if (mul_overflow_size(M, N, &mn) || mul_overflow_size(mn, sizeof(phase_c64_t), &mn_bytes)) {
        phase_trap("phase_tensor_c64_gemm: M*N overflow", __FILE__, __LINE__);
    }
    if (K == 0u) {
        memset(C, 0, mn_bytes);
        return;
    }
    if (A == NULL || B == NULL) {
        phase_trap("phase_tensor_c64_gemm: NULL A or B matrix pointer", __FILE__, __LINE__);
    }
    size_t mk = 0u, kn = 0u, tmp_b = 0u;
    if (mul_overflow_size(M, K, &mk) || mul_overflow_size(mk, sizeof(phase_c64_t), &tmp_b) ||
        mul_overflow_size(K, N, &kn) || mul_overflow_size(kn, sizeof(phase_c64_t), &tmp_b)) {
        phase_trap("phase_tensor_c64_gemm: matrix size overflow", __FILE__, __LINE__);
    }

    /* For larger matrices, split complex GEMM into 4 real phase_sme2_dgemm calls */
    size_t mnk = 0u;
    bool large_work = (mul_overflow_size(mn, K, &mnk) || mnk >= 8192u);
    if (large_work && M >= 8u && N >= 8u && K >= 8u) {
        size_t mk2 = 0u, kn2 = 0u, mn3 = 0u, total_doubles = 0u, total_bytes = 0u;
        bool ok = !mul_overflow_size(2u, mk, &mk2) &&
                  !mul_overflow_size(2u, kn, &kn2) &&
                  !mul_overflow_size(3u, mn, &mn3) &&
                  mk2 <= SIZE_MAX - kn2 &&
                  (mk2 + kn2) <= SIZE_MAX - mn3;
        if (ok) {
            total_doubles = mk2 + kn2 + mn3;
            ok = !mul_overflow_size(total_doubles, sizeof(double), &total_bytes);
        }
        double *buf = ok ? (double *)phase_aligned_alloc(128u, total_bytes) : NULL;
        if (buf != NULL) {
            double *ar = buf;
            double *ai = ar + mk;
            double *br = ai + mk;
            double *bi = br + kn;
            double *cr = bi + kn;
            double *ci = cr + mn;
            double *t1 = ci + mn;
            for (size_t i = 0u; i < mk; ++i) {
                ar[i] = A[i].re;
                ai[i] = A[i].im;
            }
            for (size_t i = 0u; i < kn; ++i) {
                br[i] = B[i].re;
                bi[i] = B[i].im;
            }
            phase_sme2_dgemm(ar, br, cr, M, N, K);
            phase_sme2_dgemm(ai, bi, t1, M, N, K);
            for (size_t i = 0u; i < mn; ++i) {
                cr[i] -= t1[i];
            }
            phase_sme2_dgemm(ar, bi, ci, M, N, K);
            phase_sme2_dgemm(ai, br, t1, M, N, K);
            for (size_t i = 0u; i < mn; ++i) {
                C[i].re = cr[i];
                C[i].im = ci[i] + t1[i];
            }
            phase_aligned_free(buf);
            return;
        }
    }

    memset(C, 0, mn_bytes);
    for (size_t i = 0u; i < M; ++i) {
        phase_c64_t *crow = C + i * N;
        for (size_t k = 0u; k < K; ++k) {
            phase_c64_t aik = A[i * K + k];
            if (aik.re == 0.0 && aik.im == 0.0) {
                continue;
            }
            const phase_c64_t *brow = B + k * N;
            for (size_t j = 0u; j < N; ++j) {
                phase_c64_t bkj = brow[j];
                crow[j].re += aik.re * bkj.re - aik.im * bkj.im;
                crow[j].im += aik.re * bkj.im + aik.im * bkj.re;
            }
        }
    }
}

int phase_tensor_c64_qr(
    const phase_c64_t *A,
    size_t m,
    size_t n,
    phase_c64_t *Q_out,
    phase_c64_t *R_out
) {
    if (m == 0u || n == 0u) {
        return 0;
    }
    if (A == NULL || Q_out == NULL || R_out == NULL) {
        return -1;
    }
    const size_t r = m < n ? m : n;
    size_t mn = 0u, mn_bytes = 0u, mr = 0u, mr_bytes = 0u, rn = 0u, rn_bytes = 0u, r_dbytes = 0u;
    if (mul_overflow_size(m, n, &mn) || mul_overflow_size(mn, sizeof(phase_c64_t), &mn_bytes) ||
        mul_overflow_size(m, r, &mr) || mul_overflow_size(mr, sizeof(phase_c64_t), &mr_bytes) ||
        mul_overflow_size(r, n, &rn) || mul_overflow_size(rn, sizeof(phase_c64_t), &rn_bytes) ||
        mul_overflow_size(r, sizeof(double), &r_dbytes)) {
        return -1;
    }

    double max_abs = 0.0;
    for (size_t i = 0u; i < mn; ++i) {
        double ar = fabs(A[i].re);
        double ai = fabs(A[i].im);
        if (!isfinite(ar) || !isfinite(ai)) {
            return -1;
        }
        if (ar > max_abs) max_abs = ar;
        if (ai > max_abs) max_abs = ai;
    }

    if (max_abs == 0.0) {
        memset(Q_out, 0, mr_bytes);
        memset(R_out, 0, rn_bytes);
        for (size_t i = 0u; i < r; ++i) {
            Q_out[i * r + i] = c64_one();
        }
        return 0;
    }

    phase_c64_t *work = (phase_c64_t *)malloc(mn_bytes);
    phase_c64_t *vs = (phase_c64_t *)calloc(mr, sizeof(phase_c64_t));
    double *taus = (double *)calloc(r, sizeof(double));
    if (work == NULL || vs == NULL || taus == NULL) {
        free(work);
        free(vs);
        free(taus);
        return -1;
    }

    int global_exp = 0;
    (void)frexp(max_abs, &global_exp);
    for (size_t i = 0u; i < m * n; ++i) {
        work[i].re = ldexp(A[i].re, -global_exp);
        work[i].im = ldexp(A[i].im, -global_exp);
    }

    for (size_t j = 0u; j < r; ++j) {
        size_t len = m - j;
        double col_max = 0.0;
        for (size_t i = 0u; i < len; ++i) {
            phase_c64_t z = work[(j + i) * n + j];
            double ar = fabs(z.re);
            double ai = fabs(z.im);
            if (ar > col_max) col_max = ar;
            if (ai > col_max) col_max = ai;
        }
        if (col_max == 0.0) {
            taus[j] = 0.0;
            continue;
        }

        int col_exp = 0;
        (void)frexp(col_max, &col_exp);
        double norm2 = 0.0;
        for (size_t i = 0u; i < len; ++i) {
            phase_c64_t z = work[(j + i) * n + j];
            phase_c64_t zu = c64_new(ldexp(z.re, -col_exp), ldexp(z.im, -col_exp));
            norm2 += c64_norm2(zu);
        }
        double norm_unit = sqrt(norm2);
        phase_c64_t x0_raw = work[j * n + j];
        phase_c64_t x0_unit = c64_new(ldexp(x0_raw.re, -col_exp), ldexp(x0_raw.im, -col_exp));
        double x0_abs = c64_abs(x0_unit);
        phase_c64_t phase = x0_abs > 0.0 ? c64_scale(x0_unit, 1.0 / x0_abs) : c64_one();
        phase_c64_t alpha_unit = c64_scale(phase, -norm_unit);
        phase_c64_t v0 = c64_sub(x0_unit, alpha_unit);
        double v0_n2 = c64_norm2(v0);
        phase_c64_t inv_v0 = c64_scale(c64_conj(v0), 1.0 / v0_n2);

        phase_c64_t *vj = vs + j * m;
        vj[0] = c64_one();
        double v_norm2 = 1.0;
        for (size_t i = 1u; i < len; ++i) {
            phase_c64_t z = work[(j + i) * n + j];
            phase_c64_t zu = c64_new(ldexp(z.re, -col_exp), ldexp(z.im, -col_exp));
            phase_c64_t vi = c64_mul(zu, inv_v0);
            v_norm2 += c64_norm2(vi);
            vj[i] = vi;
        }
        double tau = 2.0 / v_norm2;
        taus[j] = tau;

        work[j * n + j] = c64_new(ldexp(alpha_unit.re, col_exp), ldexp(alpha_unit.im, col_exp));
        for (size_t i = 1u; i < len; ++i) {
            work[(j + i) * n + j] = c64_zero();
        }

        for (size_t c = j + 1u; c < n; ++c) {
            phase_c64_t dot = c64_zero();
            for (size_t i = 0u; i < len; ++i) {
                dot = c64_add(dot, c64_mul(c64_conj(vj[i]), work[(j + i) * n + c]));
            }
            phase_c64_t sc = c64_scale(dot, tau);
            for (size_t i = 0u; i < len; ++i) {
                work[(j + i) * n + c] = c64_sub(work[(j + i) * n + c], c64_mul(vj[i], sc));
            }
        }
    }

    memset(R_out, 0, r * n * sizeof(phase_c64_t));
    for (size_t i = 0u; i < r; ++i) {
        for (size_t j = i; j < n; ++j) {
            double rre = ldexp(work[i * n + j].re, global_exp);
            double rim = ldexp(work[i * n + j].im, global_exp);
            if (!isfinite(rre) || !isfinite(rim)) {
                free(work);
                free(vs);
                free(taus);
                return -1;
            }
            R_out[i * n + j].re = rre;
            R_out[i * n + j].im = rim;
        }
    }

    memset(Q_out, 0, m * r * sizeof(phase_c64_t));
    for (size_t i = 0u; i < r; ++i) {
        Q_out[i * r + i] = c64_one();
    }
    for (size_t jr = r; jr > 0u; --jr) {
        size_t j = jr - 1u;
        double tau = taus[j];
        if (tau == 0.0) {
            continue;
        }
        const phase_c64_t *vj = vs + j * m;
        size_t len = m - j;
        for (size_t c = j; c < r; ++c) {
            phase_c64_t dot = c64_zero();
            for (size_t i = 0u; i < len; ++i) {
                dot = c64_add(dot, c64_mul(c64_conj(vj[i]), Q_out[(j + i) * r + c]));
            }
            phase_c64_t sc = c64_scale(dot, tau);
            for (size_t i = 0u; i < len; ++i) {
                Q_out[(j + i) * r + c] = c64_sub(Q_out[(j + i) * r + c], c64_mul(vj[i], sc));
            }
        }
    }
    for (size_t i = 0u; i < m * r; ++i) {
        if (!isfinite(Q_out[i].re) || !isfinite(Q_out[i].im)) {
            free(work);
            free(vs);
            free(taus);
            return -1;
        }
    }

    free(work);
    free(vs);
    free(taus);
    return 0;
}

typedef struct {
    size_t col;
    double sigma;
} svd_col_norm_t;

static int cmp_svd_col_desc(const void *pa, const void *pb) {
    const svd_col_norm_t *a = (const svd_col_norm_t *)pa;
    const svd_col_norm_t *b = (const svd_col_norm_t *)pb;
    if (b->sigma > a->sigma) return 1;
    if (b->sigma < a->sigma) return -1;
    return 0;
}

static int complex_svd_tall_unit(
    const phase_c64_t *a,
    size_t m,
    size_t n,
    phase_c64_t *u_out,
    double *s_out,
    phase_c64_t *vt_out
) {
    size_t nm = 0u, nn = 0u, nm_bytes = 0u, nn_bytes = 0u, norms_bytes = 0u, cand_bytes = 0u;
    if (mul_overflow_size(n, m, &nm) || mul_overflow_size(nm, sizeof(phase_c64_t), &nm_bytes) ||
        mul_overflow_size(n, n, &nn) || mul_overflow_size(nn, sizeof(phase_c64_t), &nn_bytes) ||
        mul_overflow_size(n, sizeof(svd_col_norm_t), &norms_bytes) ||
        mul_overflow_size(m, sizeof(phase_c64_t), &cand_bytes)) {
        return -1;
    }
    phase_c64_t *w = (phase_c64_t *)calloc(nm, sizeof(phase_c64_t));
    phase_c64_t *v = (phase_c64_t *)calloc(nn, sizeof(phase_c64_t));
    svd_col_norm_t *norms = (svd_col_norm_t *)malloc(norms_bytes);
    if (w == NULL || v == NULL || norms == NULL) {
        free(w);
        free(v);
        free(norms);
        return -1;
    }

    for (size_t i = 0u; i < m; ++i) {
        for (size_t j = 0u; j < n; ++j) {
            w[j * m + i] = a[i * n + j];
        }
    }
    for (size_t j = 0u; j < n; ++j) {
        v[j * n + j] = c64_one();
    }

    const int max_sweeps = 40;
    const double eps = 1e-14;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        int converged = 1;
        for (size_t p = 0u; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                phase_c64_t * restrict wp_ptr = w + p * m;
                phase_c64_t * restrict wq_ptr = w + q * m;
                double max_p = 0.0;
                double max_q = 0.0;
                for (size_t i = 0u; i < m; ++i) {
                    double pr = fabs(wp_ptr[i].re), pi = fabs(wp_ptr[i].im);
                    double qr = fabs(wq_ptr[i].re), qi = fabs(wq_ptr[i].im);
                    if (pr > max_p) max_p = pr;
                    if (pi > max_p) max_p = pi;
                    if (qr > max_q) max_q = qr;
                    if (qi > max_q) max_q = qi;
                }
                if (max_p == 0.0 || max_q == 0.0) {
                    continue;
                }

                int exp_p = 0, exp_q = 0;
                (void)frexp(max_p, &exp_p);
                (void)frexp(max_q, &exp_q);

                double np2 = 0.0;
                double nq2 = 0.0;
                phase_c64_t apq_u = c64_zero();
                for (size_t i = 0u; i < m; ++i) {
                    phase_c64_t up = c64_new(ldexp(wp_ptr[i].re, -exp_p), ldexp(wp_ptr[i].im, -exp_p));
                    phase_c64_t uq = c64_new(ldexp(wq_ptr[i].re, -exp_q), ldexp(wq_ptr[i].im, -exp_q));
                    np2 += c64_norm2(up);
                    nq2 += c64_norm2(uq);
                    apq_u = c64_add(apq_u, c64_mul(c64_conj(up), uq));
                }
                double off_u = c64_abs(apq_u);
                if (off_u == 0.0 || off_u <= eps * sqrt(np2 * nq2)) {
                    continue;
                }
                converged = 0;
                phase_c64_t phase = c64_scale(apq_u, 1.0 / off_u);
                phase_c64_t phase_conj = c64_conj(phase);

                /* Compute tau = (a_qq - a_pp) / (2 * off) without overflow/subnormal underflow */
                int diff_exp = exp_q - exp_p;
                double t = 0.0;
                if (diff_exp > 100) {
                    /* col_q >> col_p: tiny angle rotation */
                    double ratio = ldexp(off_u / nq2, exp_p - exp_q);
                    t = ratio;
                } else if (diff_exp < -100) {
                    double ratio = ldexp(off_u / np2, exp_q - exp_p);
                    t = -ratio;
                } else {
                    double a_pp_r = np2;
                    double a_qq_r = ldexp(nq2, 2 * diff_exp);
                    double off_r = ldexp(off_u, diff_exp);
                    if (off_r == 0.0) {
                        continue;
                    }
                    double tau = (a_qq_r - a_pp_r) / (2.0 * off_r);
                    if (fabs(tau) > 1e150) {
                        t = 0.5 / tau;
                    } else {
                        double h = hypot(1.0, tau);
                        t = (tau >= 0.0) ? (1.0 / (tau + h)) : (-1.0 / (-tau + h));
                    }
                }
                double c = 1.0 / hypot(1.0, t);
                double s = t * c;
                phase_c64_t sp = c64_scale(phase, s);
                phase_c64_t spc = c64_scale(phase_conj, s);

                for (size_t i = 0u; i < m; ++i) {
                    phase_c64_t xp = wp_ptr[i];
                    phase_c64_t xq = wq_ptr[i];
                    wp_ptr[i] = c64_sub(c64_scale(xp, c), c64_mul(spc, xq));
                    wq_ptr[i] = c64_add(c64_mul(sp, xp), c64_scale(xq, c));
                }
                phase_c64_t * restrict vp_ptr = v + p * n;
                phase_c64_t * restrict vq_ptr = v + q * n;
                for (size_t i = 0u; i < n; ++i) {
                    phase_c64_t xp = vp_ptr[i];
                    phase_c64_t xq = vq_ptr[i];
                    vp_ptr[i] = c64_sub(c64_scale(xp, c), c64_mul(spc, xq));
                    vq_ptr[i] = c64_add(c64_mul(sp, xp), c64_scale(xq, c));
                }
            }
        }
        if (converged) {
            break;
        }
    }

    for (size_t j = 0u; j < n; ++j) {
        double col_max = 0.0;
        for (size_t i = 0u; i < m; ++i) {
            double ar = fabs(w[j * m + i].re), ai = fabs(w[j * m + i].im);
            if (ar > col_max) col_max = ar;
            if (ai > col_max) col_max = ai;
        }
        norms[j].col = j;
        if (col_max == 0.0) {
            norms[j].sigma = 0.0;
        } else {
            int ce = 0;
            (void)frexp(col_max, &ce);
            double sum = 0.0;
            for (size_t i = 0u; i < m; ++i) {
                phase_c64_t zu = c64_new(ldexp(w[j * m + i].re, -ce), ldexp(w[j * m + i].im, -ce));
                sum += c64_norm2(zu);
            }
            norms[j].sigma = ldexp(sqrt(sum), ce);
        }
    }
    qsort(norms, n, sizeof(svd_col_norm_t), cmp_svd_col_desc);

    const size_t r = n;
    memset(u_out, 0, m * r * sizeof(phase_c64_t));
    phase_c64_t *cand = (phase_c64_t *)malloc(m * sizeof(phase_c64_t));
    if (!cand) {
        free(w); free(v); free(norms);
        return -1;
    }

    for (size_t k = 0u; k < r; ++k) {
        size_t orig_col = norms[k].col;
        double sigma = norms[k].sigma;
        s_out[k] = sigma;
        for (size_t j = 0u; j < n; ++j) {
            vt_out[k * n + j] = c64_conj(v[orig_col * n + j]);
        }

        bool col_ok = false;
        if (sigma > 0.0) {
            int se = 0;
            (void)frexp(sigma, &se);
            double inv_unit = 1.0 / ldexp(sigma, -se);
            for (size_t i = 0u; i < m; ++i) {
                phase_c64_t scaled_w = c64_new(
                    ldexp(w[orig_col * m + i].re, -se),
                    ldexp(w[orig_col * m + i].im, -se)
                );
                cand[i] = c64_scale(scaled_w, inv_unit);
            }
            /* Re-orthogonalize against previous columns; reject only if pure parallel rounding noise */
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t prev = 0u; prev < k; ++prev) {
                    phase_c64_t dot = c64_zero();
                    for (size_t i = 0u; i < m; ++i) {
                        dot = c64_add(dot, c64_mul(c64_conj(u_out[i * r + prev]), cand[i]));
                    }
                    for (size_t i = 0u; i < m; ++i) {
                        cand[i] = c64_sub(cand[i], c64_mul(u_out[i * r + prev], dot));
                    }
                }
            }
            double res_n2 = 0.0;
            for (size_t i = 0u; i < m; ++i) res_n2 += c64_norm2(cand[i]);
            if (res_n2 > 1e-12) {
                double inv_rn = 1.0 / sqrt(res_n2);
                for (size_t i = 0u; i < m; ++i) {
                    u_out[i * r + k] = c64_scale(cand[i], inv_rn);
                }
                col_ok = true;
            }
        }

        if (!col_ok) {
            /* Complete nullspace column via 2-pass Modified Gram-Schmidt from e_0..e_{m-1} */
            double best_n2 = -1.0;
            size_t best_e = 0u;
            for (size_t e_idx = 0u; e_idx < m; ++e_idx) {
                memset(cand, 0, m * sizeof(phase_c64_t));
                cand[e_idx] = c64_one();
                for (int pass = 0; pass < 2; ++pass) {
                    for (size_t prev = 0u; prev < k; ++prev) {
                        phase_c64_t dot = c64_zero();
                        for (size_t i = 0u; i < m; ++i) {
                            dot = c64_add(dot, c64_mul(c64_conj(u_out[i * r + prev]), cand[i]));
                        }
                        for (size_t i = 0u; i < m; ++i) {
                            cand[i] = c64_sub(cand[i], c64_mul(u_out[i * r + prev], dot));
                        }
                    }
                }
                double n2 = 0.0;
                for (size_t i = 0u; i < m; ++i) n2 += c64_norm2(cand[i]);
                if (n2 > best_n2) {
                    best_n2 = n2;
                    best_e = e_idx;
                    if (n2 > 0.25) break;
                }
            }
            memset(cand, 0, m * sizeof(phase_c64_t));
            cand[best_e] = c64_one();
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t prev = 0u; prev < k; ++prev) {
                    phase_c64_t dot = c64_zero();
                    for (size_t i = 0u; i < m; ++i) {
                        dot = c64_add(dot, c64_mul(c64_conj(u_out[i * r + prev]), cand[i]));
                    }
                    for (size_t i = 0u; i < m; ++i) {
                        cand[i] = c64_sub(cand[i], c64_mul(u_out[i * r + prev], dot));
                    }
                }
            }
            double norm = 0.0;
            for (size_t i = 0u; i < m; ++i) norm += c64_norm2(cand[i]);
            norm = sqrt(norm);
            if (norm > 0.0) {
                double inv_n = 1.0 / norm;
                for (size_t i = 0u; i < m; ++i) {
                    u_out[i * r + k] = c64_scale(cand[i], inv_n);
                }
            }
        }
    }

    free(cand);
    free(w);
    free(v);
    free(norms);
    return 0;
}

int phase_tensor_c64_svd(
    const phase_c64_t *A,
    size_t m,
    size_t n,
    phase_c64_t *U_out,
    double *S_out,
    phase_c64_t *Vt_out
) {
    if (m == 0u || n == 0u) {
        return 0;
    }
    if (A == NULL || U_out == NULL || S_out == NULL || Vt_out == NULL) {
        return -1;
    }
    const size_t r = m < n ? m : n;
    size_t mn = 0u, mn_bytes = 0u, mr = 0u, mr_bytes = 0u, rn = 0u, rn_bytes = 0u, r_dbytes = 0u;
    if (mul_overflow_size(m, n, &mn) || mul_overflow_size(mn, sizeof(phase_c64_t), &mn_bytes) ||
        mul_overflow_size(m, r, &mr) || mul_overflow_size(mr, sizeof(phase_c64_t), &mr_bytes) ||
        mul_overflow_size(r, n, &rn) || mul_overflow_size(rn, sizeof(phase_c64_t), &rn_bytes) ||
        mul_overflow_size(r, sizeof(double), &r_dbytes)) {
        return -1;
    }

    double max_abs = 0.0;
    for (size_t i = 0u; i < mn; ++i) {
        double ar = fabs(A[i].re);
        double ai = fabs(A[i].im);
        if (!isfinite(ar) || !isfinite(ai)) {
            return -1;
        }
        if (ar > max_abs) max_abs = ar;
        if (ai > max_abs) max_abs = ai;
    }

    if (max_abs == 0.0) {
        memset(U_out, 0, mr_bytes);
        memset(Vt_out, 0, rn_bytes);
        memset(S_out, 0, r_dbytes);
        for (size_t k = 0u; k < r; ++k) {
            U_out[k * r + k] = c64_one();
            Vt_out[k * n + k] = c64_one();
        }
        return 0;
    }

    int exp_scale = 0;
    (void)frexp(max_abs, &exp_scale);
    if (m < n) {
        phase_c64_t *ah = (phase_c64_t *)malloc(mn_bytes);
        phase_c64_t *ut = (phase_c64_t *)malloc(rn_bytes);
        phase_c64_t *vtt = (phase_c64_t *)malloc(mr_bytes);
        if (ah == NULL || ut == NULL || vtt == NULL) {
            free(ah);
            free(ut);
            free(vtt);
            return -1;
        }
        for (size_t i = 0u; i < m; ++i) {
            for (size_t j = 0u; j < n; ++j) {
                phase_c64_t c = c64_conj(A[i * n + j]);
                ah[j * m + i] = c64_new(ldexp(c.re, -exp_scale), ldexp(c.im, -exp_scale));
            }
        }
        int rc = complex_svd_tall_unit(ah, n, m, ut, S_out, vtt);
        if (rc == 0) {
            for (size_t k = 0u; k < r; ++k) {
                S_out[k] = ldexp(S_out[k], exp_scale);
                if (!isfinite(S_out[k])) {
                    rc = -1;
                    break;
                }
                for (size_t i = 0u; i < m; ++i) {
                    U_out[i * r + k] = c64_conj(vtt[k * m + i]);
                    if (!isfinite(U_out[i * r + k].re) || !isfinite(U_out[i * r + k].im)) {
                        rc = -1;
                        break;
                    }
                }
                if (rc != 0) break;
                for (size_t j = 0u; j < n; ++j) {
                    Vt_out[k * n + j] = c64_conj(ut[j * r + k]);
                    if (!isfinite(Vt_out[k * n + j].re) || !isfinite(Vt_out[k * n + j].im)) {
                        rc = -1;
                        break;
                    }
                }
                if (rc != 0) break;
            }
        }
        free(ah);
        free(ut);
        free(vtt);
        return rc;
    }

    phase_c64_t *scaled = (phase_c64_t *)malloc(mn_bytes);
    if (scaled == NULL) {
        return -1;
    }
    for (size_t i = 0u; i < mn; ++i) {
        scaled[i] = c64_new(ldexp(A[i].re, -exp_scale), ldexp(A[i].im, -exp_scale));
    }
    int rc = complex_svd_tall_unit(scaled, m, n, U_out, S_out, Vt_out);
    if (rc == 0) {
        for (size_t k = 0u; k < r; ++k) {
            S_out[k] = ldexp(S_out[k], exp_scale);
            if (!isfinite(S_out[k])) {
                rc = -1;
                break;
            }
        }
        if (rc == 0) {
            for (size_t i = 0u; i < mr; ++i) {
                if (!isfinite(U_out[i].re) || !isfinite(U_out[i].im)) {
                    rc = -1;
                    break;
                }
            }
        }
        if (rc == 0) {
            for (size_t i = 0u; i < rn; ++i) {
                if (!isfinite(Vt_out[i].re) || !isfinite(Vt_out[i].im)) {
                    rc = -1;
                    break;
                }
            }
        }
    }
    free(scaled);
    return rc;
}

/* =========================================================================
 * Dense Row-Major Tensor (Region-Allocated or Heap-Owned)
 * ========================================================================= */

static phase_tensor_t tensor_alloc_impl(
    phase_region_t *reg,
    const size_t *dims,
    uint32_t rank,
    uint32_t elem_size
) {
    phase_tensor_t t;
    memset(&t, 0, sizeof(t));
    if (elem_size == 0u || (rank > 0u && dims == NULL)) {
        return t;
    }
    size_t numel = 1u;
    for (uint32_t i = 0u; i < rank; ++i) {
        if (mul_overflow_size(numel, dims[i], &numel)) {
            phase_trap("phase_tensor_alloc: dimension product overflow", __FILE__, __LINE__);
        }
    }
    size_t data_bytes = 0u;
    if (mul_overflow_size(numel == 0u ? 1u : numel, (size_t)elem_size, &data_bytes)) {
        phase_trap("phase_tensor_alloc: byte size overflow", __FILE__, __LINE__);
    }

    size_t meta_count = (rank == 0u) ? 1u : (size_t)rank;
    if (reg != NULL) {
        t.data = phase_region_alloc(reg, data_bytes, PHASE_CACHELINE_ALIGN);
        t.dims = (size_t *)phase_region_alloc(reg, meta_count * sizeof(size_t), 16u);
        t.strides = (size_t *)phase_region_alloc(reg, meta_count * sizeof(size_t), 16u);
        if (!t.data || !t.dims || !t.strides) {
            phase_trap("phase_tensor_alloc_in_region: OOM", __FILE__, __LINE__);
        }
        memset(t.data, 0, data_bytes);
        t.in_region = 1u;
    } else {
        t.data = tensor_alloc_zero(PHASE_CACHELINE_ALIGN, data_bytes);
        t.dims = (size_t *)calloc(meta_count, sizeof(size_t));
        t.strides = (size_t *)calloc(meta_count, sizeof(size_t));
        if (!t.data || !t.dims || !t.strides) {
            phase_aligned_free(t.data);
            free(t.dims);
            free(t.strides);
            phase_trap("phase_tensor_alloc: OOM", __FILE__, __LINE__);
        }
        t.in_region = 0u;
    }

    t.rank = rank;
    t.elem_size = elem_size;
    t.numel = numel;
    size_t stride = 1u;
    for (uint32_t ir = rank; ir > 0u; --ir) {
        uint32_t idx = ir - 1u;
        t.dims[idx] = dims[idx];
        t.strides[idx] = stride;
        size_t factor = (dims[idx] == 0u) ? 1u : dims[idx];
        if (mul_overflow_size(stride, factor, &stride)) {
            if (!t.in_region) {
                phase_aligned_free(t.data);
                free(t.dims);
                free(t.strides);
            }
            phase_trap("phase_tensor_alloc: stride overflow", __FILE__, __LINE__);
        }
    }
    return t;
}

phase_tensor_t phase_tensor_alloc_in_region(
    phase_region_t *reg,
    const size_t *dims,
    uint32_t rank,
    uint32_t elem_size
) {
    if (reg == NULL) {
        phase_trap("phase_tensor_alloc_in_region: NULL region", __FILE__, __LINE__);
    }
    return tensor_alloc_impl(reg, dims, rank, elem_size);
}

phase_tensor_t phase_tensor_alloc(
    const size_t *dims,
    uint32_t rank,
    uint32_t elem_size
) {
    return tensor_alloc_impl(NULL, dims, rank, elem_size);
}

void phase_tensor_free(phase_tensor_t *t) {
    if (t == NULL) {
        return;
    }
    if (!t->in_region) {
        phase_aligned_free(t->data);
        free(t->dims);
        free(t->strides);
    }
    memset(t, 0, sizeof(*t));
}

int phase_tensor_reshape(
    const phase_tensor_t *src,
    const size_t *new_dims,
    uint32_t new_rank,
    phase_tensor_t *out
) {
    if (out == NULL) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (src == NULL || src->elem_size == 0u || (new_rank > 0u && new_dims == NULL)) {
        return -1;
    }
    if (src->numel > 0u && src->data == NULL) {
        return -1;
    }
    if (src->rank > 0u) {
        if (src->dims == NULL || src->strides == NULL) {
            return -1;
        }
        size_t src_numel = 1u;
        for (uint32_t i = 0u; i < src->rank; ++i) {
            if (mul_overflow_size(src_numel, src->dims[i], &src_numel)) {
                return -1;
            }
        }
        if (src_numel != src->numel) {
            return -1;
        }
        if (src->numel > 0u) {
            size_t expected_stride = 1u;
            for (uint32_t ir = src->rank; ir > 0u; --ir) {
                uint32_t idx = ir - 1u;
                size_t d = src->dims[idx];
                if (d > 1u && src->strides[idx] != expected_stride) {
                    return -1;
                }
                if (mul_overflow_size(expected_stride, d, &expected_stride)) {
                    return -1;
                }
            }
        }
    } else if (src->numel != 1u) {
        return -1;
    }
    size_t numel = 1u;
    for (uint32_t i = 0u; i < new_rank; ++i) {
        if (mul_overflow_size(numel, new_dims[i], &numel)) {
            return -1;
        }
    }
    if (numel != src->numel) {
        return -1;
    }
    /* 10A-T1: Validate reverse stride calculation (incl. zero-dim shapes like {0, SIZE_MAX, 2})
     * BEFORE calling tensor_alloc_impl so overflow returns -1 instead of trapping. */
    size_t chk_stride = 1u;
    for (uint32_t ir = new_rank; ir > 0u; --ir) {
        uint32_t idx = ir - 1u;
        size_t factor = (new_dims[idx] == 0u) ? 1u : new_dims[idx];
        if (mul_overflow_size(chk_stride, factor, &chk_stride)) {
            return -1;
        }
    }
    size_t copy_bytes = 0u;
    if (mul_overflow_size(src->numel, (size_t)src->elem_size, &copy_bytes)) {
        return -1;
    }
    if (new_rank > 0u) {
        size_t meta_bytes = 0u;
        if (mul_overflow_size((size_t)new_rank, sizeof(size_t), &meta_bytes)) {
            return -1;
        }
    }
    *out = tensor_alloc_impl(NULL, new_dims, new_rank, src->elem_size);
    if (out->data == NULL) {
        return -1;
    }
    if (copy_bytes > 0u) {
        memcpy(out->data, src->data, copy_bytes);
    }
    return 0;
}

static bool validate_contract_tensor_meta(const phase_tensor_t *T, uint32_t elem_size) {
    if (!T || T->elem_size != elem_size || T->rank > 64u) {
        return false;
    }
    if (T->rank == 0u) {
        if (T->numel != 1u || T->data == NULL) {
            return false;
        }
        return true;
    }
    if (!T->dims || !T->strides) {
        return false;
    }
    size_t prod = 1u;
    size_t nz_prod = 1u;
    for (uint32_t i = 0u; i < T->rank; ++i) {
        size_t d = T->dims[i];
        if (mul_overflow_size(prod, d, &prod)) {
            return false;
        }
        size_t factor = (d == 0u) ? 1u : d;
        if (mul_overflow_size(nz_prod, factor, &nz_prod)) {
            return false;
        }
    }
    if (prod != T->numel) {
        return false;
    }
    size_t total_bytes = 0u;
    if (mul_overflow_size(T->numel, (size_t)elem_size, &total_bytes)) {
        return false;
    }
    if (T->numel > 0u) {
        if (T->data == NULL) {
            return false;
        }
        size_t max_off = 0u;
        for (uint32_t i = 0u; i < T->rank; ++i) {
            if (T->dims[i] > 1u) {
                size_t term = 0u;
                if (mul_overflow_size(T->dims[i] - 1u, T->strides[i], &term) ||
                    max_off > SIZE_MAX - term) {
                    return false;
                }
                max_off += term;
            }
        }
        if (max_off >= T->numel) {
            return false;
        }
    }
    return true;
}

static int contract_prepare(
    const phase_tensor_t *A,
    const uint32_t *axes_a,
    const phase_tensor_t *B,
    const uint32_t *axes_b,
    uint32_t n_contract,
    uint32_t elem_size,
    size_t *out_M,
    size_t *out_N,
    size_t *out_K,
    size_t *free_a_axes,
    uint32_t *n_free_a,
    size_t *free_b_axes,
    uint32_t *n_free_b,
    size_t *out_dims,
    uint32_t *out_rank
) {
    if (!validate_contract_tensor_meta(A, elem_size) ||
        !validate_contract_tensor_meta(B, elem_size)) {
        return -1;
    }
    if (n_contract > A->rank || n_contract > B->rank) {
        return -1;
    }
    if (n_contract > 0u && (!axes_a || !axes_b)) {
        return -1;
    }
    uint8_t used_a[64];
    uint8_t used_b[64];
    memset(used_a, 0, sizeof(used_a));
    memset(used_b, 0, sizeof(used_b));

    size_t K = 1u;
    for (uint32_t c = 0u; c < n_contract; ++c) {
        uint32_t aa = axes_a[c];
        uint32_t ab = axes_b[c];
        if (aa >= A->rank || ab >= B->rank || used_a[aa] || used_b[ab]) {
            return -1;
        }
        if (A->dims[aa] != B->dims[ab]) {
            return -1;
        }
        used_a[aa] = 1u;
        used_b[ab] = 1u;
        if (mul_overflow_size(K, A->dims[aa], &K)) {
            return -1;
        }
    }

    size_t M = 1u;
    uint32_t fa = 0u;
    uint32_t orank = 0u;
    for (uint32_t i = 0u; i < A->rank; ++i) {
        if (!used_a[i]) {
            free_a_axes[fa++] = i;
            out_dims[orank++] = A->dims[i];
            if (mul_overflow_size(M, A->dims[i], &M)) {
                return -1;
            }
        }
    }

    size_t N = 1u;
    uint32_t fb = 0u;
    for (uint32_t i = 0u; i < B->rank; ++i) {
        if (!used_b[i]) {
            free_b_axes[fb++] = i;
            out_dims[orank++] = B->dims[i];
            if (mul_overflow_size(N, B->dims[i], &N)) {
                return -1;
            }
        }
    }

    /* Also guard out_numel and scratch matrix byte sizes against overflow */
    size_t out_numel = 1u;
    size_t out_bytes = 0u;
    if (mul_overflow_size(M, N, &out_numel) ||
        mul_overflow_size(out_numel, (size_t)elem_size, &out_bytes)) {
        return -1;
    }
    size_t mk_elems = 0u, kn_elems = 0u, mk_bytes = 0u, kn_bytes = 0u;
    if (mul_overflow_size(M, K, &mk_elems) ||
        mul_overflow_size(K, N, &kn_elems) ||
        mul_overflow_size(mk_elems, (size_t)elem_size, &mk_bytes) ||
        mul_overflow_size(kn_elems, (size_t)elem_size, &kn_bytes)) {
        return -1;
    }
    if ((mk_elems > 0u && A->data == NULL) || (kn_elems > 0u && B->data == NULL)) {
        return -1;
    }

    *out_M = M;
    *out_N = N;
    *out_K = K;
    *n_free_a = fa;
    *n_free_b = fb;
    *out_rank = orank;
    return 0;
}

static size_t permute_offset(
    size_t linear_idx,
    const size_t *perm_axes,
    uint32_t n_perm,
    const size_t *contract_axes,
    uint32_t n_contract,
    int perm_first,
    const phase_tensor_t *T
) {
    /* Reconstruct multi-index in [perm..., contract...] or [contract..., perm...] */
    size_t coord[64];
    if (perm_first) {
        for (uint32_t i = n_contract; i > 0u; --i) {
            uint32_t ax = (uint32_t)contract_axes[i - 1u];
            size_t d = T->dims[ax] == 0u ? 1u : T->dims[ax];
            coord[ax] = linear_idx % d;
            linear_idx /= d;
        }
        for (uint32_t i = n_perm; i > 0u; --i) {
            uint32_t ax = (uint32_t)perm_axes[i - 1u];
            size_t d = T->dims[ax] == 0u ? 1u : T->dims[ax];
            coord[ax] = linear_idx % d;
            linear_idx /= d;
        }
    } else {
        for (uint32_t i = n_perm; i > 0u; --i) {
            uint32_t ax = (uint32_t)perm_axes[i - 1u];
            size_t d = T->dims[ax] == 0u ? 1u : T->dims[ax];
            coord[ax] = linear_idx % d;
            linear_idx /= d;
        }
        for (uint32_t i = n_contract; i > 0u; --i) {
            uint32_t ax = (uint32_t)contract_axes[i - 1u];
            size_t d = T->dims[ax] == 0u ? 1u : T->dims[ax];
            coord[ax] = linear_idx % d;
            linear_idx /= d;
        }
    }
    size_t off = 0u;
    for (uint32_t i = 0u; i < T->rank; ++i) {
        off += coord[i] * T->strides[i];
    }
    return off;
}

int phase_tensor_contract_f32(
    phase_region_t *reg,
    const phase_tensor_t *A,
    const uint32_t *axes_a,
    const phase_tensor_t *B,
    const uint32_t *axes_b,
    uint32_t n_contract,
    phase_tensor_t *out
) {
    if (out == NULL) return -1;
    memset(out, 0, sizeof(*out));
    size_t M = 0u, N = 0u, K = 0u;
    size_t free_a[64], free_b[64], c_a[64], c_b[64], out_dims[128];
    uint32_t n_fa = 0u, n_fb = 0u, out_rank = 0u;
    if (contract_prepare(A, axes_a, B, axes_b, n_contract, sizeof(float),
                         &M, &N, &K, free_a, &n_fa, free_b, &n_fb, out_dims, &out_rank) != 0) {
        return -1;
    }
    for (uint32_t i = 0u; i < n_contract; ++i) {
        c_a[i] = axes_a[i];
        c_b[i] = axes_b[i];
    }

    if (M == 0u || N == 0u || K == 0u) {
        *out = tensor_alloc_impl(reg, out_dims, out_rank, sizeof(float));
        return 0;
    }

    float *A_mat = (float *)phase_aligned_alloc(128u, M * K * sizeof(float));
    float *B_mat = (float *)phase_aligned_alloc(128u, K * N * sizeof(float));
    if (!A_mat || !B_mat) {
        phase_aligned_free(A_mat);
        phase_aligned_free(B_mat);
        memset(out, 0, sizeof(*out));
        return -1;
    }

    *out = tensor_alloc_impl(reg, out_dims, out_rank, sizeof(float));

    const float *a_src = (const float *)A->data;
    const float *b_src = (const float *)B->data;
    for (size_t idx = 0u; idx < M * K; ++idx) {
        A_mat[idx] = a_src[permute_offset(idx, free_a, n_fa, c_a, n_contract, 1, A)];
    }
    for (size_t idx = 0u; idx < K * N; ++idx) {
        B_mat[idx] = b_src[permute_offset(idx, free_b, n_fb, c_b, n_contract, 0, B)];
    }

    phase_sme2_sgemm(A_mat, B_mat, (float *)out->data, M, N, K);

    phase_aligned_free(A_mat);
    phase_aligned_free(B_mat);
    return 0;
}

int phase_tensor_contract_f64(
    phase_region_t *reg,
    const phase_tensor_t *A,
    const uint32_t *axes_a,
    const phase_tensor_t *B,
    const uint32_t *axes_b,
    uint32_t n_contract,
    phase_tensor_t *out
) {
    if (out == NULL) return -1;
    memset(out, 0, sizeof(*out));
    size_t M = 0u, N = 0u, K = 0u;
    size_t free_a[64], free_b[64], c_a[64], c_b[64], out_dims[128];
    uint32_t n_fa = 0u, n_fb = 0u, out_rank = 0u;
    if (contract_prepare(A, axes_a, B, axes_b, n_contract, sizeof(double),
                         &M, &N, &K, free_a, &n_fa, free_b, &n_fb, out_dims, &out_rank) != 0) {
        return -1;
    }
    for (uint32_t i = 0u; i < n_contract; ++i) {
        c_a[i] = axes_a[i];
        c_b[i] = axes_b[i];
    }

    if (M == 0u || N == 0u || K == 0u) {
        *out = tensor_alloc_impl(reg, out_dims, out_rank, sizeof(double));
        return 0;
    }

    double *A_mat = (double *)phase_aligned_alloc(128u, M * K * sizeof(double));
    double *B_mat = (double *)phase_aligned_alloc(128u, K * N * sizeof(double));
    if (!A_mat || !B_mat) {
        phase_aligned_free(A_mat);
        phase_aligned_free(B_mat);
        memset(out, 0, sizeof(*out));
        return -1;
    }

    *out = tensor_alloc_impl(reg, out_dims, out_rank, sizeof(double));

    const double *a_src = (const double *)A->data;
    const double *b_src = (const double *)B->data;
    for (size_t idx = 0u; idx < M * K; ++idx) {
        A_mat[idx] = a_src[permute_offset(idx, free_a, n_fa, c_a, n_contract, 1, A)];
    }
    for (size_t idx = 0u; idx < K * N; ++idx) {
        B_mat[idx] = b_src[permute_offset(idx, free_b, n_fb, c_b, n_contract, 0, B)];
    }

    phase_sme2_dgemm(A_mat, B_mat, (double *)out->data, M, N, K);

    phase_aligned_free(A_mat);
    phase_aligned_free(B_mat);
    return 0;
}

/* =========================================================================
 * Mixed-Canonical Matrix Product State (phase_mps_t)
 * ========================================================================= */

typedef struct {
    size_t chi_l;
    size_t chi_r;
    phase_c64_t *data; /* [chi_l, 2, chi_r], index: (l * 2 + phys) * chi_r + r */
} phase_mps_site_t;

struct phase_mps {
    size_t n_qubits;
    size_t max_chi;
    size_t center;
    double trunc_err_sum;
    size_t cur_bytes;
    size_t peak_bytes;
    phase_mps_site_t *sites;
};

static inline size_t site_idx(const phase_mps_site_t *s, size_t l, size_t phys, size_t r) {
    return (l * 2u + phys) * s->chi_r + r;
}

static void mps_update_peak(phase_mps_t *mps) {
    size_t total = sizeof(phase_mps_t) + mps->n_qubits * sizeof(phase_mps_site_t);
    for (size_t i = 0u; i < mps->n_qubits; ++i) {
        total += mps->sites[i].chi_l * 2u * mps->sites[i].chi_r * sizeof(phase_c64_t);
    }
    mps->cur_bytes = total;
    if (total > mps->peak_bytes) {
        mps->peak_bytes = total;
    }
}

phase_mps_t *phase_mps_zeros(size_t n_qubits, size_t max_chi) {
    return phase_mps_from_product(n_qubits, max_chi, NULL);
}

phase_mps_t *phase_mps_from_product(
    size_t n_qubits,
    size_t max_chi,
    const phase_c64_t *qubit_states_2xn
) {
    if (n_qubits == 0u || max_chi == 0u) {
        phase_trap("phase_mps_from_product: n_qubits and max_chi must be >= 1", __FILE__, __LINE__);
    }
    phase_mps_t *mps = (phase_mps_t *)calloc(1u, sizeof(phase_mps_t));
    if (!mps) {
        phase_trap("phase_mps_from_product: OOM", __FILE__, __LINE__);
    }
    mps->sites = (phase_mps_site_t *)calloc(n_qubits, sizeof(phase_mps_site_t));
    if (!mps->sites) {
        free(mps);
        phase_trap("phase_mps_from_product: OOM sites", __FILE__, __LINE__);
    }
    mps->n_qubits = n_qubits;
    mps->max_chi = max_chi;
    mps->center = 0u;
    mps->trunc_err_sum = 0.0;

    for (size_t q = 0u; q < n_qubits; ++q) {
        mps->sites[q].chi_l = 1u;
        mps->sites[q].chi_r = 1u;
        mps->sites[q].data = (phase_c64_t *)malloc(2u * sizeof(phase_c64_t));
        if (!mps->sites[q].data) {
            phase_mps_free(mps);
            phase_trap("phase_mps_from_product: OOM site data", __FILE__, __LINE__);
        }
        if (qubit_states_2xn == NULL) {
            mps->sites[q].data[0] = c64_one();
            mps->sites[q].data[1] = c64_zero();
        } else {
            phase_c64_t a0 = qubit_states_2xn[2u * q + 0u];
            phase_c64_t a1 = qubit_states_2xn[2u * q + 1u];
            double m = fmax(fmax(fabs(a0.re), fabs(a0.im)), fmax(fabs(a1.re), fabs(a1.im)));
            if (isfinite(m) && m > 0.0) {
                int exp_scale = 0;
                (void)frexp(m, &exp_scale);
                phase_c64_t s0 = c64_new(ldexp(a0.re, -exp_scale), ldexp(a0.im, -exp_scale));
                phase_c64_t s1 = c64_new(ldexp(a1.re, -exp_scale), ldexp(a1.im, -exp_scale));
                double norm = sqrt(c64_norm2(s0) + c64_norm2(s1));
                if (isfinite(norm) && norm > 0.0) {
                    a0 = c64_scale(s0, 1.0 / norm);
                    a1 = c64_scale(s1, 1.0 / norm);
                } else {
                    a0 = c64_one();
                    a1 = c64_zero();
                }
            } else {
                a0 = c64_one();
                a1 = c64_zero();
            }
            mps->sites[q].data[0] = a0;
            mps->sites[q].data[1] = a1;
        }
    }
    mps_update_peak(mps);
    return mps;
}

phase_mps_t *phase_mps_from_bits(size_t n_qubits, size_t max_chi, const uint8_t *bits) {
    phase_mps_t *mps = phase_mps_zeros(n_qubits, max_chi);
    if (bits != NULL) {
        for (size_t q = 0u; q < n_qubits; ++q) {
            if ((bits[q] & 1u) != 0u) {
                mps->sites[q].data[0] = c64_zero();
                mps->sites[q].data[1] = c64_one();
            }
        }
    }
    return mps;
}

phase_mps_t *phase_mps_clone(const phase_mps_t *src) {
    if (src == NULL) return NULL;
    phase_mps_t *dst = (phase_mps_t *)calloc(1u, sizeof(phase_mps_t));
    if (!dst) {
        phase_trap("phase_mps_clone: OOM", __FILE__, __LINE__);
    }
    dst->sites = (phase_mps_site_t *)calloc(src->n_qubits, sizeof(phase_mps_site_t));
    if (!dst->sites) {
        free(dst);
        phase_trap("phase_mps_clone: OOM sites", __FILE__, __LINE__);
    }
    dst->n_qubits = src->n_qubits;
    dst->max_chi = src->max_chi;
    dst->center = src->center;
    dst->trunc_err_sum = src->trunc_err_sum;
    dst->cur_bytes = src->cur_bytes;
    dst->peak_bytes = src->peak_bytes;

    for (size_t q = 0u; q < src->n_qubits; ++q) {
        size_t cl = src->sites[q].chi_l;
        size_t cr = src->sites[q].chi_r;
        size_t len = cl * 2u * cr;
        dst->sites[q].chi_l = cl;
        dst->sites[q].chi_r = cr;
        dst->sites[q].data = (phase_c64_t *)malloc(len * sizeof(phase_c64_t));
        if (!dst->sites[q].data) {
            phase_mps_free(dst);
            phase_trap("phase_mps_clone: OOM site data", __FILE__, __LINE__);
        }
        memcpy(dst->sites[q].data, src->sites[q].data, len * sizeof(phase_c64_t));
    }
    return dst;
}

void phase_mps_free(phase_mps_t *mps) {
    if (mps == NULL) return;
    if (mps->sites != NULL) {
        for (size_t q = 0u; q < mps->n_qubits; ++q) {
            free(mps->sites[q].data);
            mps->sites[q].data = NULL;
        }
        free(mps->sites);
        mps->sites = NULL;
    }
    free(mps);
}

static void mps_shift_center_right(phase_mps_t *mps, size_t q) {
    size_t cl = mps->sites[q].chi_l;
    size_t cm = mps->sites[q].chi_r;
    size_t cr = mps->sites[q + 1u].chi_r;
    size_t rows = cl * 2u;
    size_t cols = cm;
    size_t kept = rows < cols ? rows : cols;

    phase_c64_t *q_mat = (phase_c64_t *)malloc(rows * kept * sizeof(phase_c64_t));
    phase_c64_t *r_mat = (phase_c64_t *)malloc(kept * cols * sizeof(phase_c64_t));
    phase_c64_t *right_data = (phase_c64_t *)malloc(kept * 2u * cr * sizeof(phase_c64_t));
    if (!q_mat || !r_mat || !right_data) {
        free(q_mat);
        free(r_mat);
        free(right_data);
        phase_trap("mps_shift_center_right: OOM", __FILE__, __LINE__);
    }
    if (phase_tensor_c64_qr(mps->sites[q].data, rows, cols, q_mat, r_mat) != 0) {
        free(q_mat);
        free(r_mat);
        free(right_data);
        phase_trap("mps_shift_center_right: QR failed", __FILE__, __LINE__);
    }
    phase_tensor_c64_gemm(r_mat, mps->sites[q + 1u].data, right_data, kept, 2u * cr, cm);

    free(r_mat);
    free(mps->sites[q].data);
    free(mps->sites[q + 1u].data);
    mps->sites[q].chi_l = cl;
    mps->sites[q].chi_r = kept;
    mps->sites[q].data = q_mat;
    mps->sites[q + 1u].chi_l = kept;
    mps->sites[q + 1u].chi_r = cr;
    mps->sites[q + 1u].data = right_data;
}

static void mps_shift_center_left(phase_mps_t *mps, size_t q) {
    size_t cl = mps->sites[q - 1u].chi_l;
    size_t cm = mps->sites[q].chi_l;
    size_t cr = mps->sites[q].chi_r;
    size_t rows = cm;
    size_t cols = 2u * cr;
    size_t kept = cols < rows ? cols : rows;

    phase_c64_t *bh = (phase_c64_t *)malloc(cols * rows * sizeof(phase_c64_t));
    phase_c64_t *qa = (phase_c64_t *)malloc(cols * kept * sizeof(phase_c64_t));
    phase_c64_t *ra = (phase_c64_t *)malloc(kept * rows * sizeof(phase_c64_t));
    phase_c64_t *right_data = (phase_c64_t *)malloc(kept * cols * sizeof(phase_c64_t));
    phase_c64_t *l_mat = (phase_c64_t *)malloc(rows * kept * sizeof(phase_c64_t));
    phase_c64_t *left_data = (phase_c64_t *)malloc(cl * 2u * kept * sizeof(phase_c64_t));
    if (!bh || !qa || !ra || !right_data || !l_mat || !left_data) {
        free(bh); free(qa); free(ra); free(right_data); free(l_mat); free(left_data);
        phase_trap("mps_shift_center_left: OOM", __FILE__, __LINE__);
    }

    for (size_t i = 0u; i < rows; ++i) {
        for (size_t j = 0u; j < cols; ++j) {
            bh[j * rows + i] = c64_conj(mps->sites[q].data[i * cols + j]);
        }
    }
    if (phase_tensor_c64_qr(bh, cols, rows, qa, ra) != 0) {
        free(bh); free(qa); free(ra); free(right_data); free(l_mat); free(left_data);
        phase_trap("mps_shift_center_left: QR failed", __FILE__, __LINE__);
    }
    for (size_t k = 0u; k < kept; ++k) {
        for (size_t j = 0u; j < cols; ++j) {
            right_data[k * cols + j] = c64_conj(qa[j * kept + k]);
        }
    }
    for (size_t i = 0u; i < rows; ++i) {
        for (size_t k = 0u; k < kept; ++k) {
            l_mat[i * kept + k] = c64_conj(ra[k * rows + i]);
        }
    }
    phase_tensor_c64_gemm(mps->sites[q - 1u].data, l_mat, left_data, cl * 2u, kept, cm);

    free(bh); free(qa); free(ra); free(l_mat);
    free(mps->sites[q - 1u].data);
    free(mps->sites[q].data);
    mps->sites[q - 1u].chi_l = cl;
    mps->sites[q - 1u].chi_r = kept;
    mps->sites[q - 1u].data = left_data;
    mps->sites[q].chi_l = kept;
    mps->sites[q].chi_r = cr;
    mps->sites[q].data = right_data;
}

void phase_mps_move_center(phase_mps_t *mps, size_t target) {
    if (mps == NULL || target >= mps->n_qubits) {
        phase_trap("phase_mps_move_center: invalid MPS or target", __FILE__, __LINE__);
    }
    while (mps->center < target) {
        mps_shift_center_right(mps, mps->center);
        mps->center += 1u;
    }
    while (mps->center > target) {
        mps_shift_center_left(mps, mps->center);
        mps->center -= 1u;
    }
    mps_update_peak(mps);
}

void phase_mps_apply_1q(phase_mps_t *mps, size_t site, const phase_c64_t u2x2[4]) {
    if (mps == NULL || site >= mps->n_qubits || u2x2 == NULL) {
        phase_trap("phase_mps_apply_1q: invalid arguments", __FILE__, __LINE__);
    }
    phase_mps_site_t *s = &mps->sites[site];
    size_t cl = s->chi_l;
    size_t cr = s->chi_r;
    phase_c64_t *next = (phase_c64_t *)malloc(cl * 2u * cr * sizeof(phase_c64_t));
    if (!next) {
        phase_trap("phase_mps_apply_1q: OOM", __FILE__, __LINE__);
    }
    for (size_t l = 0u; l < cl; ++l) {
        for (size_t r = 0u; r < cr; ++r) {
            phase_c64_t a0 = s->data[(l * 2u) * cr + r];
            phase_c64_t a1 = s->data[(l * 2u + 1u) * cr + r];
            next[(l * 2u) * cr + r] = c64_add(c64_mul(u2x2[0], a0), c64_mul(u2x2[1], a1));
            next[(l * 2u + 1u) * cr + r] = c64_add(c64_mul(u2x2[2], a0), c64_mul(u2x2[3], a1));
        }
    }
    free(s->data);
    s->data = next;
}

void phase_mps_apply_2q_svd(
    phase_mps_t *mps,
    size_t site,
    const phase_c64_t u4x4[16],
    size_t chi_max,
    double eps_tol
) {
    if (mps == NULL || mps->n_qubits < 2u || site >= mps->n_qubits - 1u || u4x4 == NULL) {
        phase_trap("phase_mps_apply_2q_svd: invalid site or NULL argument", __FILE__, __LINE__);
    }
    size_t eff_chi_max = (chi_max == 0u) ? mps->max_chi : chi_max;
    size_t target_center = mps->center;
    if (target_center < site) target_center = site;
    if (target_center > site + 1u) target_center = site + 1u;
    phase_mps_move_center(mps, target_center);

    size_t cl = mps->sites[site].chi_l;
    size_t cm = mps->sites[site].chi_r;
    size_t cr = mps->sites[site + 1u].chi_r;
    if (cm != mps->sites[site + 1u].chi_l) {
        phase_trap("phase_mps_apply_2q_svd: bond dimension mismatch", __FILE__, __LINE__);
    }

    size_t rows = cl * 2u;
    size_t cols = 2u * cr;
    size_t full_r = rows < cols ? rows : cols;

    phase_c64_t *theta = (phase_c64_t *)malloc(rows * cols * sizeof(phase_c64_t));
    phase_c64_t *mat = (phase_c64_t *)malloc(rows * cols * sizeof(phase_c64_t));
    phase_c64_t *u = (phase_c64_t *)malloc(rows * full_r * sizeof(phase_c64_t));
    double *s_vals = (double *)malloc(full_r * sizeof(double));
    phase_c64_t *vt = (phase_c64_t *)malloc(full_r * cols * sizeof(phase_c64_t));
    if (!theta || !mat || !u || !s_vals || !vt) {
        free(theta); free(mat); free(u); free(s_vals); free(vt);
        phase_trap("phase_mps_apply_2q_svd: OOM", __FILE__, __LINE__);
    }

    /* Fast GEMM contraction theta[(l*2 + s0), (s1*cr + r)] = sum_m A[l*2+s0, m] * B[m, s1*cr+r] */
    phase_tensor_c64_gemm(mps->sites[site].data, mps->sites[site + 1u].data, theta, rows, cols, cm);
    for (size_t l = 0u; l < cl; ++l) {
        const phase_c64_t *t00 = theta + (l * 2u + 0u) * cols;
        const phase_c64_t *t01 = theta + (l * 2u + 0u) * cols + cr;
        const phase_c64_t *t10 = theta + (l * 2u + 1u) * cols;
        const phase_c64_t *t11 = theta + (l * 2u + 1u) * cols + cr;
        phase_c64_t *m00 = mat + (l * 2u + 0u) * cols;
        phase_c64_t *m01 = mat + (l * 2u + 0u) * cols + cr;
        phase_c64_t *m10 = mat + (l * 2u + 1u) * cols;
        phase_c64_t *m11 = mat + (l * 2u + 1u) * cols + cr;
        for (size_t r = 0u; r < cr; ++r) {
            phase_c64_t a0 = t00[r], a1 = t01[r], a2 = t10[r], a3 = t11[r];
            m00[r] = c64_add(c64_add(c64_mul(u4x4[0], a0), c64_mul(u4x4[1], a1)),
                             c64_add(c64_mul(u4x4[2], a2), c64_mul(u4x4[3], a3)));
            m01[r] = c64_add(c64_add(c64_mul(u4x4[4], a0), c64_mul(u4x4[5], a1)),
                             c64_add(c64_mul(u4x4[6], a2), c64_mul(u4x4[7], a3)));
            m10[r] = c64_add(c64_add(c64_mul(u4x4[8], a0), c64_mul(u4x4[9], a1)),
                             c64_add(c64_mul(u4x4[10], a2), c64_mul(u4x4[11], a3)));
            m11[r] = c64_add(c64_add(c64_mul(u4x4[12], a0), c64_mul(u4x4[13], a1)),
                             c64_add(c64_mul(u4x4[14], a2), c64_mul(u4x4[15], a3)));
        }
    }
    free(theta);

    if (phase_tensor_c64_svd(mat, rows, cols, u, s_vals, vt) != 0) {
        free(mat); free(u); free(s_vals); free(vt);
        phase_trap("phase_mps_apply_2q_svd: SVD failed", __FILE__, __LINE__);
    }
    free(mat);

    double spec_norm2 = 0.0;
    for (size_t k = 0u; k < full_r; ++k) {
        spec_norm2 += s_vals[k] * s_vals[k];
    }
    double spec_norm = sqrt(spec_norm2);
    double base_tol = (eps_tol > 1e-14) ? eps_tol : 1e-14;
    double tol = base_tol * (spec_norm > 0.0 ? spec_norm : 1.0);
    size_t kept = 0u;
    for (size_t k = 0u; k < full_r; ++k) {
        if (s_vals[k] > tol && kept < eff_chi_max) {
            kept += 1u;
        }
    }
    if (kept == 0u) {
        kept = 1u;
    }

    double kept_sq = 0.0;
    double discarded_sq = 0.0;
    for (size_t k = 0u; k < kept; ++k) {
        kept_sq += s_vals[k] * s_vals[k];
    }
    for (size_t k = kept; k < full_r; ++k) {
        discarded_sq += s_vals[k] * s_vals[k];
    }
    double total_sq = kept_sq + discarded_sq;
    if (total_sq > 0.0) {
        mps->trunc_err_sum += discarded_sq / total_sq;
    }
    double renorm = (kept_sq > 0.0 && discarded_sq > 0.0) ? sqrt(total_sq / kept_sq) : 1.0;

    phase_c64_t *left_data = (phase_c64_t *)malloc(cl * 2u * kept * sizeof(phase_c64_t));
    phase_c64_t *right_data = (phase_c64_t *)malloc(kept * 2u * cr * sizeof(phase_c64_t));
    if (!left_data || !right_data) {
        free(u); free(s_vals); free(vt); free(left_data); free(right_data);
        phase_trap("phase_mps_apply_2q_svd: OOM site alloc", __FILE__, __LINE__);
    }

    for (size_t l = 0u; l < cl; ++l) {
        for (size_t s0 = 0u; s0 < 2u; ++s0) {
            size_t row = l * 2u + s0;
            for (size_t k = 0u; k < kept; ++k) {
                left_data[(l * 2u + s0) * kept + k] = u[row * full_r + k];
            }
        }
    }
    for (size_t k = 0u; k < kept; ++k) {
        double sv = s_vals[k] * renorm;
        for (size_t s1 = 0u; s1 < 2u; ++s1) {
            for (size_t r = 0u; r < cr; ++r) {
                size_t col = s1 * cr + r;
                right_data[(k * 2u + s1) * cr + r] = c64_scale(vt[k * cols + col], sv);
            }
        }
    }

    free(u);
    free(s_vals);
    free(vt);
    free(mps->sites[site].data);
    free(mps->sites[site + 1u].data);
    mps->sites[site].chi_l = cl;
    mps->sites[site].chi_r = kept;
    mps->sites[site].data = left_data;
    mps->sites[site + 1u].chi_l = kept;
    mps->sites[site + 1u].chi_r = cr;
    mps->sites[site + 1u].data = right_data;
    mps->center = site + 1u;
    mps_update_peak(mps);
}

static void gate_swap(phase_c64_t out[16]) {
    memset(out, 0, 16u * sizeof(phase_c64_t));
    out[0 * 4u + 0u] = c64_one();
    out[1 * 4u + 2u] = c64_one();
    out[2 * 4u + 1u] = c64_one();
    out[3 * 4u + 3u] = c64_one();
}

static void swap_qubits_in_u4x4(const phase_c64_t in[16], phase_c64_t out[16]) {
    for (size_t o0 = 0u; o0 < 2u; ++o0) {
        for (size_t o1 = 0u; o1 < 2u; ++o1) {
            for (size_t i0 = 0u; i0 < 2u; ++i0) {
                for (size_t i1 = 0u; i1 < 2u; ++i1) {
                    out[(o1 * 2u + o0) * 4u + (i1 * 2u + i0)] = in[(o0 * 2u + o1) * 4u + (i0 * 2u + i1)];
                }
            }
        }
    }
}

void phase_mps_apply_2q_pair(
    phase_mps_t *mps,
    size_t q0,
    size_t q1,
    const phase_c64_t u4x4[16],
    size_t chi_max,
    double eps_tol
) {
    if (mps == NULL || q0 >= mps->n_qubits || q1 >= mps->n_qubits || q0 == q1 || u4x4 == NULL) {
        phase_trap("phase_mps_apply_2q_pair: invalid qubit indices", __FILE__, __LINE__);
    }
    if (q1 == q0 + 1u) {
        phase_mps_apply_2q_svd(mps, q0, u4x4, chi_max, eps_tol);
        return;
    }
    if (q0 == q1 + 1u) {
        phase_c64_t flipped[16];
        swap_qubits_in_u4x4(u4x4, flipped);
        phase_mps_apply_2q_svd(mps, q1, flipped, chi_max, eps_tol);
        return;
    }

    phase_c64_t sw[16];
    gate_swap(sw);
    size_t lo = q0 < q1 ? q0 : q1;
    size_t hi = q0 < q1 ? q1 : q0;
    /* Bring hi down to lo + 1 via adjacent SWAPs */
    for (size_t p = hi - 1u; p > lo; --p) {
        phase_mps_apply_2q_svd(mps, p, sw, chi_max, eps_tol);
    }
    if (q0 < q1) {
        phase_mps_apply_2q_svd(mps, lo, u4x4, chi_max, eps_tol);
    } else {
        phase_c64_t flipped[16];
        swap_qubits_in_u4x4(u4x4, flipped);
        phase_mps_apply_2q_svd(mps, lo, flipped, chi_max, eps_tol);
    }
    /* Restore qubit order */
    for (size_t p = lo + 1u; p < hi; ++p) {
        phase_mps_apply_2q_svd(mps, p, sw, chi_max, eps_tol);
    }
}

double phase_mps_expectation_local(
    const phase_mps_t *mps,
    size_t site,
    const phase_c64_t op2x2[4]
) {
    if (mps == NULL || site >= mps->n_qubits || op2x2 == NULL) {
        phase_trap("phase_mps_expectation_local: invalid arguments", __FILE__, __LINE__);
    }
    size_t max_dim = 1u;
    for (size_t q = 0u; q < mps->n_qubits; ++q) {
        if (mps->sites[q].chi_r > max_dim) max_dim = mps->sites[q].chi_r;
    }
    phase_c64_t *e_mat = (phase_c64_t *)calloc(max_dim * max_dim, sizeof(phase_c64_t));
    phase_c64_t *next = (phase_c64_t *)calloc(max_dim * max_dim, sizeof(phase_c64_t));
    phase_c64_t *tmp = (phase_c64_t *)calloc(max_dim * max_dim, sizeof(phase_c64_t));
    if (!e_mat || !next || !tmp) {
        free(e_mat); free(next); free(tmp);
        phase_trap("phase_mps_expectation_local: OOM", __FILE__, __LINE__);
    }
    e_mat[0] = c64_one();

    for (size_t q = 0u; q < mps->n_qubits; ++q) {
        const phase_mps_site_t *s = &mps->sites[q];
        size_t cl = s->chi_l;
        size_t cr = s->chi_r;
        memset(next, 0, cr * cr * sizeof(phase_c64_t));

        for (size_t sp_bra = 0u; sp_bra < 2u; ++sp_bra) {
            for (size_t sp_ket = 0u; sp_ket < 2u; ++sp_ket) {
                phase_c64_t op_val = (q == site)
                    ? op2x2[sp_bra * 2u + sp_ket]
                    : ((sp_bra == sp_ket) ? c64_one() : c64_zero());
                if (c64_norm2(op_val) == 0.0) {
                    continue;
                }
                memset(tmp, 0, cl * cr * sizeof(phase_c64_t));
                for (size_t lb = 0u; lb < cl; ++lb) {
                    for (size_t lk = 0u; lk < cl; ++lk) {
                        phase_c64_t ev = e_mat[lb * cl + lk];
                        if (ev.re == 0.0 && ev.im == 0.0) continue;
                        for (size_t rk = 0u; rk < cr; ++rk) {
                            phase_c64_t a = s->data[site_idx(s, lk, sp_ket, rk)];
                            tmp[lb * cr + rk] = c64_add(tmp[lb * cr + rk], c64_mul(ev, a));
                        }
                    }
                }
                for (size_t lb = 0u; lb < cl; ++lb) {
                    for (size_t rb = 0u; rb < cr; ++rb) {
                        phase_c64_t ac = c64_mul(c64_conj(s->data[site_idx(s, lb, sp_bra, rb)]), op_val);
                        if (ac.re == 0.0 && ac.im == 0.0) continue;
                        for (size_t rk = 0u; rk < cr; ++rk) {
                            next[rb * cr + rk] = c64_add(next[rb * cr + rk], c64_mul(ac, tmp[lb * cr + rk]));
                        }
                    }
                }
            }
        }
        memcpy(e_mat, next, cr * cr * sizeof(phase_c64_t));
    }

    double res = e_mat[0].re;
    free(e_mat);
    free(next);
    free(tmp);
    return res;
}

double phase_mps_exp_zz(const phase_mps_t *mps, size_t q0, size_t q1) {
    if (mps == NULL || q0 >= mps->n_qubits || q1 >= mps->n_qubits) {
        phase_trap("phase_mps_exp_zz: invalid qubit index", __FILE__, __LINE__);
    }
    size_t max_dim = 1u;
    for (size_t q = 0u; q < mps->n_qubits; ++q) {
        if (mps->sites[q].chi_r > max_dim) max_dim = mps->sites[q].chi_r;
    }
    phase_c64_t *e_mat = (phase_c64_t *)calloc(max_dim * max_dim, sizeof(phase_c64_t));
    phase_c64_t *next = (phase_c64_t *)calloc(max_dim * max_dim, sizeof(phase_c64_t));
    phase_c64_t *tmp = (phase_c64_t *)calloc(max_dim * max_dim, sizeof(phase_c64_t));
    if (!e_mat || !next || !tmp) {
        free(e_mat); free(next); free(tmp);
        phase_trap("phase_mps_exp_zz: OOM", __FILE__, __LINE__);
    }
    e_mat[0] = c64_one();

    for (size_t q = 0u; q < mps->n_qubits; ++q) {
        const phase_mps_site_t *s = &mps->sites[q];
        size_t cl = s->chi_l;
        size_t cr = s->chi_r;
        memset(next, 0, cr * cr * sizeof(phase_c64_t));

        for (size_t phys = 0u; phys < 2u; ++phys) {
            double sign = 1.0;
            if (phys == 1u) {
                if (q == q0) sign = -sign;
                if (q == q1) sign = -sign;
            }
            memset(tmp, 0, cl * cr * sizeof(phase_c64_t));
            for (size_t lb = 0u; lb < cl; ++lb) {
                for (size_t lk = 0u; lk < cl; ++lk) {
                    phase_c64_t ev = e_mat[lb * cl + lk];
                    if (ev.re == 0.0 && ev.im == 0.0) continue;
                    for (size_t rk = 0u; rk < cr; ++rk) {
                        phase_c64_t a = s->data[site_idx(s, lk, phys, rk)];
                        tmp[lb * cr + rk] = c64_add(tmp[lb * cr + rk], c64_mul(ev, a));
                    }
                }
            }
            for (size_t lb = 0u; lb < cl; ++lb) {
                for (size_t rb = 0u; rb < cr; ++rb) {
                    phase_c64_t ac = c64_scale(c64_conj(s->data[site_idx(s, lb, phys, rb)]), sign);
                    if (ac.re == 0.0 && ac.im == 0.0) continue;
                    for (size_t rk = 0u; rk < cr; ++rk) {
                        next[rb * cr + rk] = c64_add(next[rb * cr + rk], c64_mul(ac, tmp[lb * cr + rk]));
                    }
                }
            }
        }
        memcpy(e_mat, next, cr * cr * sizeof(phase_c64_t));
    }

    double res = e_mat[0].re;
    free(e_mat);
    free(next);
    free(tmp);
    return res;
}

double phase_mps_bond_entropy(const phase_mps_t *mps, size_t bond) {
    if (mps == NULL || mps->n_qubits < 2u || bond >= mps->n_qubits - 1u) {
        phase_trap("phase_mps_bond_entropy: invalid bond index", __FILE__, __LINE__);
    }
    phase_mps_t *tmp = phase_mps_clone(mps);
    phase_mps_move_center(tmp, bond);
    const phase_mps_site_t *s = &tmp->sites[bond];
    size_t rows = s->chi_l * 2u;
    size_t cols = s->chi_r;
    size_t r = rows < cols ? rows : cols;

    phase_c64_t *u = (phase_c64_t *)malloc(rows * r * sizeof(phase_c64_t));
    double *sv = (double *)malloc(r * sizeof(double));
    phase_c64_t *vt = (phase_c64_t *)malloc(r * cols * sizeof(phase_c64_t));
    if (!u || !sv || !vt) {
        free(u); free(sv); free(vt);
        phase_mps_free(tmp);
        phase_trap("phase_mps_bond_entropy: OOM", __FILE__, __LINE__);
    }
    if (phase_tensor_c64_svd(s->data, rows, cols, u, sv, vt) != 0) {
        free(u); free(sv); free(vt);
        phase_mps_free(tmp);
        phase_trap("phase_mps_bond_entropy: SVD failed", __FILE__, __LINE__);
    }

    double norm2 = 0.0;
    for (size_t k = 0u; k < r; ++k) {
        norm2 += sv[k] * sv[k];
    }
    double entropy = 0.0;
    if (norm2 > 0.0) {
        for (size_t k = 0u; k < r; ++k) {
            double p = (sv[k] * sv[k]) / norm2;
            if (p > 1e-15) {
                entropy -= p * log(p);
            }
        }
    }

    free(u);
    free(sv);
    free(vt);
    phase_mps_free(tmp);
    return entropy;
}

double phase_mps_truncation_error(const phase_mps_t *mps) {
    return mps ? mps->trunc_err_sum : 0.0;
}

static _Thread_local double g_mps_last_trunc_err = 0.0;
static _Thread_local size_t g_mps_last_max_chi = 0u;

void phase_mps_record_last_cert(double trunc_err, size_t max_chi) {
    g_mps_last_trunc_err = trunc_err;
    g_mps_last_max_chi = max_chi;
}

double phase_mps_last_truncation_error(void) {
    return g_mps_last_trunc_err;
}

size_t phase_mps_last_max_bond_dim(void) {
    return g_mps_last_max_chi;
}

bool phase_mps_measure_z(phase_mps_t *mps, size_t site, double u01) {
    if (!mps || site >= mps->n_qubits) {
        phase_trap("phase_mps_measure_z: site out of bounds", __FILE__, __LINE__);
    }
    if (isnan(u01) || u01 < 0.0) {
        u01 = 0.0;
    } else if (u01 >= 1.0) {
        u01 = 1.0 - 0x1.0p-53;
    }
    phase_mps_move_center(mps, site);
    phase_mps_site_t *s = &mps->sites[site];
    const size_t cl = s->chi_l;
    const size_t cr = s->chi_r;

    double max_abs = 0.0;
    for (size_t l = 0u; l < cl; ++l) {
        for (size_t r = 0u; r < cr; ++r) {
            phase_c64_t a0 = s->data[site_idx(s, l, 0u, r)];
            phase_c64_t a1 = s->data[site_idx(s, l, 1u, r)];
            double m0 = fmax(fabs(a0.re), fabs(a0.im));
            double m1 = fmax(fabs(a1.re), fabs(a1.im));
            if (m0 > max_abs) max_abs = m0;
            if (m1 > max_abs) max_abs = m1;
        }
    }
    if (!isfinite(max_abs) || max_abs == 0.0) {
        return false;
    }
    int exp_scale = 0;
    (void)frexp(max_abs, &exp_scale);

    double p0 = 0.0;
    double p1 = 0.0;
    for (size_t l = 0u; l < cl; ++l) {
        for (size_t r = 0u; r < cr; ++r) {
            phase_c64_t a0 = s->data[site_idx(s, l, 0u, r)];
            phase_c64_t a1 = s->data[site_idx(s, l, 1u, r)];
            double r0 = ldexp(a0.re, -exp_scale);
            double i0 = ldexp(a0.im, -exp_scale);
            double r1 = ldexp(a1.re, -exp_scale);
            double i1 = ldexp(a1.im, -exp_scale);
            p0 += r0 * r0 + i0 * i0;
            p1 += r1 * r1 + i1 * i1;
        }
    }
    const double tot = p0 + p1;
    const bool outcome = (p1 > 0.0) && (p0 <= 0.0 || (tot > 0.0 && u01 >= (p0 / tot)));
    const size_t keep_phys = outcome ? 1u : 0u;
    const size_t zero_phys = outcome ? 0u : 1u;
    const double p_keep = outcome ? p1 : p0;
    const double inv_norm = (p_keep > 0.0) ? (1.0 / sqrt(p_keep)) : 0.0;
    for (size_t l = 0u; l < cl; ++l) {
        for (size_t r = 0u; r < cr; ++r) {
            phase_c64_t *pk = &s->data[site_idx(s, l, keep_phys, r)];
            pk->re = ldexp(pk->re, -exp_scale) * inv_norm;
            pk->im = ldexp(pk->im, -exp_scale) * inv_norm;
            phase_c64_t *pz = &s->data[site_idx(s, l, zero_phys, r)];
            pz->re = 0.0;
            pz->im = 0.0;
        }
    }
    return outcome;
}

void phase_mps_reset_z(phase_mps_t *mps, size_t site, double u01) {
    if (phase_mps_measure_z(mps, site, u01)) {
        const phase_c64_t x_gate[4] = {
            { 0.0, 0.0 }, { 1.0, 0.0 },
            { 1.0, 0.0 }, { 0.0, 0.0 }
        };
        phase_mps_apply_1q(mps, site, x_gate);
    }
}

size_t phase_mps_max_bond_dim(const phase_mps_t *mps) {
    if (!mps) return 0u;
    size_t m = 1u;
    for (size_t q = 0u; q < mps->n_qubits; ++q) {
        if (mps->sites[q].chi_r > m) m = mps->sites[q].chi_r;
    }
    return m;
}

size_t phase_mps_peak_bytes(const phase_mps_t *mps) {
    return mps ? mps->peak_bytes : 0u;
}

size_t phase_mps_n_qubits(const phase_mps_t *mps) {
    return mps ? mps->n_qubits : 0u;
}

phase_c64_t phase_mps_inner_product(const phase_mps_t *bra, const phase_mps_t *ket) {
    if (!bra || !ket || bra->n_qubits != ket->n_qubits) {
        phase_trap("phase_mps_inner_product: incompatible MPS", __FILE__, __LINE__);
    }
    size_t max_b = 1u;
    size_t max_k = 1u;
    for (size_t q = 0u; q < bra->n_qubits; ++q) {
        if (bra->sites[q].chi_r > max_b) max_b = bra->sites[q].chi_r;
        if (ket->sites[q].chi_r > max_k) max_k = ket->sites[q].chi_r;
    }
    phase_c64_t *e_mat = (phase_c64_t *)calloc(max_b * max_k, sizeof(phase_c64_t));
    phase_c64_t *next = (phase_c64_t *)calloc(max_b * max_k, sizeof(phase_c64_t));
    phase_c64_t *tmp = (phase_c64_t *)calloc(max_b * max_k, sizeof(phase_c64_t));
    if (!e_mat || !next || !tmp) {
        free(e_mat); free(next); free(tmp);
        phase_trap("phase_mps_inner_product: OOM", __FILE__, __LINE__);
    }
    e_mat[0] = c64_one();

    for (size_t q = 0u; q < bra->n_qubits; ++q) {
        const phase_mps_site_t *sb = &bra->sites[q];
        const phase_mps_site_t *sk = &ket->sites[q];
        size_t bl = sb->chi_l, br = sb->chi_r;
        size_t kl = sk->chi_l, kr = sk->chi_r;
        memset(next, 0, br * kr * sizeof(phase_c64_t));

        for (size_t phys = 0u; phys < 2u; ++phys) {
            memset(tmp, 0, bl * kr * sizeof(phase_c64_t));
            for (size_t lb = 0u; lb < bl; ++lb) {
                for (size_t lk = 0u; lk < kl; ++lk) {
                    phase_c64_t ev = e_mat[lb * kl + lk];
                    if (ev.re == 0.0 && ev.im == 0.0) continue;
                    for (size_t rk = 0u; rk < kr; ++rk) {
                        phase_c64_t a = sk->data[site_idx(sk, lk, phys, rk)];
                        tmp[lb * kr + rk] = c64_add(tmp[lb * kr + rk], c64_mul(ev, a));
                    }
                }
            }
            for (size_t lb = 0u; lb < bl; ++lb) {
                for (size_t rb = 0u; rb < br; ++rb) {
                    phase_c64_t ac = c64_conj(sb->data[site_idx(sb, lb, phys, rb)]);
                    if (ac.re == 0.0 && ac.im == 0.0) continue;
                    for (size_t rk = 0u; rk < kr; ++rk) {
                        next[rb * kr + rk] = c64_add(next[rb * kr + rk], c64_mul(ac, tmp[lb * kr + rk]));
                    }
                }
            }
        }
        memcpy(e_mat, next, br * kr * sizeof(phase_c64_t));
    }
    phase_c64_t out = e_mat[0];
    free(e_mat);
    free(next);
    free(tmp);
    return out;
}

int phase_mps_to_dense(
    const phase_mps_t *mps,
    phase_c64_t *out_amps,
    size_t max_amps
) {
    if (!mps || !out_amps || mps->n_qubits > 20u) {
        return -1;
    }
    size_t num_amps = (size_t)1u << mps->n_qubits;
    if (max_amps < num_amps) {
        return -1;
    }
    size_t max_chi = phase_mps_max_bond_dim(mps);
    phase_c64_t *cur = (phase_c64_t *)malloc(max_chi * sizeof(phase_c64_t));
    phase_c64_t *nxt = (phase_c64_t *)malloc(max_chi * sizeof(phase_c64_t));
    if (!cur || !nxt) {
        free(cur); free(nxt);
        return -1;
    }

    for (size_t idx = 0u; idx < num_amps; ++idx) {
        cur[0] = c64_one();
        for (size_t q = 0u; q < mps->n_qubits; ++q) {
            size_t bit = (idx >> q) & 1u;
            const phase_mps_site_t *s = &mps->sites[q];
            for (size_t r = 0u; r < s->chi_r; ++r) {
                nxt[r] = c64_zero();
            }
            for (size_t l = 0u; l < s->chi_l; ++l) {
                phase_c64_t vl = cur[l];
                for (size_t r = 0u; r < s->chi_r; ++r) {
                    nxt[r] = c64_add(nxt[r], c64_mul(vl, s->data[site_idx(s, l, bit, r)]));
                }
            }
            memcpy(cur, nxt, s->chi_r * sizeof(phase_c64_t));
        }
        out_amps[idx] = cur[0];
    }

    free(cur);
    free(nxt);
    return 0;
}

/* =========================================================================
 * MPS VQE Reverse-Mode Adjoint AD (chi_lam >= 3 * chi_psi + N<=26 fallback)
 * ========================================================================= */

double phase_mps_ising_energy(
    const phase_mps_t *psi,
    const phase_ising_ham_t *ham
) {
    if (!psi || !ham || ham->n_qubits != psi->n_qubits) {
        phase_trap("phase_mps_ising_energy: invalid Hamiltonian or MPS", __FILE__, __LINE__);
    }
    phase_c64_t op_z[4] = {
        c64_one(), c64_zero(),
        c64_zero(), c64_new(-1.0, 0.0)
    };
    phase_c64_t op_x[4] = {
        c64_zero(), c64_one(),
        c64_one(), c64_zero()
    };
    double e = 0.0;
    for (size_t q = 0u; q < psi->n_qubits; ++q) {
        if (ham->hz != NULL && ham->hz[q] != 0.0) {
            e += ham->hz[q] * phase_mps_expectation_local(psi, q, op_z);
        }
        if (ham->hx != NULL && ham->hx[q] != 0.0) {
            e += ham->hx[q] * phase_mps_expectation_local(psi, q, op_x);
        }
        if (q + 1u < psi->n_qubits && ham->jzz != NULL && ham->jzz[q] != 0.0) {
            e += ham->jzz[q] * phase_mps_exp_zz(psi, q, q + 1u);
        }
    }
    return e;
}

/* Exact D=3 MPO application: |lam> = H |psi>, allocating bond dims up to chi_lam (>= 3 * chi_psi) */
phase_mps_t *phase_mps_apply_ising_mpo(
    const phase_mps_t *psi,
    const phase_ising_ham_t *ham,
    size_t chi_lam
) {
    if (!psi || !ham || ham->n_qubits != psi->n_qubits) {
        phase_trap("phase_mps_apply_ising_mpo: invalid arguments", __FILE__, __LINE__);
    }
    size_t n = psi->n_qubits;
    size_t min_lam = 0u;
    if (mul_overflow_size(3u, psi->max_chi, &min_lam)) {
        phase_trap("phase_mps_apply_ising_mpo: chi_lam overflow", __FILE__, __LINE__);
    }
    size_t eff_chi_lam = (chi_lam < min_lam) ? min_lam : chi_lam;

    phase_mps_t *lam = (phase_mps_t *)calloc(1u, sizeof(phase_mps_t));
    if (!lam) phase_trap("phase_mps_apply_ising_mpo: OOM", __FILE__, __LINE__);
    lam->sites = (phase_mps_site_t *)calloc(n, sizeof(phase_mps_site_t));
    if (!lam->sites) {
        free(lam);
        phase_trap("phase_mps_apply_ising_mpo: OOM sites", __FILE__, __LINE__);
    }
    lam->n_qubits = n;
    lam->max_chi = eff_chi_lam;
    lam->center = 0u;
    lam->trunc_err_sum = 0.0;

    if (n == 1u) {
        double hz0 = ham->hz ? ham->hz[0] : 0.0;
        double hx0 = ham->hx ? ham->hx[0] : 0.0;
        phase_c64_t h0[4] = {
            c64_new(hz0, 0.0), c64_new(hx0, 0.0),
            c64_new(hx0, 0.0), c64_new(-hz0, 0.0)
        };
        lam->sites[0].chi_l = 1u;
        lam->sites[0].chi_r = 1u;
        lam->sites[0].data = (phase_c64_t *)malloc(2u * sizeof(phase_c64_t));
        if (!lam->sites[0].data) {
            phase_mps_free(lam);
            phase_trap("phase_mps_apply_ising_mpo: OOM site 0", __FILE__, __LINE__);
        }
        memcpy(lam->sites[0].data, psi->sites[0].data, 2u * sizeof(phase_c64_t));
        phase_mps_apply_1q(lam, 0u, h0);
        mps_update_peak(lam);
        return lam;
    }

    /* Bond states: 0 = I_done, 1 = Z_pending, 2 = start */
    for (size_t q = 0u; q < n; ++q) {
        size_t dl = (q == 0u) ? 1u : 3u;
        size_t dr = (q + 1u == n) ? 1u : 3u;
        const phase_mps_site_t *ps = &psi->sites[q];
        size_t cl = 0u, cr = 0u, tmp_e = 0u, elems = 0u, bytes = 0u;
        if (mul_overflow_size(dl, ps->chi_l, &cl) ||
            mul_overflow_size(dr, ps->chi_r, &cr) ||
            mul_overflow_size(cl, 2u, &tmp_e) ||
            mul_overflow_size(tmp_e, cr, &elems) ||
            mul_overflow_size(elems, sizeof(phase_c64_t), &bytes)) {
            phase_mps_free(lam);
            phase_trap("phase_mps_apply_ising_mpo: site size overflow", __FILE__, __LINE__);
        }
        phase_c64_t *data = (phase_c64_t *)calloc(elems, sizeof(phase_c64_t));
        if (!data) {
            phase_mps_free(lam);
            phase_trap("phase_mps_apply_ising_mpo: OOM site", __FILE__, __LINE__);
        }

        double hz = ham->hz ? ham->hz[q] : 0.0;
        double hx = ham->hx ? ham->hx[q] : 0.0;
        double jzz = (q + 1u < n && ham->jzz) ? ham->jzz[q] : 0.0;

        /* Build 2x2 local operator table W[wl_slot, wr_slot][s_out * 2 + s_in] */
        for (size_t wl_slot = 0u; wl_slot < dl; ++wl_slot) {
            size_t wl = (q == 0u) ? 2u : wl_slot;
            for (size_t wr_slot = 0u; wr_slot < dr; ++wr_slot) {
                size_t wr = (q + 1u == n) ? 0u : wr_slot;
                phase_c64_t wop[4] = {c64_zero(), c64_zero(), c64_zero(), c64_zero()};
                if (wl == 0u && wr == 0u) {
                    wop[0] = c64_one();
                    wop[3] = c64_one();
                } else if (wl == 1u && wr == 0u) {
                    wop[0] = c64_one();
                    wop[3] = c64_new(-1.0, 0.0);
                } else if (wl == 2u && wr == 2u) {
                    wop[0] = c64_one();
                    wop[3] = c64_one();
                } else if (wl == 2u && wr == 1u) {
                    wop[0] = c64_new(jzz, 0.0);
                    wop[3] = c64_new(-jzz, 0.0);
                } else if (wl == 2u && wr == 0u) {
                    wop[0] = c64_new(hz, 0.0);
                    wop[1] = c64_new(hx, 0.0);
                    wop[2] = c64_new(hx, 0.0);
                    wop[3] = c64_new(-hz, 0.0);
                } else {
                    continue;
                }

                for (size_t lp = 0u; lp < ps->chi_l; ++lp) {
                    size_t ln = wl_slot * ps->chi_l + lp;
                    for (size_t rp = 0u; rp < ps->chi_r; ++rp) {
                        size_t rn = wr_slot * ps->chi_r + rp;
                        phase_c64_t p0 = ps->data[site_idx(ps, lp, 0u, rp)];
                        phase_c64_t p1 = ps->data[site_idx(ps, lp, 1u, rp)];
                        phase_c64_t o0 = c64_add(c64_mul(wop[0], p0), c64_mul(wop[1], p1));
                        phase_c64_t o1 = c64_add(c64_mul(wop[2], p0), c64_mul(wop[3], p1));
                        data[(ln * 2u + 0u) * cr + rn] = c64_add(data[(ln * 2u + 0u) * cr + rn], o0);
                        data[(ln * 2u + 1u) * cr + rn] = c64_add(data[(ln * 2u + 1u) * cr + rn], o1);
                    }
                }
            }
        }
        lam->sites[q].chi_l = cl;
        lam->sites[q].chi_r = cr;
        lam->sites[q].data = data;
    }
    if (n > 1u) {
        lam->center = n - 1u;
        phase_mps_move_center(lam, 0u);
    }
    mps_update_peak(lam);
    return lam;
}

static void build_1q_gate_and_deriv(
    phase_vqe_gate_kind_t kind,
    double theta,
    bool adjoint,
    phase_c64_t u[4],
    phase_c64_t du[4]
) {
    memset(u, 0, 4u * sizeof(phase_c64_t));
    memset(du, 0, 4u * sizeof(phase_c64_t));
    double s = 0.0, c = 1.0;
    switch (kind) {
        case PHASE_GATE_H: {
            double inv_s2 = 0.70710678118654752440;
            u[0] = c64_new(inv_s2, 0.0); u[1] = c64_new(inv_s2, 0.0);
            u[2] = c64_new(inv_s2, 0.0); u[3] = c64_new(-inv_s2, 0.0);
            break;
        }
        case PHASE_GATE_X: {
            u[1] = c64_one();
            u[2] = c64_one();
            break;
        }
        case PHASE_GATE_RX: {
            double ang = adjoint ? -0.5 * theta : 0.5 * theta;
            s = sin(ang);
            c = cos(ang);
            u[0] = c64_new(c, 0.0);  u[1] = c64_new(0.0, -s);
            u[2] = c64_new(0.0, -s); u[3] = c64_new(c, 0.0);
            double dc = -0.5 * sin(0.5 * theta);
            double ds = 0.5 * cos(0.5 * theta);
            du[0] = c64_new(dc, 0.0);  du[1] = c64_new(0.0, -ds);
            du[2] = c64_new(0.0, -ds); du[3] = c64_new(dc, 0.0);
            break;
        }
        case PHASE_GATE_RY: {
            double ang = adjoint ? -0.5 * theta : 0.5 * theta;
            s = sin(ang);
            c = cos(ang);
            u[0] = c64_new(c, 0.0); u[1] = c64_new(-s, 0.0);
            u[2] = c64_new(s, 0.0); u[3] = c64_new(c, 0.0);
            double dc = -0.5 * sin(0.5 * theta);
            double ds = 0.5 * cos(0.5 * theta);
            du[0] = c64_new(dc, 0.0); du[1] = c64_new(-ds, 0.0);
            du[2] = c64_new(ds, 0.0); du[3] = c64_new(dc, 0.0);
            break;
        }
        case PHASE_GATE_RZ: {
            double ang = adjoint ? -0.5 * theta : 0.5 * theta;
            s = sin(ang);
            c = cos(ang);
            u[0] = c64_new(c, -s);
            u[3] = c64_new(c, s);
            double dc = -0.5 * sin(0.5 * theta);
            double ds = 0.5 * cos(0.5 * theta);
            du[0] = c64_new(dc, -ds);
            du[3] = c64_new(dc, ds);
            break;
        }
        default:
            break;
    }
}

static void build_2q_gate_and_deriv(
    phase_vqe_gate_kind_t kind,
    double theta,
    bool adjoint,
    phase_c64_t u[16],
    phase_c64_t du[16]
) {
    memset(u, 0, 16u * sizeof(phase_c64_t));
    memset(du, 0, 16u * sizeof(phase_c64_t));
    switch (kind) {
        case PHASE_GATE_CNOT:
            u[0 * 4u + 0u] = c64_one();
            u[1 * 4u + 1u] = c64_one();
            u[2 * 4u + 3u] = c64_one();
            u[3 * 4u + 2u] = c64_one();
            break;
        case PHASE_GATE_CZ:
            u[0 * 4u + 0u] = c64_one();
            u[1 * 4u + 1u] = c64_one();
            u[2 * 4u + 2u] = c64_one();
            u[3 * 4u + 3u] = c64_new(-1.0, 0.0);
            break;
        case PHASE_GATE_RZZ: {
            double ang = adjoint ? -0.5 * theta : 0.5 * theta;
            double c = cos(ang);
            double s = sin(ang);
            u[0 * 4u + 0u] = c64_new(c, -s);
            u[1 * 4u + 1u] = c64_new(c, s);
            u[2 * 4u + 2u] = c64_new(c, s);
            u[3 * 4u + 3u] = c64_new(c, -s);
            double dc = -0.5 * sin(0.5 * theta);
            double ds = 0.5 * cos(0.5 * theta);
            du[0 * 4u + 0u] = c64_new(dc, -ds);
            du[1 * 4u + 1u] = c64_new(dc, ds);
            du[2 * 4u + 2u] = c64_new(dc, ds);
            du[3 * 4u + 3u] = c64_new(dc, -ds);
            break;
        }
        default:
            break;
    }
}

static bool gate_is_2q(phase_vqe_gate_kind_t k) {
    return k == PHASE_GATE_CNOT || k == PHASE_GATE_CZ || k == PHASE_GATE_RZZ;
}

static void apply_vqe_gate(
    phase_mps_t *mps,
    const phase_vqe_gate_t *g,
    const double *theta,
    size_t n_params,
    bool adjoint,
    size_t chi_cap
) {
    double tval = (g->param_idx >= 0 && (size_t)g->param_idx < n_params && theta != NULL)
        ? theta[g->param_idx] : 0.0;
    if (gate_is_2q(g->kind)) {
        phase_c64_t u[16], du[16];
        build_2q_gate_and_deriv(g->kind, tval, adjoint, u, du);
        phase_mps_apply_2q_pair(mps, g->q0, g->q1, u, chi_cap, 1e-14);
    } else {
        phase_c64_t u[4], du[4];
        build_1q_gate_and_deriv(g->kind, tval, adjoint, u, du);
        phase_mps_apply_1q(mps, g->q0, u);
    }
}

static int run_vqe_grad_once(
    size_t n_qubits,
    size_t chi_psi,
    size_t chi_lam,
    const phase_vqe_gate_t *gates,
    size_t n_gates,
    const double *theta,
    size_t n_params,
    const phase_ising_ham_t *ham,
    double *grads_out,
    double *energy_out,
    double *trunc_err_out
) {
    for (size_t i = 0u; i < n_params; ++i) {
        grads_out[i] = 0.0;
    }

    enum { CKPT_STRIDE = 8 };
    size_t n_ckpts = (n_gates / CKPT_STRIDE) + 1u;
    phase_mps_t **ckpts = (phase_mps_t **)calloc(n_ckpts, sizeof(phase_mps_t *));
    if (!ckpts) return -1;

    phase_mps_t *psi = phase_mps_zeros(n_qubits, chi_psi);
    for (size_t g = 0u; g < n_gates; ++g) {
        if ((g % CKPT_STRIDE) == 0u) {
            ckpts[g / CKPT_STRIDE] = phase_mps_clone(psi);
        }
        apply_vqe_gate(psi, &gates[g], theta, n_params, false, chi_psi);
    }

    double energy = phase_mps_ising_energy(psi, ham);
    phase_mps_t *lam = phase_mps_apply_ising_mpo(psi, ham, chi_lam);

    /* Reverse-mode sweep over gates using exact forward checkpoints on truncated segments */
    for (size_t seg_end = n_gates; seg_end > 0u;) {
        size_t seg_idx = (seg_end - 1u) / CKPT_STRIDE;
        size_t seg_start = seg_idx * CKPT_STRIDE;
        size_t seg_len = seg_end - seg_start;

        phase_mps_t *seg_states[CKPT_STRIDE + 1];
        seg_states[0] = ckpts[seg_idx];
        ckpts[seg_idx] = NULL;
        for (size_t off = 0u; off < seg_len; ++off) {
            seg_states[off + 1u] = phase_mps_clone(seg_states[off]);
            apply_vqe_gate(seg_states[off + 1u], &gates[seg_start + off], theta, n_params, false, chi_psi);
        }

        for (size_t off_rev = seg_len; off_rev > 0u; --off_rev) {
            size_t off = off_rev - 1u;
            const phase_vqe_gate_t *g = &gates[seg_start + off];
            phase_mps_t *psi_before = seg_states[off];

            if (g->param_idx >= 0 && (size_t)g->param_idx < n_params) {
                double tval = theta[g->param_idx];
                phase_mps_t *d_psi = phase_mps_clone(psi_before);
                if (gate_is_2q(g->kind)) {
                    phase_c64_t u[16], du[16];
                    build_2q_gate_and_deriv(g->kind, tval, false, u, du);
                    phase_mps_apply_2q_pair(d_psi, g->q0, g->q1, du, chi_psi, 1e-15);
                } else {
                    phase_c64_t u[4], du[4];
                    build_1q_gate_and_deriv(g->kind, tval, false, u, du);
                    phase_mps_apply_1q(d_psi, g->q0, du);
                }
                phase_c64_t ip = phase_mps_inner_product(lam, d_psi);
                grads_out[g->param_idx] += 2.0 * ip.re;
                phase_mps_free(d_psi);
            }

            apply_vqe_gate(lam, g, theta, n_params, true, chi_lam);
        }

        for (size_t off = 0u; off <= seg_len; ++off) {
            phase_mps_free(seg_states[off]);
        }
        seg_end = seg_start;
    }

    double total_trunc = psi->trunc_err_sum + lam->trunc_err_sum;
    for (size_t c = 0u; c < n_ckpts; ++c) {
        phase_mps_free(ckpts[c]);
    }
    free(ckpts);
    phase_mps_free(psi);
    phase_mps_free(lam);

    *energy_out = energy;
    *trunc_err_out = total_trunc;
    return 0;
}

int phase_mps_vqe_grad(
    phase_region_t *reg,
    size_t n_qubits,
    size_t chi_psi,
    const phase_vqe_gate_t *gates,
    size_t n_gates,
    const double *theta,
    size_t n_params,
    const phase_ising_ham_t *ham,
    phase_mps_ad_result_t *out
) {
    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (!reg || !ham || n_qubits == 0u || ham->n_qubits != n_qubits ||
        (n_gates > 0u && !gates) || (n_params > 0u && !theta)) {
        return -1;
    }
    for (size_t i = 0u; i < n_gates; ++i) {
        const phase_vqe_gate_t *g = &gates[i];
        int kind_int = (int)g->kind;
        if (kind_int < (int)PHASE_GATE_H || kind_int > (int)PHASE_GATE_RZZ) {
            return -1;
        }
        if (g->q0 >= n_qubits || g->q1 >= n_qubits) {
            return -1;
        }
        if (gate_is_2q(g->kind) && g->q0 == g->q1) {
            return -1;
        }
        if (g->param_idx >= 0 && (size_t)g->param_idx >= n_params) {
            return -1;
        }
    }
    for (size_t i = 0u; i < n_params; ++i) {
        if (!isfinite(theta[i])) {
            return -1;
        }
    }
    if (ham->hx != NULL) {
        for (size_t q = 0u; q < n_qubits; ++q) {
            if (!isfinite(ham->hx[q])) {
                return -1;
            }
        }
    }
    if (ham->hz != NULL) {
        for (size_t q = 0u; q < n_qubits; ++q) {
            if (!isfinite(ham->hz[q])) {
                return -1;
            }
        }
    }
    if (ham->jzz != NULL && n_qubits > 1u) {
        for (size_t q = 0u; q + 1u < n_qubits; ++q) {
            if (!isfinite(ham->jzz[q])) {
                return -1;
            }
        }
    }

    size_t eff_chi_psi = chi_psi < 1u ? 1u : chi_psi;
    size_t eff_chi_lam = 0u;
    if (mul_overflow_size(eff_chi_psi, 3u, &eff_chi_lam)) {
        return -1;
    }

    size_t grad_count = (n_params == 0u ? 1u : n_params);
    size_t grad_bytes = 0u;
    if (mul_overflow_size(grad_count, sizeof(double), &grad_bytes)) {
        return -1;
    }
    double *grads = (double *)phase_region_alloc(reg, grad_bytes, PHASE_CACHELINE_ALIGN);
    if (!grads) {
        return -1;
    }
    memset(grads, 0, grad_bytes);

    double energy = 0.0;
    double trunc_err = 0.0;
    if (run_vqe_grad_once(n_qubits, eff_chi_psi, eff_chi_lam, gates, n_gates, theta, n_params,
                          ham, grads, &energy, &trunc_err) != 0) {
        return -1;
    }

    out->grads = grads;
    out->n_params = n_params;
    out->energy = energy;
    out->chi_psi = eff_chi_psi;
    out->chi_lam = eff_chi_lam;
    out->initial_trunc_err = trunc_err;
    out->trunc_err = trunc_err;
    out->fallback_triggered = false;
    out->warning[0] = '\0';

    if ((!isfinite(trunc_err) || trunc_err > 1e-4) && n_qubits <= 26u) {
        out->fallback_triggered = true;
        size_t fb_chi_psi = 0u;
        if (mul_overflow_size(eff_chi_psi, 4u, &fb_chi_psi) || fb_chi_psi > 64u) {
            fb_chi_psi = 64u;
        }
        if (fb_chi_psi < 16u) fb_chi_psi = 16u;
        size_t fb_chi_lam = 0u;
        if (mul_overflow_size(fb_chi_psi, 3u, &fb_chi_lam)) {
            return -1;
        }
        snprintf(
            out->warning,
            sizeof(out->warning),
            "MPS trunc_err=%.3e > 1e-4 on N=%zu (<=26); auto-fallback to chi_psi=%zu, chi_lam=%zu",
            trunc_err,
            n_qubits,
            fb_chi_psi,
            fb_chi_lam
        );
        double fb_energy = 0.0;
        double fb_trunc = 0.0;
        if (run_vqe_grad_once(n_qubits, fb_chi_psi, fb_chi_lam, gates, n_gates, theta, n_params,
                              ham, grads, &fb_energy, &fb_trunc) == 0) {
            out->energy = fb_energy;
            out->chi_psi = fb_chi_psi;
            out->chi_lam = fb_chi_lam;
            out->trunc_err = fb_trunc;
        }
    }
    return 0;
}

/* =========================================================================
 * Zero-Pack RTL GCD MpoLinear + Region-Scoped Reverse-Mode AD
 * ========================================================================= */

typedef struct {
    size_t r_in;
    size_t out_d;
    size_t in_d;
    size_t r_out;
    size_t len;
    float *data;  /* [r_in][in_d][out_d][r_out] (LTR) */
    float *w_rtl; /* [in_d * r_out][out_d * r_in] (Zero-Pack RTL GEMM) */
} mpo_core_c_t;

struct phase_mpo_linear {
    size_t dims[4];
    size_t d_tot;
    size_t total_params;
    mpo_core_c_t cores[4];
};

struct phase_mpo_ad_region {
    phase_region_t *tape_reg;
    phase_region_t *ext_reg;
    bool tape_valid;
    const phase_mpo_linear_t *tape_mpo;
    size_t tape_batch;
    size_t cap_batch;
    size_t cap_d_tot;
    size_t cap_r3;
    size_t cap_r2;
    size_t cap_r1;
    size_t cap_work;
    size_t cap_dw;
    float *h3;
    float *h2;
    float *h1;
    float *work_a;
    float *work_b;
    float *dw_partials;
};

static void sync_core_rtl_c(mpo_core_c_t *c) {
    size_t d = c->in_d;
    size_t r_in = c->r_in;
    size_t r_out = c->r_out;
    for (size_t ri = 0u; ri < r_in; ++ri) {
        for (size_t ik = 0u; ik < d; ++ik) {
            for (size_t ok = 0u; ok < d; ++ok) {
                for (size_t ro = 0u; ro < r_out; ++ro) {
                    float v = c->data[((ri * d + ik) * d + ok) * r_out + ro];
                    c->w_rtl[(ik * r_out + ro) * (d * r_in) + (ok * r_in + ri)] = v;
                }
            }
        }
    }
}

phase_mpo_linear_t *phase_mpo_linear_create(
    const size_t dims[4],
    const size_t ranks[5],
    uint64_t seed
) {
    if (!dims || !ranks || ranks[0] != 1u || ranks[4] != 1u) {
        phase_trap("phase_mpo_linear_create: invalid dims or ranks (ranks[0] and ranks[4] must be 1)",
                   __FILE__, __LINE__);
    }
    size_t d_tot = 1u;
    for (size_t k = 0u; k < 4u; ++k) {
        if (dims[k] == 0u || ranks[k] == 0u || ranks[k + 1u] == 0u) {
            return NULL;
        }
        if (mul_overflow_size(d_tot, dims[k], &d_tot)) {
            return NULL;
        }
    }
    size_t core_lens[4];
    size_t total_p = 0u;
    for (size_t k = 0u; k < 4u; ++k) {
        size_t tmp = 0u;
        size_t len = 0u;
        size_t bytes = 0u;
        if (mul_overflow_size(ranks[k], dims[k], &tmp) ||
            mul_overflow_size(tmp, dims[k], &tmp) ||
            mul_overflow_size(tmp, ranks[k + 1u], &len) ||
            mul_overflow_size(len, sizeof(float), &bytes)) {
            return NULL;
        }
        if (total_p > SIZE_MAX - len) {
            return NULL;
        }
        core_lens[k] = len;
        total_p += len;
    }

    phase_mpo_linear_t *mpo = (phase_mpo_linear_t *)calloc(1u, sizeof(phase_mpo_linear_t));
    if (!mpo) return NULL;
    for (size_t k = 0u; k < 4u; ++k) {
        mpo->dims[k] = dims[k];
    }
    mpo->d_tot = d_tot;

    uint64_t s = seed;
    for (size_t k = 0u; k < 4u; ++k) {
        size_t r_in = ranks[k];
        size_t r_out = ranks[k + 1u];
        size_t d = dims[k];
        size_t len = core_lens[k];
        mpo->cores[k].r_in = r_in;
        mpo->cores[k].in_d = d;
        mpo->cores[k].out_d = d;
        mpo->cores[k].r_out = r_out;
        mpo->cores[k].len = len;
        mpo->cores[k].data = (float *)phase_aligned_alloc(128u, len * sizeof(float));
        mpo->cores[k].w_rtl = (float *)phase_aligned_alloc(128u, len * sizeof(float));
        if (!mpo->cores[k].data || !mpo->cores[k].w_rtl) {
            phase_mpo_linear_free(mpo);
            return NULL;
        }
        for (size_t i = 0u; i < len; ++i) {
            s += 0x9e3779b97f4a7c15ULL;
            uint64_t z = s;
            z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
            z ^= z >> 31u;
            mpo->cores[k].data[i] = (((float)(z >> 40u)) / (float)(1u << 24u) * 2.0f - 1.0f) * 0.25f;
        }
        sync_core_rtl_c(&mpo->cores[k]);
    }
    mpo->total_params = total_p;
    return mpo;
}

phase_mpo_linear_t *phase_mpo_linear_from_cores(
    const size_t dims[4],
    const size_t ranks[5],
    const float *const cores_ltr[4]
) {
    phase_mpo_linear_t *mpo = phase_mpo_linear_create(dims, ranks, 0ULL);
    if (!mpo) return NULL;
    if (cores_ltr != NULL) {
        for (size_t k = 0u; k < 4u; ++k) {
            if (cores_ltr[k] != NULL) {
                memcpy(mpo->cores[k].data, cores_ltr[k], mpo->cores[k].len * sizeof(float));
                sync_core_rtl_c(&mpo->cores[k]);
            }
        }
    }
    return mpo;
}

void phase_mpo_linear_free(phase_mpo_linear_t *mpo) {
    if (!mpo) return;
    for (size_t k = 0u; k < 4u; ++k) {
        phase_aligned_free(mpo->cores[k].data);
        phase_aligned_free(mpo->cores[k].w_rtl);
    }
    free(mpo);
}

size_t phase_mpo_linear_total_params(const phase_mpo_linear_t *mpo) {
    return mpo ? mpo->total_params : 0u;
}

size_t phase_mpo_linear_dim_total(const phase_mpo_linear_t *mpo) {
    return mpo ? mpo->d_tot : 0u;
}

size_t phase_mpo_linear_core_len(const phase_mpo_linear_t *mpo, size_t k) {
    return (mpo && k < 4u) ? mpo->cores[k].len : 0u;
}

void phase_mpo_linear_get_core_ltr(const phase_mpo_linear_t *mpo, size_t k, float *out) {
    if (!mpo || k >= 4u || !out) return;
    memcpy(out, mpo->cores[k].data, mpo->cores[k].len * sizeof(float));
}

void phase_mpo_linear_set_core_ltr(phase_mpo_linear_t *mpo, size_t k, const float *in) {
    if (!mpo || k >= 4u || !in) return;
    memcpy(mpo->cores[k].data, in, mpo->cores[k].len * sizeof(float));
    sync_core_rtl_c(&mpo->cores[k]);
}

static size_t mpo_max_r(const phase_mpo_linear_t *mpo) {
    size_t m = 1u;
    for (size_t k = 0u; k < 4u; ++k) {
        if (mpo->cores[k].r_in > m) m = mpo->cores[k].r_in;
        if (mpo->cores[k].r_out > m) m = mpo->cores[k].r_out;
    }
    return m;
}

static void mpo_cyclic_roll_fwd(
    const float *work_a,
    float *dst,
    size_t batch,
    size_t out_suffix,
    size_t in_prefix,
    size_t out_k,
    size_t r_in
) {
    size_t chunk_span = in_prefix * r_in;
    if (r_in == 1u && in_prefix == 1u) {
        for (size_t b = 0u; b < batch; ++b) {
            size_t sb = b * out_suffix * out_k;
            size_t db = b * out_k * out_suffix;
            for (size_t os = 0u; os < out_suffix; ++os) {
                const float *srow = work_a + sb + os * out_k;
                for (size_t ok = 0u; ok < out_k; ++ok) {
                    dst[db + ok * out_suffix + os] = srow[ok];
                }
            }
        }
    } else {
        for (size_t b = 0u; b < batch; ++b) {
            size_t sb = b * out_suffix * in_prefix * out_k * r_in;
            size_t db = b * out_k * out_suffix * chunk_span;
            for (size_t os = 0u; os < out_suffix; ++os) {
                for (size_t ip = 0u; ip < in_prefix; ++ip) {
                    size_t sbase = sb + (os * in_prefix + ip) * out_k * r_in;
                    for (size_t ok = 0u; ok < out_k; ++ok) {
                        size_t dbase = db + (ok * out_suffix + os) * chunk_span + ip * r_in;
                        size_t s0 = sbase + ok * r_in;
                        memcpy(dst + dbase, work_a + s0, r_in * sizeof(float));
                    }
                }
            }
        }
    }
}

static void mpo_forward_rtl_slice(
    const phase_mpo_linear_t *mpo,
    const float *x,
    float *y,
    size_t batch,
    float *work_a,
    float *work_b
) {
    size_t d_tot = mpo->d_tot;
    size_t out_suffix = 1u;
    size_t in_rem = d_tot;

    for (size_t kr = 4u; kr > 0u; --kr) {
        size_t k = kr - 1u;
        const mpo_core_c_t *core = &mpo->cores[k];
        size_t in_k = core->in_d;
        size_t out_k = core->out_d;
        size_t r_in = core->r_in;
        size_t r_out = core->r_out;
        size_t in_prefix = in_rem / in_k;

        size_t m_rows = batch * out_suffix * in_prefix;
        size_t k_dim = in_k * r_out;
        size_t n_dim = out_k * r_in;

        const float *src_ptr = (k == 3u) ? x : work_b;
        phase_sme2_sgemm(src_ptr, core->w_rtl, work_a, m_rows, n_dim, k_dim);

        float *dst_ptr = (k == 0u) ? y : work_b;
        mpo_cyclic_roll_fwd(work_a, dst_ptr, batch, out_suffix, in_prefix, out_k, r_in);

        out_suffix *= out_k;
        in_rem = in_prefix;
    }
}

typedef struct {
    const phase_mpo_linear_t *mpo;
    const float *x;
    float *y;
    float *work_a;
    float *work_b;
    size_t stride;
    size_t d_tot;
    size_t batch;
    size_t chunks;
} mpo_fwd_gcd_ctx_t;

static void mpo_fwd_gcd_worker(void *raw, size_t idx) {
    mpo_fwd_gcd_ctx_t *c = (mpo_fwd_gcd_ctx_t *)raw;
    size_t b0 = (idx * c->batch) / c->chunks;
    size_t b1 = ((idx + 1u) * c->batch) / c->chunks;
    size_t blen = b1 - b0;
    if (blen == 0u) return;
    mpo_forward_rtl_slice(
        c->mpo,
        c->x + b0 * c->d_tot,
        c->y + b0 * c->d_tot,
        blen,
        c->work_a + idx * c->stride,
        c->work_b + idx * c->stride
    );
}

static int mpo_linear_forward_fast_try(
    const phase_mpo_linear_t *mpo,
    const float *x,
    float *y,
    size_t batch
) {
    if (!mpo || batch == 0u) return 0;
    if (!x || !y) return -1;

    size_t max_r = mpo_max_r(mpo);
    size_t d_tot = mpo->d_tot;
    if (batch < 4u) {
        size_t need = 0u, need_bytes = 0u;
        if (mul_overflow_size(batch, d_tot, &need) ||
            mul_overflow_size(need, max_r, &need) ||
            mul_overflow_size(need, sizeof(float), &need_bytes)) {
            return -1;
        }
        float *wa = (float *)phase_aligned_alloc(128u, need_bytes);
        float *wb = (float *)phase_aligned_alloc(128u, need_bytes);
        if (!wa || !wb) {
            phase_aligned_free(wa); phase_aligned_free(wb);
            return -2;
        }
        mpo_forward_rtl_slice(mpo, x, y, batch, wa, wb);
        phase_aligned_free(wa);
        phase_aligned_free(wb);
        return 0;
    }

    size_t chunks = batch < 16u ? batch : 16u;
    size_t max_b = (batch / chunks) + ((batch % chunks) != 0u ? 1u : 0u);
    size_t stride = 0u, total_elems = 0u, total_bytes = 0u;
    if (mul_overflow_size(max_b, d_tot, &stride) ||
        mul_overflow_size(stride, max_r, &stride) ||
        mul_overflow_size(chunks, stride, &total_elems) ||
        mul_overflow_size(total_elems, sizeof(float), &total_bytes)) {
        return -1;
    }
    float *wa = (float *)phase_aligned_alloc(128u, total_bytes);
    float *wb = (float *)phase_aligned_alloc(128u, total_bytes);
    if (!wa || !wb) {
        phase_aligned_free(wa); phase_aligned_free(wb);
        return -2;
    }

    mpo_fwd_gcd_ctx_t ctx = {mpo, x, y, wa, wb, stride, d_tot, batch, chunks};
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(chunks, q, &ctx, mpo_fwd_gcd_worker);

    phase_aligned_free(wa);
    phase_aligned_free(wb);
    return 0;
}

void phase_mpo_linear_forward_fast(
    const phase_mpo_linear_t *mpo,
    const float *x,
    float *y,
    size_t batch
) {
    if (!mpo || batch == 0u) return;
    if (!x || !y) phase_trap("phase_mpo_linear_forward_fast: NULL x or y", __FILE__, __LINE__);
    if (mpo_linear_forward_fast_try(mpo, x, y, batch) != 0) {
        phase_trap("phase_mpo_linear_forward_fast: workspace overflow or OOM", __FILE__, __LINE__);
    }
}

void phase_mpo_linear_forward_ltr(
    const phase_mpo_linear_t *mpo,
    const float *x,
    float *y,
    size_t batch,
    phase_region_t *scratch_reg
) {
    if (!mpo || batch == 0u) return;
    if (!x || !y) phase_trap("phase_mpo_linear_forward_ltr: NULL x or y", __FILE__, __LINE__);
    size_t d_tot = mpo->d_tot;
    size_t max_r = mpo_max_r(mpo);
    size_t buf_elems = 0u, buf_bytes = 0u;
    if (mul_overflow_size(batch, d_tot, &buf_elems) ||
        mul_overflow_size(buf_elems, max_r, &buf_elems) ||
        mul_overflow_size(buf_elems, sizeof(float), &buf_bytes)) {
        phase_trap("phase_mpo_linear_forward_ltr: workspace overflow", __FILE__, __LINE__);
    }

    float *buf_a = NULL;
    float *buf_b = NULL;
    if (scratch_reg != NULL) {
        buf_a = (float *)phase_region_alloc(scratch_reg, buf_bytes, 128u);
        buf_b = (float *)phase_region_alloc(scratch_reg, buf_bytes, 128u);
    } else {
        buf_a = (float *)phase_aligned_alloc(128u, buf_bytes);
        buf_b = (float *)phase_aligned_alloc(128u, buf_bytes);
    }
    if (!buf_a || !buf_b) {
        if (scratch_reg == NULL) {
            phase_aligned_free(buf_a);
            phase_aligned_free(buf_b);
        }
        phase_trap("phase_mpo_linear_forward_ltr: OOM", __FILE__, __LINE__);
    }

    size_t cur_left = 1u;
    size_t cur_right = d_tot;
    for (size_t k = 0u; k < 4u; ++k) {
        const mpo_core_c_t *core = &mpo->cores[k];
        size_t in_k = core->in_d;
        size_t out_k = core->out_d;
        size_t r_in = core->r_in;
        size_t r_out = core->r_out;
        size_t next_right = cur_right / in_k;
        size_t next_left = cur_left * out_k;
        size_t out_len = batch * next_left * next_right * r_out;

        const float *src = (k == 0u) ? x : ((k % 2u == 1u) ? buf_a : buf_b);
        float *dst = (k == 3u) ? y : ((k % 2u == 0u) ? buf_a : buf_b);
        memset(dst, 0, out_len * sizeof(float));

        size_t out_ro = out_k * r_out;
        for (size_t b = 0u; b < batch; ++b) {
            size_t src_b = b * cur_left * cur_right * r_in;
            size_t dst_b = b * next_left * next_right * r_out;
            for (size_t l = 0u; l < cur_left; ++l) {
                size_t src_bl = src_b + l * cur_right * r_in;
                size_t dst_bl = dst_b + l * out_k * next_right * r_out;
                for (size_t ik = 0u; ik < in_k; ++ik) {
                    for (size_t rem = 0u; rem < next_right; ++rem) {
                        size_t src_base = src_bl + (ik * next_right + rem) * r_in;
                        for (size_t ri = 0u; ri < r_in; ++ri) {
                            float sval = src[src_base + ri];
                            size_t c_base = (ri * in_k + ik) * out_ro;
                            for (size_t ok = 0u; ok < out_k; ++ok) {
                                size_t dst_row = dst_bl + (ok * next_right + rem) * r_out;
                                size_t c_row = c_base + ok * r_out;
                                for (size_t ro = 0u; ro < r_out; ++ro) {
                                    dst[dst_row + ro] += sval * core->data[c_row + ro];
                                }
                            }
                        }
                    }
                }
            }
        }
        cur_left = next_left;
        cur_right = next_right;
    }

    if (scratch_reg == NULL) {
        phase_aligned_free(buf_a);
        phase_aligned_free(buf_b);
    }
}

void phase_mpo_linear_to_dense(const phase_mpo_linear_t *mpo, float *out_dxd) {
    if (!mpo || !out_dxd) return;
    size_t d0 = mpo->dims[0], d1 = mpo->dims[1], d2 = mpo->dims[2], d3 = mpo->dims[3];
    size_t d = mpo->d_tot;
    const mpo_core_c_t *c0 = &mpo->cores[0];
    const mpo_core_c_t *c1 = &mpo->cores[1];
    const mpo_core_c_t *c2 = &mpo->cores[2];
    const mpo_core_c_t *c3 = &mpo->cores[3];
    size_t r1_max = c0->r_out;
    size_t r2_max = c1->r_out;
    size_t r3_max = c2->r_out;

    float *t1 = (float *)malloc(r2_max * sizeof(float));
    float *t2 = (float *)malloc(r3_max * sizeof(float));
    if (!t1 || !t2) {
        free(t1); free(t2);
        phase_trap("phase_mpo_linear_to_dense: OOM", __FILE__, __LINE__);
    }

    for (size_t i0 = 0u; i0 < d0; ++i0) {
        for (size_t o0 = 0u; o0 < d0; ++o0) {
            for (size_t i1 = 0u; i1 < d1; ++i1) {
                for (size_t o1 = 0u; o1 < d1; ++o1) {
                    memset(t1, 0, r2_max * sizeof(float));
                    for (size_t r1 = 0u; r1 < r1_max; ++r1) {
                        float g0 = c0->data[(i0 * d0 + o0) * r1_max + r1];
                        size_t base1 = ((r1 * d1 + i1) * d1 + o1) * r2_max;
                        for (size_t r2 = 0u; r2 < r2_max; ++r2) {
                            t1[r2] += g0 * c1->data[base1 + r2];
                        }
                    }
                    for (size_t i2 = 0u; i2 < d2; ++i2) {
                        for (size_t o2 = 0u; o2 < d2; ++o2) {
                            memset(t2, 0, r3_max * sizeof(float));
                            for (size_t r2 = 0u; r2 < r2_max; ++r2) {
                                float v = t1[r2];
                                size_t base2 = ((r2 * d2 + i2) * d2 + o2) * r3_max;
                                for (size_t r3 = 0u; r3 < r3_max; ++r3) {
                                    t2[r3] += v * c2->data[base2 + r3];
                                }
                            }
                            for (size_t i3 = 0u; i3 < d3; ++i3) {
                                size_t row = ((i0 * d1 + i1) * d2 + i2) * d3 + i3;
                                for (size_t o3 = 0u; o3 < d3; ++o3) {
                                    size_t col = ((o0 * d1 + o1) * d2 + o2) * d3 + o3;
                                    float acc = 0.0f;
                                    for (size_t r3 = 0u; r3 < r3_max; ++r3) {
                                        float g3 = c3->data[(r3 * d3 + i3) * d3 + o3];
                                        acc += t2[r3] * g3;
                                    }
                                    out_dxd[row * d + col] = acc;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    free(t1);
    free(t2);
}

phase_mpo_ad_region_t *phase_mpo_ad_region_create(phase_region_t *reg) {
    phase_mpo_ad_region_t *ad = (phase_mpo_ad_region_t *)calloc(1u, sizeof(phase_mpo_ad_region_t));
    if (!ad) {
        return NULL;
    }
    ad->tape_reg = phase_region_enter();
    if (!ad->tape_reg) {
        free(ad);
        return NULL;
    }
    ad->ext_reg = reg;
    return ad;
}

void phase_mpo_ad_region_free(phase_mpo_ad_region_t *ad) {
    if (!ad) return;
    if (ad->tape_reg != NULL) {
        phase_region_exit(ad->tape_reg);
        ad->tape_reg = NULL;
    }
    free(ad);
}

size_t phase_mpo_ad_region_tape_bytes(const phase_mpo_linear_t *mpo, size_t batch) {
    if (!mpo) return 0u;
    size_t r3 = mpo->cores[3].r_in;
    size_t r2 = mpo->cores[2].r_in;
    size_t r1 = mpo->cores[1].r_in;
    if (r3 > SIZE_MAX - r2 || (r3 + r2) > SIZE_MAX - r1) return 0u;
    size_t r_sum = r3 + r2 + r1;
    size_t bd = 0u, elems = 0u, bytes = 0u;
    if (mul_overflow_size(batch, mpo->d_tot, &bd) ||
        mul_overflow_size(bd, r_sum, &elems) ||
        mul_overflow_size(elems, sizeof(float), &bytes)) {
        return 0u;
    }
    return bytes;
}

#define PHASE_MPO_MAX_SLAB_BYTES ((size_t)16u * 1024u * 1024u * 1024u)

static int mpo_ad_ensure_capacity_try(
    phase_mpo_ad_region_t *ad,
    const phase_mpo_linear_t *mpo,
    size_t batch
) {
    size_t d_tot = mpo->d_tot;
    size_t r3 = mpo->cores[3].r_in;
    size_t r2 = mpo->cores[2].r_in;
    size_t r1 = mpo->cores[1].r_in;
    size_t max_r = mpo_max_r(mpo);
    size_t chunks = (batch < 4u) ? 1u : (batch < 16u ? batch : 16u);
    size_t max_b = (batch / chunks) + ((batch % chunks) != 0u ? 1u : 0u);
    size_t work_need = 0u, dw_need = 0u, bd = 0u;
    size_t h3_need = 0u, h2_need = 0u, h1_need = 0u;
    size_t h3_bytes = 0u, h2_bytes = 0u, h1_bytes = 0u, work_bytes = 0u, dw_bytes = 0u;

    if (mul_overflow_size(chunks, max_b, &work_need) ||
        mul_overflow_size(work_need, d_tot, &work_need) ||
        mul_overflow_size(work_need, max_r, &work_need) ||
        mul_overflow_size(chunks, mpo->total_params, &dw_need) ||
        mul_overflow_size(batch, d_tot, &bd) ||
        mul_overflow_size(bd, r3, &h3_need) ||
        mul_overflow_size(bd, r2, &h2_need) ||
        mul_overflow_size(bd, r1, &h1_need) ||
        mul_overflow_size(h3_need ? h3_need : 1u, sizeof(float), &h3_bytes) ||
        mul_overflow_size(h2_need ? h2_need : 1u, sizeof(float), &h2_bytes) ||
        mul_overflow_size(h1_need ? h1_need : 1u, sizeof(float), &h1_bytes) ||
        mul_overflow_size(work_need ? work_need : 1u, sizeof(float), &work_bytes) ||
        mul_overflow_size(dw_need ? dw_need : 1u, sizeof(float), &dw_bytes)) {
        return -1;
    }
    if (h3_bytes > PHASE_MPO_MAX_SLAB_BYTES || h2_bytes > PHASE_MPO_MAX_SLAB_BYTES ||
        h1_bytes > PHASE_MPO_MAX_SLAB_BYTES || work_bytes > PHASE_MPO_MAX_SLAB_BYTES ||
        dw_bytes > PHASE_MPO_MAX_SLAB_BYTES) {
        return -2;
    }
    size_t total_ws = h3_bytes;
    if (total_ws > SIZE_MAX - h2_bytes) return -2;
    total_ws += h2_bytes;
    if (total_ws > SIZE_MAX - h1_bytes) return -2;
    total_ws += h1_bytes;
    if (total_ws > SIZE_MAX - work_bytes) return -2;
    total_ws += work_bytes;
    if (total_ws > SIZE_MAX - work_bytes) return -2;
    total_ws += work_bytes;
    if (total_ws > SIZE_MAX - dw_bytes) return -2;
    total_ws += dw_bytes;
    if (total_ws > PHASE_MPO_MAX_SLAB_BYTES) {
        return -2;
    }

    if (ad->cap_batch < batch || ad->cap_d_tot < d_tot || ad->cap_r3 < r3 ||
        ad->cap_r2 < r2 || ad->cap_r1 < r1 || ad->cap_work < work_need || ad->cap_dw < dw_need) {
        ad->tape_valid = false;
        ad->tape_mpo = NULL;
        ad->tape_batch = 0u;
        ad->cap_batch = 0u;
        ad->cap_d_tot = 0u;
        ad->cap_r3 = 0u;
        ad->cap_r2 = 0u;
        ad->cap_r1 = 0u;
        ad->cap_work = 0u;
        ad->cap_dw = 0u;
        phase_region_reset(ad->tape_reg);
        ad->h3 = (float *)phase_region_alloc(ad->tape_reg, h3_bytes, 128u);
        ad->h2 = (float *)phase_region_alloc(ad->tape_reg, h2_bytes, 128u);
        ad->h1 = (float *)phase_region_alloc(ad->tape_reg, h1_bytes, 128u);
        ad->work_a = (float *)phase_region_alloc(ad->tape_reg, work_bytes, 128u);
        ad->work_b = (float *)phase_region_alloc(ad->tape_reg, work_bytes, 128u);
        ad->dw_partials = (float *)phase_region_alloc(ad->tape_reg, dw_bytes, 128u);
        if (!ad->h3 || !ad->h2 || !ad->h1 || !ad->work_a || !ad->work_b || !ad->dw_partials) {
            phase_region_reset(ad->tape_reg);
            ad->h3 = ad->h2 = ad->h1 = ad->work_a = ad->work_b = ad->dw_partials = NULL;
            return -3;
        }
        ad->cap_batch = batch;
        ad->cap_d_tot = d_tot;
        ad->cap_r3 = r3;
        ad->cap_r2 = r2;
        ad->cap_r1 = r1;
        ad->cap_work = work_need;
        ad->cap_dw = dw_need;
    }
    return 0;
}

static void mpo_forward_with_tape_slice(
    const phase_mpo_linear_t *mpo,
    const float *x,
    float *y,
    float *h3,
    float *h2,
    float *h1,
    size_t batch,
    float *work_a
) {
    size_t d_tot = mpo->d_tot;
    size_t out_suffix = 1u;
    size_t in_rem = d_tot;

    for (size_t kr = 4u; kr > 0u; --kr) {
        size_t k = kr - 1u;
        const mpo_core_c_t *core = &mpo->cores[k];
        size_t in_k = core->in_d;
        size_t out_k = core->out_d;
        size_t r_in = core->r_in;
        size_t r_out = core->r_out;
        size_t in_prefix = in_rem / in_k;

        size_t m_rows = batch * out_suffix * in_prefix;
        size_t k_dim = in_k * r_out;
        size_t n_dim = out_k * r_in;

        const float *src_ptr = (k == 3u) ? x : (k == 2u ? h3 : (k == 1u ? h2 : h1));
        phase_sme2_sgemm(src_ptr, core->w_rtl, work_a, m_rows, n_dim, k_dim);

        float *dst_ptr = (k == 3u) ? h3 : (k == 2u ? h2 : (k == 1u ? h1 : y));
        mpo_cyclic_roll_fwd(work_a, dst_ptr, batch, out_suffix, in_prefix, out_k, r_in);

        out_suffix *= out_k;
        in_rem = in_prefix;
    }
}

typedef struct {
    const phase_mpo_linear_t *mpo;
    const float *x;
    float *y;
    float *h3;
    float *h2;
    float *h1;
    float *work_a;
    size_t work_stride;
    size_t d_tot;
    size_t r3;
    size_t r2;
    size_t r1;
    size_t batch;
    size_t chunks;
} mpo_fwd_tape_ctx_t;

static void mpo_fwd_tape_worker(void *raw, size_t idx) {
    mpo_fwd_tape_ctx_t *c = (mpo_fwd_tape_ctx_t *)raw;
    size_t b0 = (idx * c->batch) / c->chunks;
    size_t b1 = ((idx + 1u) * c->batch) / c->chunks;
    size_t blen = b1 - b0;
    if (blen == 0u) return;
    mpo_forward_with_tape_slice(
        c->mpo,
        c->x + b0 * c->d_tot,
        c->y + b0 * c->d_tot,
        c->h3 + b0 * c->d_tot * c->r3,
        c->h2 + b0 * c->d_tot * c->r2,
        c->h1 + b0 * c->d_tot * c->r1,
        blen,
        c->work_a + idx * c->work_stride
    );
}

static int mpo_ad_forward_try(
    const phase_mpo_linear_t *mpo,
    phase_mpo_ad_region_t *ad,
    const float *x,
    float *y,
    size_t batch
) {
    if (!mpo || !ad || batch == 0u) return 0;
    if (!x || !y) return -1;
    ad->tape_valid = false;
    ad->tape_mpo = NULL;
    ad->tape_batch = 0u;
    if (mpo_ad_ensure_capacity_try(ad, mpo, batch) != 0) {
        return -3;
    }

    if (batch < 4u) {
        mpo_forward_with_tape_slice(mpo, x, y, ad->h3, ad->h2, ad->h1, batch, ad->work_a);
        ad->tape_valid = true;
        ad->tape_mpo = mpo;
        ad->tape_batch = batch;
        return 0;
    }

    size_t chunks = batch < 16u ? batch : 16u;
    size_t max_r = mpo_max_r(mpo);
    size_t max_b = (batch / chunks) + ((batch % chunks) != 0u ? 1u : 0u);
    size_t work_stride = max_b * mpo->d_tot * max_r;

    mpo_fwd_tape_ctx_t ctx = {
        mpo, x, y, ad->h3, ad->h2, ad->h1, ad->work_a,
        work_stride, mpo->d_tot,
        mpo->cores[3].r_in, mpo->cores[2].r_in, mpo->cores[1].r_in,
        batch, chunks
    };
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(chunks, q, &ctx, mpo_fwd_tape_worker);
    ad->tape_valid = true;
    ad->tape_mpo = mpo;
    ad->tape_batch = batch;
    return 0;
}

void phase_mpo_ad_forward(
    const phase_mpo_linear_t *mpo,
    phase_mpo_ad_region_t *ad,
    const float *x,
    float *y,
    size_t batch
) {
    if (!mpo || !ad || batch == 0u) return;
    if (!x || !y) phase_trap("phase_mpo_ad_forward: NULL x or y", __FILE__, __LINE__);
    if (mpo_ad_forward_try(mpo, ad, x, y, batch) != 0) {
        phase_trap("phase_mpo_ad_forward: workspace overflow or OOM", __FILE__, __LINE__);
    }
}

static void mpo_backward_slice(
    const phase_mpo_linear_t *mpo,
    const float *x,
    const float *dy,
    const float *h3,
    const float *h2,
    const float *h1,
    float *dx,
    float *dw_packed,
    size_t batch,
    float *dz_buf,
    float *dh_buf
) {
    size_t d0 = mpo->dims[0], d1 = mpo->dims[1], d2 = mpo->dims[2], d3 = mpo->dims[3];
    size_t out_suffixes[4] = {d1 * d2 * d3, d2 * d3, d3, 1u};
    size_t in_prefixes[4] = {1u, d0, d0 * d1, d0 * d1 * d2};

    size_t dw_off = 0u;
    for (size_t k = 0u; k < 4u; ++k) {
        const mpo_core_c_t *core = &mpo->cores[k];
        size_t in_k = core->in_d;
        size_t out_k = core->out_d;
        size_t r_in = core->r_in;
        size_t r_out = core->r_out;
        size_t out_suffix = out_suffixes[k];
        size_t in_prefix = in_prefixes[k];

        size_t m_rows = batch * out_suffix * in_prefix;
        size_t k_dim = in_k * r_out;
        size_t n_dim = out_k * r_in;

        const float *dh_in = (k == 0u) ? dy : dh_buf;
        size_t chunk_span = in_prefix * r_in;
        if (r_in == 1u && in_prefix == 1u) {
            for (size_t b = 0u; b < batch; ++b) {
                size_t sb = b * out_k * out_suffix;
                size_t db = b * out_suffix * out_k;
                for (size_t os = 0u; os < out_suffix; ++os) {
                    float *drow = dz_buf + db + os * out_k;
                    for (size_t ok = 0u; ok < out_k; ++ok) {
                        drow[ok] = dh_in[sb + ok * out_suffix + os];
                    }
                }
            }
        } else {
            for (size_t b = 0u; b < batch; ++b) {
                size_t sb = b * out_k * out_suffix * chunk_span;
                size_t db = b * out_suffix * in_prefix * out_k * r_in;
                for (size_t os = 0u; os < out_suffix; ++os) {
                    for (size_t ip = 0u; ip < in_prefix; ++ip) {
                        size_t dbase = db + (os * in_prefix + ip) * out_k * r_in;
                        for (size_t ok = 0u; ok < out_k; ++ok) {
                            size_t sbase = sb + (ok * out_suffix + os) * chunk_span + ip * r_in;
                            size_t d0_off = dbase + ok * r_in;
                            memcpy(dz_buf + d0_off, dh_in + sbase, r_in * sizeof(float));
                        }
                    }
                }
            }
        }

        const float *h_next = (k == 0u) ? h1 : (k == 1u ? h2 : (k == 2u ? h3 : x));
        phase_tensor_sgemm_tn(1, 0, h_next, dz_buf, dw_packed + dw_off, k_dim, n_dim, m_rows);
        dw_off += k_dim * n_dim;

        float *dh_out = (k == 3u) ? dx : dh_buf;
        phase_tensor_sgemm_tn(0, 1, dz_buf, core->w_rtl, dh_out, m_rows, k_dim, n_dim);
    }
}

typedef struct {
    const phase_mpo_linear_t *mpo;
    const float *x;
    const float *dy;
    const float *h3;
    const float *h2;
    const float *h1;
    float *dx;
    float *dw_partials;
    float *work_a;
    float *work_b;
    size_t work_stride;
    size_t params;
    size_t d_tot;
    size_t r3;
    size_t r2;
    size_t r1;
    size_t batch;
    size_t chunks;
} mpo_bwd_ctx_t;

static void mpo_bwd_worker(void *raw, size_t idx) {
    mpo_bwd_ctx_t *c = (mpo_bwd_ctx_t *)raw;
    size_t b0 = (idx * c->batch) / c->chunks;
    size_t b1 = ((idx + 1u) * c->batch) / c->chunks;
    size_t blen = b1 - b0;
    float *dw_part = c->dw_partials + idx * c->params;
    if (blen == 0u) {
        memset(dw_part, 0, c->params * sizeof(float));
        return;
    }
    mpo_backward_slice(
        c->mpo,
        c->x + b0 * c->d_tot,
        c->dy + b0 * c->d_tot,
        c->h3 + b0 * c->d_tot * c->r3,
        c->h2 + b0 * c->d_tot * c->r2,
        c->h1 + b0 * c->d_tot * c->r1,
        c->dx + b0 * c->d_tot,
        dw_part,
        blen,
        c->work_a + idx * c->work_stride,
        c->work_b + idx * c->work_stride
    );
}

static void dw_rtl_to_ltr_c(const mpo_core_c_t *c, const float *dw_rtl, float *dg_ltr) {
    size_t d = c->in_d;
    size_t r_in = c->r_in;
    size_t r_out = c->r_out;
    for (size_t ri = 0u; ri < r_in; ++ri) {
        for (size_t ik = 0u; ik < d; ++ik) {
            for (size_t ok = 0u; ok < d; ++ok) {
                for (size_t ro = 0u; ro < r_out; ++ro) {
                    dg_ltr[((ri * d + ik) * d + ok) * r_out + ro] =
                        dw_rtl[(ik * r_out + ro) * (d * r_in) + (ok * r_in + ri)];
                }
            }
        }
    }
}

int phase_mpo_ad_backward(
    const phase_mpo_linear_t *mpo,
    phase_mpo_ad_region_t *ad,
    phase_region_t *grad_reg,
    const float *x,
    const float *dy,
    size_t batch,
    phase_mpo_grads_t *out_grads
) {
    if (!out_grads) return -1;
    memset(out_grads, 0, sizeof(*out_grads));
    if (!mpo || !ad) return -1;
    /* NEVER allocate out_grads into ad->tape_reg (C-2 UAF guard): require caller grad_reg or ad->ext_reg */
    phase_region_t *target_reg = grad_reg ? grad_reg : ad->ext_reg;
    if (!target_reg) return -1;

    /* Validate tape and inputs BEFORE allocating out_grads (C-2 + L10) */
    if (batch > 0u) {
        if (!x || !dy) return -1;
        if (!ad->tape_valid || ad->tape_mpo != mpo || ad->tape_batch != batch) {
            return -1;
        }
        if (!ad->h3 || !ad->h2 || !ad->h1 || !ad->work_a || !ad->work_b || !ad->dw_partials) {
            return -1;
        }
    }

    size_t dx_len = 0u, dx_bytes = 0u;
    if (mul_overflow_size(batch, mpo->d_tot, &dx_len) ||
        mul_overflow_size(dx_len ? dx_len : 1u, sizeof(float), &dx_bytes)) {
        return -1;
    }
    out_grads->dx_len = dx_len;
    out_grads->dx = (float *)phase_region_alloc(target_reg, dx_bytes, PHASE_CACHELINE_ALIGN);
    if (!out_grads->dx) return -1;
    for (size_t k = 0u; k < 4u; ++k) {
        size_t len = mpo->cores[k].len;
        size_t k_bytes = 0u;
        if (mul_overflow_size(len, sizeof(float), &k_bytes)) return -1;
        out_grads->core_len[k] = len;
        out_grads->dg[k] = (float *)phase_region_alloc(target_reg, k_bytes, PHASE_CACHELINE_ALIGN);
        out_grads->dw_rtl[k] = (float *)phase_region_alloc(target_reg, k_bytes, PHASE_CACHELINE_ALIGN);
        if (!out_grads->dg[k] || !out_grads->dw_rtl[k]) return -1;
        memset(out_grads->dg[k], 0, k_bytes);
        memset(out_grads->dw_rtl[k], 0, k_bytes);
    }

    if (batch == 0u) {
        return 0;
    }

    size_t params = mpo->total_params;
    if (batch < 4u) {
        mpo_backward_slice(
            mpo, x, dy, ad->h3, ad->h2, ad->h1,
            out_grads->dx, ad->dw_partials, batch, ad->work_a, ad->work_b
        );
        size_t off = 0u;
        for (size_t k = 0u; k < 4u; ++k) {
            size_t len = mpo->cores[k].len;
            memcpy(out_grads->dw_rtl[k], ad->dw_partials + off, len * sizeof(float));
            dw_rtl_to_ltr_c(&mpo->cores[k], out_grads->dw_rtl[k], out_grads->dg[k]);
            off += len;
        }
        return 0;
    }

    size_t chunks = batch < 16u ? batch : 16u;
    size_t max_r = mpo_max_r(mpo);
    size_t max_b = (batch / chunks) + ((batch % chunks) != 0u ? 1u : 0u);
    size_t work_stride = max_b * mpo->d_tot * max_r;

    mpo_bwd_ctx_t ctx = {
        mpo, x, dy, ad->h3, ad->h2, ad->h1,
        out_grads->dx, ad->dw_partials, ad->work_a, ad->work_b,
        work_stride, params, mpo->d_tot,
        mpo->cores[3].r_in, mpo->cores[2].r_in, mpo->cores[1].r_in,
        batch, chunks
    };
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(chunks, q, &ctx, mpo_bwd_worker);

    size_t off = 0u;
    for (size_t k = 0u; k < 4u; ++k) {
        size_t len = mpo->cores[k].len;
        for (size_t w = 0u; w < chunks; ++w) {
            const float *src = ad->dw_partials + w * params + off;
            for (size_t i = 0u; i < len; ++i) {
                out_grads->dw_rtl[k][i] += src[i];
            }
        }
        dw_rtl_to_ltr_c(&mpo->cores[k], out_grads->dw_rtl[k], out_grads->dg[k]);
        off += len;
    }
    return 0;
}

/* =========================================================================
 * Contraction Order Planner
 * ========================================================================= */

typedef struct {
    size_t id;
    uint32_t *axes;
    size_t *dims;
    uint32_t rank;
    size_t bytes;
} cplan_node_t;

static void cplan_node_free(cplan_node_t *n) {
    if (!n) return;
    free(n->axes);
    free(n->dims);
    n->axes = NULL;
    n->dims = NULL;
    n->rank = 0u;
}

static bool contains_u32(const uint32_t *arr, size_t len, uint32_t v) {
    for (size_t i = 0u; i < len; ++i) {
        if (arr[i] == v) return true;
    }
    return false;
}

static inline bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return false;
    }
    if (a > UINT64_MAX / b) {
        return true;
    }
    *out = a * b;
    return false;
}

static int pair_contraction_cost(
    const cplan_node_t *a,
    const cplan_node_t *b,
    const uint32_t *keep_axes,
    size_t n_keep,
    uint64_t *out_flops,
    cplan_node_t *out_node
) {
    memset(out_node, 0, sizeof(*out_node));
    size_t max_u = (size_t)a->rank + (size_t)b->rank;
    if (max_u == 0u) {
        *out_flops = 1ULL;
        out_node->bytes = sizeof(float);
        return 0;
    }
    uint32_t *union_axes = (uint32_t *)malloc(max_u * sizeof(uint32_t));
    size_t *union_dims = (size_t *)malloc(max_u * sizeof(size_t));
    bool *in_a = (bool *)calloc(max_u, sizeof(bool));
    bool *in_b = (bool *)calloc(max_u, sizeof(bool));
    uint32_t *o_axes = (uint32_t *)malloc(max_u * sizeof(uint32_t));
    size_t *o_dims = (size_t *)malloc(max_u * sizeof(size_t));
    if (!union_axes || !union_dims || !in_a || !in_b || !o_axes || !o_dims) {
        free(union_axes); free(union_dims); free(in_a); free(in_b); free(o_axes); free(o_dims);
        return -1;
    }
    size_t n_union = 0u;

    for (uint32_t i = 0u; i < a->rank; ++i) {
        if (a->dims[i] == 0u) {
            free(union_axes); free(union_dims); free(in_a); free(in_b); free(o_axes); free(o_dims);
            return -1;
        }
        uint32_t ax = a->axes[i];
        bool found = false;
        for (size_t u = 0u; u < n_union; ++u) {
            if (union_axes[u] == ax) {
                if (union_dims[u] != a->dims[i]) {
                    free(union_axes); free(union_dims); free(in_a); free(in_b); free(o_axes); free(o_dims);
                    return -1;
                }
                in_a[u] = true;
                found = true;
                break;
            }
        }
        if (!found) {
            union_axes[n_union] = ax;
            union_dims[n_union] = a->dims[i];
            in_a[n_union] = true;
            n_union++;
        }
    }
    for (uint32_t i = 0u; i < b->rank; ++i) {
        if (b->dims[i] == 0u) {
            free(union_axes); free(union_dims); free(in_a); free(in_b); free(o_axes); free(o_dims);
            return -1;
        }
        uint32_t ax = b->axes[i];
        bool found = false;
        for (size_t u = 0u; u < n_union; ++u) {
            if (union_axes[u] == ax) {
                if (union_dims[u] != b->dims[i]) {
                    free(union_axes); free(union_dims); free(in_a); free(in_b); free(o_axes); free(o_dims);
                    return -1;
                }
                in_b[u] = true;
                found = true;
                break;
            }
        }
        if (!found) {
            union_axes[n_union] = ax;
            union_dims[n_union] = b->dims[i];
            in_b[n_union] = true;
            n_union++;
        }
    }

    uint64_t flops = 1u;
    bool has_contracted = false;
    uint32_t out_rank = 0u;
    size_t out_elems = 1u;
    for (size_t u = 0u; u < n_union; ++u) {
        if (mul_overflow_u64(flops, (uint64_t)union_dims[u], &flops)) {
            free(union_axes); free(union_dims); free(in_a); free(in_b); free(o_axes); free(o_dims);
            return -1;
        }
        if (in_a[u] && in_b[u]) {
            has_contracted = true;
        }
        if (!(in_a[u] && in_b[u]) || contains_u32(keep_axes, n_keep, union_axes[u])) {
            o_axes[out_rank] = union_axes[u];
            o_dims[out_rank] = union_dims[u];
            out_rank++;
            if (mul_overflow_size(out_elems, union_dims[u], &out_elems)) {
                free(union_axes); free(union_dims); free(in_a); free(in_b); free(o_axes); free(o_dims);
                return -1;
            }
        }
    }
    if (has_contracted) {
        if (mul_overflow_u64(flops, 2ULL, &flops)) {
            free(union_axes); free(union_dims); free(in_a); free(in_b); free(o_axes); free(o_dims);
            return -1;
        }
    }
    if (mul_overflow_size(out_elems, sizeof(float), &out_node->bytes)) {
        free(union_axes); free(union_dims); free(in_a); free(in_b); free(o_axes); free(o_dims);
        return -1;
    }
    free(union_axes);
    free(union_dims);
    free(in_a);
    free(in_b);
    out_node->axes = o_axes;
    out_node->dims = o_dims;
    out_node->rank = out_rank;
    *out_flops = flops;
    return 0;
}

static void cplan_free_active(cplan_node_t *active, size_t n_active) {
    if (!active) return;
    for (size_t i = 0u; i < n_active; ++i) {
        cplan_node_free(&active[i]);
    }
    free(active);
}

int phase_plan_contraction(
    phase_region_t *reg,
    size_t n_tensors,
    const uint32_t *ranks,
    const uint32_t *const *tensor_axes,
    const size_t *const *tensor_dims,
    const uint32_t *out_axes,
    uint32_t out_rank,
    int minimize_memory,
    phase_contraction_plan_t *out_plan
) {
    if (!reg || !out_plan || n_tensors == 0u || !ranks || !tensor_axes || !tensor_dims) {
        return -1;
    }
    if (out_rank > 32u || (out_rank > 0u && !out_axes)) {
        return -1;
    }
    size_t total_axes = 0u;
    for (size_t i = 0u; i < n_tensors; ++i) {
        if (ranks[i] > 32u || (ranks[i] > 0u && (!tensor_axes[i] || !tensor_dims[i]))) {
            return -1;
        }
        if (total_axes > SIZE_MAX - (size_t)ranks[i]) {
            return -1;
        }
        total_axes += (size_t)ranks[i];
    }
    memset(out_plan, 0, sizeof(*out_plan));

    /* Upfront validate non-zero dims and shared axis dim consistency (cross-tensor & intra-tensor) */
    if (total_axes > 0u) {
        size_t seen_ax_bytes = 0u, seen_dm_bytes = 0u;
        if (mul_overflow_size(total_axes, sizeof(uint32_t), &seen_ax_bytes) ||
            mul_overflow_size(total_axes, sizeof(size_t), &seen_dm_bytes)) {
            return -1;
        }
        uint32_t *seen_ax = (uint32_t *)malloc(seen_ax_bytes);
        size_t *seen_dm = (size_t *)malloc(seen_dm_bytes);
        if (!seen_ax || !seen_dm) {
            free(seen_ax);
            free(seen_dm);
            return -1;
        }
        size_t n_seen = 0u;
        for (size_t i = 0u; i < n_tensors; ++i) {
            for (uint32_t a = 0u; a < ranks[i]; ++a) {
                uint32_t ax = tensor_axes[i][a];
                size_t dm = tensor_dims[i][a];
                if (dm == 0u) {
                    free(seen_ax);
                    free(seen_dm);
                    return -1;
                }
                bool found = false;
                for (size_t u = 0u; u < n_seen; ++u) {
                    if (seen_ax[u] == ax) {
                        if (seen_dm[u] != dm) {
                            free(seen_ax);
                            free(seen_dm);
                            return -1;
                        }
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    seen_ax[n_seen] = ax;
                    seen_dm[n_seen] = dm;
                    n_seen++;
                }
            }
        }
        /* 10A-T6: Validate every out_axes entry exists in input axes and has no duplicates */
        for (uint32_t j = 0u; j < out_rank; ++j) {
            uint32_t oa = out_axes[j];
            bool exists = false;
            for (size_t u = 0u; u < n_seen; ++u) {
                if (seen_ax[u] == oa) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                free(seen_ax);
                free(seen_dm);
                return -1;
            }
            for (uint32_t k = 0u; k < j; ++k) {
                if (out_axes[k] == oa) {
                    free(seen_ax);
                    free(seen_dm);
                    return -1;
                }
            }
        }
        free(seen_ax);
        free(seen_dm);
    } else if (out_rank > 0u) {
        return -1;
    }

    if (n_tensors == 1u) {
        size_t elems = 1u;
        for (uint32_t i = 0u; i < ranks[0]; ++i) {
            if (mul_overflow_size(elems, tensor_dims[0][i], &elems)) {
                return -1;
            }
        }
        size_t bytes = 0u;
        if (mul_overflow_size(elems, sizeof(float), &bytes)) {
            return -1;
        }
        out_plan->peak_bytes = bytes;
        return 0;
    }

    size_t steps_bytes = 0u;
    if (mul_overflow_size(n_tensors - 1u, sizeof(phase_contraction_step_t), &steps_bytes)) {
        return -1;
    }
    if (total_axes > SIZE_MAX - (size_t)out_rank) {
        return -1;
    }
    size_t keep_cap = (size_t)out_rank + total_axes;
    if (keep_cap == 0u) keep_cap = 1u;
    size_t keep_bytes = 0u;
    if (mul_overflow_size(keep_cap, sizeof(uint32_t), &keep_bytes)) {
        return -1;
    }
    cplan_node_t *active = (cplan_node_t *)calloc(n_tensors, sizeof(cplan_node_t));
    uint32_t *keep = (uint32_t *)malloc(keep_bytes);
    phase_contraction_step_t *steps = (phase_contraction_step_t *)phase_region_alloc(
        reg, steps_bytes, 16u
    );
    if (!active || !keep || !steps) {
        free(active);
        free(keep);
        return -1;
    }

    size_t live_bytes = 0u;
    for (size_t i = 0u; i < n_tensors; ++i) {
        active[i].id = i;
        active[i].rank = ranks[i];
        if (ranks[i] > 0u) {
            active[i].axes = (uint32_t *)malloc((size_t)ranks[i] * sizeof(uint32_t));
            active[i].dims = (size_t *)malloc((size_t)ranks[i] * sizeof(size_t));
            if (!active[i].axes || !active[i].dims) {
                cplan_free_active(active, n_tensors);
                free(keep);
                return -1;
            }
        }
        size_t elems = 1u;
        for (uint32_t a = 0u; a < active[i].rank; ++a) {
            active[i].axes[a] = tensor_axes[i][a];
            active[i].dims[a] = tensor_dims[i][a];
            if (mul_overflow_size(elems, tensor_dims[i][a], &elems)) {
                cplan_free_active(active, n_tensors);
                free(keep);
                return -1;
            }
        }
        if (mul_overflow_size(elems, sizeof(float), &active[i].bytes)) {
            cplan_free_active(active, n_tensors);
            free(keep);
            return -1;
        }
        if (live_bytes > SIZE_MAX - active[i].bytes) {
            cplan_free_active(active, n_tensors);
            free(keep);
            return -1;
        }
        live_bytes += active[i].bytes;
    }

    size_t peak_bytes = live_bytes;
    uint64_t total_flops = 0u;
    size_t n_active = n_tensors;
    size_t next_id = n_tensors;
    size_t step_idx = 0u;

    while (n_active > 1u) {
        /* Keep any axis still referenced by other active tensors or out_axes */
        size_t best_i = 0u;
        size_t best_j = 1u;
        uint64_t best_score_primary = UINT64_MAX;
        uint64_t best_score_secondary = UINT64_MAX;
        uint64_t best_flops = 0u;
        cplan_node_t best_node;
        bool found_valid_pair = false;
        memset(&best_node, 0, sizeof(best_node));

        for (size_t i = 0u; i < n_active; ++i) {
            for (size_t j = i + 1u; j < n_active; ++j) {
                size_t n_keep = 0u;
                for (uint32_t k = 0u; k < out_rank; ++k) {
                    if (!contains_u32(keep, n_keep, out_axes[k])) {
                        if (n_keep >= keep_cap) {
                            cplan_node_free(&best_node);
                            cplan_free_active(active, n_active);
                            free(keep);
                            return -1;
                        }
                        keep[n_keep++] = out_axes[k];
                    }
                }
                for (size_t m = 0u; m < n_active; ++m) {
                    if (m == i || m == j) continue;
                    for (uint32_t a = 0u; a < active[m].rank; ++a) {
                        if (!contains_u32(keep, n_keep, active[m].axes[a])) {
                            if (n_keep >= keep_cap) {
                                cplan_node_free(&best_node);
                                cplan_free_active(active, n_active);
                                free(keep);
                                return -1;
                            }
                            keep[n_keep++] = active[m].axes[a];
                        }
                    }
                }
                uint64_t flops = 0u;
                cplan_node_t cand;
                if (pair_contraction_cost(&active[i], &active[j], keep, n_keep, &flops, &cand) != 0) {
                    continue;
                }
                uint64_t primary = minimize_memory ? (uint64_t)cand.bytes : flops;
                uint64_t secondary = minimize_memory ? flops : (uint64_t)cand.bytes;
                if (!found_valid_pair || primary < best_score_primary ||
                    (primary == best_score_primary && secondary < best_score_secondary)) {
                    cplan_node_free(&best_node);
                    found_valid_pair = true;
                    best_score_primary = primary;
                    best_score_secondary = secondary;
                    best_i = i;
                    best_j = j;
                    best_flops = flops;
                    best_node = cand;
                } else {
                    cplan_node_free(&cand);
                }
            }
        }
        if (!found_valid_pair) {
            cplan_node_free(&best_node);
            cplan_free_active(active, n_active);
            free(keep);
            return -1;
        }

        best_node.id = next_id++;
        if (live_bytes > SIZE_MAX - best_node.bytes) {
            cplan_node_free(&best_node);
            cplan_free_active(active, n_active);
            free(keep);
            return -1;
        }
        size_t cur_peak = live_bytes + best_node.bytes;
        if (cur_peak > peak_bytes) peak_bytes = cur_peak;
        if (total_flops > UINT64_MAX - best_flops) {
            cplan_node_free(&best_node);
            cplan_free_active(active, n_active);
            free(keep);
            return -1;
        }

        steps[step_idx].left = active[best_i].id;
        steps[step_idx].right = active[best_j].id;
        steps[step_idx].out_id = best_node.id;
        steps[step_idx].flops = best_flops;
        steps[step_idx].out_bytes = best_node.bytes;
        step_idx++;
        total_flops += best_flops;

        live_bytes = live_bytes - active[best_i].bytes - active[best_j].bytes + best_node.bytes;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;

        cplan_node_free(&active[best_i]);
        cplan_node_free(&active[best_j]);
        active[best_i] = best_node;
        for (size_t k = best_j + 1u; k < n_active; ++k) {
            active[k - 1u] = active[k];
        }
        n_active--;
    }

    cplan_free_active(active, n_active);
    free(keep);
    out_plan->steps = steps;
    out_plan->n_steps = step_idx;
    out_plan->total_flops = total_flops;
    out_plan->peak_bytes = peak_bytes;
    return 0;
}

/* =========================================================================
 * Native Phase Generational-Handle MPO Engine (Zero-Pack RTL SME2 + AdamW)
 * ========================================================================= */
#define PHASE_MPO_MAX_SLOTS 128u
#define PHASE_MPO_GEN_MASK  ((1ULL << 55u) - 1u)
#define PHASE_MPO_MAX_CORE_ELEMS (16u * 1024u * 1024u)

typedef struct {
    bool in_use;
    bool tape_valid;
    size_t tape_batch;
    uint64_t gen;
    phase_mpo_linear_t *mpo;
    phase_mpo_ad_region_t *ad;
    float *adam_m[4];
    float *adam_v[4];
    uint64_t adam_step;
    size_t base_bytes;
    size_t tape_bytes;
} phase_mpo_slot_t;

/* Strict 2-level lock hierarchy (deadlock-free, per-slot parallel execution):
 *   Level 1: g_mpo_table_lock (ONLY held during create slot selection + gen increment)
 *   Level 2: g_mpo_slot_locks[idx] (protects all fields of g_mpo_slots[idx])
 */
static pthread_mutex_t g_mpo_table_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_mpo_slot_locks[PHASE_MPO_MAX_SLOTS];
static pthread_once_t g_mpo_init_once = PTHREAD_ONCE_INIT;
static phase_mpo_slot_t g_mpo_slots[PHASE_MPO_MAX_SLOTS];
static uint64_t g_mpo_next_gen = 1u;
static _Atomic int64_t g_mpo_live_allocs = 0;
static _Atomic int64_t g_mpo_live_bytes = 0;

static void mpo_init_slot_locks(void) {
    for (size_t i = 0u; i < PHASE_MPO_MAX_SLOTS; ++i) {
        pthread_mutex_init(&g_mpo_slot_locks[i], NULL);
    }
}

static inline void mpo_ensure_init(void) {
    pthread_once(&g_mpo_init_once, mpo_init_slot_locks);
}

static int64_t mpo_make_handle(size_t idx, uint64_t gen) {
    return (int64_t)(((gen & PHASE_MPO_GEN_MASK) << 8u) | (uint64_t)(idx + 1u));
}

static bool mpo_decode_handle(int64_t handle, size_t *out_idx, uint64_t *out_gen) {
    if (handle <= 0) return false;
    uint64_t uh = (uint64_t)handle;
    size_t slot1 = (size_t)(uh & 0xFFu);
    uint64_t gen = uh >> 8u;
    if (slot1 == 0u || slot1 > PHASE_MPO_MAX_SLOTS || gen == 0u) return false;
    *out_idx = slot1 - 1u;
    *out_gen = gen;
    return true;
}

static bool mpo_check_ad_workspace_safe(const phase_mpo_linear_t *mpo, size_t batch, size_t *out_need) {
    size_t need = 0u;
    size_t tmp = 0u;
    if (batch == 0u || !mpo || mul_overflow_size(batch, mpo->d_tot, &need)) {
        return false;
    }
    if (mul_overflow_size(need, sizeof(float), &tmp)) {
        return false;
    }
    size_t r3 = mpo->cores[3].r_in;
    size_t r2 = mpo->cores[2].r_in;
    size_t r1 = mpo->cores[1].r_in;
    size_t max_r = mpo_max_r(mpo);
    size_t chunks = (batch < 4u) ? 1u : (batch < 16u ? batch : 16u);
    size_t max_b = (batch / chunks) + ((batch % chunks) != 0u ? 1u : 0u);
    size_t work_need = 0u, dw_need = 0u;
    size_t h3_need = 0u, h2_need = 0u, h1_need = 0u;
    size_t h3_bytes = 0u, h2_bytes = 0u, h1_bytes = 0u, work_bytes = 0u, dw_bytes = 0u;
    if (mul_overflow_size(chunks, max_b, &work_need) ||
        mul_overflow_size(work_need, mpo->d_tot, &work_need) ||
        mul_overflow_size(work_need, max_r, &work_need) ||
        mul_overflow_size(chunks, mpo->total_params, &dw_need) ||
        mul_overflow_size(need, r3, &h3_need) ||
        mul_overflow_size(need, r2, &h2_need) ||
        mul_overflow_size(need, r1, &h1_need) ||
        mul_overflow_size(h3_need ? h3_need : 1u, sizeof(float), &h3_bytes) ||
        mul_overflow_size(h2_need ? h2_need : 1u, sizeof(float), &h2_bytes) ||
        mul_overflow_size(h1_need ? h1_need : 1u, sizeof(float), &h1_bytes) ||
        mul_overflow_size(work_need ? work_need : 1u, sizeof(float), &work_bytes) ||
        mul_overflow_size(dw_need ? dw_need : 1u, sizeof(float), &dw_bytes) ||
        mul_overflow_size(need, max_r, &tmp) ||
        mul_overflow_size(tmp, sizeof(float), &tmp)) {
        return false;
    }
    if (h3_bytes > PHASE_MPO_MAX_SLAB_BYTES || h2_bytes > PHASE_MPO_MAX_SLAB_BYTES ||
        h1_bytes > PHASE_MPO_MAX_SLAB_BYTES || work_bytes > PHASE_MPO_MAX_SLAB_BYTES ||
        dw_bytes > PHASE_MPO_MAX_SLAB_BYTES) {
        return false;
    }
    size_t total_ws = h3_bytes;
    if (total_ws > SIZE_MAX - h2_bytes) return false;
    total_ws += h2_bytes;
    if (total_ws > SIZE_MAX - h1_bytes) return false;
    total_ws += h1_bytes;
    if (total_ws > SIZE_MAX - work_bytes) return false;
    total_ws += work_bytes;
    if (total_ws > SIZE_MAX - work_bytes) return false;
    total_ws += work_bytes;
    if (total_ws > SIZE_MAX - dw_bytes) return false;
    total_ws += dw_bytes;
    if (total_ws > PHASE_MPO_MAX_SLAB_BYTES) {
        return false;
    }
    *out_need = need;
    return true;
}

int64_t phase_mpo_handle_create(
    size_t d0,
    size_t d1,
    size_t d2,
    size_t d3,
    size_t chi,
    uint64_t seed
) {
    mpo_ensure_init();
    if (d0 == 0u || d1 == 0u || d2 == 0u || d3 == 0u || chi == 0u || chi > 128u) {
        return -1;
    }
    size_t dims[4] = {d0, d1, d2, d3};
    size_t ranks[5] = {1u, chi, chi, chi, 1u};
    size_t d_tot_chk = 1u;
    size_t bytes = sizeof(phase_mpo_linear_t) + sizeof(phase_mpo_ad_region_t);
    for (size_t k = 0u; k < 4u; ++k) {
        if (mul_overflow_size(d_tot_chk, dims[k], &d_tot_chk)) {
            return -1;
        }
        size_t t = 0u, len = 0u, b4 = 0u;
        if (mul_overflow_size(ranks[k], dims[k], &t) ||
            mul_overflow_size(t, dims[k], &t) ||
            mul_overflow_size(t, ranks[k + 1u], &len) ||
            len > PHASE_MPO_MAX_CORE_ELEMS ||
            mul_overflow_size(len, 4u * sizeof(float), &b4) ||
            bytes > SIZE_MAX - b4) {
            return -1;
        }
        bytes += b4;
    }
    phase_mpo_linear_t *mpo = phase_mpo_linear_create(dims, ranks, seed);
    if (!mpo) return -2;
    phase_mpo_ad_region_t *ad = phase_mpo_ad_region_create(NULL);
    if (!ad) {
        phase_mpo_linear_free(mpo);
        return -3;
    }
    size_t init_tape_bytes = phase_region_allocated_bytes(ad->tape_reg);
    float *am[4] = {NULL, NULL, NULL, NULL};
    float *av[4] = {NULL, NULL, NULL, NULL};
    for (size_t k = 0u; k < 4u; ++k) {
        size_t len = mpo->cores[k].len;
        am[k] = (float *)calloc(len, sizeof(float));
        av[k] = (float *)calloc(len, sizeof(float));
        if (!am[k] || !av[k]) {
            for (size_t j = 0u; j <= k; ++j) {
                free(am[j]);
                free(av[j]);
            }
            phase_mpo_ad_region_free(ad);
            phase_mpo_linear_free(mpo);
            return -4;
        }
    }

    pthread_mutex_lock(&g_mpo_table_lock);
    size_t chosen = PHASE_MPO_MAX_SLOTS;
    /* Pass 1: non-blocking scan so create never waits on a busy slot when another is free */
    for (size_t i = 0u; i < PHASE_MPO_MAX_SLOTS; ++i) {
        if (pthread_mutex_trylock(&g_mpo_slot_locks[i]) == 0) {
            if (!g_mpo_slots[i].in_use) {
                chosen = i;
                break;
            }
            pthread_mutex_unlock(&g_mpo_slot_locks[i]);
        }
    }
    /* Pass 2: blocking fallback in case a busy slot is being freed */
    if (chosen == PHASE_MPO_MAX_SLOTS) {
        for (size_t i = 0u; i < PHASE_MPO_MAX_SLOTS; ++i) {
            pthread_mutex_lock(&g_mpo_slot_locks[i]);
            if (!g_mpo_slots[i].in_use) {
                chosen = i;
                break;
            }
            pthread_mutex_unlock(&g_mpo_slot_locks[i]);
        }
    }
    if (chosen == PHASE_MPO_MAX_SLOTS) {
        pthread_mutex_unlock(&g_mpo_table_lock);
        for (size_t k = 0u; k < 4u; ++k) {
            free(am[k]);
            free(av[k]);
        }
        phase_mpo_ad_region_free(ad);
        phase_mpo_linear_free(mpo);
        return -5;
    }
    uint64_t gen = (g_mpo_next_gen++) & PHASE_MPO_GEN_MASK;
    if (gen == 0u) gen = (g_mpo_next_gen++) & PHASE_MPO_GEN_MASK;
    phase_mpo_slot_t *s = &g_mpo_slots[chosen];
    s->in_use = true;
    s->tape_valid = false;
    s->tape_batch = 0u;
    s->gen = gen;
    s->mpo = mpo;
    s->ad = ad;
    for (size_t k = 0u; k < 4u; ++k) {
        s->adam_m[k] = am[k];
        s->adam_v[k] = av[k];
    }
    s->adam_step = 0u;
    s->base_bytes = bytes;
    s->tape_bytes = init_tape_bytes;
    atomic_fetch_add_explicit(&g_mpo_live_allocs, 1, memory_order_acq_rel);
    atomic_fetch_add_explicit(&g_mpo_live_bytes, (int64_t)(bytes + init_tape_bytes), memory_order_acq_rel);
    pthread_mutex_unlock(&g_mpo_slot_locks[chosen]);
    pthread_mutex_unlock(&g_mpo_table_lock);
    return mpo_make_handle(chosen, gen);
}

int32_t phase_mpo_handle_forward(
    int64_t handle,
    const float *x,
    size_t x_len,
    float *y,
    size_t y_len,
    size_t batch
) {
    mpo_ensure_init();
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!mpo_decode_handle(handle, &idx, &gen) || !x || !y || batch == 0u) {
        return -1;
    }
    pthread_mutex_lock(&g_mpo_slot_locks[idx]);
    phase_mpo_slot_t *s = &g_mpo_slots[idx];
    if (!s->in_use || s->gen != gen || !s->mpo || !s->ad) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -2;
    }
    size_t need = 0u;
    if (!mpo_check_ad_workspace_safe(s->mpo, batch, &need) || x_len < need || y_len < need) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -3;
    }
    if (mpo_ad_forward_try(s->mpo, s->ad, x, y, batch) != 0) {
        size_t new_tape_bytes = phase_region_allocated_bytes(s->ad->tape_reg);
        if (new_tape_bytes != s->tape_bytes) {
            int64_t delta = (int64_t)new_tape_bytes - (int64_t)s->tape_bytes;
            atomic_fetch_add_explicit(&g_mpo_live_bytes, delta, memory_order_acq_rel);
            s->tape_bytes = new_tape_bytes;
        }
        s->tape_valid = false;
        s->tape_batch = 0u;
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -3;
    }
    size_t new_tape_bytes = phase_region_allocated_bytes(s->ad->tape_reg);
    if (new_tape_bytes != s->tape_bytes) {
        int64_t delta = (int64_t)new_tape_bytes - (int64_t)s->tape_bytes;
        atomic_fetch_add_explicit(&g_mpo_live_bytes, delta, memory_order_acq_rel);
        s->tape_bytes = new_tape_bytes;
    }
    s->tape_valid = true;
    s->tape_batch = batch;
    pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
    return 0;
}

double phase_mpo_handle_backward_adamw(
    int64_t handle,
    const float *x,
    size_t x_len,
    const float *dy,
    size_t dy_len,
    float *dx,
    size_t dx_len,
    size_t batch,
    float lr,
    float weight_decay
) {
    mpo_ensure_init();
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!mpo_decode_handle(handle, &idx, &gen) || !x || !dy || !dx || batch == 0u) {
        return -1.0;
    }
    if (!isfinite(lr) || !isfinite(weight_decay) || lr < 0.0f || weight_decay < 0.0f) {
        return -2.0;
    }
    pthread_mutex_lock(&g_mpo_slot_locks[idx]);
    phase_mpo_slot_t *s = &g_mpo_slots[idx];
    if (!s->in_use || s->gen != gen || !s->mpo || !s->ad) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -3.0;
    }
    size_t need = 0u;
    if (!mpo_check_ad_workspace_safe(s->mpo, batch, &need) ||
        x_len < need || dy_len < need || dx_len < need) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -4.0;
    }
    if (!s->tape_valid || s->tape_batch != batch) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -7.0;
    }
    phase_region_t *grad_reg = phase_region_enter();
    if (!grad_reg) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -5.0;
    }
    phase_mpo_grads_t grads;
    memset(&grads, 0, sizeof(grads));
    int rc = phase_mpo_ad_backward(s->mpo, s->ad, grad_reg, x, dy, batch, &grads);
    if (rc != 0) {
        phase_region_exit(grad_reg);
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -6.0;
    }

    /* L3: Validate finiteness of ALL gradients (dx & dg) BEFORE mutating dx, weights, or Adam state */
    bool non_finite = false;
    for (size_t i = 0u; i < need; ++i) {
        if (!isfinite(grads.dx[i])) {
            non_finite = true;
            break;
        }
    }
    double gnorm2 = 0.0;
    for (size_t k = 0u; k < 4u && !non_finite; ++k) {
        size_t len = s->mpo->cores[k].len;
        const float *gk = grads.dg[k];
        for (size_t i = 0u; i < len; ++i) {
            double gi = (double)gk[i];
            if (!isfinite(gi)) {
                non_finite = true;
                break;
            }
            gnorm2 += gi * gi;
        }
    }
    if (non_finite || !isfinite(gnorm2)) {
        phase_region_exit(grad_reg);
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -8.0;
    }

    if (lr > 0.0f) {
        /* 10A-T3: Dry-run validate ALL updated weights and optimizer moments (m/v/mhat/vhat)
         * in float32 precision BEFORE mutating any live state so overflow rolls back cleanly! */
        uint64_t next_step = s->adam_step + 1u;
        const double beta1 = 0.9;
        const double beta2 = 0.999;
        const double eps = 1e-8;
        double bc1 = 1.0 - pow(beta1, (double)next_step);
        double bc2 = 1.0 - pow(beta2, (double)next_step);
        double step_lr = (double)lr;
        double wd = (double)weight_decay;
        bool update_overflow = !(isfinite(bc1) && bc1 > 0.0 && isfinite(bc2) && bc2 > 0.0);
        for (size_t k = 0u; k < 4u && !update_overflow; ++k) {
            const mpo_core_c_t *core = &s->mpo->cores[k];
            const float *w = core->data;
            const float *m = s->adam_m[k];
            const float *v = s->adam_v[k];
            const float *gk = grads.dg[k];
            for (size_t i = 0u; i < core->len; ++i) {
                double g = (double)gk[i];
                double mi = beta1 * (double)m[i] + (1.0 - beta1) * g;
                double vi = beta2 * (double)v[i] + (1.0 - beta2) * g * g;
                float mf = (float)mi;
                float vf = (float)vi;
                double mhat = mi / bc1;
                double vhat = vi / bc2;
                if (!isfinite(mi) || !isfinite(vi) || !isfinite(mf) || !isfinite(vf) ||
                    !isfinite(mhat) || !isfinite(vhat) || vhat < 0.0) {
                    update_overflow = true;
                    break;
                }
                double wi = (double)w[i];
                wi -= step_lr * (mhat / (sqrt(vhat) + eps) + wd * wi);
                float wf = (float)wi;
                if (!isfinite(wi) || !isfinite(wf)) {
                    update_overflow = true;
                    break;
                }
            }
        }
        if (update_overflow) {
            phase_region_exit(grad_reg);
            pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
            return -9.0;
        }

        memcpy(dx, grads.dx, need * sizeof(float));
        s->adam_step = next_step;
        for (size_t k = 0u; k < 4u; ++k) {
            mpo_core_c_t *core = &s->mpo->cores[k];
            float *w = core->data;
            float *m = s->adam_m[k];
            float *v = s->adam_v[k];
            const float *gk = grads.dg[k];
            for (size_t i = 0u; i < core->len; ++i) {
                double g = (double)gk[i];
                double mi = beta1 * (double)m[i] + (1.0 - beta1) * g;
                double vi = beta2 * (double)v[i] + (1.0 - beta2) * g * g;
                m[i] = (float)mi;
                v[i] = (float)vi;
                double mhat = mi / bc1;
                double vhat = vi / bc2;
                double wi = (double)w[i];
                wi -= step_lr * (mhat / (sqrt(vhat) + eps) + wd * wi);
                w[i] = (float)wi;
            }
            sync_core_rtl_c(core);
        }
        /* Weights mutated -> invalidate cached forward tape until next mpo_forward() */
        s->tape_valid = false;
        s->tape_batch = 0u;
        s->ad->tape_valid = false;
        s->ad->tape_mpo = NULL;
        s->ad->tape_batch = 0u;
    } else {
        memcpy(dx, grads.dx, need * sizeof(float));
    }

    phase_region_exit(grad_reg);
    pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
    return sqrt(gnorm2);
}

double phase_mpo_handle_verify_fd(
    int64_t handle,
    const float *x,
    size_t x_len,
    const float *dy,
    size_t dy_len,
    size_t batch,
    size_t samples_per_core
) {
    mpo_ensure_init();
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!mpo_decode_handle(handle, &idx, &gen) || !x || !dy || batch == 0u || samples_per_core == 0u) {
        return -1.0;
    }
    pthread_mutex_lock(&g_mpo_slot_locks[idx]);
    phase_mpo_slot_t *s = &g_mpo_slots[idx];
    if (!s->in_use || s->gen != gen || !s->mpo || !s->ad) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -2.0;
    }
    size_t need = 0u;
    if (!mpo_check_ad_workspace_safe(s->mpo, batch, &need) || x_len < need || dy_len < need) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -3.0;
    }
    float *y_tmp = (float *)malloc(need * sizeof(float));
    if (!y_tmp) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -4.0;
    }
    /* Use an isolated temporary AD tape so verify_fd never clobbers the user's live forward tape. */
    phase_mpo_ad_region_t *tmp_ad = phase_mpo_ad_region_create(NULL);
    if (!tmp_ad) {
        free(y_tmp);
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -5.0;
    }
    phase_region_t *grad_reg = phase_region_enter();
    if (!grad_reg) {
        phase_mpo_ad_region_free(tmp_ad);
        free(y_tmp);
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -5.0;
    }
    if (mpo_ad_forward_try(s->mpo, tmp_ad, x, y_tmp, batch) != 0) {
        phase_region_exit(grad_reg);
        phase_mpo_ad_region_free(tmp_ad);
        free(y_tmp);
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -5.0;
    }
    phase_mpo_grads_t grads;
    memset(&grads, 0, sizeof(grads));
    if (phase_mpo_ad_backward(s->mpo, tmp_ad, grad_reg, x, dy, batch, &grads) != 0) {
        phase_region_exit(grad_reg);
        phase_mpo_ad_region_free(tmp_ad);
        free(y_tmp);
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -6.0;
    }

    /* Because MPO contraction is strictly multilinear in each core G_k (zero higher-order
     * curvature in G_k alone), a larger step eps avoids FP32 subtraction cancellation while
     * having mathematically zero Taylor truncation error. */
    const float eps = 0.05f;
    double max_rel_err = 0.0;
    bool non_finite_seen = false;
    for (size_t k = 0u; k < 4u && !non_finite_seen; ++k) {
        mpo_core_c_t *core = &s->mpo->cores[k];
        size_t step = core->len / samples_per_core;
        if (step == 0u) step = 1u;
        size_t tested = 0u;
        for (size_t i = 0u; i < core->len && tested < samples_per_core; i += step, ++tested) {
            float orig = core->data[i];
            core->data[i] = orig + eps;
            sync_core_rtl_c(core);
            if (mpo_linear_forward_fast_try(s->mpo, x, y_tmp, batch) != 0) {
                core->data[i] = orig;
                sync_core_rtl_c(core);
                non_finite_seen = true;
                break;
            }
            double lp = 0.0;
            for (size_t j = 0u; j < need; ++j) lp += (double)y_tmp[j] * (double)dy[j];

            core->data[i] = orig - eps;
            sync_core_rtl_c(core);
            if (mpo_linear_forward_fast_try(s->mpo, x, y_tmp, batch) != 0) {
                core->data[i] = orig;
                sync_core_rtl_c(core);
                non_finite_seen = true;
                break;
            }
            double lm = 0.0;
            for (size_t j = 0u; j < need; ++j) lm += (double)y_tmp[j] * (double)dy[j];

            core->data[i] = orig;
            sync_core_rtl_c(core);

            double fd = (lp - lm) / (2.0 * (double)eps);
            double ad_g = (double)grads.dg[k][i];
            double denom = fmax(fmax(fabs(fd), fabs(ad_g)), 1e-7);
            double rel = fabs(fd - ad_g) / denom;
            if (!isfinite(lp) || !isfinite(lm) || !isfinite(fd) || !isfinite(ad_g) || !isfinite(rel)) {
                non_finite_seen = true;
                break;
            }
            if (rel > max_rel_err) max_rel_err = rel;
        }
    }
    phase_region_exit(grad_reg);
    phase_mpo_ad_region_free(tmp_ad);
    free(y_tmp);
    pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
    return non_finite_seen ? -7.0 : max_rel_err;
}

int64_t phase_mpo_handle_total_params(int64_t handle) {
    mpo_ensure_init();
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!mpo_decode_handle(handle, &idx, &gen)) return -1;
    pthread_mutex_lock(&g_mpo_slot_locks[idx]);
    phase_mpo_slot_t *s = &g_mpo_slots[idx];
    int64_t r = (s->in_use && s->gen == gen && s->mpo) ? (int64_t)s->mpo->total_params : -2;
    pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
    return r;
}

int64_t phase_mpo_handle_dim_total(int64_t handle) {
    mpo_ensure_init();
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!mpo_decode_handle(handle, &idx, &gen)) return -1;
    pthread_mutex_lock(&g_mpo_slot_locks[idx]);
    phase_mpo_slot_t *s = &g_mpo_slots[idx];
    int64_t r = (s->in_use && s->gen == gen && s->mpo) ? (int64_t)s->mpo->d_tot : -2;
    pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
    return r;
}

int32_t phase_mpo_handle_free(int64_t handle) {
    mpo_ensure_init();
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!mpo_decode_handle(handle, &idx, &gen)) return -1;
    pthread_mutex_lock(&g_mpo_slot_locks[idx]);
    phase_mpo_slot_t *s = &g_mpo_slots[idx];
    if (!s->in_use || s->gen != gen) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -2;
    }
    phase_mpo_linear_t *mpo = s->mpo;
    phase_mpo_ad_region_t *ad = s->ad;
    float *am[4];
    float *av[4];
    for (size_t k = 0u; k < 4u; ++k) {
        am[k] = s->adam_m[k];
        av[k] = s->adam_v[k];
        s->adam_m[k] = NULL;
        s->adam_v[k] = NULL;
    }
    size_t bytes = s->base_bytes + s->tape_bytes;
    s->in_use = false;
    s->tape_valid = false;
    s->tape_batch = 0u;
    s->gen = 0u;
    s->mpo = NULL;
    s->ad = NULL;
    s->adam_step = 0u;
    s->base_bytes = 0u;
    s->tape_bytes = 0u;
    atomic_fetch_sub_explicit(&g_mpo_live_allocs, 1, memory_order_acq_rel);
    atomic_fetch_sub_explicit(&g_mpo_live_bytes, (int64_t)bytes, memory_order_acq_rel);
    pthread_mutex_unlock(&g_mpo_slot_locks[idx]);

    for (size_t k = 0u; k < 4u; ++k) {
        free(am[k]);
        free(av[k]);
    }
    phase_mpo_ad_region_free(ad);
    phase_mpo_linear_free(mpo);
    return 0;
}

int64_t phase_mpo_live_allocs(void) {
    return atomic_load_explicit(&g_mpo_live_allocs, memory_order_acquire);
}

int64_t phase_mpo_live_bytes(void) {
    return atomic_load_explicit(&g_mpo_live_bytes, memory_order_acquire);
}

int64_t phase_mpo_handle_export_f32(int64_t handle, float *out_buf, size_t out_len) {
    mpo_ensure_init();
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!mpo_decode_handle(handle, &idx, &gen) || !out_buf) {
        return -1;
    }
    pthread_mutex_lock(&g_mpo_slot_locks[idx]);
    phase_mpo_slot_t *s = &g_mpo_slots[idx];
    if (!s->in_use || s->gen != gen || !s->mpo) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -2;
    }
    size_t total = s->mpo->total_params;
    if (out_len < total) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -3;
    }
    size_t off = 0u;
    for (size_t k = 0u; k < 4u; ++k) {
        size_t len = s->mpo->cores[k].len;
        phase_mpo_linear_get_core_ltr(s->mpo, k, out_buf + off);
        off += len;
    }
    pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
    return (int64_t)total;
}

int64_t phase_mpo_handle_import_f32(int64_t handle, const float *in_buf, size_t in_len) {
    mpo_ensure_init();
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!mpo_decode_handle(handle, &idx, &gen) || !in_buf) {
        return -1;
    }
    pthread_mutex_lock(&g_mpo_slot_locks[idx]);
    phase_mpo_slot_t *s = &g_mpo_slots[idx];
    if (!s->in_use || s->gen != gen || !s->mpo) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -2;
    }
    size_t total = s->mpo->total_params;
    if (in_len < total) {
        pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
        return -3;
    }
    for (size_t i = 0u; i < total; ++i) {
        if (!isfinite(in_buf[i])) {
            pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
            return -4;
        }
    }
    size_t off = 0u;
    for (size_t k = 0u; k < 4u; ++k) {
        size_t len = s->mpo->cores[k].len;
        phase_mpo_linear_set_core_ltr(s->mpo, k, in_buf + off);
        if (s->adam_m[k]) memset(s->adam_m[k], 0, len * sizeof(float));
        if (s->adam_v[k]) memset(s->adam_v[k], 0, len * sizeof(float));
        off += len;
    }
    s->adam_step = 0u;
    s->tape_valid = false;
    s->tape_batch = 0u;
    if (s->ad) {
        s->ad->tape_valid = false;
        s->ad->tape_mpo = NULL;
        s->ad->tape_batch = 0u;
    }
    pthread_mutex_unlock(&g_mpo_slot_locks[idx]);
    return (int64_t)total;
}

/* =========================================================================
 * Fused NEON CPU Neural Ops (Sprint V2.6B Native ML Builtins)
 * ========================================================================= */

static double rmsnorm_row_inv_rms(const float *xr, size_t dim, float eps, float *out_max_abs) {
    float max_abs = 0.0f;
    size_t j = 0u;
#if defined(__ARM_NEON)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (; j + 4u <= dim; j += 4u) {
        float32x4_t vx = vabsq_f32(vld1q_f32(xr + j));
        vmax = vmaxq_f32(vmax, vx);
    }
    float tmp4[4];
    vst1q_f32(tmp4, vmax);
    for (int t = 0; t < 4; ++t) {
        if (tmp4[t] > max_abs) max_abs = tmp4[t];
    }
#endif
    for (; j < dim; ++j) {
        float ax = fabsf(xr[j]);
        if (ax > max_abs) max_abs = ax;
    }
    if (out_max_abs) *out_max_abs = max_abs;
    if (max_abs >= 1e18f) {
        double inv_s = 1.0 / (double)max_abs;
        double ssq = 0.0;
        for (size_t i = 0u; i < dim; ++i) {
            double v = (double)xr[i] * inv_s;
            ssq += v * v;
        }
        double rms = (double)max_abs * sqrt(ssq / (double)dim + (double)eps * inv_s * inv_s);
        return (rms > 0.0) ? (1.0 / rms) : 0.0;
    } else {
        double ssq = 0.0;
        size_t i = 0u;
#if defined(__ARM_NEON)
        float64x2_t acc0 = vdupq_n_f64(0.0);
        float64x2_t acc1 = vdupq_n_f64(0.0);
        for (; i + 4u <= dim; i += 4u) {
            float32x4_t vx = vld1q_f32(xr + i);
            float64x2_t lo = vcvt_f64_f32(vget_low_f32(vx));
            float64x2_t hi = vcvt_f64_f32(vget_high_f32(vx));
            acc0 = vfmaq_f64(acc0, lo, lo);
            acc1 = vfmaq_f64(acc1, hi, hi);
        }
        float64x2_t acc = vaddq_f64(acc0, acc1);
        ssq = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
#endif
        for (; i < dim; ++i) {
            double v = (double)xr[i];
            ssq += v * v;
        }
        double denom = sqrt(ssq / (double)dim + (double)eps);
        return (denom > 0.0) ? (1.0 / denom) : 0.0;
    }
}

int32_t phase_tensor_rmsnorm_f32(
    const float *x,
    size_t x_len,
    const float *weight,
    size_t w_len,
    float *out,
    size_t out_len,
    size_t rows,
    size_t dim,
    float eps
) {
    if (dim == 0u || !isfinite(eps) || eps < 0.0f) {
        return -1;
    }
    if (rows == 0u) {
        return 0;
    }
    size_t total = 0u;
    if (mul_overflow_size(rows, dim, &total)) {
        return -1;
    }
    if (!x || !weight || !out || x_len < total || out_len < total || w_len < dim) {
        return -2;
    }
    /* Pass 1 (read-only): validate ALL weights & inputs before mutating any row of `out`. */
    float max_w = 0.0f;
    for (size_t c = 0u; c < dim; ++c) {
        float wc = weight[c];
        if (!isfinite(wc)) {
            return -4;
        }
        float aw = fabsf(wc);
        if (aw > max_w) max_w = aw;
    }
    for (size_t i = 0u; i < total; ++i) {
        if (!isfinite(x[i])) {
            return -4;
        }
    }
    /* Guard extreme weight magnitudes against float32 output overflow before mutating any row. */
    if (max_w > 1e30f) {
        for (size_t r = 0u; r < rows; ++r) {
            const float *xr = x + r * dim;
            float max_abs = 0.0f;
            double inv_rms = rmsnorm_row_inv_rms(xr, dim, eps, &max_abs);
            float inv_rms_f = (float)inv_rms;
            if (!isfinite(inv_rms) || !isfinite(inv_rms_f)) {
                return -4;
            }
            for (size_t c = 0u; c < dim; ++c) {
                float yv = (xr[c] * inv_rms_f) * weight[c];
                if (!isfinite(yv)) {
                    return -4;
                }
            }
        }
    }
    for (size_t r = 0u; r < rows; ++r) {
        const float *xr = x + r * dim;
        float *yr = out + r * dim;
        double inv_rms = rmsnorm_row_inv_rms(xr, dim, eps, NULL);
        float inv_rms_f = (float)inv_rms;
        if (!isfinite(inv_rms) || !isfinite(inv_rms_f)) {
            return -4;
        }
        size_t k = 0u;
#if defined(__ARM_NEON)
        float32x4_t vinv = vdupq_n_f32(inv_rms_f);
        for (; k + 4u <= dim; k += 4u) {
            float32x4_t vx = vld1q_f32(xr + k);
            float32x4_t vw = vld1q_f32(weight + k);
            vst1q_f32(yr + k, vmulq_f32(vmulq_f32(vx, vinv), vw));
        }
#endif
        for (; k < dim; ++k) {
            yr[k] = (xr[k] * inv_rms_f) * weight[k];
        }
    }
    return 0;
}

#if defined(__ARM_NEON)
/* Branchless 4-wide NEON exp(x) for x <= 0.0f (~1 ULP accuracy over full IEEE-754 float32
 * normal + subnormal domain [-103.972, 0], exact 0.0f below -103.972077f via split 2^n1 * 2^n2). */
static inline float32x4_t phase_neon_exp_le0_f32(float32x4_t x) {
    const float32x4_t v_min   = vdupq_n_f32(-103.972077f);
    const float32x4_t v_invl2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t v_l2hi  = vdupq_n_f32(0.693145751953125f);
    const float32x4_t v_l2lo  = vdupq_n_f32(1.428606765330187045e-6f);
    const float32x4_t v_one   = vdupq_n_f32(1.0f);
    const float32x4_t v_c2    = vdupq_n_f32(0.5f);
    const float32x4_t v_c3    = vdupq_n_f32(0.1666666716337204f);
    const float32x4_t v_c4    = vdupq_n_f32(0.0416666679084301f);
    const float32x4_t v_c5    = vdupq_n_f32(0.008333333767950535f);
    const float32x4_t v_c6    = vdupq_n_f32(0.0013888889225199819f);

    uint32x4_t in_range = vcgtq_f32(x, v_min);
    float32x4_t xc = vmaxq_f32(x, v_min);
    float32x4_t fn = vrndnq_f32(vmulq_f32(xc, v_invl2));
    float32x4_t r  = vfmsq_f32(vfmsq_f32(xc, fn, v_l2hi), fn, v_l2lo);

    float32x4_t p = vfmaq_f32(v_c5, v_c6, r);
    p = vfmaq_f32(v_c4, p, r);
    p = vfmaq_f32(v_c3, p, r);
    p = vfmaq_f32(v_c2, p, r);
    p = vfmaq_f32(v_one, p, r);
    p = vfmaq_f32(v_one, p, r);

    int32x4_t ni = vcvtq_s32_f32(fn);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    int32x4_t v_bias = vdupq_n_s32(127);
    float32x4_t pow2a = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, v_bias), 23));
    float32x4_t pow2b = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, v_bias), 23));
    float32x4_t res = vmulq_f32(vmulq_f32(p, pow2a), pow2b);
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(res), in_range));
}
#endif

int32_t phase_tensor_silu_mul_f32(
    const float *gate,
    size_t gate_len,
    const float *up,
    size_t up_len,
    float *out,
    size_t out_len,
    size_t n
) {
    if (n == 0u) {
        return 0;
    }
    if (!gate || !up || !out || gate_len < n || up_len < n || out_len < n) {
        return -2;
    }
    /* Read-only finiteness & overflow dry-run BEFORE mutating `out`.
     * Fast NEON path verifies `|g| < 1e18f && |u| < 1e18f` (automatically false for NaN/Inf);
     * any lane failing triggers the exact scalar check AND exact scalar write path so dry-run
     * and write-back use bit-identical arithmetic near the FLT_MAX overflow boundary. */
    bool need_scalar_check = true;
#if defined(__ARM_NEON)
    {
        const float32x4_t v_lim = vdupq_n_f32(1e18f);
        uint32x4_t ok0 = vdupq_n_u32(0xFFFFFFFFu);
        uint32x4_t ok1 = vdupq_n_u32(0xFFFFFFFFu);
        size_t vi = 0u;
        for (; vi + 8u <= n; vi += 8u) {
            float32x4_t g0 = vabsq_f32(vld1q_f32(gate + vi));
            float32x4_t u0 = vabsq_f32(vld1q_f32(up + vi));
            float32x4_t g1 = vabsq_f32(vld1q_f32(gate + vi + 4u));
            float32x4_t u1 = vabsq_f32(vld1q_f32(up + vi + 4u));
            ok0 = vandq_u32(ok0, vandq_u32(vcltq_f32(g0, v_lim), vcltq_f32(u0, v_lim)));
            ok1 = vandq_u32(ok1, vandq_u32(vcltq_f32(g1, v_lim), vcltq_f32(u1, v_lim)));
        }
        for (; vi + 4u <= n; vi += 4u) {
            float32x4_t g0 = vabsq_f32(vld1q_f32(gate + vi));
            float32x4_t u0 = vabsq_f32(vld1q_f32(up + vi));
            ok0 = vandq_u32(ok0, vandq_u32(vcltq_f32(g0, v_lim), vcltq_f32(u0, v_lim)));
        }
        bool tail_ok = true;
        for (; vi < n; ++vi) {
            float ag = fabsf(gate[vi]);
            float au = fabsf(up[vi]);
            if (!(ag < 1e18f && au < 1e18f)) {
                tail_ok = false;
                break;
            }
        }
        if (tail_ok && vminvq_u32(vandq_u32(ok0, ok1)) == 0xFFFFFFFFu) {
            need_scalar_check = false;
        }
    }
#endif
    if (need_scalar_check) {
        for (size_t j = 0u; j < n; ++j) {
            float g = gate[j];
            float u = up[j];
            if (!isfinite(g) || !isfinite(u)) {
                return -4;
            }
            if (fabsf(g) >= 1e18f || fabsf(u) >= 1e18f) {
                float s = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
                float yv = (g * s) * u;
                if (!isfinite(yv)) {
                    return -4;
                }
            }
        }
    }
    size_t i = 0u;
#if defined(__ARM_NEON)
    if (!need_scalar_check) {
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_one  = vdupq_n_f32(1.0f);
        for (; i + 8u <= n; i += 8u) {
            float32x4_t g0 = vld1q_f32(gate + i);
            float32x4_t g1 = vld1q_f32(gate + i + 4u);
            float32x4_t u0 = vld1q_f32(up + i);
            float32x4_t u1 = vld1q_f32(up + i + 4u);

            float32x4_t e0 = phase_neon_exp_le0_f32(vnegq_f32(vabsq_f32(g0)));
            float32x4_t e1 = phase_neon_exp_le0_f32(vnegq_f32(vabsq_f32(g1)));

            float32x4_t num0 = vbslq_f32(vcgeq_f32(g0, v_zero), v_one, e0);
            float32x4_t num1 = vbslq_f32(vcgeq_f32(g1, v_zero), v_one, e1);
            float32x4_t s0   = vdivq_f32(num0, vaddq_f32(v_one, e0));
            float32x4_t s1   = vdivq_f32(num1, vaddq_f32(v_one, e1));

            vst1q_f32(out + i,      vmulq_f32(vmulq_f32(g0, s0), u0));
            vst1q_f32(out + i + 4u, vmulq_f32(vmulq_f32(g1, s1), u1));
        }
        for (; i + 4u <= n; i += 4u) {
            float32x4_t g0 = vld1q_f32(gate + i);
            float32x4_t u0 = vld1q_f32(up + i);
            float32x4_t e0 = phase_neon_exp_le0_f32(vnegq_f32(vabsq_f32(g0)));
            float32x4_t num0 = vbslq_f32(vcgeq_f32(g0, v_zero), v_one, e0);
            float32x4_t s0   = vdivq_f32(num0, vaddq_f32(v_one, e0));
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(g0, s0), u0));
        }
    }
#endif
    for (; i < n; ++i) {
        float g = gate[i];
        float s;
        if (g >= 0.0f) {
            float e = expf(-g);
            s = 1.0f / (1.0f + e);
        } else {
            float e = expf(g);
            s = e / (1.0f + e);
        }
        out[i] = (g * s) * up[i];
    }
    return 0;
}

int32_t phase_tensor_softmax_f32(
    const float *x,
    size_t x_len,
    float *out,
    size_t out_len,
    size_t rows,
    size_t cols
) {
    if (cols == 0u) {
        return -1;
    }
    if (rows == 0u) {
        return 0;
    }
    size_t total = 0u;
    if (mul_overflow_size(rows, cols, &total)) {
        return -1;
    }
    if (!x || !out || x_len < total || out_len < total) {
        return -2;
    }
    /* Read-only finiteness check across ALL rows BEFORE mutating `out` */
    for (size_t i = 0u; i < total; ++i) {
        if (!isfinite(x[i])) {
            return -4;
        }
    }
    for (size_t r = 0u; r < rows; ++r) {
        const float *xr = x + r * cols;
        float *yr = out + r * cols;
        float m = xr[0];
        size_t j = 1u;
#if defined(__ARM_NEON)
        if (cols >= 4u) {
            float32x4_t vmax = vld1q_f32(xr);
            size_t k = 4u;
            for (; k + 4u <= cols; k += 4u) {
                vmax = vmaxq_f32(vmax, vld1q_f32(xr + k));
            }
            float tmp4[4];
            vst1q_f32(tmp4, vmax);
            m = tmp4[0];
            for (int t = 1; t < 4; ++t) {
                if (tmp4[t] > m) m = tmp4[t];
            }
            j = k;
        }
#endif
        for (; j < cols; ++j) {
            if (xr[j] > m) m = xr[j];
        }
        double sum = 0.0;
        for (size_t c = 0u; c < cols; ++c) {
            double e = exp((double)xr[c] - (double)m);
            yr[c] = (float)e;
            sum += e;
        }
        if (!(sum > 0.0) || !isfinite(sum)) {
            return -4;
        }
        float inv_sum = (float)(1.0 / sum);
        size_t c = 0u;
#if defined(__ARM_NEON)
        float32x4_t vinv = vdupq_n_f32(inv_sum);
        for (; c + 4u <= cols; c += 4u) {
            vst1q_f32(yr + c, vmulq_f32(vld1q_f32(yr + c), vinv));
        }
#endif
        for (; c < cols; ++c) {
            yr[c] *= inv_sum;
        }
    }
    return 0;
}

static bool rope_validate_heads_f32(
    const float *buf,
    size_t n_heads,
    size_t head_dim,
    const float *cos_tab,
    const float *sin_tab
) {
    size_t half = head_dim / 2u;
    for (size_t h = 0u; h < n_heads; ++h) {
        const float *v0 = buf + h * head_dim;
        const float *v1 = v0 + half;
        for (size_t i = 0u; i < half; ++i) {
            float x0 = v0[i];
            float x1 = v1[i];
            if (!isfinite(x0) || !isfinite(x1)) {
                return false;
            }
            if (fabsf(x0) > 1e37f || fabsf(x1) > 1e37f) {
                float c = cos_tab[i];
                float s = sin_tab[i];
                float r0 = x0 * c - x1 * s;
                float r1 = x0 * s + x1 * c;
                if (!isfinite(r0) || !isfinite(r1)) {
                    return false;
                }
            }
        }
    }
    return true;
}

static void rope_apply_heads_f32(
    float *buf,
    size_t n_heads,
    size_t head_dim,
    const float *cos_tab,
    const float *sin_tab
) {
    size_t half = head_dim / 2u;
    for (size_t h = 0u; h < n_heads; ++h) {
        float *v0 = buf + h * head_dim;
        float *v1 = v0 + half;
        size_t i = 0u;
#if defined(__ARM_NEON)
        for (; i + 4u <= half; i += 4u) {
            float32x4_t x0 = vld1q_f32(v0 + i);
            float32x4_t x1 = vld1q_f32(v1 + i);
            float32x4_t vc = vld1q_f32(cos_tab + i);
            float32x4_t vs = vld1q_f32(sin_tab + i);
            float32x4_t r0 = vmlsq_f32(vmulq_f32(x0, vc), x1, vs);
            float32x4_t r1 = vmlaq_f32(vmulq_f32(x0, vs), x1, vc);
            vst1q_f32(v0 + i, r0);
            vst1q_f32(v1 + i, r1);
        }
#endif
        for (; i < half; ++i) {
            float x0 = v0[i];
            float x1 = v1[i];
            float c = cos_tab[i];
            float s = sin_tab[i];
            v0[i] = x0 * c - x1 * s;
            v1[i] = x0 * s + x1 * c;
        }
    }
}

int32_t phase_tensor_rope_f32(
    float *q,
    size_t q_len,
    float *k,
    size_t k_len,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t pos,
    float theta
) {
    if (head_dim == 0u || (head_dim & 1u) != 0u || !isfinite(theta) || theta <= 0.0f) {
        return -1;
    }
    size_t q_need = 0u, k_need = 0u;
    if (mul_overflow_size(n_heads, head_dim, &q_need) ||
        mul_overflow_size(n_kv_heads, head_dim, &k_need)) {
        return -1;
    }
    if ((q_need > 0u && (!q || q_len < q_need)) ||
        (k_need > 0u && (!k || k_len < k_need))) {
        return -2;
    }
    if (q_need == 0u && k_need == 0u) {
        return 0;
    }
    size_t half = head_dim / 2u;
    float stack_cos[256];
    float stack_sin[256];
    float *cos_tab = stack_cos;
    float *sin_tab = stack_sin;
    if (half > 256u) {
        size_t bytes = 0u;
        if (mul_overflow_size(half, sizeof(float), &bytes)) {
            return -1;
        }
        cos_tab = (float *)malloc(bytes);
        sin_tab = (float *)malloc(bytes);
        if (!cos_tab || !sin_tab) {
            free(cos_tab);
            free(sin_tab);
            return -3;
        }
    }
    double inv_dim = 1.0 / (double)head_dim;
    double log_theta = log((double)theta);
    bool trig_ok = isfinite(log_theta);
    for (size_t i = 0u; i < half && trig_ok; ++i) {
        double freq = exp(-((double)(2u * i) * inv_dim) * log_theta);
        double ang = (double)pos * freq;
        float cf = (float)cos(ang);
        float sf = (float)sin(ang);
        if (!isfinite(ang) || !isfinite(cf) || !isfinite(sf)) {
            trig_ok = false;
            break;
        }
        cos_tab[i] = cf;
        sin_tab[i] = sf;
    }
    if (!trig_ok ||
        (n_heads > 0u && !rope_validate_heads_f32(q, n_heads, head_dim, cos_tab, sin_tab)) ||
        (n_kv_heads > 0u && !rope_validate_heads_f32(k, n_kv_heads, head_dim, cos_tab, sin_tab))) {
        if (half > 256u) {
            free(cos_tab);
            free(sin_tab);
        }
        return -4;
    }
    if (n_heads > 0u) {
        rope_apply_heads_f32(q, n_heads, head_dim, cos_tab, sin_tab);
    }
    if (n_kv_heads > 0u) {
        rope_apply_heads_f32(k, n_kv_heads, head_dim, cos_tab, sin_tab);
    }
    if (half > 256u) {
        free(cos_tab);
        free(sin_tab);
    }
    return 0;
}

double phase_tensor_kl_div_f32(
    const float *student_logits,
    size_t s_len,
    const float *teacher_logits,
    size_t t_len,
    float *grad_student,
    size_t g_len,
    size_t rows,
    size_t vocab,
    float temp
) {
    if (rows == 0u || vocab == 0u || !isfinite(temp) || temp <= 0.0f) {
        return -1.0;
    }
    size_t total = 0u;
    if (mul_overflow_size(rows, vocab, &total)) {
        return -1.0;
    }
    if (!student_logits || !teacher_logits || !grad_student ||
        s_len < total || t_len < total || g_len < total) {
        return -2.0;
    }
    double inv_t = 1.0 / (double)temp;
    double t2 = (double)temp * (double)temp;
    double inv_rows = 1.0 / (double)rows;
    double grad_scale = (double)temp * inv_rows;
    if (!isfinite(inv_t) || !isfinite(t2) || !isfinite(grad_scale) ||
        grad_scale > (double)FLT_MAX) {
        return -4.0;
    }
    /* Read-only finiteness check across ALL rows BEFORE mutating `grad_student` */
    for (size_t i = 0u; i < total; ++i) {
        if (!isfinite(student_logits[i]) || !isfinite(teacher_logits[i])) {
            return -4.0;
        }
    }
    double total_kl = 0.0;

    for (size_t r = 0u; r < rows; ++r) {
        const float *sr = student_logits + r * vocab;
        const float *tr = teacher_logits + r * vocab;
        float *gr = grad_student + r * vocab;

        double max_s = -INFINITY;
        double max_t = -INFINITY;
        for (size_t j = 0u; j < vocab; ++j) {
            double sv = (double)sr[j] * inv_t;
            double tv = (double)tr[j] * inv_t;
            if (sv > max_s) max_s = sv;
            if (tv > max_t) max_t = tv;
        }
        double sum_s = 0.0;
        double sum_t = 0.0;
        for (size_t j = 0u; j < vocab; ++j) {
            sum_s += exp((double)sr[j] * inv_t - max_s);
            sum_t += exp((double)tr[j] * inv_t - max_t);
        }
        if (!(sum_s > 0.0) || !(sum_t > 0.0) || !isfinite(sum_s) || !isfinite(sum_t)) {
            return -4.0;
        }
        double lse_s = max_s + log(sum_s);
        double lse_t = max_t + log(sum_t);
        double row_kl = 0.0;
        for (size_t j = 0u; j < vocab; ++j) {
            double log_ps = (double)sr[j] * inv_t - lse_s;
            double log_pt = (double)tr[j] * inv_t - lse_t;
            double ps = exp(log_ps);
            double pt = exp(log_pt);
            row_kl += pt * (log_pt - log_ps);
            gr[j] = (float)(grad_scale * (ps - pt));
        }
        if (row_kl < 0.0 && row_kl > -1e-12) {
            row_kl = 0.0;
        }
        total_kl += row_kl;
    }
    double loss = t2 * total_kl * inv_rows;
    if (loss < 0.0) loss = 0.0;
    return isfinite(loss) ? loss : -4.0;
}

int32_t phase_tensor_adamw_f32(
    float *params,
    size_t p_len,
    const float *grads,
    size_t g_len,
    float *m,
    size_t m_len,
    float *v,
    size_t v_len,
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    uint64_t step
) {
    if (step == 0u || !isfinite(lr) || lr < 0.0f ||
        !isfinite(beta1) || beta1 < 0.0f || beta1 >= 1.0f ||
        !isfinite(beta2) || beta2 < 0.0f || beta2 >= 1.0f ||
        !isfinite(eps) || eps <= 0.0f || !isfinite(wd) || wd < 0.0f) {
        return -1;
    }
    if (n == 0u) {
        return 0;
    }
    if (!params || !grads || !m || !v ||
        p_len < n || g_len < n || m_len < n || v_len < n) {
        return -2;
    }
    double bc1 = 1.0 - pow((double)beta1, (double)step);
    double bc2 = 1.0 - pow((double)beta2, (double)step);
    if (!isfinite(bc1) || !(bc1 > 0.0) || !isfinite(bc2) || !(bc2 > 0.0)) {
        return -1;
    }
    double b1 = (double)beta1;
    double b2 = (double)beta2;
    double omb1 = 1.0 - b1;
    double omb2 = 1.0 - b2;
    double d_lr = (double)lr;
    double d_wd = (double)wd;
    double d_eps = (double)eps;

    float f_b1 = beta1;
    float f_omb1 = 1.0f - beta1;
    float f_b2 = beta2;
    float f_omb2 = 1.0f - beta2;
    float f_inv_bc1 = (float)(1.0 / bc1);
    float f_inv_bc2 = (float)(1.0 / bc2);
    float f_decay = (float)(1.0 - d_lr * d_wd);
    if (!isfinite(f_inv_bc1) || !isfinite(f_inv_bc2) || !isfinite(f_decay)) {
        return -5;
    }

    /* Dry-run finiteness guard covering BOTH f64 math and exact f32 NEON intermediates
     * BEFORE mutating any live params/moments (prevents f32 Inf/NaN corruption with rc=0). */
    for (size_t i = 0u; i < n; ++i) {
        float pf = params[i];
        float gf = grads[i];
        float m0f = m[i];
        float v0f = v[i];
        if (!isfinite(pf) || !isfinite(gf) || !isfinite(m0f) || !isfinite(v0f) || v0f < 0.0f) {
            return -5;
        }
        float gf2 = gf * gf;
        double g = (double)gf;
        double mi = b1 * (double)m0f + omb1 * g;
        double vi = b2 * (double)v0f + omb2 * g * g;
        float mf = f_b1 * m0f + f_omb1 * gf;
        float vf = f_b2 * v0f + f_omb2 * gf2;
        double mhat = mi / bc1;
        double vhat = vi / bc2;
        float mh_f = mf * f_inv_bc1;
        float vh_f = vf * f_inv_bc2;
        float den_f = sqrtf(vh_f >= 0.0f ? vh_f : 0.0f) + eps;
        float upd_f = mh_f / den_f;
        float pdec_f = pf * f_decay;
        float pnew_f = pdec_f - lr * upd_f;
        if (!isfinite(gf2) || !isfinite(mi) || !isfinite(vi) ||
            !isfinite((float)mi) || !isfinite((float)vi) ||
            !isfinite(mf) || !isfinite(vf) || vf < 0.0f ||
            !isfinite(mhat) || !isfinite(vhat) || vhat < 0.0 ||
            !isfinite(mh_f) || !isfinite(vh_f) || vh_f < 0.0f ||
            !isfinite(den_f) || !(den_f > 0.0f) || !isfinite(upd_f) ||
            !isfinite(pdec_f) || !isfinite(pnew_f)) {
            return -5;
        }
        double wi = (double)pf;
        wi = wi * (1.0 - d_lr * d_wd) - d_lr * (mhat / (sqrt(vhat) + d_eps));
        float wf = (float)wi;
        if (!isfinite(wi) || !isfinite(wf)) {
            return -5;
        }
    }

    size_t i = 0u;
#if defined(__ARM_NEON)
    float32x4_t vb1 = vdupq_n_f32(f_b1);
    float32x4_t vomb1 = vdupq_n_f32(f_omb1);
    float32x4_t vb2 = vdupq_n_f32(f_b2);
    float32x4_t vomb2 = vdupq_n_f32(f_omb2);
    float32x4_t vinb1 = vdupq_n_f32(f_inv_bc1);
    float32x4_t vinb2 = vdupq_n_f32(f_inv_bc2);
    float32x4_t vlr = vdupq_n_f32(lr);
    float32x4_t veps = vdupq_n_f32(eps);
    float32x4_t vdec = vdupq_n_f32(f_decay);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vg = vld1q_f32(grads + i);
        float32x4_t vm = vmlaq_f32(vmulq_f32(vb1, vld1q_f32(m + i)), vomb1, vg);
        float32x4_t vv = vmlaq_f32(vmulq_f32(vb2, vld1q_f32(v + i)), vomb2, vmulq_f32(vg, vg));
        vst1q_f32(m + i, vm);
        vst1q_f32(v + i, vv);
        float32x4_t vmh = vmulq_f32(vm, vinb1);
        float32x4_t vvh = vmulq_f32(vv, vinb2);
        float32x4_t vden = vaddq_f32(vsqrtq_f32(vvh), veps);
        float32x4_t vupd = vdivq_f32(vmh, vden);
        float32x4_t vp = vmlsq_f32(vmulq_f32(vld1q_f32(params + i), vdec), vlr, vupd);
        vst1q_f32(params + i, vp);
    }
#endif
    for (; i < n; ++i) {
        double g = (double)grads[i];
        double mi = b1 * (double)m[i] + omb1 * g;
        double vi = b2 * (double)v[i] + omb2 * g * g;
        m[i] = (float)mi;
        v[i] = (float)vi;
        double mhat = mi / bc1;
        double vhat = vi / bc2;
        double wi = (double)params[i];
        wi = wi * (1.0 - d_lr * d_wd) - d_lr * (mhat / (sqrt(vhat) + d_eps));
        params[i] = (float)wi;
    }
    return 0;
}
