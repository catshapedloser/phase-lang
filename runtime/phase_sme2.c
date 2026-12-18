#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if !(defined(__APPLE__) && defined(__aarch64__))
#include "phase_rt.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    PORTABLE_SGEMM_MC = 64u,
    PORTABLE_SGEMM_NC = 128u,
    PORTABLE_SGEMM_KC = 128u,
    PORTABLE_DGEMM_MC = 64u,
    PORTABLE_DGEMM_NC = 128u,
    PORTABLE_DGEMM_KC = 64u
};

#if defined(__AVX512F__)
#define PORTABLE_SGEMM_MR 6u
#define PORTABLE_SGEMM_NR 32u
#define PORTABLE_DGEMM_MR 6u
#define PORTABLE_DGEMM_NR 16u
#else
#define PORTABLE_SGEMM_MR 4u
#define PORTABLE_SGEMM_NR 16u
#define PORTABLE_DGEMM_MR 4u
#define PORTABLE_DGEMM_NR 8u
#endif

int phase_sme2_available(void) { return 0; }
uint64_t phase_sme2_vl_f32(void) { return 0u; }
uint64_t phase_sme2_vl_f64(void) { return 0u; }
size_t phase_sme2_sgemm_scratch_floats(void) { return 0u; }
size_t phase_sme2_dgemm_scratch_doubles(void) { return 0u; }

static inline void portable_pack_b_f32(
    const float * restrict B,
    size_t ldb,
    float * restrict Bp,
    size_t k0,
    size_t kc,
    size_t j0,
    size_t nr
) {
    if (nr == PORTABLE_SGEMM_NR) {
        for (size_t k = 0u; k < kc; ++k) {
            const float * restrict src = B + (k0 + k) * ldb + j0;
            float * restrict dst = Bp + k * PORTABLE_SGEMM_NR;
            for (size_t j = 0u; j < PORTABLE_SGEMM_NR; ++j) {
                dst[j] = src[j];
            }
        }
    } else {
        for (size_t k = 0u; k < kc; ++k) {
            const float * restrict src = B + (k0 + k) * ldb + j0;
            float * restrict dst = Bp + k * PORTABLE_SGEMM_NR;
            for (size_t j = 0u; j < nr; ++j) {
                dst[j] = src[j];
            }
            for (size_t j = nr; j < PORTABLE_SGEMM_NR; ++j) {
                dst[j] = 0.0f;
            }
        }
    }
}

static inline void portable_sgemm_micro_full(
    size_t kc,
    const float * restrict A,
    size_t lda,
    const float * restrict Bp,
    float * restrict C,
    size_t ldc
) {
    float c[PORTABLE_SGEMM_MR][PORTABLE_SGEMM_NR];
    for (size_t r = 0u; r < PORTABLE_SGEMM_MR; ++r) {
        const float * restrict crow = C + r * ldc;
        for (size_t j = 0u; j < PORTABLE_SGEMM_NR; ++j) {
            c[r][j] = crow[j];
        }
    }
    for (size_t k = 0u; k < kc; ++k) {
        const float * restrict bp = Bp + k * PORTABLE_SGEMM_NR;
        for (size_t r = 0u; r < PORTABLE_SGEMM_MR; ++r) {
            const float a = A[r * lda + k];
            for (size_t j = 0u; j < PORTABLE_SGEMM_NR; ++j) {
                c[r][j] += a * bp[j];
            }
        }
    }
    for (size_t r = 0u; r < PORTABLE_SGEMM_MR; ++r) {
        float * restrict crow = C + r * ldc;
        for (size_t j = 0u; j < PORTABLE_SGEMM_NR; ++j) {
            crow[j] = c[r][j];
        }
    }
}

static inline void portable_sgemm_micro_edge(
    size_t mr,
    size_t nr,
    size_t kc,
    const float * restrict A,
    size_t lda,
    const float * restrict Bp,
    float * restrict C,
    size_t ldc
) {
    for (size_t r = 0u; r < mr; ++r) {
        float * restrict crow = C + r * ldc;
        const float * restrict arow = A + r * lda;
        for (size_t k = 0u; k < kc; ++k) {
            const float a = arow[k];
            const float * restrict bp = Bp + k * PORTABLE_SGEMM_NR;
            for (size_t j = 0u; j < nr; ++j) {
                crow[j] += a * bp[j];
            }
        }
    }
}

void phase_sme2_sgemm_range(
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K,
    size_t m_start,
    size_t m_end,
    float *scratch
) {
    (void)scratch;
    if (m_start >= m_end || m_end > M || N == 0u) return;

    for (size_t i = m_start; i < m_end; ++i) {
        float * restrict ci = C + i * N;
        if (bias != NULL) {
            memcpy(ci, bias, N * sizeof(float));
        } else {
            memset(ci, 0, N * sizeof(float));
        }
    }

    if (K > 0u) {
        _Alignas(64) float bp_panel[PORTABLE_SGEMM_KC * PORTABLE_SGEMM_NR];
        for (size_t k0 = 0u; k0 < K; k0 += PORTABLE_SGEMM_KC) {
            size_t kc = (k0 + PORTABLE_SGEMM_KC <= K) ? PORTABLE_SGEMM_KC : (K - k0);
            for (size_t j0 = 0u; j0 < N; j0 += PORTABLE_SGEMM_NC) {
                size_t nc = (j0 + PORTABLE_SGEMM_NC <= N) ? PORTABLE_SGEMM_NC : (N - j0);
                for (size_t jr = 0u; jr < nc; jr += PORTABLE_SGEMM_NR) {
                    size_t nr = (jr + PORTABLE_SGEMM_NR <= nc) ? PORTABLE_SGEMM_NR : (nc - jr);
                    portable_pack_b_f32(B, N, bp_panel, k0, kc, j0 + jr, nr);
                    for (size_t i0 = m_start; i0 < m_end; i0 += PORTABLE_SGEMM_MC) {
                        size_t mc = (i0 + PORTABLE_SGEMM_MC <= m_end) ? PORTABLE_SGEMM_MC : (m_end - i0);
                        size_t ir = 0u;
                        if (nr == PORTABLE_SGEMM_NR) {
                            for (; ir + PORTABLE_SGEMM_MR <= mc; ir += PORTABLE_SGEMM_MR) {
                                portable_sgemm_micro_full(
                                    kc,
                                    A + (i0 + ir) * K + k0,
                                    K,
                                    bp_panel,
                                    C + (i0 + ir) * N + (j0 + jr),
                                    N
                                );
                            }
                        }
                        if (ir < mc) {
                            portable_sgemm_micro_edge(
                                mc - ir,
                                nr,
                                kc,
                                A + (i0 + ir) * K + k0,
                                K,
                                bp_panel,
                                C + (i0 + ir) * N + (j0 + jr),
                                N
                            );
                        }
                    }
                }
            }
        }
    }

    if (apply_relu) {
        for (size_t i = m_start; i < m_end; ++i) {
            float * restrict ci = C + i * N;
            for (size_t j = 0u; j < N; ++j) {
                if (ci[j] < 0.0f) ci[j] = 0.0f;
            }
        }
    }
}

typedef struct {
    const float *A, *B, *bias;
    float *C;
    int apply_relu;
    size_t M, N, K;
} portable_sgemm_par_t;

static void portable_sgemm_par_worker(void *raw, size_t chunk_id, size_t start, size_t end) {
    (void)chunk_id;
    portable_sgemm_par_t *p = (portable_sgemm_par_t *)raw;
    phase_sme2_sgemm_range(p->A, p->B, p->C, p->bias, p->apply_relu, p->M, p->N, p->K, start, end, NULL);
}

void phase_sme2_sgemm_bias_relu(
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K
) {
    if (M == 0u || N == 0u) return;
    portable_sgemm_par_t ctx = {A, B, bias, C, apply_relu, M, N, K};
    if (M * N * K >= 1048576u && M >= 32u) {
        size_t chunks = phase_par_default_chunks(M, 32u);
        if (chunks > 1u) {
            phase_par_for_ranges(M, chunks, &ctx, portable_sgemm_par_worker);
            return;
        }
    }
    phase_sme2_sgemm_range(A, B, C, bias, apply_relu, M, N, K, 0u, M, NULL);
}

void phase_sme2_sgemm(
    const float *A,
    const float *B,
    float *C,
    size_t M,
    size_t N,
    size_t K
) {
    phase_sme2_sgemm_bias_relu(A, B, C, NULL, 0, M, N, K);
}

static inline void portable_pack_b_f64(
    const double * restrict B,
    size_t ldb,
    double * restrict Bp,
    size_t k0,
    size_t kc,
    size_t j0,
    size_t nr
) {
    if (nr == PORTABLE_DGEMM_NR) {
        for (size_t k = 0u; k < kc; ++k) {
            const double * restrict src = B + (k0 + k) * ldb + j0;
            double * restrict dst = Bp + k * PORTABLE_DGEMM_NR;
            for (size_t j = 0u; j < PORTABLE_DGEMM_NR; ++j) {
                dst[j] = src[j];
            }
        }
    } else {
        for (size_t k = 0u; k < kc; ++k) {
            const double * restrict src = B + (k0 + k) * ldb + j0;
            double * restrict dst = Bp + k * PORTABLE_DGEMM_NR;
            for (size_t j = 0u; j < nr; ++j) {
                dst[j] = src[j];
            }
            for (size_t j = nr; j < PORTABLE_DGEMM_NR; ++j) {
                dst[j] = 0.0;
            }
        }
    }
}

static inline void portable_dgemm_micro_full(
    size_t kc,
    const double * restrict A,
    size_t lda,
    const double * restrict Bp,
    double * restrict C,
    size_t ldc
) {
    double c[PORTABLE_DGEMM_MR][PORTABLE_DGEMM_NR];
    for (size_t r = 0u; r < PORTABLE_DGEMM_MR; ++r) {
        const double * restrict crow = C + r * ldc;
        for (size_t j = 0u; j < PORTABLE_DGEMM_NR; ++j) {
            c[r][j] = crow[j];
        }
    }
    for (size_t k = 0u; k < kc; ++k) {
        const double * restrict bp = Bp + k * PORTABLE_DGEMM_NR;
        for (size_t r = 0u; r < PORTABLE_DGEMM_MR; ++r) {
            const double a = A[r * lda + k];
            for (size_t j = 0u; j < PORTABLE_DGEMM_NR; ++j) {
                c[r][j] += a * bp[j];
            }
        }
    }
    for (size_t r = 0u; r < PORTABLE_DGEMM_MR; ++r) {
        double * restrict crow = C + r * ldc;
        for (size_t j = 0u; j < PORTABLE_DGEMM_NR; ++j) {
            crow[j] = c[r][j];
        }
    }
}

static inline void portable_dgemm_micro_edge(
    size_t mr,
    size_t nr,
    size_t kc,
    const double * restrict A,
    size_t lda,
    const double * restrict Bp,
    double * restrict C,
    size_t ldc
) {
    for (size_t r = 0u; r < mr; ++r) {
        double * restrict crow = C + r * ldc;
        const double * restrict arow = A + r * lda;
        for (size_t k = 0u; k < kc; ++k) {
            const double a = arow[k];
            const double * restrict bp = Bp + k * PORTABLE_DGEMM_NR;
            for (size_t j = 0u; j < nr; ++j) {
                crow[j] += a * bp[j];
            }
        }
    }
}

void phase_sme2_dgemm_range(
    const double *A,
    const double *B,
    double *C,
    size_t M,
    size_t N,
    size_t K,
    size_t m_start,
    size_t m_end,
    double *scratch
) {
    (void)scratch;
    if (m_start >= m_end || m_end > M || N == 0u) return;

    for (size_t i = m_start; i < m_end; ++i) {
        memset(C + i * N, 0, N * sizeof(double));
    }

    if (K == 0u) return;

    _Alignas(64) double bp_panel[PORTABLE_DGEMM_KC * PORTABLE_DGEMM_NR];
    for (size_t k0 = 0u; k0 < K; k0 += PORTABLE_DGEMM_KC) {
        size_t kc = (k0 + PORTABLE_DGEMM_KC <= K) ? PORTABLE_DGEMM_KC : (K - k0);
        for (size_t j0 = 0u; j0 < N; j0 += PORTABLE_DGEMM_NC) {
            size_t nc = (j0 + PORTABLE_DGEMM_NC <= N) ? PORTABLE_DGEMM_NC : (N - j0);
            for (size_t jr = 0u; jr < nc; jr += PORTABLE_DGEMM_NR) {
                size_t nr = (jr + PORTABLE_DGEMM_NR <= nc) ? PORTABLE_DGEMM_NR : (nc - jr);
                portable_pack_b_f64(B, N, bp_panel, k0, kc, j0 + jr, nr);
                for (size_t i0 = m_start; i0 < m_end; i0 += PORTABLE_DGEMM_MC) {
                    size_t mc = (i0 + PORTABLE_DGEMM_MC <= m_end) ? PORTABLE_DGEMM_MC : (m_end - i0);
                    size_t ir = 0u;
                    if (nr == PORTABLE_DGEMM_NR) {
                        for (; ir + PORTABLE_DGEMM_MR <= mc; ir += PORTABLE_DGEMM_MR) {
                            portable_dgemm_micro_full(
                                kc,
                                A + (i0 + ir) * K + k0,
                                K,
                                bp_panel,
                                C + (i0 + ir) * N + (j0 + jr),
                                N
                            );
                        }
                    }
                    if (ir < mc) {
                        portable_dgemm_micro_edge(
                            mc - ir,
                            nr,
                            kc,
                            A + (i0 + ir) * K + k0,
                            K,
                            bp_panel,
                            C + (i0 + ir) * N + (j0 + jr),
                            N
                        );
                    }
                }
            }
        }
    }
}

typedef struct {
    const double *A, *B;
    double *C;
    size_t M, N, K;
} portable_dgemm_par_t;

static void portable_dgemm_par_worker(void *raw, size_t chunk_id, size_t start, size_t end) {
    (void)chunk_id;
    portable_dgemm_par_t *p = (portable_dgemm_par_t *)raw;
    phase_sme2_dgemm_range(p->A, p->B, p->C, p->M, p->N, p->K, start, end, NULL);
}

void phase_sme2_dgemm(
    const double *A,
    const double *B,
    double *C,
    size_t M,
    size_t N,
    size_t K
) {
    if (M == 0u || N == 0u) return;
    portable_dgemm_par_t ctx = {A, B, C, M, N, K};
    if (M * N * K >= 1048576u && M >= 32u) {
        size_t chunks = phase_par_default_chunks(M, 32u);
        if (chunks > 1u) {
            phase_par_for_ranges(M, chunks, &ctx, portable_dgemm_par_worker);
            return;
        }
    }
    phase_sme2_dgemm_range(A, B, C, M, N, K, 0u, M, NULL);
}
#else
#define _DARWIN_C_SOURCE
#include "phase_rt.h"

#include <arm_neon.h>
#include <arm_sme.h>
#include <dispatch/dispatch.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

enum {
    SME2_SGEMM_MC = 128u,
    SME2_SGEMM_NC = 256u,
    SME2_SGEMM_KC = 256u,
    SME2_DGEMM_MC = 64u,
    SME2_DGEMM_NC = 128u,
    SME2_DGEMM_KC = 256u
};

static int query_sysctl_flag(const char *name) {
    int val = 0;
    size_t sz = sizeof(val);
    if (sysctlbyname(name, &val, &sz, NULL, 0) != 0) {
        return 0;
    }
    return val != 0 ? 1 : 0;
}

static dispatch_once_t g_sme2_feat_once;
static int g_has_sme2 = 0;
static int g_has_sme_f64 = 0;
static uint64_t g_sme2_vl_f32 = 0u;
static uint64_t g_sme2_vl_f64 = 0u;

__arm_locally_streaming
static uint64_t sme2_raw_svcntw(void) {
    return svcntw();
}

__arm_locally_streaming
static uint64_t sme2_raw_svcntd(void) {
    return svcntd();
}

static void init_sme2_features(void *unused) {
    (void)unused;
    int sme = query_sysctl_flag("hw.optional.arm.FEAT_SME");
    int sme2 = query_sysctl_flag("hw.optional.arm.FEAT_SME2");
    int f64 = query_sysctl_flag("hw.optional.arm.FEAT_SME_F64F64");
    g_has_sme2 = (sme && sme2) ? 1 : 0;
    g_has_sme_f64 = (g_has_sme2 && f64) ? 1 : 0;
    g_sme2_vl_f32 = g_has_sme2 ? sme2_raw_svcntw() : 0u;
    g_sme2_vl_f64 = g_has_sme_f64 ? sme2_raw_svcntd() : 0u;
}

int phase_sme2_available(void) {
    dispatch_once_f(&g_sme2_feat_once, NULL, init_sme2_features);
    return g_has_sme2;
}

uint64_t phase_sme2_vl_f32(void) {
    dispatch_once_f(&g_sme2_feat_once, NULL, init_sme2_features);
    return g_sme2_vl_f32;
}

uint64_t phase_sme2_vl_f64(void) {
    dispatch_once_f(&g_sme2_feat_once, NULL, init_sme2_features);
    return g_sme2_vl_f64;
}

size_t phase_sme2_sgemm_scratch_floats(void) {
    return (size_t)SME2_SGEMM_MC * (size_t)SME2_SGEMM_KC +
           (size_t)SME2_SGEMM_NC * (size_t)SME2_SGEMM_KC;
}

size_t phase_sme2_dgemm_scratch_doubles(void) {
    return (size_t)SME2_DGEMM_MC * (size_t)SME2_DGEMM_KC +
           (size_t)SME2_DGEMM_NC * (size_t)SME2_DGEMM_KC;
}

static void *sme2_alloc_128(size_t bytes) {
    size_t eff = bytes == 0u ? 128u : bytes;
    size_t rounded = (eff + 127u) & ~(size_t)127u;
    return aligned_alloc(128u, rounded);
}

static inline int is_valid_sme2_vl_f32(uint64_t vl) {
    return (vl >= 4u && vl <= 64u && (vl & (vl - 1u)) == 0u);
}

static void apply_zero_k_epilogue_f32(
    float * restrict C,
    const float * restrict bias,
    int apply_relu,
    size_t N,
    size_t m_start,
    size_t m_end
) {
    for (size_t i = m_start; i < m_end; ++i) {
        float *row = C + i * N;
        if (bias == NULL) {
            memset(row, 0, N * sizeof(float));
        } else {
            for (size_t j = 0u; j < N; ++j) {
                float v = bias[j];
                if (apply_relu && v < 0.0f) {
                    v = 0.0f;
                }
                row[j] = v;
            }
        }
    }
}

/* Portable cache-tiled NEON FP32 fallback */
static void portable_sgemm_range(
    const float * restrict A,
    const float * restrict B,
    float * restrict C,
    const float * restrict bias,
    int apply_relu,
    size_t M, size_t N, size_t K,
    size_t m_start, size_t m_end
) {
    if (M == 0u || N == 0u) return;
    if (m_end > M) m_end = M;
    if (m_start >= m_end) return;
    if (K == 0u) {
        apply_zero_k_epilogue_f32(C, bias, apply_relu, N, m_start, m_end);
        return;
    }
    memset(C + m_start * N, 0, (m_end - m_start) * N * sizeof(float));
    const size_t TILE = 64u;
    for (size_t i0 = m_start; i0 < m_end; i0 += TILE) {
        size_t i_max = (i0 + TILE <= m_end) ? (i0 + TILE) : m_end;
        for (size_t k0 = 0u; k0 < K; k0 += TILE) {
            size_t k_max = (k0 + TILE <= K) ? (k0 + TILE) : K;
            for (size_t j0 = 0u; j0 < N; j0 += TILE) {
                size_t j_max = (j0 + TILE <= N) ? (j0 + TILE) : N;
                for (size_t i = i0; i < i_max; ++i) {
                    float * restrict crow = C + i * N;
                    for (size_t k = k0; k < k_max; ++k) {
                        float aik = A[i * K + k];
                        float32x4_t va = vdupq_n_f32(aik);
                        const float * restrict brow = B + k * N;
                        size_t j = j0;
                        for (; j + 4u <= j_max; j += 4u) {
                            float32x4_t vc = vld1q_f32(crow + j);
                            float32x4_t vb = vld1q_f32(brow + j);
                            vst1q_f32(crow + j, vfmaq_f32(vc, va, vb));
                        }
                        for (; j < j_max; ++j) {
                            crow[j] += aik * brow[j];
                        }
                    }
                }
            }
        }
    }
    if (bias != NULL || apply_relu) {
        float32x4_t vz = vdupq_n_f32(0.0f);
        for (size_t i = m_start; i < m_end; ++i) {
            float * restrict crow = C + i * N;
            size_t j = 0u;
            for (; j + 4u <= N; j += 4u) {
                float32x4_t v = vld1q_f32(crow + j);
                if (bias != NULL) v = vaddq_f32(v, vld1q_f32(bias + j));
                if (apply_relu) v = vmaxq_f32(v, vz);
                vst1q_f32(crow + j, v);
            }
            for (; j < N; ++j) {
                float v = crow[j] + (bias != NULL ? bias[j] : 0.0f);
                if (apply_relu && v < 0.0f) v = 0.0f;
                crow[j] = v;
            }
        }
    }
}

/* NEON 4x4 in-register transpose packer for A[m0..m0+32, k0..k0+kc] -> packed[k * 32 + r] */
static inline void pack_a_32_neon(
    const float * restrict A, size_t lda,
    float * restrict Ap,
    size_t m0, size_t M_limit,
    size_t k0, size_t kc
) {
    if (m0 + 32u <= M_limit) {
        size_t k = 0u;
        for (; k + 4u <= kc; k += 4u) {
            size_t gk = k0 + k;
            float *dst = Ap + k * 32u;
            for (size_t r = 0u; r < 32u; r += 4u) {
                float32x4_t r0 = vld1q_f32(A + (m0 + r + 0u) * lda + gk);
                float32x4_t r1 = vld1q_f32(A + (m0 + r + 1u) * lda + gk);
                float32x4_t r2 = vld1q_f32(A + (m0 + r + 2u) * lda + gk);
                float32x4_t r3 = vld1q_f32(A + (m0 + r + 3u) * lda + gk);
                float32x4x2_t t01 = vtrnq_f32(r0, r1);
                float32x4x2_t t23 = vtrnq_f32(r2, r3);
                vst1q_f32(dst + 0u * 32u + r, vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
                vst1q_f32(dst + 1u * 32u + r, vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
                vst1q_f32(dst + 2u * 32u + r, vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
                vst1q_f32(dst + 3u * 32u + r, vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
            }
        }
        for (; k < kc; ++k) {
            size_t gk = k0 + k;
            float *dst = Ap + k * 32u;
            for (size_t r = 0u; r < 32u; ++r) {
                dst[r] = A[(m0 + r) * lda + gk];
            }
        }
    } else {
        for (size_t k = 0u; k < kc; ++k) {
            size_t gk = k0 + k;
            float *dst = Ap + k * 32u;
            for (size_t r = 0u; r < 32u; ++r) {
                size_t gr = m0 + r;
                dst[r] = (gr < M_limit) ? A[gr * lda + gk] : 0.0f;
            }
        }
    }
}

/* NEON vector packer for B[k0..k0+kc, n0..n0+32] -> packed[k * 32 + c] */
static inline void pack_b_32_neon(
    const float * restrict B, size_t ldb,
    float * restrict Bp,
    size_t k0, size_t kc,
    size_t n0, size_t N
) {
    if (n0 + 32u <= N) {
        for (size_t k = 0u; k < kc; ++k) {
            const float *src = B + (k0 + k) * ldb + n0;
            float *dst = Bp + k * 32u;
            vst1q_f32(dst + 0u,  vld1q_f32(src + 0u));
            vst1q_f32(dst + 4u,  vld1q_f32(src + 4u));
            vst1q_f32(dst + 8u,  vld1q_f32(src + 8u));
            vst1q_f32(dst + 12u, vld1q_f32(src + 12u));
            vst1q_f32(dst + 16u, vld1q_f32(src + 16u));
            vst1q_f32(dst + 20u, vld1q_f32(src + 20u));
            vst1q_f32(dst + 24u, vld1q_f32(src + 24u));
            vst1q_f32(dst + 28u, vld1q_f32(src + 28u));
        }
    } else {
        size_t rem = (n0 < N) ? (N - n0) : 0u;
        for (size_t k = 0u; k < kc; ++k) {
            const float *src = B + (k0 + k) * ldb + n0;
            float *dst = Bp + k * 32u;
            for (size_t c = 0u; c < rem; ++c) dst[c] = src[c];
            for (size_t c = rem; c < 32u; ++c) dst[c] = 0.0f;
        }
    }
}

/* Hoisted streaming-mode FP32 strip across n_blocks (4x unrolled FMOPA + fused ZA-drain Bias+ReLU) */
__arm_locally_streaming
__arm_new("za")
static void sme2_strip_f32(
    const float * restrict Ap_mb,
    const float * restrict Bp_all,
    float * restrict C_row,
    size_t ldc,
    size_t m_rem,
    size_t n0,
    size_t nc,
    size_t kc,
    int accumulate,
    const float * restrict bias,
    int apply_relu
) {
    svbool_t pg = svptrue_b32();
    svfloat32_t vz = svdup_f32(0.0f);
    size_t n_tiles = (nc + 31u) / 32u;

    for (size_t nt = 0u; nt < n_tiles; ++nt) {
        size_t nc_col = n0 + nt * 32u;
        size_t n_rem = (nt * 32u + 32u <= nc) ? 32u : (nc - nt * 32u);
        const float *ap = Ap_mb;
        const float *bp = Bp_all + nt * (32u * kc);
        float *Ctile = C_row + nc_col;

        svbool_t pn0 = svwhilelt_b32_u64(0u, n_rem);
        svbool_t pn1 = svwhilelt_b32_u64(16u, n_rem);

        if (accumulate) {
            for (uint32_t r = 0u; r < 16u && r < m_rem; ++r) {
                svld1_hor_za32(0, r, pn0, Ctile + r * ldc);
                if (n_rem > 16u) svld1_hor_za32(1, r, pn1, Ctile + r * ldc + 16u);
            }
            for (uint32_t r = 0u; r < 16u && (r + 16u) < m_rem; ++r) {
                svld1_hor_za32(2, r, pn0, Ctile + (r + 16u) * ldc);
                if (n_rem > 16u) svld1_hor_za32(3, r, pn1, Ctile + (r + 16u) * ldc + 16u);
            }
        } else {
            svzero_za();
        }

        size_t k = 0u;
        for (; k + 4u <= kc; k += 4u) {
            svfloat32_t a0 = svld1_f32(pg, ap);
            svfloat32_t a1 = svld1_f32(pg, ap + 16u);
            svfloat32_t b0 = svld1_f32(pg, bp);
            svfloat32_t b1 = svld1_f32(pg, bp + 16u);
            svmopa_za32_f32_m(0, pg, pg, a0, b0);
            svmopa_za32_f32_m(1, pg, pg, a0, b1);
            svmopa_za32_f32_m(2, pg, pg, a1, b0);
            svmopa_za32_f32_m(3, pg, pg, a1, b1);

            a0 = svld1_f32(pg, ap + 32u);
            a1 = svld1_f32(pg, ap + 48u);
            b0 = svld1_f32(pg, bp + 32u);
            b1 = svld1_f32(pg, bp + 48u);
            svmopa_za32_f32_m(0, pg, pg, a0, b0);
            svmopa_za32_f32_m(1, pg, pg, a0, b1);
            svmopa_za32_f32_m(2, pg, pg, a1, b0);
            svmopa_za32_f32_m(3, pg, pg, a1, b1);

            a0 = svld1_f32(pg, ap + 64u);
            a1 = svld1_f32(pg, ap + 80u);
            b0 = svld1_f32(pg, bp + 64u);
            b1 = svld1_f32(pg, bp + 80u);
            svmopa_za32_f32_m(0, pg, pg, a0, b0);
            svmopa_za32_f32_m(1, pg, pg, a0, b1);
            svmopa_za32_f32_m(2, pg, pg, a1, b0);
            svmopa_za32_f32_m(3, pg, pg, a1, b1);

            a0 = svld1_f32(pg, ap + 96u);
            a1 = svld1_f32(pg, ap + 112u);
            b0 = svld1_f32(pg, bp + 96u);
            b1 = svld1_f32(pg, bp + 112u);
            svmopa_za32_f32_m(0, pg, pg, a0, b0);
            svmopa_za32_f32_m(1, pg, pg, a0, b1);
            svmopa_za32_f32_m(2, pg, pg, a1, b0);
            svmopa_za32_f32_m(3, pg, pg, a1, b1);

            ap += 128u;
            bp += 128u;
        }
        for (; k < kc; ++k) {
            svfloat32_t a0 = svld1_f32(pg, ap);
            svfloat32_t a1 = svld1_f32(pg, ap + 16u);
            svfloat32_t b0 = svld1_f32(pg, bp);
            svfloat32_t b1 = svld1_f32(pg, bp + 16u);
            svmopa_za32_f32_m(0, pg, pg, a0, b0);
            svmopa_za32_f32_m(1, pg, pg, a0, b1);
            svmopa_za32_f32_m(2, pg, pg, a1, b0);
            svmopa_za32_f32_m(3, pg, pg, a1, b1);
            ap += 32u;
            bp += 32u;
        }

        if (bias == NULL && !apply_relu) {
            if (m_rem == 32u && n_rem == 32u) {
                for (uint32_t r = 0u; r < 16u; ++r) {
                    svst1_hor_za32(0, r, pg, Ctile + r * ldc);
                    svst1_hor_za32(1, r, pg, Ctile + r * ldc + 16u);
                    svst1_hor_za32(2, r, pg, Ctile + (r + 16u) * ldc);
                    svst1_hor_za32(3, r, pg, Ctile + (r + 16u) * ldc + 16u);
                }
            } else {
                for (uint32_t r = 0u; r < 16u && r < m_rem; ++r) {
                    svst1_hor_za32(0, r, pn0, Ctile + r * ldc);
                    if (n_rem > 16u) svst1_hor_za32(1, r, pn1, Ctile + r * ldc + 16u);
                }
                for (uint32_t r = 0u; r < 16u && (r + 16u) < m_rem; ++r) {
                    svst1_hor_za32(2, r, pn0, Ctile + (r + 16u) * ldc);
                    if (n_rem > 16u) svst1_hor_za32(3, r, pn1, Ctile + (r + 16u) * ldc + 16u);
                }
            }
        } else {
            svfloat32_t vb0 = (bias != NULL) ? svld1_f32(pn0, bias + nc_col) : vz;
            svfloat32_t vb1 = (bias != NULL && n_rem > 16u) ? svld1_f32(pn1, bias + nc_col + 16u) : vz;
            for (uint32_t r = 0u; r < 16u && r < m_rem; ++r) {
                svfloat32_t v0 = svread_hor_za32_f32_m(vz, pn0, 0, r);
                if (bias != NULL) v0 = svadd_f32_x(pn0, v0, vb0);
                if (apply_relu) v0 = svmax_f32_x(pn0, v0, vz);
                svst1_f32(pn0, Ctile + r * ldc, v0);
                if (n_rem > 16u) {
                    svfloat32_t v1 = svread_hor_za32_f32_m(vz, pn1, 1, r);
                    if (bias != NULL) v1 = svadd_f32_x(pn1, v1, vb1);
                    if (apply_relu) v1 = svmax_f32_x(pn1, v1, vz);
                    svst1_f32(pn1, Ctile + r * ldc + 16u, v1);
                }
            }
            for (uint32_t r = 0u; r < 16u && (r + 16u) < m_rem; ++r) {
                svfloat32_t v2 = svread_hor_za32_f32_m(vz, pn0, 2, r);
                if (bias != NULL) v2 = svadd_f32_x(pn0, v2, vb0);
                if (apply_relu) v2 = svmax_f32_x(pn0, v2, vz);
                svst1_f32(pn0, Ctile + (r + 16u) * ldc, v2);
                if (n_rem > 16u) {
                    svfloat32_t v3 = svread_hor_za32_f32_m(vz, pn1, 3, r);
                    if (bias != NULL) v3 = svadd_f32_x(pn1, v3, vb1);
                    if (apply_relu) v3 = svmax_f32_x(pn1, v3, vz);
                    svst1_f32(pn1, Ctile + (r + 16u) * ldc + 16u, v3);
                }
            }
        }
    }
}

void phase_sme2_sgemm_range(
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K,
    size_t m_start,
    size_t m_end,
    float *scratch
) {
    if (M == 0u || N == 0u) return;
    if (m_end > M) m_end = M;
    if (m_start >= m_end) return;
    if (K == 0u) {
        apply_zero_k_epilogue_f32(C, bias, apply_relu, N, m_start, m_end);
        return;
    }
    const uint64_t vl = phase_sme2_vl_f32();
    if (vl != 16u || !is_valid_sme2_vl_f32(vl)) {
        portable_sgemm_range(A, B, C, bias, apply_relu, M, N, K, m_start, m_end);
        return;
    }

    float *owned_scratch = NULL;
    if (scratch == NULL) {
        owned_scratch = (float *)sme2_alloc_128(phase_sme2_sgemm_scratch_floats() * sizeof(float));
        if (owned_scratch == NULL) {
            portable_sgemm_range(A, B, C, bias, apply_relu, M, N, K, m_start, m_end);
            return;
        }
        scratch = owned_scratch;
    }

    const size_t MC = SME2_SGEMM_MC;
    const size_t NC = SME2_SGEMM_NC;
    const size_t KC = SME2_SGEMM_KC;
    float *Ap_all = scratch;
    float *Bp_all = scratch + MC * KC;

    for (size_t k0 = 0u; k0 < K; k0 += KC) {
        size_t kc = (k0 + KC <= K) ? KC : (K - k0);
        int accum = (k0 > 0u) ? 1 : 0;
        int is_last_k = (k0 + kc >= K) ? 1 : 0;

        for (size_t n0 = 0u; n0 < N; n0 += NC) {
            size_t nc = (n0 + NC <= N) ? NC : (N - n0);
            size_t n_tiles = (nc + 31u) / 32u;
            for (size_t nt = 0u; nt < n_tiles; ++nt) {
                pack_b_32_neon(B, N, Bp_all + nt * (32u * kc), k0, kc, n0 + nt * 32u, N);
            }

            for (size_t m0 = m_start; m0 < m_end; m0 += MC) {
                size_t mc = (m0 + MC <= m_end) ? MC : (m_end - m0);
                size_t m_tiles = (mc + 31u) / 32u;
                for (size_t mt = 0u; mt < m_tiles; ++mt) {
                    size_t mr = m0 + mt * 32u;
                    size_t m_rem = (mt * 32u + 32u <= mc) ? 32u : (mc - mt * 32u);
                    pack_a_32_neon(A, K, Ap_all + mt * (32u * kc), mr, m_end, k0, kc);
                    sme2_strip_f32(
                        Ap_all + mt * (32u * kc),
                        Bp_all,
                        C + mr * N,
                        N,
                        m_rem,
                        n0,
                        nc,
                        kc,
                        accum,
                        is_last_k ? bias : NULL,
                        is_last_k ? apply_relu : 0
                    );
                }
            }
        }
    }

    free(owned_scratch);
}

typedef struct {
    const float *A;
    const float *B;
    float *C;
    const float *bias;
    int apply_relu;
    size_t M;
    size_t N;
    size_t K;
    size_t k0;
    size_t kc;
    size_t m_blocks;
    size_t n_blocks;
    int accum;
    float *Ap;
    float *Bp;
} sme2_bulk_f32_ctx_t;

static void sme2_bulk_pack_f32_worker(void *raw, size_t idx) {
    sme2_bulk_f32_ctx_t *ctx = (sme2_bulk_f32_ctx_t *)raw;
    if (idx < ctx->m_blocks) {
        size_t mr = idx * 32u;
        pack_a_32_neon(
            ctx->A, ctx->K,
            ctx->Ap + idx * (32u * ctx->kc),
            mr, ctx->M, ctx->k0, ctx->kc
        );
    } else {
        size_t nb = idx - ctx->m_blocks;
        pack_b_32_neon(
            ctx->B, ctx->N,
            ctx->Bp + nb * (32u * ctx->kc),
            ctx->k0, ctx->kc, nb * 32u, ctx->N
        );
    }
}

static void sme2_bulk_compute_f32_worker(void *raw, size_t mb) {
    sme2_bulk_f32_ctx_t *ctx = (sme2_bulk_f32_ctx_t *)raw;
    size_t mr = mb * 32u;
    size_t m_rem = (mr + 32u <= ctx->M) ? 32u : (ctx->M - mr);
    sme2_strip_f32(
        ctx->Ap + mb * (32u * ctx->kc),
        ctx->Bp,
        ctx->C + mr * ctx->N,
        ctx->N,
        m_rem,
        0u,
        ctx->N,
        ctx->kc,
        ctx->accum,
        ctx->bias,
        ctx->apply_relu
    );
}

/* Bulk NEON-Pack + Hoisted smstart 1D GCD SME2 SGEMM (+ optional fused Bias+ReLU) */
void phase_sme2_sgemm_bias_relu(
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K
) {
    if (M == 0u || N == 0u) return;
    if (K == 0u) {
        apply_zero_k_epilogue_f32(C, bias, apply_relu, N, 0u, M);
        return;
    }

    const uint64_t vl = phase_sme2_vl_f32();
    if (vl != 16u || !is_valid_sme2_vl_f32(vl)) {
        portable_sgemm_range(A, B, C, bias, apply_relu, M, N, K, 0u, M);
        return;
    }

    const size_t m_blocks = (M + 31u) / 32u;
    const size_t n_blocks = (N + 31u) / 32u;

    /* Small workloads avoid GCD dispatch overhead */
    if ((M * N * K) < 32768u || (m_blocks == 1u && n_blocks <= 2u)) {
        phase_sme2_sgemm_range(A, B, C, bias, apply_relu, M, N, K, 0u, M, NULL);
        return;
    }

    /* Full-K bulk pack for K <= 1024 (single smstart/smstop sweep, 0 C-reloads); K-blocked above 1024 */
    const size_t KC = (K <= 1024u) ? K : 512u;
    size_t ap_floats = ((m_blocks * 32u * KC) + 31u) & ~(size_t)31u;
    size_t bp_floats = ((n_blocks * 32u * KC) + 31u) & ~(size_t)31u;
    float *packed = (float *)sme2_alloc_128((ap_floats + bp_floats) * sizeof(float));
    if (packed == NULL) {
        portable_sgemm_range(A, B, C, bias, apply_relu, M, N, K, 0u, M);
        return;
    }

    float *Ap = packed;
    float *Bp = packed + ap_floats;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (size_t k0 = 0u; k0 < K; k0 += KC) {
        size_t kc = (k0 + KC <= K) ? KC : (K - k0);
        int accum = (k0 > 0u) ? 1 : 0;
        int is_last_k = (k0 + kc >= K) ? 1 : 0;

        sme2_bulk_f32_ctx_t ctx;
        ctx.A = A;
        ctx.B = B;
        ctx.C = C;
        ctx.bias = is_last_k ? bias : NULL;
        ctx.apply_relu = is_last_k ? apply_relu : 0;
        ctx.M = M;
        ctx.N = N;
        ctx.K = K;
        ctx.k0 = k0;
        ctx.kc = kc;
        ctx.m_blocks = m_blocks;
        ctx.n_blocks = n_blocks;
        ctx.accum = accum;
        ctx.Ap = Ap;
        ctx.Bp = Bp;

        dispatch_apply_f(m_blocks + n_blocks, q, &ctx, sme2_bulk_pack_f32_worker);
        dispatch_apply_f(m_blocks, q, &ctx, sme2_bulk_compute_f32_worker);
    }

    free(packed);
}

void phase_sme2_sgemm(
    const float *A,
    const float *B,
    float *C,
    size_t M,
    size_t N,
    size_t K
) {
    phase_sme2_sgemm_bias_relu(A, B, C, NULL, 0, M, N, K);
}

/* =========================================================================
 * FP64 SME2 DGEMM (16x16 4-tile ZA.d, NEON 2x2 Pack + Hoisted 1D GCD)
 * ========================================================================= */

static void portable_dgemm_range(
    const double * restrict A,
    const double * restrict B,
    double * restrict C,
    size_t M, size_t N, size_t K,
    size_t m_start, size_t m_end
) {
    if (M == 0u || N == 0u) return;
    if (m_end > M) m_end = M;
    if (m_start >= m_end) return;
    memset(C + m_start * N, 0, (m_end - m_start) * N * sizeof(double));
    if (K == 0u) return;

    const size_t TILE = 64u;
    for (size_t i0 = m_start; i0 < m_end; i0 += TILE) {
        size_t i_max = (i0 + TILE <= m_end) ? (i0 + TILE) : m_end;
        for (size_t k0 = 0u; k0 < K; k0 += TILE) {
            size_t k_max = (k0 + TILE <= K) ? (k0 + TILE) : K;
            for (size_t j0 = 0u; j0 < N; j0 += TILE) {
                size_t j_max = (j0 + TILE <= N) ? (j0 + TILE) : N;
                for (size_t i = i0; i < i_max; ++i) {
                    double * restrict crow = C + i * N;
                    for (size_t k = k0; k < k_max; ++k) {
                        double aik = A[i * K + k];
                        float64x2_t va = vdupq_n_f64(aik);
                        const double * restrict brow = B + k * N;
                        size_t j = j0;
                        for (; j + 2u <= j_max; j += 2u) {
                            float64x2_t vc = vld1q_f64(crow + j);
                            float64x2_t vb = vld1q_f64(brow + j);
                            vst1q_f64(crow + j, vfmaq_f64(vc, va, vb));
                        }
                        for (; j < j_max; ++j) {
                            crow[j] += aik * brow[j];
                        }
                    }
                }
            }
        }
    }
}

/* NEON 2x2 transpose packer for A[m0..m0+16, k0..k0+kc] -> packed[k * 16 + r] */
static inline void pack_a_16_neon(
    const double * restrict A, size_t lda,
    double * restrict Ap,
    size_t m0, size_t M_limit,
    size_t k0, size_t kc
) {
    if (m0 + 16u <= M_limit) {
        size_t k = 0u;
        for (; k + 2u <= kc; k += 2u) {
            size_t gk = k0 + k;
            double *dst = Ap + k * 16u;
            for (size_t r = 0u; r < 16u; r += 2u) {
                float64x2_t r0 = vld1q_f64(A + (m0 + r + 0u) * lda + gk);
                float64x2_t r1 = vld1q_f64(A + (m0 + r + 1u) * lda + gk);
                vst1q_f64(dst + 0u * 16u + r, vtrn1q_f64(r0, r1));
                vst1q_f64(dst + 1u * 16u + r, vtrn2q_f64(r0, r1));
            }
        }
        for (; k < kc; ++k) {
            size_t gk = k0 + k;
            double *dst = Ap + k * 16u;
            for (size_t r = 0u; r < 16u; ++r) {
                dst[r] = A[(m0 + r) * lda + gk];
            }
        }
    } else {
        for (size_t k = 0u; k < kc; ++k) {
            size_t gk = k0 + k;
            double *dst = Ap + k * 16u;
            for (size_t r = 0u; r < 16u; ++r) {
                size_t gr = m0 + r;
                dst[r] = (gr < M_limit) ? A[gr * lda + gk] : 0.0;
            }
        }
    }
}

/* NEON vector packer for B[k0..k0+kc, n0..n0+16] -> packed[k * 16 + c] */
static inline void pack_b_16_neon(
    const double * restrict B, size_t ldb,
    double * restrict Bp,
    size_t k0, size_t kc,
    size_t n0, size_t N
) {
    if (n0 + 16u <= N) {
        for (size_t k = 0u; k < kc; ++k) {
            const double *src = B + (k0 + k) * ldb + n0;
            double *dst = Bp + k * 16u;
            vst1q_f64(dst + 0u,  vld1q_f64(src + 0u));
            vst1q_f64(dst + 2u,  vld1q_f64(src + 2u));
            vst1q_f64(dst + 4u,  vld1q_f64(src + 4u));
            vst1q_f64(dst + 6u,  vld1q_f64(src + 6u));
            vst1q_f64(dst + 8u,  vld1q_f64(src + 8u));
            vst1q_f64(dst + 10u, vld1q_f64(src + 10u));
            vst1q_f64(dst + 12u, vld1q_f64(src + 12u));
            vst1q_f64(dst + 14u, vld1q_f64(src + 14u));
        }
    } else {
        size_t rem = (n0 < N) ? (N - n0) : 0u;
        for (size_t k = 0u; k < kc; ++k) {
            const double *src = B + (k0 + k) * ldb + n0;
            double *dst = Bp + k * 16u;
            for (size_t c = 0u; c < rem; ++c) dst[c] = src[c];
            for (size_t c = rem; c < 16u; ++c) dst[c] = 0.0;
        }
    }
}

__arm_locally_streaming
__arm_new("za")
static void sme2_strip_f64(
    const double * restrict Ap_mb,
    const double * restrict Bp_all,
    double * restrict C_row,
    size_t ldc,
    size_t m_rem,
    size_t n0,
    size_t nc,
    size_t kc,
    int accumulate
) {
    svbool_t pg = svptrue_b64();
    size_t n_tiles = (nc + 15u) / 16u;

    for (size_t nt = 0u; nt < n_tiles; ++nt) {
        size_t nc_col = n0 + nt * 16u;
        size_t n_rem = (nt * 16u + 16u <= nc) ? 16u : (nc - nt * 16u);
        const double *ap = Ap_mb;
        const double *bp = Bp_all + nt * (16u * kc);
        double *Ctile = C_row + nc_col;

        svbool_t pn0 = svwhilelt_b64_u64(0u, n_rem);
        svbool_t pn1 = svwhilelt_b64_u64(8u, n_rem);

        if (accumulate) {
            for (uint32_t r = 0u; r < 8u && r < m_rem; ++r) {
                svld1_hor_za64(0, r, pn0, Ctile + r * ldc);
                if (n_rem > 8u) svld1_hor_za64(1, r, pn1, Ctile + r * ldc + 8u);
            }
            for (uint32_t r = 0u; r < 8u && (r + 8u) < m_rem; ++r) {
                svld1_hor_za64(2, r, pn0, Ctile + (r + 8u) * ldc);
                if (n_rem > 8u) svld1_hor_za64(3, r, pn1, Ctile + (r + 8u) * ldc + 8u);
            }
        } else {
            svzero_za();
        }

        size_t k = 0u;
        for (; k + 4u <= kc; k += 4u) {
            svfloat64_t a0 = svld1_f64(pg, ap);
            svfloat64_t a1 = svld1_f64(pg, ap + 8u);
            svfloat64_t b0 = svld1_f64(pg, bp);
            svfloat64_t b1 = svld1_f64(pg, bp + 8u);
            svmopa_za64_f64_m(0, pg, pg, a0, b0);
            svmopa_za64_f64_m(1, pg, pg, a0, b1);
            svmopa_za64_f64_m(2, pg, pg, a1, b0);
            svmopa_za64_f64_m(3, pg, pg, a1, b1);

            a0 = svld1_f64(pg, ap + 16u);
            a1 = svld1_f64(pg, ap + 24u);
            b0 = svld1_f64(pg, bp + 16u);
            b1 = svld1_f64(pg, bp + 24u);
            svmopa_za64_f64_m(0, pg, pg, a0, b0);
            svmopa_za64_f64_m(1, pg, pg, a0, b1);
            svmopa_za64_f64_m(2, pg, pg, a1, b0);
            svmopa_za64_f64_m(3, pg, pg, a1, b1);

            a0 = svld1_f64(pg, ap + 32u);
            a1 = svld1_f64(pg, ap + 40u);
            b0 = svld1_f64(pg, bp + 32u);
            b1 = svld1_f64(pg, bp + 40u);
            svmopa_za64_f64_m(0, pg, pg, a0, b0);
            svmopa_za64_f64_m(1, pg, pg, a0, b1);
            svmopa_za64_f64_m(2, pg, pg, a1, b0);
            svmopa_za64_f64_m(3, pg, pg, a1, b1);

            a0 = svld1_f64(pg, ap + 48u);
            a1 = svld1_f64(pg, ap + 56u);
            b0 = svld1_f64(pg, bp + 48u);
            b1 = svld1_f64(pg, bp + 56u);
            svmopa_za64_f64_m(0, pg, pg, a0, b0);
            svmopa_za64_f64_m(1, pg, pg, a0, b1);
            svmopa_za64_f64_m(2, pg, pg, a1, b0);
            svmopa_za64_f64_m(3, pg, pg, a1, b1);

            ap += 64u;
            bp += 64u;
        }
        for (; k < kc; ++k) {
            svfloat64_t a0 = svld1_f64(pg, ap);
            svfloat64_t a1 = svld1_f64(pg, ap + 8u);
            svfloat64_t b0 = svld1_f64(pg, bp);
            svfloat64_t b1 = svld1_f64(pg, bp + 8u);
            svmopa_za64_f64_m(0, pg, pg, a0, b0);
            svmopa_za64_f64_m(1, pg, pg, a0, b1);
            svmopa_za64_f64_m(2, pg, pg, a1, b0);
            svmopa_za64_f64_m(3, pg, pg, a1, b1);
            ap += 16u;
            bp += 16u;
        }

        if (m_rem == 16u && n_rem == 16u) {
            for (uint32_t r = 0u; r < 8u; ++r) {
                svst1_hor_za64(0, r, pg, Ctile + r * ldc);
                svst1_hor_za64(1, r, pg, Ctile + r * ldc + 8u);
                svst1_hor_za64(2, r, pg, Ctile + (r + 8u) * ldc);
                svst1_hor_za64(3, r, pg, Ctile + (r + 8u) * ldc + 8u);
            }
        } else {
            for (uint32_t r = 0u; r < 8u && r < m_rem; ++r) {
                svst1_hor_za64(0, r, pn0, Ctile + r * ldc);
                if (n_rem > 8u) svst1_hor_za64(1, r, pn1, Ctile + r * ldc + 8u);
            }
            for (uint32_t r = 0u; r < 8u && (r + 8u) < m_rem; ++r) {
                svst1_hor_za64(2, r, pn0, Ctile + (r + 8u) * ldc);
                if (n_rem > 8u) svst1_hor_za64(3, r, pn1, Ctile + (r + 8u) * ldc + 8u);
            }
        }
    }
}

void phase_sme2_dgemm_range(
    const double *A,
    const double *B,
    double *C,
    size_t M,
    size_t N,
    size_t K,
    size_t m_start,
    size_t m_end,
    double *scratch
) {
    if (M == 0u || N == 0u) return;
    if (m_end > M) m_end = M;
    if (m_start >= m_end) return;
    if (K == 0u) {
        memset(C + m_start * N, 0, (m_end - m_start) * N * sizeof(double));
        return;
    }

    const uint64_t vl = phase_sme2_vl_f64();
    if (vl != 8u) {
        portable_dgemm_range(A, B, C, M, N, K, m_start, m_end);
        return;
    }

    double *owned_scratch = NULL;
    if (scratch == NULL) {
        owned_scratch = (double *)sme2_alloc_128(phase_sme2_dgemm_scratch_doubles() * sizeof(double));
        if (owned_scratch == NULL) {
            portable_dgemm_range(A, B, C, M, N, K, m_start, m_end);
            return;
        }
        scratch = owned_scratch;
    }

    const size_t MC = SME2_DGEMM_MC;
    const size_t NC = SME2_DGEMM_NC;
    const size_t KC = SME2_DGEMM_KC;
    double *Ap_all = scratch;
    double *Bp_all = scratch + MC * KC;

    for (size_t k0 = 0u; k0 < K; k0 += KC) {
        size_t kc = (k0 + KC <= K) ? KC : (K - k0);
        int accum = (k0 > 0u) ? 1 : 0;

        for (size_t n0 = 0u; n0 < N; n0 += NC) {
            size_t nc = (n0 + NC <= N) ? NC : (N - n0);
            size_t n_tiles = (nc + 15u) / 16u;
            for (size_t nt = 0u; nt < n_tiles; ++nt) {
                pack_b_16_neon(B, N, Bp_all + nt * (16u * kc), k0, kc, n0 + nt * 16u, N);
            }

            for (size_t m0 = m_start; m0 < m_end; m0 += MC) {
                size_t mc = (m0 + MC <= m_end) ? MC : (m_end - m0);
                size_t m_tiles = (mc + 15u) / 16u;
                for (size_t mt = 0u; mt < m_tiles; ++mt) {
                    size_t mr = m0 + mt * 16u;
                    size_t m_rem = (mt * 16u + 16u <= mc) ? 16u : (mc - mt * 16u);
                    pack_a_16_neon(A, K, Ap_all + mt * (16u * kc), mr, m_end, k0, kc);
                    sme2_strip_f64(
                        Ap_all + mt * (16u * kc),
                        Bp_all,
                        C + mr * N,
                        N,
                        m_rem,
                        n0,
                        nc,
                        kc,
                        accum
                    );
                }
            }
        }
    }

    free(owned_scratch);
}

typedef struct {
    const double *A;
    const double *B;
    double *C;
    size_t M;
    size_t N;
    size_t K;
    size_t k0;
    size_t kc;
    size_t m_blocks;
    size_t n_blocks;
    int accum;
    double *Ap;
    double *Bp;
} sme2_bulk_f64_ctx_t;

static void sme2_bulk_pack_f64_worker(void *raw, size_t idx) {
    sme2_bulk_f64_ctx_t *ctx = (sme2_bulk_f64_ctx_t *)raw;
    if (idx < ctx->m_blocks) {
        size_t mr = idx * 16u;
        pack_a_16_neon(
            ctx->A, ctx->K,
            ctx->Ap + idx * (16u * ctx->kc),
            mr, ctx->M, ctx->k0, ctx->kc
        );
    } else {
        size_t nb = idx - ctx->m_blocks;
        pack_b_16_neon(
            ctx->B, ctx->N,
            ctx->Bp + nb * (16u * ctx->kc),
            ctx->k0, ctx->kc, nb * 16u, ctx->N
        );
    }
}

static void sme2_bulk_compute_f64_worker(void *raw, size_t mb) {
    sme2_bulk_f64_ctx_t *ctx = (sme2_bulk_f64_ctx_t *)raw;
    size_t mr = mb * 16u;
    size_t m_rem = (mr + 16u <= ctx->M) ? 16u : (ctx->M - mr);
    sme2_strip_f64(
        ctx->Ap + mb * (16u * ctx->kc),
        ctx->Bp,
        ctx->C + mr * ctx->N,
        ctx->N,
        m_rem,
        0u,
        ctx->N,
        ctx->kc,
        ctx->accum
    );
}

void phase_sme2_dgemm(
    const double *A,
    const double *B,
    double *C,
    size_t M,
    size_t N,
    size_t K
) {
    if (M == 0u || N == 0u) return;
    if (K == 0u) {
        memset(C, 0, M * N * sizeof(double));
        return;
    }

    const uint64_t vl = phase_sme2_vl_f64();
    if (vl != 8u) {
        portable_dgemm_range(A, B, C, M, N, K, 0u, M);
        return;
    }

    const size_t m_blocks = (M + 15u) / 16u;
    const size_t n_blocks = (N + 15u) / 16u;

    if ((M * N * K) < 16384u || (m_blocks == 1u && n_blocks <= 2u)) {
        phase_sme2_dgemm_range(A, B, C, M, N, K, 0u, M, NULL);
        return;
    }

    const size_t KC = (K <= 512u) ? K : 512u;
    size_t ap_doubles = ((m_blocks * 16u * KC) + 15u) & ~(size_t)15u;
    size_t bp_doubles = ((n_blocks * 16u * KC) + 15u) & ~(size_t)15u;
    double *packed = (double *)sme2_alloc_128((ap_doubles + bp_doubles) * sizeof(double));
    if (packed == NULL) {
        portable_dgemm_range(A, B, C, M, N, K, 0u, M);
        return;
    }

    double *Ap = packed;
    double *Bp = packed + ap_doubles;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (size_t k0 = 0u; k0 < K; k0 += KC) {
        size_t kc = (k0 + KC <= K) ? KC : (K - k0);
        int accum = (k0 > 0u) ? 1 : 0;

        sme2_bulk_f64_ctx_t ctx;
        ctx.A = A;
        ctx.B = B;
        ctx.C = C;
        ctx.M = M;
        ctx.N = N;
        ctx.K = K;
        ctx.k0 = k0;
        ctx.kc = kc;
        ctx.m_blocks = m_blocks;
        ctx.n_blocks = n_blocks;
        ctx.accum = accum;
        ctx.Ap = Ap;
        ctx.Bp = Bp;

        dispatch_apply_f(m_blocks + n_blocks, q, &ctx, sme2_bulk_pack_f64_worker);
        dispatch_apply_f(m_blocks, q, &ctx, sme2_bulk_compute_f64_worker);
    }

    free(packed);
}

#endif
