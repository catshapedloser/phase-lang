#include "phase_rt.h"
#include "phase_metal_bridge.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void assert_aligned(const void *p, size_t align) {
    assert(p != NULL);
    assert((((uintptr_t)p) & (align - 1u)) == 0u);
}

static float deterministic_f32(size_t i, uint64_t seed) {
    uint64_t x = seed ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
    uint64_t r = phase_splitmix64(&x);
    double u = (double)(r >> 11) * 0x1.0p-53;
    return (float)(u * 2.0 - 1.0);
}

static double deterministic_f64(size_t i, uint64_t seed) {
    uint64_t x = seed ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
    uint64_t r = phase_splitmix64(&x);
    double u = (double)(r >> 11) * 0x1.0p-53;
    return u * 2.0 - 1.0;
}

static void naive_sgemm_bias_relu(
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K
) {
    for (size_t i = 0u; i < M; ++i) {
        for (size_t j = 0u; j < N; ++j) {
            double acc = 0.0;
            for (size_t k = 0u; k < K; ++k) {
                acc += (double)A[i * K + k] * (double)B[k * N + j];
            }
            float v = (float)acc;
            if (bias != NULL) {
                v += bias[j];
            }
            if (apply_relu && v < 0.0f) {
                v = 0.0f;
            }
            C[i * N + j] = v;
        }
    }
}

static void naive_dgemm(
    const double *A,
    const double *B,
    double *C,
    size_t M,
    size_t N,
    size_t K
) {
    for (size_t i = 0u; i < M; ++i) {
        for (size_t j = 0u; j < N; ++j) {
            double acc = 0.0;
            for (size_t k = 0u; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

/* -------------------------------------------------------------------------
 * 1. GCD Parallel Workpool & 128B-Aligned Reduction Tests
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t *out;
} par_for_ctx_t;

static void par_for_worker(void *raw, size_t idx) {
    par_for_ctx_t *c = (par_for_ctx_t *)raw;
    c->out[idx] = (uint32_t)(idx * 3u + 7u);
}

typedef struct {
    uint64_t *hits;
    size_t *chunk_ids;
} par_ranges_ctx_t;

static void par_ranges_worker(void *raw, size_t chunk_id, size_t start, size_t end) {
    par_ranges_ctx_t *c = (par_ranges_ctx_t *)raw;
    for (size_t i = start; i < end; ++i) {
        c->hits[i] += 1u;
        c->chunk_ids[i] = chunk_id;
    }
}

static double reduce_chunk_sq_f64(void *raw, size_t start, size_t end) {
    const double *arr = (const double *)raw;
    double s = 0.0;
    for (size_t i = start; i < end; ++i) {
        s += arr[i] * arr[i];
    }
    return s;
}

static double combine_add_f64(double a, double b) {
    return a + b;
}

static float reduce_chunk_max_f32(void *raw, size_t start, size_t end) {
    const float *arr = (const float *)raw;
    float m = arr[start];
    for (size_t i = start + 1u; i < end; ++i) {
        if (arr[i] > m) m = arr[i];
    }
    return m;
}

static float combine_max_f32(float a, float b) {
    return a > b ? a : b;
}

static int64_t reduce_chunk_sum_i64(void *raw, size_t start, size_t end) {
    const int64_t *arr = (const int64_t *)raw;
    uint64_t s = 0u;
    for (size_t i = start; i < end; ++i) {
        s += (uint64_t)arr[i];
    }
    return (int64_t)s;
}

static int64_t combine_add_i64(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)a + (uint64_t)b);
}

typedef struct {
    uint64_t *shared_state;
    uint64_t *tls_out;
    double *pure_out;
} par_prng_ctx_t;

static void par_prng_worker(void *raw, size_t idx) {
    par_prng_ctx_t *c = (par_prng_ctx_t *)raw;
    (void)phase_splitmix64(c->shared_state);
    phase_prng_tls_seed(0x1234ULL + (uint64_t)idx);
    c->tls_out[idx] = phase_prng_tls_u64();
    c->pure_out[idx] = phase_prng_f64(77ULL, (uint64_t)idx);
}

static void test_gcd_parallel_and_reductions(void) {
    assert(phase_hw_num_cpus() >= 1u);
    assert(phase_hw_cacheline_bytes() == 128u);
    assert(phase_hw_page_bytes() == 16384u);

    /* Aligned alloc edge cases */
    assert(phase_aligned_alloc(3u, 64u) == NULL);
    void *a0 = phase_aligned_alloc(128u, 0u);
    assert_aligned(a0, 128u);
    phase_aligned_free(a0);

    void *a1 = phase_aligned_alloc(128u, 17u);
    assert_aligned(a1, 128u);
    memset(a1, 0xAB, 17u);
    phase_aligned_free(a1);

    void *a2 = phase_aligned_alloc(16384u, 33u);
    assert_aligned(a2, 16384u);
    memset(a2, 0xCD, 33u);
    phase_aligned_free(a2);

    /* phase_par_for */
    enum { PF_N = 10000 };
    uint32_t *pf_out = (uint32_t *)phase_aligned_alloc(128u, PF_N * sizeof(uint32_t));
    assert(pf_out != NULL);
    memset(pf_out, 0, PF_N * sizeof(uint32_t));
    par_for_ctx_t pf_ctx = {pf_out};
    phase_par_for(0u, &pf_ctx, par_for_worker);
    phase_par_for(1u, &pf_ctx, par_for_worker);
    assert(pf_out[0] == 7u);
    phase_par_for(PF_N, &pf_ctx, par_for_worker);
    for (size_t i = 0u; i < PF_N; ++i) {
        assert(pf_out[i] == (uint32_t)(i * 3u + 7u));
    }
    phase_aligned_free(pf_out);

    /* phase_par_for_ranges */
    enum { PR_N = 100003 };
    uint64_t *hits = (uint64_t *)phase_aligned_alloc(128u, PR_N * sizeof(uint64_t));
    size_t *cids = (size_t *)phase_aligned_alloc(128u, PR_N * sizeof(size_t));
    assert(hits != NULL && cids != NULL);
    memset(hits, 0, PR_N * sizeof(uint64_t));
    par_ranges_ctx_t pr_ctx = {hits, cids};
    phase_par_for_ranges(0u, 0u, &pr_ctx, par_ranges_worker);
    phase_par_for_ranges(PR_N, 17u, &pr_ctx, par_ranges_worker);
    for (size_t i = 0u; i < PR_N; ++i) {
        assert(hits[i] == 1u);
        assert(cids[i] < 17u);
        if (i > 0u) {
            assert(cids[i] >= cids[i - 1u]);
        }
    }
    phase_aligned_free(hits);
    phase_aligned_free(cids);

    /* phase_par_sum_* & phase_par_reduce_* */
    assert(phase_par_sum_f64(NULL, 0u) == 0.0);
    assert(phase_par_sum_f32(NULL, 0u) == 0.0f);
    assert(phase_par_sum_i64(NULL, 0u) == 0);
    assert(phase_par_reduce_f64(0u, 0u, 42.0, NULL, reduce_chunk_sq_f64, combine_add_f64) == 42.0);

    enum { RED_N = 65537 };
    double *df = (double *)phase_aligned_alloc(128u, RED_N * sizeof(double));
    float *sf = (float *)phase_aligned_alloc(128u, RED_N * sizeof(float));
    int64_t *ii = (int64_t *)phase_aligned_alloc(128u, RED_N * sizeof(int64_t));
    assert(df && sf && ii);

    double ref_sum_d = 0.0;
    double ref_sq_d = 0.0;
    double ref_sum_f = 0.0;
    float ref_max_f = -1e30f;
    uint64_t ref_sum_i = 0u;

    for (size_t i = 0u; i < RED_N; ++i) {
        df[i] = deterministic_f64(i, 101ULL);
        sf[i] = deterministic_f32(i, 202ULL);
        ii[i] = (int64_t)((i % 2u == 0u) ? (int64_t)(i * 13u + 1u) : -(int64_t)(i * 7u));
        ref_sum_d += df[i];
        ref_sq_d += df[i] * df[i];
        ref_sum_f += (double)sf[i];
        if (sf[i] > ref_max_f) ref_max_f = sf[i];
        ref_sum_i += (uint64_t)ii[i];
    }

    double got_sum_d = phase_par_sum_f64(df, RED_N);
    assert(fabs(got_sum_d - ref_sum_d) < 1e-9);

    /* Test > 64 chunks to cover heap-allocated 128B slot array */
    double got_sq_d = phase_par_reduce_f64(RED_N, 100u, 0.0, df, reduce_chunk_sq_f64, combine_add_f64);
    assert(fabs(got_sq_d - ref_sq_d) < 1e-8);

    float got_sum_f = phase_par_sum_f32(sf, RED_N);
    assert(fabs((double)got_sum_f - ref_sum_f) < 1e-2);

    float got_max_f = phase_par_reduce_f32(RED_N, 0u, -1e30f, sf, reduce_chunk_max_f32, combine_max_f32);
    assert(got_max_f == ref_max_f);

    int64_t got_sum_i = phase_par_sum_i64(ii, RED_N);
    assert(got_sum_i == (int64_t)ref_sum_i);

    int64_t got_red_i = phase_par_reduce_i64(RED_N, 80u, 0, ii, reduce_chunk_sum_i64, combine_add_i64);
    assert(got_red_i == (int64_t)ref_sum_i);

    /* Small N=1 and N=33 */
    assert(fabs(phase_par_sum_f64(df, 1u) - df[0]) < 1e-15);
    double s33 = 0.0;
    for (size_t i = 0u; i < 33u; ++i) s33 += df[i];
    assert(fabs(phase_par_sum_f64(df, 33u) - s33) < 1e-13);

    phase_aligned_free(df);
    phase_aligned_free(sf);
    phase_aligned_free(ii);

    /* Concurrent PRNG stress test (exercises shared splitmix64 + _Thread_local + pure prng_f64 under TSan) */
    {
        enum { RNG_N = 2048 };
        uint64_t shared_rng = 6364136223846793005ULL;
        uint64_t *tls_out = (uint64_t *)phase_aligned_alloc(128u, RNG_N * sizeof(uint64_t));
        double *pure_out = (double *)phase_aligned_alloc(128u, RNG_N * sizeof(double));
        assert(tls_out != NULL && pure_out != NULL);
        par_prng_ctx_t rctx = {&shared_rng, tls_out, pure_out};
        phase_par_for(RNG_N, &rctx, par_prng_worker);
        for (size_t i = 0u; i < RNG_N; ++i) {
            assert(pure_out[i] == phase_prng_f64(77ULL, (uint64_t)i));
            assert(pure_out[i] >= 0.0 && pure_out[i] < 1.0);
        }
        phase_aligned_free(tls_out);
        phase_aligned_free(pure_out);
    }

    printf("  [PASS] GCD parallel workpool & 128B-aligned reductions\n");
}

/* -------------------------------------------------------------------------
 * 2. SME2 FMOPA GEMM + Bias + ReLU + DGEMM Tests
 * ------------------------------------------------------------------------- */

static void check_sme2_sgemm_case(
    size_t M, size_t N, size_t K,
    int use_bias, int apply_relu,
    uint64_t seed
) {
    size_t a_len = M * K > 0u ? M * K : 1u;
    size_t b_len = K * N > 0u ? K * N : 1u;
    size_t c_len = M * N > 0u ? M * N : 1u;
    size_t bias_len = N > 0u ? N : 1u;

    float *A = (float *)phase_aligned_alloc(128u, a_len * sizeof(float));
    float *B = (float *)phase_aligned_alloc(128u, b_len * sizeof(float));
    float *C = (float *)phase_aligned_alloc(128u, c_len * sizeof(float));
    float *C_ref = (float *)phase_aligned_alloc(128u, c_len * sizeof(float));
    float *bias = use_bias ? (float *)phase_aligned_alloc(128u, bias_len * sizeof(float)) : NULL;
    assert(A && B && C && C_ref && (!use_bias || bias));

    for (size_t i = 0u; i < M * K; ++i) A[i] = deterministic_f32(i, seed);
    for (size_t i = 0u; i < K * N; ++i) B[i] = deterministic_f32(i, seed + 1u);
    if (use_bias) {
        for (size_t j = 0u; j < N; ++j) bias[j] = deterministic_f32(j, seed + 2u) * 2.0f;
    }
    memset(C, 0x5A, c_len * sizeof(float));
    memset(C_ref, 0, c_len * sizeof(float));

    naive_sgemm_bias_relu(A, B, C_ref, bias, apply_relu, M, N, K);
    if (!use_bias && !apply_relu) {
        phase_sme2_sgemm(A, B, C, M, N, K);
    } else {
        phase_sme2_sgemm_bias_relu(A, B, C, bias, apply_relu, M, N, K);
    }

    float max_err = 0.0f;
    for (size_t i = 0u; i < M * N; ++i) {
        float err = fabsf(C[i] - C_ref[i]);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-4f);

    phase_aligned_free(A);
    phase_aligned_free(B);
    phase_aligned_free(C);
    phase_aligned_free(C_ref);
    phase_aligned_free(bias);
}

static void check_sme2_dgemm_case(size_t M, size_t N, size_t K, uint64_t seed) {
    size_t a_len = M * K > 0u ? M * K : 1u;
    size_t b_len = K * N > 0u ? K * N : 1u;
    size_t c_len = M * N > 0u ? M * N : 1u;

    double *A = (double *)phase_aligned_alloc(128u, a_len * sizeof(double));
    double *B = (double *)phase_aligned_alloc(128u, b_len * sizeof(double));
    double *C = (double *)phase_aligned_alloc(128u, c_len * sizeof(double));
    double *C_ref = (double *)phase_aligned_alloc(128u, c_len * sizeof(double));
    assert(A && B && C && C_ref);

    for (size_t i = 0u; i < M * K; ++i) A[i] = deterministic_f64(i, seed);
    for (size_t i = 0u; i < K * N; ++i) B[i] = deterministic_f64(i, seed + 1u);
    memset(C, 0, c_len * sizeof(double));
    memset(C_ref, 0, c_len * sizeof(double));

    naive_dgemm(A, B, C_ref, M, N, K);
    phase_sme2_dgemm(A, B, C, M, N, K);

    double max_err = 0.0;
    for (size_t i = 0u; i < M * N; ++i) {
        double err = fabs(C[i] - C_ref[i]);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-11);

    phase_aligned_free(A);
    phase_aligned_free(B);
    phase_aligned_free(C);
    phase_aligned_free(C_ref);
}

static void test_sme2_kernels(void) {
    assert(phase_sme2_available() == 1);
    assert(phase_sme2_vl_f32() == 16u);
    assert(phase_sme2_vl_f64() == 8u);

    /* FP32 edge cases: M=0, N=0, K=0, N=1, N=33 */
    check_sme2_sgemm_case(0u, 16u, 16u, 0, 0, 10ULL);
    check_sme2_sgemm_case(16u, 0u, 16u, 1, 1, 11ULL);
    check_sme2_sgemm_case(7u, 9u, 0u, 0, 0, 12ULL);
    check_sme2_sgemm_case(7u, 9u, 0u, 1, 0, 13ULL);
    check_sme2_sgemm_case(7u, 9u, 0u, 1, 1, 14ULL);
    check_sme2_sgemm_case(1u, 1u, 1u, 1, 1, 15ULL);
    check_sme2_sgemm_case(17u, 1u, 33u, 0, 0, 16ULL);
    check_sme2_sgemm_case(17u, 1u, 33u, 1, 1, 17ULL);
    check_sme2_sgemm_case(33u, 33u, 33u, 0, 0, 18ULL);
    check_sme2_sgemm_case(33u, 33u, 33u, 1, 1, 19ULL);
    /* Multi-K-block (K > 256) + unaligned tail + GCD multi-threaded */
    check_sme2_sgemm_case(65u, 97u, 270u, 1, 1, 20ULL);
    check_sme2_sgemm_case(192u, 160u, 300u, 0, 0, 21ULL);
    check_sme2_sgemm_case(256u, 256u, 256u, 1, 1, 22ULL);

    /* Explicit m_end > M clamp + canary row check with hoisted 128B scratch */
    {
        const size_t M = 35u, N = 33u, K = 40u;
        float *A = (float *)phase_aligned_alloc(128u, M * K * sizeof(float));
        float *B = (float *)phase_aligned_alloc(128u, K * N * sizeof(float));
        float *C = (float *)phase_aligned_alloc(128u, (M + 2u) * N * sizeof(float));
        float *C_ref = (float *)phase_aligned_alloc(128u, M * N * sizeof(float));
        float *bias = (float *)phase_aligned_alloc(128u, N * sizeof(float));
        float *scratch = (float *)phase_aligned_alloc(
            128u, phase_sme2_sgemm_scratch_floats() * sizeof(float)
        );
        assert(A && B && C && C_ref && bias && scratch);

        for (size_t i = 0u; i < M * K; ++i) A[i] = deterministic_f32(i, 30ULL);
        for (size_t i = 0u; i < K * N; ++i) B[i] = deterministic_f32(i, 31ULL);
        for (size_t j = 0u; j < N; ++j) bias[j] = deterministic_f32(j, 32ULL);
        for (size_t i = 0u; i < (M + 2u) * N; ++i) C[i] = -777.0f;

        naive_sgemm_bias_relu(A, B, C_ref, bias, 1, M, N, K);
        phase_sme2_sgemm_range(A, B, C, bias, 1, M, N, K, 0u, M + 100u, scratch);

        for (size_t i = 0u; i < M * N; ++i) {
            assert(fabsf(C[i] - C_ref[i]) < 1e-4f);
        }
        /* Rows M and M+1 must be untouched! */
        for (size_t i = M * N; i < (M + 2u) * N; ++i) {
            assert(C[i] == -777.0f);
        }

        phase_aligned_free(A);
        phase_aligned_free(B);
        phase_aligned_free(C);
        phase_aligned_free(C_ref);
        phase_aligned_free(bias);
        phase_aligned_free(scratch);
    }

    /* FP64 DGEMM edge cases + multi-threaded GCD */
    check_sme2_dgemm_case(0u, 8u, 8u, 40ULL);
    check_sme2_dgemm_case(8u, 0u, 8u, 41ULL);
    check_sme2_dgemm_case(5u, 7u, 0u, 42ULL);
    check_sme2_dgemm_case(17u, 1u, 33u, 43ULL);
    check_sme2_dgemm_case(33u, 33u, 270u, 44ULL);
    check_sme2_dgemm_case(128u, 128u, 128u, 45ULL);

    /* Explicit m_end > M clamp + canary row check for FP64 DGEMM */
    {
        const size_t M = 19u, N = 17u, K = 24u;
        double *A = (double *)phase_aligned_alloc(128u, M * K * sizeof(double));
        double *B = (double *)phase_aligned_alloc(128u, K * N * sizeof(double));
        double *C = (double *)phase_aligned_alloc(128u, (M + 2u) * N * sizeof(double));
        double *C_ref = (double *)phase_aligned_alloc(128u, M * N * sizeof(double));
        double *scratch = (double *)phase_aligned_alloc(
            128u, phase_sme2_dgemm_scratch_doubles() * sizeof(double)
        );
        assert(A && B && C && C_ref && scratch);
        for (size_t i = 0u; i < M * K; ++i) A[i] = deterministic_f64(i, 46ULL);
        for (size_t i = 0u; i < K * N; ++i) B[i] = deterministic_f64(i, 47ULL);
        for (size_t i = 0u; i < (M + 2u) * N; ++i) C[i] = -999.0;

        naive_dgemm(A, B, C_ref, M, N, K);
        phase_sme2_dgemm_range(A, B, C, M, N, K, 0u, M + 50u, scratch);
        for (size_t i = 0u; i < M * N; ++i) {
            assert(fabs(C[i] - C_ref[i]) < 1e-11);
        }
        for (size_t i = M * N; i < (M + 2u) * N; ++i) {
            assert(C[i] == -999.0);
        }

        phase_aligned_free(A);
        phase_aligned_free(B);
        phase_aligned_free(C);
        phase_aligned_free(C_ref);
        phase_aligned_free(scratch);
    }

    printf("  [PASS] SME2 FMOPA SGEMM, Bias+ReLU, and DGEMM (including M=0, K=0, N=1, N=33)\n");
}

/* -------------------------------------------------------------------------
 * 3. Metal 4 Zero-Copy UMA Bridge Tests
 * ------------------------------------------------------------------------- */

typedef struct {
    const char *metallib_path;
} metal_race_ctx_t;

static void metal_race_worker(void *raw, size_t idx) {
    metal_race_ctx_t *mc = (metal_race_ctx_t *)raw;
    if ((idx % 4u) == 0u) {
        (void)phase_metal_init(mc->metallib_path);
    } else if ((idx % 4u) == 3u) {
        phase_metal_shutdown();
    } else {
        float a = 2.0f, b = 3.0f, c = 0.0f;
        int rc = phase_metal_sgemm(NULL, &a, &b, &c, 1u, 1u, 1u);
        if (rc == 0) {
            assert(fabsf(c - 6.0f) < 1e-5f);
        }
        (void)phase_metal_last_zero_copy_count(NULL);
        (void)phase_metal_last_copy_fallback_count(NULL);
    }
}

static void test_metal_bridge(const char *metallib_path) {
    assert(phase_metal_available() == 1);

    /* 3a. Verify embedded MSL source fallback works self-contained */
    {
        phase_metal_ctx_t *emb = phase_metal_create("");
        assert(emb != NULL);
        assert(phase_metal_library_source_kind(emb) == 2);

        const size_t M = 33u, N = 33u, K = 33u;
        float *A = (float *)malloc(M * K * sizeof(float));
        float *B = (float *)malloc(K * N * sizeof(float));
        float *C = (float *)malloc(M * N * sizeof(float));
        float *C_ref = (float *)malloc(M * N * sizeof(float));
        assert(A && B && C && C_ref);
        for (size_t i = 0u; i < M * K; ++i) A[i] = deterministic_f32(i, 50ULL);
        for (size_t i = 0u; i < K * N; ++i) B[i] = deterministic_f32(i, 51ULL);

        naive_sgemm_bias_relu(A, B, C_ref, NULL, 0, M, N, K);
        assert(phase_metal_sgemm(emb, A, B, C, M, N, K) == 0);
        /* Unaligned malloc pointers trigger clean fallback copy */
        assert(phase_metal_last_copy_fallback_count(emb) > 0u);

        float max_err = 0.0f;
        for (size_t i = 0u; i < M * N; ++i) {
            float err = fabsf(C[i] - C_ref[i]);
            if (err > max_err) max_err = err;
        }
        assert(max_err < 1e-4f);

        free(A);
        free(B);
        free(C);
        free(C_ref);
        phase_metal_destroy(emb);
    }

    /* 3b. Verify precompiled .metallib (if supplied) OR default context, + zero-copy 16 KiB UMA */
    phase_metal_ctx_t *ctx = phase_metal_create(metallib_path);
    assert(ctx != NULL);
    if (metallib_path != NULL && metallib_path[0] != '\0') {
        assert(phase_metal_library_source_kind(ctx) == 1);
    }

    /* Zero-copy 16 KiB-aligned page-multiple SGEMM (128x128x128 => 64 KiB each = 4 pages) */
    {
        const size_t M = 128u, N = 128u, K = 128u;
        float *A = (float *)phase_metal_alloc(M * K * sizeof(float));
        float *B = (float *)phase_metal_alloc(K * N * sizeof(float));
        float *C = (float *)phase_metal_alloc(M * N * sizeof(float));
        float *C_ref = (float *)malloc(M * N * sizeof(float));
        assert(A && B && C && C_ref);
        assert_aligned(A, 16384u);
        assert_aligned(B, 16384u);
        assert_aligned(C, 16384u);

        for (size_t i = 0u; i < M * K; ++i) A[i] = deterministic_f32(i, 60ULL);
        for (size_t i = 0u; i < K * N; ++i) B[i] = deterministic_f32(i, 61ULL);

        naive_sgemm_bias_relu(A, B, C_ref, NULL, 0, M, N, K);
        assert(phase_metal_sgemm(ctx, A, B, C, M, N, K) == 0);
        assert(phase_metal_last_zero_copy_count(ctx) == 3u);
        assert(phase_metal_last_copy_fallback_count(ctx) == 0u);

        float max_err = 0.0f;
        for (size_t i = 0u; i < M * N; ++i) {
            float err = fabsf(C[i] - C_ref[i]);
            if (err > max_err) max_err = err;
        }
        assert(max_err < 1e-4f);

        /* Fused Bias + ReLU with zero-copy 128x128x128 (including small 512B bias from phase_metal_alloc!) */
        float *bias = (float *)phase_metal_alloc(N * sizeof(float));
        assert(bias != NULL);
        for (size_t j = 0u; j < N; ++j) bias[j] = deterministic_f32(j, 62ULL);
        naive_sgemm_bias_relu(A, B, C_ref, bias, 1, M, N, K);
        assert(phase_metal_sgemm_bias_relu(ctx, A, B, C, bias, 1, M, N, K) == 0);
        assert(phase_metal_last_zero_copy_count(ctx) == 4u);
        assert(phase_metal_last_copy_fallback_count(ctx) == 0u);

        max_err = 0.0f;
        for (size_t i = 0u; i < M * N; ++i) {
            float err = fabsf(C[i] - C_ref[i]);
            if (err > max_err) max_err = err;
        }
        assert(max_err < 1e-4f);

        /* Edge case: K=0 with bias+relu */
        naive_sgemm_bias_relu(NULL, NULL, C_ref, bias, 1, 64u, 64u, 0u);
        assert(phase_metal_sgemm_bias_relu(ctx, NULL, NULL, C, bias, 1, 64u, 64u, 0u) == 0);
        for (size_t i = 0u; i < 64u * 64u; ++i) {
            assert(fabsf(C[i] - C_ref[i]) < 1e-6f);
        }

        phase_metal_free(bias);
        phase_metal_free(A);
        phase_metal_free(B);
        phase_metal_free(C);
        free(C_ref);
    }

    /* Metal reduce_sum_f32 (0, 1, 33, 131072 zero-copy) */
    {
        float out = -1.0f;
        assert(phase_metal_reduce_sum_f32(ctx, NULL, 0u, &out) == 0);
        assert(out == 0.0f);

        const size_t RN = 131072u; /* 512 KiB -> exact page multiple */
        float *in = (float *)phase_metal_alloc(RN * sizeof(float));
        assert(in != NULL);
        double ref = 0.0;
        for (size_t i = 0u; i < RN; ++i) {
            in[i] = deterministic_f32(i, 70ULL) * 0.01f;
            ref += (double)in[i];
        }
        assert(phase_metal_reduce_sum_f32(ctx, in, RN, &out) == 0);
        assert(phase_metal_last_zero_copy_count(ctx) == 1u);
        assert(phase_metal_last_copy_fallback_count(ctx) == 0u);
        assert(fabs((double)out - ref) < 1e-3);

        /* Non-multiple count=33 on phase_metal_alloc buffer -> still zero-copy! */
        double ref33 = 0.0;
        for (size_t i = 0u; i < 33u; ++i) ref33 += (double)in[i];
        assert(phase_metal_reduce_sum_f32(ctx, in, 33u, &out) == 0);
        assert(phase_metal_last_zero_copy_count(ctx) == 1u);
        assert(phase_metal_last_copy_fallback_count(ctx) == 0u);
        assert(fabs((double)out - ref33) < 1e-5);

        phase_metal_free(in);
    }

    /* Metal ecs_step_f32 (zero-copy 8/8 buffers on 65536 entities = 256 KiB each) */
    {
        const size_t EN = 65536u;
        float *px = (float *)phase_metal_alloc(EN * sizeof(float));
        float *py = (float *)phase_metal_alloc(EN * sizeof(float));
        float *pz = (float *)phase_metal_alloc(EN * sizeof(float));
        float *vx = (float *)phase_metal_alloc(EN * sizeof(float));
        float *vy = (float *)phase_metal_alloc(EN * sizeof(float));
        float *vz = (float *)phase_metal_alloc(EN * sizeof(float));
        float *mass = (float *)phase_metal_alloc(EN * sizeof(float));
        float *energy = (float *)phase_metal_alloc(EN * sizeof(float));
        float *ref_px = (float *)malloc(EN * sizeof(float));
        float *ref_py = (float *)malloc(EN * sizeof(float));
        float *ref_energy = (float *)malloc(EN * sizeof(float));
        assert(px && py && pz && vx && vy && vz && mass && energy && ref_px && ref_py && ref_energy);

        const float dt = 0.016f, damping = 0.99f, gravity = -9.81f;
        for (size_t i = 0u; i < EN; ++i) {
            px[i] = deterministic_f32(i, 80ULL);
            py[i] = deterministic_f32(i, 81ULL);
            pz[i] = deterministic_f32(i, 82ULL);
            vx[i] = deterministic_f32(i, 83ULL);
            vy[i] = deterministic_f32(i, 84ULL);
            vz[i] = deterministic_f32(i, 85ULL);
            mass[i] = 1.0f + fabsf(deterministic_f32(i, 86ULL));
            energy[i] = 0.0f;

            float nvx = vx[i] * damping;
            float nvy = (vy[i] + gravity * dt) * damping;
            float nvz = vz[i] * damping;
            ref_px[i] = px[i] + nvx * dt;
            ref_py[i] = py[i] + nvy * dt;
            ref_energy[i] = 0.5f * mass[i] * (nvx * nvx + nvy * nvy + nvz * nvz);
        }

        assert(phase_metal_ecs_step_f32(ctx, px, py, pz, vx, vy, vz, mass, energy, EN, dt, damping, gravity) == 0);
        assert(phase_metal_last_zero_copy_count(ctx) == 8u);
        assert(phase_metal_last_copy_fallback_count(ctx) == 0u);

        float max_err = 0.0f;
        for (size_t i = 0u; i < EN; ++i) {
            float e0 = fabsf(px[i] - ref_px[i]);
            float e1 = fabsf(py[i] - ref_py[i]);
            float e2 = fabsf(energy[i] - ref_energy[i]);
            if (e0 > max_err) max_err = e0;
            if (e1 > max_err) max_err = e1;
            if (e2 > max_err) max_err = e2;
        }
        assert(max_err < 1e-5f);

        phase_metal_free(px);
        phase_metal_free(py);
        phase_metal_free(pz);
        phase_metal_free(vx);
        phase_metal_free(vy);
        phase_metal_free(vz);
        phase_metal_free(mass);
        phase_metal_free(energy);
        free(ref_px);
        free(ref_py);
        free(ref_energy);
    }

    phase_metal_destroy(ctx);

    /* 3c. Exercise shared default context (ctx == NULL) + edge dims (M=0, 1x1x1, ecs count=0) */
    assert(phase_metal_init(metallib_path) == 0);
    assert(phase_metal_sgemm(NULL, NULL, NULL, NULL, 0u, 8u, 8u) == 0);
    assert(phase_metal_ecs_step_f32(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0u, 0.016f, 0.99f, -9.81f) == 0);
    {
        float a1 = 2.5f, b1 = -4.0f, c1 = 0.0f;
        assert(phase_metal_sgemm(NULL, &a1, &b1, &c1, 1u, 1u, 1u) == 0);
        assert(fabsf(c1 - (-10.0f)) < 1e-5f);
    }
    /* Concurrent Metal init/sgemm/shutdown race test */
    {
        metal_race_ctx_t mr = {metallib_path};
        phase_par_for(16u, &mr, metal_race_worker);
    }
    phase_metal_shutdown();
    printf("  [PASS] Metal 4 zero-copy UMA bridge & compute shaders\n");
}

int main(int argc, char **argv) {
    const char *metallib_path = (argc > 1) ? argv[1] : NULL;
    printf("Running Stage 3 runtime tests...\n");
    test_gcd_parallel_and_reductions();
    test_sme2_kernels();
    test_metal_bridge(metallib_path);
    printf("ALL STAGE 3 RUNTIME TESTS PASSED\n");
    return 0;
}
