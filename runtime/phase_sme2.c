#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if !(defined(__APPLE__) && defined(__aarch64__))
#include "phase_rt.h"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

static inline void portable_cpu_pause(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#else
    (void)0;
#endif
}

/* =========================================================================
 * Persistent Spin-Then-Sleep Linux Pthread Worker Pool
 * ========================================================================= */
typedef void (*gemm_pool_fn_t)(void *ctx, size_t tid, size_t nthreads);

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t *threads;
    size_t nthreads;
    int initialized;
    _Alignas(64) _Atomic int shutdown;
    _Alignas(64) _Atomic int busy;
    _Alignas(64) _Atomic uint64_t job_gen;
    _Alignas(64) _Atomic uint32_t pending;
    _Alignas(64) _Atomic uint32_t sleeping;
    gemm_pool_fn_t fn;
    void *ctx;
    size_t active_threads;
} gemm_pool_t;

static gemm_pool_t g_gemm_pool;
static pthread_once_t g_gemm_pool_once = PTHREAD_ONCE_INIT;

static void *gemm_pool_worker(void *arg) {
    const size_t tid = (size_t)(uintptr_t)arg;
    uint64_t seen_gen = 0u;

    for (;;) {
        uint64_t cur_gen = atomic_load_explicit(&g_gemm_pool.job_gen, memory_order_acquire);
        if (cur_gen == seen_gen) {
            if (atomic_load_explicit(&g_gemm_pool.shutdown, memory_order_acquire)) break;
            for (unsigned spin = 0u; spin < 50000u; ++spin) {
                portable_cpu_pause();
                cur_gen = atomic_load_explicit(&g_gemm_pool.job_gen, memory_order_acquire);
                if (cur_gen != seen_gen) break;
                if (atomic_load_explicit(&g_gemm_pool.shutdown, memory_order_acquire)) break;
            }
            if (cur_gen == seen_gen) {
                pthread_mutex_lock(&g_gemm_pool.mu);
                atomic_fetch_add_explicit(&g_gemm_pool.sleeping, 1u, memory_order_seq_cst);
                for (;;) {
                    cur_gen = atomic_load_explicit(&g_gemm_pool.job_gen, memory_order_seq_cst);
                    if (cur_gen != seen_gen ||
                        atomic_load_explicit(&g_gemm_pool.shutdown, memory_order_acquire)) {
                        break;
                    }
                    pthread_cond_wait(&g_gemm_pool.cv, &g_gemm_pool.mu);
                }
                atomic_fetch_sub_explicit(&g_gemm_pool.sleeping, 1u, memory_order_release);
                int stop = atomic_load_explicit(&g_gemm_pool.shutdown, memory_order_acquire);
                pthread_mutex_unlock(&g_gemm_pool.mu);
                if (stop && cur_gen == seen_gen) break;
            }
        }
        if (cur_gen == seen_gen) {
            if (atomic_load_explicit(&g_gemm_pool.shutdown, memory_order_acquire)) break;
            continue;
        }
        seen_gen = cur_gen;
        const size_t nt = g_gemm_pool.active_threads;
        const gemm_pool_fn_t fn = g_gemm_pool.fn;
        void *ctx = g_gemm_pool.ctx;
        if (tid < nt && fn != NULL) {
            fn(ctx, tid, nt);
        }
        atomic_fetch_sub_explicit(&g_gemm_pool.pending, 1u, memory_order_release);
    }
    return NULL;
}

static void gemm_pool_shutdown(void) {
    if (!g_gemm_pool.initialized || g_gemm_pool.nthreads <= 1u) return;
    atomic_store_explicit(&g_gemm_pool.shutdown, 1, memory_order_seq_cst);
    pthread_mutex_lock(&g_gemm_pool.mu);
    pthread_cond_broadcast(&g_gemm_pool.cv);
    pthread_mutex_unlock(&g_gemm_pool.mu);
    for (size_t t = 0u; t + 1u < g_gemm_pool.nthreads; ++t) {
        pthread_join(g_gemm_pool.threads[t], NULL);
    }
    free(g_gemm_pool.threads);
    g_gemm_pool.threads = NULL;
    g_gemm_pool.initialized = 0;
}

static void gemm_pool_init_once(void) {
    pthread_mutex_init(&g_gemm_pool.mu, NULL);
    pthread_cond_init(&g_gemm_pool.cv, NULL);
    atomic_init(&g_gemm_pool.shutdown, 0);
    atomic_init(&g_gemm_pool.busy, 0);
    atomic_init(&g_gemm_pool.job_gen, 0u);
    atomic_init(&g_gemm_pool.pending, 0u);
    atomic_init(&g_gemm_pool.sleeping, 0u);

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    size_t nt = (ncpu > 1) ? (size_t)ncpu : 1u;
    if (nt > 64u) nt = 64u;
    g_gemm_pool.nthreads = 1u;
    g_gemm_pool.threads = NULL;

    if (nt > 1u) {
        g_gemm_pool.threads = (pthread_t *)calloc(nt - 1u, sizeof(pthread_t));
        if (g_gemm_pool.threads != NULL) {
            size_t created = 0u;
            for (size_t t = 1u; t < nt; ++t) {
                if (pthread_create(&g_gemm_pool.threads[created], NULL,
                                   gemm_pool_worker, (void *)(uintptr_t)t) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            g_gemm_pool.nthreads = created + 1u;
            if (created == 0u) {
                free(g_gemm_pool.threads);
                g_gemm_pool.threads = NULL;
            }
        }
    }
    g_gemm_pool.initialized = 1;
    atexit(gemm_pool_shutdown);
}

static inline size_t gemm_pool_num_threads(void) {
    pthread_once(&g_gemm_pool_once, gemm_pool_init_once);
    return g_gemm_pool.nthreads;
}

static void gemm_pool_run(size_t requested_threads, void *ctx, gemm_pool_fn_t fn) {
    pthread_once(&g_gemm_pool_once, gemm_pool_init_once);
    size_t max_nt = g_gemm_pool.nthreads;
    size_t nt = (requested_threads < max_nt) ? requested_threads : max_nt;
    if (nt <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    /* Non-blocking acquire: if pool is busy (nested/concurrent call), run inline */
    if (atomic_exchange_explicit(&g_gemm_pool.busy, 1, memory_order_acquire) != 0) {
        fn(ctx, 0u, 1u);
        return;
    }

    g_gemm_pool.fn = fn;
    g_gemm_pool.ctx = ctx;
    g_gemm_pool.active_threads = nt;
    atomic_store_explicit(&g_gemm_pool.pending, (uint32_t)(max_nt - 1u), memory_order_relaxed);
    atomic_fetch_add_explicit(&g_gemm_pool.job_gen, 1u, memory_order_seq_cst);

    if (atomic_load_explicit(&g_gemm_pool.sleeping, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&g_gemm_pool.mu);
        pthread_cond_broadcast(&g_gemm_pool.cv);
        pthread_mutex_unlock(&g_gemm_pool.mu);
    }

    fn(ctx, 0u, nt);

    unsigned wait_spins = 0u;
    while (atomic_load_explicit(&g_gemm_pool.pending, memory_order_acquire) != 0u) {
        if (wait_spins < 4096u) {
            portable_cpu_pause();
            ++wait_spins;
        } else {
            sched_yield();
        }
    }
    atomic_store_explicit(&g_gemm_pool.busy, 0, memory_order_release);
}

/* =========================================================================
 * Architecture-Specific Blocking Parameters & TLS Packing Buffers
 * ========================================================================= */
#if defined(__GNUC__) || defined(__clang__)
#define PORTABLE_NOINLINE __attribute__((noinline))
#else
#define PORTABLE_NOINLINE
#endif

#if defined(__AVX512F__)
#define PORTABLE_SGEMM_MR 8u
#define PORTABLE_SGEMM_NR 32u
#define PORTABLE_SGEMM_MC 128u
#define PORTABLE_SGEMM_NC 512u
#define PORTABLE_SGEMM_KC 512u

#define PORTABLE_DGEMM_MR 8u
#define PORTABLE_DGEMM_NR 16u
#define PORTABLE_DGEMM_MC 64u
#define PORTABLE_DGEMM_NC 256u
#define PORTABLE_DGEMM_KC 512u

#elif defined(__AVX2__)
#define PORTABLE_SGEMM_MR 6u
#define PORTABLE_SGEMM_NR 16u
#define PORTABLE_SGEMM_MC 72u
#define PORTABLE_SGEMM_NC 256u
#define PORTABLE_SGEMM_KC 256u

#define PORTABLE_DGEMM_MR 6u
#define PORTABLE_DGEMM_NR 8u
#define PORTABLE_DGEMM_MC 72u
#define PORTABLE_DGEMM_NC 256u
#define PORTABLE_DGEMM_KC 256u

#else
#define PORTABLE_SGEMM_MR 4u
#define PORTABLE_SGEMM_NR 8u
#define PORTABLE_SGEMM_MC 64u
#define PORTABLE_SGEMM_NC 128u
#define PORTABLE_SGEMM_KC 128u

#define PORTABLE_DGEMM_MR 4u
#define PORTABLE_DGEMM_NR 8u
#define PORTABLE_DGEMM_MC 64u
#define PORTABLE_DGEMM_NC 128u
#define PORTABLE_DGEMM_KC 128u
#endif

/* Per-thread 64-byte aligned packing buffers (shared between SGEMM and DGEMM) */
enum {
    PORTABLE_AP_MAX_BYTES = (PORTABLE_DGEMM_MC * PORTABLE_DGEMM_KC * sizeof(double) >
                             PORTABLE_SGEMM_MC * PORTABLE_SGEMM_KC * sizeof(float))
                                ? (PORTABLE_DGEMM_MC * PORTABLE_DGEMM_KC * sizeof(double))
                                : (PORTABLE_SGEMM_MC * PORTABLE_SGEMM_KC * sizeof(float)),
    PORTABLE_BP_MAX_BYTES = (PORTABLE_DGEMM_NC * PORTABLE_DGEMM_KC * sizeof(double) >
                             PORTABLE_SGEMM_NC * PORTABLE_SGEMM_KC * sizeof(float))
                                ? (PORTABLE_DGEMM_NC * PORTABLE_DGEMM_KC * sizeof(double))
                                : (PORTABLE_SGEMM_NC * PORTABLE_SGEMM_KC * sizeof(float))
};

static _Thread_local _Alignas(64) uint8_t g_tls_ap_buf[PORTABLE_AP_MAX_BYTES];
static _Thread_local _Alignas(64) uint8_t g_tls_bp_buf[PORTABLE_BP_MAX_BYTES];

int phase_sme2_available(void) { return 0; }
uint64_t phase_sme2_vl_f32(void) { return 0u; }
uint64_t phase_sme2_vl_f64(void) { return 0u; }
size_t phase_sme2_sgemm_scratch_floats(void) { return 0u; }
size_t phase_sme2_dgemm_scratch_doubles(void) { return 0u; }

/* =========================================================================
 * SGEMM Packing & Micro-Kernels
 * ========================================================================= */
static inline void portable_pack_a_f32(
    const float * restrict A,
    size_t lda,
    float * restrict Ap,
    size_t mc,
    size_t kc
) {
    size_t ir = 0u;
    for (; ir + PORTABLE_SGEMM_MR <= mc; ir += PORTABLE_SGEMM_MR) {
        const float *a0 = A + (ir + 0u) * lda;
        const float *a1 = A + (ir + 1u) * lda;
        const float *a2 = A + (ir + 2u) * lda;
        const float *a3 = A + (ir + 3u) * lda;
#if PORTABLE_SGEMM_MR >= 6u
        const float *a4 = A + (ir + 4u) * lda;
        const float *a5 = A + (ir + 5u) * lda;
#endif
#if PORTABLE_SGEMM_MR >= 8u
        const float *a6 = A + (ir + 6u) * lda;
        const float *a7 = A + (ir + 7u) * lda;
#endif
        float * restrict dst = Ap + ir * kc;
        size_t k = 0u;
        for (; k + 4u <= kc; k += 4u) {
            for (size_t u = 0u; u < 4u; ++u) {
                dst[0] = a0[k + u];
                dst[1] = a1[k + u];
                dst[2] = a2[k + u];
                dst[3] = a3[k + u];
#if PORTABLE_SGEMM_MR >= 6u
                dst[4] = a4[k + u];
                dst[5] = a5[k + u];
#endif
#if PORTABLE_SGEMM_MR >= 8u
                dst[6] = a6[k + u];
                dst[7] = a7[k + u];
#endif
                dst += PORTABLE_SGEMM_MR;
            }
        }
        for (; k < kc; ++k) {
            dst[0] = a0[k];
            dst[1] = a1[k];
            dst[2] = a2[k];
            dst[3] = a3[k];
#if PORTABLE_SGEMM_MR >= 6u
            dst[4] = a4[k];
            dst[5] = a5[k];
#endif
#if PORTABLE_SGEMM_MR >= 8u
            dst[6] = a6[k];
            dst[7] = a7[k];
#endif
            dst += PORTABLE_SGEMM_MR;
        }
    }
    if (ir < mc) {
        size_t mr = mc - ir;
        float * restrict dst = Ap + ir * kc;
        for (size_t k = 0u; k < kc; ++k) {
            for (size_t r = 0u; r < mr; ++r) {
                dst[r] = A[(ir + r) * lda + k];
            }
            for (size_t r = mr; r < PORTABLE_SGEMM_MR; ++r) {
                dst[r] = 0.0f;
            }
            dst += PORTABLE_SGEMM_MR;
        }
    }
}

static inline void portable_pack_b_panel_f32(
    const float * restrict B,
    size_t ldb,
    float * restrict Bp,
    size_t kc,
    size_t nc
) {
    size_t jr = 0u;
    for (; jr + PORTABLE_SGEMM_NR <= nc; jr += PORTABLE_SGEMM_NR) {
        float * restrict dst = Bp + jr * kc;
        for (size_t k = 0u; k < kc; ++k) {
            const float * restrict src = B + k * ldb + jr;
#if defined(__AVX512F__)
            _mm512_store_ps(dst + 0u,  _mm512_loadu_ps(src + 0u));
            _mm512_store_ps(dst + 16u, _mm512_loadu_ps(src + 16u));
#elif defined(__AVX2__)
            _mm256_store_ps(dst + 0u, _mm256_loadu_ps(src + 0u));
            _mm256_store_ps(dst + 8u, _mm256_loadu_ps(src + 8u));
#else
            memcpy(dst, src, PORTABLE_SGEMM_NR * sizeof(float));
#endif
            dst += PORTABLE_SGEMM_NR;
        }
    }
    if (jr < nc) {
        size_t nr = nc - jr;
        float * restrict dst = Bp + jr * kc;
#if defined(__AVX512F__)
        __mmask16 m0 = (nr >= 16u) ? (__mmask16)0xFFFFu : (__mmask16)((1u << nr) - 1u);
        __mmask16 m1 = (nr > 16u) ? (__mmask16)((1u << (nr - 16u)) - 1u) : (__mmask16)0u;
        for (size_t k = 0u; k < kc; ++k) {
            const float * restrict src = B + k * ldb + jr;
            _mm512_store_ps(dst + 0u,  _mm512_maskz_loadu_ps(m0, src + 0u));
            _mm512_store_ps(dst + 16u, _mm512_maskz_loadu_ps(m1, src + 16u));
            dst += PORTABLE_SGEMM_NR;
        }
#else
        for (size_t k = 0u; k < kc; ++k) {
            const float * restrict src = B + k * ldb + jr;
            for (size_t j = 0u; j < nr; ++j) dst[j] = src[j];
            for (size_t j = nr; j < PORTABLE_SGEMM_NR; ++j) dst[j] = 0.0f;
            dst += PORTABLE_SGEMM_NR;
        }
#endif
    }
}

#if defined(__AVX512F__)
#define SGEMM_AVX512_STEP(ap_off, bp_off)                                       \
    do {                                                                        \
        __m512 b0 = _mm512_load_ps(bp + (bp_off));                              \
        __m512 b1 = _mm512_load_ps(bp + (bp_off) + 16);                         \
        __m512 a0 = _mm512_set1_ps(ap[(ap_off) + 0]);                           \
        c00 = _mm512_fmadd_ps(a0, b0, c00); c01 = _mm512_fmadd_ps(a0, b1, c01); \
        __m512 a1 = _mm512_set1_ps(ap[(ap_off) + 1]);                           \
        c10 = _mm512_fmadd_ps(a1, b0, c10); c11 = _mm512_fmadd_ps(a1, b1, c11); \
        __m512 a2 = _mm512_set1_ps(ap[(ap_off) + 2]);                           \
        c20 = _mm512_fmadd_ps(a2, b0, c20); c21 = _mm512_fmadd_ps(a2, b1, c21); \
        __m512 a3 = _mm512_set1_ps(ap[(ap_off) + 3]);                           \
        c30 = _mm512_fmadd_ps(a3, b0, c30); c31 = _mm512_fmadd_ps(a3, b1, c31); \
        __m512 a4 = _mm512_set1_ps(ap[(ap_off) + 4]);                           \
        c40 = _mm512_fmadd_ps(a4, b0, c40); c41 = _mm512_fmadd_ps(a4, b1, c41); \
        __m512 a5 = _mm512_set1_ps(ap[(ap_off) + 5]);                           \
        c50 = _mm512_fmadd_ps(a5, b0, c50); c51 = _mm512_fmadd_ps(a5, b1, c51); \
        __m512 a6 = _mm512_set1_ps(ap[(ap_off) + 6]);                           \
        c60 = _mm512_fmadd_ps(a6, b0, c60); c61 = _mm512_fmadd_ps(a6, b1, c61); \
        __m512 a7 = _mm512_set1_ps(ap[(ap_off) + 7]);                           \
        c70 = _mm512_fmadd_ps(a7, b0, c70); c71 = _mm512_fmadd_ps(a7, b1, c71); \
    } while (0)

static PORTABLE_NOINLINE void portable_sgemm_micro_8x32_avx512(
    size_t kc,
    const float * restrict ap,
    const float * restrict bp,
    float * restrict C,
    size_t ldc,
    size_t nr,
    int first_k,
    int last_k,
    const float * restrict bias,
    int apply_relu
) {
    __m512 c00, c01, c10, c11, c20, c21, c30, c31;
    __m512 c40, c41, c50, c51, c60, c61, c70, c71;

    const __mmask16 m0 = (nr >= 16u) ? (__mmask16)0xFFFFu : (__mmask16)((1u << nr) - 1u);
    const __mmask16 m1 = (nr > 16u) ? (__mmask16)((1u << (nr - 16u)) - 1u) : (__mmask16)0u;

    if (first_k) {
        c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
        c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
        c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
        c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
        c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
        c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
        c60 = _mm512_setzero_ps(); c61 = _mm512_setzero_ps();
        c70 = _mm512_setzero_ps(); c71 = _mm512_setzero_ps();
    } else if (nr == 32u) {
        c00 = _mm512_loadu_ps(C + 0u * ldc);      c01 = _mm512_loadu_ps(C + 0u * ldc + 16u);
        c10 = _mm512_loadu_ps(C + 1u * ldc);      c11 = _mm512_loadu_ps(C + 1u * ldc + 16u);
        c20 = _mm512_loadu_ps(C + 2u * ldc);      c21 = _mm512_loadu_ps(C + 2u * ldc + 16u);
        c30 = _mm512_loadu_ps(C + 3u * ldc);      c31 = _mm512_loadu_ps(C + 3u * ldc + 16u);
        c40 = _mm512_loadu_ps(C + 4u * ldc);      c41 = _mm512_loadu_ps(C + 4u * ldc + 16u);
        c50 = _mm512_loadu_ps(C + 5u * ldc);      c51 = _mm512_loadu_ps(C + 5u * ldc + 16u);
        c60 = _mm512_loadu_ps(C + 6u * ldc);      c61 = _mm512_loadu_ps(C + 6u * ldc + 16u);
        c70 = _mm512_loadu_ps(C + 7u * ldc);      c71 = _mm512_loadu_ps(C + 7u * ldc + 16u);
    } else {
        c00 = _mm512_maskz_loadu_ps(m0, C + 0u * ldc); c01 = _mm512_maskz_loadu_ps(m1, C + 0u * ldc + 16u);
        c10 = _mm512_maskz_loadu_ps(m0, C + 1u * ldc); c11 = _mm512_maskz_loadu_ps(m1, C + 1u * ldc + 16u);
        c20 = _mm512_maskz_loadu_ps(m0, C + 2u * ldc); c21 = _mm512_maskz_loadu_ps(m1, C + 2u * ldc + 16u);
        c30 = _mm512_maskz_loadu_ps(m0, C + 3u * ldc); c31 = _mm512_maskz_loadu_ps(m1, C + 3u * ldc + 16u);
        c40 = _mm512_maskz_loadu_ps(m0, C + 4u * ldc); c41 = _mm512_maskz_loadu_ps(m1, C + 4u * ldc + 16u);
        c50 = _mm512_maskz_loadu_ps(m0, C + 5u * ldc); c51 = _mm512_maskz_loadu_ps(m1, C + 5u * ldc + 16u);
        c60 = _mm512_maskz_loadu_ps(m0, C + 6u * ldc); c61 = _mm512_maskz_loadu_ps(m1, C + 6u * ldc + 16u);
        c70 = _mm512_maskz_loadu_ps(m0, C + 7u * ldc); c71 = _mm512_maskz_loadu_ps(m1, C + 7u * ldc + 16u);
    }

    size_t k = 0u;
    for (; k + 4u <= kc; k += 4u) {
        _mm_prefetch((const char *)(bp + 256), _MM_HINT_T0);
        _mm_prefetch((const char *)(bp + 288), _MM_HINT_T0);
        _mm_prefetch((const char *)(ap + 64),  _MM_HINT_T0);
        SGEMM_AVX512_STEP(0,  0);
        SGEMM_AVX512_STEP(8,  32);
        SGEMM_AVX512_STEP(16, 64);
        SGEMM_AVX512_STEP(24, 96);
        ap += 32u;
        bp += 128u;
    }
    for (; k < kc; ++k) {
        SGEMM_AVX512_STEP(0, 0);
        ap += 8u;
        bp += 32u;
    }

    if (last_k) {
        if (bias != NULL) {
            __m512 vb0 = (nr == 32u) ? _mm512_loadu_ps(bias) : _mm512_maskz_loadu_ps(m0, bias);
            __m512 vb1 = (nr == 32u) ? _mm512_loadu_ps(bias + 16u) : _mm512_maskz_loadu_ps(m1, bias + 16u);
            c00 = _mm512_add_ps(c00, vb0); c01 = _mm512_add_ps(c01, vb1);
            c10 = _mm512_add_ps(c10, vb0); c11 = _mm512_add_ps(c11, vb1);
            c20 = _mm512_add_ps(c20, vb0); c21 = _mm512_add_ps(c21, vb1);
            c30 = _mm512_add_ps(c30, vb0); c31 = _mm512_add_ps(c31, vb1);
            c40 = _mm512_add_ps(c40, vb0); c41 = _mm512_add_ps(c41, vb1);
            c50 = _mm512_add_ps(c50, vb0); c51 = _mm512_add_ps(c51, vb1);
            c60 = _mm512_add_ps(c60, vb0); c61 = _mm512_add_ps(c61, vb1);
            c70 = _mm512_add_ps(c70, vb0); c71 = _mm512_add_ps(c71, vb1);
        }
        if (apply_relu) {
            __m512 vz = _mm512_setzero_ps();
            c00 = _mm512_max_ps(c00, vz); c01 = _mm512_max_ps(c01, vz);
            c10 = _mm512_max_ps(c10, vz); c11 = _mm512_max_ps(c11, vz);
            c20 = _mm512_max_ps(c20, vz); c21 = _mm512_max_ps(c21, vz);
            c30 = _mm512_max_ps(c30, vz); c31 = _mm512_max_ps(c31, vz);
            c40 = _mm512_max_ps(c40, vz); c41 = _mm512_max_ps(c41, vz);
            c50 = _mm512_max_ps(c50, vz); c51 = _mm512_max_ps(c51, vz);
            c60 = _mm512_max_ps(c60, vz); c61 = _mm512_max_ps(c61, vz);
            c70 = _mm512_max_ps(c70, vz); c71 = _mm512_max_ps(c71, vz);
        }
    }

    if (nr == 32u) {
        _mm512_storeu_ps(C + 0u * ldc, c00); _mm512_storeu_ps(C + 0u * ldc + 16u, c01);
        _mm512_storeu_ps(C + 1u * ldc, c10); _mm512_storeu_ps(C + 1u * ldc + 16u, c11);
        _mm512_storeu_ps(C + 2u * ldc, c20); _mm512_storeu_ps(C + 2u * ldc + 16u, c21);
        _mm512_storeu_ps(C + 3u * ldc, c30); _mm512_storeu_ps(C + 3u * ldc + 16u, c31);
        _mm512_storeu_ps(C + 4u * ldc, c40); _mm512_storeu_ps(C + 4u * ldc + 16u, c41);
        _mm512_storeu_ps(C + 5u * ldc, c50); _mm512_storeu_ps(C + 5u * ldc + 16u, c51);
        _mm512_storeu_ps(C + 6u * ldc, c60); _mm512_storeu_ps(C + 6u * ldc + 16u, c61);
        _mm512_storeu_ps(C + 7u * ldc, c70); _mm512_storeu_ps(C + 7u * ldc + 16u, c71);
    } else {
        _mm512_mask_storeu_ps(C + 0u * ldc, m0, c00); _mm512_mask_storeu_ps(C + 0u * ldc + 16u, m1, c01);
        _mm512_mask_storeu_ps(C + 1u * ldc, m0, c10); _mm512_mask_storeu_ps(C + 1u * ldc + 16u, m1, c11);
        _mm512_mask_storeu_ps(C + 2u * ldc, m0, c20); _mm512_mask_storeu_ps(C + 2u * ldc + 16u, m1, c21);
        _mm512_mask_storeu_ps(C + 3u * ldc, m0, c30); _mm512_mask_storeu_ps(C + 3u * ldc + 16u, m1, c31);
        _mm512_mask_storeu_ps(C + 4u * ldc, m0, c40); _mm512_mask_storeu_ps(C + 4u * ldc + 16u, m1, c41);
        _mm512_mask_storeu_ps(C + 5u * ldc, m0, c50); _mm512_mask_storeu_ps(C + 5u * ldc + 16u, m1, c51);
        _mm512_mask_storeu_ps(C + 6u * ldc, m0, c60); _mm512_mask_storeu_ps(C + 6u * ldc + 16u, m1, c61);
        _mm512_mask_storeu_ps(C + 7u * ldc, m0, c70); _mm512_mask_storeu_ps(C + 7u * ldc + 16u, m1, c71);
    }
}

static PORTABLE_NOINLINE void portable_sgemm_micro_edge_avx512(
    size_t mr,
    size_t nr,
    size_t kc,
    const float * restrict ap,
    const float * restrict bp,
    float * restrict C,
    size_t ldc,
    int first_k,
    int last_k,
    const float * restrict bias,
    int apply_relu
) {
    const __mmask16 m0 = (nr >= 16u) ? (__mmask16)0xFFFFu : (__mmask16)((1u << nr) - 1u);
    const __mmask16 m1 = (nr > 16u) ? (__mmask16)((1u << (nr - 16u)) - 1u) : (__mmask16)0u;
    __m512 c0[7], c1[7];
    for (size_t r = 0u; r < mr; ++r) {
        if (first_k) {
            c0[r] = _mm512_setzero_ps();
            c1[r] = _mm512_setzero_ps();
        } else {
            c0[r] = _mm512_maskz_loadu_ps(m0, C + r * ldc);
            c1[r] = _mm512_maskz_loadu_ps(m1, C + r * ldc + 16u);
        }
    }
    for (size_t k = 0u; k < kc; ++k) {
        __m512 b0 = _mm512_load_ps(bp);
        __m512 b1 = _mm512_load_ps(bp + 16u);
        for (size_t r = 0u; r < mr; ++r) {
            __m512 a = _mm512_set1_ps(ap[r]);
            c0[r] = _mm512_fmadd_ps(a, b0, c0[r]);
            c1[r] = _mm512_fmadd_ps(a, b1, c1[r]);
        }
        ap += 8u;
        bp += 32u;
    }
    if (last_k) {
        if (bias != NULL) {
            __m512 vb0 = _mm512_maskz_loadu_ps(m0, bias);
            __m512 vb1 = _mm512_maskz_loadu_ps(m1, bias + 16u);
            for (size_t r = 0u; r < mr; ++r) {
                c0[r] = _mm512_add_ps(c0[r], vb0);
                c1[r] = _mm512_add_ps(c1[r], vb1);
            }
        }
        if (apply_relu) {
            __m512 vz = _mm512_setzero_ps();
            for (size_t r = 0u; r < mr; ++r) {
                c0[r] = _mm512_max_ps(c0[r], vz);
                c1[r] = _mm512_max_ps(c1[r], vz);
            }
        }
    }
    for (size_t r = 0u; r < mr; ++r) {
        _mm512_mask_storeu_ps(C + r * ldc, m0, c0[r]);
        _mm512_mask_storeu_ps(C + r * ldc + 16u, m1, c1[r]);
    }
}

#elif defined(__AVX2__)
#if defined(__FMA__)
#define PORTABLE_FMADD_PS(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#define PORTABLE_FMADD_PD(a, b, c) _mm256_fmadd_pd((a), (b), (c))
#else
#define PORTABLE_FMADD_PS(a, b, c) _mm256_add_ps((c), _mm256_mul_ps((a), (b)))
#define PORTABLE_FMADD_PD(a, b, c) _mm256_add_pd((c), _mm256_mul_pd((a), (b)))
#endif

#define SGEMM_AVX2_STEP(ap_off, bp_off)                                         \
    do {                                                                        \
        __m256 b0 = _mm256_load_ps(bp + (bp_off));                              \
        __m256 b1 = _mm256_load_ps(bp + (bp_off) + 8);                          \
        __m256 a0 = _mm256_broadcast_ss(ap + (ap_off) + 0);                     \
        c00 = PORTABLE_FMADD_PS(a0, b0, c00); c01 = PORTABLE_FMADD_PS(a0, b1, c01); \
        __m256 a1 = _mm256_broadcast_ss(ap + (ap_off) + 1);                     \
        c10 = PORTABLE_FMADD_PS(a1, b0, c10); c11 = PORTABLE_FMADD_PS(a1, b1, c11); \
        __m256 a2 = _mm256_broadcast_ss(ap + (ap_off) + 2);                     \
        c20 = PORTABLE_FMADD_PS(a2, b0, c20); c21 = PORTABLE_FMADD_PS(a2, b1, c21); \
        __m256 a3 = _mm256_broadcast_ss(ap + (ap_off) + 3);                     \
        c30 = PORTABLE_FMADD_PS(a3, b0, c30); c31 = PORTABLE_FMADD_PS(a3, b1, c31); \
        __m256 a4 = _mm256_broadcast_ss(ap + (ap_off) + 4);                     \
        c40 = PORTABLE_FMADD_PS(a4, b0, c40); c41 = PORTABLE_FMADD_PS(a4, b1, c41); \
        __m256 a5 = _mm256_broadcast_ss(ap + (ap_off) + 5);                     \
        c50 = PORTABLE_FMADD_PS(a5, b0, c50); c51 = PORTABLE_FMADD_PS(a5, b1, c51); \
    } while (0)

static PORTABLE_NOINLINE void portable_sgemm_micro_6x16_avx2(
    size_t kc,
    const float * restrict ap,
    const float * restrict bp,
    float * restrict C,
    size_t ldc,
    size_t nr,
    int first_k,
    int last_k,
    const float * restrict bias,
    int apply_relu
) {
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (first_k) {
        c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
        c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
        c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
        c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
        c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
        c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
    } else if (nr == 16u) {
        c00 = _mm256_loadu_ps(C + 0u * ldc); c01 = _mm256_loadu_ps(C + 0u * ldc + 8u);
        c10 = _mm256_loadu_ps(C + 1u * ldc); c11 = _mm256_loadu_ps(C + 1u * ldc + 8u);
        c20 = _mm256_loadu_ps(C + 2u * ldc); c21 = _mm256_loadu_ps(C + 2u * ldc + 8u);
        c30 = _mm256_loadu_ps(C + 3u * ldc); c31 = _mm256_loadu_ps(C + 3u * ldc + 8u);
        c40 = _mm256_loadu_ps(C + 4u * ldc); c41 = _mm256_loadu_ps(C + 4u * ldc + 8u);
        c50 = _mm256_loadu_ps(C + 5u * ldc); c51 = _mm256_loadu_ps(C + 5u * ldc + 8u);
    } else {
        _Alignas(32) float tmp[6][16];
        memset(tmp, 0, sizeof(tmp));
        for (size_t r = 0u; r < 6u; ++r) memcpy(tmp[r], C + r * ldc, nr * sizeof(float));
        c00 = _mm256_load_ps(tmp[0]); c01 = _mm256_load_ps(tmp[0] + 8);
        c10 = _mm256_load_ps(tmp[1]); c11 = _mm256_load_ps(tmp[1] + 8);
        c20 = _mm256_load_ps(tmp[2]); c21 = _mm256_load_ps(tmp[2] + 8);
        c30 = _mm256_load_ps(tmp[3]); c31 = _mm256_load_ps(tmp[3] + 8);
        c40 = _mm256_load_ps(tmp[4]); c41 = _mm256_load_ps(tmp[4] + 8);
        c50 = _mm256_load_ps(tmp[5]); c51 = _mm256_load_ps(tmp[5] + 8);
    }

    size_t k = 0u;
    for (; k + 4u <= kc; k += 4u) {
        _mm_prefetch((const char *)(bp + 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(ap + 48),  _MM_HINT_T0);
        SGEMM_AVX2_STEP(0,  0);
        SGEMM_AVX2_STEP(6,  16);
        SGEMM_AVX2_STEP(12, 32);
        SGEMM_AVX2_STEP(18, 48);
        ap += 24u;
        bp += 64u;
    }
    for (; k < kc; ++k) {
        SGEMM_AVX2_STEP(0, 0);
        ap += 6u;
        bp += 16u;
    }

    if (last_k) {
        if (bias != NULL) {
            _Alignas(32) float btmp[16] = {0};
            __m256 vb0, vb1;
            if (nr == 16u) {
                vb0 = _mm256_loadu_ps(bias);
                vb1 = _mm256_loadu_ps(bias + 8u);
            } else {
                memcpy(btmp, bias, nr * sizeof(float));
                vb0 = _mm256_load_ps(btmp);
                vb1 = _mm256_load_ps(btmp + 8);
            }
            c00 = _mm256_add_ps(c00, vb0); c01 = _mm256_add_ps(c01, vb1);
            c10 = _mm256_add_ps(c10, vb0); c11 = _mm256_add_ps(c11, vb1);
            c20 = _mm256_add_ps(c20, vb0); c21 = _mm256_add_ps(c21, vb1);
            c30 = _mm256_add_ps(c30, vb0); c31 = _mm256_add_ps(c31, vb1);
            c40 = _mm256_add_ps(c40, vb0); c41 = _mm256_add_ps(c41, vb1);
            c50 = _mm256_add_ps(c50, vb0); c51 = _mm256_add_ps(c51, vb1);
        }
        if (apply_relu) {
            __m256 vz = _mm256_setzero_ps();
            c00 = _mm256_max_ps(c00, vz); c01 = _mm256_max_ps(c01, vz);
            c10 = _mm256_max_ps(c10, vz); c11 = _mm256_max_ps(c11, vz);
            c20 = _mm256_max_ps(c20, vz); c21 = _mm256_max_ps(c21, vz);
            c30 = _mm256_max_ps(c30, vz); c31 = _mm256_max_ps(c31, vz);
            c40 = _mm256_max_ps(c40, vz); c41 = _mm256_max_ps(c41, vz);
            c50 = _mm256_max_ps(c50, vz); c51 = _mm256_max_ps(c51, vz);
        }
    }

    if (nr == 16u) {
        _mm256_storeu_ps(C + 0u * ldc, c00); _mm256_storeu_ps(C + 0u * ldc + 8u, c01);
        _mm256_storeu_ps(C + 1u * ldc, c10); _mm256_storeu_ps(C + 1u * ldc + 8u, c11);
        _mm256_storeu_ps(C + 2u * ldc, c20); _mm256_storeu_ps(C + 2u * ldc + 8u, c21);
        _mm256_storeu_ps(C + 3u * ldc, c30); _mm256_storeu_ps(C + 3u * ldc + 8u, c31);
        _mm256_storeu_ps(C + 4u * ldc, c40); _mm256_storeu_ps(C + 4u * ldc + 8u, c41);
        _mm256_storeu_ps(C + 5u * ldc, c50); _mm256_storeu_ps(C + 5u * ldc + 8u, c51);
    } else {
        _Alignas(32) float tmp[6][16];
        _mm256_store_ps(tmp[0], c00); _mm256_store_ps(tmp[0] + 8, c01);
        _mm256_store_ps(tmp[1], c10); _mm256_store_ps(tmp[1] + 8, c11);
        _mm256_store_ps(tmp[2], c20); _mm256_store_ps(tmp[2] + 8, c21);
        _mm256_store_ps(tmp[3], c30); _mm256_store_ps(tmp[3] + 8, c31);
        _mm256_store_ps(tmp[4], c40); _mm256_store_ps(tmp[4] + 8, c41);
        _mm256_store_ps(tmp[5], c50); _mm256_store_ps(tmp[5] + 8, c51);
        for (size_t r = 0u; r < 6u; ++r) memcpy(C + r * ldc, tmp[r], nr * sizeof(float));
    }
}

static PORTABLE_NOINLINE void portable_sgemm_micro_edge_avx2(
    size_t mr,
    size_t nr,
    size_t kc,
    const float * restrict ap,
    const float * restrict bp,
    float * restrict C,
    size_t ldc,
    int first_k,
    int last_k,
    const float * restrict bias,
    int apply_relu
) {
    _Alignas(32) float tmp[6][16];
    memset(tmp, 0, sizeof(tmp));
    if (!first_k) {
        for (size_t r = 0u; r < mr; ++r) memcpy(tmp[r], C + r * ldc, nr * sizeof(float));
    }
    __m256 c0[6], c1[6];
    for (size_t r = 0u; r < mr; ++r) {
        c0[r] = _mm256_load_ps(tmp[r]);
        c1[r] = _mm256_load_ps(tmp[r] + 8);
    }
    for (size_t k = 0u; k < kc; ++k) {
        __m256 b0 = _mm256_load_ps(bp);
        __m256 b1 = _mm256_load_ps(bp + 8u);
        for (size_t r = 0u; r < mr; ++r) {
            __m256 a = _mm256_broadcast_ss(ap + r);
            c0[r] = PORTABLE_FMADD_PS(a, b0, c0[r]);
            c1[r] = PORTABLE_FMADD_PS(a, b1, c1[r]);
        }
        ap += 6u;
        bp += 16u;
    }
    for (size_t r = 0u; r < mr; ++r) {
        _mm256_store_ps(tmp[r], c0[r]);
        _mm256_store_ps(tmp[r] + 8, c1[r]);
        float * restrict crow = C + r * ldc;
        for (size_t j = 0u; j < nr; ++j) {
            float v = tmp[r][j];
            if (last_k) {
                if (bias != NULL) v += bias[j];
                if (apply_relu && v < 0.0f) v = 0.0f;
            }
            crow[j] = v;
        }
    }
}

#else
static inline void portable_sgemm_micro_scalar(
    size_t mr,
    size_t nr,
    size_t kc,
    const float * restrict ap,
    const float * restrict bp,
    float * restrict C,
    size_t ldc,
    int first_k,
    int last_k,
    const float * restrict bias,
    int apply_relu
) {
    float c[PORTABLE_SGEMM_MR][PORTABLE_SGEMM_NR];
    for (size_t r = 0u; r < mr; ++r) {
        const float * restrict crow = C + r * ldc;
        for (size_t j = 0u; j < nr; ++j) c[r][j] = first_k ? 0.0f : crow[j];
    }
    for (size_t k = 0u; k < kc; ++k) {
        for (size_t r = 0u; r < mr; ++r) {
            float a = ap[r];
            for (size_t j = 0u; j < nr; ++j) c[r][j] += a * bp[j];
        }
        ap += PORTABLE_SGEMM_MR;
        bp += PORTABLE_SGEMM_NR;
    }
    for (size_t r = 0u; r < mr; ++r) {
        float * restrict crow = C + r * ldc;
        for (size_t j = 0u; j < nr; ++j) {
            float v = c[r][j];
            if (last_k) {
                if (bias != NULL) v += bias[j];
                if (apply_relu && v < 0.0f) v = 0.0f;
            }
            crow[j] = v;
        }
    }
}
#endif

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

    if (K == 0u) {
        for (size_t i = m_start; i < m_end; ++i) {
            float * restrict ci = C + i * N;
            if (bias == NULL) {
                memset(ci, 0, N * sizeof(float));
            } else {
                for (size_t j = 0u; j < N; ++j) {
                    float v = bias[j];
                    if (apply_relu && v < 0.0f) v = 0.0f;
                    ci[j] = v;
                }
            }
        }
        return;
    }

    float * restrict Ap = (float *)g_tls_ap_buf;
    float * restrict Bp = (float *)g_tls_bp_buf;

    for (size_t k0 = 0u; k0 < K; k0 += PORTABLE_SGEMM_KC) {
        const size_t kc = (k0 + PORTABLE_SGEMM_KC <= K) ? PORTABLE_SGEMM_KC : (K - k0);
        const int first_k = (k0 == 0u);
        const int last_k = (k0 + kc == K);

        for (size_t j0 = 0u; j0 < N; j0 += PORTABLE_SGEMM_NC) {
            const size_t nc = (j0 + PORTABLE_SGEMM_NC <= N) ? PORTABLE_SGEMM_NC : (N - j0);
            portable_pack_b_panel_f32(B + k0 * N + j0, N, Bp, kc, nc);

            for (size_t i0 = m_start; i0 < m_end; i0 += PORTABLE_SGEMM_MC) {
                const size_t mc = (i0 + PORTABLE_SGEMM_MC <= m_end) ? PORTABLE_SGEMM_MC : (m_end - i0);
                portable_pack_a_f32(A + i0 * K + k0, K, Ap, mc, kc);

                for (size_t jr = 0u; jr < nc; jr += PORTABLE_SGEMM_NR) {
                    const size_t nr = (jr + PORTABLE_SGEMM_NR <= nc) ? PORTABLE_SGEMM_NR : (nc - jr);
                    const float * restrict bp = Bp + jr * kc;
                    const float * restrict bptr = (bias != NULL) ? (bias + j0 + jr) : NULL;

                    size_t ir = 0u;
                    for (; ir + PORTABLE_SGEMM_MR <= mc; ir += PORTABLE_SGEMM_MR) {
                        const float * restrict ap = Ap + ir * kc;
                        float * restrict cptr = C + (i0 + ir) * N + (j0 + jr);
#if defined(__AVX512F__)
                        portable_sgemm_micro_8x32_avx512(kc, ap, bp, cptr, N, nr, first_k, last_k, bptr, apply_relu);
#elif defined(__AVX2__)
                        portable_sgemm_micro_6x16_avx2(kc, ap, bp, cptr, N, nr, first_k, last_k, bptr, apply_relu);
#else
                        portable_sgemm_micro_scalar(PORTABLE_SGEMM_MR, nr, kc, ap, bp, cptr, N, first_k, last_k, bptr, apply_relu);
#endif
                    }
                    if (ir < mc) {
                        const size_t mr = mc - ir;
                        const float * restrict ap = Ap + ir * kc;
                        float * restrict cptr = C + (i0 + ir) * N + (j0 + jr);
#if defined(__AVX512F__)
                        portable_sgemm_micro_edge_avx512(mr, nr, kc, ap, bp, cptr, N, first_k, last_k, bptr, apply_relu);
#elif defined(__AVX2__)
                        portable_sgemm_micro_edge_avx2(mr, nr, kc, ap, bp, cptr, N, first_k, last_k, bptr, apply_relu);
#else
                        portable_sgemm_micro_scalar(mr, nr, kc, ap, bp, cptr, N, first_k, last_k, bptr, apply_relu);
#endif
                    }
                }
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

static void portable_sgemm_pool_worker(void *raw, size_t tid, size_t nthreads) {
    portable_sgemm_par_t *p = (portable_sgemm_par_t *)raw;
    size_t blocks = (p->M + PORTABLE_SGEMM_MR - 1u) / PORTABLE_SGEMM_MR;
    size_t b0 = (blocks * tid) / nthreads;
    size_t b1 = (blocks * (tid + 1u)) / nthreads;
    size_t start = b0 * PORTABLE_SGEMM_MR;
    size_t end = b1 * PORTABLE_SGEMM_MR;
    if (start > p->M) start = p->M;
    if (end > p->M) end = p->M;
    if (start < end) {
        phase_sme2_sgemm_range(p->A, p->B, p->C, p->bias, p->apply_relu, p->M, p->N, p->K, start, end, NULL);
    }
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
    size_t max_nt = gemm_pool_num_threads();
    if (max_nt > 1u && M >= PORTABLE_SGEMM_MR * 2u && (uint64_t)M * (uint64_t)N * (uint64_t)K >= 262144ull) {
        size_t max_useful = (M + PORTABLE_SGEMM_MR - 1u) / PORTABLE_SGEMM_MR;
        size_t nt = (max_nt < max_useful) ? max_nt : max_useful;
        if (nt > 1u) {
            portable_sgemm_par_t ctx = {A, B, bias, C, apply_relu, M, N, K};
            gemm_pool_run(nt, &ctx, portable_sgemm_pool_worker);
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

/* =========================================================================
 * DGEMM Packing & Micro-Kernels
 * ========================================================================= */
static inline void portable_pack_a_f64(
    const double * restrict A,
    size_t lda,
    double * restrict Ap,
    size_t mc,
    size_t kc
) {
    size_t ir = 0u;
    for (; ir + PORTABLE_DGEMM_MR <= mc; ir += PORTABLE_DGEMM_MR) {
        const double *a0 = A + (ir + 0u) * lda;
        const double *a1 = A + (ir + 1u) * lda;
        const double *a2 = A + (ir + 2u) * lda;
        const double *a3 = A + (ir + 3u) * lda;
#if PORTABLE_DGEMM_MR >= 6u
        const double *a4 = A + (ir + 4u) * lda;
        const double *a5 = A + (ir + 5u) * lda;
#endif
#if PORTABLE_DGEMM_MR >= 8u
        const double *a6 = A + (ir + 6u) * lda;
        const double *a7 = A + (ir + 7u) * lda;
#endif
        double * restrict dst = Ap + ir * kc;
        size_t k = 0u;
        for (; k + 4u <= kc; k += 4u) {
            for (size_t u = 0u; u < 4u; ++u) {
                dst[0] = a0[k + u];
                dst[1] = a1[k + u];
                dst[2] = a2[k + u];
                dst[3] = a3[k + u];
#if PORTABLE_DGEMM_MR >= 6u
                dst[4] = a4[k + u];
                dst[5] = a5[k + u];
#endif
#if PORTABLE_DGEMM_MR >= 8u
                dst[6] = a6[k + u];
                dst[7] = a7[k + u];
#endif
                dst += PORTABLE_DGEMM_MR;
            }
        }
        for (; k < kc; ++k) {
            dst[0] = a0[k];
            dst[1] = a1[k];
            dst[2] = a2[k];
            dst[3] = a3[k];
#if PORTABLE_DGEMM_MR >= 6u
            dst[4] = a4[k];
            dst[5] = a5[k];
#endif
#if PORTABLE_DGEMM_MR >= 8u
            dst[6] = a6[k];
            dst[7] = a7[k];
#endif
            dst += PORTABLE_DGEMM_MR;
        }
    }
    if (ir < mc) {
        size_t mr = mc - ir;
        double * restrict dst = Ap + ir * kc;
        for (size_t k = 0u; k < kc; ++k) {
            for (size_t r = 0u; r < mr; ++r) {
                dst[r] = A[(ir + r) * lda + k];
            }
            for (size_t r = mr; r < PORTABLE_DGEMM_MR; ++r) {
                dst[r] = 0.0;
            }
            dst += PORTABLE_DGEMM_MR;
        }
    }
}

static inline void portable_pack_b_panel_f64(
    const double * restrict B,
    size_t ldb,
    double * restrict Bp,
    size_t kc,
    size_t nc
) {
    size_t jr = 0u;
    for (; jr + PORTABLE_DGEMM_NR <= nc; jr += PORTABLE_DGEMM_NR) {
        double * restrict dst = Bp + jr * kc;
        for (size_t k = 0u; k < kc; ++k) {
            const double * restrict src = B + k * ldb + jr;
#if defined(__AVX512F__)
            _mm512_store_pd(dst + 0u, _mm512_loadu_pd(src + 0u));
            _mm512_store_pd(dst + 8u, _mm512_loadu_pd(src + 8u));
#elif defined(__AVX2__)
            _mm256_store_pd(dst + 0u, _mm256_loadu_pd(src + 0u));
            _mm256_store_pd(dst + 4u, _mm256_loadu_pd(src + 4u));
#else
            memcpy(dst, src, PORTABLE_DGEMM_NR * sizeof(double));
#endif
            dst += PORTABLE_DGEMM_NR;
        }
    }
    if (jr < nc) {
        size_t nr = nc - jr;
        double * restrict dst = Bp + jr * kc;
#if defined(__AVX512F__)
        __mmask8 m0 = (nr >= 8u) ? (__mmask8)0xFFu : (__mmask8)((1u << nr) - 1u);
        __mmask8 m1 = (nr > 8u) ? (__mmask8)((1u << (nr - 8u)) - 1u) : (__mmask8)0u;
        for (size_t k = 0u; k < kc; ++k) {
            const double * restrict src = B + k * ldb + jr;
            _mm512_store_pd(dst + 0u, _mm512_maskz_loadu_pd(m0, src + 0u));
            _mm512_store_pd(dst + 8u, _mm512_maskz_loadu_pd(m1, src + 8u));
            dst += PORTABLE_DGEMM_NR;
        }
#else
        for (size_t k = 0u; k < kc; ++k) {
            const double * restrict src = B + k * ldb + jr;
            for (size_t j = 0u; j < nr; ++j) dst[j] = src[j];
            for (size_t j = nr; j < PORTABLE_DGEMM_NR; ++j) dst[j] = 0.0;
            dst += PORTABLE_DGEMM_NR;
        }
#endif
    }
}

#if defined(__AVX512F__)
#define DGEMM_AVX512_STEP(ap_off, bp_off)                                       \
    do {                                                                        \
        __m512d b0 = _mm512_load_pd(bp + (bp_off));                             \
        __m512d b1 = _mm512_load_pd(bp + (bp_off) + 8);                         \
        __m512d a0 = _mm512_set1_pd(ap[(ap_off) + 0]);                          \
        c00 = _mm512_fmadd_pd(a0, b0, c00); c01 = _mm512_fmadd_pd(a0, b1, c01); \
        __m512d a1 = _mm512_set1_pd(ap[(ap_off) + 1]);                          \
        c10 = _mm512_fmadd_pd(a1, b0, c10); c11 = _mm512_fmadd_pd(a1, b1, c11); \
        __m512d a2 = _mm512_set1_pd(ap[(ap_off) + 2]);                          \
        c20 = _mm512_fmadd_pd(a2, b0, c20); c21 = _mm512_fmadd_pd(a2, b1, c21); \
        __m512d a3 = _mm512_set1_pd(ap[(ap_off) + 3]);                          \
        c30 = _mm512_fmadd_pd(a3, b0, c30); c31 = _mm512_fmadd_pd(a3, b1, c31); \
        __m512d a4 = _mm512_set1_pd(ap[(ap_off) + 4]);                          \
        c40 = _mm512_fmadd_pd(a4, b0, c40); c41 = _mm512_fmadd_pd(a4, b1, c41); \
        __m512d a5 = _mm512_set1_pd(ap[(ap_off) + 5]);                          \
        c50 = _mm512_fmadd_pd(a5, b0, c50); c51 = _mm512_fmadd_pd(a5, b1, c51); \
        __m512d a6 = _mm512_set1_pd(ap[(ap_off) + 6]);                          \
        c60 = _mm512_fmadd_pd(a6, b0, c60); c61 = _mm512_fmadd_pd(a6, b1, c61); \
        __m512d a7 = _mm512_set1_pd(ap[(ap_off) + 7]);                          \
        c70 = _mm512_fmadd_pd(a7, b0, c70); c71 = _mm512_fmadd_pd(a7, b1, c71); \
    } while (0)

static PORTABLE_NOINLINE void portable_dgemm_micro_8x16_avx512(
    size_t kc,
    const double * restrict ap,
    const double * restrict bp,
    double * restrict C,
    size_t ldc,
    size_t nr,
    int first_k
) {
    __m512d c00, c01, c10, c11, c20, c21, c30, c31;
    __m512d c40, c41, c50, c51, c60, c61, c70, c71;

    const __mmask8 m0 = (nr >= 8u) ? (__mmask8)0xFFu : (__mmask8)((1u << nr) - 1u);
    const __mmask8 m1 = (nr > 8u) ? (__mmask8)((1u << (nr - 8u)) - 1u) : (__mmask8)0u;

    if (first_k) {
        c00 = _mm512_setzero_pd(); c01 = _mm512_setzero_pd();
        c10 = _mm512_setzero_pd(); c11 = _mm512_setzero_pd();
        c20 = _mm512_setzero_pd(); c21 = _mm512_setzero_pd();
        c30 = _mm512_setzero_pd(); c31 = _mm512_setzero_pd();
        c40 = _mm512_setzero_pd(); c41 = _mm512_setzero_pd();
        c50 = _mm512_setzero_pd(); c51 = _mm512_setzero_pd();
        c60 = _mm512_setzero_pd(); c61 = _mm512_setzero_pd();
        c70 = _mm512_setzero_pd(); c71 = _mm512_setzero_pd();
    } else if (nr == 16u) {
        c00 = _mm512_loadu_pd(C + 0u * ldc); c01 = _mm512_loadu_pd(C + 0u * ldc + 8u);
        c10 = _mm512_loadu_pd(C + 1u * ldc); c11 = _mm512_loadu_pd(C + 1u * ldc + 8u);
        c20 = _mm512_loadu_pd(C + 2u * ldc); c21 = _mm512_loadu_pd(C + 2u * ldc + 8u);
        c30 = _mm512_loadu_pd(C + 3u * ldc); c31 = _mm512_loadu_pd(C + 3u * ldc + 8u);
        c40 = _mm512_loadu_pd(C + 4u * ldc); c41 = _mm512_loadu_pd(C + 4u * ldc + 8u);
        c50 = _mm512_loadu_pd(C + 5u * ldc); c51 = _mm512_loadu_pd(C + 5u * ldc + 8u);
        c60 = _mm512_loadu_pd(C + 6u * ldc); c61 = _mm512_loadu_pd(C + 6u * ldc + 8u);
        c70 = _mm512_loadu_pd(C + 7u * ldc); c71 = _mm512_loadu_pd(C + 7u * ldc + 8u);
    } else {
        c00 = _mm512_maskz_loadu_pd(m0, C + 0u * ldc); c01 = _mm512_maskz_loadu_pd(m1, C + 0u * ldc + 8u);
        c10 = _mm512_maskz_loadu_pd(m0, C + 1u * ldc); c11 = _mm512_maskz_loadu_pd(m1, C + 1u * ldc + 8u);
        c20 = _mm512_maskz_loadu_pd(m0, C + 2u * ldc); c21 = _mm512_maskz_loadu_pd(m1, C + 2u * ldc + 8u);
        c30 = _mm512_maskz_loadu_pd(m0, C + 3u * ldc); c31 = _mm512_maskz_loadu_pd(m1, C + 3u * ldc + 8u);
        c40 = _mm512_maskz_loadu_pd(m0, C + 4u * ldc); c41 = _mm512_maskz_loadu_pd(m1, C + 4u * ldc + 8u);
        c50 = _mm512_maskz_loadu_pd(m0, C + 5u * ldc); c51 = _mm512_maskz_loadu_pd(m1, C + 5u * ldc + 8u);
        c60 = _mm512_maskz_loadu_pd(m0, C + 6u * ldc); c61 = _mm512_maskz_loadu_pd(m1, C + 6u * ldc + 8u);
        c70 = _mm512_maskz_loadu_pd(m0, C + 7u * ldc); c71 = _mm512_maskz_loadu_pd(m1, C + 7u * ldc + 8u);
    }

    size_t k = 0u;
    for (; k + 4u <= kc; k += 4u) {
        _mm_prefetch((const char *)(bp + 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(bp + 144), _MM_HINT_T0);
        _mm_prefetch((const char *)(ap + 64),  _MM_HINT_T0);
        DGEMM_AVX512_STEP(0,  0);
        DGEMM_AVX512_STEP(8,  16);
        DGEMM_AVX512_STEP(16, 32);
        DGEMM_AVX512_STEP(24, 48);
        ap += 32u;
        bp += 64u;
    }
    for (; k < kc; ++k) {
        DGEMM_AVX512_STEP(0, 0);
        ap += 8u;
        bp += 16u;
    }

    if (nr == 16u) {
        _mm512_storeu_pd(C + 0u * ldc, c00); _mm512_storeu_pd(C + 0u * ldc + 8u, c01);
        _mm512_storeu_pd(C + 1u * ldc, c10); _mm512_storeu_pd(C + 1u * ldc + 8u, c11);
        _mm512_storeu_pd(C + 2u * ldc, c20); _mm512_storeu_pd(C + 2u * ldc + 8u, c21);
        _mm512_storeu_pd(C + 3u * ldc, c30); _mm512_storeu_pd(C + 3u * ldc + 8u, c31);
        _mm512_storeu_pd(C + 4u * ldc, c40); _mm512_storeu_pd(C + 4u * ldc + 8u, c41);
        _mm512_storeu_pd(C + 5u * ldc, c50); _mm512_storeu_pd(C + 5u * ldc + 8u, c51);
        _mm512_storeu_pd(C + 6u * ldc, c60); _mm512_storeu_pd(C + 6u * ldc + 8u, c61);
        _mm512_storeu_pd(C + 7u * ldc, c70); _mm512_storeu_pd(C + 7u * ldc + 8u, c71);
    } else {
        _mm512_mask_storeu_pd(C + 0u * ldc, m0, c00); _mm512_mask_storeu_pd(C + 0u * ldc + 8u, m1, c01);
        _mm512_mask_storeu_pd(C + 1u * ldc, m0, c10); _mm512_mask_storeu_pd(C + 1u * ldc + 8u, m1, c11);
        _mm512_mask_storeu_pd(C + 2u * ldc, m0, c20); _mm512_mask_storeu_pd(C + 2u * ldc + 8u, m1, c21);
        _mm512_mask_storeu_pd(C + 3u * ldc, m0, c30); _mm512_mask_storeu_pd(C + 3u * ldc + 8u, m1, c31);
        _mm512_mask_storeu_pd(C + 4u * ldc, m0, c40); _mm512_mask_storeu_pd(C + 4u * ldc + 8u, m1, c41);
        _mm512_mask_storeu_pd(C + 5u * ldc, m0, c50); _mm512_mask_storeu_pd(C + 5u * ldc + 8u, m1, c51);
        _mm512_mask_storeu_pd(C + 6u * ldc, m0, c60); _mm512_mask_storeu_pd(C + 6u * ldc + 8u, m1, c61);
        _mm512_mask_storeu_pd(C + 7u * ldc, m0, c70); _mm512_mask_storeu_pd(C + 7u * ldc + 8u, m1, c71);
    }
}

static PORTABLE_NOINLINE void portable_dgemm_micro_edge_avx512(
    size_t mr,
    size_t nr,
    size_t kc,
    const double * restrict ap,
    const double * restrict bp,
    double * restrict C,
    size_t ldc,
    int first_k
) {
    const __mmask8 m0 = (nr >= 8u) ? (__mmask8)0xFFu : (__mmask8)((1u << nr) - 1u);
    const __mmask8 m1 = (nr > 8u) ? (__mmask8)((1u << (nr - 8u)) - 1u) : (__mmask8)0u;
    __m512d c0[7], c1[7];
    for (size_t r = 0u; r < mr; ++r) {
        if (first_k) {
            c0[r] = _mm512_setzero_pd();
            c1[r] = _mm512_setzero_pd();
        } else {
            c0[r] = _mm512_maskz_loadu_pd(m0, C + r * ldc);
            c1[r] = _mm512_maskz_loadu_pd(m1, C + r * ldc + 8u);
        }
    }
    for (size_t k = 0u; k < kc; ++k) {
        __m512d b0 = _mm512_load_pd(bp);
        __m512d b1 = _mm512_load_pd(bp + 8u);
        for (size_t r = 0u; r < mr; ++r) {
            __m512d a = _mm512_set1_pd(ap[r]);
            c0[r] = _mm512_fmadd_pd(a, b0, c0[r]);
            c1[r] = _mm512_fmadd_pd(a, b1, c1[r]);
        }
        ap += 8u;
        bp += 16u;
    }
    for (size_t r = 0u; r < mr; ++r) {
        _mm512_mask_storeu_pd(C + r * ldc, m0, c0[r]);
        _mm512_mask_storeu_pd(C + r * ldc + 8u, m1, c1[r]);
    }
}

#elif defined(__AVX2__)
#define DGEMM_AVX2_STEP(ap_off, bp_off)                                         \
    do {                                                                        \
        __m256d b0 = _mm256_load_pd(bp + (bp_off));                             \
        __m256d b1 = _mm256_load_pd(bp + (bp_off) + 4);                         \
        __m256d a0 = _mm256_broadcast_sd(ap + (ap_off) + 0);                    \
        c00 = PORTABLE_FMADD_PD(a0, b0, c00); c01 = PORTABLE_FMADD_PD(a0, b1, c01); \
        __m256d a1 = _mm256_broadcast_sd(ap + (ap_off) + 1);                    \
        c10 = PORTABLE_FMADD_PD(a1, b0, c10); c11 = PORTABLE_FMADD_PD(a1, b1, c11); \
        __m256d a2 = _mm256_broadcast_sd(ap + (ap_off) + 2);                    \
        c20 = PORTABLE_FMADD_PD(a2, b0, c20); c21 = PORTABLE_FMADD_PD(a2, b1, c21); \
        __m256d a3 = _mm256_broadcast_sd(ap + (ap_off) + 3);                    \
        c30 = PORTABLE_FMADD_PD(a3, b0, c30); c31 = PORTABLE_FMADD_PD(a3, b1, c31); \
        __m256d a4 = _mm256_broadcast_sd(ap + (ap_off) + 4);                    \
        c40 = PORTABLE_FMADD_PD(a4, b0, c40); c41 = PORTABLE_FMADD_PD(a4, b1, c41); \
        __m256d a5 = _mm256_broadcast_sd(ap + (ap_off) + 5);                    \
        c50 = PORTABLE_FMADD_PD(a5, b0, c50); c51 = PORTABLE_FMADD_PD(a5, b1, c51); \
    } while (0)

static PORTABLE_NOINLINE void portable_dgemm_micro_6x8_avx2(
    size_t kc,
    const double * restrict ap,
    const double * restrict bp,
    double * restrict C,
    size_t ldc,
    size_t nr,
    int first_k
) {
    __m256d c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (first_k) {
        c00 = _mm256_setzero_pd(); c01 = _mm256_setzero_pd();
        c10 = _mm256_setzero_pd(); c11 = _mm256_setzero_pd();
        c20 = _mm256_setzero_pd(); c21 = _mm256_setzero_pd();
        c30 = _mm256_setzero_pd(); c31 = _mm256_setzero_pd();
        c40 = _mm256_setzero_pd(); c41 = _mm256_setzero_pd();
        c50 = _mm256_setzero_pd(); c51 = _mm256_setzero_pd();
    } else if (nr == 8u) {
        c00 = _mm256_loadu_pd(C + 0u * ldc); c01 = _mm256_loadu_pd(C + 0u * ldc + 4u);
        c10 = _mm256_loadu_pd(C + 1u * ldc); c11 = _mm256_loadu_pd(C + 1u * ldc + 4u);
        c20 = _mm256_loadu_pd(C + 2u * ldc); c21 = _mm256_loadu_pd(C + 2u * ldc + 4u);
        c30 = _mm256_loadu_pd(C + 3u * ldc); c31 = _mm256_loadu_pd(C + 3u * ldc + 4u);
        c40 = _mm256_loadu_pd(C + 4u * ldc); c41 = _mm256_loadu_pd(C + 4u * ldc + 4u);
        c50 = _mm256_loadu_pd(C + 5u * ldc); c51 = _mm256_loadu_pd(C + 5u * ldc + 4u);
    } else {
        _Alignas(32) double tmp[6][8];
        memset(tmp, 0, sizeof(tmp));
        for (size_t r = 0u; r < 6u; ++r) memcpy(tmp[r], C + r * ldc, nr * sizeof(double));
        c00 = _mm256_load_pd(tmp[0]); c01 = _mm256_load_pd(tmp[0] + 4);
        c10 = _mm256_load_pd(tmp[1]); c11 = _mm256_load_pd(tmp[1] + 4);
        c20 = _mm256_load_pd(tmp[2]); c21 = _mm256_load_pd(tmp[2] + 4);
        c30 = _mm256_load_pd(tmp[3]); c31 = _mm256_load_pd(tmp[3] + 4);
        c40 = _mm256_load_pd(tmp[4]); c41 = _mm256_load_pd(tmp[4] + 4);
        c50 = _mm256_load_pd(tmp[5]); c51 = _mm256_load_pd(tmp[5] + 4);
    }

    size_t k = 0u;
    for (; k + 4u <= kc; k += 4u) {
        _mm_prefetch((const char *)(bp + 64), _MM_HINT_T0);
        _mm_prefetch((const char *)(ap + 48), _MM_HINT_T0);
        DGEMM_AVX2_STEP(0,  0);
        DGEMM_AVX2_STEP(6,  8);
        DGEMM_AVX2_STEP(12, 16);
        DGEMM_AVX2_STEP(18, 24);
        ap += 24u;
        bp += 32u;
    }
    for (; k < kc; ++k) {
        DGEMM_AVX2_STEP(0, 0);
        ap += 6u;
        bp += 8u;
    }

    if (nr == 8u) {
        _mm256_storeu_pd(C + 0u * ldc, c00); _mm256_storeu_pd(C + 0u * ldc + 4u, c01);
        _mm256_storeu_pd(C + 1u * ldc, c10); _mm256_storeu_pd(C + 1u * ldc + 4u, c11);
        _mm256_storeu_pd(C + 2u * ldc, c20); _mm256_storeu_pd(C + 2u * ldc + 4u, c21);
        _mm256_storeu_pd(C + 3u * ldc, c30); _mm256_storeu_pd(C + 3u * ldc + 4u, c31);
        _mm256_storeu_pd(C + 4u * ldc, c40); _mm256_storeu_pd(C + 4u * ldc + 4u, c41);
        _mm256_storeu_pd(C + 5u * ldc, c50); _mm256_storeu_pd(C + 5u * ldc + 4u, c51);
    } else {
        _Alignas(32) double tmp[6][8];
        _mm256_store_pd(tmp[0], c00); _mm256_store_pd(tmp[0] + 4, c01);
        _mm256_store_pd(tmp[1], c10); _mm256_store_pd(tmp[1] + 4, c11);
        _mm256_store_pd(tmp[2], c20); _mm256_store_pd(tmp[2] + 4, c21);
        _mm256_store_pd(tmp[3], c30); _mm256_store_pd(tmp[3] + 4, c31);
        _mm256_store_pd(tmp[4], c40); _mm256_store_pd(tmp[4] + 4, c41);
        _mm256_store_pd(tmp[5], c50); _mm256_store_pd(tmp[5] + 4, c51);
        for (size_t r = 0u; r < 6u; ++r) memcpy(C + r * ldc, tmp[r], nr * sizeof(double));
    }
}

static PORTABLE_NOINLINE void portable_dgemm_micro_edge_avx2(
    size_t mr,
    size_t nr,
    size_t kc,
    const double * restrict ap,
    const double * restrict bp,
    double * restrict C,
    size_t ldc,
    int first_k
) {
    _Alignas(32) double tmp[6][8];
    memset(tmp, 0, sizeof(tmp));
    if (!first_k) {
        for (size_t r = 0u; r < mr; ++r) memcpy(tmp[r], C + r * ldc, nr * sizeof(double));
    }
    __m256d c0[6], c1[6];
    for (size_t r = 0u; r < mr; ++r) {
        c0[r] = _mm256_load_pd(tmp[r]);
        c1[r] = _mm256_load_pd(tmp[r] + 4);
    }
    for (size_t k = 0u; k < kc; ++k) {
        __m256d b0 = _mm256_load_pd(bp);
        __m256d b1 = _mm256_load_pd(bp + 4u);
        for (size_t r = 0u; r < mr; ++r) {
            __m256d a = _mm256_broadcast_sd(ap + r);
            c0[r] = PORTABLE_FMADD_PD(a, b0, c0[r]);
            c1[r] = PORTABLE_FMADD_PD(a, b1, c1[r]);
        }
        ap += 6u;
        bp += 8u;
    }
    for (size_t r = 0u; r < mr; ++r) {
        _mm256_store_pd(tmp[r], c0[r]);
        _mm256_store_pd(tmp[r] + 4, c1[r]);
        memcpy(C + r * ldc, tmp[r], nr * sizeof(double));
    }
}

#else
static inline void portable_dgemm_micro_scalar(
    size_t mr,
    size_t nr,
    size_t kc,
    const double * restrict ap,
    const double * restrict bp,
    double * restrict C,
    size_t ldc,
    int first_k
) {
    double c[PORTABLE_DGEMM_MR][PORTABLE_DGEMM_NR];
    for (size_t r = 0u; r < mr; ++r) {
        const double * restrict crow = C + r * ldc;
        for (size_t j = 0u; j < nr; ++j) c[r][j] = first_k ? 0.0 : crow[j];
    }
    for (size_t k = 0u; k < kc; ++k) {
        for (size_t r = 0u; r < mr; ++r) {
            double a = ap[r];
            for (size_t j = 0u; j < nr; ++j) c[r][j] += a * bp[j];
        }
        ap += PORTABLE_DGEMM_MR;
        bp += PORTABLE_DGEMM_NR;
    }
    for (size_t r = 0u; r < mr; ++r) {
        double * restrict crow = C + r * ldc;
        for (size_t j = 0u; j < nr; ++j) crow[j] = c[r][j];
    }
}
#endif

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

    if (K == 0u) {
        for (size_t i = m_start; i < m_end; ++i) {
            memset(C + i * N, 0, N * sizeof(double));
        }
        return;
    }

    double * restrict Ap = (double *)g_tls_ap_buf;
    double * restrict Bp = (double *)g_tls_bp_buf;

    for (size_t k0 = 0u; k0 < K; k0 += PORTABLE_DGEMM_KC) {
        const size_t kc = (k0 + PORTABLE_DGEMM_KC <= K) ? PORTABLE_DGEMM_KC : (K - k0);
        const int first_k = (k0 == 0u);

        for (size_t j0 = 0u; j0 < N; j0 += PORTABLE_DGEMM_NC) {
            const size_t nc = (j0 + PORTABLE_DGEMM_NC <= N) ? PORTABLE_DGEMM_NC : (N - j0);
            portable_pack_b_panel_f64(B + k0 * N + j0, N, Bp, kc, nc);

            for (size_t i0 = m_start; i0 < m_end; i0 += PORTABLE_DGEMM_MC) {
                const size_t mc = (i0 + PORTABLE_DGEMM_MC <= m_end) ? PORTABLE_DGEMM_MC : (m_end - i0);
                portable_pack_a_f64(A + i0 * K + k0, K, Ap, mc, kc);

                for (size_t jr = 0u; jr < nc; jr += PORTABLE_DGEMM_NR) {
                    const size_t nr = (jr + PORTABLE_DGEMM_NR <= nc) ? PORTABLE_DGEMM_NR : (nc - jr);
                    const double * restrict bp = Bp + jr * kc;

                    size_t ir = 0u;
                    for (; ir + PORTABLE_DGEMM_MR <= mc; ir += PORTABLE_DGEMM_MR) {
                        const double * restrict ap = Ap + ir * kc;
                        double * restrict cptr = C + (i0 + ir) * N + (j0 + jr);
#if defined(__AVX512F__)
                        portable_dgemm_micro_8x16_avx512(kc, ap, bp, cptr, N, nr, first_k);
#elif defined(__AVX2__)
                        portable_dgemm_micro_6x8_avx2(kc, ap, bp, cptr, N, nr, first_k);
#else
                        portable_dgemm_micro_scalar(PORTABLE_DGEMM_MR, nr, kc, ap, bp, cptr, N, first_k);
#endif
                    }
                    if (ir < mc) {
                        const size_t mr = mc - ir;
                        const double * restrict ap = Ap + ir * kc;
                        double * restrict cptr = C + (i0 + ir) * N + (j0 + jr);
#if defined(__AVX512F__)
                        portable_dgemm_micro_edge_avx512(mr, nr, kc, ap, bp, cptr, N, first_k);
#elif defined(__AVX2__)
                        portable_dgemm_micro_edge_avx2(mr, nr, kc, ap, bp, cptr, N, first_k);
#else
                        portable_dgemm_micro_scalar(mr, nr, kc, ap, bp, cptr, N, first_k);
#endif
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

static void portable_dgemm_pool_worker(void *raw, size_t tid, size_t nthreads) {
    portable_dgemm_par_t *p = (portable_dgemm_par_t *)raw;
    size_t blocks = (p->M + PORTABLE_DGEMM_MR - 1u) / PORTABLE_DGEMM_MR;
    size_t b0 = (blocks * tid) / nthreads;
    size_t b1 = (blocks * (tid + 1u)) / nthreads;
    size_t start = b0 * PORTABLE_DGEMM_MR;
    size_t end = b1 * PORTABLE_DGEMM_MR;
    if (start > p->M) start = p->M;
    if (end > p->M) end = p->M;
    if (start < end) {
        phase_sme2_dgemm_range(p->A, p->B, p->C, p->M, p->N, p->K, start, end, NULL);
    }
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
    size_t max_nt = gemm_pool_num_threads();
    if (max_nt > 1u && M >= PORTABLE_DGEMM_MR * 2u && (uint64_t)M * (uint64_t)N * (uint64_t)K >= 262144ull) {
        size_t max_useful = (M + PORTABLE_DGEMM_MR - 1u) / PORTABLE_DGEMM_MR;
        size_t nt = (max_nt < max_useful) ? max_nt : max_useful;
        if (nt > 1u) {
            portable_dgemm_par_t ctx = {A, B, C, M, N, K};
            gemm_pool_run(nt, &ctx, portable_dgemm_pool_worker);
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
