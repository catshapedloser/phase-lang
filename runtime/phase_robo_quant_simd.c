#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <pthread.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif

#include "phase_robo_quant_simd.h"

#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PHASE_RQ_ISA_NEON 1
#elif defined(__AVX512F__)
#include <immintrin.h>
#define PHASE_RQ_ISA_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define PHASE_RQ_ISA_AVX2 1
#else
#define PHASE_RQ_ISA_SCALAR 1
#endif

/* ============================================================================
 * Platform ISA Metadata & Thread Detection
 * ============================================================================ */

const char *phase_robo_quant_isa_name(void) {
#if defined(PHASE_RQ_ISA_NEON)
    return "ARM64-NEON";
#elif defined(PHASE_RQ_ISA_AVX512)
    return "AVX-512F";
#elif defined(PHASE_RQ_ISA_AVX2)
    return "AVX2";
#else
    return "SCALAR";
#endif
}

size_t phase_robo_quant_default_threads(void) {
    long ncpu = 1;
#ifdef __APPLE__
    int val = 0;
    size_t len = sizeof(val);
    if (sysctlbyname("hw.logicalcpu", &val, &len, NULL, 0) == 0 && val > 0) {
        ncpu = (long)val;
    }
#else
    long v = sysconf(_SC_NPROCESSORS_ONLN);
    if (v > 0) {
        ncpu = v;
    }
#endif
    if (ncpu < 1) {
        return 1;
    }
    if (ncpu > 64) {
        return 64;
    }
    return (size_t)ncpu;
}

/* ============================================================================
 * Parallel Dispatch (GCD on macOS, Persistent Pthread Pool on Linux/POSIX)
 * ============================================================================ */

typedef void (*phase_rq_task_fn)(void *ctx, size_t chunk_idx);

#ifdef __APPLE__

static void phase_rq_parallel_for(size_t n_chunks, phase_rq_task_fn fn, void *ctx) {
    if (n_chunks == 0) {
        return;
    }
    if (n_chunks == 1) {
        fn(ctx, 0);
        return;
    }
    dispatch_apply_f(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     ctx, (void (*)(void *, size_t))fn);
}

#else

#define PHASE_RQ_MAX_WORKERS 63

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[PHASE_RQ_MAX_WORKERS];
    size_t          n_workers;
    int             initialized;
    int             shutdown;
    uint64_t        epoch;
    phase_rq_task_fn fn;
    void           *ctx;
    size_t          n_chunks;
    size_t          active_workers;
    size_t          completed_workers;
} phase_rq_pool_t;

static phase_rq_pool_t g_rq_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .n_workers = 0,
    .initialized = 0,
    .shutdown = 0,
    .epoch = 0,
    .fn = NULL,
    .ctx = NULL,
    .n_chunks = 0,
    .active_workers = 0,
    .completed_workers = 0
};

static void *phase_rq_worker_main(void *arg) {
    size_t worker_id = (size_t)(uintptr_t)arg;
    uint64_t seen_epoch = 0;

    for (;;) {
        pthread_mutex_lock(&g_rq_pool.mu);
        while (!g_rq_pool.shutdown && g_rq_pool.epoch == seen_epoch) {
            pthread_cond_wait(&g_rq_pool.cv_work, &g_rq_pool.mu);
        }
        if (g_rq_pool.shutdown) {
            pthread_mutex_unlock(&g_rq_pool.mu);
            break;
        }
        seen_epoch = g_rq_pool.epoch;
        phase_rq_task_fn fn = g_rq_pool.fn;
        void *ctx = g_rq_pool.ctx;
        size_t n_chunks = g_rq_pool.n_chunks;
        size_t active = g_rq_pool.active_workers;
        pthread_mutex_unlock(&g_rq_pool.mu);

        if (worker_id < active) {
            for (size_t c = worker_id; c < n_chunks; c += (active + 1)) {
                fn(ctx, c);
            }
            pthread_mutex_lock(&g_rq_pool.mu);
            g_rq_pool.completed_workers++;
            if (g_rq_pool.completed_workers == active) {
                pthread_cond_signal(&g_rq_pool.cv_done);
            }
            pthread_mutex_unlock(&g_rq_pool.mu);
        }
    }
    return NULL;
}

static void phase_rq_pool_shutdown(void) {
    pthread_mutex_lock(&g_rq_pool.mu);
    if (!g_rq_pool.initialized || g_rq_pool.shutdown) {
        pthread_mutex_unlock(&g_rq_pool.mu);
        return;
    }
    g_rq_pool.shutdown = 1;
    size_t n_workers = g_rq_pool.n_workers;
    pthread_cond_broadcast(&g_rq_pool.cv_work);
    pthread_mutex_unlock(&g_rq_pool.mu);

    for (size_t i = 0; i < n_workers; ++i) {
        pthread_join(g_rq_pool.threads[i], NULL);
    }

    pthread_mutex_lock(&g_rq_pool.mu);
    g_rq_pool.n_workers = 0;
    pthread_mutex_unlock(&g_rq_pool.mu);
}

static void phase_rq_pool_ensure_init(void) {
    pthread_mutex_lock(&g_rq_pool.mu);
    if (g_rq_pool.initialized) {
        pthread_mutex_unlock(&g_rq_pool.mu);
        return;
    }
    size_t n_threads = phase_robo_quant_default_threads();
    size_t want_workers = (n_threads > 1) ? (n_threads - 1) : 0;
    if (want_workers > PHASE_RQ_MAX_WORKERS) {
        want_workers = PHASE_RQ_MAX_WORKERS;
    }
    size_t started = 0;
    for (size_t i = 0; i < want_workers; ++i) {
        if (pthread_create(&g_rq_pool.threads[i], NULL, phase_rq_worker_main,
                           (void *)(uintptr_t)i) == 0) {
            started++;
        } else {
            break;
        }
    }
    g_rq_pool.n_workers = started;
    g_rq_pool.initialized = 1;
    atexit(phase_rq_pool_shutdown);
    pthread_mutex_unlock(&g_rq_pool.mu);
}

static void phase_rq_parallel_for(size_t n_chunks, phase_rq_task_fn fn, void *ctx) {
    if (n_chunks == 0) {
        return;
    }
    if (n_chunks == 1) {
        fn(ctx, 0);
        return;
    }
    phase_rq_pool_ensure_init();

    pthread_mutex_lock(&g_rq_pool.mu);
    size_t avail = g_rq_pool.n_workers;
    if (avail == 0 || g_rq_pool.shutdown) {
        pthread_mutex_unlock(&g_rq_pool.mu);
        for (size_t c = 0; c < n_chunks; ++c) {
            fn(ctx, c);
        }
        return;
    }
    size_t active = (n_chunks - 1 < avail) ? (n_chunks - 1) : avail;
    g_rq_pool.fn = fn;
    g_rq_pool.ctx = ctx;
    g_rq_pool.n_chunks = n_chunks;
    g_rq_pool.active_workers = active;
    g_rq_pool.completed_workers = 0;
    g_rq_pool.epoch++;
    pthread_cond_broadcast(&g_rq_pool.cv_work);
    pthread_mutex_unlock(&g_rq_pool.mu);

    /* Calling thread executes the final stripe. */
    for (size_t c = active; c < n_chunks; c += (active + 1)) {
        fn(ctx, c);
    }

    pthread_mutex_lock(&g_rq_pool.mu);
    while (g_rq_pool.completed_workers < active) {
        pthread_cond_wait(&g_rq_pool.cv_done, &g_rq_pool.mu);
    }
    pthread_mutex_unlock(&g_rq_pool.mu);
}

#endif /* __APPLE__ */

/* ============================================================================
 * Kernel 1: 6-DOF Robotics Forward Kinematics Batch (Standard DH chain)
 *
 * Fixed 6-DOF articulated arm link twist angles (UR5-style):
 *   alpha = { +pi/2, 0, 0, +pi/2, -pi/2, 0 }
 *   cos(alpha) = { 0, 1, 1, 0, 0, 1 }
 *   sin(alpha) = { 1, 0, 0, 1, -1, 0 }
 * ============================================================================ */

static const float k_dh_ca[6] = { 0.0f, 1.0f, 1.0f, 0.0f,  0.0f, 1.0f };
static const float k_dh_sa[6] = { 1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f };

static void phase_robo_fk6_scalar_range(
    const float * const s[6],
    const float * const c[6],
    const float a[6],
    const float d[6],
    float *ex,
    float *ey,
    float *ez,
    float *zx,
    float *zy,
    float *zz,
    size_t start,
    size_t end
) {
    for (size_t i = start; i < end; ++i) {
        float r00 = 1.0f, r01 = 0.0f, r02 = 0.0f, p0 = 0.0f;
        float r10 = 0.0f, r11 = 1.0f, r12 = 0.0f, p1 = 0.0f;
        float r20 = 0.0f, r21 = 0.0f, r22 = 1.0f, p2 = 0.0f;

        for (int j = 0; j < 6; ++j) {
            float sj = s[j][i];
            float cj = c[j][i];
            float aj = a[j];
            float dj = d[j];
            float caj = k_dh_ca[j];
            float saj = k_dh_sa[j];

            float t00 = cj;
            float t01 = -sj * caj;
            float t02 =  sj * saj;
            float t03 =  aj * cj;

            float t10 = sj;
            float t11 =  cj * caj;
            float t12 = -cj * saj;
            float t13 =  aj * sj;

            float t21 = saj;
            float t22 = caj;
            float t23 = dj;

            float np0 = p0 + r00 * t03 + r01 * t13 + r02 * t23;
            float np1 = p1 + r10 * t03 + r11 * t13 + r12 * t23;
            float np2 = p2 + r20 * t03 + r21 * t13 + r22 * t23;

            float nr00 = r00 * t00 + r01 * t10;
            float nr01 = r00 * t01 + r01 * t11 + r02 * t21;
            float nr02 = r00 * t02 + r01 * t12 + r02 * t22;

            float nr10 = r10 * t00 + r11 * t10;
            float nr11 = r10 * t01 + r11 * t11 + r12 * t21;
            float nr12 = r10 * t02 + r11 * t12 + r12 * t22;

            float nr20 = r20 * t00 + r21 * t10;
            float nr21 = r20 * t01 + r21 * t11 + r22 * t21;
            float nr22 = r20 * t02 + r21 * t12 + r22 * t22;

            r00 = nr00; r01 = nr01; r02 = nr02; p0 = np0;
            r10 = nr10; r11 = nr11; r12 = nr12; p1 = np1;
            r20 = nr20; r21 = nr21; r22 = nr22; p2 = np2;
        }

        ex[i] = p0; ey[i] = p1; ez[i] = p2;
        zx[i] = r02; zy[i] = r12; zz[i] = r22;
    }
}

void phase_robo_fk6_batch_scalar(
    const float * const s[6],
    const float * const c[6],
    const float a[6],
    const float d[6],
    float *ex,
    float *ey,
    float *ez,
    float *zx,
    float *zy,
    float *zz,
    size_t n
) {
    if (n == 0 || !s || !c || !a || !d || !ex || !ey || !ez || !zx || !zy || !zz) {
        return;
    }
    phase_robo_fk6_scalar_range(s, c, a, d, ex, ey, ez, zx, zy, zz, 0, n);
}

typedef struct {
    const float * const *s;
    const float * const *c;
    const float *a;
    const float *d;
    float *ex, *ey, *ez;
    float *zx, *zy, *zz;
    size_t n;
    size_t chunk_size;
} fk6_ctx_t;

static void phase_robo_fk6_simd_range(
    const float * const s[6],
    const float * const c[6],
    const float a[6],
    const float d[6],
    float *ex,
    float *ey,
    float *ez,
    float *zx,
    float *zy,
    float *zz,
    size_t start,
    size_t end
) {
    size_t i = start;

#if defined(PHASE_RQ_ISA_AVX512)
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one  = _mm512_set1_ps(1.0f);
    for (; i + 16 <= end; i += 16) {
        __m512 r00 = one,  r01 = zero, r02 = zero, p0 = zero;
        __m512 r10 = zero, r11 = one,  r12 = zero, p1 = zero;
        __m512 r20 = zero, r21 = zero, r22 = one,  p2 = zero;

        for (int j = 0; j < 6; ++j) {
            __m512 sj  = _mm512_loadu_ps(s[j] + i);
            __m512 cj  = _mm512_loadu_ps(c[j] + i);
            __m512 aj  = _mm512_set1_ps(a[j]);
            __m512 dj  = _mm512_set1_ps(d[j]);
            __m512 caj = _mm512_set1_ps(k_dh_ca[j]);
            __m512 saj = _mm512_set1_ps(k_dh_sa[j]);

            __m512 nsj = _mm512_sub_ps(zero, sj);
            __m512 ncj = _mm512_sub_ps(zero, cj);

            __m512 t01 = _mm512_mul_ps(nsj, caj);
            __m512 t02 = _mm512_mul_ps(sj, saj);
            __m512 t03 = _mm512_mul_ps(aj, cj);

            __m512 t11 = _mm512_mul_ps(cj, caj);
            __m512 t12 = _mm512_mul_ps(ncj, saj);
            __m512 t13 = _mm512_mul_ps(aj, sj);

            __m512 np0 = _mm512_fmadd_ps(r02, dj, _mm512_fmadd_ps(r01, t13, _mm512_fmadd_ps(r00, t03, p0)));
            __m512 np1 = _mm512_fmadd_ps(r12, dj, _mm512_fmadd_ps(r11, t13, _mm512_fmadd_ps(r10, t03, p1)));
            __m512 np2 = _mm512_fmadd_ps(r22, dj, _mm512_fmadd_ps(r21, t13, _mm512_fmadd_ps(r20, t03, p2)));

            __m512 nr00 = _mm512_fmadd_ps(r01, sj, _mm512_mul_ps(r00, cj));
            __m512 nr01 = _mm512_fmadd_ps(r02, saj, _mm512_fmadd_ps(r01, t11, _mm512_mul_ps(r00, t01)));
            __m512 nr02 = _mm512_fmadd_ps(r02, caj, _mm512_fmadd_ps(r01, t12, _mm512_mul_ps(r00, t02)));

            __m512 nr10 = _mm512_fmadd_ps(r11, sj, _mm512_mul_ps(r10, cj));
            __m512 nr11 = _mm512_fmadd_ps(r12, saj, _mm512_fmadd_ps(r11, t11, _mm512_mul_ps(r10, t01)));
            __m512 nr12 = _mm512_fmadd_ps(r12, caj, _mm512_fmadd_ps(r11, t12, _mm512_mul_ps(r10, t02)));

            __m512 nr20 = _mm512_fmadd_ps(r21, sj, _mm512_mul_ps(r20, cj));
            __m512 nr21 = _mm512_fmadd_ps(r22, saj, _mm512_fmadd_ps(r21, t11, _mm512_mul_ps(r20, t01)));
            __m512 nr22 = _mm512_fmadd_ps(r22, caj, _mm512_fmadd_ps(r21, t12, _mm512_mul_ps(r20, t02)));

            r00 = nr00; r01 = nr01; r02 = nr02; p0 = np0;
            r10 = nr10; r11 = nr11; r12 = nr12; p1 = np1;
            r20 = nr20; r21 = nr21; r22 = nr22; p2 = np2;
        }

        _mm512_storeu_ps(ex + i, p0);
        _mm512_storeu_ps(ey + i, p1);
        _mm512_storeu_ps(ez + i, p2);
        _mm512_storeu_ps(zx + i, r02);
        _mm512_storeu_ps(zy + i, r12);
        _mm512_storeu_ps(zz + i, r22);
    }
#elif defined(PHASE_RQ_ISA_AVX2)
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one  = _mm256_set1_ps(1.0f);
    for (; i + 8 <= end; i += 8) {
        __m256 r00 = one,  r01 = zero, r02 = zero, p0 = zero;
        __m256 r10 = zero, r11 = one,  r12 = zero, p1 = zero;
        __m256 r20 = zero, r21 = zero, r22 = one,  p2 = zero;

        for (int j = 0; j < 6; ++j) {
            __m256 sj  = _mm256_loadu_ps(s[j] + i);
            __m256 cj  = _mm256_loadu_ps(c[j] + i);
            __m256 aj  = _mm256_set1_ps(a[j]);
            __m256 dj  = _mm256_set1_ps(d[j]);
            __m256 caj = _mm256_set1_ps(k_dh_ca[j]);
            __m256 saj = _mm256_set1_ps(k_dh_sa[j]);

            __m256 t01 = _mm256_mul_ps(_mm256_sub_ps(zero, sj), caj);
            __m256 t02 = _mm256_mul_ps(sj, saj);
            __m256 t03 = _mm256_mul_ps(aj, cj);
            __m256 t11 = _mm256_mul_ps(cj, caj);
            __m256 t12 = _mm256_mul_ps(_mm256_sub_ps(zero, cj), saj);
            __m256 t13 = _mm256_mul_ps(aj, sj);

#if defined(__FMA__)
            {
                __m256 np0  = _mm256_fmadd_ps(r02, dj,  _mm256_fmadd_ps(r01, t13, _mm256_fmadd_ps(r00, t03, p0)));
                __m256 nr00 = _mm256_fmadd_ps(r01, sj,  _mm256_mul_ps(r00, cj));
                __m256 nr01 = _mm256_fmadd_ps(r02, saj, _mm256_fmadd_ps(r01, t11, _mm256_mul_ps(r00, t01)));
                __m256 nr02 = _mm256_fmadd_ps(r02, caj, _mm256_fmadd_ps(r01, t12, _mm256_mul_ps(r00, t02)));
                r00 = nr00; r01 = nr01; r02 = nr02; p0 = np0;
            }
            {
                __m256 np1  = _mm256_fmadd_ps(r12, dj,  _mm256_fmadd_ps(r11, t13, _mm256_fmadd_ps(r10, t03, p1)));
                __m256 nr10 = _mm256_fmadd_ps(r11, sj,  _mm256_mul_ps(r10, cj));
                __m256 nr11 = _mm256_fmadd_ps(r12, saj, _mm256_fmadd_ps(r11, t11, _mm256_mul_ps(r10, t01)));
                __m256 nr12 = _mm256_fmadd_ps(r12, caj, _mm256_fmadd_ps(r11, t12, _mm256_mul_ps(r10, t02)));
                r10 = nr10; r11 = nr11; r12 = nr12; p1 = np1;
            }
            {
                __m256 np2  = _mm256_fmadd_ps(r22, dj,  _mm256_fmadd_ps(r21, t13, _mm256_fmadd_ps(r20, t03, p2)));
                __m256 nr20 = _mm256_fmadd_ps(r21, sj,  _mm256_mul_ps(r20, cj));
                __m256 nr21 = _mm256_fmadd_ps(r22, saj, _mm256_fmadd_ps(r21, t11, _mm256_mul_ps(r20, t01)));
                __m256 nr22 = _mm256_fmadd_ps(r22, caj, _mm256_fmadd_ps(r21, t12, _mm256_mul_ps(r20, t02)));
                r20 = nr20; r21 = nr21; r22 = nr22; p2 = np2;
            }
#else
            {
                __m256 np0  = _mm256_add_ps(p0, _mm256_add_ps(_mm256_mul_ps(r00, t03), _mm256_add_ps(_mm256_mul_ps(r01, t13), _mm256_mul_ps(r02, dj))));
                __m256 nr00 = _mm256_add_ps(_mm256_mul_ps(r00, cj), _mm256_mul_ps(r01, sj));
                __m256 nr01 = _mm256_add_ps(_mm256_mul_ps(r00, t01), _mm256_add_ps(_mm256_mul_ps(r01, t11), _mm256_mul_ps(r02, saj)));
                __m256 nr02 = _mm256_add_ps(_mm256_mul_ps(r00, t02), _mm256_add_ps(_mm256_mul_ps(r01, t12), _mm256_mul_ps(r02, caj)));
                r00 = nr00; r01 = nr01; r02 = nr02; p0 = np0;
            }
            {
                __m256 np1  = _mm256_add_ps(p1, _mm256_add_ps(_mm256_mul_ps(r10, t03), _mm256_add_ps(_mm256_mul_ps(r11, t13), _mm256_mul_ps(r12, dj))));
                __m256 nr10 = _mm256_add_ps(_mm256_mul_ps(r10, cj), _mm256_mul_ps(r11, sj));
                __m256 nr11 = _mm256_add_ps(_mm256_mul_ps(r10, t01), _mm256_add_ps(_mm256_mul_ps(r11, t11), _mm256_mul_ps(r12, saj)));
                __m256 nr12 = _mm256_add_ps(_mm256_mul_ps(r10, t02), _mm256_add_ps(_mm256_mul_ps(r11, t12), _mm256_mul_ps(r12, caj)));
                r10 = nr10; r11 = nr11; r12 = nr12; p1 = np1;
            }
            {
                __m256 np2  = _mm256_add_ps(p2, _mm256_add_ps(_mm256_mul_ps(r20, t03), _mm256_add_ps(_mm256_mul_ps(r21, t13), _mm256_mul_ps(r22, dj))));
                __m256 nr20 = _mm256_add_ps(_mm256_mul_ps(r20, cj), _mm256_mul_ps(r21, sj));
                __m256 nr21 = _mm256_add_ps(_mm256_mul_ps(r20, t01), _mm256_add_ps(_mm256_mul_ps(r21, t11), _mm256_mul_ps(r22, saj)));
                __m256 nr22 = _mm256_add_ps(_mm256_mul_ps(r20, t02), _mm256_add_ps(_mm256_mul_ps(r21, t12), _mm256_mul_ps(r22, caj)));
                r20 = nr20; r21 = nr21; r22 = nr22; p2 = np2;
            }
#endif
        }

        _mm256_storeu_ps(ex + i, p0);
        _mm256_storeu_ps(ey + i, p1);
        _mm256_storeu_ps(ez + i, p2);
        _mm256_storeu_ps(zx + i, r02);
        _mm256_storeu_ps(zy + i, r12);
        _mm256_storeu_ps(zz + i, r22);
    }
#elif defined(PHASE_RQ_ISA_NEON)
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    for (; i + 4 <= end; i += 4) {
        float32x4_t r00 = one,  r01 = zero, r02 = zero, p0 = zero;
        float32x4_t r10 = zero, r11 = one,  r12 = zero, p1 = zero;
        float32x4_t r20 = zero, r21 = zero, r22 = one,  p2 = zero;

        for (int j = 0; j < 6; ++j) {
            float32x4_t sj  = vld1q_f32(s[j] + i);
            float32x4_t cj  = vld1q_f32(c[j] + i);
            float32x4_t aj  = vdupq_n_f32(a[j]);
            float32x4_t dj  = vdupq_n_f32(d[j]);
            float32x4_t caj = vdupq_n_f32(k_dh_ca[j]);
            float32x4_t saj = vdupq_n_f32(k_dh_sa[j]);

            float32x4_t t01 = vmulq_f32(vnegq_f32(sj), caj);
            float32x4_t t02 = vmulq_f32(sj, saj);
            float32x4_t t03 = vmulq_f32(aj, cj);

            float32x4_t t11 = vmulq_f32(cj, caj);
            float32x4_t t12 = vmulq_f32(vnegq_f32(cj), saj);
            float32x4_t t13 = vmulq_f32(aj, sj);

            float32x4_t np0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(p0, r00, t03), r01, t13), r02, dj);
            float32x4_t np1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(p1, r10, t03), r11, t13), r12, dj);
            float32x4_t np2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(p2, r20, t03), r21, t13), r22, dj);

            float32x4_t nr00 = vfmaq_f32(vmulq_f32(r00, cj), r01, sj);
            float32x4_t nr01 = vfmaq_f32(vfmaq_f32(vmulq_f32(r00, t01), r01, t11), r02, saj);
            float32x4_t nr02 = vfmaq_f32(vfmaq_f32(vmulq_f32(r00, t02), r01, t12), r02, caj);

            float32x4_t nr10 = vfmaq_f32(vmulq_f32(r10, cj), r11, sj);
            float32x4_t nr11 = vfmaq_f32(vfmaq_f32(vmulq_f32(r10, t01), r11, t11), r12, saj);
            float32x4_t nr12 = vfmaq_f32(vfmaq_f32(vmulq_f32(r10, t02), r11, t12), r12, caj);

            float32x4_t nr20 = vfmaq_f32(vmulq_f32(r20, cj), r21, sj);
            float32x4_t nr21 = vfmaq_f32(vfmaq_f32(vmulq_f32(r20, t01), r21, t11), r22, saj);
            float32x4_t nr22 = vfmaq_f32(vfmaq_f32(vmulq_f32(r20, t02), r21, t12), r22, caj);

            r00 = nr00; r01 = nr01; r02 = nr02; p0 = np0;
            r10 = nr10; r11 = nr11; r12 = nr12; p1 = np1;
            r20 = nr20; r21 = nr21; r22 = nr22; p2 = np2;
        }

        vst1q_f32(ex + i, p0);
        vst1q_f32(ey + i, p1);
        vst1q_f32(ez + i, p2);
        vst1q_f32(zx + i, r02);
        vst1q_f32(zy + i, r12);
        vst1q_f32(zz + i, r22);
    }
#endif

    if (i < end) {
        phase_robo_fk6_scalar_range(s, c, a, d, ex, ey, ez, zx, zy, zz, i, end);
    }
}

static void phase_robo_fk6_worker(void *vctx, size_t chunk_idx) {
    fk6_ctx_t *ctx = (fk6_ctx_t *)vctx;
    size_t start = chunk_idx * ctx->chunk_size;
    size_t end = start + ctx->chunk_size;
    if (end > ctx->n) {
        end = ctx->n;
    }
    phase_robo_fk6_simd_range(ctx->s, ctx->c, ctx->a, ctx->d,
                              ctx->ex, ctx->ey, ctx->ez,
                              ctx->zx, ctx->zy, ctx->zz,
                              start, end);
}

void phase_robo_fk6_batch_f32(
    const float * const s[6],
    const float * const c[6],
    const float a[6],
    const float d[6],
    float *ex,
    float *ey,
    float *ez,
    float *zx,
    float *zy,
    float *zz,
    size_t n
) {
    if (n == 0 || !s || !c || !a || !d || !ex || !ey || !ez || !zx || !zy || !zz) {
        return;
    }
    if (n < 2048) {
        phase_robo_fk6_simd_range(s, c, a, d, ex, ey, ez, zx, zy, zz, 0, n);
        return;
    }
    size_t chunk_size = 1024;
    size_t n_chunks = (n + chunk_size - 1) / chunk_size;
    fk6_ctx_t ctx = { s, c, a, d, ex, ey, ez, zx, zy, zz, n, chunk_size };
    phase_rq_parallel_for(n_chunks, phase_robo_fk6_worker, &ctx);
}

/* ============================================================================
 * Kernel 2: Quantum Statevector 1-Qubit General Unitary Gate (in-place, f64)
 * ============================================================================ */

void phase_quant_u2_scalar(
    double *re,
    double *im,
    uint32_t num_qubits,
    uint32_t target_q,
    double u00_r,
    double u00_i,
    double u01_r,
    double u01_i,
    double u10_r,
    double u10_i,
    double u11_r,
    double u11_i
) {
    if (!re || !im || num_qubits == 0 || target_q >= num_qubits || num_qubits >= 63) {
        return;
    }
    size_t n = (size_t)1 << num_qubits;
    size_t stride = (size_t)1 << target_q;
    size_t step = stride << 1;

    for (size_t base = 0; base < n; base += step) {
        for (size_t k = 0; k < stride; ++k) {
            size_t i0 = base + k;
            size_t i1 = i0 + stride;
            double ar = re[i0], ai = im[i0];
            double br = re[i1], bi = im[i1];

            re[i0] = (u00_r * ar - u00_i * ai) + (u01_r * br - u01_i * bi);
            im[i0] = (u00_r * ai + u00_i * ar) + (u01_r * bi + u01_i * br);
            re[i1] = (u10_r * ar - u10_i * ai) + (u11_r * br - u11_i * bi);
            im[i1] = (u10_r * ai + u10_i * ar) + (u11_r * bi + u11_i * br);
        }
    }
}

typedef struct {
    double *re;
    double *im;
    size_t n;
    size_t stride;
    size_t chunk_size;
    size_t chunks_per_block;
    double u00_r, u00_i;
    double u01_r, u01_i;
    double u10_r, u10_i;
    double u11_r, u11_i;
} quant_u2_ctx_t;

static void phase_quant_u2_q0_range(const quant_u2_ctx_t *ctx, size_t pair_start, size_t pair_end) {
    double *re = ctx->re;
    double *im = ctx->im;
    size_t p = pair_start;

#if defined(PHASE_RQ_ISA_AVX512)
    const __m512d vu00r = _mm512_set1_pd(ctx->u00_r);
    const __m512d vu00i = _mm512_set1_pd(ctx->u00_i);
    const __m512d vu01r = _mm512_set1_pd(ctx->u01_r);
    const __m512d vu01i = _mm512_set1_pd(ctx->u01_i);
    const __m512d vu10r = _mm512_set1_pd(ctx->u10_r);
    const __m512d vu10i = _mm512_set1_pd(ctx->u10_i);
    const __m512d vu11r = _mm512_set1_pd(ctx->u11_r);
    const __m512d vu11i = _mm512_set1_pd(ctx->u11_i);

    const __m512i idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_odd  = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    const __m512i idx_lo   = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
    const __m512i idx_hi   = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);

    for (; p + 8 <= pair_end; p += 8) {
        size_t idx = p << 1;
        __m512d r0 = _mm512_loadu_pd(re + idx);
        __m512d r1 = _mm512_loadu_pd(re + idx + 8);
        __m512d i0 = _mm512_loadu_pd(im + idx);
        __m512d i1 = _mm512_loadu_pd(im + idx + 8);

        __m512d ar = _mm512_permutex2var_pd(r0, idx_even, r1);
        __m512d br = _mm512_permutex2var_pd(r0, idx_odd,  r1);
        __m512d ai = _mm512_permutex2var_pd(i0, idx_even, i1);
        __m512d bi = _mm512_permutex2var_pd(i0, idx_odd,  i1);

        __m512d nar = _mm512_add_pd(
            _mm512_fmsub_pd(vu00r, ar, _mm512_mul_pd(vu00i, ai)),
            _mm512_fmsub_pd(vu01r, br, _mm512_mul_pd(vu01i, bi)));
        __m512d nai = _mm512_add_pd(
            _mm512_fmadd_pd(vu00r, ai, _mm512_mul_pd(vu00i, ar)),
            _mm512_fmadd_pd(vu01r, bi, _mm512_mul_pd(vu01i, br)));
        __m512d nbr = _mm512_add_pd(
            _mm512_fmsub_pd(vu10r, ar, _mm512_mul_pd(vu10i, ai)),
            _mm512_fmsub_pd(vu11r, br, _mm512_mul_pd(vu11i, bi)));
        __m512d nbi = _mm512_add_pd(
            _mm512_fmadd_pd(vu10r, ai, _mm512_mul_pd(vu10i, ar)),
            _mm512_fmadd_pd(vu11r, bi, _mm512_mul_pd(vu11i, br)));

        _mm512_storeu_pd(re + idx,     _mm512_permutex2var_pd(nar, idx_lo, nbr));
        _mm512_storeu_pd(re + idx + 8, _mm512_permutex2var_pd(nar, idx_hi, nbr));
        _mm512_storeu_pd(im + idx,     _mm512_permutex2var_pd(nai, idx_lo, nbi));
        _mm512_storeu_pd(im + idx + 8, _mm512_permutex2var_pd(nai, idx_hi, nbi));
    }
#elif defined(PHASE_RQ_ISA_AVX2)
    const __m256d vu00r = _mm256_set1_pd(ctx->u00_r);
    const __m256d vu00i = _mm256_set1_pd(ctx->u00_i);
    const __m256d vu01r = _mm256_set1_pd(ctx->u01_r);
    const __m256d vu01i = _mm256_set1_pd(ctx->u01_i);
    const __m256d vu10r = _mm256_set1_pd(ctx->u10_r);
    const __m256d vu10i = _mm256_set1_pd(ctx->u10_i);
    const __m256d vu11r = _mm256_set1_pd(ctx->u11_r);
    const __m256d vu11i = _mm256_set1_pd(ctx->u11_i);

    for (; p + 4 <= pair_end; p += 4) {
        size_t idx = p << 1;
        __m256d r0 = _mm256_loadu_pd(re + idx);
        __m256d r1 = _mm256_loadu_pd(re + idx + 4);
        __m256d i0 = _mm256_loadu_pd(im + idx);
        __m256d i1 = _mm256_loadu_pd(im + idx + 4);

        __m256d ar = _mm256_permute4x64_pd(_mm256_unpacklo_pd(r0, r1), 0xD8);
        __m256d br = _mm256_permute4x64_pd(_mm256_unpackhi_pd(r0, r1), 0xD8);
        __m256d ai = _mm256_permute4x64_pd(_mm256_unpacklo_pd(i0, i1), 0xD8);
        __m256d bi = _mm256_permute4x64_pd(_mm256_unpackhi_pd(i0, i1), 0xD8);

#if defined(__FMA__)
        __m256d nar = _mm256_add_pd(
            _mm256_fmsub_pd(vu00r, ar, _mm256_mul_pd(vu00i, ai)),
            _mm256_fmsub_pd(vu01r, br, _mm256_mul_pd(vu01i, bi)));
        __m256d nai = _mm256_add_pd(
            _mm256_fmadd_pd(vu00r, ai, _mm256_mul_pd(vu00i, ar)),
            _mm256_fmadd_pd(vu01r, bi, _mm256_mul_pd(vu01i, br)));
        __m256d nbr = _mm256_add_pd(
            _mm256_fmsub_pd(vu10r, ar, _mm256_mul_pd(vu10i, ai)),
            _mm256_fmsub_pd(vu11r, br, _mm256_mul_pd(vu11i, bi)));
        __m256d nbi = _mm256_add_pd(
            _mm256_fmadd_pd(vu10r, ai, _mm256_mul_pd(vu10i, ar)),
            _mm256_fmadd_pd(vu11r, bi, _mm256_mul_pd(vu11i, br)));
#else
        __m256d nar = _mm256_add_pd(
            _mm256_sub_pd(_mm256_mul_pd(vu00r, ar), _mm256_mul_pd(vu00i, ai)),
            _mm256_sub_pd(_mm256_mul_pd(vu01r, br), _mm256_mul_pd(vu01i, bi)));
        __m256d nai = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vu00r, ai), _mm256_mul_pd(vu00i, ar)),
            _mm256_add_pd(_mm256_mul_pd(vu01r, bi), _mm256_mul_pd(vu01i, br)));
        __m256d nbr = _mm256_add_pd(
            _mm256_sub_pd(_mm256_mul_pd(vu10r, ar), _mm256_mul_pd(vu10i, ai)),
            _mm256_sub_pd(_mm256_mul_pd(vu11r, br), _mm256_mul_pd(vu11i, bi)));
        __m256d nbi = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vu10r, ai), _mm256_mul_pd(vu10i, ar)),
            _mm256_add_pd(_mm256_mul_pd(vu11r, bi), _mm256_mul_pd(vu11i, br)));
#endif

        __m256d par = _mm256_permute4x64_pd(nar, 0xD8);
        __m256d pbr = _mm256_permute4x64_pd(nbr, 0xD8);
        __m256d pai = _mm256_permute4x64_pd(nai, 0xD8);
        __m256d pbi = _mm256_permute4x64_pd(nbi, 0xD8);

        _mm256_storeu_pd(re + idx,     _mm256_unpacklo_pd(par, pbr));
        _mm256_storeu_pd(re + idx + 4, _mm256_unpackhi_pd(par, pbr));
        _mm256_storeu_pd(im + idx,     _mm256_unpacklo_pd(pai, pbi));
        _mm256_storeu_pd(im + idx + 4, _mm256_unpackhi_pd(pai, pbi));
    }
#elif defined(PHASE_RQ_ISA_NEON) && defined(__aarch64__)
    const float64x2_t vu00r = vdupq_n_f64(ctx->u00_r);
    const float64x2_t vu00i = vdupq_n_f64(ctx->u00_i);
    const float64x2_t vu01r = vdupq_n_f64(ctx->u01_r);
    const float64x2_t vu01i = vdupq_n_f64(ctx->u01_i);
    const float64x2_t vu10r = vdupq_n_f64(ctx->u10_r);
    const float64x2_t vu10i = vdupq_n_f64(ctx->u10_i);
    const float64x2_t vu11r = vdupq_n_f64(ctx->u11_r);
    const float64x2_t vu11i = vdupq_n_f64(ctx->u11_i);

    for (; p + 2 <= pair_end; p += 2) {
        size_t idx = p << 1;
        float64x2x2_t rr = vld2q_f64(re + idx);
        float64x2x2_t ii = vld2q_f64(im + idx);
        float64x2_t ar = rr.val[0], br = rr.val[1];
        float64x2_t ai = ii.val[0], bi = ii.val[1];

        float64x2x2_t out_r, out_i;
        out_r.val[0] = vaddq_f64(vsubq_f64(vmulq_f64(vu00r, ar), vmulq_f64(vu00i, ai)),
                                 vsubq_f64(vmulq_f64(vu01r, br), vmulq_f64(vu01i, bi)));
        out_i.val[0] = vaddq_f64(vaddq_f64(vmulq_f64(vu00r, ai), vmulq_f64(vu00i, ar)),
                                 vaddq_f64(vmulq_f64(vu01r, bi), vmulq_f64(vu01i, br)));
        out_r.val[1] = vaddq_f64(vsubq_f64(vmulq_f64(vu10r, ar), vmulq_f64(vu10i, ai)),
                                 vsubq_f64(vmulq_f64(vu11r, br), vmulq_f64(vu11i, bi)));
        out_i.val[1] = vaddq_f64(vaddq_f64(vmulq_f64(vu10r, ai), vmulq_f64(vu10i, ar)),
                                 vaddq_f64(vmulq_f64(vu11r, bi), vmulq_f64(vu11i, br)));
        vst2q_f64(re + idx, out_r);
        vst2q_f64(im + idx, out_i);
    }
#endif

    for (; p < pair_end; ++p) {
        size_t i0 = p << 1;
        size_t i1 = i0 + 1;
        double ar = re[i0], ai = im[i0];
        double br = re[i1], bi = im[i1];
        re[i0] = (ctx->u00_r * ar - ctx->u00_i * ai) + (ctx->u01_r * br - ctx->u01_i * bi);
        im[i0] = (ctx->u00_r * ai + ctx->u00_i * ar) + (ctx->u01_r * bi + ctx->u01_i * br);
        re[i1] = (ctx->u10_r * ar - ctx->u10_i * ai) + (ctx->u11_r * br - ctx->u11_i * bi);
        im[i1] = (ctx->u10_r * ai + ctx->u10_i * ar) + (ctx->u11_r * bi + ctx->u11_i * br);
    }
}

static void phase_quant_u2_contig_range(
    const quant_u2_ctx_t *ctx,
    size_t i0_base,
    size_t i1_base,
    size_t len
) {
    double *re = ctx->re;
    double *im = ctx->im;
    size_t k = 0;

#if defined(PHASE_RQ_ISA_AVX512)
    const __m512d vu00r = _mm512_set1_pd(ctx->u00_r);
    const __m512d vu00i = _mm512_set1_pd(ctx->u00_i);
    const __m512d vu01r = _mm512_set1_pd(ctx->u01_r);
    const __m512d vu01i = _mm512_set1_pd(ctx->u01_i);
    const __m512d vu10r = _mm512_set1_pd(ctx->u10_r);
    const __m512d vu10i = _mm512_set1_pd(ctx->u10_i);
    const __m512d vu11r = _mm512_set1_pd(ctx->u11_r);
    const __m512d vu11i = _mm512_set1_pd(ctx->u11_i);

    for (; k + 8 <= len; k += 8) {
        __m512d ar = _mm512_loadu_pd(re + i0_base + k);
        __m512d ai = _mm512_loadu_pd(im + i0_base + k);
        __m512d br = _mm512_loadu_pd(re + i1_base + k);
        __m512d bi = _mm512_loadu_pd(im + i1_base + k);

        __m512d nar = _mm512_add_pd(
            _mm512_fmsub_pd(vu00r, ar, _mm512_mul_pd(vu00i, ai)),
            _mm512_fmsub_pd(vu01r, br, _mm512_mul_pd(vu01i, bi)));
        __m512d nai = _mm512_add_pd(
            _mm512_fmadd_pd(vu00r, ai, _mm512_mul_pd(vu00i, ar)),
            _mm512_fmadd_pd(vu01r, bi, _mm512_mul_pd(vu01i, br)));
        __m512d nbr = _mm512_add_pd(
            _mm512_fmsub_pd(vu10r, ar, _mm512_mul_pd(vu10i, ai)),
            _mm512_fmsub_pd(vu11r, br, _mm512_mul_pd(vu11i, bi)));
        __m512d nbi = _mm512_add_pd(
            _mm512_fmadd_pd(vu10r, ai, _mm512_mul_pd(vu10i, ar)),
            _mm512_fmadd_pd(vu11r, bi, _mm512_mul_pd(vu11i, br)));

        _mm512_storeu_pd(re + i0_base + k, nar);
        _mm512_storeu_pd(im + i0_base + k, nai);
        _mm512_storeu_pd(re + i1_base + k, nbr);
        _mm512_storeu_pd(im + i1_base + k, nbi);
    }
#elif defined(PHASE_RQ_ISA_AVX2)
    const __m256d vu00r = _mm256_set1_pd(ctx->u00_r);
    const __m256d vu00i = _mm256_set1_pd(ctx->u00_i);
    const __m256d vu01r = _mm256_set1_pd(ctx->u01_r);
    const __m256d vu01i = _mm256_set1_pd(ctx->u01_i);
    const __m256d vu10r = _mm256_set1_pd(ctx->u10_r);
    const __m256d vu10i = _mm256_set1_pd(ctx->u10_i);
    const __m256d vu11r = _mm256_set1_pd(ctx->u11_r);
    const __m256d vu11i = _mm256_set1_pd(ctx->u11_i);

    for (; k + 4 <= len; k += 4) {
        __m256d ar = _mm256_loadu_pd(re + i0_base + k);
        __m256d ai = _mm256_loadu_pd(im + i0_base + k);
        __m256d br = _mm256_loadu_pd(re + i1_base + k);
        __m256d bi = _mm256_loadu_pd(im + i1_base + k);

#if defined(__FMA__)
        __m256d nar = _mm256_add_pd(
            _mm256_fmsub_pd(vu00r, ar, _mm256_mul_pd(vu00i, ai)),
            _mm256_fmsub_pd(vu01r, br, _mm256_mul_pd(vu01i, bi)));
        __m256d nai = _mm256_add_pd(
            _mm256_fmadd_pd(vu00r, ai, _mm256_mul_pd(vu00i, ar)),
            _mm256_fmadd_pd(vu01r, bi, _mm256_mul_pd(vu01i, br)));
        __m256d nbr = _mm256_add_pd(
            _mm256_fmsub_pd(vu10r, ar, _mm256_mul_pd(vu10i, ai)),
            _mm256_fmsub_pd(vu11r, br, _mm256_mul_pd(vu11i, bi)));
        __m256d nbi = _mm256_add_pd(
            _mm256_fmadd_pd(vu10r, ai, _mm256_mul_pd(vu10i, ar)),
            _mm256_fmadd_pd(vu11r, bi, _mm256_mul_pd(vu11i, br)));
#else
        __m256d nar = _mm256_add_pd(
            _mm256_sub_pd(_mm256_mul_pd(vu00r, ar), _mm256_mul_pd(vu00i, ai)),
            _mm256_sub_pd(_mm256_mul_pd(vu01r, br), _mm256_mul_pd(vu01i, bi)));
        __m256d nai = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vu00r, ai), _mm256_mul_pd(vu00i, ar)),
            _mm256_add_pd(_mm256_mul_pd(vu01r, bi), _mm256_mul_pd(vu01i, br)));
        __m256d nbr = _mm256_add_pd(
            _mm256_sub_pd(_mm256_mul_pd(vu10r, ar), _mm256_mul_pd(vu10i, ai)),
            _mm256_sub_pd(_mm256_mul_pd(vu11r, br), _mm256_mul_pd(vu11i, bi)));
        __m256d nbi = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vu10r, ai), _mm256_mul_pd(vu10i, ar)),
            _mm256_add_pd(_mm256_mul_pd(vu11r, bi), _mm256_mul_pd(vu11i, br)));
#endif

        _mm256_storeu_pd(re + i0_base + k, nar);
        _mm256_storeu_pd(im + i0_base + k, nai);
        _mm256_storeu_pd(re + i1_base + k, nbr);
        _mm256_storeu_pd(im + i1_base + k, nbi);
    }
#elif defined(PHASE_RQ_ISA_NEON) && defined(__aarch64__)
    const float64x2_t vu00r = vdupq_n_f64(ctx->u00_r);
    const float64x2_t vu00i = vdupq_n_f64(ctx->u00_i);
    const float64x2_t vu01r = vdupq_n_f64(ctx->u01_r);
    const float64x2_t vu01i = vdupq_n_f64(ctx->u01_i);
    const float64x2_t vu10r = vdupq_n_f64(ctx->u10_r);
    const float64x2_t vu10i = vdupq_n_f64(ctx->u10_i);
    const float64x2_t vu11r = vdupq_n_f64(ctx->u11_r);
    const float64x2_t vu11i = vdupq_n_f64(ctx->u11_i);

    for (; k + 2 <= len; k += 2) {
        float64x2_t ar = vld1q_f64(re + i0_base + k);
        float64x2_t ai = vld1q_f64(im + i0_base + k);
        float64x2_t br = vld1q_f64(re + i1_base + k);
        float64x2_t bi = vld1q_f64(im + i1_base + k);

        float64x2_t nar = vaddq_f64(vsubq_f64(vmulq_f64(vu00r, ar), vmulq_f64(vu00i, ai)),
                                    vsubq_f64(vmulq_f64(vu01r, br), vmulq_f64(vu01i, bi)));
        float64x2_t nai = vaddq_f64(vaddq_f64(vmulq_f64(vu00r, ai), vmulq_f64(vu00i, ar)),
                                    vaddq_f64(vmulq_f64(vu01r, bi), vmulq_f64(vu01i, br)));
        float64x2_t nbr = vaddq_f64(vsubq_f64(vmulq_f64(vu10r, ar), vmulq_f64(vu10i, ai)),
                                    vsubq_f64(vmulq_f64(vu11r, br), vmulq_f64(vu11i, bi)));
        float64x2_t nbi = vaddq_f64(vaddq_f64(vmulq_f64(vu10r, ai), vmulq_f64(vu10i, ar)),
                                    vaddq_f64(vmulq_f64(vu11r, bi), vmulq_f64(vu11i, br)));

        vst1q_f64(re + i0_base + k, nar);
        vst1q_f64(im + i0_base + k, nai);
        vst1q_f64(re + i1_base + k, nbr);
        vst1q_f64(im + i1_base + k, nbi);
    }
#endif

    for (; k < len; ++k) {
        size_t i0 = i0_base + k;
        size_t i1 = i1_base + k;
        double ar = re[i0], ai = im[i0];
        double br = re[i1], bi = im[i1];
        re[i0] = (ctx->u00_r * ar - ctx->u00_i * ai) + (ctx->u01_r * br - ctx->u01_i * bi);
        im[i0] = (ctx->u00_r * ai + ctx->u00_i * ar) + (ctx->u01_r * bi + ctx->u01_i * br);
        re[i1] = (ctx->u10_r * ar - ctx->u10_i * ai) + (ctx->u11_r * br - ctx->u11_i * bi);
        im[i1] = (ctx->u10_r * ai + ctx->u10_i * ar) + (ctx->u11_r * bi + ctx->u11_i * br);
    }
}

static void phase_quant_u2_q0_worker(void *vctx, size_t chunk_idx) {
    const quant_u2_ctx_t *ctx = (const quant_u2_ctx_t *)vctx;
    size_t half_n = ctx->n >> 1;
    size_t p0 = chunk_idx * ctx->chunk_size;
    size_t p1 = p0 + ctx->chunk_size;
    if (p1 > half_n) {
        p1 = half_n;
    }
    phase_quant_u2_q0_range(ctx, p0, p1);
}

static void phase_quant_u2_block_worker(void *vctx, size_t chunk_idx) {
    const quant_u2_ctx_t *ctx = (const quant_u2_ctx_t *)vctx;
    size_t stride = ctx->stride;
    size_t step = stride << 1;

    if (ctx->chunks_per_block > 1) {
        size_t b = chunk_idx / ctx->chunks_per_block;
        size_t sub = chunk_idx % ctx->chunks_per_block;
        size_t k0 = sub * ctx->chunk_size;
        size_t len = ctx->chunk_size;
        if (k0 + len > stride) {
            len = stride - k0;
        }
        size_t base = b * step;
        phase_quant_u2_contig_range(ctx, base + k0, base + stride + k0, len);
    } else {
        size_t b0 = chunk_idx * ctx->chunk_size;
        size_t n_blocks = ctx->n / step;
        size_t b1 = b0 + ctx->chunk_size;
        if (b1 > n_blocks) {
            b1 = n_blocks;
        }
        for (size_t b = b0; b < b1; ++b) {
            size_t base = b * step;
            phase_quant_u2_contig_range(ctx, base, base + stride, stride);
        }
    }
}

void phase_quant_u2_f64(
    double *re,
    double *im,
    uint32_t num_qubits,
    uint32_t target_q,
    double u00_r,
    double u00_i,
    double u01_r,
    double u01_i,
    double u10_r,
    double u10_i,
    double u11_r,
    double u11_i
) {
    if (!re || !im || num_qubits == 0 || target_q >= num_qubits || num_qubits >= 63) {
        return;
    }
    size_t n = (size_t)1 << num_qubits;
    size_t half_n = n >> 1;
    size_t stride = (size_t)1 << target_q;

    quant_u2_ctx_t ctx = {
        re, im, n, stride, 0, 1,
        u00_r, u00_i, u01_r, u01_i,
        u10_r, u10_i, u11_r, u11_i
    };

    if (target_q == 0) {
        if (half_n < 8192) {
            phase_quant_u2_q0_range(&ctx, 0, half_n);
            return;
        }
        ctx.chunk_size = 4096;
        size_t n_chunks = (half_n + ctx.chunk_size - 1) / ctx.chunk_size;
        phase_rq_parallel_for(n_chunks, phase_quant_u2_q0_worker, &ctx);
        return;
    }

    size_t step = stride << 1;
    size_t n_blocks = n / step;

    if (half_n < 8192) {
        for (size_t base = 0; base < n; base += step) {
            phase_quant_u2_contig_range(&ctx, base, base + stride, stride);
        }
        return;
    }

    if (stride >= 4096) {
        ctx.chunk_size = 4096;
        ctx.chunks_per_block = (stride + ctx.chunk_size - 1) / ctx.chunk_size;
        size_t n_chunks = n_blocks * ctx.chunks_per_block;
        phase_rq_parallel_for(n_chunks, phase_quant_u2_block_worker, &ctx);
    } else {
        size_t target_pairs_per_chunk = 4096;
        size_t blocks_per_chunk = target_pairs_per_chunk / stride;
        if (blocks_per_chunk == 0) {
            blocks_per_chunk = 1;
        }
        ctx.chunk_size = blocks_per_chunk;
        ctx.chunks_per_block = 1;
        size_t n_chunks = (n_blocks + blocks_per_chunk - 1) / blocks_per_chunk;
        phase_rq_parallel_for(n_chunks, phase_quant_u2_block_worker, &ctx);
    }
}

/* ============================================================================
 * Kernel 3: 2D 5-Point Scientific/Medical Heat-Diffusion Stencil (FTCS)
 * ============================================================================ */

void phase_sci_stencil2d_scalar(
    const float *u,
    float *out,
    size_t width,
    size_t height,
    float alpha
) {
    if (!u || !out || width == 0 || height == 0) {
        return;
    }
    if (width < 3 || height < 3) {
        memcpy(out, u, width * height * sizeof(float));
        return;
    }
    /* Copy top and bottom boundary rows. */
    memcpy(out, u, width * sizeof(float));
    memcpy(out + (height - 1) * width, u + (height - 1) * width, width * sizeof(float));

    for (size_t y = 1; y < height - 1; ++y) {
        const float *row_u = u + (y - 1) * width;
        const float *row_c = u + y * width;
        const float *row_d = u + (y + 1) * width;
        float *row_o = out + y * width;

        row_o[0] = row_c[0];
        for (size_t x = 1; x < width - 1; ++x) {
            float lap = row_c[x - 1] + row_c[x + 1] + row_u[x] + row_d[x] - 4.0f * row_c[x];
            row_o[x] = row_c[x] + alpha * lap;
        }
        row_o[width - 1] = row_c[width - 1];
    }
}

typedef struct {
    const float *u;
    float *out;
    size_t width;
    size_t height;
    float alpha;
    size_t rows_per_chunk;
} stencil2d_ctx_t;

static void phase_sci_stencil2d_rows(
    const float *u,
    float *out,
    size_t width,
    size_t y_start,
    size_t y_end,
    float alpha
) {
    const size_t x_end = width - 1;
#if defined(PHASE_RQ_ISA_AVX512)
    const __m512 valpha = _mm512_set1_ps(alpha);
    const __m512 vneg4  = _mm512_set1_ps(-4.0f);
#elif defined(PHASE_RQ_ISA_AVX2)
    const __m256 valpha = _mm256_set1_ps(alpha);
    const __m256 vneg4  = _mm256_set1_ps(-4.0f);
#elif defined(PHASE_RQ_ISA_NEON)
    const float32x4_t valpha = vdupq_n_f32(alpha);
    const float32x4_t vneg4  = vdupq_n_f32(-4.0f);
#endif

    for (size_t y = y_start; y < y_end; ++y) {
        const float *row_u = u + (y - 1) * width;
        const float *row_c = u + y * width;
        const float *row_d = u + (y + 1) * width;
        float *row_o = out + y * width;

        row_o[0] = row_c[0];
        size_t x = 1;

#if defined(PHASE_RQ_ISA_AVX512)
        for (; x + 16 <= x_end; x += 16) {
            __m512 vc = _mm512_loadu_ps(row_c + x);
            __m512 vl = _mm512_loadu_ps(row_c + x - 1);
            __m512 vr = _mm512_loadu_ps(row_c + x + 1);
            __m512 vu = _mm512_loadu_ps(row_u + x);
            __m512 vd = _mm512_loadu_ps(row_d + x);
            __m512 sum = _mm512_add_ps(_mm512_add_ps(vl, vr), _mm512_add_ps(vu, vd));
            __m512 lap = _mm512_fmadd_ps(vneg4, vc, sum);
            _mm512_storeu_ps(row_o + x, _mm512_fmadd_ps(valpha, lap, vc));
        }
#elif defined(PHASE_RQ_ISA_AVX2)
        for (; x + 8 <= x_end; x += 8) {
            __m256 vc = _mm256_loadu_ps(row_c + x);
            __m256 vl = _mm256_loadu_ps(row_c + x - 1);
            __m256 vr = _mm256_loadu_ps(row_c + x + 1);
            __m256 vu = _mm256_loadu_ps(row_u + x);
            __m256 vd = _mm256_loadu_ps(row_d + x);
            __m256 sum = _mm256_add_ps(_mm256_add_ps(vl, vr), _mm256_add_ps(vu, vd));
#if defined(__FMA__)
            __m256 lap = _mm256_fmadd_ps(vneg4, vc, sum);
            _mm256_storeu_ps(row_o + x, _mm256_fmadd_ps(valpha, lap, vc));
#else
            __m256 lap = _mm256_add_ps(sum, _mm256_mul_ps(vneg4, vc));
            _mm256_storeu_ps(row_o + x, _mm256_add_ps(vc, _mm256_mul_ps(valpha, lap)));
#endif
        }
#elif defined(PHASE_RQ_ISA_NEON)
        for (; x + 4 <= x_end; x += 4) {
            float32x4_t vc = vld1q_f32(row_c + x);
            float32x4_t vl = vld1q_f32(row_c + x - 1);
            float32x4_t vr = vld1q_f32(row_c + x + 1);
            float32x4_t vu = vld1q_f32(row_u + x);
            float32x4_t vd = vld1q_f32(row_d + x);
            float32x4_t sum = vaddq_f32(vaddq_f32(vl, vr), vaddq_f32(vu, vd));
            float32x4_t lap = vfmaq_f32(sum, vneg4, vc);
            vst1q_f32(row_o + x, vfmaq_f32(vc, valpha, lap));
        }
#endif

        for (; x < x_end; ++x) {
            float lap = row_c[x - 1] + row_c[x + 1] + row_u[x] + row_d[x] - 4.0f * row_c[x];
            row_o[x] = row_c[x] + alpha * lap;
        }
        row_o[x_end] = row_c[x_end];
    }
}

static void phase_sci_stencil2d_worker(void *vctx, size_t chunk_idx) {
    const stencil2d_ctx_t *ctx = (const stencil2d_ctx_t *)vctx;
    size_t y_start = 1 + chunk_idx * ctx->rows_per_chunk;
    size_t y_end = y_start + ctx->rows_per_chunk;
    if (y_end > ctx->height - 1) {
        y_end = ctx->height - 1;
    }
    phase_sci_stencil2d_rows(ctx->u, ctx->out, ctx->width, y_start, y_end, ctx->alpha);
}

void phase_sci_stencil2d_f32(
    const float *u,
    float *out,
    size_t width,
    size_t height,
    float alpha
) {
    if (!u || !out || width == 0 || height == 0) {
        return;
    }
    if (width < 3 || height < 3) {
        memcpy(out, u, width * height * sizeof(float));
        return;
    }

    memcpy(out, u, width * sizeof(float));
    memcpy(out + (height - 1) * width, u + (height - 1) * width, width * sizeof(float));

    size_t interior_rows = height - 2;
    size_t total_cells = width * interior_rows;
    if (total_cells < 16384 || interior_rows < 2) {
        phase_sci_stencil2d_rows(u, out, width, 1, height - 1, alpha);
        return;
    }

    size_t rows_per_chunk = 32;
    size_t n_chunks = (interior_rows + rows_per_chunk - 1) / rows_per_chunk;
    stencil2d_ctx_t ctx = { u, out, width, height, alpha, rows_per_chunk };
    phase_rq_parallel_for(n_chunks, phase_sci_stencil2d_worker, &ctx);
}
