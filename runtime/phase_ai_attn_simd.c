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

#include "phase_ai_attn_simd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PHASE_AI_ISA_NEON 1
#define PHASE_AI_ISA_NAME "ARM64-NEON"
#elif defined(__AVX512F__)
#include <immintrin.h>
#define PHASE_AI_ISA_AVX512 1
#define PHASE_AI_ISA_NAME "AVX-512F"
#elif defined(__AVX2__)
#include <immintrin.h>
#define PHASE_AI_ISA_AVX2 1
#define PHASE_AI_ISA_NAME "AVX2"
#else
#define PHASE_AI_ISA_SCALAR 1
#define PHASE_AI_ISA_NAME "SCALAR"
#endif

#define PHASE_AI_MAX_THREADS 64u
#define PHASE_AI_STACK_HEAD_DIM 256u
#define PHASE_AI_SDPA_Q_BLOCK 16u

const char *phase_ai_attn_isa_name(void) {
    return PHASE_AI_ISA_NAME;
}

size_t phase_ai_attn_default_threads(void) {
    size_t n = 1u;
#ifdef __APPLE__
    int ncpu = 0;
    size_t sz = sizeof(ncpu);
    if (sysctlbyname("hw.logicalcpu", &ncpu, &sz, NULL, 0) == 0 && ncpu > 0) {
        n = (size_t)ncpu;
    }
#else
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0) {
        n = (size_t)ncpu;
    }
#endif
    if (n < 1u) {
        n = 1u;
    }
    if (n > PHASE_AI_MAX_THREADS) {
        n = PHASE_AI_MAX_THREADS;
    }
    return n;
}

/* ============================================================================
 * Portable Parallel-For Dispatch
 *   - macOS: GCD dispatch_apply_f
 *   - Linux/POSIX: clean pthread worker pool with atexit teardown
 * ============================================================================ */

typedef void (*phase_ai_range_fn)(size_t start, size_t end, void *ctx);

#ifdef __APPLE__

typedef struct {
    size_t count;
    size_t num_workers;
    phase_ai_range_fn fn;
    void *ctx;
} phase_ai_gcd_ctx_t;

static void phase_ai_gcd_trampoline(void *arg, size_t worker_id) {
    phase_ai_gcd_ctx_t *g = (phase_ai_gcd_ctx_t *)arg;
    size_t base = g->count / g->num_workers;
    size_t rem = g->count % g->num_workers;
    size_t start = worker_id * base + (worker_id < rem ? worker_id : rem);
    size_t end = start + base + (worker_id < rem ? 1u : 0u);
    if (start < end) {
        g->fn(start, end, g->ctx);
    }
}

static void phase_ai_parallel_for(size_t count, phase_ai_range_fn fn, void *ctx) {
    if (count == 0u) {
        return;
    }
    size_t workers = phase_ai_attn_default_threads();
    if (workers > count) {
        workers = count;
    }
    if (workers <= 1u) {
        fn(0u, count, ctx);
        return;
    }
    phase_ai_gcd_ctx_t g;
    g.count = count;
    g.num_workers = workers;
    g.fn = fn;
    g.ctx = ctx;
    dispatch_apply_f(
        workers,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &g,
        phase_ai_gcd_trampoline
    );
}

#else /* Linux / POSIX */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t threads[PHASE_AI_MAX_THREADS];
    size_t num_workers;       /* total workers including calling thread */
    size_t num_bg_threads;    /* num_workers - 1 */
    size_t epoch;
    size_t active_remaining;
    int shutdown;
    int initialized;
    size_t job_count;
    phase_ai_range_fn job_fn;
    void *job_ctx;
} phase_ai_pool_t;

static phase_ai_pool_t g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .num_workers = 1u,
    .num_bg_threads = 0u,
    .epoch = 0u,
    .active_remaining = 0u,
    .shutdown = 0,
    .initialized = 0,
    .job_count = 0u,
    .job_fn = NULL,
    .job_ctx = NULL
};

static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;

typedef struct {
    size_t worker_id;
} phase_ai_worker_arg_t;

static phase_ai_worker_arg_t g_worker_args[PHASE_AI_MAX_THREADS];

static void phase_ai_run_slice(size_t worker_id, size_t workers, size_t count, phase_ai_range_fn fn, void *ctx) {
    size_t base = count / workers;
    size_t rem = count % workers;
    size_t start = worker_id * base + (worker_id < rem ? worker_id : rem);
    size_t end = start + base + (worker_id < rem ? 1u : 0u);
    if (start < end) {
        fn(start, end, ctx);
    }
}

static void *phase_ai_worker_main(void *arg) {
    size_t worker_id = ((phase_ai_worker_arg_t *)arg)->worker_id;
    size_t seen_epoch = 0u;

    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.shutdown && g_pool.epoch == seen_epoch) {
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
        }
        if (g_pool.shutdown) {
            pthread_mutex_unlock(&g_pool.mu);
            break;
        }
        seen_epoch = g_pool.epoch;
        size_t count = g_pool.job_count;
        size_t workers = g_pool.num_workers;
        phase_ai_range_fn fn = g_pool.job_fn;
        void *ctx = g_pool.job_ctx;
        pthread_mutex_unlock(&g_pool.mu);

        if (fn != NULL && workers > 0u) {
            phase_ai_run_slice(worker_id, workers, count, fn, ctx);
        }

        pthread_mutex_lock(&g_pool.mu);
        if (g_pool.active_remaining > 0u) {
            g_pool.active_remaining--;
            if (g_pool.active_remaining == 0u) {
                pthread_cond_signal(&g_pool.cv_done);
            }
        }
        pthread_mutex_unlock(&g_pool.mu);
    }
    return NULL;
}

static void phase_ai_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool.mu);
    if (!g_pool.initialized || g_pool.shutdown) {
        pthread_mutex_unlock(&g_pool.mu);
        return;
    }
    g_pool.shutdown = 1;
    size_t n_bg = g_pool.num_bg_threads;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    for (size_t i = 0u; i < n_bg; i++) {
        pthread_join(g_pool.threads[i], NULL);
    }
}

static void phase_ai_pool_init(void) {
    size_t n = phase_ai_attn_default_threads();
    g_pool.num_workers = n;
    g_pool.num_bg_threads = (n > 1u) ? (n - 1u) : 0u;
    size_t created = 0u;
    for (size_t i = 0u; i < g_pool.num_bg_threads; i++) {
        g_worker_args[i].worker_id = i + 1u;
        if (pthread_create(&g_pool.threads[created], NULL, phase_ai_worker_main, &g_worker_args[i]) == 0) {
            created++;
        } else {
            break;
        }
    }
    g_pool.num_bg_threads = created;
    g_pool.num_workers = created + 1u;
    g_pool.initialized = 1;
    atexit(phase_ai_pool_shutdown);
}

static void phase_ai_parallel_for(size_t count, phase_ai_range_fn fn, void *ctx) {
    if (count == 0u) {
        return;
    }
    pthread_once(&g_pool_once, phase_ai_pool_init);

    if (g_pool.num_bg_threads == 0u || count <= 1u) {
        fn(0u, count, ctx);
        return;
    }

    size_t workers = g_pool.num_workers;
    if (workers > count) {
        workers = count;
    }
    if (workers <= 1u) {
        fn(0u, count, ctx);
        return;
    }

    pthread_mutex_lock(&g_pool.mu);
    if (g_pool.shutdown) {
        pthread_mutex_unlock(&g_pool.mu);
        fn(0u, count, ctx);
        return;
    }
    g_pool.job_count = count;
    g_pool.job_fn = fn;
    g_pool.job_ctx = ctx;
    g_pool.active_remaining = g_pool.num_bg_threads;
    g_pool.epoch++;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    /* Calling thread acts as worker 0 */
    phase_ai_run_slice(0u, g_pool.num_workers, count, fn, ctx);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.active_remaining > 0u) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    g_pool.job_fn = NULL;
    g_pool.job_ctx = NULL;
    pthread_mutex_unlock(&g_pool.mu);
}

#endif /* __APPLE__ */

/* ============================================================================
 * SIMD Micro-Kernels
 * ============================================================================ */

static inline float simd_sum_sq_f32(const float *x, size_t n) {
    size_t i = 0u;
    float sum = 0.0f;

#if defined(PHASE_AI_ISA_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        float32x4_t v0 = vld1q_f32(x + i);
        float32x4_t v1 = vld1q_f32(x + i + 4u);
        acc0 = vmlaq_f32(acc0, v0, v0);
        acc1 = vmlaq_f32(acc1, v1, v1);
    }
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v0 = vld1q_f32(x + i);
        acc0 = vmlaq_f32(acc0, v0, v0);
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));

#elif defined(PHASE_AI_ISA_AVX512)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32u <= n; i += 32u) {
        __m512 v0 = _mm512_loadu_ps(x + i);
        __m512 v1 = _mm512_loadu_ps(x + i + 16u);
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
    }
    for (; i + 16u <= n; i += 16u) {
        __m512 v0 = _mm512_loadu_ps(x + i);
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
    }
    sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));

#elif defined(PHASE_AI_ISA_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        __m256 v1 = _mm256_loadu_ps(x + i + 8u);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    for (; i + 8u <= n; i += 8u) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    sum = _mm_cvtss_f32(s1);
#endif

    for (; i < n; i++) {
        sum += x[i] * x[i];
    }
    return sum;
}

static inline void simd_rmsnorm_apply_f32(const float *x, const float *weight, float *out, size_t n, float inv_rms) {
    size_t i = 0u;

#if defined(PHASE_AI_ISA_NEON)
    float32x4_t vinv = vdupq_n_f32(inv_rms);
    for (; i + 8u <= n; i += 8u) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t w0 = vld1q_f32(weight + i);
        float32x4_t x1 = vld1q_f32(x + i + 4u);
        float32x4_t w1 = vld1q_f32(weight + i + 4u);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(x0, vinv), w0));
        vst1q_f32(out + i + 4u, vmulq_f32(vmulq_f32(x1, vinv), w1));
    }
    for (; i + 4u <= n; i += 4u) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t w0 = vld1q_f32(weight + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(x0, vinv), w0));
    }

#elif defined(PHASE_AI_ISA_AVX512)
    __m512 vinv = _mm512_set1_ps(inv_rms);
    for (; i + 32u <= n; i += 32u) {
        __m512 x0 = _mm512_loadu_ps(x + i);
        __m512 w0 = _mm512_loadu_ps(weight + i);
        __m512 x1 = _mm512_loadu_ps(x + i + 16u);
        __m512 w1 = _mm512_loadu_ps(weight + i + 16u);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(x0, vinv), w0));
        _mm512_storeu_ps(out + i + 16u, _mm512_mul_ps(_mm512_mul_ps(x1, vinv), w1));
    }
    for (; i + 16u <= n; i += 16u) {
        __m512 x0 = _mm512_loadu_ps(x + i);
        __m512 w0 = _mm512_loadu_ps(weight + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(x0, vinv), w0));
    }

#elif defined(PHASE_AI_ISA_AVX2)
    __m256 vinv = _mm256_set1_ps(inv_rms);
    for (; i + 16u <= n; i += 16u) {
        __m256 x0 = _mm256_loadu_ps(x + i);
        __m256 w0 = _mm256_loadu_ps(weight + i);
        __m256 x1 = _mm256_loadu_ps(x + i + 8u);
        __m256 w1 = _mm256_loadu_ps(weight + i + 8u);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(x0, vinv), w0));
        _mm256_storeu_ps(out + i + 8u, _mm256_mul_ps(_mm256_mul_ps(x1, vinv), w1));
    }
    for (; i + 8u <= n; i += 8u) {
        __m256 x0 = _mm256_loadu_ps(x + i);
        __m256 w0 = _mm256_loadu_ps(weight + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(x0, vinv), w0));
    }
#endif

    for (; i < n; i++) {
        out[i] = (x[i] * inv_rms) * weight[i];
    }
}

static inline float simd_dot_f32(const float *a, const float *b, size_t n) {
    size_t i = 0u;
    float sum = 0.0f;

#if defined(PHASE_AI_ISA_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    for (; i + 4u <= n; i += 4u) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));

#elif defined(PHASE_AI_ISA_AVX512)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32u <= n; i += 32u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u), acc1);
    }
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));

#elif defined(PHASE_AI_ISA_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    sum = _mm_cvtss_f32(s1);
#endif

    for (; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline void simd_scale_add_f32(float *acc, const float *v, float rescale, size_t n) {
    /* acc[i] = acc[i] * rescale + v[i] */
    size_t i = 0u;

#if defined(PHASE_AI_ISA_NEON)
    float32x4_t vr = vdupq_n_f32(rescale);
    for (; i + 8u <= n; i += 8u) {
        float32x4_t a0 = vld1q_f32(acc + i);
        float32x4_t a1 = vld1q_f32(acc + i + 4u);
        vst1q_f32(acc + i, vmlaq_f32(vld1q_f32(v + i), a0, vr));
        vst1q_f32(acc + i + 4u, vmlaq_f32(vld1q_f32(v + i + 4u), a1, vr));
    }
    for (; i + 4u <= n; i += 4u) {
        float32x4_t a0 = vld1q_f32(acc + i);
        vst1q_f32(acc + i, vmlaq_f32(vld1q_f32(v + i), a0, vr));
    }

#elif defined(PHASE_AI_ISA_AVX512)
    __m512 vr = _mm512_set1_ps(rescale);
    for (; i + 32u <= n; i += 32u) {
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(_mm512_loadu_ps(acc + i), vr, _mm512_loadu_ps(v + i)));
        _mm512_storeu_ps(acc + i + 16u, _mm512_fmadd_ps(_mm512_loadu_ps(acc + i + 16u), vr, _mm512_loadu_ps(v + i + 16u)));
    }
    for (; i + 16u <= n; i += 16u) {
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(_mm512_loadu_ps(acc + i), vr, _mm512_loadu_ps(v + i)));
    }

#elif defined(PHASE_AI_ISA_AVX2)
    __m256 vr = _mm256_set1_ps(rescale);
    for (; i + 16u <= n; i += 16u) {
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(_mm256_loadu_ps(acc + i), vr, _mm256_loadu_ps(v + i)));
        _mm256_storeu_ps(acc + i + 8u, _mm256_fmadd_ps(_mm256_loadu_ps(acc + i + 8u), vr, _mm256_loadu_ps(v + i + 8u)));
    }
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(_mm256_loadu_ps(acc + i), vr, _mm256_loadu_ps(v + i)));
    }
#endif

    for (; i < n; i++) {
        acc[i] = acc[i] * rescale + v[i];
    }
}

static inline void simd_axpy_f32(float *acc, const float *v, float w, size_t n) {
    /* acc[i] += w * v[i] */
    size_t i = 0u;

#if defined(PHASE_AI_ISA_NEON)
    float32x4_t vw = vdupq_n_f32(w);
    for (; i + 8u <= n; i += 8u) {
        vst1q_f32(acc + i, vmlaq_f32(vld1q_f32(acc + i), vld1q_f32(v + i), vw));
        vst1q_f32(acc + i + 4u, vmlaq_f32(vld1q_f32(acc + i + 4u), vld1q_f32(v + i + 4u), vw));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(acc + i, vmlaq_f32(vld1q_f32(acc + i), vld1q_f32(v + i), vw));
    }

#elif defined(PHASE_AI_ISA_AVX512)
    __m512 vw = _mm512_set1_ps(w);
    for (; i + 32u <= n; i += 32u) {
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(_mm512_loadu_ps(v + i), vw, _mm512_loadu_ps(acc + i)));
        _mm512_storeu_ps(acc + i + 16u, _mm512_fmadd_ps(_mm512_loadu_ps(v + i + 16u), vw, _mm512_loadu_ps(acc + i + 16u)));
    }
    for (; i + 16u <= n; i += 16u) {
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(_mm512_loadu_ps(v + i), vw, _mm512_loadu_ps(acc + i)));
    }

#elif defined(PHASE_AI_ISA_AVX2)
    __m256 vw = _mm256_set1_ps(w);
    for (; i + 16u <= n; i += 16u) {
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(_mm256_loadu_ps(v + i), vw, _mm256_loadu_ps(acc + i)));
        _mm256_storeu_ps(acc + i + 8u, _mm256_fmadd_ps(_mm256_loadu_ps(v + i + 8u), vw, _mm256_loadu_ps(acc + i + 8u)));
    }
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(_mm256_loadu_ps(v + i), vw, _mm256_loadu_ps(acc + i)));
    }
#endif

    for (; i < n; i++) {
        acc[i] += w * v[i];
    }
}

static inline void simd_scale_store_f32(const float *acc, float *out, float scale, size_t n) {
    size_t i = 0u;

#if defined(PHASE_AI_ISA_NEON)
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 8u <= n; i += 8u) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(acc + i), vs));
        vst1q_f32(out + i + 4u, vmulq_f32(vld1q_f32(acc + i + 4u), vs));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(acc + i), vs));
    }

#elif defined(PHASE_AI_ISA_AVX512)
    __m512 vs = _mm512_set1_ps(scale);
    for (; i + 32u <= n; i += 32u) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(acc + i), vs));
        _mm512_storeu_ps(out + i + 16u, _mm512_mul_ps(_mm512_loadu_ps(acc + i + 16u), vs));
    }
    for (; i + 16u <= n; i += 16u) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(acc + i), vs));
    }

#elif defined(PHASE_AI_ISA_AVX2)
    __m256 vs = _mm256_set1_ps(scale);
    for (; i + 16u <= n; i += 16u) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(acc + i), vs));
        _mm256_storeu_ps(out + i + 8u, _mm256_mul_ps(_mm256_loadu_ps(acc + i + 8u), vs));
    }
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(acc + i), vs));
    }
#endif

    for (; i < n; i++) {
        out[i] = acc[i] * scale;
    }
}

static inline void simd_rope_vec_f32(
    const float *x,
    const float *cos_row,
    const float *sin_row,
    float *out,
    size_t head_dim
) {
    size_t half = head_dim / 2u;
    size_t p = 0u;

#if defined(PHASE_AI_ISA_NEON)
    for (; p + 4u <= half; p += 4u) {
        float32x4x2_t pair = vld2q_f32(x + 2u * p);
        float32x4_t c = vld1q_f32(cos_row + p);
        float32x4_t s = vld1q_f32(sin_row + p);
        float32x4x2_t res;
        res.val[0] = vmlsq_f32(vmulq_f32(pair.val[0], c), pair.val[1], s);
        res.val[1] = vmlaq_f32(vmulq_f32(pair.val[1], c), pair.val[0], s);
        vst2q_f32(out + 2u * p, res);
    }

#elif defined(PHASE_AI_ISA_AVX512)
    const __m512i dup_idx = _mm512_set_epi32(
        7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0
    );
    for (; p + 8u <= half; p += 8u) {
        __m512 vx = _mm512_loadu_ps(x + 2u * p);
        __m512 vx_swap = _mm512_permute_ps(vx, 0xB1);
        __m512 vc = _mm512_permutexvar_ps(dup_idx, _mm512_castps256_ps512(_mm256_loadu_ps(cos_row + p)));
        __m512 vs = _mm512_permutexvar_ps(dup_idx, _mm512_castps256_ps512(_mm256_loadu_ps(sin_row + p)));
        /* even: vx[0]*c - vx[1]*s ; odd: vx[1]*c + vx[0]*s */
        __m512 vres = _mm512_fmaddsub_ps(vx, vc, _mm512_mul_ps(vx_swap, vs));
        _mm512_storeu_ps(out + 2u * p, vres);
    }

#elif defined(PHASE_AI_ISA_AVX2)
    const __m256i dup_idx = _mm256_set_epi32(3, 3, 2, 2, 1, 1, 0, 0);
    for (; p + 4u <= half; p += 4u) {
        __m256 vx = _mm256_loadu_ps(x + 2u * p);
        __m256 vx_swap = _mm256_permute_ps(vx, 0xB1);
        __m256 vc = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(cos_row + p)), dup_idx);
        __m256 vs = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(sin_row + p)), dup_idx);
        __m256 vres = _mm256_fmaddsub_ps(vx, vc, _mm256_mul_ps(vx_swap, vs));
        _mm256_storeu_ps(out + 2u * p, vres);
    }
#endif

    for (; p < half; p++) {
        float x0 = x[2u * p];
        float x1 = x[2u * p + 1u];
        float c = cos_row[p];
        float s = sin_row[p];
        out[2u * p] = x0 * c - x1 * s;
        out[2u * p + 1u] = x0 * s + x1 * c;
    }
    if ((head_dim & 1u) != 0u) {
        out[head_dim - 1u] = x[head_dim - 1u];
    }
}

/* ============================================================================
 * Kernel 1: Fused RMSNorm
 * ============================================================================ */

void phase_ai_rmsnorm_scalar(
    const float *x,
    const float *weight,
    float *out,
    size_t batch_size,
    size_t dim,
    float eps
) {
    if (batch_size == 0u || dim == 0u) {
        return;
    }
    float inv_dim = 1.0f / (float)dim;
    for (size_t b = 0u; b < batch_size; b++) {
        const float *x_row = x + b * dim;
        float *o_row = out + b * dim;
        float ss = 0.0f;
        for (size_t i = 0u; i < dim; i++) {
            float v = x_row[i];
            ss += v * v;
        }
        float inv_rms = 1.0f / sqrtf(ss * inv_dim + eps);
        for (size_t i = 0u; i < dim; i++) {
            o_row[i] = (x_row[i] * inv_rms) * weight[i];
        }
    }
}

typedef struct {
    const float *x;
    const float *weight;
    float *out;
    size_t dim;
    float inv_dim;
    float eps;
} phase_ai_rmsnorm_ctx_t;

static void phase_ai_rmsnorm_range(size_t start, size_t end, void *arg) {
    const phase_ai_rmsnorm_ctx_t *c = (const phase_ai_rmsnorm_ctx_t *)arg;
    size_t dim = c->dim;
    for (size_t b = start; b < end; b++) {
        const float *x_row = c->x + b * dim;
        float *o_row = c->out + b * dim;
        float ss = simd_sum_sq_f32(x_row, dim);
        float inv_rms = 1.0f / sqrtf(ss * c->inv_dim + c->eps);
        simd_rmsnorm_apply_f32(x_row, c->weight, o_row, dim, inv_rms);
    }
}

void phase_ai_rmsnorm_f32(
    const float *x,
    const float *weight,
    float *out,
    size_t batch_size,
    size_t dim,
    float eps
) {
    if (batch_size == 0u || dim == 0u) {
        return;
    }
    phase_ai_rmsnorm_ctx_t ctx;
    ctx.x = x;
    ctx.weight = weight;
    ctx.out = out;
    ctx.dim = dim;
    ctx.inv_dim = 1.0f / (float)dim;
    ctx.eps = eps;

    if (batch_size >= 64u && batch_size * dim >= 65536u) {
        phase_ai_parallel_for(batch_size, phase_ai_rmsnorm_range, &ctx);
    } else {
        phase_ai_rmsnorm_range(0u, batch_size, &ctx);
    }
}

/* ============================================================================
 * Kernel 2: Rotary Position Embedding (RoPE)
 * ============================================================================ */

void phase_ai_rope_scalar(
    const float *x,
    const float *cos_table,
    const float *sin_table,
    float *out,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim
) {
    if (seq_len == 0u || num_heads == 0u || head_dim == 0u) {
        return;
    }
    size_t half = head_dim / 2u;
    for (size_t pos = 0u; pos < seq_len; pos++) {
        const float *c_row = cos_table + pos * half;
        const float *s_row = sin_table + pos * half;
        for (size_t h = 0u; h < num_heads; h++) {
            size_t off = (pos * num_heads + h) * head_dim;
            const float *xh = x + off;
            float *oh = out + off;
            for (size_t p = 0u; p < half; p++) {
                float x0 = xh[2u * p];
                float x1 = xh[2u * p + 1u];
                float c = c_row[p];
                float s = s_row[p];
                oh[2u * p] = x0 * c - x1 * s;
                oh[2u * p + 1u] = x0 * s + x1 * c;
            }
            if ((head_dim & 1u) != 0u) {
                oh[head_dim - 1u] = xh[head_dim - 1u];
            }
        }
    }
}

typedef struct {
    const float *x;
    const float *cos_table;
    const float *sin_table;
    float *out;
    size_t num_heads;
    size_t head_dim;
    size_t half;
} phase_ai_rope_ctx_t;

static void phase_ai_rope_range(size_t start, size_t end, void *arg) {
    const phase_ai_rope_ctx_t *c = (const phase_ai_rope_ctx_t *)arg;
    size_t num_heads = c->num_heads;
    size_t head_dim = c->head_dim;
    size_t half = c->half;
#if defined(PHASE_AI_ISA_AVX512) || defined(PHASE_AI_ISA_AVX2)
#if defined(_MSC_VER)
    __declspec(align(64)) float c_dup[PHASE_AI_STACK_HEAD_DIM];
    __declspec(align(64)) float s_dup[PHASE_AI_STACK_HEAD_DIM];
#else
    float c_dup[PHASE_AI_STACK_HEAD_DIM] __attribute__((aligned(64)));
    float s_dup[PHASE_AI_STACK_HEAD_DIM] __attribute__((aligned(64)));
#endif
#endif

    for (size_t pos = start; pos < end; pos++) {
        const float *c_row = c->cos_table + pos * half;
        const float *s_row = c->sin_table + pos * half;
        size_t pos_off = pos * num_heads * head_dim;

#if defined(PHASE_AI_ISA_AVX512) || defined(PHASE_AI_ISA_AVX2)
        if (head_dim <= PHASE_AI_STACK_HEAD_DIM) {
            for (size_t p = 0u; p < half; p++) {
                float cv = c_row[p];
                float sv = s_row[p];
                c_dup[2u * p] = cv;
                c_dup[2u * p + 1u] = cv;
                s_dup[2u * p] = sv;
                s_dup[2u * p + 1u] = sv;
            }
            for (size_t h = 0u; h < num_heads; h++) {
                size_t off = pos_off + h * head_dim;
                const float *xh = c->x + off;
                float *oh = c->out + off;
                size_t p = 0u;
#if defined(PHASE_AI_ISA_AVX512)
                for (; p + 8u <= half; p += 8u) {
                    size_t idx = 2u * p;
                    __m512 vx = _mm512_loadu_ps(xh + idx);
                    __m512 vx_swap = _mm512_permute_ps(vx, 0xB1);
                    __m512 vc = _mm512_load_ps(c_dup + idx);
                    __m512 vs = _mm512_load_ps(s_dup + idx);
                    _mm512_storeu_ps(oh + idx, _mm512_fmaddsub_ps(vx, vc, _mm512_mul_ps(vx_swap, vs)));
                }
#else
                for (; p + 4u <= half; p += 4u) {
                    size_t idx = 2u * p;
                    __m256 vx = _mm256_loadu_ps(xh + idx);
                    __m256 vx_swap = _mm256_permute_ps(vx, 0xB1);
                    __m256 vc = _mm256_load_ps(c_dup + idx);
                    __m256 vs = _mm256_load_ps(s_dup + idx);
                    _mm256_storeu_ps(oh + idx, _mm256_fmaddsub_ps(vx, vc, _mm256_mul_ps(vx_swap, vs)));
                }
#endif
                for (; p < half; p++) {
                    float x0 = xh[2u * p];
                    float x1 = xh[2u * p + 1u];
                    float cv = c_row[p];
                    float sv = s_row[p];
                    oh[2u * p] = x0 * cv - x1 * sv;
                    oh[2u * p + 1u] = x0 * sv + x1 * cv;
                }
                if ((head_dim & 1u) != 0u) {
                    oh[head_dim - 1u] = xh[head_dim - 1u];
                }
            }
            continue;
        }
#endif

        for (size_t h = 0u; h < num_heads; h++) {
            size_t off = pos_off + h * head_dim;
            simd_rope_vec_f32(c->x + off, c_row, s_row, c->out + off, head_dim);
        }
    }
}

void phase_ai_rope_f32(
    const float *x,
    const float *cos_table,
    const float *sin_table,
    float *out,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim
) {
    if (seq_len == 0u || num_heads == 0u || head_dim == 0u) {
        return;
    }
    phase_ai_rope_ctx_t ctx;
    ctx.x = x;
    ctx.cos_table = cos_table;
    ctx.sin_table = sin_table;
    ctx.out = out;
    ctx.num_heads = num_heads;
    ctx.head_dim = head_dim;
    ctx.half = head_dim / 2u;

    if (seq_len >= 16u && seq_len * num_heads * head_dim >= 65536u) {
        phase_ai_parallel_for(seq_len, phase_ai_rope_range, &ctx);
    } else {
        phase_ai_rope_range(0u, seq_len, &ctx);
    }
}

/* ============================================================================
 * Kernel 3: Zero-Alloc Online-Softmax Flash-Style Scaled Dot-Product Attention
 * ============================================================================ */

void phase_ai_sdpa_scalar(
    const float *q,
    const float *k,
    const float *v,
    float *out,
    size_t num_heads,
    size_t seq_len,
    size_t head_dim
) {
    if (num_heads == 0u || seq_len == 0u || head_dim == 0u) {
        return;
    }
    float scale = 1.0f / sqrtf((float)head_dim);
    size_t head_stride = seq_len * head_dim;

    for (size_t h = 0u; h < num_heads; h++) {
        const float *q_h = q + h * head_stride;
        const float *k_h = k + h * head_stride;
        const float *v_h = v + h * head_stride;
        float *o_h = out + h * head_stride;

        for (size_t qi = 0u; qi < seq_len; qi++) {
            const float *q_row = q_h + qi * head_dim;
            float *o_row = o_h + qi * head_dim;

            float score0 = 0.0f;
            for (size_t d = 0u; d < head_dim; d++) {
                score0 += q_row[d] * k_h[d];
            }
            score0 *= scale;

            float m = score0;
            float l = 1.0f;
            for (size_t d = 0u; d < head_dim; d++) {
                o_row[d] = v_h[d];
            }

            for (size_t ki = 1u; ki < seq_len; ki++) {
                const float *k_row = k_h + ki * head_dim;
                const float *v_row = v_h + ki * head_dim;
                float score = 0.0f;
                for (size_t d = 0u; d < head_dim; d++) {
                    score += q_row[d] * k_row[d];
                }
                score *= scale;

                if (score > m) {
                    float rescale = expf(m - score);
                    for (size_t d = 0u; d < head_dim; d++) {
                        o_row[d] = o_row[d] * rescale + v_row[d];
                    }
                    l = l * rescale + 1.0f;
                    m = score;
                } else {
                    float w = expf(score - m);
                    for (size_t d = 0u; d < head_dim; d++) {
                        o_row[d] += w * v_row[d];
                    }
                    l += w;
                }
            }

            float inv_l = 1.0f / l;
            for (size_t d = 0u; d < head_dim; d++) {
                o_row[d] *= inv_l;
            }
        }
    }
}

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    float *out;
    size_t seq_len;
    size_t head_dim;
    size_t q_blocks;
    float scale;
} phase_ai_sdpa_ctx_t;

static void phase_ai_sdpa_range(size_t start, size_t end, void *arg) {
    const phase_ai_sdpa_ctx_t *c = (const phase_ai_sdpa_ctx_t *)arg;
    size_t seq_len = c->seq_len;
    size_t head_dim = c->head_dim;
    size_t q_blocks = c->q_blocks;
    size_t head_stride = seq_len * head_dim;
    float scale = c->scale;

#if defined(_MSC_VER)
    __declspec(align(64)) float stack_acc[PHASE_AI_STACK_HEAD_DIM];
#else
    float stack_acc[PHASE_AI_STACK_HEAD_DIM] __attribute__((aligned(64)));
#endif

    for (size_t task = start; task < end; task++) {
        size_t h = task / q_blocks;
        size_t qb = task % q_blocks;
        size_t q_start = qb * PHASE_AI_SDPA_Q_BLOCK;
        size_t q_end = q_start + PHASE_AI_SDPA_Q_BLOCK;
        if (q_end > seq_len) {
            q_end = seq_len;
        }

        const float *q_h = c->q + h * head_stride;
        const float *k_h = c->k + h * head_stride;
        const float *v_h = c->v + h * head_stride;
        float *o_h = c->out + h * head_stride;

        for (size_t qi = q_start; qi < q_end; qi++) {
            const float *q_row = q_h + qi * head_dim;
            float *o_row = o_h + qi * head_dim;
            float *acc = (head_dim <= PHASE_AI_STACK_HEAD_DIM) ? stack_acc : o_row;

            float m = simd_dot_f32(q_row, k_h, head_dim) * scale;
            float l = 1.0f;
            memcpy(acc, v_h, head_dim * sizeof(float));

            for (size_t ki = 1u; ki < seq_len; ki++) {
                const float *k_row = k_h + ki * head_dim;
                const float *v_row = v_h + ki * head_dim;
                float score = simd_dot_f32(q_row, k_row, head_dim) * scale;

                if (score > m) {
                    float rescale = expf(m - score);
                    simd_scale_add_f32(acc, v_row, rescale, head_dim);
                    l = l * rescale + 1.0f;
                    m = score;
                } else {
                    float w = expf(score - m);
                    simd_axpy_f32(acc, v_row, w, head_dim);
                    l += w;
                }
            }

            float inv_l = 1.0f / l;
            simd_scale_store_f32(acc, o_row, inv_l, head_dim);
        }
    }
}

void phase_ai_sdpa_f32(
    const float *q,
    const float *k,
    const float *v,
    float *out,
    size_t num_heads,
    size_t seq_len,
    size_t head_dim
) {
    if (num_heads == 0u || seq_len == 0u || head_dim == 0u) {
        return;
    }
    size_t q_blocks = (seq_len + PHASE_AI_SDPA_Q_BLOCK - 1u) / PHASE_AI_SDPA_Q_BLOCK;
    size_t total_tasks = num_heads * q_blocks;

    phase_ai_sdpa_ctx_t ctx;
    ctx.q = q;
    ctx.k = k;
    ctx.v = v;
    ctx.out = out;
    ctx.seq_len = seq_len;
    ctx.head_dim = head_dim;
    ctx.q_blocks = q_blocks;
    ctx.scale = 1.0f / sqrtf((float)head_dim);

    if (total_tasks >= 2u && num_heads * seq_len * seq_len * head_dim >= 262144u) {
        phase_ai_parallel_for(total_tasks, phase_ai_sdpa_range, &ctx);
    } else {
        phase_ai_sdpa_range(0u, total_tasks, &ctx);
    }
}
