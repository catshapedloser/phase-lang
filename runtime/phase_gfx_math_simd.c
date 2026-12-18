#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_gfx_math_simd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#elif defined(__unix__) || defined(__linux__)
#include <pthread.h>
#include <unistd.h>
#endif

#pragma STDC FP_CONTRACT OFF

/* ============================================================================
 * ISA Detection
 * ============================================================================ */

const char *phase_gfx_isa_name(void) {
#if defined(__AVX512F__)
    return "AVX-512F";
#elif defined(__AVX2__)
    return "AVX2";
#elif defined(__ARM_NEON)
    return "ARM64-NEON";
#else
    return "SCALAR";
#endif
}

/* ============================================================================
 * Aligned Allocation & FNV-1a Helpers
 * ============================================================================ */

void *phase_gfx_aligned_alloc(size_t size) {
    if (size == 0) {
        size = PHASE_GFX_ALIGN;
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, PHASE_GFX_ALIGN, size) != 0) {
        return NULL;
    }
    return ptr;
}

void phase_gfx_aligned_free(void *ptr) {
    free(ptr);
}

uint64_t phase_gfx_fnv1a_init(void) {
    return 14695981039346656037ULL;
}

uint64_t phase_gfx_fnv1a_update(uint64_t hash, const void *data, size_t nbytes) {
    const uint8_t *bytes = (const uint8_t *)data;
    for (size_t i = 0; i < nbytes; ++i) {
        hash ^= (uint64_t)bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

/* ============================================================================
 * Hardware Concurrency & Static Zero-Alloc Thread Pool
 * ============================================================================ */

#define PHASE_GFX_MAX_THREADS 64u
#define PHASE_GFX_PARALLEL_THRESHOLD 4096u

uint32_t phase_gfx_default_threads(void) {
    uint32_t n = 1u;
#if defined(__APPLE__)
    int count = 0;
    size_t len = sizeof(count);
    if (sysctlbyname("hw.logicalcpu", &count, &len, NULL, 0) == 0 && count > 0) {
        n = (uint32_t)count;
    }
#elif defined(__unix__) || defined(__linux__)
    long count = sysconf(_SC_NPROCESSORS_ONLN);
    if (count > 0) {
        n = (uint32_t)count;
    }
#endif
    if (n > PHASE_GFX_MAX_THREADS) {
        n = PHASE_GFX_MAX_THREADS;
    }
    return n;
}

typedef void (*phase_gfx_job_fn_t)(void *ctx, uint32_t tid, uint32_t num_threads);

#if defined(__APPLE__)

typedef struct phase_gfx_gcd_ctx {
    phase_gfx_job_fn_t fn;
    void *user_ctx;
    uint32_t num_threads;
} phase_gfx_gcd_ctx_t;

static void phase_gfx_gcd_trampoline(void *arg, size_t idx) {
    phase_gfx_gcd_ctx_t *g = (phase_gfx_gcd_ctx_t *)arg;
    g->fn(g->user_ctx, (uint32_t)idx, g->num_threads);
}

static void phase_gfx_parallel_run(
    phase_gfx_job_fn_t fn,
    void *user_ctx,
    uint32_t num_threads
) {
    if (num_threads <= 1u) {
        fn(user_ctx, 0u, 1u);
        return;
    }
    phase_gfx_gcd_ctx_t g;
    g.fn = fn;
    g.user_ctx = user_ctx;
    g.num_threads = num_threads;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply_f((size_t)num_threads, q, &g, phase_gfx_gcd_trampoline);
}

void phase_gfx_pool_shutdown(void) {
    /* No-op on macOS GCD. */
}

#elif defined(__unix__) || defined(__linux__)

typedef struct phase_gfx_worker_arg {
    uint32_t tid;
} phase_gfx_worker_arg_t;

typedef struct phase_gfx_pool {
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    pthread_t threads[PHASE_GFX_MAX_THREADS];
    phase_gfx_worker_arg_t args[PHASE_GFX_MAX_THREADS];
    uint32_t worker_count;   /* Number of spawned background workers (excluding caller tid 0) */
    uint32_t active_threads; /* Total threads participating in current job */
    uint32_t active_workers; /* Workers that must still finish current job */
    uint64_t generation;
    int initialized;
    int shutdown;
    phase_gfx_job_fn_t job_fn;
    void *job_ctx;
} phase_gfx_pool_t;

static phase_gfx_pool_t g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_start = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .worker_count = 0u,
    .active_threads = 0u,
    .active_workers = 0u,
    .generation = 0u,
    .initialized = 0,
    .shutdown = 0,
    .job_fn = NULL,
    .job_ctx = NULL
};

static void *phase_gfx_worker_main(void *arg) {
    const uint32_t tid = ((const phase_gfx_worker_arg_t *)arg)->tid;
    uint64_t seen_gen = 0u;

    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.shutdown && g_pool.generation == seen_gen) {
            pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
        }
        if (g_pool.shutdown) {
            pthread_mutex_unlock(&g_pool.mu);
            break;
        }
        seen_gen = g_pool.generation;
        phase_gfx_job_fn_t fn = g_pool.job_fn;
        void *ctx = g_pool.job_ctx;
        uint32_t total = g_pool.active_threads;
        pthread_mutex_unlock(&g_pool.mu);

        if (tid < total && fn != NULL) {
            fn(ctx, tid, total);
        }

        if (tid < total) {
            pthread_mutex_lock(&g_pool.mu);
            if (g_pool.active_workers > 0u) {
                g_pool.active_workers--;
                if (g_pool.active_workers == 0u) {
                    pthread_cond_signal(&g_pool.cv_done);
                }
            }
            pthread_mutex_unlock(&g_pool.mu);
        }
    }
    return NULL;
}

static void phase_gfx_pool_ensure(uint32_t desired_total_threads) {
    if (desired_total_threads <= 1u) {
        return;
    }
    uint32_t needed_workers = desired_total_threads - 1u;
    if (needed_workers > PHASE_GFX_MAX_THREADS - 1u) {
        needed_workers = PHASE_GFX_MAX_THREADS - 1u;
    }

    pthread_mutex_lock(&g_pool.mu);
    if (!g_pool.initialized) {
        g_pool.shutdown = 0;
        g_pool.initialized = 1;
    }
    while (g_pool.worker_count < needed_workers) {
        uint32_t idx = g_pool.worker_count;
        uint32_t tid = idx + 1u;
        g_pool.args[idx].tid = tid;
        if (pthread_create(&g_pool.threads[idx], NULL, phase_gfx_worker_main, &g_pool.args[idx]) != 0) {
            break;
        }
        g_pool.worker_count++;
    }
    pthread_mutex_unlock(&g_pool.mu);
}

static void phase_gfx_parallel_run(
    phase_gfx_job_fn_t fn,
    void *user_ctx,
    uint32_t num_threads
) {
    if (num_threads <= 1u) {
        fn(user_ctx, 0u, 1u);
        return;
    }
    phase_gfx_pool_ensure(num_threads);

    pthread_mutex_lock(&g_pool.mu);
    uint32_t avail_total = g_pool.worker_count + 1u;
    uint32_t run_threads = (num_threads < avail_total) ? num_threads : avail_total;
    if (run_threads <= 1u) {
        pthread_mutex_unlock(&g_pool.mu);
        fn(user_ctx, 0u, 1u);
        return;
    }
    g_pool.job_fn = fn;
    g_pool.job_ctx = user_ctx;
    g_pool.active_threads = run_threads;
    g_pool.active_workers = run_threads - 1u;
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);

    /* Caller runs tid 0 directly. */
    fn(user_ctx, 0u, run_threads);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.active_workers > 0u) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    g_pool.job_fn = NULL;
    g_pool.job_ctx = NULL;
    pthread_mutex_unlock(&g_pool.mu);
}

void phase_gfx_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool.mu);
    if (!g_pool.initialized) {
        pthread_mutex_unlock(&g_pool.mu);
        return;
    }
    g_pool.shutdown = 1;
    uint32_t wc = g_pool.worker_count;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);

    for (uint32_t i = 0; i < wc; ++i) {
        pthread_join(g_pool.threads[i], NULL);
    }

    pthread_mutex_lock(&g_pool.mu);
    g_pool.worker_count = 0u;
    g_pool.active_threads = 0u;
    g_pool.active_workers = 0u;
    g_pool.initialized = 0;
    g_pool.shutdown = 0;
    pthread_mutex_unlock(&g_pool.mu);
}

#else

static void phase_gfx_parallel_run(
    phase_gfx_job_fn_t fn,
    void *user_ctx,
    uint32_t num_threads
) {
    (void)num_threads;
    fn(user_ctx, 0u, 1u);
}

void phase_gfx_pool_shutdown(void) {
}

#endif

static uint32_t phase_gfx_resolve_threads(uint32_t num_threads, uint32_t count) {
    if (count < PHASE_GFX_PARALLEL_THRESHOLD || num_threads == 1u) {
        return 1u;
    }
    uint32_t n = (num_threads == 0u) ? phase_gfx_default_threads() : num_threads;
    if (n > PHASE_GFX_MAX_THREADS) {
        n = PHASE_GFX_MAX_THREADS;
    }
    return n;
}

static void phase_gfx_partition_range(
    uint32_t count,
    uint32_t tid,
    uint32_t num_threads,
    uint32_t *out_begin,
    uint32_t *out_end
) {
    uint32_t base = count / num_threads;
    uint32_t rem = count % num_threads;
    uint32_t begin = tid * base + ((tid < rem) ? tid : rem);
    uint32_t len = base + ((tid < rem) ? 1u : 0u);
    *out_begin = begin;
    *out_end = begin + len;
}

/* ============================================================================
 * Kernel A: 6-Plane Frustum Culling over SoA Center-Extent AABBs
 * ============================================================================ */

static uint32_t phase_gfx_frustum_cull_scalar_range(
    const phase_gfx_frustum_t *frustum,
    const phase_gfx_aabb_ce_soa_t *aabbs,
    uint8_t *out_visible,
    uint32_t begin,
    uint32_t end
) {
    const float *cx = aabbs->cx;
    const float *cy = aabbs->cy;
    const float *cz = aabbs->cz;
    const float *ex = aabbs->ex;
    const float *ey = aabbs->ey;
    const float *ez = aabbs->ez;

    float nx[6], ny[6], nz[6], anx[6], any[6], anz[6], d[6];
    for (int p = 0; p < 6; ++p) {
        nx[p] = frustum->nx[p];
        ny[p] = frustum->ny[p];
        nz[p] = frustum->nz[p];
        anx[p] = fabsf(nx[p]);
        any[p] = fabsf(ny[p]);
        anz[p] = fabsf(nz[p]);
        d[p] = frustum->d[p];
    }

    uint32_t visible = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        const float px = cx[i];
        const float py = cy[i];
        const float pz = cz[i];
        const float hx = ex[i];
        const float hy = ey[i];
        const float hz = ez[i];

        int inside = 1;
        for (int p = 0; p < 6; ++p) {
            float dc = (nx[p] * px + ny[p] * py) + nz[p] * pz;
            float de = (anx[p] * hx + any[p] * hy) + anz[p] * hz;
            float dist = (dc + de) + d[p];
            inside &= (dist >= 0.0f);
        }
        out_visible[i] = (uint8_t)inside;
        visible += (uint32_t)inside;
    }
    return visible;
}

static uint32_t phase_gfx_frustum_cull_simd_range(
    const phase_gfx_frustum_t *frustum,
    const phase_gfx_aabb_ce_soa_t *aabbs,
    uint8_t *out_visible,
    uint32_t begin,
    uint32_t end
) {
    uint32_t i = begin;
    uint32_t visible = 0u;

#if defined(__AVX512F__)
    __m512 vnx[6], vny[6], vnz[6], vanx[6], vany[6], vanz[6], vd[6];
    for (int p = 0; p < 6; ++p) {
        vnx[p] = _mm512_set1_ps(frustum->nx[p]);
        vny[p] = _mm512_set1_ps(frustum->ny[p]);
        vnz[p] = _mm512_set1_ps(frustum->nz[p]);
        vanx[p] = _mm512_set1_ps(fabsf(frustum->nx[p]));
        vany[p] = _mm512_set1_ps(fabsf(frustum->ny[p]));
        vanz[p] = _mm512_set1_ps(fabsf(frustum->nz[p]));
        vd[p] = _mm512_set1_ps(frustum->d[p]);
    }
    const __m512 vzero = _mm512_setzero_ps();

    for (; i + 16u <= end; i += 16u) {
        __m512 px = _mm512_loadu_ps(aabbs->cx + i);
        __m512 py = _mm512_loadu_ps(aabbs->cy + i);
        __m512 pz = _mm512_loadu_ps(aabbs->cz + i);
        __m512 hx = _mm512_loadu_ps(aabbs->ex + i);
        __m512 hy = _mm512_loadu_ps(aabbs->ey + i);
        __m512 hz = _mm512_loadu_ps(aabbs->ez + i);

        __mmask16 mask = 0xFFFFu;
        for (int p = 0; p < 6; ++p) {
            __m512 dc = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(vnx[p], px),
                                                    _mm512_mul_ps(vny[p], py)),
                                      _mm512_mul_ps(vnz[p], pz));
            __m512 de = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(vanx[p], hx),
                                                    _mm512_mul_ps(vany[p], hy)),
                                      _mm512_mul_ps(vanz[p], hz));
            __m512 dist = _mm512_add_ps(_mm512_add_ps(dc, de), vd[p]);
            mask = _mm512_mask_cmp_ps_mask(mask, dist, vzero, _CMP_GE_OQ);
        }

        uint8_t tmp[16];
        for (uint32_t k = 0; k < 16u; ++k) {
            tmp[k] = (uint8_t)((mask >> k) & 1u);
        }
        memcpy(out_visible + i, tmp, 16u);
        visible += (uint32_t)__builtin_popcount((unsigned int)mask);
    }
#elif defined(__AVX2__)
    __m256 vnx[6], vny[6], vnz[6], vanx[6], vany[6], vanz[6], vd[6];
    for (int p = 0; p < 6; ++p) {
        vnx[p] = _mm256_set1_ps(frustum->nx[p]);
        vny[p] = _mm256_set1_ps(frustum->ny[p]);
        vnz[p] = _mm256_set1_ps(frustum->nz[p]);
        vanx[p] = _mm256_set1_ps(fabsf(frustum->nx[p]));
        vany[p] = _mm256_set1_ps(fabsf(frustum->ny[p]));
        vanz[p] = _mm256_set1_ps(fabsf(frustum->nz[p]));
        vd[p] = _mm256_set1_ps(frustum->d[p]);
    }
    const __m256 vzero = _mm256_setzero_ps();

    for (; i + 8u <= end; i += 8u) {
        __m256 px = _mm256_loadu_ps(aabbs->cx + i);
        __m256 py = _mm256_loadu_ps(aabbs->cy + i);
        __m256 pz = _mm256_loadu_ps(aabbs->cz + i);
        __m256 hx = _mm256_loadu_ps(aabbs->ex + i);
        __m256 hy = _mm256_loadu_ps(aabbs->ey + i);
        __m256 hz = _mm256_loadu_ps(aabbs->ez + i);

        __m256 inside = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        for (int p = 0; p < 6; ++p) {
            __m256 dc = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vnx[p], px),
                                                    _mm256_mul_ps(vny[p], py)),
                                      _mm256_mul_ps(vnz[p], pz));
            __m256 de = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vanx[p], hx),
                                                    _mm256_mul_ps(vany[p], hy)),
                                      _mm256_mul_ps(vanz[p], hz));
            __m256 dist = _mm256_add_ps(_mm256_add_ps(dc, de), vd[p]);
            __m256 pass = _mm256_cmp_ps(dist, vzero, _CMP_GE_OQ);
            inside = _mm256_and_ps(inside, pass);
        }

        int mask = _mm256_movemask_ps(inside);
        for (int k = 0; k < 8; ++k) {
            out_visible[i + (uint32_t)k] = (uint8_t)((mask >> k) & 1);
        }
        visible += (uint32_t)__builtin_popcount((unsigned int)mask);
    }
#elif defined(__ARM_NEON)
    float32x4_t vnx[6], vny[6], vnz[6], vanx[6], vany[6], vanz[6], vd[6];
    for (int p = 0; p < 6; ++p) {
        vnx[p] = vdupq_n_f32(frustum->nx[p]);
        vny[p] = vdupq_n_f32(frustum->ny[p]);
        vnz[p] = vdupq_n_f32(frustum->nz[p]);
        vanx[p] = vdupq_n_f32(fabsf(frustum->nx[p]));
        vany[p] = vdupq_n_f32(fabsf(frustum->ny[p]));
        vanz[p] = vdupq_n_f32(fabsf(frustum->nz[p]));
        vd[p] = vdupq_n_f32(frustum->d[p]);
    }
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    for (; i + 4u <= end; i += 4u) {
        float32x4_t px = vld1q_f32(aabbs->cx + i);
        float32x4_t py = vld1q_f32(aabbs->cy + i);
        float32x4_t pz = vld1q_f32(aabbs->cz + i);
        float32x4_t hx = vld1q_f32(aabbs->ex + i);
        float32x4_t hy = vld1q_f32(aabbs->ey + i);
        float32x4_t hz = vld1q_f32(aabbs->ez + i);

        uint32x4_t inside = vdupq_n_u32(0xFFFFFFFFu);
        for (int p = 0; p < 6; ++p) {
            float32x4_t dc = vaddq_f32(vaddq_f32(vmulq_f32(vnx[p], px),
                                                 vmulq_f32(vny[p], py)),
                                       vmulq_f32(vnz[p], pz));
            float32x4_t de = vaddq_f32(vaddq_f32(vmulq_f32(vanx[p], hx),
                                                 vmulq_f32(vany[p], hy)),
                                       vmulq_f32(vanz[p], hz));
            float32x4_t dist = vaddq_f32(vaddq_f32(dc, de), vd[p]);
            uint32x4_t pass = vcgeq_f32(dist, vzero);
            inside = vandq_u32(inside, pass);
        }

        uint32_t lane[4];
        vst1q_u32(lane, vandq_u32(inside, vdupq_n_u32(1u)));
        for (int k = 0; k < 4; ++k) {
            out_visible[i + (uint32_t)k] = (uint8_t)lane[k];
            visible += lane[k];
        }
    }
#endif

    if (i < end) {
        visible += phase_gfx_frustum_cull_scalar_range(frustum, aabbs, out_visible, i, end);
    }
    return visible;
}

typedef struct phase_gfx_cull_job {
    const phase_gfx_frustum_t *frustum;
    const phase_gfx_aabb_ce_soa_t *aabbs;
    uint8_t *out_visible;
    uint32_t count;
    uint32_t partial_visible[PHASE_GFX_MAX_THREADS];
} phase_gfx_cull_job_t;

static void phase_gfx_cull_worker(void *ctx, uint32_t tid, uint32_t num_threads) {
    phase_gfx_cull_job_t *job = (phase_gfx_cull_job_t *)ctx;
    uint32_t begin = 0u, end = 0u;
    phase_gfx_partition_range(job->count, tid, num_threads, &begin, &end);
    job->partial_visible[tid] = phase_gfx_frustum_cull_simd_range(
        job->frustum, job->aabbs, job->out_visible, begin, end
    );
}

uint32_t phase_gfx_frustum_cull_aabb(
    const phase_gfx_frustum_t *frustum,
    const phase_gfx_aabb_ce_soa_t *aabbs,
    uint8_t *out_visible,
    uint32_t count,
    uint32_t num_threads
) {
    if (!frustum || !aabbs || !out_visible || count == 0u) {
        return 0u;
    }
    uint32_t nthreads = phase_gfx_resolve_threads(num_threads, count);
    if (nthreads <= 1u) {
        return phase_gfx_frustum_cull_simd_range(frustum, aabbs, out_visible, 0u, count);
    }
    phase_gfx_cull_job_t job;
    job.frustum = frustum;
    job.aabbs = aabbs;
    job.out_visible = out_visible;
    job.count = count;
    for (uint32_t t = 0; t < nthreads; ++t) {
        job.partial_visible[t] = 0u;
    }
    phase_gfx_parallel_run(phase_gfx_cull_worker, &job, nthreads);
    uint32_t total = 0u;
    for (uint32_t t = 0; t < nthreads; ++t) {
        total += job.partial_visible[t];
    }
    return total;
}

uint32_t phase_gfx_frustum_cull_aabb_ref(
    const phase_gfx_frustum_t *frustum,
    const phase_gfx_aabb_ce_soa_t *aabbs,
    uint8_t *out_visible,
    uint32_t count
) {
    if (!frustum || !aabbs || !out_visible || count == 0u) {
        return 0u;
    }
    return phase_gfx_frustum_cull_scalar_range(frustum, aabbs, out_visible, 0u, count);
}

/* ============================================================================
 * Kernel B: Batch 4x4 Matrix Transform over SoA 3D Points
 * ============================================================================ */

static void phase_gfx_transform_scalar_range(
    const phase_gfx_mat4_t *mat,
    const phase_gfx_vec3_soa_t *in_pts,
    phase_gfx_vec4_soa_t *out_pts,
    uint32_t begin,
    uint32_t end
) {
    const float *m = mat->m;
    const float m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
    const float m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7];
    const float m8 = m[8], m9 = m[9], m10 = m[10], m11 = m[11];
    const float m12 = m[12], m13 = m[13], m14 = m[14], m15 = m[15];

    const float *ix = in_pts->x;
    const float *iy = in_pts->y;
    const float *iz = in_pts->z;
    float *ox = out_pts->x;
    float *oy = out_pts->y;
    float *oz = out_pts->z;
    float *ow = out_pts->w;

    for (uint32_t i = begin; i < end; ++i) {
        const float x = ix[i];
        const float y = iy[i];
        const float z = iz[i];
        ox[i] = ((m0 * x + m1 * y) + m2 * z) + m3;
        oy[i] = ((m4 * x + m5 * y) + m6 * z) + m7;
        oz[i] = ((m8 * x + m9 * y) + m10 * z) + m11;
        ow[i] = ((m12 * x + m13 * y) + m14 * z) + m15;
    }
}

static void phase_gfx_transform_simd_range(
    const phase_gfx_mat4_t *mat,
    const phase_gfx_vec3_soa_t *in_pts,
    phase_gfx_vec4_soa_t *out_pts,
    uint32_t begin,
    uint32_t end
) {
    const float *m = mat->m;
    uint32_t i = begin;

#if defined(__AVX512F__)
    const __m512 m0 = _mm512_set1_ps(m[0]), m1 = _mm512_set1_ps(m[1]),
                 m2 = _mm512_set1_ps(m[2]), m3 = _mm512_set1_ps(m[3]);
    const __m512 m4 = _mm512_set1_ps(m[4]), m5 = _mm512_set1_ps(m[5]),
                 m6 = _mm512_set1_ps(m[6]), m7 = _mm512_set1_ps(m[7]);
    const __m512 m8 = _mm512_set1_ps(m[8]), m9 = _mm512_set1_ps(m[9]),
                 m10 = _mm512_set1_ps(m[10]), m11 = _mm512_set1_ps(m[11]);
    const __m512 m12 = _mm512_set1_ps(m[12]), m13 = _mm512_set1_ps(m[13]),
                 m14 = _mm512_set1_ps(m[14]), m15 = _mm512_set1_ps(m[15]);

    for (; i + 16u <= end; i += 16u) {
        const __m512 x = _mm512_loadu_ps(in_pts->x + i);
        const __m512 y = _mm512_loadu_ps(in_pts->y + i);
        const __m512 z = _mm512_loadu_ps(in_pts->z + i);

        _mm512_storeu_ps(out_pts->x + i,
            _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(m0, x), _mm512_mul_ps(m1, y)),
                                        _mm512_mul_ps(m2, z)), m3));
        _mm512_storeu_ps(out_pts->y + i,
            _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(m4, x), _mm512_mul_ps(m5, y)),
                                        _mm512_mul_ps(m6, z)), m7));
        _mm512_storeu_ps(out_pts->z + i,
            _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(m8, x), _mm512_mul_ps(m9, y)),
                                        _mm512_mul_ps(m10, z)), m11));
        _mm512_storeu_ps(out_pts->w + i,
            _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(m12, x), _mm512_mul_ps(m13, y)),
                                        _mm512_mul_ps(m14, z)), m15));
    }
#elif defined(__AVX2__)
    const __m256 m0 = _mm256_set1_ps(m[0]), m1 = _mm256_set1_ps(m[1]),
                 m2 = _mm256_set1_ps(m[2]), m3 = _mm256_set1_ps(m[3]);
    const __m256 m4 = _mm256_set1_ps(m[4]), m5 = _mm256_set1_ps(m[5]),
                 m6 = _mm256_set1_ps(m[6]), m7 = _mm256_set1_ps(m[7]);
    const __m256 m8 = _mm256_set1_ps(m[8]), m9 = _mm256_set1_ps(m[9]),
                 m10 = _mm256_set1_ps(m[10]), m11 = _mm256_set1_ps(m[11]);
    const __m256 m12 = _mm256_set1_ps(m[12]), m13 = _mm256_set1_ps(m[13]),
                 m14 = _mm256_set1_ps(m[14]), m15 = _mm256_set1_ps(m[15]);

    for (; i + 8u <= end; i += 8u) {
        const __m256 x = _mm256_loadu_ps(in_pts->x + i);
        const __m256 y = _mm256_loadu_ps(in_pts->y + i);
        const __m256 z = _mm256_loadu_ps(in_pts->z + i);

        _mm256_storeu_ps(out_pts->x + i,
            _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m0, x), _mm256_mul_ps(m1, y)),
                                        _mm256_mul_ps(m2, z)), m3));
        _mm256_storeu_ps(out_pts->y + i,
            _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m4, x), _mm256_mul_ps(m5, y)),
                                        _mm256_mul_ps(m6, z)), m7));
        _mm256_storeu_ps(out_pts->z + i,
            _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m8, x), _mm256_mul_ps(m9, y)),
                                        _mm256_mul_ps(m10, z)), m11));
        _mm256_storeu_ps(out_pts->w + i,
            _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m12, x), _mm256_mul_ps(m13, y)),
                                        _mm256_mul_ps(m14, z)), m15));
    }
#elif defined(__ARM_NEON)
    const float32x4_t m0 = vdupq_n_f32(m[0]), m1 = vdupq_n_f32(m[1]),
                      m2 = vdupq_n_f32(m[2]), m3 = vdupq_n_f32(m[3]);
    const float32x4_t m4 = vdupq_n_f32(m[4]), m5 = vdupq_n_f32(m[5]),
                      m6 = vdupq_n_f32(m[6]), m7 = vdupq_n_f32(m[7]);
    const float32x4_t m8 = vdupq_n_f32(m[8]), m9 = vdupq_n_f32(m[9]),
                      m10 = vdupq_n_f32(m[10]), m11 = vdupq_n_f32(m[11]);
    const float32x4_t m12 = vdupq_n_f32(m[12]), m13 = vdupq_n_f32(m[13]),
                      m14 = vdupq_n_f32(m[14]), m15 = vdupq_n_f32(m[15]);

    for (; i + 4u <= end; i += 4u) {
        const float32x4_t x = vld1q_f32(in_pts->x + i);
        const float32x4_t y = vld1q_f32(in_pts->y + i);
        const float32x4_t z = vld1q_f32(in_pts->z + i);

        vst1q_f32(out_pts->x + i,
            vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(m0, x), vmulq_f32(m1, y)),
                                vmulq_f32(m2, z)), m3));
        vst1q_f32(out_pts->y + i,
            vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(m4, x), vmulq_f32(m5, y)),
                                vmulq_f32(m6, z)), m7));
        vst1q_f32(out_pts->z + i,
            vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(m8, x), vmulq_f32(m9, y)),
                                vmulq_f32(m10, z)), m11));
        vst1q_f32(out_pts->w + i,
            vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(m12, x), vmulq_f32(m13, y)),
                                vmulq_f32(m14, z)), m15));
    }
#else
    (void)m;
#endif

    if (i < end) {
        phase_gfx_transform_scalar_range(mat, in_pts, out_pts, i, end);
    }
}

typedef struct phase_gfx_transform_job {
    const phase_gfx_mat4_t *mat;
    const phase_gfx_vec3_soa_t *in_pts;
    phase_gfx_vec4_soa_t *out_pts;
    uint32_t count;
} phase_gfx_transform_job_t;

static void phase_gfx_transform_worker(void *ctx, uint32_t tid, uint32_t num_threads) {
    phase_gfx_transform_job_t *job = (phase_gfx_transform_job_t *)ctx;
    uint32_t begin = 0u, end = 0u;
    phase_gfx_partition_range(job->count, tid, num_threads, &begin, &end);
    phase_gfx_transform_simd_range(job->mat, job->in_pts, job->out_pts, begin, end);
}

void phase_gfx_transform_points_mat4(
    const phase_gfx_mat4_t *mat,
    const phase_gfx_vec3_soa_t *in_pts,
    phase_gfx_vec4_soa_t *out_pts,
    uint32_t count,
    uint32_t num_threads
) {
    if (!mat || !in_pts || !out_pts || count == 0u) {
        return;
    }
    uint32_t nthreads = phase_gfx_resolve_threads(num_threads, count);
    if (nthreads <= 1u) {
        phase_gfx_transform_simd_range(mat, in_pts, out_pts, 0u, count);
        return;
    }
    phase_gfx_transform_job_t job;
    job.mat = mat;
    job.in_pts = in_pts;
    job.out_pts = out_pts;
    job.count = count;
    phase_gfx_parallel_run(phase_gfx_transform_worker, &job, nthreads);
}

void phase_gfx_transform_points_mat4_ref(
    const phase_gfx_mat4_t *mat,
    const phase_gfx_vec3_soa_t *in_pts,
    phase_gfx_vec4_soa_t *out_pts,
    uint32_t count
) {
    if (!mat || !in_pts || !out_pts || count == 0u) {
        return;
    }
    phase_gfx_transform_scalar_range(mat, in_pts, out_pts, 0u, count);
}

/* ============================================================================
 * Kernel C: Slab-Method Ray-AABB Intersection over SoA Rays & Min-Max AABBs
 * ============================================================================ */

static uint32_t phase_gfx_ray_aabb_scalar_range(
    const phase_gfx_ray_soa_t *rays,
    const phase_gfx_aabb_mm_soa_t *aabbs,
    uint8_t *out_hit,
    float *out_t_hit,
    uint32_t begin,
    uint32_t end
) {
    uint32_t hits = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        const float ox = rays->ox[i];
        const float oy = rays->oy[i];
        const float oz = rays->oz[i];
        const float idx = rays->inv_dx[i];
        const float idy = rays->inv_dy[i];
        const float idz = rays->inv_dz[i];

        float tx1 = (aabbs->min_x[i] - ox) * idx;
        float tx2 = (aabbs->max_x[i] - ox) * idx;
        float tmin_x = (tx1 < tx2) ? tx1 : tx2;
        float tmax_x = (tx1 > tx2) ? tx1 : tx2;

        float ty1 = (aabbs->min_y[i] - oy) * idy;
        float ty2 = (aabbs->max_y[i] - oy) * idy;
        float tmin_y = (ty1 < ty2) ? ty1 : ty2;
        float tmax_y = (ty1 > ty2) ? ty1 : ty2;

        float tz1 = (aabbs->min_z[i] - oz) * idz;
        float tz2 = (aabbs->max_z[i] - oz) * idz;
        float tmin_z = (tz1 < tz2) ? tz1 : tz2;
        float tmax_z = (tz1 > tz2) ? tz1 : tz2;

        float t_enter = rays->tmin[i];
        if (tmin_x > t_enter) t_enter = tmin_x;
        if (tmin_y > t_enter) t_enter = tmin_y;
        if (tmin_z > t_enter) t_enter = tmin_z;

        float t_exit = rays->tmax[i];
        if (tmax_x < t_exit) t_exit = tmax_x;
        if (tmax_y < t_exit) t_exit = tmax_y;
        if (tmax_z < t_exit) t_exit = tmax_z;

        int hit = (t_exit >= t_enter);
        out_hit[i] = (uint8_t)hit;
        out_t_hit[i] = hit ? t_enter : 0.0f;
        hits += (uint32_t)hit;
    }
    return hits;
}

static uint32_t phase_gfx_ray_aabb_simd_range(
    const phase_gfx_ray_soa_t *rays,
    const phase_gfx_aabb_mm_soa_t *aabbs,
    uint8_t *out_hit,
    float *out_t_hit,
    uint32_t begin,
    uint32_t end
) {
    uint32_t i = begin;
    uint32_t hits = 0u;

#if defined(__AVX512F__)
    const __m512 vzero = _mm512_setzero_ps();
    for (; i + 16u <= end; i += 16u) {
        __m512 ox = _mm512_loadu_ps(rays->ox + i);
        __m512 oy = _mm512_loadu_ps(rays->oy + i);
        __m512 oz = _mm512_loadu_ps(rays->oz + i);
        __m512 idx = _mm512_loadu_ps(rays->inv_dx + i);
        __m512 idy = _mm512_loadu_ps(rays->inv_dy + i);
        __m512 idz = _mm512_loadu_ps(rays->inv_dz + i);

        __m512 tx1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(aabbs->min_x + i), ox), idx);
        __m512 tx2 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(aabbs->max_x + i), ox), idx);
        /* x86 minps/maxps(a, b) returns a iff a < b (or a > b), else b (including NaN). */
        __m512 tmin_x = _mm512_min_ps(tx1, tx2);
        __m512 tmax_x = _mm512_max_ps(tx1, tx2);

        __m512 ty1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(aabbs->min_y + i), oy), idy);
        __m512 ty2 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(aabbs->max_y + i), oy), idy);
        __m512 tmin_y = _mm512_min_ps(ty1, ty2);
        __m512 tmax_y = _mm512_max_ps(ty1, ty2);

        __m512 tz1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(aabbs->min_z + i), oz), idz);
        __m512 tz2 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(aabbs->max_z + i), oz), idz);
        __m512 tmin_z = _mm512_min_ps(tz1, tz2);
        __m512 tmax_z = _mm512_max_ps(tz1, tz2);

        __m512 t_enter = _mm512_loadu_ps(rays->tmin + i);
        t_enter = _mm512_max_ps(tmin_x, t_enter);
        t_enter = _mm512_max_ps(tmin_y, t_enter);
        t_enter = _mm512_max_ps(tmin_z, t_enter);

        __m512 t_exit = _mm512_loadu_ps(rays->tmax + i);
        t_exit = _mm512_min_ps(tmax_x, t_exit);
        t_exit = _mm512_min_ps(tmax_y, t_exit);
        t_exit = _mm512_min_ps(tmax_z, t_exit);

        __mmask16 mask = _mm512_cmp_ps_mask(t_exit, t_enter, _CMP_GE_OQ);
        __m512 tout = _mm512_mask_blend_ps(mask, vzero, t_enter);
        _mm512_storeu_ps(out_t_hit + i, tout);

        uint8_t tmp[16];
        for (uint32_t k = 0; k < 16u; ++k) {
            tmp[k] = (uint8_t)((mask >> k) & 1u);
        }
        memcpy(out_hit + i, tmp, 16u);
        hits += (uint32_t)__builtin_popcount((unsigned int)mask);
    }
#elif defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    for (; i + 8u <= end; i += 8u) {
        __m256 ox = _mm256_loadu_ps(rays->ox + i);
        __m256 oy = _mm256_loadu_ps(rays->oy + i);
        __m256 oz = _mm256_loadu_ps(rays->oz + i);
        __m256 idx = _mm256_loadu_ps(rays->inv_dx + i);
        __m256 idy = _mm256_loadu_ps(rays->inv_dy + i);
        __m256 idz = _mm256_loadu_ps(rays->inv_dz + i);

        __m256 tx1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(aabbs->min_x + i), ox), idx);
        __m256 tx2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(aabbs->max_x + i), ox), idx);
        __m256 tmin_x = _mm256_min_ps(tx1, tx2);
        __m256 tmax_x = _mm256_max_ps(tx1, tx2);

        __m256 ty1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(aabbs->min_y + i), oy), idy);
        __m256 ty2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(aabbs->max_y + i), oy), idy);
        __m256 tmin_y = _mm256_min_ps(ty1, ty2);
        __m256 tmax_y = _mm256_max_ps(ty1, ty2);

        __m256 tz1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(aabbs->min_z + i), oz), idz);
        __m256 tz2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(aabbs->max_z + i), oz), idz);
        __m256 tmin_z = _mm256_min_ps(tz1, tz2);
        __m256 tmax_z = _mm256_max_ps(tz1, tz2);

        __m256 t_enter = _mm256_loadu_ps(rays->tmin + i);
        t_enter = _mm256_max_ps(tmin_x, t_enter);
        t_enter = _mm256_max_ps(tmin_y, t_enter);
        t_enter = _mm256_max_ps(tmin_z, t_enter);

        __m256 t_exit = _mm256_loadu_ps(rays->tmax + i);
        t_exit = _mm256_min_ps(tmax_x, t_exit);
        t_exit = _mm256_min_ps(tmax_y, t_exit);
        t_exit = _mm256_min_ps(tmax_z, t_exit);

        __m256 hmask = _mm256_cmp_ps(t_exit, t_enter, _CMP_GE_OQ);
        __m256 tout = _mm256_blendv_ps(vzero, t_enter, hmask);
        _mm256_storeu_ps(out_t_hit + i, tout);

        int mask = _mm256_movemask_ps(hmask);
        for (int k = 0; k < 8; ++k) {
            out_hit[i + (uint32_t)k] = (uint8_t)((mask >> k) & 1);
        }
        hits += (uint32_t)__builtin_popcount((unsigned int)mask);
    }
#elif defined(__ARM_NEON)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    for (; i + 4u <= end; i += 4u) {
        float32x4_t ox = vld1q_f32(rays->ox + i);
        float32x4_t oy = vld1q_f32(rays->oy + i);
        float32x4_t oz = vld1q_f32(rays->oz + i);
        float32x4_t idx = vld1q_f32(rays->inv_dx + i);
        float32x4_t idy = vld1q_f32(rays->inv_dy + i);
        float32x4_t idz = vld1q_f32(rays->inv_dz + i);

        float32x4_t tx1 = vmulq_f32(vsubq_f32(vld1q_f32(aabbs->min_x + i), ox), idx);
        float32x4_t tx2 = vmulq_f32(vsubq_f32(vld1q_f32(aabbs->max_x + i), ox), idx);
        float32x4_t tmin_x = vbslq_f32(vcltq_f32(tx1, tx2), tx1, tx2);
        float32x4_t tmax_x = vbslq_f32(vcgtq_f32(tx1, tx2), tx1, tx2);

        float32x4_t ty1 = vmulq_f32(vsubq_f32(vld1q_f32(aabbs->min_y + i), oy), idy);
        float32x4_t ty2 = vmulq_f32(vsubq_f32(vld1q_f32(aabbs->max_y + i), oy), idy);
        float32x4_t tmin_y = vbslq_f32(vcltq_f32(ty1, ty2), ty1, ty2);
        float32x4_t tmax_y = vbslq_f32(vcgtq_f32(ty1, ty2), ty1, ty2);

        float32x4_t tz1 = vmulq_f32(vsubq_f32(vld1q_f32(aabbs->min_z + i), oz), idz);
        float32x4_t tz2 = vmulq_f32(vsubq_f32(vld1q_f32(aabbs->max_z + i), oz), idz);
        float32x4_t tmin_z = vbslq_f32(vcltq_f32(tz1, tz2), tz1, tz2);
        float32x4_t tmax_z = vbslq_f32(vcgtq_f32(tz1, tz2), tz1, tz2);

        float32x4_t t_enter = vld1q_f32(rays->tmin + i);
        t_enter = vbslq_f32(vcgtq_f32(tmin_x, t_enter), tmin_x, t_enter);
        t_enter = vbslq_f32(vcgtq_f32(tmin_y, t_enter), tmin_y, t_enter);
        t_enter = vbslq_f32(vcgtq_f32(tmin_z, t_enter), tmin_z, t_enter);

        float32x4_t t_exit = vld1q_f32(rays->tmax + i);
        t_exit = vbslq_f32(vcltq_f32(tmax_x, t_exit), tmax_x, t_exit);
        t_exit = vbslq_f32(vcltq_f32(tmax_y, t_exit), tmax_y, t_exit);
        t_exit = vbslq_f32(vcltq_f32(tmax_z, t_exit), tmax_z, t_exit);

        uint32x4_t hmask = vcgeq_f32(t_exit, t_enter);
        float32x4_t tout = vbslq_f32(hmask, t_enter, vzero);
        vst1q_f32(out_t_hit + i, tout);

        uint32_t lane[4];
        vst1q_u32(lane, vandq_u32(hmask, vdupq_n_u32(1u)));
        for (int k = 0; k < 4; ++k) {
            out_hit[i + (uint32_t)k] = (uint8_t)lane[k];
            hits += lane[k];
        }
    }
#endif

    if (i < end) {
        hits += phase_gfx_ray_aabb_scalar_range(rays, aabbs, out_hit, out_t_hit, i, end);
    }
    return hits;
}

typedef struct phase_gfx_ray_job {
    const phase_gfx_ray_soa_t *rays;
    const phase_gfx_aabb_mm_soa_t *aabbs;
    uint8_t *out_hit;
    float *out_t_hit;
    uint32_t count;
    uint32_t partial_hits[PHASE_GFX_MAX_THREADS];
} phase_gfx_ray_job_t;

static void phase_gfx_ray_worker(void *ctx, uint32_t tid, uint32_t num_threads) {
    phase_gfx_ray_job_t *job = (phase_gfx_ray_job_t *)ctx;
    uint32_t begin = 0u, end = 0u;
    phase_gfx_partition_range(job->count, tid, num_threads, &begin, &end);
    job->partial_hits[tid] = phase_gfx_ray_aabb_simd_range(
        job->rays, job->aabbs, job->out_hit, job->out_t_hit, begin, end
    );
}

uint32_t phase_gfx_ray_aabb_batch(
    const phase_gfx_ray_soa_t *rays,
    const phase_gfx_aabb_mm_soa_t *aabbs,
    uint8_t *out_hit,
    float *out_t_hit,
    uint32_t count,
    uint32_t num_threads
) {
    if (!rays || !aabbs || !out_hit || !out_t_hit || count == 0u) {
        return 0u;
    }
    uint32_t nthreads = phase_gfx_resolve_threads(num_threads, count);
    if (nthreads <= 1u) {
        return phase_gfx_ray_aabb_simd_range(rays, aabbs, out_hit, out_t_hit, 0u, count);
    }
    phase_gfx_ray_job_t job;
    job.rays = rays;
    job.aabbs = aabbs;
    job.out_hit = out_hit;
    job.out_t_hit = out_t_hit;
    job.count = count;
    for (uint32_t t = 0; t < nthreads; ++t) {
        job.partial_hits[t] = 0u;
    }
    phase_gfx_parallel_run(phase_gfx_ray_worker, &job, nthreads);
    uint32_t total = 0u;
    for (uint32_t t = 0; t < nthreads; ++t) {
        total += job.partial_hits[t];
    }
    return total;
}

uint32_t phase_gfx_ray_aabb_batch_ref(
    const phase_gfx_ray_soa_t *rays,
    const phase_gfx_aabb_mm_soa_t *aabbs,
    uint8_t *out_hit,
    float *out_t_hit,
    uint32_t count
) {
    if (!rays || !aabbs || !out_hit || !out_t_hit || count == 0u) {
        return 0u;
    }
    return phase_gfx_ray_aabb_scalar_range(rays, aabbs, out_hit, out_t_hit, 0u, count);
}
