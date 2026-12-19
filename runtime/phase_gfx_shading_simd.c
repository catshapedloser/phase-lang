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

#include "phase_gfx_shading_simd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__APPLE__)
#include <unistd.h>
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PHASE_SHADING_NEON 1
#elif defined(__AVX512F__)
#include <immintrin.h>
#define PHASE_SHADING_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define PHASE_SHADING_AVX2 1
#else
#define PHASE_SHADING_SCALAR 1
#endif

#define PHASE_SHADING_PI 3.14159265358979323846f
#define PHASE_SHADING_INV_PI 0.31830988618379067154f
#define PHASE_SHADING_PAR_THRESHOLD 4096u
#define PHASE_SHADING_MAX_WORKERS 63u
#define PHASE_SHADING_MAX_CHUNKS 64u

#if defined(PHASE_SHADING_AVX512) || defined(PHASE_SHADING_AVX2) || defined(PHASE_SHADING_NEON)
#define PHASE_FMAF(a, b, c) fmaf((a), (b), (c))
#else
#define PHASE_FMAF(a, b, c) (((a) * (b)) + (c))
#endif

/* ============================================================================
 * Platform CPU Detection & Parallel Dispatch
 * ============================================================================ */

static uint32_t detect_ncpus(void) {
#ifdef __APPLE__
    int ncpu = 0;
    size_t len = sizeof(ncpu);
    if (sysctlbyname("hw.logicalcpu", &ncpu, &len, NULL, 0) == 0 && ncpu > 0) {
        return (uint32_t)ncpu;
    }
    return 1u;
#else
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0) {
        return (uint32_t)ncpu;
    }
    return 1u;
#endif
}

const char *phase_gfx_shading_isa_name(void) {
#if defined(PHASE_SHADING_NEON)
    return "ARM64-NEON";
#elif defined(PHASE_SHADING_AVX512)
    return "AVX-512F";
#elif defined(PHASE_SHADING_AVX2)
    return "AVX2+FMA";
#else
    return "SCALAR";
#endif
}

uint32_t phase_gfx_shading_default_threads(void) {
    uint32_t n = detect_ncpus();
    return (n > (PHASE_SHADING_MAX_WORKERS + 1u))
        ? (PHASE_SHADING_MAX_WORKERS + 1u)
        : n;
}

typedef void (*phase_shading_chunk_fn)(void *ctx, size_t chunk_idx,
                                       size_t nchunks);

#ifdef __APPLE__

typedef struct {
    phase_shading_chunk_fn fn;
    void *ctx;
    size_t nchunks;
} gcd_dispatch_ctx_t;

static void gcd_trampoline(void *raw, size_t idx) {
    const gcd_dispatch_ctx_t *d = (const gcd_dispatch_ctx_t *)raw;
    d->fn(d->ctx, idx, d->nchunks);
}

static void parallel_for_chunks(size_t nchunks, phase_shading_chunk_fn fn,
                                void *ctx) {
    if (nchunks <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    gcd_dispatch_ctx_t d;
    d.fn = fn;
    d.ctx = ctx;
    d.nchunks = nchunks;
    dispatch_apply_f(nchunks,
                     dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                     &d, gcd_trampoline);
}

void phase_gfx_shading_pool_shutdown(void) {
    /* No-op on macOS GCD. */
}

#else

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t workers[PHASE_SHADING_MAX_WORKERS];
    uint32_t num_workers;
    int initialized;
    int atexit_registered;
    int stop;
    uint64_t generation;
    uint32_t active_remaining;
    phase_shading_chunk_fn fn;
    void *ctx;
    size_t nchunks;
    size_t next_chunk;
} posix_pool_t;

static posix_pool_t g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .num_workers = 0u,
    .initialized = 0,
    .atexit_registered = 0,
    .stop = 0,
    .generation = 0u,
    .active_remaining = 0u,
    .fn = NULL,
    .ctx = NULL,
    .nchunks = 0u,
    .next_chunk = 0u
};

static void *pool_worker_main(void *arg) {
    (void)arg;
    uint64_t local_gen = 0u;

    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        while (!g_pool.stop && g_pool.generation == local_gen) {
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
        }
        if (g_pool.stop) {
            pthread_mutex_unlock(&g_pool.mu);
            return NULL;
        }
        local_gen = g_pool.generation;
        phase_shading_chunk_fn fn = g_pool.fn;
        void *ctx = g_pool.ctx;
        size_t nchunks = g_pool.nchunks;

        for (;;) {
            size_t idx = g_pool.next_chunk;
            if (idx >= nchunks) {
                break;
            }
            g_pool.next_chunk = idx + 1u;
            pthread_mutex_unlock(&g_pool.mu);
            fn(ctx, idx, nchunks);
            pthread_mutex_lock(&g_pool.mu);
        }

        if (g_pool.active_remaining > 0u) {
            g_pool.active_remaining--;
            if (g_pool.active_remaining == 0u) {
                pthread_cond_signal(&g_pool.cv_done);
            }
        }
    }
}

void phase_gfx_shading_pool_shutdown(void) {
    pthread_t to_join[PHASE_SHADING_MAX_WORKERS];
    uint32_t count = 0u;

    pthread_mutex_lock(&g_pool.mu);
    if (g_pool.initialized) {
        g_pool.stop = 1;
        count = g_pool.num_workers;
        for (uint32_t i = 0u; i < count; ++i) {
            to_join[i] = g_pool.workers[i];
        }
        pthread_cond_broadcast(&g_pool.cv_work);
    }
    pthread_mutex_unlock(&g_pool.mu);

    for (uint32_t i = 0u; i < count; ++i) {
        pthread_join(to_join[i], NULL);
    }

    pthread_mutex_lock(&g_pool.mu);
    g_pool.num_workers = 0u;
    g_pool.initialized = 0;
    g_pool.stop = 0;
    pthread_mutex_unlock(&g_pool.mu);
}

static void pool_ensure_init(void) {
    pthread_mutex_lock(&g_pool.mu);
    if (!g_pool.initialized) {
        uint32_t ncpus = phase_gfx_shading_default_threads();
        uint32_t nw = (ncpus > 1u) ? (ncpus - 1u) : 0u;
        if (nw > PHASE_SHADING_MAX_WORKERS) {
            nw = PHASE_SHADING_MAX_WORKERS;
        }
        g_pool.stop = 0;
        g_pool.num_workers = 0u;
        for (uint32_t i = 0u; i < nw; ++i) {
            if (pthread_create(&g_pool.workers[g_pool.num_workers], NULL,
                               pool_worker_main, NULL) == 0) {
                g_pool.num_workers++;
            } else {
                break;
            }
        }
        g_pool.initialized = 1;
        if (!g_pool.atexit_registered) {
            atexit(phase_gfx_shading_pool_shutdown);
            g_pool.atexit_registered = 1;
        }
    }
    pthread_mutex_unlock(&g_pool.mu);
}

static void parallel_for_chunks(size_t nchunks, phase_shading_chunk_fn fn,
                                void *ctx) {
    if (nchunks <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    pool_ensure_init();

    pthread_mutex_lock(&g_pool.mu);
    if (g_pool.num_workers == 0u) {
        pthread_mutex_unlock(&g_pool.mu);
        for (size_t i = 0u; i < nchunks; ++i) {
            fn(ctx, i, nchunks);
        }
        return;
    }

    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.nchunks = nchunks;
    g_pool.next_chunk = 0u;
    g_pool.active_remaining = g_pool.num_workers;
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.cv_work);

    /* Calling thread also executes chunks dynamically. */
    for (;;) {
        size_t idx = g_pool.next_chunk;
        if (idx >= nchunks) {
            break;
        }
        g_pool.next_chunk = idx + 1u;
        pthread_mutex_unlock(&g_pool.mu);
        fn(ctx, idx, nchunks);
        pthread_mutex_lock(&g_pool.mu);
    }

    while (g_pool.active_remaining > 0u) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
}

#endif /* __APPLE__ */

static size_t choose_nchunks(size_t total_work) {
    if (total_work < PHASE_SHADING_PAR_THRESHOLD) {
        return 1u;
    }
    uint32_t ncpus = phase_gfx_shading_default_threads();
    if (ncpus <= 1u) {
        return 1u;
    }
    size_t nchunks = (size_t)ncpus * 2u;
    if (nchunks > PHASE_SHADING_MAX_CHUNKS) {
        nchunks = PHASE_SHADING_MAX_CHUNKS;
    }
    return nchunks;
}

/* ============================================================================
 * Kernel 1: Cook-Torrance GGX PBR Batch Deferred Shading
 * ============================================================================ */

static void pbr_shade_range_scalar(
    const float *nx, const float *ny, const float *nz,
    const float *vx, const float *vy, const float *vz,
    const float *albedo_r, const float *albedo_g, const float *albedo_b,
    const float *metallic, const float *roughness,
    float lx, float ly, float lz,
    float lr, float lg, float lb,
    float *out_r, float *out_g, float *out_b,
    size_t begin, size_t end
) {
    for (size_t i = begin; i < end; ++i) {
        float cnx = nx[i], cny = ny[i], cnz = nz[i];
        float cvx = vx[i], cvy = vy[i], cvz = vz[i];
        float ar = albedo_r[i], ag = albedo_g[i], ab = albedo_b[i];
        float m = metallic[i];
        float r = roughness[i];

        if (r < 0.045f) r = 0.045f;
        if (r > 1.0f) r = 1.0f;

        float hx = lx + cvx;
        float hy = ly + cvy;
        float hz = lz + cvz;
        float h2 = PHASE_FMAF(hz, hz, PHASE_FMAF(hy, hy, PHASE_FMAF(hx, hx, 1e-8f)));
        float inv_hlen = 1.0f / sqrtf(h2);
        hx *= inv_hlen;
        hy *= inv_hlen;
        hz *= inv_hlen;

        float ndotl = PHASE_FMAF(cnz, lz, PHASE_FMAF(cny, ly, cnx * lx));
        if (ndotl < 0.0f) ndotl = 0.0f;
        float ndotv = PHASE_FMAF(cnz, cvz, PHASE_FMAF(cny, cvy, cnx * cvx));
        if (ndotv < 0.0f) ndotv = 0.0f;
        float ndoth = PHASE_FMAF(cnz, hz, PHASE_FMAF(cny, hy, cnx * hx));
        if (ndoth < 0.0f) ndoth = 0.0f;
        float hdov = PHASE_FMAF(hz, cvz, PHASE_FMAF(hy, cvy, hx * cvx));
        if (hdov < 0.0f) hdov = 0.0f;
        if (hdov > 1.0f) hdov = 1.0f;

        /* GGX NDF D */
        float a = r * r;
        float a2 = a * a;
        float denom = PHASE_FMAF(ndoth * ndoth, a2 - 1.0f, 1.0f);
        float D = a2 / PHASE_FMAF(PHASE_SHADING_PI * denom, denom, 1e-7f);

        /* Schlick-GGX Geometry G */
        float rp1 = r + 1.0f;
        float k = (rp1 * rp1) * 0.125f;
        float omk = 1.0f - k;
        float ggx_v = ndotv / PHASE_FMAF(ndotv, omk, k + 1e-7f);
        float ggx_l = ndotl / PHASE_FMAF(ndotl, omk, k + 1e-7f);
        float G = ggx_v * ggx_l;

        /* Schlick Fresnel F */
        float f0_r = PHASE_FMAF(ar - 0.04f, m, 0.04f);
        float f0_g = PHASE_FMAF(ag - 0.04f, m, 0.04f);
        float f0_b = PHASE_FMAF(ab - 0.04f, m, 0.04f);
        float om = 1.0f - hdov;
        float om2 = om * om;
        float f_pow = om2 * om2 * om;
        float fr = PHASE_FMAF(1.0f - f0_r, f_pow, f0_r);
        float fg = PHASE_FMAF(1.0f - f0_g, f_pow, f0_g);
        float fb = PHASE_FMAF(1.0f - f0_b, f_pow, f0_b);

        float spec_scale = (D * G) / PHASE_FMAF(4.0f * ndotv, ndotl, 1e-5f);
        float diff_scale = (1.0f - m) * PHASE_SHADING_INV_PI;

        float radi_r = PHASE_FMAF(((1.0f - fr) * diff_scale), ar, spec_scale * fr) * (lr * ndotl);
        float radi_g = PHASE_FMAF(((1.0f - fg) * diff_scale), ag, spec_scale * fg) * (lg * ndotl);
        float radi_b = PHASE_FMAF(((1.0f - fb) * diff_scale), ab, spec_scale * fb) * (lb * ndotl);

        out_r[i] = radi_r;
        out_g[i] = radi_g;
        out_b[i] = radi_b;
    }
}

void phase_pbr_shade_batch_scalar(
    const float *nx, const float *ny, const float *nz,
    const float *vx, const float *vy, const float *vz,
    const float *albedo_r, const float *albedo_g, const float *albedo_b,
    const float *metallic, const float *roughness,
    float lx, float ly, float lz,
    float lr, float lg, float lb,
    float *out_r, float *out_g, float *out_b,
    size_t count
) {
    if (count == 0u) return;
    pbr_shade_range_scalar(nx, ny, nz, vx, vy, vz, albedo_r, albedo_g, albedo_b,
                           metallic, roughness, lx, ly, lz, lr, lg, lb,
                           out_r, out_g, out_b, 0u, count);
}

static void pbr_shade_range_simd(
    const float *nx, const float *ny, const float *nz,
    const float *vx, const float *vy, const float *vz,
    const float *albedo_r, const float *albedo_g, const float *albedo_b,
    const float *metallic, const float *roughness,
    float lx, float ly, float lz,
    float lr, float lg, float lb,
    float *out_r, float *out_g, float *out_b,
    size_t begin, size_t end
) {
    size_t i = begin;

#if defined(PHASE_SHADING_AVX512)
    const __m512 vlx = _mm512_set1_ps(lx);
    const __m512 vly = _mm512_set1_ps(ly);
    const __m512 vlz = _mm512_set1_ps(lz);
    const __m512 vlr = _mm512_set1_ps(lr);
    const __m512 vlg = _mm512_set1_ps(lg);
    const __m512 vlb = _mm512_set1_ps(lb);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 vrmin = _mm512_set1_ps(0.045f);
    const __m512 vf0_die = _mm512_set1_ps(0.04f);
    const __m512 veps8 = _mm512_set1_ps(1e-8f);
    const __m512 veps7 = _mm512_set1_ps(1e-7f);
    const __m512 veps5 = _mm512_set1_ps(1e-5f);
    const __m512 vpi = _mm512_set1_ps(PHASE_SHADING_PI);
    const __m512 vinv_pi = _mm512_set1_ps(PHASE_SHADING_INV_PI);
    const __m512 v_125 = _mm512_set1_ps(0.125f);
    const __m512 vfour = _mm512_set1_ps(4.0f);

    for (; i + 16u <= end; i += 16u) {
        __m512 cnx = _mm512_loadu_ps(nx + i);
        __m512 cny = _mm512_loadu_ps(ny + i);
        __m512 cnz = _mm512_loadu_ps(nz + i);
        __m512 cvx = _mm512_loadu_ps(vx + i);
        __m512 cvy = _mm512_loadu_ps(vy + i);
        __m512 cvz = _mm512_loadu_ps(vz + i);
        __m512 ar = _mm512_loadu_ps(albedo_r + i);
        __m512 ag = _mm512_loadu_ps(albedo_g + i);
        __m512 ab = _mm512_loadu_ps(albedo_b + i);
        __m512 m = _mm512_loadu_ps(metallic + i);
        __m512 r = _mm512_min_ps(_mm512_max_ps(_mm512_loadu_ps(roughness + i), vrmin), vone);

        __m512 hx = _mm512_add_ps(vlx, cvx);
        __m512 hy = _mm512_add_ps(vly, cvy);
        __m512 hz = _mm512_add_ps(vlz, cvz);
        __m512 h2 = _mm512_fmadd_ps(hz, hz, _mm512_fmadd_ps(hy, hy, _mm512_fmadd_ps(hx, hx, veps8)));
        __m512 inv_h = _mm512_div_ps(vone, _mm512_sqrt_ps(h2));
        hx = _mm512_mul_ps(hx, inv_h);
        hy = _mm512_mul_ps(hy, inv_h);
        hz = _mm512_mul_ps(hz, inv_h);

        __m512 ndotl = _mm512_max_ps(_mm512_fmadd_ps(cnz, vlz, _mm512_fmadd_ps(cny, vly, _mm512_mul_ps(cnx, vlx))), vzero);
        __m512 ndotv = _mm512_max_ps(_mm512_fmadd_ps(cnz, cvz, _mm512_fmadd_ps(cny, cvy, _mm512_mul_ps(cnx, cvx))), vzero);
        __m512 ndoth = _mm512_max_ps(_mm512_fmadd_ps(cnz, hz, _mm512_fmadd_ps(cny, hy, _mm512_mul_ps(cnx, hx))), vzero);
        __m512 hdov = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(hz, cvz, _mm512_fmadd_ps(hy, cvy, _mm512_mul_ps(hx, cvx))), vzero), vone);

        __m512 a = _mm512_mul_ps(r, r);
        __m512 a2 = _mm512_mul_ps(a, a);
        __m512 denom = _mm512_fmadd_ps(_mm512_mul_ps(ndoth, ndoth), _mm512_sub_ps(a2, vone), vone);
        __m512 D = _mm512_div_ps(a2, _mm512_fmadd_ps(_mm512_mul_ps(vpi, denom), denom, veps7));

        __m512 rp1 = _mm512_add_ps(r, vone);
        __m512 k = _mm512_mul_ps(_mm512_mul_ps(rp1, rp1), v_125);
        __m512 omk = _mm512_sub_ps(vone, k);
        __m512 ggx_v = _mm512_div_ps(ndotv, _mm512_fmadd_ps(ndotv, omk, _mm512_add_ps(k, veps7)));
        __m512 ggx_l = _mm512_div_ps(ndotl, _mm512_fmadd_ps(ndotl, omk, _mm512_add_ps(k, veps7)));
        __m512 G = _mm512_mul_ps(ggx_v, ggx_l);

        __m512 f0_r = _mm512_fmadd_ps(_mm512_sub_ps(ar, vf0_die), m, vf0_die);
        __m512 f0_g = _mm512_fmadd_ps(_mm512_sub_ps(ag, vf0_die), m, vf0_die);
        __m512 f0_b = _mm512_fmadd_ps(_mm512_sub_ps(ab, vf0_die), m, vf0_die);
        __m512 om = _mm512_sub_ps(vone, hdov);
        __m512 om2 = _mm512_mul_ps(om, om);
        __m512 fpow = _mm512_mul_ps(_mm512_mul_ps(om2, om2), om);

        __m512 fr = _mm512_fmadd_ps(_mm512_sub_ps(vone, f0_r), fpow, f0_r);
        __m512 fg = _mm512_fmadd_ps(_mm512_sub_ps(vone, f0_g), fpow, f0_g);
        __m512 fb = _mm512_fmadd_ps(_mm512_sub_ps(vone, f0_b), fpow, f0_b);

        __m512 spec_scale = _mm512_div_ps(_mm512_mul_ps(D, G), _mm512_fmadd_ps(_mm512_mul_ps(vfour, ndotv), ndotl, veps5));
        __m512 diff_scale = _mm512_mul_ps(_mm512_sub_ps(vone, m), vinv_pi);

        __m512 or_ = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(vone, fr), diff_scale), ar, _mm512_mul_ps(spec_scale, fr)), _mm512_mul_ps(vlr, ndotl));
        __m512 og_ = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(vone, fg), diff_scale), ag, _mm512_mul_ps(spec_scale, fg)), _mm512_mul_ps(vlg, ndotl));
        __m512 ob_ = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(vone, fb), diff_scale), ab, _mm512_mul_ps(spec_scale, fb)), _mm512_mul_ps(vlb, ndotl));

        _mm512_storeu_ps(out_r + i, or_);
        _mm512_storeu_ps(out_g + i, og_);
        _mm512_storeu_ps(out_b + i, ob_);
    }

#elif defined(PHASE_SHADING_AVX2)
    const __m256 vlx = _mm256_set1_ps(lx);
    const __m256 vly = _mm256_set1_ps(ly);
    const __m256 vlz = _mm256_set1_ps(lz);
    const __m256 vlr = _mm256_set1_ps(lr);
    const __m256 vlg = _mm256_set1_ps(lg);
    const __m256 vlb = _mm256_set1_ps(lb);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vrmin = _mm256_set1_ps(0.045f);
    const __m256 vf0_die = _mm256_set1_ps(0.04f);
    const __m256 veps8 = _mm256_set1_ps(1e-8f);
    const __m256 veps7 = _mm256_set1_ps(1e-7f);
    const __m256 veps5 = _mm256_set1_ps(1e-5f);
    const __m256 vpi = _mm256_set1_ps(PHASE_SHADING_PI);
    const __m256 vinv_pi = _mm256_set1_ps(PHASE_SHADING_INV_PI);
    const __m256 v_125 = _mm256_set1_ps(0.125f);
    const __m256 vfour = _mm256_set1_ps(4.0f);

    for (; i + 8u <= end; i += 8u) {
        __m256 cnx = _mm256_loadu_ps(nx + i);
        __m256 cny = _mm256_loadu_ps(ny + i);
        __m256 cnz = _mm256_loadu_ps(nz + i);
        __m256 cvx = _mm256_loadu_ps(vx + i);
        __m256 cvy = _mm256_loadu_ps(vy + i);
        __m256 cvz = _mm256_loadu_ps(vz + i);
        __m256 ar = _mm256_loadu_ps(albedo_r + i);
        __m256 ag = _mm256_loadu_ps(albedo_g + i);
        __m256 ab = _mm256_loadu_ps(albedo_b + i);
        __m256 m = _mm256_loadu_ps(metallic + i);
        __m256 r = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(roughness + i), vrmin), vone);

        __m256 hx = _mm256_add_ps(vlx, cvx);
        __m256 hy = _mm256_add_ps(vly, cvy);
        __m256 hz = _mm256_add_ps(vlz, cvz);
        __m256 h2 = _mm256_fmadd_ps(hz, hz, _mm256_fmadd_ps(hy, hy, _mm256_fmadd_ps(hx, hx, veps8)));
        __m256 inv_h = _mm256_div_ps(vone, _mm256_sqrt_ps(h2));
        hx = _mm256_mul_ps(hx, inv_h);
        hy = _mm256_mul_ps(hy, inv_h);
        hz = _mm256_mul_ps(hz, inv_h);

        __m256 ndotl = _mm256_max_ps(_mm256_fmadd_ps(cnz, vlz, _mm256_fmadd_ps(cny, vly, _mm256_mul_ps(cnx, vlx))), vzero);
        __m256 ndotv = _mm256_max_ps(_mm256_fmadd_ps(cnz, cvz, _mm256_fmadd_ps(cny, cvy, _mm256_mul_ps(cnx, cvx))), vzero);
        __m256 ndoth = _mm256_max_ps(_mm256_fmadd_ps(cnz, hz, _mm256_fmadd_ps(cny, hy, _mm256_mul_ps(cnx, hx))), vzero);
        __m256 hdov = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(hz, cvz, _mm256_fmadd_ps(hy, cvy, _mm256_mul_ps(hx, cvx))), vzero), vone);

        __m256 a = _mm256_mul_ps(r, r);
        __m256 a2 = _mm256_mul_ps(a, a);
        __m256 denom = _mm256_fmadd_ps(_mm256_mul_ps(ndoth, ndoth), _mm256_sub_ps(a2, vone), vone);
        __m256 D = _mm256_div_ps(a2, _mm256_fmadd_ps(_mm256_mul_ps(vpi, denom), denom, veps7));

        __m256 rp1 = _mm256_add_ps(r, vone);
        __m256 k = _mm256_mul_ps(_mm256_mul_ps(rp1, rp1), v_125);
        __m256 omk = _mm256_sub_ps(vone, k);
        __m256 ggx_v = _mm256_div_ps(ndotv, _mm256_fmadd_ps(ndotv, omk, _mm256_add_ps(k, veps7)));
        __m256 ggx_l = _mm256_div_ps(ndotl, _mm256_fmadd_ps(ndotl, omk, _mm256_add_ps(k, veps7)));
        __m256 G = _mm256_mul_ps(ggx_v, ggx_l);

        __m256 f0_r = _mm256_fmadd_ps(_mm256_sub_ps(ar, vf0_die), m, vf0_die);
        __m256 f0_g = _mm256_fmadd_ps(_mm256_sub_ps(ag, vf0_die), m, vf0_die);
        __m256 f0_b = _mm256_fmadd_ps(_mm256_sub_ps(ab, vf0_die), m, vf0_die);
        __m256 om = _mm256_sub_ps(vone, hdov);
        __m256 om2 = _mm256_mul_ps(om, om);
        __m256 fpow = _mm256_mul_ps(_mm256_mul_ps(om2, om2), om);

        __m256 fr = _mm256_fmadd_ps(_mm256_sub_ps(vone, f0_r), fpow, f0_r);
        __m256 fg = _mm256_fmadd_ps(_mm256_sub_ps(vone, f0_g), fpow, f0_g);
        __m256 fb = _mm256_fmadd_ps(_mm256_sub_ps(vone, f0_b), fpow, f0_b);

        __m256 spec_scale = _mm256_div_ps(_mm256_mul_ps(D, G), _mm256_fmadd_ps(_mm256_mul_ps(vfour, ndotv), ndotl, veps5));
        __m256 diff_scale = _mm256_mul_ps(_mm256_sub_ps(vone, m), vinv_pi);

        __m256 or_ = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(vone, fr), diff_scale), ar, _mm256_mul_ps(spec_scale, fr)), _mm256_mul_ps(vlr, ndotl));
        __m256 og_ = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(vone, fg), diff_scale), ag, _mm256_mul_ps(spec_scale, fg)), _mm256_mul_ps(vlg, ndotl));
        __m256 ob_ = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(vone, fb), diff_scale), ab, _mm256_mul_ps(spec_scale, fb)), _mm256_mul_ps(vlb, ndotl));

        _mm256_storeu_ps(out_r + i, or_);
        _mm256_storeu_ps(out_g + i, og_);
        _mm256_storeu_ps(out_b + i, ob_);
    }

#elif defined(PHASE_SHADING_NEON)
    const float32x4_t vlx = vdupq_n_f32(lx);
    const float32x4_t vly = vdupq_n_f32(ly);
    const float32x4_t vlz = vdupq_n_f32(lz);
    const float32x4_t vlr = vdupq_n_f32(lr);
    const float32x4_t vlg = vdupq_n_f32(lg);
    const float32x4_t vlb = vdupq_n_f32(lb);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vrmin = vdupq_n_f32(0.045f);
    const float32x4_t vf0_die = vdupq_n_f32(0.04f);
    const float32x4_t veps8 = vdupq_n_f32(1e-8f);
    const float32x4_t veps7 = vdupq_n_f32(1e-7f);
    const float32x4_t veps5 = vdupq_n_f32(1e-5f);
    const float32x4_t vpi = vdupq_n_f32(PHASE_SHADING_PI);
    const float32x4_t vinv_pi = vdupq_n_f32(PHASE_SHADING_INV_PI);
    const float32x4_t v_125 = vdupq_n_f32(0.125f);
    const float32x4_t vfour = vdupq_n_f32(4.0f);

    for (; i + 4u <= end; i += 4u) {
        float32x4_t cnx = vld1q_f32(nx + i);
        float32x4_t cny = vld1q_f32(ny + i);
        float32x4_t cnz = vld1q_f32(nz + i);
        float32x4_t cvx = vld1q_f32(vx + i);
        float32x4_t cvy = vld1q_f32(vy + i);
        float32x4_t cvz = vld1q_f32(vz + i);
        float32x4_t ar = vld1q_f32(albedo_r + i);
        float32x4_t ag = vld1q_f32(albedo_g + i);
        float32x4_t ab = vld1q_f32(albedo_b + i);
        float32x4_t m = vld1q_f32(metallic + i);
        float32x4_t r = vminq_f32(vmaxq_f32(vld1q_f32(roughness + i), vrmin), vone);

        float32x4_t hx = vaddq_f32(vlx, cvx);
        float32x4_t hy = vaddq_f32(vly, cvy);
        float32x4_t hz = vaddq_f32(vlz, cvz);
        float32x4_t h2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(veps8, hx, hx), hy, hy), hz, hz);
        float32x4_t inv_h = vdivq_f32(vone, vsqrtq_f32(h2));
        hx = vmulq_f32(hx, inv_h);
        hy = vmulq_f32(hy, inv_h);
        hz = vmulq_f32(hz, inv_h);

        float32x4_t ndotl = vmaxq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(cnx, vlx), cny, vly), cnz, vlz), vzero);
        float32x4_t ndotv = vmaxq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(cnx, cvx), cny, cvy), cnz, cvz), vzero);
        float32x4_t ndoth = vmaxq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(cnx, hx), cny, hy), cnz, hz), vzero);
        float32x4_t hdov = vminq_f32(vmaxq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(hx, cvx), hy, cvy), hz, cvz), vzero), vone);

        float32x4_t a = vmulq_f32(r, r);
        float32x4_t a2 = vmulq_f32(a, a);
        float32x4_t denom = vfmaq_f32(vone, vmulq_f32(ndoth, ndoth), vsubq_f32(a2, vone));
        float32x4_t D = vdivq_f32(a2, vfmaq_f32(veps7, vmulq_f32(vpi, denom), denom));

        float32x4_t rp1 = vaddq_f32(r, vone);
        float32x4_t k = vmulq_f32(vmulq_f32(rp1, rp1), v_125);
        float32x4_t omk = vsubq_f32(vone, k);
        float32x4_t ggx_v = vdivq_f32(ndotv, vfmaq_f32(vaddq_f32(k, veps7), ndotv, omk));
        float32x4_t ggx_l = vdivq_f32(ndotl, vfmaq_f32(vaddq_f32(k, veps7), ndotl, omk));
        float32x4_t G = vmulq_f32(ggx_v, ggx_l);

        float32x4_t f0_r = vfmaq_f32(vf0_die, vsubq_f32(ar, vf0_die), m);
        float32x4_t f0_g = vfmaq_f32(vf0_die, vsubq_f32(ag, vf0_die), m);
        float32x4_t f0_b = vfmaq_f32(vf0_die, vsubq_f32(ab, vf0_die), m);
        float32x4_t om = vsubq_f32(vone, hdov);
        float32x4_t om2 = vmulq_f32(om, om);
        float32x4_t fpow = vmulq_f32(vmulq_f32(om2, om2), om);

        float32x4_t fr = vfmaq_f32(f0_r, vsubq_f32(vone, f0_r), fpow);
        float32x4_t fg = vfmaq_f32(f0_g, vsubq_f32(vone, f0_g), fpow);
        float32x4_t fb = vfmaq_f32(f0_b, vsubq_f32(vone, f0_b), fpow);

        float32x4_t spec_scale = vdivq_f32(vmulq_f32(D, G), vfmaq_f32(veps5, vmulq_f32(vfour, ndotv), ndotl));
        float32x4_t diff_scale = vmulq_f32(vsubq_f32(vone, m), vinv_pi);

        float32x4_t or_ = vmulq_f32(vfmaq_f32(vmulq_f32(spec_scale, fr), vmulq_f32(vsubq_f32(vone, fr), diff_scale), ar), vmulq_f32(vlr, ndotl));
        float32x4_t og_ = vmulq_f32(vfmaq_f32(vmulq_f32(spec_scale, fg), vmulq_f32(vsubq_f32(vone, fg), diff_scale), ag), vmulq_f32(vlg, ndotl));
        float32x4_t ob_ = vmulq_f32(vfmaq_f32(vmulq_f32(spec_scale, fb), vmulq_f32(vsubq_f32(vone, fb), diff_scale), ab), vmulq_f32(vlb, ndotl));

        vst1q_f32(out_r + i, or_);
        vst1q_f32(out_g + i, og_);
        vst1q_f32(out_b + i, ob_);
    }
#endif

    if (i < end) {
        pbr_shade_range_scalar(nx, ny, nz, vx, vy, vz,
                               albedo_r, albedo_g, albedo_b,
                               metallic, roughness,
                               lx, ly, lz, lr, lg, lb,
                               out_r, out_g, out_b, i, end);
    }
}

typedef struct {
    const float *nx, *ny, *nz;
    const float *vx, *vy, *vz;
    const float *ar, *ag, *ab;
    const float *metallic, *roughness;
    float lx, ly, lz;
    float lr, lg, lb;
    float *out_r, *out_g, *out_b;
    size_t count;
} pbr_job_t;

static void pbr_chunk_fn(void *raw, size_t chunk_idx, size_t nchunks) {
    const pbr_job_t *j = (const pbr_job_t *)raw;
    size_t begin = (j->count * chunk_idx) / nchunks;
    size_t end = (j->count * (chunk_idx + 1u)) / nchunks;
    if (begin < end) {
        pbr_shade_range_simd(j->nx, j->ny, j->nz, j->vx, j->vy, j->vz,
                             j->ar, j->ag, j->ab, j->metallic, j->roughness,
                             j->lx, j->ly, j->lz, j->lr, j->lg, j->lb,
                             j->out_r, j->out_g, j->out_b, begin, end);
    }
}

void phase_pbr_shade_batch_f32(
    const float *nx, const float *ny, const float *nz,
    const float *vx, const float *vy, const float *vz,
    const float *albedo_r, const float *albedo_g, const float *albedo_b,
    const float *metallic, const float *roughness,
    float lx, float ly, float lz,
    float lr, float lg, float lb,
    float *out_r, float *out_g, float *out_b,
    size_t count
) {
    if (count == 0u) return;
    pbr_job_t job;
    job.nx = nx; job.ny = ny; job.nz = nz;
    job.vx = vx; job.vy = vy; job.vz = vz;
    job.ar = albedo_r; job.ag = albedo_g; job.ab = albedo_b;
    job.metallic = metallic; job.roughness = roughness;
    job.lx = lx; job.ly = ly; job.lz = lz;
    job.lr = lr; job.lg = lg; job.lb = lb;
    job.out_r = out_r; job.out_g = out_g; job.out_b = out_b;
    job.count = count;
    parallel_for_chunks(choose_nchunks(count), pbr_chunk_fn, &job);
}

/* ============================================================================
 * Kernel 2: 4-Bone Skeletal Linear Blend Skinning (LBS4)
 * ============================================================================ */

static void skin_lbs4_range_scalar(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *bones, size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t begin, size_t end
) {
    for (size_t i = begin; i < end; ++i) {
        size_t i0 = (b0[i] < num_bones) ? b0[i] : 0u;
        size_t i1 = (b1[i] < num_bones) ? b1[i] : 0u;
        size_t i2 = (b2[i] < num_bones) ? b2[i] : 0u;
        size_t i3 = (b3[i] < num_bones) ? b3[i] : 0u;

        float cw0 = w0[i], cw1 = w1[i], cw2 = w2[i], cw3 = w3[i];
        const float *m0 = bones + i0 * 12u;
        const float *m1 = bones + i1 * 12u;
        const float *m2 = bones + i2 * 12u;
        const float *m3 = bones + i3 * 12u;

        float bm0 = PHASE_FMAF(cw3, m3[0], PHASE_FMAF(cw2, m2[0], PHASE_FMAF(cw1, m1[0], cw0 * m0[0])));
        float bm1 = PHASE_FMAF(cw3, m3[1], PHASE_FMAF(cw2, m2[1], PHASE_FMAF(cw1, m1[1], cw0 * m0[1])));
        float bm2 = PHASE_FMAF(cw3, m3[2], PHASE_FMAF(cw2, m2[2], PHASE_FMAF(cw1, m1[2], cw0 * m0[2])));
        float bm3 = PHASE_FMAF(cw3, m3[3], PHASE_FMAF(cw2, m2[3], PHASE_FMAF(cw1, m1[3], cw0 * m0[3])));

        float bm4 = PHASE_FMAF(cw3, m3[4], PHASE_FMAF(cw2, m2[4], PHASE_FMAF(cw1, m1[4], cw0 * m0[4])));
        float bm5 = PHASE_FMAF(cw3, m3[5], PHASE_FMAF(cw2, m2[5], PHASE_FMAF(cw1, m1[5], cw0 * m0[5])));
        float bm6 = PHASE_FMAF(cw3, m3[6], PHASE_FMAF(cw2, m2[6], PHASE_FMAF(cw1, m1[6], cw0 * m0[6])));
        float bm7 = PHASE_FMAF(cw3, m3[7], PHASE_FMAF(cw2, m2[7], PHASE_FMAF(cw1, m1[7], cw0 * m0[7])));

        float bm8  = PHASE_FMAF(cw3, m3[8],  PHASE_FMAF(cw2, m2[8],  PHASE_FMAF(cw1, m1[8],  cw0 * m0[8])));
        float bm9  = PHASE_FMAF(cw3, m3[9],  PHASE_FMAF(cw2, m2[9],  PHASE_FMAF(cw1, m1[9],  cw0 * m0[9])));
        float bm10 = PHASE_FMAF(cw3, m3[10], PHASE_FMAF(cw2, m2[10], PHASE_FMAF(cw1, m1[10], cw0 * m0[10])));
        float bm11 = PHASE_FMAF(cw3, m3[11], PHASE_FMAF(cw2, m2[11], PHASE_FMAF(cw1, m1[11], cw0 * m0[11])));

        float vx = px[i], vy = py[i], vz = pz[i];
        out_px[i] = PHASE_FMAF(bm2, vz, PHASE_FMAF(bm1, vy, PHASE_FMAF(bm0, vx, bm3)));
        out_py[i] = PHASE_FMAF(bm6, vz, PHASE_FMAF(bm5, vy, PHASE_FMAF(bm4, vx, bm7)));
        out_pz[i] = PHASE_FMAF(bm10, vz, PHASE_FMAF(bm9, vy, PHASE_FMAF(bm8, vx, bm11)));

        float inx = nx[i], iny = ny[i], inz = nz[i];
        float onx = PHASE_FMAF(bm2, inz, PHASE_FMAF(bm1, iny, bm0 * inx));
        float ony = PHASE_FMAF(bm6, inz, PHASE_FMAF(bm5, iny, bm4 * inx));
        float onz = PHASE_FMAF(bm10, inz, PHASE_FMAF(bm9, iny, bm8 * inx));
        float inv_len = 1.0f / sqrtf(PHASE_FMAF(onz, onz, PHASE_FMAF(ony, ony, PHASE_FMAF(onx, onx, 1e-8f))));
        out_nx[i] = onx * inv_len;
        out_ny[i] = ony * inv_len;
        out_nz[i] = onz * inv_len;
    }
}

void phase_skin_lbs4_scalar(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *bones, size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t count
) {
    if (count == 0u || num_bones == 0u) return;
    skin_lbs4_range_scalar(px, py, pz, nx, ny, nz, b0, b1, b2, b3,
                           w0, w1, w2, w3, bones, num_bones,
                           out_px, out_py, out_pz, out_nx, out_ny, out_nz,
                           0u, count);
}

#if defined(PHASE_SHADING_AVX512)
static inline void gather_bone16_row(const float *bones,
                                     const __m512i off_b0,
                                     const __m512i off_b1,
                                     const __m512i off_b2,
                                     const __m512i off_b3,
                                     __m512 cw0, __m512 cw1,
                                     __m512 cw2, __m512 cw3,
                                     int col, __m512 *out_bm) {
    const float *base = bones + col;
    __m512 v0 = _mm512_i32gather_ps(off_b0, base, 4);
    __m512 v1 = _mm512_i32gather_ps(off_b1, base, 4);
    __m512 v2 = _mm512_i32gather_ps(off_b2, base, 4);
    __m512 v3 = _mm512_i32gather_ps(off_b3, base, 4);
    *out_bm = _mm512_fmadd_ps(cw3, v3,
              _mm512_fmadd_ps(cw2, v2,
              _mm512_fmadd_ps(cw1, v1, _mm512_mul_ps(cw0, v0))));
}
#elif defined(PHASE_SHADING_AVX2)
static inline void gather_bone8_row(const float *bones,
                                    const __m256i off_b0,
                                    const __m256i off_b1,
                                    const __m256i off_b2,
                                    const __m256i off_b3,
                                    __m256 cw0, __m256 cw1,
                                    __m256 cw2, __m256 cw3,
                                    int col, __m256 *out_bm) {
    const float *base = bones + col;
    __m256 v0 = _mm256_i32gather_ps(base, off_b0, 4);
    __m256 v1 = _mm256_i32gather_ps(base, off_b1, 4);
    __m256 v2 = _mm256_i32gather_ps(base, off_b2, 4);
    __m256 v3 = _mm256_i32gather_ps(base, off_b3, 4);
    *out_bm = _mm256_fmadd_ps(cw3, v3,
              _mm256_fmadd_ps(cw2, v2,
              _mm256_fmadd_ps(cw1, v1, _mm256_mul_ps(cw0, v0))));
}
#endif

static void skin_lbs4_range_simd(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *bones, size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t begin, size_t end
) {
    size_t i = begin;

#if defined(PHASE_SHADING_AVX512)
    const __m512i vnb = _mm512_set1_epi32((int32_t)num_bones);
    const __m512i vzero_i = _mm512_setzero_si512();
    const __m512i v12 = _mm512_set1_epi32(12);
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 veps8 = _mm512_set1_ps(1e-8f);

    for (; i + 16u <= end; i += 16u) {
        __m512i ib0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(const void *)(b0 + i)));
        __m512i ib1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(const void *)(b1 + i)));
        __m512i ib2 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(const void *)(b2 + i)));
        __m512i ib3 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(const void *)(b3 + i)));

        ib0 = _mm512_mask_mov_epi32(vzero_i, _mm512_cmplt_epi32_mask(ib0, vnb), ib0);
        ib1 = _mm512_mask_mov_epi32(vzero_i, _mm512_cmplt_epi32_mask(ib1, vnb), ib1);
        ib2 = _mm512_mask_mov_epi32(vzero_i, _mm512_cmplt_epi32_mask(ib2, vnb), ib2);
        ib3 = _mm512_mask_mov_epi32(vzero_i, _mm512_cmplt_epi32_mask(ib3, vnb), ib3);

        __m512i ob0 = _mm512_mullo_epi32(ib0, v12);
        __m512i ob1 = _mm512_mullo_epi32(ib1, v12);
        __m512i ob2 = _mm512_mullo_epi32(ib2, v12);
        __m512i ob3 = _mm512_mullo_epi32(ib3, v12);

        __m512 cw0 = _mm512_loadu_ps(w0 + i);
        __m512 cw1 = _mm512_loadu_ps(w1 + i);
        __m512 cw2 = _mm512_loadu_ps(w2 + i);
        __m512 cw3 = _mm512_loadu_ps(w3 + i);

        __m512 bm0, bm1, bm2, bm3, bm4, bm5, bm6, bm7, bm8, bm9, bm10, bm11;
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 0, &bm0);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 1, &bm1);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 2, &bm2);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 3, &bm3);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 4, &bm4);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 5, &bm5);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 6, &bm6);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 7, &bm7);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 8, &bm8);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 9, &bm9);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 10, &bm10);
        gather_bone16_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 11, &bm11);

        __m512 vx = _mm512_loadu_ps(px + i);
        __m512 vy = _mm512_loadu_ps(py + i);
        __m512 vz = _mm512_loadu_ps(pz + i);
        _mm512_storeu_ps(out_px + i, _mm512_fmadd_ps(bm2, vz, _mm512_fmadd_ps(bm1, vy, _mm512_fmadd_ps(bm0, vx, bm3))));
        _mm512_storeu_ps(out_py + i, _mm512_fmadd_ps(bm6, vz, _mm512_fmadd_ps(bm5, vy, _mm512_fmadd_ps(bm4, vx, bm7))));
        _mm512_storeu_ps(out_pz + i, _mm512_fmadd_ps(bm10, vz, _mm512_fmadd_ps(bm9, vy, _mm512_fmadd_ps(bm8, vx, bm11))));

        __m512 inx = _mm512_loadu_ps(nx + i);
        __m512 iny = _mm512_loadu_ps(ny + i);
        __m512 inz = _mm512_loadu_ps(nz + i);
        __m512 onx = _mm512_fmadd_ps(bm2, inz, _mm512_fmadd_ps(bm1, iny, _mm512_mul_ps(bm0, inx)));
        __m512 ony = _mm512_fmadd_ps(bm6, inz, _mm512_fmadd_ps(bm5, iny, _mm512_mul_ps(bm4, inx)));
        __m512 onz = _mm512_fmadd_ps(bm10, inz, _mm512_fmadd_ps(bm9, iny, _mm512_mul_ps(bm8, inx)));
        __m512 inv_len = _mm512_div_ps(vone, _mm512_sqrt_ps(_mm512_fmadd_ps(onz, onz, _mm512_fmadd_ps(ony, ony, _mm512_fmadd_ps(onx, onx, veps8)))));
        _mm512_storeu_ps(out_nx + i, _mm512_mul_ps(onx, inv_len));
        _mm512_storeu_ps(out_ny + i, _mm512_mul_ps(ony, inv_len));
        _mm512_storeu_ps(out_nz + i, _mm512_mul_ps(onz, inv_len));
    }

#elif defined(PHASE_SHADING_AVX2)
    const __m256i vnb = _mm256_set1_epi32((int32_t)num_bones);
    const __m256i v12 = _mm256_set1_epi32(12);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 veps8 = _mm256_set1_ps(1e-8f);

    for (; i + 8u <= end; i += 8u) {
        __m256i ib0 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(b0 + i)));
        __m256i ib1 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(b1 + i)));
        __m256i ib2 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(b2 + i)));
        __m256i ib3 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(b3 + i)));

        ib0 = _mm256_and_si256(ib0, _mm256_cmpgt_epi32(vnb, ib0));
        ib1 = _mm256_and_si256(ib1, _mm256_cmpgt_epi32(vnb, ib1));
        ib2 = _mm256_and_si256(ib2, _mm256_cmpgt_epi32(vnb, ib2));
        ib3 = _mm256_and_si256(ib3, _mm256_cmpgt_epi32(vnb, ib3));

        __m256i ob0 = _mm256_mullo_epi32(ib0, v12);
        __m256i ob1 = _mm256_mullo_epi32(ib1, v12);
        __m256i ob2 = _mm256_mullo_epi32(ib2, v12);
        __m256i ob3 = _mm256_mullo_epi32(ib3, v12);

        __m256 cw0 = _mm256_loadu_ps(w0 + i);
        __m256 cw1 = _mm256_loadu_ps(w1 + i);
        __m256 cw2 = _mm256_loadu_ps(w2 + i);
        __m256 cw3 = _mm256_loadu_ps(w3 + i);

        __m256 bm0, bm1, bm2, bm3, bm4, bm5, bm6, bm7, bm8, bm9, bm10, bm11;
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 0, &bm0);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 1, &bm1);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 2, &bm2);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 3, &bm3);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 4, &bm4);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 5, &bm5);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 6, &bm6);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 7, &bm7);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 8, &bm8);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 9, &bm9);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 10, &bm10);
        gather_bone8_row(bones, ob0, ob1, ob2, ob3, cw0, cw1, cw2, cw3, 11, &bm11);

        __m256 vx = _mm256_loadu_ps(px + i);
        __m256 vy = _mm256_loadu_ps(py + i);
        __m256 vz = _mm256_loadu_ps(pz + i);
        _mm256_storeu_ps(out_px + i, _mm256_fmadd_ps(bm2, vz, _mm256_fmadd_ps(bm1, vy, _mm256_fmadd_ps(bm0, vx, bm3))));
        _mm256_storeu_ps(out_py + i, _mm256_fmadd_ps(bm6, vz, _mm256_fmadd_ps(bm5, vy, _mm256_fmadd_ps(bm4, vx, bm7))));
        _mm256_storeu_ps(out_pz + i, _mm256_fmadd_ps(bm10, vz, _mm256_fmadd_ps(bm9, vy, _mm256_fmadd_ps(bm8, vx, bm11))));

        __m256 inx = _mm256_loadu_ps(nx + i);
        __m256 iny = _mm256_loadu_ps(ny + i);
        __m256 inz = _mm256_loadu_ps(nz + i);
        __m256 onx = _mm256_fmadd_ps(bm2, inz, _mm256_fmadd_ps(bm1, iny, _mm256_mul_ps(bm0, inx)));
        __m256 ony = _mm256_fmadd_ps(bm6, inz, _mm256_fmadd_ps(bm5, iny, _mm256_mul_ps(bm4, inx)));
        __m256 onz = _mm256_fmadd_ps(bm10, inz, _mm256_fmadd_ps(bm9, iny, _mm256_mul_ps(bm8, inx)));
        __m256 inv_len = _mm256_div_ps(vone, _mm256_sqrt_ps(_mm256_fmadd_ps(onz, onz, _mm256_fmadd_ps(ony, ony, _mm256_fmadd_ps(onx, onx, veps8)))));
        _mm256_storeu_ps(out_nx + i, _mm256_mul_ps(onx, inv_len));
        _mm256_storeu_ps(out_ny + i, _mm256_mul_ps(ony, inv_len));
        _mm256_storeu_ps(out_nz + i, _mm256_mul_ps(onz, inv_len));
    }

#elif defined(PHASE_SHADING_NEON)
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t veps8 = vdupq_n_f32(1e-8f);

    for (; i + 4u <= end; i += 4u) {
        float32x4_t cw0 = vld1q_f32(w0 + i);
        float32x4_t cw1 = vld1q_f32(w1 + i);
        float32x4_t cw2 = vld1q_f32(w2 + i);
        float32x4_t cw3 = vld1q_f32(w3 + i);

        float32x4_t bm[12];
        float32x4_t r0[4], r1[4], r2[4];
        size_t idx0[4], idx1[4], idx2[4], idx3[4];
        for (int k = 0; k < 4; ++k) {
            idx0[k] = (b0[i + (size_t)k] < num_bones) ? b0[i + (size_t)k] : 0u;
            idx1[k] = (b1[i + (size_t)k] < num_bones) ? b1[i + (size_t)k] : 0u;
            idx2[k] = (b2[i + (size_t)k] < num_bones) ? b2[i + (size_t)k] : 0u;
            idx3[k] = (b3[i + (size_t)k] < num_bones) ? b3[i + (size_t)k] : 0u;
            const float *m0 = bones + idx0[k] * 12u;
            const float *m1 = bones + idx1[k] * 12u;
            const float *m2 = bones + idx2[k] * 12u;
            const float *m3 = bones + idx3[k] * 12u;
            r0[k] = vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(vld1q_f32(m0 + 0), w0[i + (size_t)k]), vld1q_f32(m1 + 0), w1[i + (size_t)k]), vld1q_f32(m2 + 0), w2[i + (size_t)k]), vld1q_f32(m3 + 0), w3[i + (size_t)k]);
            r1[k] = vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(vld1q_f32(m0 + 4), w0[i + (size_t)k]), vld1q_f32(m1 + 4), w1[i + (size_t)k]), vld1q_f32(m2 + 4), w2[i + (size_t)k]), vld1q_f32(m3 + 4), w3[i + (size_t)k]);
            r2[k] = vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(vld1q_f32(m0 + 8), w0[i + (size_t)k]), vld1q_f32(m1 + 8), w1[i + (size_t)k]), vld1q_f32(m2 + 8), w2[i + (size_t)k]), vld1q_f32(m3 + 8), w3[i + (size_t)k]);
        }
        (void)cw0; (void)cw1; (void)cw2; (void)cw3;
        float32x4x2_t t0a = vtrnq_f32(r0[0], r0[1]);
        float32x4x2_t t0b = vtrnq_f32(r0[2], r0[3]);
        bm[0] = vcombine_f32(vget_low_f32(t0a.val[0]), vget_low_f32(t0b.val[0]));
        bm[1] = vcombine_f32(vget_low_f32(t0a.val[1]), vget_low_f32(t0b.val[1]));
        bm[2] = vcombine_f32(vget_high_f32(t0a.val[0]), vget_high_f32(t0b.val[0]));
        bm[3] = vcombine_f32(vget_high_f32(t0a.val[1]), vget_high_f32(t0b.val[1]));

        float32x4x2_t t1a = vtrnq_f32(r1[0], r1[1]);
        float32x4x2_t t1b = vtrnq_f32(r1[2], r1[3]);
        bm[4] = vcombine_f32(vget_low_f32(t1a.val[0]), vget_low_f32(t1b.val[0]));
        bm[5] = vcombine_f32(vget_low_f32(t1a.val[1]), vget_low_f32(t1b.val[1]));
        bm[6] = vcombine_f32(vget_high_f32(t1a.val[0]), vget_high_f32(t1b.val[0]));
        bm[7] = vcombine_f32(vget_high_f32(t1a.val[1]), vget_high_f32(t1b.val[1]));

        float32x4x2_t t2a = vtrnq_f32(r2[0], r2[1]);
        float32x4x2_t t2b = vtrnq_f32(r2[2], r2[3]);
        bm[8]  = vcombine_f32(vget_low_f32(t2a.val[0]), vget_low_f32(t2b.val[0]));
        bm[9]  = vcombine_f32(vget_low_f32(t2a.val[1]), vget_low_f32(t2b.val[1]));
        bm[10] = vcombine_f32(vget_high_f32(t2a.val[0]), vget_high_f32(t2b.val[0]));
        bm[11] = vcombine_f32(vget_high_f32(t2a.val[1]), vget_high_f32(t2b.val[1]));

        float32x4_t vx = vld1q_f32(px + i);
        float32x4_t vy = vld1q_f32(py + i);
        float32x4_t vz = vld1q_f32(pz + i);
        vst1q_f32(out_px + i, vfmaq_f32(vfmaq_f32(vfmaq_f32(bm[3], bm[0], vx), bm[1], vy), bm[2], vz));
        vst1q_f32(out_py + i, vfmaq_f32(vfmaq_f32(vfmaq_f32(bm[7], bm[4], vx), bm[5], vy), bm[6], vz));
        vst1q_f32(out_pz + i, vfmaq_f32(vfmaq_f32(vfmaq_f32(bm[11], bm[8], vx), bm[9], vy), bm[10], vz));

        float32x4_t inx = vld1q_f32(nx + i);
        float32x4_t iny = vld1q_f32(ny + i);
        float32x4_t inz = vld1q_f32(nz + i);
        float32x4_t onx = vfmaq_f32(vfmaq_f32(vmulq_f32(bm[0], inx), bm[1], iny), bm[2], inz);
        float32x4_t ony = vfmaq_f32(vfmaq_f32(vmulq_f32(bm[4], inx), bm[5], iny), bm[6], inz);
        float32x4_t onz = vfmaq_f32(vfmaq_f32(vmulq_f32(bm[8], inx), bm[9], iny), bm[10], inz);
        float32x4_t inv_len = vdivq_f32(vone, vsqrtq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(veps8, onx, onx), ony, ony), onz, onz)));
        vst1q_f32(out_nx + i, vmulq_f32(onx, inv_len));
        vst1q_f32(out_ny + i, vmulq_f32(ony, inv_len));
        vst1q_f32(out_nz + i, vmulq_f32(onz, inv_len));
    }
#endif

    if (i < end) {
        skin_lbs4_range_scalar(px, py, pz, nx, ny, nz, b0, b1, b2, b3,
                               w0, w1, w2, w3, bones, num_bones,
                               out_px, out_py, out_pz, out_nx, out_ny, out_nz,
                               i, end);
    }
}

typedef struct {
    const float *px, *py, *pz;
    const float *nx, *ny, *nz;
    const uint16_t *b0, *b1, *b2, *b3;
    const float *w0, *w1, *w2, *w3;
    const float *bones;
    size_t num_bones;
    float *out_px, *out_py, *out_pz;
    float *out_nx, *out_ny, *out_nz;
    size_t count;
} skin_job_t;

static void skin_chunk_fn(void *raw, size_t chunk_idx, size_t nchunks) {
    const skin_job_t *j = (const skin_job_t *)raw;
    size_t begin = (j->count * chunk_idx) / nchunks;
    size_t end = (j->count * (chunk_idx + 1u)) / nchunks;
    if (begin < end) {
        skin_lbs4_range_simd(j->px, j->py, j->pz, j->nx, j->ny, j->nz,
                             j->b0, j->b1, j->b2, j->b3,
                             j->w0, j->w1, j->w2, j->w3,
                             j->bones, j->num_bones,
                             j->out_px, j->out_py, j->out_pz,
                             j->out_nx, j->out_ny, j->out_nz,
                             begin, end);
    }
}

void phase_skin_lbs4_f32(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *bones, size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t count
) {
    if (count == 0u || num_bones == 0u) return;
    skin_job_t job;
    job.px = px; job.py = py; job.pz = pz;
    job.nx = nx; job.ny = ny; job.nz = nz;
    job.b0 = b0; job.b1 = b1; job.b2 = b2; job.b3 = b3;
    job.w0 = w0; job.w1 = w1; job.w2 = w2; job.w3 = w3;
    job.bones = bones; job.num_bones = num_bones;
    job.out_px = out_px; job.out_py = out_py; job.out_pz = out_pz;
    job.out_nx = out_nx; job.out_ny = out_ny; job.out_nz = out_nz;
    job.count = count;
    parallel_for_chunks(choose_nchunks(count), skin_chunk_fn, &job);
}

/* ============================================================================
 * Kernel 3: 4-Octave 2D Value fBm Procedural Terrain Noise
 * ============================================================================ */

static inline float hash2d_scalar(int32_t ix, int32_t iy, uint32_t seed) {
    uint32_t h = (uint32_t)ix * 374761393u + (uint32_t)iy * 668265263u +
                 seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h = h ^ (h >> 16);
    return (float)(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline float value_noise2d_scalar(float x, float y, uint32_t seed) {
    float fx_fl = floorf(x);
    float fy_fl = floorf(y);
    int32_t ix = (int32_t)fx_fl;
    int32_t iy = (int32_t)fy_fl;
    float fx = x - fx_fl;
    float fy = y - fy_fl;

    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);

    float v00 = hash2d_scalar(ix, iy, seed);
    float v10 = hash2d_scalar(ix + 1, iy, seed);
    float v01 = hash2d_scalar(ix, iy + 1, seed);
    float v11 = hash2d_scalar(ix + 1, iy + 1, seed);

    float x0 = v00 + (v10 - v00) * ux;
    float x1 = v01 + (v11 - v01) * ux;
    return x0 + (x1 - x0) * uy;
}

static void fbm2d_range_scalar(float *out_height, size_t width,
                               float scale, uint32_t seed,
                               size_t begin, size_t end) {
    const float inv_norm = 1.0f / 0.9375f; /* 0.5 + 0.25 + 0.125 + 0.0625 */
    for (size_t idx = begin; idx < end; ++idx) {
        size_t y = idx / width;
        size_t x = idx - y * width;
        float px = (float)x * scale;
        float py = (float)y * scale;
        float sum = 0.0f;
        float amp = 0.5f;
        float freq = 1.0f;
        for (uint32_t oct = 0u; oct < 4u; ++oct) {
            sum += amp * value_noise2d_scalar(px * freq, py * freq,
                                              seed + oct * 1013u);
            freq *= 2.0f;
            amp *= 0.5f;
        }
        out_height[idx] = sum * inv_norm;
    }
}

void phase_fbm2d_grid_scalar(
    float *out_height,
    size_t width, size_t height,
    float scale, uint32_t seed
) {
    size_t total = width * height;
    if (total == 0u || out_height == NULL) return;
    fbm2d_range_scalar(out_height, width, scale, seed, 0u, total);
}

#if defined(PHASE_SHADING_AVX512)
static inline __m512 hash2d_avx512(__m512i ix, __m512i iy, __m512i seed_term) {
    __m512i h = _mm512_add_epi32(
        _mm512_add_epi32(_mm512_mullo_epi32(ix, _mm512_set1_epi32(374761393)),
                         _mm512_mullo_epi32(iy, _mm512_set1_epi32(668265263))),
        seed_term);
    h = _mm512_mullo_epi32(_mm512_xor_si512(h, _mm512_srli_epi32(h, 13)),
                           _mm512_set1_epi32(1274126177));
    h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 16));
    h = _mm512_and_si512(h, _mm512_set1_epi32(0x00FFFFFF));
    return _mm512_mul_ps(_mm512_cvtepi32_ps(h),
                         _mm512_set1_ps(1.0f / 16777216.0f));
}

static inline __m512 value_noise2d_avx512(__m512 x, __m512 y, uint32_t seed) {
    __m512 fx_fl = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m512 fy_fl = _mm512_roundscale_ps(y, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m512i ix = _mm512_cvttps_epi32(fx_fl);
    __m512i iy = _mm512_cvttps_epi32(fy_fl);
    __m512i ix1 = _mm512_add_epi32(ix, _mm512_set1_epi32(1));
    __m512i iy1 = _mm512_add_epi32(iy, _mm512_set1_epi32(1));
    __m512 fx = _mm512_sub_ps(x, fx_fl);
    __m512 fy = _mm512_sub_ps(y, fy_fl);

    __m512 vthree = _mm512_set1_ps(3.0f);
    __m512 vm2 = _mm512_set1_ps(-2.0f);
    __m512 ux = _mm512_mul_ps(_mm512_mul_ps(fx, fx), _mm512_fmadd_ps(vm2, fx, vthree));
    __m512 uy = _mm512_mul_ps(_mm512_mul_ps(fy, fy), _mm512_fmadd_ps(vm2, fy, vthree));

    __m512i st = _mm512_set1_epi32((int32_t)(seed * 1442695041u));
    __m512 v00 = hash2d_avx512(ix, iy, st);
    __m512 v10 = hash2d_avx512(ix1, iy, st);
    __m512 v01 = hash2d_avx512(ix, iy1, st);
    __m512 v11 = hash2d_avx512(ix1, iy1, st);

    __m512 x0 = _mm512_fmadd_ps(_mm512_sub_ps(v10, v00), ux, v00);
    __m512 x1 = _mm512_fmadd_ps(_mm512_sub_ps(v11, v01), ux, v01);
    return _mm512_fmadd_ps(_mm512_sub_ps(x1, x0), uy, x0);
}
#elif defined(PHASE_SHADING_AVX2)
static inline __m256 hash2d_avx2(__m256i ix, __m256i iy, __m256i seed_term) {
    __m256i h = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_mullo_epi32(ix, _mm256_set1_epi32(374761393)),
                         _mm256_mullo_epi32(iy, _mm256_set1_epi32(668265263))),
        seed_term);
    h = _mm256_mullo_epi32(_mm256_xor_si256(h, _mm256_srli_epi32(h, 13)),
                           _mm256_set1_epi32(1274126177));
    h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 16));
    h = _mm256_and_si256(h, _mm256_set1_epi32(0x00FFFFFF));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(h),
                         _mm256_set1_ps(1.0f / 16777216.0f));
}

static inline __m256 value_noise2d_avx2(__m256 x, __m256 y, uint32_t seed) {
    __m256 fx_fl = _mm256_floor_ps(x);
    __m256 fy_fl = _mm256_floor_ps(y);
    __m256i ix = _mm256_cvttps_epi32(fx_fl);
    __m256i iy = _mm256_cvttps_epi32(fy_fl);
    __m256i ix1 = _mm256_add_epi32(ix, _mm256_set1_epi32(1));
    __m256i iy1 = _mm256_add_epi32(iy, _mm256_set1_epi32(1));
    __m256 fx = _mm256_sub_ps(x, fx_fl);
    __m256 fy = _mm256_sub_ps(y, fy_fl);

    __m256 vthree = _mm256_set1_ps(3.0f);
    __m256 vm2 = _mm256_set1_ps(-2.0f);
    __m256 ux = _mm256_mul_ps(_mm256_mul_ps(fx, fx), _mm256_fmadd_ps(vm2, fx, vthree));
    __m256 uy = _mm256_mul_ps(_mm256_mul_ps(fy, fy), _mm256_fmadd_ps(vm2, fy, vthree));

    __m256i st = _mm256_set1_epi32((int32_t)(seed * 1442695041u));
    __m256 v00 = hash2d_avx2(ix, iy, st);
    __m256 v10 = hash2d_avx2(ix1, iy, st);
    __m256 v01 = hash2d_avx2(ix, iy1, st);
    __m256 v11 = hash2d_avx2(ix1, iy1, st);

    __m256 x0 = _mm256_fmadd_ps(_mm256_sub_ps(v10, v00), ux, v00);
    __m256 x1 = _mm256_fmadd_ps(_mm256_sub_ps(v11, v01), ux, v01);
    return _mm256_fmadd_ps(_mm256_sub_ps(x1, x0), uy, x0);
}
#elif defined(PHASE_SHADING_NEON)
static inline float32x4_t hash2d_neon(uint32x4_t ix, uint32x4_t iy,
                                      uint32x4_t seed_term) {
    uint32x4_t h = vaddq_u32(
        vaddq_u32(vmulq_n_u32(ix, 374761393u), vmulq_n_u32(iy, 668265263u)),
        seed_term);
    h = vmulq_n_u32(veorq_u32(h, vshrq_n_u32(h, 13)), 1274126177u);
    h = veorq_u32(h, vshrq_n_u32(h, 16));
    h = vandq_u32(h, vdupq_n_u32(0x00FFFFFFu));
    return vmulq_n_f32(vcvtq_f32_u32(h), 1.0f / 16777216.0f);
}

static inline float32x4_t value_noise2d_neon(float32x4_t x, float32x4_t y,
                                             uint32_t seed) {
    float32x4_t fx_fl = vrndmq_f32(x);
    float32x4_t fy_fl = vrndmq_f32(y);
    uint32x4_t ix = vreinterpretq_u32_s32(vcvtq_s32_f32(fx_fl));
    uint32x4_t iy = vreinterpretq_u32_s32(vcvtq_s32_f32(fy_fl));
    uint32x4_t one = vdupq_n_u32(1u);
    uint32x4_t ix1 = vaddq_u32(ix, one);
    uint32x4_t iy1 = vaddq_u32(iy, one);
    float32x4_t fx = vsubq_f32(x, fx_fl);
    float32x4_t fy = vsubq_f32(y, fy_fl);

    float32x4_t vthree = vdupq_n_f32(3.0f);
    float32x4_t vm2 = vdupq_n_f32(-2.0f);
    float32x4_t ux = vmulq_f32(vmulq_f32(fx, fx), vfmaq_f32(vthree, vm2, fx));
    float32x4_t uy = vmulq_f32(vmulq_f32(fy, fy), vfmaq_f32(vthree, vm2, fy));

    uint32x4_t st = vdupq_n_u32(seed * 1442695041u);
    float32x4_t v00 = hash2d_neon(ix, iy, st);
    float32x4_t v10 = hash2d_neon(ix1, iy, st);
    float32x4_t v01 = hash2d_neon(ix, iy1, st);
    float32x4_t v11 = hash2d_neon(ix1, iy1, st);

    float32x4_t x0 = vfmaq_f32(v00, vsubq_f32(v10, v00), ux);
    float32x4_t x1 = vfmaq_f32(v01, vsubq_f32(v11, v01), ux);
    return vfmaq_f32(x0, vsubq_f32(x1, x0), uy);
}
#endif

static void fbm2d_rows_simd(float *out_height, size_t width,
                            float scale, uint32_t seed,
                            size_t y_begin, size_t y_end) {
    const float inv_norm = 1.0f / 0.9375f;
    for (size_t y = y_begin; y < y_end; ++y) {
        float *row = out_height + y * width;
        float py = (float)y * scale;
        size_t x = 0u;

#if defined(PHASE_SHADING_AVX512)
        const __m512 vscale = _mm512_set1_ps(scale);
        const __m512 vpy = _mm512_set1_ps(py);
        const __m512 vinv_norm = _mm512_set1_ps(inv_norm);
        const __m512 voffs = _mm512_set_ps(
            15.0f, 14.0f, 13.0f, 12.0f, 11.0f, 10.0f, 9.0f, 8.0f,
            7.0f, 6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f, 0.0f);
        for (; x + 16u <= width; x += 16u) {
            __m512 px = _mm512_mul_ps(_mm512_add_ps(_mm512_set1_ps((float)x), voffs), vscale);
            __m512 s = _mm512_mul_ps(value_noise2d_avx512(px, vpy, seed), _mm512_set1_ps(0.5f));
            s = _mm512_fmadd_ps(value_noise2d_avx512(_mm512_mul_ps(px, _mm512_set1_ps(2.0f)), _mm512_mul_ps(vpy, _mm512_set1_ps(2.0f)), seed + 1013u), _mm512_set1_ps(0.25f), s);
            s = _mm512_fmadd_ps(value_noise2d_avx512(_mm512_mul_ps(px, _mm512_set1_ps(4.0f)), _mm512_mul_ps(vpy, _mm512_set1_ps(4.0f)), seed + 2026u), _mm512_set1_ps(0.125f), s);
            s = _mm512_fmadd_ps(value_noise2d_avx512(_mm512_mul_ps(px, _mm512_set1_ps(8.0f)), _mm512_mul_ps(vpy, _mm512_set1_ps(8.0f)), seed + 3039u), _mm512_set1_ps(0.0625f), s);
            _mm512_storeu_ps(row + x, _mm512_mul_ps(s, vinv_norm));
        }
#elif defined(PHASE_SHADING_AVX2)
        const __m256 vscale = _mm256_set1_ps(scale);
        const __m256 vpy = _mm256_set1_ps(py);
        const __m256 vinv_norm = _mm256_set1_ps(inv_norm);
        const __m256 voffs = _mm256_set_ps(
            7.0f, 6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f, 0.0f);
        for (; x + 8u <= width; x += 8u) {
            __m256 px = _mm256_mul_ps(_mm256_add_ps(_mm256_set1_ps((float)x), voffs), vscale);
            __m256 s = _mm256_mul_ps(value_noise2d_avx2(px, vpy, seed), _mm256_set1_ps(0.5f));
            s = _mm256_fmadd_ps(value_noise2d_avx2(_mm256_mul_ps(px, _mm256_set1_ps(2.0f)), _mm256_mul_ps(vpy, _mm256_set1_ps(2.0f)), seed + 1013u), _mm256_set1_ps(0.25f), s);
            s = _mm256_fmadd_ps(value_noise2d_avx2(_mm256_mul_ps(px, _mm256_set1_ps(4.0f)), _mm256_mul_ps(vpy, _mm256_set1_ps(4.0f)), seed + 2026u), _mm256_set1_ps(0.125f), s);
            s = _mm256_fmadd_ps(value_noise2d_avx2(_mm256_mul_ps(px, _mm256_set1_ps(8.0f)), _mm256_mul_ps(vpy, _mm256_set1_ps(8.0f)), seed + 3039u), _mm256_set1_ps(0.0625f), s);
            _mm256_storeu_ps(row + x, _mm256_mul_ps(s, vinv_norm));
        }
#elif defined(PHASE_SHADING_NEON)
        const float32x4_t vscale = vdupq_n_f32(scale);
        const float32x4_t vpy = vdupq_n_f32(py);
        const float32x4_t vinv_norm = vdupq_n_f32(inv_norm);
        const float offs_arr[4] = {0.0f, 1.0f, 2.0f, 3.0f};
        const float32x4_t voffs = vld1q_f32(offs_arr);
        for (; x + 4u <= width; x += 4u) {
            float32x4_t px = vmulq_f32(vaddq_f32(vdupq_n_f32((float)x), voffs), vscale);
            float32x4_t s = vmulq_n_f32(value_noise2d_neon(px, vpy, seed), 0.5f);
            s = vfmaq_n_f32(s, value_noise2d_neon(vmulq_n_f32(px, 2.0f), vmulq_n_f32(vpy, 2.0f), seed + 1013u), 0.25f);
            s = vfmaq_n_f32(s, value_noise2d_neon(vmulq_n_f32(px, 4.0f), vmulq_n_f32(vpy, 4.0f), seed + 2026u), 0.125f);
            s = vfmaq_n_f32(s, value_noise2d_neon(vmulq_n_f32(px, 8.0f), vmulq_n_f32(vpy, 8.0f), seed + 3039u), 0.0625f);
            vst1q_f32(row + x, vmulq_f32(s, vinv_norm));
        }
#endif

        for (; x < width; ++x) {
            float px = (float)x * scale;
            float sum = 0.0f;
            float amp = 0.5f;
            float freq = 1.0f;
            for (uint32_t oct = 0u; oct < 4u; ++oct) {
                sum += amp * value_noise2d_scalar(px * freq, py * freq,
                                                  seed + oct * 1013u);
                freq *= 2.0f;
                amp *= 0.5f;
            }
            row[x] = sum * inv_norm;
        }
    }
}

typedef struct {
    float *out_height;
    size_t width;
    size_t height;
    float scale;
    uint32_t seed;
} fbm_job_t;

static void fbm_chunk_fn(void *raw, size_t chunk_idx, size_t nchunks) {
    const fbm_job_t *j = (const fbm_job_t *)raw;
    size_t y_begin = (j->height * chunk_idx) / nchunks;
    size_t y_end = (j->height * (chunk_idx + 1u)) / nchunks;
    if (y_begin < y_end) {
        fbm2d_rows_simd(j->out_height, j->width, j->scale, j->seed,
                        y_begin, y_end);
    }
}

void phase_fbm2d_grid_f32(
    float *out_height,
    size_t width, size_t height,
    float scale, uint32_t seed
) {
    size_t total = width * height;
    if (total == 0u || out_height == NULL) return;
    if (height < 2u || total < PHASE_SHADING_PAR_THRESHOLD) {
        fbm2d_rows_simd(out_height, width, scale, seed, 0u, height);
        return;
    }
    fbm_job_t job;
    job.out_height = out_height;
    job.width = width;
    job.height = height;
    job.scale = scale;
    job.seed = seed;
    parallel_for_chunks(choose_nchunks(total), fbm_chunk_fn, &job);
}
