#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_gfx_meshlet_simd.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#else
#include <sched.h>
#include <unistd.h>
#endif

#if defined(PHASE_FORCE_SCALAR)
#define PHASE_MESHLET_SCALAR 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PHASE_MESHLET_NEON 1
#elif defined(__AVX512F__)
#include <immintrin.h>
#define PHASE_MESHLET_AVX512 1
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define PHASE_MESHLET_AVX2 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define PHASE_MESHLET_AVX2 1
#else
#define PHASE_MESHLET_SCALAR 1
#endif

#define PHASE_MESHLET_PAR_THRESHOLD 4096u
#define PHASE_MESHLET_MAX_WORKERS   63u
#define PHASE_MESHLET_MAX_CHUNKS    64u
#define PHASE_MESHLET_SPIN_ITERS    4096u

#if (defined(PHASE_MESHLET_AVX512) || defined(PHASE_MESHLET_AVX2) || defined(PHASE_MESHLET_NEON))
#define PHASE_FMAF(a, b, c) fmaf((a), (b), (c))
#else
#define PHASE_FMAF(a, b, c) (((a) * (b)) + (c))
#endif

#if !defined(__APPLE__)
static inline void phase_cpu_pause(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}
#endif

/* ============================================================================
 * Introspection & Platform CPU Detection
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

const char *phase_gfx_meshlet_isa_name(void) {
#if defined(PHASE_MESHLET_NEON)
    return "ARM64-NEON";
#elif defined(PHASE_MESHLET_AVX512)
    return "AVX-512F";
#elif defined(PHASE_MESHLET_AVX2)
    return "AVX2+FMA";
#else
    return "SCALAR";
#endif
}

uint32_t phase_gfx_meshlet_default_threads(void) {
    uint32_t n = detect_ncpus();
    return (n > (PHASE_MESHLET_MAX_WORKERS + 1u))
        ? (PHASE_MESHLET_MAX_WORKERS + 1u)
        : n;
}

typedef void (*phase_meshlet_chunk_fn)(void *ctx, size_t chunk_idx, size_t nchunks);

/* ============================================================================
 * Parallel Dispatch: Apple GCD on macOS, Persistent Spin-Wait Pool on POSIX
 * ============================================================================ */

#ifdef __APPLE__

typedef struct {
    phase_meshlet_chunk_fn fn;
    void *ctx;
    size_t nchunks;
} gcd_ctx_t;

static void gcd_trampoline(void *raw, size_t idx) {
    const gcd_ctx_t *d = (const gcd_ctx_t *)raw;
    d->fn(d->ctx, idx, d->nchunks);
}

static void parallel_for_chunks(size_t nchunks, phase_meshlet_chunk_fn fn, void *ctx) {
    if (nchunks <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    gcd_ctx_t d;
    d.fn = fn;
    d.ctx = ctx;
    d.nchunks = nchunks;
    dispatch_apply_f(nchunks,
                     dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                     &d, gcd_trampoline);
}

void phase_gfx_meshlet_pool_shutdown(void) {
    /* No-op on macOS GCD. */
}

#else

typedef struct {
    _Alignas(64) _Atomic uint64_t generation;
    _Alignas(64) _Atomic uint32_t active_remaining;
    _Alignas(64) _Atomic size_t next_chunk;
    _Alignas(64) _Atomic int stop;
    phase_meshlet_chunk_fn fn;
    void *ctx;
    size_t nchunks;
    pthread_t workers[PHASE_MESHLET_MAX_WORKERS];
    uint32_t num_workers;
    int initialized;
    int atexit_registered;
    pthread_mutex_t init_mu;
} spin_pool_t;

static spin_pool_t g_pool = {
    .generation = 0u,
    .active_remaining = 0u,
    .next_chunk = 0u,
    .stop = 0,
    .fn = NULL,
    .ctx = NULL,
    .nchunks = 0u,
    .num_workers = 0u,
    .initialized = 0,
    .atexit_registered = 0,
    .init_mu = PTHREAD_MUTEX_INITIALIZER
};

static void pool_run_chunks(void) {
    const phase_meshlet_chunk_fn fn = g_pool.fn;
    void *const ctx = g_pool.ctx;
    const size_t nchunks = g_pool.nchunks;
    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&g_pool.next_chunk, 1u,
                                               memory_order_relaxed);
        if (idx >= nchunks) {
            break;
        }
        fn(ctx, idx, nchunks);
    }
}

static void *spin_worker_main(void *arg) {
    (void)arg;
    uint64_t local_gen = 0u;
    for (;;) {
        uint32_t spins = 0u;
        for (;;) {
            if (atomic_load_explicit(&g_pool.stop, memory_order_acquire)) {
                return NULL;
            }
            uint64_t gen = atomic_load_explicit(&g_pool.generation,
                                                memory_order_acquire);
            if (gen != local_gen) {
                local_gen = gen;
                break;
            }
            if (spins < PHASE_MESHLET_SPIN_ITERS) {
                phase_cpu_pause();
                ++spins;
            } else {
                sched_yield();
            }
        }
        pool_run_chunks();
        atomic_fetch_sub_explicit(&g_pool.active_remaining, 1u,
                                  memory_order_release);
    }
}

void phase_gfx_meshlet_pool_shutdown(void) {
    pthread_t to_join[PHASE_MESHLET_MAX_WORKERS];
    uint32_t count = 0u;

    pthread_mutex_lock(&g_pool.init_mu);
    if (g_pool.initialized) {
        atomic_store_explicit(&g_pool.stop, 1, memory_order_release);
        count = g_pool.num_workers;
        for (uint32_t i = 0u; i < count; ++i) {
            to_join[i] = g_pool.workers[i];
        }
        g_pool.num_workers = 0u;
        g_pool.initialized = 0;
    }
    pthread_mutex_unlock(&g_pool.init_mu);

    for (uint32_t i = 0u; i < count; ++i) {
        pthread_join(to_join[i], NULL);
    }

    pthread_mutex_lock(&g_pool.init_mu);
    atomic_store_explicit(&g_pool.stop, 0, memory_order_release);
    pthread_mutex_unlock(&g_pool.init_mu);
}

static void pool_ensure_init(void) {
    if (g_pool.initialized) {
        return;
    }
    pthread_mutex_lock(&g_pool.init_mu);
    if (!g_pool.initialized) {
        uint32_t total = phase_gfx_meshlet_default_threads();
        uint32_t nw = (total > 1u) ? (total - 1u) : 0u;
        if (nw > PHASE_MESHLET_MAX_WORKERS) {
            nw = PHASE_MESHLET_MAX_WORKERS;
        }
        atomic_store_explicit(&g_pool.stop, 0, memory_order_release);
        atomic_store_explicit(&g_pool.active_remaining, 0u, memory_order_release);
        uint32_t created = 0u;
        for (uint32_t i = 0u; i < nw; ++i) {
            if (pthread_create(&g_pool.workers[created], NULL,
                               spin_worker_main, NULL) == 0) {
                ++created;
            }
        }
        g_pool.num_workers = created;
        g_pool.initialized = 1;
        if (!g_pool.atexit_registered) {
            atexit(phase_gfx_meshlet_pool_shutdown);
            g_pool.atexit_registered = 1;
        }
    }
    pthread_mutex_unlock(&g_pool.init_mu);
}

static void parallel_for_chunks(size_t nchunks, phase_meshlet_chunk_fn fn, void *ctx) {
    if (nchunks <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    pool_ensure_init();
    if (g_pool.num_workers == 0u) {
        for (size_t i = 0u; i < nchunks; ++i) {
            fn(ctx, i, nchunks);
        }
        return;
    }

    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.nchunks = nchunks;
    atomic_store_explicit(&g_pool.next_chunk, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_pool.active_remaining, g_pool.num_workers,
                          memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.generation, 1u, memory_order_release);

    /* Main thread participates directly as worker 0. */
    pool_run_chunks();

    uint32_t spins = 0u;
    while (atomic_load_explicit(&g_pool.active_remaining,
                                memory_order_acquire) != 0u) {
        if (spins < PHASE_MESHLET_SPIN_ITERS) {
            phase_cpu_pause();
            ++spins;
        } else {
            sched_yield();
        }
    }
}

#endif /* __APPLE__ */

static inline size_t compute_nchunks(size_t count) {
    if (count < PHASE_MESHLET_PAR_THRESHOLD) {
        return 1u;
    }
    uint32_t t = phase_gfx_meshlet_default_threads();
    if (t <= 1u) {
        return 1u;
    }
    size_t nc = (size_t)t * 4u;
    if (nc > PHASE_MESHLET_MAX_CHUNKS) {
        nc = PHASE_MESHLET_MAX_CHUNKS;
    }
    size_t max_by_items = count / 1024u;
    if (max_by_items < 1u) {
        max_by_items = 1u;
    }
    if (nc > max_by_items) {
        nc = max_by_items;
    }
    return nc;
}

/* ============================================================================
 * Scalar Reference Helpers
 * ============================================================================ */

static inline uint8_t cull_one_scalar(
    float x, float y, float z, float r,
    float nx, float ny, float nz, float cutoff,
    const float planes[24],
    float ex, float ey, float ez
) {
    float neg_r = -r;
    for (int p = 0; p < 6; ++p) {
        const float a = planes[p * 4 + 0];
        const float b = planes[p * 4 + 1];
        const float c = planes[p * 4 + 2];
        const float d = planes[p * 4 + 3];
        float dist = PHASE_FMAF(a, x, PHASE_FMAF(b, y, PHASE_FMAF(c, z, d)));
        if (dist < neg_r) {
            return 0u;
        }
    }
    if (cutoff >= 1.0f) {
        return 1u;
    }
    float dx = x - ex;
    float dy = y - ey;
    float dz = z - ez;
    float len_sq = PHASE_FMAF(dx, dx, PHASE_FMAF(dy, dy, dz * dz));
    if (len_sq <= 1e-12f) {
        return 1u;
    }
    float len = sqrtf(len_sq);
    float cone_dot = PHASE_FMAF(dx, nx, PHASE_FMAF(dy, ny, dz * nz));
    return (cone_dot < cutoff * len) ? 1u : 0u;
}

size_t phase_meshlet_cull_scalar(
    const float *cx, const float *cy, const float *cz,
    const float *radius,
    const float *cone_nx, const float *cone_ny, const float *cone_nz,
    const float *cone_cutoff,
    const float planes[24],
    float ex, float ey, float ez,
    uint8_t *visible,
    size_t count
) {
    size_t vis_count = 0u;
    for (size_t i = 0u; i < count; ++i) {
        uint8_t v = cull_one_scalar(
            cx[i], cy[i], cz[i], radius[i],
            cone_nx[i], cone_ny[i], cone_nz[i], cone_cutoff[i],
            planes, ex, ey, ez
        );
        visible[i] = v;
        vis_count += (size_t)v;
    }
    return vis_count;
}

static inline void dqs_one_scalar(
    float px, float py, float pz,
    float nx, float ny, float nz,
    uint16_t i0, uint16_t i1, uint16_t i2, uint16_t i3,
    float w0, float w1, float w2, float w3,
    const float *qr_x, const float *qr_y, const float *qr_z, const float *qr_w,
    const float *qd_x, const float *qd_y, const float *qd_z, const float *qd_w,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz
) {
    const float r0x = qr_x[i0], r0y = qr_y[i0], r0z = qr_z[i0], r0w = qr_w[i0];
    const float r1x = qr_x[i1], r1y = qr_y[i1], r1z = qr_z[i1], r1w = qr_w[i1];
    const float r2x = qr_x[i2], r2y = qr_y[i2], r2z = qr_z[i2], r2w = qr_w[i2];
    const float r3x = qr_x[i3], r3y = qr_y[i3], r3z = qr_z[i3], r3w = qr_w[i3];

    const float d0x = qd_x[i0], d0y = qd_y[i0], d0z = qd_z[i0], d0w = qd_w[i0];
    const float d1x = qd_x[i1], d1y = qd_y[i1], d1z = qd_z[i1], d1w = qd_w[i1];
    const float d2x = qd_x[i2], d2y = qd_y[i2], d2z = qd_z[i2], d2w = qd_w[i2];
    const float d3x = qd_x[i3], d3y = qd_y[i3], d3z = qd_z[i3], d3w = qd_w[i3];

    const float dot01 = PHASE_FMAF(r0x, r1x, PHASE_FMAF(r0y, r1y, PHASE_FMAF(r0z, r1z, r0w * r1w)));
    const float dot02 = PHASE_FMAF(r0x, r2x, PHASE_FMAF(r0y, r2y, PHASE_FMAF(r0z, r2z, r0w * r2w)));
    const float dot03 = PHASE_FMAF(r0x, r3x, PHASE_FMAF(r0y, r3y, PHASE_FMAF(r0z, r3z, r0w * r3w)));

    const float s1 = (dot01 < 0.0f) ? -w1 : w1;
    const float s2 = (dot02 < 0.0f) ? -w2 : w2;
    const float s3 = (dot03 < 0.0f) ? -w3 : w3;

    float rx = PHASE_FMAF(w0, r0x, PHASE_FMAF(s1, r1x, PHASE_FMAF(s2, r2x, s3 * r3x)));
    float ry = PHASE_FMAF(w0, r0y, PHASE_FMAF(s1, r1y, PHASE_FMAF(s2, r2y, s3 * r3y)));
    float rz = PHASE_FMAF(w0, r0z, PHASE_FMAF(s1, r1z, PHASE_FMAF(s2, r2z, s3 * r3z)));
    float rw = PHASE_FMAF(w0, r0w, PHASE_FMAF(s1, r1w, PHASE_FMAF(s2, r2w, s3 * r3w)));

    float dx = PHASE_FMAF(w0, d0x, PHASE_FMAF(s1, d1x, PHASE_FMAF(s2, d2x, s3 * d3x)));
    float dy = PHASE_FMAF(w0, d0y, PHASE_FMAF(s1, d1y, PHASE_FMAF(s2, d2y, s3 * d3y)));
    float dz = PHASE_FMAF(w0, d0z, PHASE_FMAF(s1, d1z, PHASE_FMAF(s2, d2z, s3 * d3z)));
    float dw = PHASE_FMAF(w0, d0w, PHASE_FMAF(s1, d1w, PHASE_FMAF(s2, d2w, s3 * d3w)));

    float len_sq = PHASE_FMAF(rx, rx, PHASE_FMAF(ry, ry, PHASE_FMAF(rz, rz, rw * rw)));
    float inv_len = (len_sq > 1e-12f) ? (1.0f / sqrtf(len_sq)) : 0.0f;
    rx *= inv_len; ry *= inv_len; rz *= inv_len; rw *= inv_len;
    dx *= inv_len; dy *= inv_len; dz *= inv_len; dw *= inv_len;

    float rd = PHASE_FMAF(rx, dx, PHASE_FMAF(ry, dy, PHASE_FMAF(rz, dz, rw * dw)));
    dx = PHASE_FMAF(-rd, rx, dx);
    dy = PHASE_FMAF(-rd, ry, dy);
    dz = PHASE_FMAF(-rd, rz, dz);
    dw = PHASE_FMAF(-rd, rw, dw);

    /* t = 2 * (d.xyz * r.w - r.xyz * d.w + cross(r.xyz, d.xyz)) */
    float cx_rd = PHASE_FMAF(ry, dz, -(rz * dy));
    float cy_rd = PHASE_FMAF(rz, dx, -(rx * dz));
    float cz_rd = PHASE_FMAF(rx, dy, -(ry * dx));
    float tx = 2.0f * PHASE_FMAF(dx, rw, PHASE_FMAF(-rx, dw, cx_rd));
    float ty = 2.0f * PHASE_FMAF(dy, rw, PHASE_FMAF(-ry, dw, cy_rd));
    float tz = 2.0f * PHASE_FMAF(dz, rw, PHASE_FMAF(-rz, dw, cz_rd));

    /* Rotate position: p + 2 * (rw * (r x p) + r x (r x p)) */
    float uvx = PHASE_FMAF(ry, pz, -(rz * py));
    float uvy = PHASE_FMAF(rz, px, -(rx * pz));
    float uvz = PHASE_FMAF(rx, py, -(ry * px));
    float uuvx = PHASE_FMAF(ry, uvz, -(rz * uvy));
    float uuvy = PHASE_FMAF(rz, uvx, -(rx * uvz));
    float uuvz = PHASE_FMAF(rx, uvy, -(ry * uvx));
    *out_px = PHASE_FMAF(2.0f, PHASE_FMAF(rw, uvx, uuvx), px) + tx;
    *out_py = PHASE_FMAF(2.0f, PHASE_FMAF(rw, uvy, uuvy), py) + ty;
    *out_pz = PHASE_FMAF(2.0f, PHASE_FMAF(rw, uvz, uuvz), pz) + tz;

    /* Rotate normal: n + 2 * (rw * (r x n) + r x (r x n)) */
    float nuvx = PHASE_FMAF(ry, nz, -(rz * ny));
    float nuvy = PHASE_FMAF(rz, nx, -(rx * nz));
    float nuvz = PHASE_FMAF(rx, ny, -(ry * nx));
    float nuuvx = PHASE_FMAF(ry, nuvz, -(rz * nuvy));
    float nuuvy = PHASE_FMAF(rz, nuvx, -(rx * nuvz));
    float nuuvz = PHASE_FMAF(rx, nuvy, -(ry * nuvx));
    *out_nx = PHASE_FMAF(2.0f, PHASE_FMAF(rw, nuvx, nuuvx), nx);
    *out_ny = PHASE_FMAF(2.0f, PHASE_FMAF(rw, nuvy, nuuvy), ny);
    *out_nz = PHASE_FMAF(2.0f, PHASE_FMAF(rw, nuvz, nuuvz), nz);
}

void phase_dqs_skinning_scalar(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *qr_x, const float *qr_y, const float *qr_z, const float *qr_w,
    const float *qd_x, const float *qd_y, const float *qd_z, const float *qd_w,
    size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t count
) {
    (void)num_bones;
    for (size_t i = 0u; i < count; ++i) {
        dqs_one_scalar(
            px[i], py[i], pz[i], nx[i], ny[i], nz[i],
            b0[i], b1[i], b2[i], b3[i],
            w0[i], w1[i], w2[i], w3[i],
            qr_x, qr_y, qr_z, qr_w,
            qd_x, qd_y, qd_z, qd_w,
            &out_px[i], &out_py[i], &out_pz[i],
            &out_nx[i], &out_ny[i], &out_nz[i]
        );
    }
}

static inline float clamp01(float x) {
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

static inline float sdf_rbox_scalar(float px, float py, float cx, float cy,
                                    float bx, float by, float r) {
    float qx = fabsf(px - cx) - bx;
    float qy = fabsf(py - cy) - by;
    float ox = (qx > 0.0f) ? qx : 0.0f;
    float oy = (qy > 0.0f) ? qy : 0.0f;
    float outside = sqrtf(PHASE_FMAF(ox, ox, oy * oy));
    float max_q = (qx > qy) ? qx : qy;
    float inside = (max_q < 0.0f) ? max_q : 0.0f;
    return outside + inside - r;
}

static inline void sdf_pixel_scalar(
    float px, float py,
    float *dr, float *dg, float *db, float *da,
    const phase_sdf_rect_t *prims, size_t num_prims
) {
    float r = *dr, g = *dg, b = *db, a = *da;
    for (size_t k = 0u; k < num_prims; ++k) {
        const phase_sdf_rect_t *p = &prims[k];
        float max_rad = (p->hx < p->hy) ? p->hx : p->hy;
        float rad = (p->radius < max_rad) ? p->radius : max_rad;
        if (rad < 0.0f) rad = 0.0f;
        float bx = p->hx - rad;
        float by = p->hy - rad;

        /* Soft Gaussian-approx drop shadow */
        if (p->shadow_blur > 1e-4f) {
            float ds = sdf_rbox_scalar(px - p->shadow_ox, py - p->shadow_oy,
                                       p->cx, p->cy, bx, by, rad);
            float u = clamp01((ds + p->shadow_blur) / (2.0f * p->shadow_blur));
            float s = 1.0f - u;
            float sh = s * s * PHASE_FMAF(-2.0f, s, 3.0f);
            sh = sh * sh;
            float sa = p->sa * sh;
            float inv_a = 1.0f - sa;
            r = PHASE_FMAF(p->sr, sa, r * inv_a);
            g = PHASE_FMAF(p->sg, sa, g * inv_a);
            b = PHASE_FMAF(p->sb, sa, b * inv_a);
            a = PHASE_FMAF(a, inv_a, sa);
        }

        /* Antialiased rounded rect */
        float d = sdf_rbox_scalar(px, py, p->cx, p->cy, bx, by, rad);
        float t = clamp01(0.5f - d);
        float cov = t * t * PHASE_FMAF(-2.0f, t, 3.0f);
        float ra = p->a * cov;
        float inv_a = 1.0f - ra;
        r = PHASE_FMAF(p->r, ra, r * inv_a);
        g = PHASE_FMAF(p->g, ra, g * inv_a);
        b = PHASE_FMAF(p->b, ra, b * inv_a);
        a = PHASE_FMAF(a, inv_a, ra);
    }
    *dr = r; *dg = g; *db = b; *da = a;
}

void phase_sdf_2d_composite_scalar(
    float *dst_r, float *dst_g, float *dst_b, float *dst_a,
    size_t width, size_t height,
    const phase_sdf_rect_t *prims, size_t num_prims
) {
    for (size_t y = 0u; y < height; ++y) {
        float py = (float)y + 0.5f;
        size_t row = y * width;
        for (size_t x = 0u; x < width; ++x) {
            float px = (float)x + 0.5f;
            size_t idx = row + x;
            sdf_pixel_scalar(px, py,
                             &dst_r[idx], &dst_g[idx], &dst_b[idx], &dst_a[idx],
                             prims, num_prims);
        }
    }
}

/* ============================================================================
 * Kernel A: SIMD Range Implementation
 * ============================================================================ */

static size_t cull_range(
    const float *cx, const float *cy, const float *cz,
    const float *radius,
    const float *cone_nx, const float *cone_ny, const float *cone_nz,
    const float *cone_cutoff,
    const float planes[24],
    float ex, float ey, float ez,
    uint8_t *visible,
    size_t start, size_t end
) {
    size_t i = start;
    size_t vis = 0u;

#if defined(PHASE_MESHLET_AVX512)
    const __m512 vex = _mm512_set1_ps(ex);
    const __m512 vey = _mm512_set1_ps(ey);
    const __m512 vez = _mm512_set1_ps(ez);
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 veps = _mm512_set1_ps(1e-12f);
    const __m512 pa0 = _mm512_set1_ps(planes[0]),  pb0 = _mm512_set1_ps(planes[1]),
                 pc0 = _mm512_set1_ps(planes[2]),  pd0 = _mm512_set1_ps(planes[3]);
    const __m512 pa1 = _mm512_set1_ps(planes[4]),  pb1 = _mm512_set1_ps(planes[5]),
                 pc1 = _mm512_set1_ps(planes[6]),  pd1 = _mm512_set1_ps(planes[7]);
    const __m512 pa2 = _mm512_set1_ps(planes[8]),  pb2 = _mm512_set1_ps(planes[9]),
                 pc2 = _mm512_set1_ps(planes[10]), pd2 = _mm512_set1_ps(planes[11]);
    const __m512 pa3 = _mm512_set1_ps(planes[12]), pb3 = _mm512_set1_ps(planes[13]),
                 pc3 = _mm512_set1_ps(planes[14]), pd3 = _mm512_set1_ps(planes[15]);
    const __m512 pa4 = _mm512_set1_ps(planes[16]), pb4 = _mm512_set1_ps(planes[17]),
                 pc4 = _mm512_set1_ps(planes[18]), pd4 = _mm512_set1_ps(planes[19]);
    const __m512 pa5 = _mm512_set1_ps(planes[20]), pb5 = _mm512_set1_ps(planes[21]),
                 pc5 = _mm512_set1_ps(planes[22]), pd5 = _mm512_set1_ps(planes[23]);

    for (; i + 16u <= end; i += 16u) {
        const __m512 x = _mm512_loadu_ps(cx + i);
        const __m512 y = _mm512_loadu_ps(cy + i);
        const __m512 z = _mm512_loadu_ps(cz + i);
        const __m512 neg_r = _mm512_sub_ps(_mm512_setzero_ps(), _mm512_loadu_ps(radius + i));

        __m512 d0 = _mm512_fmadd_ps(pa0, x, _mm512_fmadd_ps(pb0, y, _mm512_fmadd_ps(pc0, z, pd0)));
        __mmask16 m = _mm512_cmp_ps_mask(d0, neg_r, _CMP_GE_OQ);
        __m512 d1 = _mm512_fmadd_ps(pa1, x, _mm512_fmadd_ps(pb1, y, _mm512_fmadd_ps(pc1, z, pd1)));
        m = _mm512_kand(m, _mm512_cmp_ps_mask(d1, neg_r, _CMP_GE_OQ));
        __m512 d2 = _mm512_fmadd_ps(pa2, x, _mm512_fmadd_ps(pb2, y, _mm512_fmadd_ps(pc2, z, pd2)));
        m = _mm512_kand(m, _mm512_cmp_ps_mask(d2, neg_r, _CMP_GE_OQ));
        __m512 d3 = _mm512_fmadd_ps(pa3, x, _mm512_fmadd_ps(pb3, y, _mm512_fmadd_ps(pc3, z, pd3)));
        m = _mm512_kand(m, _mm512_cmp_ps_mask(d3, neg_r, _CMP_GE_OQ));
        __m512 d4 = _mm512_fmadd_ps(pa4, x, _mm512_fmadd_ps(pb4, y, _mm512_fmadd_ps(pc4, z, pd4)));
        m = _mm512_kand(m, _mm512_cmp_ps_mask(d4, neg_r, _CMP_GE_OQ));
        __m512 d5 = _mm512_fmadd_ps(pa5, x, _mm512_fmadd_ps(pb5, y, _mm512_fmadd_ps(pc5, z, pd5)));
        m = _mm512_kand(m, _mm512_cmp_ps_mask(d5, neg_r, _CMP_GE_OQ));

        const __m512 cnx = _mm512_loadu_ps(cone_nx + i);
        const __m512 cny = _mm512_loadu_ps(cone_ny + i);
        const __m512 cnz = _mm512_loadu_ps(cone_nz + i);
        const __m512 cut = _mm512_loadu_ps(cone_cutoff + i);

        const __m512 dx = _mm512_sub_ps(x, vex);
        const __m512 dy = _mm512_sub_ps(y, vey);
        const __m512 dz = _mm512_sub_ps(z, vez);
        const __m512 len_sq = _mm512_fmadd_ps(dx, dx, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dz, dz)));
        const __m512 len = _mm512_sqrt_ps(len_sq);
        const __m512 cdot = _mm512_fmadd_ps(dx, cnx, _mm512_fmadd_ps(dy, cny, _mm512_mul_ps(dz, cnz)));

        __mmask16 mc = _mm512_cmp_ps_mask(cut, vone, _CMP_GE_OQ);
        mc = _mm512_kor(mc, _mm512_cmp_ps_mask(len_sq, veps, _CMP_LE_OQ));
        mc = _mm512_kor(mc, _mm512_cmp_ps_mask(cdot, _mm512_mul_ps(cut, len), _CMP_LT_OQ));

        __mmask16 final_m = _mm512_kand(m, mc);
        vis += (size_t)__builtin_popcount((unsigned int)final_m);
        for (int k = 0; k < 16; ++k) {
            visible[i + (size_t)k] = (uint8_t)((final_m >> k) & 1u);
        }
    }

#elif defined(PHASE_MESHLET_AVX2)
    const __m256 vex = _mm256_set1_ps(ex);
    const __m256 vey = _mm256_set1_ps(ey);
    const __m256 vez = _mm256_set1_ps(ez);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 veps = _mm256_set1_ps(1e-12f);
    const __m256 pa0 = _mm256_set1_ps(planes[0]),  pb0 = _mm256_set1_ps(planes[1]),
                 pc0 = _mm256_set1_ps(planes[2]),  pd0 = _mm256_set1_ps(planes[3]);
    const __m256 pa1 = _mm256_set1_ps(planes[4]),  pb1 = _mm256_set1_ps(planes[5]),
                 pc1 = _mm256_set1_ps(planes[6]),  pd1 = _mm256_set1_ps(planes[7]);
    const __m256 pa2 = _mm256_set1_ps(planes[8]),  pb2 = _mm256_set1_ps(planes[9]),
                 pc2 = _mm256_set1_ps(planes[10]), pd2 = _mm256_set1_ps(planes[11]);
    const __m256 pa3 = _mm256_set1_ps(planes[12]), pb3 = _mm256_set1_ps(planes[13]),
                 pc3 = _mm256_set1_ps(planes[14]), pd3 = _mm256_set1_ps(planes[15]);
    const __m256 pa4 = _mm256_set1_ps(planes[16]), pb4 = _mm256_set1_ps(planes[17]),
                 pc4 = _mm256_set1_ps(planes[18]), pd4 = _mm256_set1_ps(planes[19]);
    const __m256 pa5 = _mm256_set1_ps(planes[20]), pb5 = _mm256_set1_ps(planes[21]),
                 pc5 = _mm256_set1_ps(planes[22]), pd5 = _mm256_set1_ps(planes[23]);

    for (; i + 8u <= end; i += 8u) {
        const __m256 x = _mm256_loadu_ps(cx + i);
        const __m256 y = _mm256_loadu_ps(cy + i);
        const __m256 z = _mm256_loadu_ps(cz + i);
        const __m256 neg_r = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_loadu_ps(radius + i));

        __m256 d0 = _mm256_fmadd_ps(pa0, x, _mm256_fmadd_ps(pb0, y, _mm256_fmadd_ps(pc0, z, pd0)));
        __m256 m = _mm256_cmp_ps(d0, neg_r, _CMP_GE_OQ);
        __m256 d1 = _mm256_fmadd_ps(pa1, x, _mm256_fmadd_ps(pb1, y, _mm256_fmadd_ps(pc1, z, pd1)));
        m = _mm256_and_ps(m, _mm256_cmp_ps(d1, neg_r, _CMP_GE_OQ));
        __m256 d2 = _mm256_fmadd_ps(pa2, x, _mm256_fmadd_ps(pb2, y, _mm256_fmadd_ps(pc2, z, pd2)));
        m = _mm256_and_ps(m, _mm256_cmp_ps(d2, neg_r, _CMP_GE_OQ));
        __m256 d3 = _mm256_fmadd_ps(pa3, x, _mm256_fmadd_ps(pb3, y, _mm256_fmadd_ps(pc3, z, pd3)));
        m = _mm256_and_ps(m, _mm256_cmp_ps(d3, neg_r, _CMP_GE_OQ));
        __m256 d4 = _mm256_fmadd_ps(pa4, x, _mm256_fmadd_ps(pb4, y, _mm256_fmadd_ps(pc4, z, pd4)));
        m = _mm256_and_ps(m, _mm256_cmp_ps(d4, neg_r, _CMP_GE_OQ));
        __m256 d5 = _mm256_fmadd_ps(pa5, x, _mm256_fmadd_ps(pb5, y, _mm256_fmadd_ps(pc5, z, pd5)));
        m = _mm256_and_ps(m, _mm256_cmp_ps(d5, neg_r, _CMP_GE_OQ));

        const __m256 cnx = _mm256_loadu_ps(cone_nx + i);
        const __m256 cny = _mm256_loadu_ps(cone_ny + i);
        const __m256 cnz = _mm256_loadu_ps(cone_nz + i);
        const __m256 cut = _mm256_loadu_ps(cone_cutoff + i);

        const __m256 dx = _mm256_sub_ps(x, vex);
        const __m256 dy = _mm256_sub_ps(y, vey);
        const __m256 dz = _mm256_sub_ps(z, vez);
        const __m256 len_sq = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dz, dz)));
        const __m256 len = _mm256_sqrt_ps(len_sq);
        const __m256 cdot = _mm256_fmadd_ps(dx, cnx, _mm256_fmadd_ps(dy, cny, _mm256_mul_ps(dz, cnz)));

        __m256 mc = _mm256_cmp_ps(cut, vone, _CMP_GE_OQ);
        mc = _mm256_or_ps(mc, _mm256_cmp_ps(len_sq, veps, _CMP_LE_OQ));
        mc = _mm256_or_ps(mc, _mm256_cmp_ps(cdot, _mm256_mul_ps(cut, len), _CMP_LT_OQ));

        int mask = _mm256_movemask_ps(_mm256_and_ps(m, mc));
        vis += (size_t)__builtin_popcount((unsigned int)mask);
        for (int k = 0; k < 8; ++k) {
            visible[i + (size_t)k] = (uint8_t)((mask >> k) & 1);
        }
    }

#elif defined(PHASE_MESHLET_NEON)
    const float32x4_t vex = vdupq_n_f32(ex);
    const float32x4_t vey = vdupq_n_f32(ey);
    const float32x4_t vez = vdupq_n_f32(ez);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t veps = vdupq_n_f32(1e-12f);

    for (; i + 4u <= end; i += 4u) {
        const float32x4_t x = vld1q_f32(cx + i);
        const float32x4_t y = vld1q_f32(cy + i);
        const float32x4_t z = vld1q_f32(cz + i);
        const float32x4_t neg_r = vnegq_f32(vld1q_f32(radius + i));

        uint32x4_t m = vdupq_n_u32(0xFFFFFFFFu);
        for (int p = 0; p < 6; ++p) {
            float32x4_t d = vdupq_n_f32(planes[p * 4 + 3]);
            d = vfmaq_f32(d, vdupq_n_f32(planes[p * 4 + 2]), z);
            d = vfmaq_f32(d, vdupq_n_f32(planes[p * 4 + 1]), y);
            d = vfmaq_f32(d, vdupq_n_f32(planes[p * 4 + 0]), x);
            m = vandq_u32(m, vcgeq_f32(d, neg_r));
        }

        const float32x4_t cnx = vld1q_f32(cone_nx + i);
        const float32x4_t cny = vld1q_f32(cone_ny + i);
        const float32x4_t cnz = vld1q_f32(cone_nz + i);
        const float32x4_t cut = vld1q_f32(cone_cutoff + i);

        const float32x4_t dx = vsubq_f32(x, vex);
        const float32x4_t dy = vsubq_f32(y, vey);
        const float32x4_t dz = vsubq_f32(z, vez);
        const float32x4_t len_sq = vfmaq_f32(vfmaq_f32(vmulq_f32(dz, dz), dy, dy), dx, dx);
#if defined(__aarch64__)
        const float32x4_t len = vsqrtq_f32(len_sq);
#else
        float32x4_t inv = vrsqrteq_f32(vmaxq_f32(len_sq, veps));
        inv = vmulq_f32(inv, vrsqrtsq_f32(vmulq_f32(len_sq, inv), inv));
        const float32x4_t len = vmulq_f32(len_sq, inv);
#endif
        const float32x4_t cdot = vfmaq_f32(vfmaq_f32(vmulq_f32(dz, cnz), dy, cny), dx, cnx);

        uint32x4_t mc = vcgeq_f32(cut, vone);
        mc = vorrq_u32(mc, vcleq_f32(len_sq, veps));
        mc = vorrq_u32(mc, vcltq_f32(cdot, vmulq_f32(cut, len)));

        uint32x4_t fm = vandq_u32(m, mc);
        uint8_t v0 = (uint8_t)(vgetq_lane_u32(fm, 0) & 1u);
        uint8_t v1 = (uint8_t)(vgetq_lane_u32(fm, 1) & 1u);
        uint8_t v2 = (uint8_t)(vgetq_lane_u32(fm, 2) & 1u);
        uint8_t v3 = (uint8_t)(vgetq_lane_u32(fm, 3) & 1u);
        visible[i + 0u] = v0;
        visible[i + 1u] = v1;
        visible[i + 2u] = v2;
        visible[i + 3u] = v3;
        vis += (size_t)(v0 + v1 + v2 + v3);
    }
#endif

    for (; i < end; ++i) {
        uint8_t v = cull_one_scalar(
            cx[i], cy[i], cz[i], radius[i],
            cone_nx[i], cone_ny[i], cone_nz[i], cone_cutoff[i],
            planes, ex, ey, ez
        );
        visible[i] = v;
        vis += (size_t)v;
    }
    return vis;
}

typedef struct {
    const float *cx, *cy, *cz, *radius;
    const float *cone_nx, *cone_ny, *cone_nz, *cone_cutoff;
    const float *planes;
    float ex, ey, ez;
    uint8_t *visible;
    size_t count;
    size_t chunk_vis[PHASE_MESHLET_MAX_CHUNKS];
} cull_task_t;

static void cull_chunk_fn(void *raw, size_t chunk_idx, size_t nchunks) {
    cull_task_t *t = (cull_task_t *)raw;
    size_t base = (t->count * chunk_idx) / nchunks;
    size_t end  = (t->count * (chunk_idx + 1u)) / nchunks;
    t->chunk_vis[chunk_idx] = cull_range(
        t->cx, t->cy, t->cz, t->radius,
        t->cone_nx, t->cone_ny, t->cone_nz, t->cone_cutoff,
        t->planes, t->ex, t->ey, t->ez,
        t->visible, base, end
    );
}

size_t phase_meshlet_cull_simd(
    const float *cx, const float *cy, const float *cz,
    const float *radius,
    const float *cone_nx, const float *cone_ny, const float *cone_nz,
    const float *cone_cutoff,
    const float planes[24],
    float ex, float ey, float ez,
    uint8_t *visible,
    size_t count
) {
    if (count == 0u) {
        return 0u;
    }
    size_t nchunks = compute_nchunks(count);
    if (nchunks <= 1u) {
        return cull_range(cx, cy, cz, radius,
                          cone_nx, cone_ny, cone_nz, cone_cutoff,
                          planes, ex, ey, ez, visible, 0u, count);
    }
    cull_task_t task;
    task.cx = cx; task.cy = cy; task.cz = cz; task.radius = radius;
    task.cone_nx = cone_nx; task.cone_ny = cone_ny; task.cone_nz = cone_nz;
    task.cone_cutoff = cone_cutoff;
    task.planes = planes;
    task.ex = ex; task.ey = ey; task.ez = ez;
    task.visible = visible;
    task.count = count;
    parallel_for_chunks(nchunks, cull_chunk_fn, &task);
    size_t total = 0u;
    for (size_t c = 0u; c < nchunks; ++c) {
        total += task.chunk_vis[c];
    }
    return total;
}

/* ============================================================================
 * Kernel B: 4-Bone Dual-Quaternion Skeletal Skinning (SIMD Range)
 * ============================================================================ */

static void dqs_range(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *qr_x, const float *qr_y, const float *qr_z, const float *qr_w,
    const float *qd_x, const float *qd_y, const float *qd_z, const float *qd_w,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t start, size_t end
) {
    size_t i = start;

#if defined(PHASE_MESHLET_AVX512)
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone  = _mm512_set1_ps(1.0f);
    const __m512 vtwo  = _mm512_set1_ps(2.0f);
    const __m512 veps  = _mm512_set1_ps(1e-12f);

    for (; i + 16u <= end; i += 16u) {
        const __m512i idx0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(b0 + i)));
        const __m512i idx1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(b1 + i)));
        const __m512i idx2 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(b2 + i)));
        const __m512i idx3 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(b3 + i)));

        const __m512 r0x = _mm512_i32gather_ps(idx0, qr_x, 4);
        const __m512 r0y = _mm512_i32gather_ps(idx0, qr_y, 4);
        const __m512 r0z = _mm512_i32gather_ps(idx0, qr_z, 4);
        const __m512 r0w = _mm512_i32gather_ps(idx0, qr_w, 4);

        const __m512 r1x = _mm512_i32gather_ps(idx1, qr_x, 4);
        const __m512 r1y = _mm512_i32gather_ps(idx1, qr_y, 4);
        const __m512 r1z = _mm512_i32gather_ps(idx1, qr_z, 4);
        const __m512 r1w = _mm512_i32gather_ps(idx1, qr_w, 4);

        const __m512 r2x = _mm512_i32gather_ps(idx2, qr_x, 4);
        const __m512 r2y = _mm512_i32gather_ps(idx2, qr_y, 4);
        const __m512 r2z = _mm512_i32gather_ps(idx2, qr_z, 4);
        const __m512 r2w = _mm512_i32gather_ps(idx2, qr_w, 4);

        const __m512 r3x = _mm512_i32gather_ps(idx3, qr_x, 4);
        const __m512 r3y = _mm512_i32gather_ps(idx3, qr_y, 4);
        const __m512 r3z = _mm512_i32gather_ps(idx3, qr_z, 4);
        const __m512 r3w = _mm512_i32gather_ps(idx3, qr_w, 4);

        const __m512 vw0 = _mm512_loadu_ps(w0 + i);
        const __m512 vw1 = _mm512_loadu_ps(w1 + i);
        const __m512 vw2 = _mm512_loadu_ps(w2 + i);
        const __m512 vw3 = _mm512_loadu_ps(w3 + i);

        const __m512 dot01 = _mm512_fmadd_ps(r0x, r1x, _mm512_fmadd_ps(r0y, r1y, _mm512_fmadd_ps(r0z, r1z, _mm512_mul_ps(r0w, r1w))));
        const __m512 dot02 = _mm512_fmadd_ps(r0x, r2x, _mm512_fmadd_ps(r0y, r2y, _mm512_fmadd_ps(r0z, r2z, _mm512_mul_ps(r0w, r2w))));
        const __m512 dot03 = _mm512_fmadd_ps(r0x, r3x, _mm512_fmadd_ps(r0y, r3y, _mm512_fmadd_ps(r0z, r3z, _mm512_mul_ps(r0w, r3w))));

        const __m512 s1 = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(dot01, vzero, _CMP_LT_OQ), vw1, _mm512_sub_ps(vzero, vw1));
        const __m512 s2 = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(dot02, vzero, _CMP_LT_OQ), vw2, _mm512_sub_ps(vzero, vw2));
        const __m512 s3 = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(dot03, vzero, _CMP_LT_OQ), vw3, _mm512_sub_ps(vzero, vw3));

        __m512 rx = _mm512_fmadd_ps(vw0, r0x, _mm512_fmadd_ps(s1, r1x, _mm512_fmadd_ps(s2, r2x, _mm512_mul_ps(s3, r3x))));
        __m512 ry = _mm512_fmadd_ps(vw0, r0y, _mm512_fmadd_ps(s1, r1y, _mm512_fmadd_ps(s2, r2y, _mm512_mul_ps(s3, r3y))));
        __m512 rz = _mm512_fmadd_ps(vw0, r0z, _mm512_fmadd_ps(s1, r1z, _mm512_fmadd_ps(s2, r2z, _mm512_mul_ps(s3, r3z))));
        __m512 rw = _mm512_fmadd_ps(vw0, r0w, _mm512_fmadd_ps(s1, r1w, _mm512_fmadd_ps(s2, r2w, _mm512_mul_ps(s3, r3w))));

        const __m512 d0x = _mm512_i32gather_ps(idx0, qd_x, 4);
        const __m512 d0y = _mm512_i32gather_ps(idx0, qd_y, 4);
        const __m512 d0z = _mm512_i32gather_ps(idx0, qd_z, 4);
        const __m512 d0w = _mm512_i32gather_ps(idx0, qd_w, 4);

        const __m512 d1x = _mm512_i32gather_ps(idx1, qd_x, 4);
        const __m512 d1y = _mm512_i32gather_ps(idx1, qd_y, 4);
        const __m512 d1z = _mm512_i32gather_ps(idx1, qd_z, 4);
        const __m512 d1w = _mm512_i32gather_ps(idx1, qd_w, 4);

        const __m512 d2x = _mm512_i32gather_ps(idx2, qd_x, 4);
        const __m512 d2y = _mm512_i32gather_ps(idx2, qd_y, 4);
        const __m512 d2z = _mm512_i32gather_ps(idx2, qd_z, 4);
        const __m512 d2w = _mm512_i32gather_ps(idx2, qd_w, 4);

        const __m512 d3x = _mm512_i32gather_ps(idx3, qd_x, 4);
        const __m512 d3y = _mm512_i32gather_ps(idx3, qd_y, 4);
        const __m512 d3z = _mm512_i32gather_ps(idx3, qd_z, 4);
        const __m512 d3w = _mm512_i32gather_ps(idx3, qd_w, 4);

        __m512 dx = _mm512_fmadd_ps(vw0, d0x, _mm512_fmadd_ps(s1, d1x, _mm512_fmadd_ps(s2, d2x, _mm512_mul_ps(s3, d3x))));
        __m512 dy = _mm512_fmadd_ps(vw0, d0y, _mm512_fmadd_ps(s1, d1y, _mm512_fmadd_ps(s2, d2y, _mm512_mul_ps(s3, d3y))));
        __m512 dz = _mm512_fmadd_ps(vw0, d0z, _mm512_fmadd_ps(s1, d1z, _mm512_fmadd_ps(s2, d2z, _mm512_mul_ps(s3, d3z))));
        __m512 dw = _mm512_fmadd_ps(vw0, d0w, _mm512_fmadd_ps(s1, d1w, _mm512_fmadd_ps(s2, d2w, _mm512_mul_ps(s3, d3w))));

        const __m512 len_sq = _mm512_fmadd_ps(rx, rx, _mm512_fmadd_ps(ry, ry, _mm512_fmadd_ps(rz, rz, _mm512_mul_ps(rw, rw))));
        const __mmask16 nz_m = _mm512_cmp_ps_mask(len_sq, veps, _CMP_GT_OQ);
        const __m512 inv_len = _mm512_mask_div_ps(vzero, nz_m, vone, _mm512_sqrt_ps(len_sq));

        rx = _mm512_mul_ps(rx, inv_len); ry = _mm512_mul_ps(ry, inv_len);
        rz = _mm512_mul_ps(rz, inv_len); rw = _mm512_mul_ps(rw, inv_len);
        dx = _mm512_mul_ps(dx, inv_len); dy = _mm512_mul_ps(dy, inv_len);
        dz = _mm512_mul_ps(dz, inv_len); dw = _mm512_mul_ps(dw, inv_len);

        const __m512 rd = _mm512_fmadd_ps(rx, dx, _mm512_fmadd_ps(ry, dy, _mm512_fmadd_ps(rz, dz, _mm512_mul_ps(rw, dw))));
        dx = _mm512_fnmadd_ps(rd, rx, dx);
        dy = _mm512_fnmadd_ps(rd, ry, dy);
        dz = _mm512_fnmadd_ps(rd, rz, dz);
        dw = _mm512_fnmadd_ps(rd, rw, dw);

        const __m512 cx_rd = _mm512_fmsub_ps(ry, dz, _mm512_mul_ps(rz, dy));
        const __m512 cy_rd = _mm512_fmsub_ps(rz, dx, _mm512_mul_ps(rx, dz));
        const __m512 cz_rd = _mm512_fmsub_ps(rx, dy, _mm512_mul_ps(ry, dx));
        const __m512 tx = _mm512_mul_ps(vtwo, _mm512_fmadd_ps(dx, rw, _mm512_fnmadd_ps(rx, dw, cx_rd)));
        const __m512 ty = _mm512_mul_ps(vtwo, _mm512_fmadd_ps(dy, rw, _mm512_fnmadd_ps(ry, dw, cy_rd)));
        const __m512 tz = _mm512_mul_ps(vtwo, _mm512_fmadd_ps(dz, rw, _mm512_fnmadd_ps(rz, dw, cz_rd)));

        const __m512 vpx = _mm512_loadu_ps(px + i);
        const __m512 vpy = _mm512_loadu_ps(py + i);
        const __m512 vpz = _mm512_loadu_ps(pz + i);
        const __m512 uvx = _mm512_fmsub_ps(ry, vpz, _mm512_mul_ps(rz, vpy));
        const __m512 uvy = _mm512_fmsub_ps(rz, vpx, _mm512_mul_ps(rx, vpz));
        const __m512 uvz = _mm512_fmsub_ps(rx, vpy, _mm512_mul_ps(ry, vpx));
        const __m512 uuvx = _mm512_fmsub_ps(ry, uvz, _mm512_mul_ps(rz, uvy));
        const __m512 uuvy = _mm512_fmsub_ps(rz, uvx, _mm512_mul_ps(rx, uvz));
        const __m512 uuvz = _mm512_fmsub_ps(rx, uvy, _mm512_mul_ps(ry, uvx));

        _mm512_storeu_ps(out_px + i, _mm512_add_ps(_mm512_fmadd_ps(vtwo, _mm512_fmadd_ps(rw, uvx, uuvx), vpx), tx));
        _mm512_storeu_ps(out_py + i, _mm512_add_ps(_mm512_fmadd_ps(vtwo, _mm512_fmadd_ps(rw, uvy, uuvy), vpy), ty));
        _mm512_storeu_ps(out_pz + i, _mm512_add_ps(_mm512_fmadd_ps(vtwo, _mm512_fmadd_ps(rw, uvz, uuvz), vpz), tz));

        const __m512 vnx = _mm512_loadu_ps(nx + i);
        const __m512 vny = _mm512_loadu_ps(ny + i);
        const __m512 vnz = _mm512_loadu_ps(nz + i);
        const __m512 nuvx = _mm512_fmsub_ps(ry, vnz, _mm512_mul_ps(rz, vny));
        const __m512 nuvy = _mm512_fmsub_ps(rz, vnx, _mm512_mul_ps(rx, vnz));
        const __m512 nuvz = _mm512_fmsub_ps(rx, vny, _mm512_mul_ps(ry, vnx));
        const __m512 nuuvx = _mm512_fmsub_ps(ry, nuvz, _mm512_mul_ps(rz, nuvy));
        const __m512 nuuvy = _mm512_fmsub_ps(rz, nuvx, _mm512_mul_ps(rx, nuvz));
        const __m512 nuuvz = _mm512_fmsub_ps(rx, nuvy, _mm512_mul_ps(ry, nuvx));

        _mm512_storeu_ps(out_nx + i, _mm512_fmadd_ps(vtwo, _mm512_fmadd_ps(rw, nuvx, nuuvx), vnx));
        _mm512_storeu_ps(out_ny + i, _mm512_fmadd_ps(vtwo, _mm512_fmadd_ps(rw, nuvy, nuuvy), vny));
        _mm512_storeu_ps(out_nz + i, _mm512_fmadd_ps(vtwo, _mm512_fmadd_ps(rw, nuvz, nuuvz), vnz));
    }

#elif defined(PHASE_MESHLET_AVX2)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    const __m256 vtwo  = _mm256_set1_ps(2.0f);
    const __m256 veps  = _mm256_set1_ps(1e-12f);

    for (; i + 8u <= end; i += 8u) {
        const __m256i idx0 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(b0 + i)));
        const __m256i idx1 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(b1 + i)));
        const __m256i idx2 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(b2 + i)));
        const __m256i idx3 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(b3 + i)));

        const __m256 r0x = _mm256_i32gather_ps(qr_x, idx0, 4);
        const __m256 r0y = _mm256_i32gather_ps(qr_y, idx0, 4);
        const __m256 r0z = _mm256_i32gather_ps(qr_z, idx0, 4);
        const __m256 r0w = _mm256_i32gather_ps(qr_w, idx0, 4);

        const __m256 r1x = _mm256_i32gather_ps(qr_x, idx1, 4);
        const __m256 r1y = _mm256_i32gather_ps(qr_y, idx1, 4);
        const __m256 r1z = _mm256_i32gather_ps(qr_z, idx1, 4);
        const __m256 r1w = _mm256_i32gather_ps(qr_w, idx1, 4);

        const __m256 r2x = _mm256_i32gather_ps(qr_x, idx2, 4);
        const __m256 r2y = _mm256_i32gather_ps(qr_y, idx2, 4);
        const __m256 r2z = _mm256_i32gather_ps(qr_z, idx2, 4);
        const __m256 r2w = _mm256_i32gather_ps(qr_w, idx2, 4);

        const __m256 r3x = _mm256_i32gather_ps(qr_x, idx3, 4);
        const __m256 r3y = _mm256_i32gather_ps(qr_y, idx3, 4);
        const __m256 r3z = _mm256_i32gather_ps(qr_z, idx3, 4);
        const __m256 r3w = _mm256_i32gather_ps(qr_w, idx3, 4);

        const __m256 vw0 = _mm256_loadu_ps(w0 + i);
        const __m256 vw1 = _mm256_loadu_ps(w1 + i);
        const __m256 vw2 = _mm256_loadu_ps(w2 + i);
        const __m256 vw3 = _mm256_loadu_ps(w3 + i);

        const __m256 dot01 = _mm256_fmadd_ps(r0x, r1x, _mm256_fmadd_ps(r0y, r1y, _mm256_fmadd_ps(r0z, r1z, _mm256_mul_ps(r0w, r1w))));
        const __m256 dot02 = _mm256_fmadd_ps(r0x, r2x, _mm256_fmadd_ps(r0y, r2y, _mm256_fmadd_ps(r0z, r2z, _mm256_mul_ps(r0w, r2w))));
        const __m256 dot03 = _mm256_fmadd_ps(r0x, r3x, _mm256_fmadd_ps(r0y, r3y, _mm256_fmadd_ps(r0z, r3z, _mm256_mul_ps(r0w, r3w))));

        const __m256 s1 = _mm256_blendv_ps(vw1, _mm256_sub_ps(vzero, vw1), _mm256_cmp_ps(dot01, vzero, _CMP_LT_OQ));
        const __m256 s2 = _mm256_blendv_ps(vw2, _mm256_sub_ps(vzero, vw2), _mm256_cmp_ps(dot02, vzero, _CMP_LT_OQ));
        const __m256 s3 = _mm256_blendv_ps(vw3, _mm256_sub_ps(vzero, vw3), _mm256_cmp_ps(dot03, vzero, _CMP_LT_OQ));

        __m256 rx = _mm256_fmadd_ps(vw0, r0x, _mm256_fmadd_ps(s1, r1x, _mm256_fmadd_ps(s2, r2x, _mm256_mul_ps(s3, r3x))));
        __m256 ry = _mm256_fmadd_ps(vw0, r0y, _mm256_fmadd_ps(s1, r1y, _mm256_fmadd_ps(s2, r2y, _mm256_mul_ps(s3, r3y))));
        __m256 rz = _mm256_fmadd_ps(vw0, r0z, _mm256_fmadd_ps(s1, r1z, _mm256_fmadd_ps(s2, r2z, _mm256_mul_ps(s3, r3z))));
        __m256 rw = _mm256_fmadd_ps(vw0, r0w, _mm256_fmadd_ps(s1, r1w, _mm256_fmadd_ps(s2, r2w, _mm256_mul_ps(s3, r3w))));

        const __m256 d0x = _mm256_i32gather_ps(qd_x, idx0, 4);
        const __m256 d0y = _mm256_i32gather_ps(qd_y, idx0, 4);
        const __m256 d0z = _mm256_i32gather_ps(qd_z, idx0, 4);
        const __m256 d0w = _mm256_i32gather_ps(qd_w, idx0, 4);

        const __m256 d1x = _mm256_i32gather_ps(qd_x, idx1, 4);
        const __m256 d1y = _mm256_i32gather_ps(qd_y, idx1, 4);
        const __m256 d1z = _mm256_i32gather_ps(qd_z, idx1, 4);
        const __m256 d1w = _mm256_i32gather_ps(qd_w, idx1, 4);

        const __m256 d2x = _mm256_i32gather_ps(qd_x, idx2, 4);
        const __m256 d2y = _mm256_i32gather_ps(qd_y, idx2, 4);
        const __m256 d2z = _mm256_i32gather_ps(qd_z, idx2, 4);
        const __m256 d2w = _mm256_i32gather_ps(qd_w, idx2, 4);

        const __m256 d3x = _mm256_i32gather_ps(qd_x, idx3, 4);
        const __m256 d3y = _mm256_i32gather_ps(qd_y, idx3, 4);
        const __m256 d3z = _mm256_i32gather_ps(qd_z, idx3, 4);
        const __m256 d3w = _mm256_i32gather_ps(qd_w, idx3, 4);

        __m256 dx = _mm256_fmadd_ps(vw0, d0x, _mm256_fmadd_ps(s1, d1x, _mm256_fmadd_ps(s2, d2x, _mm256_mul_ps(s3, d3x))));
        __m256 dy = _mm256_fmadd_ps(vw0, d0y, _mm256_fmadd_ps(s1, d1y, _mm256_fmadd_ps(s2, d2y, _mm256_mul_ps(s3, d3y))));
        __m256 dz = _mm256_fmadd_ps(vw0, d0z, _mm256_fmadd_ps(s1, d1z, _mm256_fmadd_ps(s2, d2z, _mm256_mul_ps(s3, d3z))));
        __m256 dw = _mm256_fmadd_ps(vw0, d0w, _mm256_fmadd_ps(s1, d1w, _mm256_fmadd_ps(s2, d2w, _mm256_mul_ps(s3, d3w))));

        const __m256 len_sq = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, _mm256_mul_ps(rw, rw))));
        const __m256 nz_m = _mm256_cmp_ps(len_sq, veps, _CMP_GT_OQ);
        const __m256 inv_len = _mm256_and_ps(nz_m, _mm256_div_ps(vone, _mm256_sqrt_ps(_mm256_max_ps(len_sq, veps))));

        rx = _mm256_mul_ps(rx, inv_len); ry = _mm256_mul_ps(ry, inv_len);
        rz = _mm256_mul_ps(rz, inv_len); rw = _mm256_mul_ps(rw, inv_len);
        dx = _mm256_mul_ps(dx, inv_len); dy = _mm256_mul_ps(dy, inv_len);
        dz = _mm256_mul_ps(dz, inv_len); dw = _mm256_mul_ps(dw, inv_len);

        const __m256 rd = _mm256_fmadd_ps(rx, dx, _mm256_fmadd_ps(ry, dy, _mm256_fmadd_ps(rz, dz, _mm256_mul_ps(rw, dw))));
        dx = _mm256_fnmadd_ps(rd, rx, dx);
        dy = _mm256_fnmadd_ps(rd, ry, dy);
        dz = _mm256_fnmadd_ps(rd, rz, dz);
        dw = _mm256_fnmadd_ps(rd, rw, dw);

        const __m256 cx_rd = _mm256_fmsub_ps(ry, dz, _mm256_mul_ps(rz, dy));
        const __m256 cy_rd = _mm256_fmsub_ps(rz, dx, _mm256_mul_ps(rx, dz));
        const __m256 cz_rd = _mm256_fmsub_ps(rx, dy, _mm256_mul_ps(ry, dx));
        const __m256 tx = _mm256_mul_ps(vtwo, _mm256_fmadd_ps(dx, rw, _mm256_fnmadd_ps(rx, dw, cx_rd)));
        const __m256 ty = _mm256_mul_ps(vtwo, _mm256_fmadd_ps(dy, rw, _mm256_fnmadd_ps(ry, dw, cy_rd)));
        const __m256 tz = _mm256_mul_ps(vtwo, _mm256_fmadd_ps(dz, rw, _mm256_fnmadd_ps(rz, dw, cz_rd)));

        const __m256 vpx = _mm256_loadu_ps(px + i);
        const __m256 vpy = _mm256_loadu_ps(py + i);
        const __m256 vpz = _mm256_loadu_ps(pz + i);
        const __m256 uvx = _mm256_fmsub_ps(ry, vpz, _mm256_mul_ps(rz, vpy));
        const __m256 uvy = _mm256_fmsub_ps(rz, vpx, _mm256_mul_ps(rx, vpz));
        const __m256 uvz = _mm256_fmsub_ps(rx, vpy, _mm256_mul_ps(ry, vpx));
        const __m256 uuvx = _mm256_fmsub_ps(ry, uvz, _mm256_mul_ps(rz, uvy));
        const __m256 uuvy = _mm256_fmsub_ps(rz, uvx, _mm256_mul_ps(rx, uvz));
        const __m256 uuvz = _mm256_fmsub_ps(rx, uvy, _mm256_mul_ps(ry, uvx));

        _mm256_storeu_ps(out_px + i, _mm256_add_ps(_mm256_fmadd_ps(vtwo, _mm256_fmadd_ps(rw, uvx, uuvx), vpx), tx));
        _mm256_storeu_ps(out_py + i, _mm256_add_ps(_mm256_fmadd_ps(vtwo, _mm256_fmadd_ps(rw, uvy, uuvy), vpy), ty));
        _mm256_storeu_ps(out_pz + i, _mm256_add_ps(_mm256_fmadd_ps(vtwo, _mm256_fmadd_ps(rw, uvz, uuvz), vpz), tz));

        const __m256 vnx = _mm256_loadu_ps(nx + i);
        const __m256 vny = _mm256_loadu_ps(ny + i);
        const __m256 vnz = _mm256_loadu_ps(nz + i);
        const __m256 nuvx = _mm256_fmsub_ps(ry, vnz, _mm256_mul_ps(rz, vny));
        const __m256 nuvy = _mm256_fmsub_ps(rz, vnx, _mm256_mul_ps(rx, vnz));
        const __m256 nuvz = _mm256_fmsub_ps(rx, vny, _mm256_mul_ps(ry, vnx));
        const __m256 nuuvx = _mm256_fmsub_ps(ry, nuvz, _mm256_mul_ps(rz, nuvy));
        const __m256 nuuvy = _mm256_fmsub_ps(rz, nuvx, _mm256_mul_ps(rx, nuvz));
        const __m256 nuuvz = _mm256_fmsub_ps(rx, nuvy, _mm256_mul_ps(ry, nuvx));

        _mm256_storeu_ps(out_nx + i, _mm256_fmadd_ps(vtwo, _mm256_fmadd_ps(rw, nuvx, nuuvx), vnx));
        _mm256_storeu_ps(out_ny + i, _mm256_fmadd_ps(vtwo, _mm256_fmadd_ps(rw, nuvy, nuuvy), vny));
        _mm256_storeu_ps(out_nz + i, _mm256_fmadd_ps(vtwo, _mm256_fmadd_ps(rw, nuvz, nuuvz), vnz));
    }

#elif defined(PHASE_MESHLET_NEON)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    const float32x4_t vtwo  = vdupq_n_f32(2.0f);
    const float32x4_t veps  = vdupq_n_f32(1e-12f);

    for (; i + 4u <= end; i += 4u) {
        const float r0x_a[4] = {qr_x[b0[i+0]], qr_x[b0[i+1]], qr_x[b0[i+2]], qr_x[b0[i+3]]};
        const float r0y_a[4] = {qr_y[b0[i+0]], qr_y[b0[i+1]], qr_y[b0[i+2]], qr_y[b0[i+3]]};
        const float r0z_a[4] = {qr_z[b0[i+0]], qr_z[b0[i+1]], qr_z[b0[i+2]], qr_z[b0[i+3]]};
        const float r0w_a[4] = {qr_w[b0[i+0]], qr_w[b0[i+1]], qr_w[b0[i+2]], qr_w[b0[i+3]]};
        const float r1x_a[4] = {qr_x[b1[i+0]], qr_x[b1[i+1]], qr_x[b1[i+2]], qr_x[b1[i+3]]};
        const float r1y_a[4] = {qr_y[b1[i+0]], qr_y[b1[i+1]], qr_y[b1[i+2]], qr_y[b1[i+3]]};
        const float r1z_a[4] = {qr_z[b1[i+0]], qr_z[b1[i+1]], qr_z[b1[i+2]], qr_z[b1[i+3]]};
        const float r1w_a[4] = {qr_w[b1[i+0]], qr_w[b1[i+1]], qr_w[b1[i+2]], qr_w[b1[i+3]]};
        const float r2x_a[4] = {qr_x[b2[i+0]], qr_x[b2[i+1]], qr_x[b2[i+2]], qr_x[b2[i+3]]};
        const float r2y_a[4] = {qr_y[b2[i+0]], qr_y[b2[i+1]], qr_y[b2[i+2]], qr_y[b2[i+3]]};
        const float r2z_a[4] = {qr_z[b2[i+0]], qr_z[b2[i+1]], qr_z[b2[i+2]], qr_z[b2[i+3]]};
        const float r2w_a[4] = {qr_w[b2[i+0]], qr_w[b2[i+1]], qr_w[b2[i+2]], qr_w[b2[i+3]]};
        const float r3x_a[4] = {qr_x[b3[i+0]], qr_x[b3[i+1]], qr_x[b3[i+2]], qr_x[b3[i+3]]};
        const float r3y_a[4] = {qr_y[b3[i+0]], qr_y[b3[i+1]], qr_y[b3[i+2]], qr_y[b3[i+3]]};
        const float r3z_a[4] = {qr_z[b3[i+0]], qr_z[b3[i+1]], qr_z[b3[i+2]], qr_z[b3[i+3]]};
        const float r3w_a[4] = {qr_w[b3[i+0]], qr_w[b3[i+1]], qr_w[b3[i+2]], qr_w[b3[i+3]]};

        const float32x4_t r0x = vld1q_f32(r0x_a), r0y = vld1q_f32(r0y_a), r0z = vld1q_f32(r0z_a), r0w = vld1q_f32(r0w_a);
        const float32x4_t r1x = vld1q_f32(r1x_a), r1y = vld1q_f32(r1y_a), r1z = vld1q_f32(r1z_a), r1w = vld1q_f32(r1w_a);
        const float32x4_t r2x = vld1q_f32(r2x_a), r2y = vld1q_f32(r2y_a), r2z = vld1q_f32(r2z_a), r2w = vld1q_f32(r2w_a);
        const float32x4_t r3x = vld1q_f32(r3x_a), r3y = vld1q_f32(r3y_a), r3z = vld1q_f32(r3z_a), r3w = vld1q_f32(r3w_a);

        const float32x4_t vw0 = vld1q_f32(w0 + i);
        const float32x4_t vw1 = vld1q_f32(w1 + i);
        const float32x4_t vw2 = vld1q_f32(w2 + i);
        const float32x4_t vw3 = vld1q_f32(w3 + i);

        const float32x4_t dot01 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r0w, r1w), r0z, r1z), r0y, r1y), r0x, r1x);
        const float32x4_t dot02 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r0w, r2w), r0z, r2z), r0y, r2y), r0x, r2x);
        const float32x4_t dot03 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(r0w, r3w), r0z, r3z), r0y, r3y), r0x, r3x);

        const float32x4_t s1 = vbslq_f32(vcltq_f32(dot01, vzero), vnegq_f32(vw1), vw1);
        const float32x4_t s2 = vbslq_f32(vcltq_f32(dot02, vzero), vnegq_f32(vw2), vw2);
        const float32x4_t s3 = vbslq_f32(vcltq_f32(dot03, vzero), vnegq_f32(vw3), vw3);

        float32x4_t rx = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s3, r3x), s2, r2x), s1, r1x), vw0, r0x);
        float32x4_t ry = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s3, r3y), s2, r2y), s1, r1y), vw0, r0y);
        float32x4_t rz = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s3, r3z), s2, r2z), s1, r1z), vw0, r0z);
        float32x4_t rw = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s3, r3w), s2, r2w), s1, r1w), vw0, r0w);

        const float d0x_a[4] = {qd_x[b0[i+0]], qd_x[b0[i+1]], qd_x[b0[i+2]], qd_x[b0[i+3]]};
        const float d0y_a[4] = {qd_y[b0[i+0]], qd_y[b0[i+1]], qd_y[b0[i+2]], qd_y[b0[i+3]]};
        const float d0z_a[4] = {qd_z[b0[i+0]], qd_z[b0[i+1]], qd_z[b0[i+2]], qd_z[b0[i+3]]};
        const float d0w_a[4] = {qd_w[b0[i+0]], qd_w[b0[i+1]], qd_w[b0[i+2]], qd_w[b0[i+3]]};
        const float d1x_a[4] = {qd_x[b1[i+0]], qd_x[b1[i+1]], qd_x[b1[i+2]], qd_x[b1[i+3]]};
        const float d1y_a[4] = {qd_y[b1[i+0]], qd_y[b1[i+1]], qd_y[b1[i+2]], qd_y[b1[i+3]]};
        const float d1z_a[4] = {qd_z[b1[i+0]], qd_z[b1[i+1]], qd_z[b1[i+2]], qd_z[b1[i+3]]};
        const float d1w_a[4] = {qd_w[b1[i+0]], qd_w[b1[i+1]], qd_w[b1[i+2]], qd_w[b1[i+3]]};
        const float d2x_a[4] = {qd_x[b2[i+0]], qd_x[b2[i+1]], qd_x[b2[i+2]], qd_x[b2[i+3]]};
        const float d2y_a[4] = {qd_y[b2[i+0]], qd_y[b2[i+1]], qd_y[b2[i+2]], qd_y[b2[i+3]]};
        const float d2z_a[4] = {qd_z[b2[i+0]], qd_z[b2[i+1]], qd_z[b2[i+2]], qd_z[b2[i+3]]};
        const float d2w_a[4] = {qd_w[b2[i+0]], qd_w[b2[i+1]], qd_w[b2[i+2]], qd_w[b2[i+3]]};
        const float d3x_a[4] = {qd_x[b3[i+0]], qd_x[b3[i+1]], qd_x[b3[i+2]], qd_x[b3[i+3]]};
        const float d3y_a[4] = {qd_y[b3[i+0]], qd_y[b3[i+1]], qd_y[b3[i+2]], qd_y[b3[i+3]]};
        const float d3z_a[4] = {qd_z[b3[i+0]], qd_z[b3[i+1]], qd_z[b3[i+2]], qd_z[b3[i+3]]};
        const float d3w_a[4] = {qd_w[b3[i+0]], qd_w[b3[i+1]], qd_w[b3[i+2]], qd_w[b3[i+3]]};

        const float32x4_t d0x = vld1q_f32(d0x_a), d0y = vld1q_f32(d0y_a), d0z = vld1q_f32(d0z_a), d0w = vld1q_f32(d0w_a);
        const float32x4_t d1x = vld1q_f32(d1x_a), d1y = vld1q_f32(d1y_a), d1z = vld1q_f32(d1z_a), d1w = vld1q_f32(d1w_a);
        const float32x4_t d2x = vld1q_f32(d2x_a), d2y = vld1q_f32(d2y_a), d2z = vld1q_f32(d2z_a), d2w = vld1q_f32(d2w_a);
        const float32x4_t d3x = vld1q_f32(d3x_a), d3y = vld1q_f32(d3y_a), d3z = vld1q_f32(d3z_a), d3w = vld1q_f32(d3w_a);

        float32x4_t dx = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s3, d3x), s2, d2x), s1, d1x), vw0, d0x);
        float32x4_t dy = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s3, d3y), s2, d2y), s1, d1y), vw0, d0y);
        float32x4_t dz = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s3, d3z), s2, d2z), s1, d1z), vw0, d0z);
        float32x4_t dw = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s3, d3w), s2, d2w), s1, d1w), vw0, d0w);

        const float32x4_t len_sq = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(rw, rw), rz, rz), ry, ry), rx, rx);
#if defined(__aarch64__)
        const float32x4_t safe_len = vsqrtq_f32(vmaxq_f32(len_sq, veps));
        const float32x4_t inv_len = vbslq_f32(vcgtq_f32(len_sq, veps), vdivq_f32(vone, safe_len), vzero);
#else
        float32x4_t inv = vrsqrteq_f32(vmaxq_f32(len_sq, veps));
        inv = vmulq_f32(inv, vrsqrtsq_f32(vmulq_f32(vmaxq_f32(len_sq, veps), inv), inv));
        inv = vmulq_f32(inv, vrsqrtsq_f32(vmulq_f32(vmaxq_f32(len_sq, veps), inv), inv));
        const float32x4_t inv_len = vbslq_f32(vcgtq_f32(len_sq, veps), inv, vzero);
#endif

        rx = vmulq_f32(rx, inv_len); ry = vmulq_f32(ry, inv_len);
        rz = vmulq_f32(rz, inv_len); rw = vmulq_f32(rw, inv_len);
        dx = vmulq_f32(dx, inv_len); dy = vmulq_f32(dy, inv_len);
        dz = vmulq_f32(dz, inv_len); dw = vmulq_f32(dw, inv_len);

        const float32x4_t rd = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(rw, dw), rz, dz), ry, dy), rx, dx);
        dx = vfmsq_f32(dx, rd, rx);
        dy = vfmsq_f32(dy, rd, ry);
        dz = vfmsq_f32(dz, rd, rz);
        dw = vfmsq_f32(dw, rd, rw);

        const float32x4_t cx_rd = vfmsq_f32(vmulq_f32(ry, dz), rz, dy);
        const float32x4_t cy_rd = vfmsq_f32(vmulq_f32(rz, dx), rx, dz);
        const float32x4_t cz_rd = vfmsq_f32(vmulq_f32(rx, dy), ry, dx);
        const float32x4_t tx = vmulq_f32(vtwo, vfmaq_f32(vfmsq_f32(cx_rd, rx, dw), dx, rw));
        const float32x4_t ty = vmulq_f32(vtwo, vfmaq_f32(vfmsq_f32(cy_rd, ry, dw), dy, rw));
        const float32x4_t tz = vmulq_f32(vtwo, vfmaq_f32(vfmsq_f32(cz_rd, rz, dw), dz, rw));

        const float32x4_t vpx = vld1q_f32(px + i);
        const float32x4_t vpy = vld1q_f32(py + i);
        const float32x4_t vpz = vld1q_f32(pz + i);
        const float32x4_t uvx = vfmsq_f32(vmulq_f32(ry, vpz), rz, vpy);
        const float32x4_t uvy = vfmsq_f32(vmulq_f32(rz, vpx), rx, vpz);
        const float32x4_t uvz = vfmsq_f32(vmulq_f32(rx, vpy), ry, vpx);
        const float32x4_t uuvx = vfmsq_f32(vmulq_f32(ry, uvz), rz, uvy);
        const float32x4_t uuvy = vfmsq_f32(vmulq_f32(rz, uvx), rx, uvz);
        const float32x4_t uuvz = vfmsq_f32(vmulq_f32(rx, uvy), ry, uvx);

        vst1q_f32(out_px + i, vaddq_f32(vfmaq_f32(vpx, vtwo, vfmaq_f32(uuvx, rw, uvx)), tx));
        vst1q_f32(out_py + i, vaddq_f32(vfmaq_f32(vpy, vtwo, vfmaq_f32(uuvy, rw, uvy)), ty));
        vst1q_f32(out_pz + i, vaddq_f32(vfmaq_f32(vpz, vtwo, vfmaq_f32(uuvz, rw, uvz)), tz));

        const float32x4_t vnx = vld1q_f32(nx + i);
        const float32x4_t vny = vld1q_f32(ny + i);
        const float32x4_t vnz = vld1q_f32(nz + i);
        const float32x4_t nuvx = vfmsq_f32(vmulq_f32(ry, vnz), rz, vny);
        const float32x4_t nuvy = vfmsq_f32(vmulq_f32(rz, vnx), rx, vnz);
        const float32x4_t nuvz = vfmsq_f32(vmulq_f32(rx, vny), ry, vnx);
        const float32x4_t nuuvx = vfmsq_f32(vmulq_f32(ry, nuvz), rz, nuvy);
        const float32x4_t nuuvy = vfmsq_f32(vmulq_f32(rz, nuvx), rx, nuvz);
        const float32x4_t nuuvz = vfmsq_f32(vmulq_f32(rx, nuvy), ry, nuvx);

        vst1q_f32(out_nx + i, vfmaq_f32(vnx, vtwo, vfmaq_f32(nuuvx, rw, nuvx)));
        vst1q_f32(out_ny + i, vfmaq_f32(vny, vtwo, vfmaq_f32(nuuvy, rw, nuvy)));
        vst1q_f32(out_nz + i, vfmaq_f32(vnz, vtwo, vfmaq_f32(nuuvz, rw, nuvz)));
    }
#endif

    for (; i < end; ++i) {
        dqs_one_scalar(
            px[i], py[i], pz[i], nx[i], ny[i], nz[i],
            b0[i], b1[i], b2[i], b3[i],
            w0[i], w1[i], w2[i], w3[i],
            qr_x, qr_y, qr_z, qr_w,
            qd_x, qd_y, qd_z, qd_w,
            &out_px[i], &out_py[i], &out_pz[i],
            &out_nx[i], &out_ny[i], &out_nz[i]
        );
    }
}

typedef struct {
    const float *px, *py, *pz, *nx, *ny, *nz;
    const uint16_t *b0, *b1, *b2, *b3;
    const float *w0, *w1, *w2, *w3;
    const float *qr_x, *qr_y, *qr_z, *qr_w;
    const float *qd_x, *qd_y, *qd_z, *qd_w;
    float *out_px, *out_py, *out_pz;
    float *out_nx, *out_ny, *out_nz;
    size_t count;
} dqs_task_t;

static void dqs_chunk_fn(void *raw, size_t chunk_idx, size_t nchunks) {
    const dqs_task_t *t = (const dqs_task_t *)raw;
    size_t base = (t->count * chunk_idx) / nchunks;
    size_t end  = (t->count * (chunk_idx + 1u)) / nchunks;
    dqs_range(
        t->px, t->py, t->pz, t->nx, t->ny, t->nz,
        t->b0, t->b1, t->b2, t->b3,
        t->w0, t->w1, t->w2, t->w3,
        t->qr_x, t->qr_y, t->qr_z, t->qr_w,
        t->qd_x, t->qd_y, t->qd_z, t->qd_w,
        t->out_px, t->out_py, t->out_pz,
        t->out_nx, t->out_ny, t->out_nz,
        base, end
    );
}

void phase_dqs_skinning_simd(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *qr_x, const float *qr_y, const float *qr_z, const float *qr_w,
    const float *qd_x, const float *qd_y, const float *qd_z, const float *qd_w,
    size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t count
) {
    (void)num_bones;
    if (count == 0u) {
        return;
    }
    size_t nchunks = compute_nchunks(count);
    if (nchunks <= 1u) {
        dqs_range(px, py, pz, nx, ny, nz,
                  b0, b1, b2, b3, w0, w1, w2, w3,
                  qr_x, qr_y, qr_z, qr_w, qd_x, qd_y, qd_z, qd_w,
                  out_px, out_py, out_pz, out_nx, out_ny, out_nz,
                  0u, count);
        return;
    }
    dqs_task_t task;
    task.px = px; task.py = py; task.pz = pz;
    task.nx = nx; task.ny = ny; task.nz = nz;
    task.b0 = b0; task.b1 = b1; task.b2 = b2; task.b3 = b3;
    task.w0 = w0; task.w1 = w1; task.w2 = w2; task.w3 = w3;
    task.qr_x = qr_x; task.qr_y = qr_y; task.qr_z = qr_z; task.qr_w = qr_w;
    task.qd_x = qd_x; task.qd_y = qd_y; task.qd_z = qd_z; task.qd_w = qd_w;
    task.out_px = out_px; task.out_py = out_py; task.out_pz = out_pz;
    task.out_nx = out_nx; task.out_ny = out_ny; task.out_nz = out_nz;
    task.count = count;
    parallel_for_chunks(nchunks, dqs_chunk_fn, &task);
}

/* ============================================================================
 * Kernel C: 2D SDF Rounded-Rect + Soft Drop-Shadow Tile Compositor
 * ============================================================================ */

static void sdf_rows_range(
    float *dst_r, float *dst_g, float *dst_b, float *dst_a,
    size_t width, size_t y_start, size_t y_end,
    const phase_sdf_rect_t *prims, size_t num_prims
) {
#if defined(PHASE_MESHLET_AVX512)
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone  = _mm512_set1_ps(1.0f);
    const __m512 vhalf = _mm512_set1_ps(0.5f);
    const __m512 vthree = _mm512_set1_ps(3.0f);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vlanes = _mm512_setr_ps(
        0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f,
        8.5f, 9.5f, 10.5f, 11.5f, 12.5f, 13.5f, 14.5f, 15.5f
    );
#elif defined(PHASE_MESHLET_AVX2)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 vthree = _mm256_set1_ps(3.0f);
    const __m256 vneg2 = _mm256_set1_ps(-2.0f);
    const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vlanes = _mm256_setr_ps(
        0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f
    );
#elif defined(PHASE_MESHLET_NEON)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vthree = vdupq_n_f32(3.0f);
    const float32x4_t vneg2 = vdupq_n_f32(-2.0f);
    const float x_init[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    const float32x4_t vlanes = vld1q_f32(x_init);
#endif

    for (size_t y = y_start; y < y_end; ++y) {
        const float py_s = (float)y + 0.5f;
        const size_t row = y * width;
        size_t x = 0u;

#if defined(PHASE_MESHLET_AVX512)
        const __m512 vpy = _mm512_set1_ps(py_s);
        for (; x + 16u <= width; x += 16u) {
            const size_t idx = row + x;
            const __m512 vpx = _mm512_add_ps(_mm512_set1_ps((float)x), vlanes);
            __m512 dr = _mm512_loadu_ps(dst_r + idx);
            __m512 dg = _mm512_loadu_ps(dst_g + idx);
            __m512 db = _mm512_loadu_ps(dst_b + idx);
            __m512 da = _mm512_loadu_ps(dst_a + idx);

            for (size_t k = 0u; k < num_prims; ++k) {
                const phase_sdf_rect_t *p = &prims[k];
                float max_rad = (p->hx < p->hy) ? p->hx : p->hy;
                float rad_s = (p->radius < max_rad) ? p->radius : max_rad;
                if (rad_s < 0.0f) rad_s = 0.0f;
                const __m512 vcx = _mm512_set1_ps(p->cx);
                const __m512 vcy = _mm512_set1_ps(p->cy);
                const __m512 vbx = _mm512_set1_ps(p->hx - rad_s);
                const __m512 vby = _mm512_set1_ps(p->hy - rad_s);
                const __m512 vrad = _mm512_set1_ps(rad_s);

                if (p->shadow_blur > 1e-4f) {
                    const __m512 spx = _mm512_sub_ps(vpx, _mm512_set1_ps(p->shadow_ox));
                    const __m512 spy = _mm512_sub_ps(vpy, _mm512_set1_ps(p->shadow_oy));
                    const __m512 qx = _mm512_sub_ps(_mm512_and_ps(_mm512_sub_ps(spx, vcx), vabs_mask), vbx);
                    const __m512 qy = _mm512_sub_ps(_mm512_and_ps(_mm512_sub_ps(spy, vcy), vabs_mask), vby);
                    const __m512 ox = _mm512_max_ps(qx, vzero);
                    const __m512 oy = _mm512_max_ps(qy, vzero);
                    const __m512 outside = _mm512_sqrt_ps(_mm512_fmadd_ps(ox, ox, _mm512_mul_ps(oy, oy)));
                    const __m512 inside = _mm512_min_ps(_mm512_max_ps(qx, qy), vzero);
                    const __m512 ds = _mm512_sub_ps(_mm512_add_ps(outside, inside), vrad);

                    const __m512 vblur = _mm512_set1_ps(p->shadow_blur);
                    const __m512 vinv2b = _mm512_set1_ps(1.0f / (2.0f * p->shadow_blur));
                    const __m512 u = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_add_ps(ds, vblur), vinv2b), vzero), vone);
                    const __m512 s = _mm512_sub_ps(vone, u);
                    __m512 sh = _mm512_mul_ps(_mm512_mul_ps(s, s), _mm512_fmadd_ps(vneg2, s, vthree));
                    sh = _mm512_mul_ps(sh, sh);
                    const __m512 sa = _mm512_mul_ps(_mm512_set1_ps(p->sa), sh);
                    const __m512 inv_a = _mm512_sub_ps(vone, sa);
                    dr = _mm512_fmadd_ps(_mm512_set1_ps(p->sr), sa, _mm512_mul_ps(dr, inv_a));
                    dg = _mm512_fmadd_ps(_mm512_set1_ps(p->sg), sa, _mm512_mul_ps(dg, inv_a));
                    db = _mm512_fmadd_ps(_mm512_set1_ps(p->sb), sa, _mm512_mul_ps(db, inv_a));
                    da = _mm512_fmadd_ps(da, inv_a, sa);
                }

                const __m512 qx = _mm512_sub_ps(_mm512_and_ps(_mm512_sub_ps(vpx, vcx), vabs_mask), vbx);
                const __m512 qy = _mm512_sub_ps(_mm512_and_ps(_mm512_sub_ps(vpy, vcy), vabs_mask), vby);
                const __m512 ox = _mm512_max_ps(qx, vzero);
                const __m512 oy = _mm512_max_ps(qy, vzero);
                const __m512 outside = _mm512_sqrt_ps(_mm512_fmadd_ps(ox, ox, _mm512_mul_ps(oy, oy)));
                const __m512 inside = _mm512_min_ps(_mm512_max_ps(qx, qy), vzero);
                const __m512 d = _mm512_sub_ps(_mm512_add_ps(outside, inside), vrad);

                const __m512 t = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(vhalf, d), vzero), vone);
                const __m512 cov = _mm512_mul_ps(_mm512_mul_ps(t, t), _mm512_fmadd_ps(vneg2, t, vthree));
                const __m512 ra = _mm512_mul_ps(_mm512_set1_ps(p->a), cov);
                const __m512 inv_a = _mm512_sub_ps(vone, ra);
                dr = _mm512_fmadd_ps(_mm512_set1_ps(p->r), ra, _mm512_mul_ps(dr, inv_a));
                dg = _mm512_fmadd_ps(_mm512_set1_ps(p->g), ra, _mm512_mul_ps(dg, inv_a));
                db = _mm512_fmadd_ps(_mm512_set1_ps(p->b), ra, _mm512_mul_ps(db, inv_a));
                da = _mm512_fmadd_ps(da, inv_a, ra);
            }

            _mm512_storeu_ps(dst_r + idx, dr);
            _mm512_storeu_ps(dst_g + idx, dg);
            _mm512_storeu_ps(dst_b + idx, db);
            _mm512_storeu_ps(dst_a + idx, da);
        }

#elif defined(PHASE_MESHLET_AVX2)
        const __m256 vpy = _mm256_set1_ps(py_s);
        for (; x + 8u <= width; x += 8u) {
            const size_t idx = row + x;
            const __m256 vpx = _mm256_add_ps(_mm256_set1_ps((float)x), vlanes);
            __m256 dr = _mm256_loadu_ps(dst_r + idx);
            __m256 dg = _mm256_loadu_ps(dst_g + idx);
            __m256 db = _mm256_loadu_ps(dst_b + idx);
            __m256 da = _mm256_loadu_ps(dst_a + idx);

            for (size_t k = 0u; k < num_prims; ++k) {
                const phase_sdf_rect_t *p = &prims[k];
                float max_rad = (p->hx < p->hy) ? p->hx : p->hy;
                float rad_s = (p->radius < max_rad) ? p->radius : max_rad;
                if (rad_s < 0.0f) rad_s = 0.0f;
                const __m256 vcx = _mm256_set1_ps(p->cx);
                const __m256 vcy = _mm256_set1_ps(p->cy);
                const __m256 vbx = _mm256_set1_ps(p->hx - rad_s);
                const __m256 vby = _mm256_set1_ps(p->hy - rad_s);
                const __m256 vrad = _mm256_set1_ps(rad_s);

                if (p->shadow_blur > 1e-4f) {
                    const __m256 spx = _mm256_sub_ps(vpx, _mm256_set1_ps(p->shadow_ox));
                    const __m256 spy = _mm256_sub_ps(vpy, _mm256_set1_ps(p->shadow_oy));
                    const __m256 qx = _mm256_sub_ps(_mm256_and_ps(_mm256_sub_ps(spx, vcx), vabs_mask), vbx);
                    const __m256 qy = _mm256_sub_ps(_mm256_and_ps(_mm256_sub_ps(spy, vcy), vabs_mask), vby);
                    const __m256 ox = _mm256_max_ps(qx, vzero);
                    const __m256 oy = _mm256_max_ps(qy, vzero);
                    const __m256 outside = _mm256_sqrt_ps(_mm256_fmadd_ps(ox, ox, _mm256_mul_ps(oy, oy)));
                    const __m256 inside = _mm256_min_ps(_mm256_max_ps(qx, qy), vzero);
                    const __m256 ds = _mm256_sub_ps(_mm256_add_ps(outside, inside), vrad);

                    const __m256 vblur = _mm256_set1_ps(p->shadow_blur);
                    const __m256 vinv2b = _mm256_set1_ps(1.0f / (2.0f * p->shadow_blur));
                    const __m256 u = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_add_ps(ds, vblur), vinv2b), vzero), vone);
                    const __m256 s = _mm256_sub_ps(vone, u);
                    __m256 sh = _mm256_mul_ps(_mm256_mul_ps(s, s), _mm256_fmadd_ps(vneg2, s, vthree));
                    sh = _mm256_mul_ps(sh, sh);
                    const __m256 sa = _mm256_mul_ps(_mm256_set1_ps(p->sa), sh);
                    const __m256 inv_a = _mm256_sub_ps(vone, sa);
                    dr = _mm256_fmadd_ps(_mm256_set1_ps(p->sr), sa, _mm256_mul_ps(dr, inv_a));
                    dg = _mm256_fmadd_ps(_mm256_set1_ps(p->sg), sa, _mm256_mul_ps(dg, inv_a));
                    db = _mm256_fmadd_ps(_mm256_set1_ps(p->sb), sa, _mm256_mul_ps(db, inv_a));
                    da = _mm256_fmadd_ps(da, inv_a, sa);
                }

                const __m256 qx = _mm256_sub_ps(_mm256_and_ps(_mm256_sub_ps(vpx, vcx), vabs_mask), vbx);
                const __m256 qy = _mm256_sub_ps(_mm256_and_ps(_mm256_sub_ps(vpy, vcy), vabs_mask), vby);
                const __m256 ox = _mm256_max_ps(qx, vzero);
                const __m256 oy = _mm256_max_ps(qy, vzero);
                const __m256 outside = _mm256_sqrt_ps(_mm256_fmadd_ps(ox, ox, _mm256_mul_ps(oy, oy)));
                const __m256 inside = _mm256_min_ps(_mm256_max_ps(qx, qy), vzero);
                const __m256 d = _mm256_sub_ps(_mm256_add_ps(outside, inside), vrad);

                const __m256 t = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(vhalf, d), vzero), vone);
                const __m256 cov = _mm256_mul_ps(_mm256_mul_ps(t, t), _mm256_fmadd_ps(vneg2, t, vthree));
                const __m256 ra = _mm256_mul_ps(_mm256_set1_ps(p->a), cov);
                const __m256 inv_a = _mm256_sub_ps(vone, ra);
                dr = _mm256_fmadd_ps(_mm256_set1_ps(p->r), ra, _mm256_mul_ps(dr, inv_a));
                dg = _mm256_fmadd_ps(_mm256_set1_ps(p->g), ra, _mm256_mul_ps(dg, inv_a));
                db = _mm256_fmadd_ps(_mm256_set1_ps(p->b), ra, _mm256_mul_ps(db, inv_a));
                da = _mm256_fmadd_ps(da, inv_a, ra);
            }

            _mm256_storeu_ps(dst_r + idx, dr);
            _mm256_storeu_ps(dst_g + idx, dg);
            _mm256_storeu_ps(dst_b + idx, db);
            _mm256_storeu_ps(dst_a + idx, da);
        }

#elif defined(PHASE_MESHLET_NEON)
        const float32x4_t vpy = vdupq_n_f32(py_s);
        for (; x + 4u <= width; x += 4u) {
            const size_t idx = row + x;
            const float32x4_t vpx = vaddq_f32(vdupq_n_f32((float)x), vlanes);
            float32x4_t dr = vld1q_f32(dst_r + idx);
            float32x4_t dg = vld1q_f32(dst_g + idx);
            float32x4_t db = vld1q_f32(dst_b + idx);
            float32x4_t da = vld1q_f32(dst_a + idx);

            for (size_t k = 0u; k < num_prims; ++k) {
                const phase_sdf_rect_t *p = &prims[k];
                float max_rad = (p->hx < p->hy) ? p->hx : p->hy;
                float rad_s = (p->radius < max_rad) ? p->radius : max_rad;
                if (rad_s < 0.0f) rad_s = 0.0f;
                const float32x4_t vcx = vdupq_n_f32(p->cx);
                const float32x4_t vcy = vdupq_n_f32(p->cy);
                const float32x4_t vbx = vdupq_n_f32(p->hx - rad_s);
                const float32x4_t vby = vdupq_n_f32(p->hy - rad_s);
                const float32x4_t vrad = vdupq_n_f32(rad_s);

                if (p->shadow_blur > 1e-4f) {
                    const float32x4_t spx = vsubq_f32(vpx, vdupq_n_f32(p->shadow_ox));
                    const float32x4_t spy = vsubq_f32(vpy, vdupq_n_f32(p->shadow_oy));
                    const float32x4_t qx = vsubq_f32(vabsq_f32(vsubq_f32(spx, vcx)), vbx);
                    const float32x4_t qy = vsubq_f32(vabsq_f32(vsubq_f32(spy, vcy)), vby);
                    const float32x4_t ox = vmaxq_f32(qx, vzero);
                    const float32x4_t oy = vmaxq_f32(qy, vzero);
                    const float32x4_t osq = vfmaq_f32(vmulq_f32(oy, oy), ox, ox);
#if defined(__aarch64__)
                    const float32x4_t outside = vsqrtq_f32(osq);
#else
                    float32x4_t inv = vrsqrteq_f32(vmaxq_f32(osq, vdupq_n_f32(1e-12f)));
                    inv = vmulq_f32(inv, vrsqrtsq_f32(vmulq_f32(osq, inv), inv));
                    const float32x4_t outside = vbslq_f32(vcgtq_f32(osq, vzero), vmulq_f32(osq, inv), vzero);
#endif
                    const float32x4_t inside = vminq_f32(vmaxq_f32(qx, qy), vzero);
                    const float32x4_t ds = vsubq_f32(vaddq_f32(outside, inside), vrad);

                    const float32x4_t vblur = vdupq_n_f32(p->shadow_blur);
                    const float32x4_t vinv2b = vdupq_n_f32(1.0f / (2.0f * p->shadow_blur));
                    const float32x4_t u = vminq_f32(vmaxq_f32(vmulq_f32(vaddq_f32(ds, vblur), vinv2b), vzero), vone);
                    const float32x4_t s = vsubq_f32(vone, u);
                    float32x4_t sh = vmulq_f32(vmulq_f32(s, s), vfmaq_f32(vthree, vneg2, s));
                    sh = vmulq_f32(sh, sh);
                    const float32x4_t sa = vmulq_f32(vdupq_n_f32(p->sa), sh);
                    const float32x4_t inv_a = vsubq_f32(vone, sa);
                    dr = vfmaq_f32(vmulq_f32(dr, inv_a), vdupq_n_f32(p->sr), sa);
                    dg = vfmaq_f32(vmulq_f32(dg, inv_a), vdupq_n_f32(p->sg), sa);
                    db = vfmaq_f32(vmulq_f32(db, inv_a), vdupq_n_f32(p->sb), sa);
                    da = vfmaq_f32(sa, da, inv_a);
                }

                const float32x4_t qx = vsubq_f32(vabsq_f32(vsubq_f32(vpx, vcx)), vbx);
                const float32x4_t qy = vsubq_f32(vabsq_f32(vsubq_f32(vpy, vcy)), vby);
                const float32x4_t ox = vmaxq_f32(qx, vzero);
                const float32x4_t oy = vmaxq_f32(qy, vzero);
                const float32x4_t osq = vfmaq_f32(vmulq_f32(oy, oy), ox, ox);
#if defined(__aarch64__)
                const float32x4_t outside = vsqrtq_f32(osq);
#else
                float32x4_t inv = vrsqrteq_f32(vmaxq_f32(osq, vdupq_n_f32(1e-12f)));
                inv = vmulq_f32(inv, vrsqrtsq_f32(vmulq_f32(osq, inv), inv));
                const float32x4_t outside = vbslq_f32(vcgtq_f32(osq, vzero), vmulq_f32(osq, inv), vzero);
#endif
                const float32x4_t inside = vminq_f32(vmaxq_f32(qx, qy), vzero);
                const float32x4_t d = vsubq_f32(vaddq_f32(outside, inside), vrad);

                const float32x4_t t = vminq_f32(vmaxq_f32(vsubq_f32(vhalf, d), vzero), vone);
                const float32x4_t cov = vmulq_f32(vmulq_f32(t, t), vfmaq_f32(vthree, vneg2, t));
                const float32x4_t ra = vmulq_f32(vdupq_n_f32(p->a), cov);
                const float32x4_t inv_a = vsubq_f32(vone, ra);
                dr = vfmaq_f32(vmulq_f32(dr, inv_a), vdupq_n_f32(p->r), ra);
                dg = vfmaq_f32(vmulq_f32(dg, inv_a), vdupq_n_f32(p->g), ra);
                db = vfmaq_f32(vmulq_f32(db, inv_a), vdupq_n_f32(p->b), ra);
                da = vfmaq_f32(ra, da, inv_a);
            }

            vst1q_f32(dst_r + idx, dr);
            vst1q_f32(dst_g + idx, dg);
            vst1q_f32(dst_b + idx, db);
            vst1q_f32(dst_a + idx, da);
        }
#endif

        for (; x < width; ++x) {
            const size_t idx = row + x;
            sdf_pixel_scalar((float)x + 0.5f, py_s,
                             &dst_r[idx], &dst_g[idx], &dst_b[idx], &dst_a[idx],
                             prims, num_prims);
        }
    }
}

typedef struct {
    float *dst_r, *dst_g, *dst_b, *dst_a;
    size_t width, height;
    const phase_sdf_rect_t *prims;
    size_t num_prims;
} sdf_task_t;

static void sdf_chunk_fn(void *raw, size_t chunk_idx, size_t nchunks) {
    const sdf_task_t *t = (const sdf_task_t *)raw;
    size_t y0 = (t->height * chunk_idx) / nchunks;
    size_t y1 = (t->height * (chunk_idx + 1u)) / nchunks;
    sdf_rows_range(t->dst_r, t->dst_g, t->dst_b, t->dst_a,
                   t->width, y0, y1, t->prims, t->num_prims);
}

void phase_sdf_2d_composite_simd(
    float *dst_r, float *dst_g, float *dst_b, float *dst_a,
    size_t width, size_t height,
    const phase_sdf_rect_t *prims, size_t num_prims
) {
    if (width == 0u || height == 0u || num_prims == 0u) {
        return;
    }
    size_t total_px = width * height;
    size_t nchunks = compute_nchunks(total_px);
    if (nchunks > height) {
        nchunks = height;
    }
    if (nchunks <= 1u) {
        sdf_rows_range(dst_r, dst_g, dst_b, dst_a, width, 0u, height,
                       prims, num_prims);
        return;
    }
    sdf_task_t task;
    task.dst_r = dst_r; task.dst_g = dst_g;
    task.dst_b = dst_b; task.dst_a = dst_a;
    task.width = width; task.height = height;
    task.prims = prims; task.num_prims = num_prims;
    parallel_for_chunks(nchunks, sdf_chunk_fn, &task);
}
