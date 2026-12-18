#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#pragma STDC FP_CONTRACT OFF

#include "phase_physics_simd.h"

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
#else
#include <pthread.h>
#include <unistd.h>
#endif

/* ============================================================================
 * Constants & Internal Helpers
 * ============================================================================ */

#define PHASE_PHYS_ALIGN          64u
#define PHASE_PHYS_MT_THRESHOLD   1024u
#define PHASE_PHYS_MAX_THREADS    64u

#define PHASE_HASH_P1             73856093u
#define PHASE_HASH_P2             19349663u
#define PHASE_HASH_P3             83492791u

#define PHASE_PEN_SLOP            0.001f
#define PHASE_PEN_PERCENT         0.4f
#define PHASE_WALL_FRIC_SCALE     0.15f

#if defined(__clang__)
#define PHASE_PHYS_NO_VECTORIZE _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
#define PHASE_PHYS_NO_VECTORIZE
#endif

static inline uint32_t round_up_16(uint32_t n) {
    return (n + 15u) & ~15u;
}

static inline size_t round_up_64_sz(size_t n) {
    return (n + 63u) & ~(size_t)63u;
}

static inline uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 64u) {
        return 64u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static inline uint32_t spatial_hash_coords(int32_t cx, int32_t cy, int32_t cz, uint32_t mask) {
    uint32_t hx = (uint32_t)cx * PHASE_HASH_P1;
    uint32_t hy = (uint32_t)cy * PHASE_HASH_P2;
    uint32_t hz = (uint32_t)cz * PHASE_HASH_P3;
    return (hx ^ hy ^ hz) & mask;
}

static inline int32_t coord_to_cell(float p, float inv_cell) {
    return (int32_t)floorf(p * inv_cell);
}

const char *phase_physics_isa_name(void) {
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
 * Multi-Threaded Dispatch: Static Zero-Alloc Pthread Pool (Linux/POSIX)
 *                          & GCD dispatch_apply_f (macOS)
 * ============================================================================ */

typedef void (*phase_phys_chunk_fn)(void *ctx, uint32_t chunk_idx, uint32_t num_chunks);

uint32_t phase_physics_default_threads(void) {
#if defined(__APPLE__)
    int ncpu = 1;
    size_t len = sizeof(ncpu);
    if (sysctlbyname("hw.logicalcpu", &ncpu, &len, NULL, 0) != 0 || ncpu < 1) {
        ncpu = 1;
    }
    if ((uint32_t)ncpu > PHASE_PHYS_MAX_THREADS) {
        return PHASE_PHYS_MAX_THREADS;
    }
    return (uint32_t)ncpu;
#else
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) {
        return 1u;
    }
    if ((uint32_t)ncpu > PHASE_PHYS_MAX_THREADS) {
        return PHASE_PHYS_MAX_THREADS;
    }
    return (uint32_t)ncpu;
#endif
}

#if defined(__APPLE__)

typedef struct gcd_dispatch_ctx {
    phase_phys_chunk_fn fn;
    void *user_ctx;
    uint32_t num_chunks;
} gcd_dispatch_ctx_t;

static void gcd_trampoline(void *raw_ctx, size_t idx) {
    gcd_dispatch_ctx_t *g = (gcd_dispatch_ctx_t *)raw_ctx;
    g->fn(g->user_ctx, (uint32_t)idx, g->num_chunks);
}

static void phase_phys_parallel_for(
    uint32_t num_threads,
    phase_phys_chunk_fn fn,
    void *user_ctx
) {
    if (num_threads <= 1u) {
        fn(user_ctx, 0u, 1u);
        return;
    }
    gcd_dispatch_ctx_t g;
    g.fn = fn;
    g.user_ctx = user_ctx;
    g.num_chunks = num_threads;
    dispatch_apply_f(
        (size_t)num_threads,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &g,
        gcd_trampoline
    );
}

void phase_physics_pool_shutdown(void) {
    /* GCD manages its own thread pool on macOS. */
}

#else /* Linux / POSIX static zero-alloc pthread pool */

typedef struct phase_phys_pool {
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t workers[PHASE_PHYS_MAX_THREADS];
    uint32_t worker_ids[PHASE_PHYS_MAX_THREADS];
    uint32_t num_workers; /* background workers (calling thread is chunk 0) */
    int initialized;
    int shutdown;

    /* Current dispatch job state */
    uint64_t generation;
    phase_phys_chunk_fn fn;
    void *user_ctx;
    uint32_t active_chunks;
    uint32_t pending_workers;
} phase_phys_pool_t;

static phase_phys_pool_t g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .num_workers = 0u,
    .initialized = 0,
    .shutdown = 0,
    .generation = 0u,
    .fn = NULL,
    .user_ctx = NULL,
    .active_chunks = 0u,
    .pending_workers = 0u
};

static void *phase_phys_worker_main(void *arg) {
    uint32_t worker_idx = *(const uint32_t *)arg; /* 1 .. num_workers */
    uint64_t seen_gen = 0u;

    for (;;) {
        phase_phys_chunk_fn fn = NULL;
        void *user_ctx = NULL;
        uint32_t active_chunks = 0u;

        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.shutdown && g_pool.generation == seen_gen) {
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
        }
        if (g_pool.shutdown) {
            pthread_mutex_unlock(&g_pool.mu);
            break;
        }
        seen_gen = g_pool.generation;
        fn = g_pool.fn;
        user_ctx = g_pool.user_ctx;
        active_chunks = g_pool.active_chunks;
        pthread_mutex_unlock(&g_pool.mu);

        if (worker_idx < active_chunks && fn != NULL) {
            fn(user_ctx, worker_idx, active_chunks);
            pthread_mutex_lock(&g_pool.mu);
            g_pool.pending_workers--;
            if (g_pool.pending_workers == 0u) {
                pthread_cond_signal(&g_pool.cv_done);
            }
            pthread_mutex_unlock(&g_pool.mu);
        }
    }
    return NULL;
}

void phase_physics_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool.mu);
    if (!g_pool.initialized || g_pool.shutdown) {
        pthread_mutex_unlock(&g_pool.mu);
        return;
    }
    g_pool.shutdown = 1;
    uint32_t nw = g_pool.num_workers;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    for (uint32_t i = 0u; i < nw; ++i) {
        pthread_join(g_pool.workers[i], NULL);
    }

    pthread_mutex_lock(&g_pool.mu);
    g_pool.num_workers = 0u;
    g_pool.initialized = 0;
    g_pool.shutdown = 0;
    pthread_mutex_unlock(&g_pool.mu);
}

static void phase_phys_pool_ensure_init(void) {
    pthread_mutex_lock(&g_pool.mu);
    if (!g_pool.initialized) {
        uint32_t hw = phase_physics_default_threads();
        uint32_t nw = (hw > 1u) ? (hw - 1u) : 0u;
        if (nw >= PHASE_PHYS_MAX_THREADS) {
            nw = PHASE_PHYS_MAX_THREADS - 1u;
        }
        g_pool.shutdown = 0;
        g_pool.num_workers = 0u;
        for (uint32_t i = 0u; i < nw; ++i) {
            g_pool.worker_ids[i] = i + 1u;
            if (pthread_create(&g_pool.workers[i], NULL, phase_phys_worker_main, &g_pool.worker_ids[i]) == 0) {
                g_pool.num_workers++;
            }
        }
        g_pool.initialized = 1;
        atexit(phase_physics_pool_shutdown);
    }
    pthread_mutex_unlock(&g_pool.mu);
}

static void phase_phys_parallel_for(
    uint32_t num_threads,
    phase_phys_chunk_fn fn,
    void *user_ctx
) {
    if (num_threads <= 1u) {
        fn(user_ctx, 0u, 1u);
        return;
    }

    phase_phys_pool_ensure_init();

    pthread_mutex_lock(&g_pool.mu);
    uint32_t max_total = g_pool.num_workers + 1u;
    uint32_t chunks = num_threads;
    if (chunks > max_total) {
        chunks = max_total;
    }
    if (chunks <= 1u) {
        pthread_mutex_unlock(&g_pool.mu);
        fn(user_ctx, 0u, 1u);
        return;
    }

    g_pool.fn = fn;
    g_pool.user_ctx = user_ctx;
    g_pool.active_chunks = chunks;
    g_pool.pending_workers = chunks - 1u;
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    /* Calling thread executes chunk 0 immediately */
    fn(user_ctx, 0u, chunks);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.pending_workers > 0u) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
}

#endif /* __APPLE__ */

/* ============================================================================
 * Configuration & Lifecycle (Single 64B-Aligned Slab Allocation)
 * ============================================================================ */

phase_physics_config_t phase_physics_config_default(void) {
    phase_physics_config_t cfg;
    cfg.dt = 1.0f / 60.0f;
    cfg.gx = 0.0f;
    cfg.gy = -9.81f;
    cfg.gz = 0.0f;
    cfg.linear_damping = 0.01f;
    cfg.angular_damping = 0.02f;
    cfg.restitution = 0.5f;
    cfg.friction = 0.3f;
    cfg.box_min[0] = -50.0f;
    cfg.box_min[1] = 0.0f;
    cfg.box_min[2] = -50.0f;
    cfg.box_max[0] = 50.0f;
    cfg.box_max[1] = 100.0f;
    cfg.box_max[2] = 50.0f;
    cfg.cell_size = 2.0f;
    cfg.num_threads = 0u;
    return cfg;
}

int phase_physics_world_init(
    phase_physics_world_t *world,
    uint32_t capacity,
    uint32_t hash_size
) {
    if (world == NULL || capacity == 0u) {
        return -1;
    }
    memset(world, 0, sizeof(*world));

    uint32_t cap = round_up_16(capacity);
    uint32_t hsz = (hash_size == 0u) ? next_pow2_u32(cap * 4u) : next_pow2_u32(hash_size);

    size_t f_arr = round_up_64_sz((size_t)cap * sizeof(float));
    size_t sxyr_arr = round_up_64_sz((size_t)cap * 4u * sizeof(float));
    size_t u_arr = round_up_64_sz((size_t)cap * sizeof(uint32_t));
    size_t b_arr = round_up_64_sz((size_t)cap * sizeof(uint8_t));
    size_t h_arr = round_up_64_sz((size_t)hsz * sizeof(uint32_t));
    size_t hoff_arr = round_up_64_sz(((size_t)hsz + 1u) * sizeof(uint32_t));
    size_t bit_arr = round_up_64_sz(((size_t)hsz / 64u) * sizeof(uint64_t));

    /* 24 float arrays + 1 sxyr(4x) + 2 body u32 + 1 hit_flag + 2 hash u32 + 1 CSR offset + 1 bitset */
    size_t total_bytes = 24u * f_arr + sxyr_arr + 2u * u_arr + b_arr + 2u * h_arr + hoff_arr + bit_arr;

    void *slab = NULL;
    if (posix_memalign(&slab, PHASE_PHYS_ALIGN, total_bytes) != 0 || slab == NULL) {
        return -2;
    }
    memset(slab, 0, total_bytes);

    uint8_t *p = (uint8_t *)slab;
#define CARVE_F(field)    do { world->field = (float *)(void *)p;    p += f_arr;    } while (0)
#define CARVE_SXYR(field) do { world->field = (float *)(void *)p;    p += sxyr_arr; } while (0)
#define CARVE_U(field)    do { world->field = (uint32_t *)(void *)p; p += u_arr;    } while (0)
#define CARVE_B(field)    do { world->field = (uint8_t *)(void *)p;  p += b_arr;    } while (0)
#define CARVE_H(field)    do { world->field = (uint32_t *)(void *)p; p += h_arr;    } while (0)
#define CARVE_HOFF(field) do { world->field = (uint32_t *)(void *)p; p += hoff_arr; } while (0)
#define CARVE_BIT(field)  do { world->field = (uint64_t *)(void *)p; p += bit_arr;  } while (0)

    CARVE_F(x);
    CARVE_F(y);
    CARVE_F(z);
    CARVE_F(vx);
    CARVE_F(vy);
    CARVE_F(vz);
    CARVE_F(inv_mass);
    CARVE_F(radius);
    CARVE_F(qx);
    CARVE_F(qy);
    CARVE_F(qz);
    CARVE_F(qw);
    CARVE_F(wx);
    CARVE_F(wy);
    CARVE_F(wz);

    CARVE_SXYR(sxyr);

    CARVE_F(acc_dvx);
    CARVE_F(acc_dvy);
    CARVE_F(acc_dvz);
    CARVE_F(acc_dpx);
    CARVE_F(acc_dpy);
    CARVE_F(acc_dpz);
    CARVE_F(acc_dwx);
    CARVE_F(acc_dwy);
    CARVE_F(acc_dwz);

    CARVE_U(body_hash);
    CARVE_U(sorted_ids);
    CARVE_B(hit_flag);

    CARVE_H(cell_count);
    CARVE_HOFF(cell_offset);
    CARVE_H(cell_cursor);
    CARVE_BIT(cell_nonempty);

#undef CARVE_F
#undef CARVE_SXYR
#undef CARVE_U
#undef CARVE_B
#undef CARVE_H
#undef CARVE_HOFF
#undef CARVE_BIT

    world->count = 0u;
    world->capacity = cap;
    world->hash_size = hsz;
    world->hash_mask = hsz - 1u;
    world->backing_mem = slab;
    world->backing_bytes = total_bytes;
    return 0;
}

void phase_physics_world_destroy(phase_physics_world_t *world) {
    if (world == NULL) {
        return;
    }
    free(world->backing_mem);
    memset(world, 0, sizeof(*world));
}

int phase_physics_world_copy(
    phase_physics_world_t *dst,
    const phase_physics_world_t *src
) {
    if (dst == NULL || src == NULL || dst->capacity < src->count) {
        return -1;
    }
    size_t nbytes = (size_t)src->count * sizeof(float);
    dst->count = src->count;
    if (nbytes > 0u) {
        memcpy(dst->x, src->x, nbytes);
        memcpy(dst->y, src->y, nbytes);
        memcpy(dst->z, src->z, nbytes);
        memcpy(dst->vx, src->vx, nbytes);
        memcpy(dst->vy, src->vy, nbytes);
        memcpy(dst->vz, src->vz, nbytes);
        memcpy(dst->inv_mass, src->inv_mass, nbytes);
        memcpy(dst->radius, src->radius, nbytes);
        memcpy(dst->qx, src->qx, nbytes);
        memcpy(dst->qy, src->qy, nbytes);
        memcpy(dst->qz, src->qz, nbytes);
        memcpy(dst->qw, src->qw, nbytes);
        memcpy(dst->wx, src->wx, nbytes);
        memcpy(dst->wy, src->wy, nbytes);
        memcpy(dst->wz, src->wz, nbytes);
    }
    return 0;
}

/* ============================================================================
 * Shared Scalar Primitive: Single-Body Integration & Pairwise Collision Impulse
 * ============================================================================ */

static inline void integrate_body_scalar(
    phase_physics_world_t *w,
    const phase_physics_config_t *cfg,
    uint32_t i,
    float ldamp,
    float adamp,
    float wall_damp
) {
    if (w->inv_mass[i] <= 0.0f) {
        return;
    }

    const float dt = cfg->dt;
    const float half_dt = 0.5f * dt;
    const float nrest = -cfg->restitution;
    const float r = w->radius[i];

    float vx = (w->vx[i] + cfg->gx * dt) * ldamp;
    float vy = (w->vy[i] + cfg->gy * dt) * ldamp;
    float vz = (w->vz[i] + cfg->gz * dt) * ldamp;

    float wx = w->wx[i] * adamp;
    float wy = w->wy[i] * adamp;
    float wz = w->wz[i] * adamp;

    float x = w->x[i] + vx * dt;
    float y = w->y[i] + vy * dt;
    float z = w->z[i] + vz * dt;

    float qx = w->qx[i];
    float qy = w->qy[i];
    float qz = w->qz[i];
    float qw = w->qw[i];

    float dqx = half_dt * ((wx * qw + wy * qz) - wz * qy);
    float dqy = half_dt * ((wy * qw + wz * qx) - wx * qz);
    float dqz = half_dt * ((wz * qw + wx * qy) - wy * qx);
    float dqw = half_dt * (((0.0f - wx * qx) - wy * qy) - wz * qz);

    qx += dqx;
    qy += dqy;
    qz += dqz;
    qw += dqw;

    float qlen_sq = (qx * qx + qy * qy) + (qz * qz + qw * qw);
    if (qlen_sq > 1e-12f) {
        float inv_qlen = 1.0f / sqrtf(qlen_sq);
        qx *= inv_qlen;
        qy *= inv_qlen;
        qz *= inv_qlen;
        qw *= inv_qlen;
    } else {
        qx = 0.0f;
        qy = 0.0f;
        qz = 0.0f;
        qw = 1.0f;
    }

    float lo_x = cfg->box_min[0] + r;
    float hi_x = cfg->box_max[0] - r;
    if (x < lo_x) {
        x = lo_x;
        if (vx < 0.0f) {
            vx *= nrest;
            vy *= wall_damp;
            vz *= wall_damp;
        }
    } else if (x > hi_x) {
        x = hi_x;
        if (vx > 0.0f) {
            vx *= nrest;
            vy *= wall_damp;
            vz *= wall_damp;
        }
    }

    float lo_y = cfg->box_min[1] + r;
    float hi_y = cfg->box_max[1] - r;
    if (y < lo_y) {
        y = lo_y;
        if (vy < 0.0f) {
            vy *= nrest;
            vx *= wall_damp;
            vz *= wall_damp;
        }
    } else if (y > hi_y) {
        y = hi_y;
        if (vy > 0.0f) {
            vy *= nrest;
            vx *= wall_damp;
            vz *= wall_damp;
        }
    }

    float lo_z = cfg->box_min[2] + r;
    float hi_z = cfg->box_max[2] - r;
    if (z < lo_z) {
        z = lo_z;
        if (vz < 0.0f) {
            vz *= nrest;
            vx *= wall_damp;
            vy *= wall_damp;
        }
    } else if (z > hi_z) {
        z = hi_z;
        if (vz > 0.0f) {
            vz *= nrest;
            vx *= wall_damp;
            vy *= wall_damp;
        }
    }

    w->x[i] = x;
    w->y[i] = y;
    w->z[i] = z;
    w->vx[i] = vx;
    w->vy[i] = vy;
    w->vz[i] = vz;
    w->qx[i] = qx;
    w->qy[i] = qy;
    w->qz[i] = qz;
    w->qw[i] = qw;
    w->wx[i] = wx;
    w->wy[i] = wy;
    w->wz[i] = wz;
}

static inline void resolve_pair_impulse(
    uint32_t i,
    uint32_t j,
    float xi, float yi, float zi,
    float vxi, float vyi, float vzi,
    float inv_mi, float ri,
    float xj, float yj, float zj,
    float vxj, float vyj, float vzj,
    float inv_mj, float rj,
    float restitution,
    float friction,
    float *dvx, float *dvy, float *dvz,
    float *dpx, float *dpy, float *dpz,
    float *dwx, float *dwy, float *dwz
) {
    float dx = xj - xi;
    float dy = yj - yi;
    float dz = zj - zi;
    float r_sum = ri + rj;
    float dist_sq = (dx * dx + dy * dy) + dz * dz;
    if (dist_sq >= r_sum * r_sum) {
        return;
    }

    float nx, ny, nz, dist;
    if (dist_sq > 1e-12f) {
        dist = sqrtf(dist_sq);
        float inv_dist = 1.0f / dist;
        nx = dx * inv_dist;
        ny = dy * inv_dist;
        nz = dz * inv_dist;
    } else {
        dist = 0.0f;
        nx = (i < j) ? 1.0f : -1.0f;
        ny = 0.0f;
        nz = 0.0f;
    }

    float inv_m_sum = inv_mi + inv_mj;
    float pen = r_sum - dist;
    float corr = pen - PHASE_PEN_SLOP;
    if (corr > 0.0f) {
        float corr_mag = corr * PHASE_PEN_PERCENT * (inv_mi / inv_m_sum);
        *dpx -= nx * corr_mag;
        *dpy -= ny * corr_mag;
        *dpz -= nz * corr_mag;
    }

    float rvx = vxj - vxi;
    float rvy = vyj - vyi;
    float rvz = vzj - vzi;
    float vn = (rvx * nx + rvy * ny) + rvz * nz;
    if (vn < 0.0f) {
        float jn = -(1.0f + restitution) * vn / inv_m_sum;
        float jn_mi = jn * inv_mi;
        *dvx -= jn_mi * nx;
        *dvy -= jn_mi * ny;
        *dvz -= jn_mi * nz;

        float tx = rvx - vn * nx;
        float ty = rvy - vn * ny;
        float tz = rvz - vn * nz;
        float t_sq = (tx * tx + ty * ty) + tz * tz;
        if (t_sq > 1e-12f) {
            float inv_t = 1.0f / sqrtf(t_sq);
            tx *= inv_t;
            ty *= inv_t;
            tz *= inv_t;

            float jt = -((rvx * tx + rvy * ty) + rvz * tz) / inv_m_sum;
            float max_jt = friction * jn;
            if (jt > max_jt) {
                jt = max_jt;
            } else if (jt < -max_jt) {
                jt = -max_jt;
            }

            float jt_mi = jt * inv_mi;
            *dvx -= jt_mi * tx;
            *dvy -= jt_mi * ty;
            *dvz -= jt_mi * tz;

            float cx = ny * tz - nz * ty;
            float cy = nz * tx - nx * tz;
            float cz = nx * ty - ny * tx;
            float safe_r = (ri > 1e-4f) ? ri : 1e-4f;
            float ang_scale = -jt * (2.5f * inv_mi / safe_r);
            *dwx += ang_scale * cx;
            *dwy += ang_scale * cy;
            *dwz += ang_scale * cz;
        }
    }
}

/* ============================================================================
 * Multi-ISA SIMD Kernels: Phase 1 (Integration + Quaternion + Box Boundary)
 * ============================================================================ */

static void integrate_range_simd(
    phase_physics_world_t *w,
    const phase_physics_config_t *cfg,
    uint32_t start,
    uint32_t end,
    float ldamp,
    float adamp,
    float wall_damp
) {
    uint32_t i = start;

#if defined(__AVX512F__)
    const __m512 v_dt = _mm512_set1_ps(cfg->dt);
    const __m512 v_hdt = _mm512_set1_ps(0.5f * cfg->dt);
    const __m512 v_gx_dt = _mm512_set1_ps(cfg->gx * cfg->dt);
    const __m512 v_gy_dt = _mm512_set1_ps(cfg->gy * cfg->dt);
    const __m512 v_gz_dt = _mm512_set1_ps(cfg->gz * cfg->dt);
    const __m512 v_ldamp = _mm512_set1_ps(ldamp);
    const __m512 v_adamp = _mm512_set1_ps(adamp);
    const __m512 v_nrest = _mm512_set1_ps(-cfg->restitution);
    const __m512 v_wdamp = _mm512_set1_ps(wall_damp);
    const __m512 v_bmin_x = _mm512_set1_ps(cfg->box_min[0]);
    const __m512 v_bmin_y = _mm512_set1_ps(cfg->box_min[1]);
    const __m512 v_bmin_z = _mm512_set1_ps(cfg->box_min[2]);
    const __m512 v_bmax_x = _mm512_set1_ps(cfg->box_max[0]);
    const __m512 v_bmax_y = _mm512_set1_ps(cfg->box_max[1]);
    const __m512 v_bmax_z = _mm512_set1_ps(cfg->box_max[2]);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_eps = _mm512_set1_ps(1e-12f);

    for (; i + 16u <= end; i += 16u) {
        __m512 inv_m = _mm512_load_ps(&w->inv_mass[i]);
        __mmask16 dyn = _mm512_cmp_ps_mask(inv_m, v_zero, _CMP_GT_OQ);
        if (dyn == 0) {
            continue;
        }

        __m512 r = _mm512_load_ps(&w->radius[i]);
        __m512 x = _mm512_load_ps(&w->x[i]);
        __m512 y = _mm512_load_ps(&w->y[i]);
        __m512 z = _mm512_load_ps(&w->z[i]);
        __m512 vx = _mm512_load_ps(&w->vx[i]);
        __m512 vy = _mm512_load_ps(&w->vy[i]);
        __m512 vz = _mm512_load_ps(&w->vz[i]);
        __m512 wx = _mm512_load_ps(&w->wx[i]);
        __m512 wy = _mm512_load_ps(&w->wy[i]);
        __m512 wz = _mm512_load_ps(&w->wz[i]);
        __m512 qx = _mm512_load_ps(&w->qx[i]);
        __m512 qy = _mm512_load_ps(&w->qy[i]);
        __m512 qz = _mm512_load_ps(&w->qz[i]);
        __m512 qw = _mm512_load_ps(&w->qw[i]);

        __m512 nvx = _mm512_mul_ps(_mm512_add_ps(vx, v_gx_dt), v_ldamp);
        __m512 nvy = _mm512_mul_ps(_mm512_add_ps(vy, v_gy_dt), v_ldamp);
        __m512 nvz = _mm512_mul_ps(_mm512_add_ps(vz, v_gz_dt), v_ldamp);

        __m512 nwx = _mm512_mul_ps(wx, v_adamp);
        __m512 nwy = _mm512_mul_ps(wy, v_adamp);
        __m512 nwz = _mm512_mul_ps(wz, v_adamp);

        __m512 nx = _mm512_add_ps(x, _mm512_mul_ps(nvx, v_dt));
        __m512 ny = _mm512_add_ps(y, _mm512_mul_ps(nvy, v_dt));
        __m512 nz = _mm512_add_ps(z, _mm512_mul_ps(nvz, v_dt));

        __m512 dqx = _mm512_mul_ps(v_hdt, _mm512_sub_ps(_mm512_add_ps(_mm512_mul_ps(nwx, qw), _mm512_mul_ps(nwy, qz)), _mm512_mul_ps(nwz, qy)));
        __m512 dqy = _mm512_mul_ps(v_hdt, _mm512_sub_ps(_mm512_add_ps(_mm512_mul_ps(nwy, qw), _mm512_mul_ps(nwz, qx)), _mm512_mul_ps(nwx, qz)));
        __m512 dqz = _mm512_mul_ps(v_hdt, _mm512_sub_ps(_mm512_add_ps(_mm512_mul_ps(nwz, qw), _mm512_mul_ps(nwx, qy)), _mm512_mul_ps(nwy, qx)));
        __m512 dqw = _mm512_mul_ps(v_hdt, _mm512_sub_ps(_mm512_sub_ps(_mm512_sub_ps(v_zero, _mm512_mul_ps(nwx, qx)), _mm512_mul_ps(nwy, qy)), _mm512_mul_ps(nwz, qz)));

        __m512 nqx = _mm512_add_ps(qx, dqx);
        __m512 nqy = _mm512_add_ps(qy, dqy);
        __m512 nqz = _mm512_add_ps(qz, dqz);
        __m512 nqw = _mm512_add_ps(qw, dqw);

        __m512 qlen_sq = _mm512_add_ps(
            _mm512_add_ps(_mm512_mul_ps(nqx, nqx), _mm512_mul_ps(nqy, nqy)),
            _mm512_add_ps(_mm512_mul_ps(nqz, nqz), _mm512_mul_ps(nqw, nqw))
        );
        __mmask16 qok = _mm512_cmp_ps_mask(qlen_sq, v_eps, _CMP_GT_OQ);
        __m512 safe_sq = _mm512_mask_blend_ps(qok, v_one, qlen_sq);
        __m512 inv_ql = _mm512_div_ps(v_one, _mm512_sqrt_ps(safe_sq));
        nqx = _mm512_mask_blend_ps(qok, v_zero, _mm512_mul_ps(nqx, inv_ql));
        nqy = _mm512_mask_blend_ps(qok, v_zero, _mm512_mul_ps(nqy, inv_ql));
        nqz = _mm512_mask_blend_ps(qok, v_zero, _mm512_mul_ps(nqz, inv_ql));
        nqw = _mm512_mask_blend_ps(qok, v_one,  _mm512_mul_ps(nqw, inv_ql));

        __m512 lo_x = _mm512_add_ps(v_bmin_x, r);
        __m512 hi_x = _mm512_sub_ps(v_bmax_x, r);
        __mmask16 hx_lo = _mm512_cmp_ps_mask(nx, lo_x, _CMP_LT_OQ);
        __mmask16 hx_hi = (__mmask16)(~hx_lo) & _mm512_cmp_ps_mask(nx, hi_x, _CMP_GT_OQ);
        nx = _mm512_mask_blend_ps(hx_lo, nx, lo_x);
        nx = _mm512_mask_blend_ps(hx_hi, nx, hi_x);
        __mmask16 bx = (hx_lo & _mm512_cmp_ps_mask(nvx, v_zero, _CMP_LT_OQ)) |
                       (hx_hi & _mm512_cmp_ps_mask(nvx, v_zero, _CMP_GT_OQ));
        nvx = _mm512_mask_mul_ps(nvx, bx, nvx, v_nrest);
        nvy = _mm512_mask_mul_ps(nvy, bx, nvy, v_wdamp);
        nvz = _mm512_mask_mul_ps(nvz, bx, nvz, v_wdamp);

        __m512 lo_y = _mm512_add_ps(v_bmin_y, r);
        __m512 hi_y = _mm512_sub_ps(v_bmax_y, r);
        __mmask16 hy_lo = _mm512_cmp_ps_mask(ny, lo_y, _CMP_LT_OQ);
        __mmask16 hy_hi = (__mmask16)(~hy_lo) & _mm512_cmp_ps_mask(ny, hi_y, _CMP_GT_OQ);
        ny = _mm512_mask_blend_ps(hy_lo, ny, lo_y);
        ny = _mm512_mask_blend_ps(hy_hi, ny, hi_y);
        __mmask16 by = (hy_lo & _mm512_cmp_ps_mask(nvy, v_zero, _CMP_LT_OQ)) |
                       (hy_hi & _mm512_cmp_ps_mask(nvy, v_zero, _CMP_GT_OQ));
        nvy = _mm512_mask_mul_ps(nvy, by, nvy, v_nrest);
        nvx = _mm512_mask_mul_ps(nvx, by, nvx, v_wdamp);
        nvz = _mm512_mask_mul_ps(nvz, by, nvz, v_wdamp);

        __m512 lo_z = _mm512_add_ps(v_bmin_z, r);
        __m512 hi_z = _mm512_sub_ps(v_bmax_z, r);
        __mmask16 hz_lo = _mm512_cmp_ps_mask(nz, lo_z, _CMP_LT_OQ);
        __mmask16 hz_hi = (__mmask16)(~hz_lo) & _mm512_cmp_ps_mask(nz, hi_z, _CMP_GT_OQ);
        nz = _mm512_mask_blend_ps(hz_lo, nz, lo_z);
        nz = _mm512_mask_blend_ps(hz_hi, nz, hi_z);
        __mmask16 bz = (hz_lo & _mm512_cmp_ps_mask(nvz, v_zero, _CMP_LT_OQ)) |
                       (hz_hi & _mm512_cmp_ps_mask(nvz, v_zero, _CMP_GT_OQ));
        nvz = _mm512_mask_mul_ps(nvz, bz, nvz, v_nrest);
        nvx = _mm512_mask_mul_ps(nvx, bz, nvx, v_wdamp);
        nvy = _mm512_mask_mul_ps(nvy, bz, nvy, v_wdamp);

        _mm512_store_ps(&w->x[i],  _mm512_mask_blend_ps(dyn, x,  nx));
        _mm512_store_ps(&w->y[i],  _mm512_mask_blend_ps(dyn, y,  ny));
        _mm512_store_ps(&w->z[i],  _mm512_mask_blend_ps(dyn, z,  nz));
        _mm512_store_ps(&w->vx[i], _mm512_mask_blend_ps(dyn, vx, nvx));
        _mm512_store_ps(&w->vy[i], _mm512_mask_blend_ps(dyn, vy, nvy));
        _mm512_store_ps(&w->vz[i], _mm512_mask_blend_ps(dyn, vz, nvz));
        _mm512_store_ps(&w->qx[i], _mm512_mask_blend_ps(dyn, qx, nqx));
        _mm512_store_ps(&w->qy[i], _mm512_mask_blend_ps(dyn, qy, nqy));
        _mm512_store_ps(&w->qz[i], _mm512_mask_blend_ps(dyn, qz, nqz));
        _mm512_store_ps(&w->qw[i], _mm512_mask_blend_ps(dyn, qw, nqw));
        _mm512_store_ps(&w->wx[i], _mm512_mask_blend_ps(dyn, wx, nwx));
        _mm512_store_ps(&w->wy[i], _mm512_mask_blend_ps(dyn, wy, nwy));
        _mm512_store_ps(&w->wz[i], _mm512_mask_blend_ps(dyn, wz, nwz));
    }

#elif defined(__AVX2__)
    const __m256 v_dt = _mm256_set1_ps(cfg->dt);
    const __m256 v_hdt = _mm256_set1_ps(0.5f * cfg->dt);
    const __m256 v_gx_dt = _mm256_set1_ps(cfg->gx * cfg->dt);
    const __m256 v_gy_dt = _mm256_set1_ps(cfg->gy * cfg->dt);
    const __m256 v_gz_dt = _mm256_set1_ps(cfg->gz * cfg->dt);
    const __m256 v_ldamp = _mm256_set1_ps(ldamp);
    const __m256 v_adamp = _mm256_set1_ps(adamp);
    const __m256 v_nrest = _mm256_set1_ps(-cfg->restitution);
    const __m256 v_wdamp = _mm256_set1_ps(wall_damp);
    const __m256 v_bmin_x = _mm256_set1_ps(cfg->box_min[0]);
    const __m256 v_bmin_y = _mm256_set1_ps(cfg->box_min[1]);
    const __m256 v_bmin_z = _mm256_set1_ps(cfg->box_min[2]);
    const __m256 v_bmax_x = _mm256_set1_ps(cfg->box_max[0]);
    const __m256 v_bmax_y = _mm256_set1_ps(cfg->box_max[1]);
    const __m256 v_bmax_z = _mm256_set1_ps(cfg->box_max[2]);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_eps = _mm256_set1_ps(1e-12f);

    for (; i + 8u <= end; i += 8u) {
        __m256 inv_m = _mm256_load_ps(&w->inv_mass[i]);
        __m256 dyn = _mm256_cmp_ps(inv_m, v_zero, _CMP_GT_OQ);
        if (_mm256_movemask_ps(dyn) == 0) {
            continue;
        }

        __m256 r = _mm256_load_ps(&w->radius[i]);
        __m256 x = _mm256_load_ps(&w->x[i]);
        __m256 y = _mm256_load_ps(&w->y[i]);
        __m256 z = _mm256_load_ps(&w->z[i]);
        __m256 vx = _mm256_load_ps(&w->vx[i]);
        __m256 vy = _mm256_load_ps(&w->vy[i]);
        __m256 vz = _mm256_load_ps(&w->vz[i]);
        __m256 wx = _mm256_load_ps(&w->wx[i]);
        __m256 wy = _mm256_load_ps(&w->wy[i]);
        __m256 wz = _mm256_load_ps(&w->wz[i]);
        __m256 qx = _mm256_load_ps(&w->qx[i]);
        __m256 qy = _mm256_load_ps(&w->qy[i]);
        __m256 qz = _mm256_load_ps(&w->qz[i]);
        __m256 qw = _mm256_load_ps(&w->qw[i]);

        __m256 nvx = _mm256_mul_ps(_mm256_add_ps(vx, v_gx_dt), v_ldamp);
        __m256 nvy = _mm256_mul_ps(_mm256_add_ps(vy, v_gy_dt), v_ldamp);
        __m256 nvz = _mm256_mul_ps(_mm256_add_ps(vz, v_gz_dt), v_ldamp);

        __m256 nwx = _mm256_mul_ps(wx, v_adamp);
        __m256 nwy = _mm256_mul_ps(wy, v_adamp);
        __m256 nwz = _mm256_mul_ps(wz, v_adamp);

        __m256 nx = _mm256_add_ps(x, _mm256_mul_ps(nvx, v_dt));
        __m256 ny = _mm256_add_ps(y, _mm256_mul_ps(nvy, v_dt));
        __m256 nz = _mm256_add_ps(z, _mm256_mul_ps(nvz, v_dt));

        __m256 dqx = _mm256_mul_ps(v_hdt, _mm256_sub_ps(_mm256_add_ps(_mm256_mul_ps(nwx, qw), _mm256_mul_ps(nwy, qz)), _mm256_mul_ps(nwz, qy)));
        __m256 dqy = _mm256_mul_ps(v_hdt, _mm256_sub_ps(_mm256_add_ps(_mm256_mul_ps(nwy, qw), _mm256_mul_ps(nwz, qx)), _mm256_mul_ps(nwx, qz)));
        __m256 dqz = _mm256_mul_ps(v_hdt, _mm256_sub_ps(_mm256_add_ps(_mm256_mul_ps(nwz, qw), _mm256_mul_ps(nwx, qy)), _mm256_mul_ps(nwy, qx)));
        __m256 dqw = _mm256_mul_ps(v_hdt, _mm256_sub_ps(_mm256_sub_ps(_mm256_sub_ps(v_zero, _mm256_mul_ps(nwx, qx)), _mm256_mul_ps(nwy, qy)), _mm256_mul_ps(nwz, qz)));

        __m256 nqx = _mm256_add_ps(qx, dqx);
        __m256 nqy = _mm256_add_ps(qy, dqy);
        __m256 nqz = _mm256_add_ps(qz, dqz);
        __m256 nqw = _mm256_add_ps(qw, dqw);

        __m256 qlen_sq = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(nqx, nqx), _mm256_mul_ps(nqy, nqy)),
            _mm256_add_ps(_mm256_mul_ps(nqz, nqz), _mm256_mul_ps(nqw, nqw))
        );
        __m256 qok = _mm256_cmp_ps(qlen_sq, v_eps, _CMP_GT_OQ);
        __m256 safe_sq = _mm256_blendv_ps(v_one, qlen_sq, qok);
        __m256 inv_ql = _mm256_div_ps(v_one, _mm256_sqrt_ps(safe_sq));
        nqx = _mm256_blendv_ps(v_zero, _mm256_mul_ps(nqx, inv_ql), qok);
        nqy = _mm256_blendv_ps(v_zero, _mm256_mul_ps(nqy, inv_ql), qok);
        nqz = _mm256_blendv_ps(v_zero, _mm256_mul_ps(nqz, inv_ql), qok);
        nqw = _mm256_blendv_ps(v_one,  _mm256_mul_ps(nqw, inv_ql), qok);

        __m256 lo_x = _mm256_add_ps(v_bmin_x, r);
        __m256 hi_x = _mm256_sub_ps(v_bmax_x, r);
        __m256 hx_lo = _mm256_cmp_ps(nx, lo_x, _CMP_LT_OQ);
        __m256 hx_hi = _mm256_andnot_ps(hx_lo, _mm256_cmp_ps(nx, hi_x, _CMP_GT_OQ));
        nx = _mm256_blendv_ps(nx, lo_x, hx_lo);
        nx = _mm256_blendv_ps(nx, hi_x, hx_hi);
        __m256 bx = _mm256_or_ps(
            _mm256_and_ps(hx_lo, _mm256_cmp_ps(nvx, v_zero, _CMP_LT_OQ)),
            _mm256_and_ps(hx_hi, _mm256_cmp_ps(nvx, v_zero, _CMP_GT_OQ))
        );
        nvx = _mm256_blendv_ps(nvx, _mm256_mul_ps(nvx, v_nrest), bx);
        nvy = _mm256_blendv_ps(nvy, _mm256_mul_ps(nvy, v_wdamp), bx);
        nvz = _mm256_blendv_ps(nvz, _mm256_mul_ps(nvz, v_wdamp), bx);

        __m256 lo_y = _mm256_add_ps(v_bmin_y, r);
        __m256 hi_y = _mm256_sub_ps(v_bmax_y, r);
        __m256 hy_lo = _mm256_cmp_ps(ny, lo_y, _CMP_LT_OQ);
        __m256 hy_hi = _mm256_andnot_ps(hy_lo, _mm256_cmp_ps(ny, hi_y, _CMP_GT_OQ));
        ny = _mm256_blendv_ps(ny, lo_y, hy_lo);
        ny = _mm256_blendv_ps(ny, hi_y, hy_hi);
        __m256 by = _mm256_or_ps(
            _mm256_and_ps(hy_lo, _mm256_cmp_ps(nvy, v_zero, _CMP_LT_OQ)),
            _mm256_and_ps(hy_hi, _mm256_cmp_ps(nvy, v_zero, _CMP_GT_OQ))
        );
        nvy = _mm256_blendv_ps(nvy, _mm256_mul_ps(nvy, v_nrest), by);
        nvx = _mm256_blendv_ps(nvx, _mm256_mul_ps(nvx, v_wdamp), by);
        nvz = _mm256_blendv_ps(nvz, _mm256_mul_ps(nvz, v_wdamp), by);

        __m256 lo_z = _mm256_add_ps(v_bmin_z, r);
        __m256 hi_z = _mm256_sub_ps(v_bmax_z, r);
        __m256 hz_lo = _mm256_cmp_ps(nz, lo_z, _CMP_LT_OQ);
        __m256 hz_hi = _mm256_andnot_ps(hz_lo, _mm256_cmp_ps(nz, hi_z, _CMP_GT_OQ));
        nz = _mm256_blendv_ps(nz, lo_z, hz_lo);
        nz = _mm256_blendv_ps(nz, hi_z, hz_hi);
        __m256 bz = _mm256_or_ps(
            _mm256_and_ps(hz_lo, _mm256_cmp_ps(nvz, v_zero, _CMP_LT_OQ)),
            _mm256_and_ps(hz_hi, _mm256_cmp_ps(nvz, v_zero, _CMP_GT_OQ))
        );
        nvz = _mm256_blendv_ps(nvz, _mm256_mul_ps(nvz, v_nrest), bz);
        nvx = _mm256_blendv_ps(nvx, _mm256_mul_ps(nvx, v_wdamp), bz);
        nvy = _mm256_blendv_ps(nvy, _mm256_mul_ps(nvy, v_wdamp), bz);

        _mm256_store_ps(&w->x[i],  _mm256_blendv_ps(x,  nx,  dyn));
        _mm256_store_ps(&w->y[i],  _mm256_blendv_ps(y,  ny,  dyn));
        _mm256_store_ps(&w->z[i],  _mm256_blendv_ps(z,  nz,  dyn));
        _mm256_store_ps(&w->vx[i], _mm256_blendv_ps(vx, nvx, dyn));
        _mm256_store_ps(&w->vy[i], _mm256_blendv_ps(vy, nvy, dyn));
        _mm256_store_ps(&w->vz[i], _mm256_blendv_ps(vz, nvz, dyn));
        _mm256_store_ps(&w->qx[i], _mm256_blendv_ps(qx, nqx, dyn));
        _mm256_store_ps(&w->qy[i], _mm256_blendv_ps(qy, nqy, dyn));
        _mm256_store_ps(&w->qz[i], _mm256_blendv_ps(qz, nqz, dyn));
        _mm256_store_ps(&w->qw[i], _mm256_blendv_ps(qw, nqw, dyn));
        _mm256_store_ps(&w->wx[i], _mm256_blendv_ps(wx, nwx, dyn));
        _mm256_store_ps(&w->wy[i], _mm256_blendv_ps(wy, nwy, dyn));
        _mm256_store_ps(&w->wz[i], _mm256_blendv_ps(wz, nwz, dyn));
    }

#elif defined(__ARM_NEON)
    const float32x4_t v_dt = vdupq_n_f32(cfg->dt);
    const float32x4_t v_hdt = vdupq_n_f32(0.5f * cfg->dt);
    const float32x4_t v_gx_dt = vdupq_n_f32(cfg->gx * cfg->dt);
    const float32x4_t v_gy_dt = vdupq_n_f32(cfg->gy * cfg->dt);
    const float32x4_t v_gz_dt = vdupq_n_f32(cfg->gz * cfg->dt);
    const float32x4_t v_ldamp = vdupq_n_f32(ldamp);
    const float32x4_t v_adamp = vdupq_n_f32(adamp);
    const float32x4_t v_nrest = vdupq_n_f32(-cfg->restitution);
    const float32x4_t v_wdamp = vdupq_n_f32(wall_damp);
    const float32x4_t v_bmin_x = vdupq_n_f32(cfg->box_min[0]);
    const float32x4_t v_bmin_y = vdupq_n_f32(cfg->box_min[1]);
    const float32x4_t v_bmin_z = vdupq_n_f32(cfg->box_min[2]);
    const float32x4_t v_bmax_x = vdupq_n_f32(cfg->box_max[0]);
    const float32x4_t v_bmax_y = vdupq_n_f32(cfg->box_max[1]);
    const float32x4_t v_bmax_z = vdupq_n_f32(cfg->box_max[2]);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_eps = vdupq_n_f32(1e-12f);

    for (; i + 4u <= end; i += 4u) {
        float32x4_t inv_m = vld1q_f32(&w->inv_mass[i]);
        uint32x4_t dyn = vcgtq_f32(inv_m, v_zero);
        if (vmaxvq_u32(dyn) == 0u) {
            continue;
        }

        float32x4_t r = vld1q_f32(&w->radius[i]);
        float32x4_t x = vld1q_f32(&w->x[i]);
        float32x4_t y = vld1q_f32(&w->y[i]);
        float32x4_t z = vld1q_f32(&w->z[i]);
        float32x4_t vx = vld1q_f32(&w->vx[i]);
        float32x4_t vy = vld1q_f32(&w->vy[i]);
        float32x4_t vz = vld1q_f32(&w->vz[i]);
        float32x4_t wx = vld1q_f32(&w->wx[i]);
        float32x4_t wy = vld1q_f32(&w->wy[i]);
        float32x4_t wz = vld1q_f32(&w->wz[i]);
        float32x4_t qx = vld1q_f32(&w->qx[i]);
        float32x4_t qy = vld1q_f32(&w->qy[i]);
        float32x4_t qz = vld1q_f32(&w->qz[i]);
        float32x4_t qw = vld1q_f32(&w->qw[i]);

        float32x4_t nvx = vmulq_f32(vaddq_f32(vx, v_gx_dt), v_ldamp);
        float32x4_t nvy = vmulq_f32(vaddq_f32(vy, v_gy_dt), v_ldamp);
        float32x4_t nvz = vmulq_f32(vaddq_f32(vz, v_gz_dt), v_ldamp);

        float32x4_t nwx = vmulq_f32(wx, v_adamp);
        float32x4_t nwy = vmulq_f32(wy, v_adamp);
        float32x4_t nwz = vmulq_f32(wz, v_adamp);

        float32x4_t nx = vaddq_f32(x, vmulq_f32(nvx, v_dt));
        float32x4_t ny = vaddq_f32(y, vmulq_f32(nvy, v_dt));
        float32x4_t nz = vaddq_f32(z, vmulq_f32(nvz, v_dt));

        float32x4_t dqx = vmulq_f32(v_hdt, vsubq_f32(vaddq_f32(vmulq_f32(nwx, qw), vmulq_f32(nwy, qz)), vmulq_f32(nwz, qy)));
        float32x4_t dqy = vmulq_f32(v_hdt, vsubq_f32(vaddq_f32(vmulq_f32(nwy, qw), vmulq_f32(nwz, qx)), vmulq_f32(nwx, qz)));
        float32x4_t dqz = vmulq_f32(v_hdt, vsubq_f32(vaddq_f32(vmulq_f32(nwz, qw), vmulq_f32(nwx, qy)), vmulq_f32(nwy, qx)));
        float32x4_t dqw = vmulq_f32(v_hdt, vsubq_f32(vsubq_f32(vsubq_f32(v_zero, vmulq_f32(nwx, qx)), vmulq_f32(nwy, qy)), vmulq_f32(nwz, qz)));

        float32x4_t nqx = vaddq_f32(qx, dqx);
        float32x4_t nqy = vaddq_f32(qy, dqy);
        float32x4_t nqz = vaddq_f32(qz, dqz);
        float32x4_t nqw = vaddq_f32(qw, dqw);

        float32x4_t qlen_sq = vaddq_f32(
            vaddq_f32(vmulq_f32(nqx, nqx), vmulq_f32(nqy, nqy)),
            vaddq_f32(vmulq_f32(nqz, nqz), vmulq_f32(nqw, nqw))
        );
        uint32x4_t qok = vcgtq_f32(qlen_sq, v_eps);
        float32x4_t safe_sq = vbslq_f32(qok, qlen_sq, v_one);
        float32x4_t inv_ql = vdivq_f32(v_one, vsqrtq_f32(safe_sq));
        nqx = vbslq_f32(qok, vmulq_f32(nqx, inv_ql), v_zero);
        nqy = vbslq_f32(qok, vmulq_f32(nqy, inv_ql), v_zero);
        nqz = vbslq_f32(qok, vmulq_f32(nqz, inv_ql), v_zero);
        nqw = vbslq_f32(qok, vmulq_f32(nqw, inv_ql), v_one);

        float32x4_t lo_x = vaddq_f32(v_bmin_x, r);
        float32x4_t hi_x = vsubq_f32(v_bmax_x, r);
        uint32x4_t hx_lo = vcltq_f32(nx, lo_x);
        uint32x4_t hx_hi = vbicq_u32(vcgtq_f32(nx, hi_x), hx_lo);
        nx = vbslq_f32(hx_lo, lo_x, nx);
        nx = vbslq_f32(hx_hi, hi_x, nx);
        uint32x4_t bx = vorrq_u32(
            vandq_u32(hx_lo, vcltq_f32(nvx, v_zero)),
            vandq_u32(hx_hi, vcgtq_f32(nvx, v_zero))
        );
        nvx = vbslq_f32(bx, vmulq_f32(nvx, v_nrest), nvx);
        nvy = vbslq_f32(bx, vmulq_f32(nvy, v_wdamp), nvy);
        nvz = vbslq_f32(bx, vmulq_f32(nvz, v_wdamp), nvz);

        float32x4_t lo_y = vaddq_f32(v_bmin_y, r);
        float32x4_t hi_y = vsubq_f32(v_bmax_y, r);
        uint32x4_t hy_lo = vcltq_f32(ny, lo_y);
        uint32x4_t hy_hi = vbicq_u32(vcgtq_f32(ny, hi_y), hy_lo);
        ny = vbslq_f32(hy_lo, lo_y, ny);
        ny = vbslq_f32(hy_hi, hi_y, ny);
        uint32x4_t by = vorrq_u32(
            vandq_u32(hy_lo, vcltq_f32(nvy, v_zero)),
            vandq_u32(hy_hi, vcgtq_f32(nvy, v_zero))
        );
        nvy = vbslq_f32(by, vmulq_f32(nvy, v_nrest), nvy);
        nvx = vbslq_f32(by, vmulq_f32(nvx, v_wdamp), nvx);
        nvz = vbslq_f32(by, vmulq_f32(nvz, v_wdamp), nvz);

        float32x4_t lo_z = vaddq_f32(v_bmin_z, r);
        float32x4_t hi_z = vsubq_f32(v_bmax_z, r);
        uint32x4_t hz_lo = vcltq_f32(nz, lo_z);
        uint32x4_t hz_hi = vbicq_u32(vcgtq_f32(nz, hi_z), hz_lo);
        nz = vbslq_f32(hz_lo, lo_z, nz);
        nz = vbslq_f32(hz_hi, hi_z, nz);
        uint32x4_t bz = vorrq_u32(
            vandq_u32(hz_lo, vcltq_f32(nvz, v_zero)),
            vandq_u32(hz_hi, vcgtq_f32(nvz, v_zero))
        );
        nvz = vbslq_f32(bz, vmulq_f32(nvz, v_nrest), nvz);
        nvx = vbslq_f32(bz, vmulq_f32(nvx, v_wdamp), nvx);
        nvy = vbslq_f32(bz, vmulq_f32(nvy, v_wdamp), nvy);

        vst1q_f32(&w->x[i],  vbslq_f32(dyn, nx,  x));
        vst1q_f32(&w->y[i],  vbslq_f32(dyn, ny,  y));
        vst1q_f32(&w->z[i],  vbslq_f32(dyn, nz,  z));
        vst1q_f32(&w->vx[i], vbslq_f32(dyn, nvx, vx));
        vst1q_f32(&w->vy[i], vbslq_f32(dyn, nvy, vy));
        vst1q_f32(&w->vz[i], vbslq_f32(dyn, nvz, vz));
        vst1q_f32(&w->qx[i], vbslq_f32(dyn, nqx, qx));
        vst1q_f32(&w->qy[i], vbslq_f32(dyn, nqy, qy));
        vst1q_f32(&w->qz[i], vbslq_f32(dyn, nqz, qz));
        vst1q_f32(&w->qw[i], vbslq_f32(dyn, nqw, qw));
        vst1q_f32(&w->wx[i], vbslq_f32(dyn, nwx, wx));
        vst1q_f32(&w->wy[i], vbslq_f32(dyn, nwy, wy));
        vst1q_f32(&w->wz[i], vbslq_f32(dyn, nwz, wz));
    }
#endif

    for (; i < end; ++i) {
        integrate_body_scalar(w, cfg, i, ldamp, adamp, wall_damp);
    }
}

/* ============================================================================
 * Multi-ISA SIMD Kernels: Phase 2A (Spatial Hash Key Computation)
 * ============================================================================ */

static void hash_range_simd(
    phase_physics_world_t *w,
    uint32_t start,
    uint32_t end,
    float inv_cell
) {
    uint32_t i = start;
    const uint32_t mask = w->hash_mask;

#if defined(__AVX512F__)
    const __m512 v_inv = _mm512_set1_ps(inv_cell);
    const __m512i v_p1 = _mm512_set1_epi32((int)PHASE_HASH_P1);
    const __m512i v_p2 = _mm512_set1_epi32((int)PHASE_HASH_P2);
    const __m512i v_p3 = _mm512_set1_epi32((int)PHASE_HASH_P3);
    const __m512i v_mask = _mm512_set1_epi32((int)mask);

    for (; i + 16u <= end; i += 16u) {
        __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(_mm512_load_ps(&w->x[i]), v_inv), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        __m512 fy = _mm512_roundscale_ps(_mm512_mul_ps(_mm512_load_ps(&w->y[i]), v_inv), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        __m512 fz = _mm512_roundscale_ps(_mm512_mul_ps(_mm512_load_ps(&w->z[i]), v_inv), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);

        __m512i cx = _mm512_cvtps_epi32(fx);
        __m512i cy = _mm512_cvtps_epi32(fy);
        __m512i cz = _mm512_cvtps_epi32(fz);

        __m512i h = _mm512_xor_si512(
            _mm512_xor_si512(_mm512_mullo_epi32(cx, v_p1), _mm512_mullo_epi32(cy, v_p2)),
            _mm512_mullo_epi32(cz, v_p3)
        );
        h = _mm512_and_si512(h, v_mask);
        _mm512_store_si512((__m512i *)(void *)&w->body_hash[i], h);
    }

#elif defined(__AVX2__)
    const __m256 v_inv = _mm256_set1_ps(inv_cell);
    const __m256i v_p1 = _mm256_set1_epi32((int)PHASE_HASH_P1);
    const __m256i v_p2 = _mm256_set1_epi32((int)PHASE_HASH_P2);
    const __m256i v_p3 = _mm256_set1_epi32((int)PHASE_HASH_P3);
    const __m256i v_mask = _mm256_set1_epi32((int)mask);

    for (; i + 8u <= end; i += 8u) {
        __m256i cx = _mm256_cvtps_epi32(_mm256_floor_ps(_mm256_mul_ps(_mm256_load_ps(&w->x[i]), v_inv)));
        __m256i cy = _mm256_cvtps_epi32(_mm256_floor_ps(_mm256_mul_ps(_mm256_load_ps(&w->y[i]), v_inv)));
        __m256i cz = _mm256_cvtps_epi32(_mm256_floor_ps(_mm256_mul_ps(_mm256_load_ps(&w->z[i]), v_inv)));

        __m256i h = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_mullo_epi32(cx, v_p1), _mm256_mullo_epi32(cy, v_p2)),
            _mm256_mullo_epi32(cz, v_p3)
        );
        h = _mm256_and_si256(h, v_mask);
        _mm256_store_si256((__m256i *)(void *)&w->body_hash[i], h);
    }

#elif defined(__ARM_NEON)
    const float32x4_t v_inv = vdupq_n_f32(inv_cell);
    const uint32x4_t v_p1 = vdupq_n_u32(PHASE_HASH_P1);
    const uint32x4_t v_p2 = vdupq_n_u32(PHASE_HASH_P2);
    const uint32x4_t v_p3 = vdupq_n_u32(PHASE_HASH_P3);
    const uint32x4_t v_mask = vdupq_n_u32(mask);

    for (; i + 4u <= end; i += 4u) {
        uint32x4_t cx = vreinterpretq_u32_s32(vcvtq_s32_f32(vrndmq_f32(vmulq_f32(vld1q_f32(&w->x[i]), v_inv))));
        uint32x4_t cy = vreinterpretq_u32_s32(vcvtq_s32_f32(vrndmq_f32(vmulq_f32(vld1q_f32(&w->y[i]), v_inv))));
        uint32x4_t cz = vreinterpretq_u32_s32(vcvtq_s32_f32(vrndmq_f32(vmulq_f32(vld1q_f32(&w->z[i]), v_inv))));

        uint32x4_t h = veorq_u32(
            veorq_u32(vmulq_u32(cx, v_p1), vmulq_u32(cy, v_p2)),
            vmulq_u32(cz, v_p3)
        );
        h = vandq_u32(h, v_mask);
        vst1q_u32(&w->body_hash[i], h);
    }
#endif

    for (; i < end; ++i) {
        int32_t cx = coord_to_cell(w->x[i], inv_cell);
        int32_t cy = coord_to_cell(w->y[i], inv_cell);
        int32_t cz = coord_to_cell(w->z[i], inv_cell);
        w->body_hash[i] = spatial_hash_coords(cx, cy, cz, mask);
    }
}

/* ============================================================================
 * Multi-ISA SIMD Kernels: Phase 2B (L1-Bitset + Packed 16B Sphere Narrowphase)
 * ============================================================================ */

static void collide_range_simd(
    phase_physics_world_t *w,
    const phase_physics_config_t *cfg,
    uint32_t start,
    uint32_t end,
    float inv_cell
) {
    const float * restrict x = w->x;
    const float * restrict y = w->y;
    const float * restrict z = w->z;
    const float * restrict vx = w->vx;
    const float * restrict vy = w->vy;
    const float * restrict vz = w->vz;
    const float * restrict inv_mass = w->inv_mass;
    const float * restrict radius = w->radius;

    const float * restrict sxyr = w->sxyr;
    const uint64_t * restrict cell_nonempty = w->cell_nonempty;
    const uint32_t * restrict cell_offset = w->cell_offset;
    const uint32_t * restrict sorted_ids = w->sorted_ids;
    uint8_t * restrict hit_flag = w->hit_flag;
    const uint32_t mask = w->hash_mask;
    const float rest = cfg->restitution;
    const float fric = cfg->friction;

    for (uint32_t i = start; i < end; ++i) {
        float inv_mi = inv_mass[i];
        if (inv_mi <= 0.0f) {
            hit_flag[i] = 0u;
            continue;
        }

        float xi = x[i];
        float yi = y[i];
        float zi = z[i];
        float ri = radius[i];

        int32_t cx = coord_to_cell(xi, inv_cell);
        int32_t cy = coord_to_cell(yi, inv_cell);
        int32_t cz = coord_to_cell(zi, inv_cell);

        uint32_t hx0 = (uint32_t)(cx - 1) * PHASE_HASH_P1;
        uint32_t hy0 = (uint32_t)(cy - 1) * PHASE_HASH_P2;
        uint32_t hz0 = (uint32_t)(cz - 1) * PHASE_HASH_P3;
        const uint32_t hx[3] = { hx0, hx0 + PHASE_HASH_P1, hx0 + 2u * PHASE_HASH_P1 };
        const uint32_t hy[3] = { hy0, hy0 + PHASE_HASH_P2, hy0 + 2u * PHASE_HASH_P2 };
        const uint32_t hz[3] = { hz0, hz0 + PHASE_HASH_P3, hz0 + 2u * PHASE_HASH_P3 };

        uint32_t uniq_buckets[27];
        uint32_t uniq_cnt = 0u;
        for (int dz = 0; dz < 3; ++dz) {
            uint32_t hzz = hz[dz];
            for (int dy = 0; dy < 3; ++dy) {
                uint32_t hyz = hzz ^ hy[dy];
                for (int dx = 0; dx < 3; ++dx) {
                    uint32_t b = (hyz ^ hx[dx]) & mask;
                    if (((cell_nonempty[b >> 6] >> (b & 63u)) & 1ULL) == 0ULL) {
                        continue;
                    }
                    int dup = 0;
                    for (uint32_t u = 0u; u < uniq_cnt; ++u) {
                        if (uniq_buckets[u] == b) {
                            dup = 1;
                            break;
                        }
                    }
                    if (!dup) {
                        uniq_buckets[uniq_cnt++] = b;
                    }
                }
            }
        }

        int had_hit = 0;
        float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
        float dpx = 0.0f, dpy = 0.0f, dpz = 0.0f;
        float dwx = 0.0f, dwy = 0.0f, dwz = 0.0f;

#if defined(__AVX512F__)
        const __m512 v_ref4 = _mm512_set_ps(
            -ri, zi, yi, xi,
            -ri, zi, yi, xi,
            -ri, zi, yi, xi,
            -ri, zi, yi, xi
        );
#elif defined(__AVX2__)
        const __m256 v_ref2 = _mm256_set_ps(
            -ri, zi, yi, xi,
            -ri, zi, yi, xi
        );
#elif defined(__ARM_NEON)
        const float ref_arr[4] = { xi, yi, zi, -ri };
        const float32x4_t v_ref1 = vld1q_f32(ref_arr);
#endif

        for (uint32_t u = 0u; u < uniq_cnt; ++u) {
            uint32_t b = uniq_buckets[u];
            uint32_t k = cell_offset[b];
            uint32_t k_end = cell_offset[b + 1u];

#if defined(__AVX512F__)
            /* Process 4 cache-line-packed spheres (64 bytes) per AVX-512 load */
            for (; k + 4u <= k_end; k += 4u) {
                const float *sp = &sxyr[k * 4u];
                __m512 d = _mm512_sub_ps(_mm512_loadu_ps(sp), v_ref4);
                __m512 sq = _mm512_mul_ps(d, d);
                float sq_buf[16];
                _mm512_storeu_ps(sq_buf, sq);
                for (uint32_t lane = 0u; lane < 4u; ++lane) {
                    const float *s4 = &sq_buf[lane * 4u];
                    if ((s4[0] + s4[1]) + s4[2] < s4[3]) {
                        uint32_t j = sorted_ids[k + lane];
                        if (j != i) {
                            had_hit = 1;
                            const float *p4 = &sp[lane * 4u];
                            resolve_pair_impulse(
                                i, j,
                                xi, yi, zi, vx[i], vy[i], vz[i], inv_mi, ri,
                                p4[0], p4[1], p4[2],
                                vx[j], vy[j], vz[j], inv_mass[j], p4[3],
                                rest, fric,
                                &dvx, &dvy, &dvz,
                                &dpx, &dpy, &dpz,
                                &dwx, &dwy, &dwz
                            );
                        }
                    }
                }
            }
#elif defined(__AVX2__)
            for (; k + 2u <= k_end; k += 2u) {
                const float *sp = &sxyr[k * 4u];
                __m256 d = _mm256_sub_ps(_mm256_loadu_ps(sp), v_ref2);
                __m256 sq = _mm256_mul_ps(d, d);
                float sq_buf[8];
                _mm256_storeu_ps(sq_buf, sq);
                for (uint32_t lane = 0u; lane < 2u; ++lane) {
                    const float *s4 = &sq_buf[lane * 4u];
                    if ((s4[0] + s4[1]) + s4[2] < s4[3]) {
                        uint32_t j = sorted_ids[k + lane];
                        if (j != i) {
                            had_hit = 1;
                            const float *p4 = &sp[lane * 4u];
                            resolve_pair_impulse(
                                i, j,
                                xi, yi, zi, vx[i], vy[i], vz[i], inv_mi, ri,
                                p4[0], p4[1], p4[2],
                                vx[j], vy[j], vz[j], inv_mass[j], p4[3],
                                rest, fric,
                                &dvx, &dvy, &dvz,
                                &dpx, &dpy, &dpz,
                                &dwx, &dwy, &dwz
                            );
                        }
                    }
                }
            }
#elif defined(__ARM_NEON)
            for (; k < k_end; ++k) {
                const float *p4 = &sxyr[k * 4u];
                float32x4_t d = vsubq_f32(vld1q_f32(p4), v_ref1);
                float32x4_t sq = vmulq_f32(d, d);
                float s4[4];
                vst1q_f32(s4, sq);
                if ((s4[0] + s4[1]) + s4[2] < s4[3]) {
                    uint32_t j = sorted_ids[k];
                    if (j != i) {
                        had_hit = 1;
                        resolve_pair_impulse(
                            i, j,
                            xi, yi, zi, vx[i], vy[i], vz[i], inv_mi, ri,
                            p4[0], p4[1], p4[2],
                            vx[j], vy[j], vz[j], inv_mass[j], p4[3],
                            rest, fric,
                            &dvx, &dvy, &dvz,
                            &dpx, &dpy, &dpz,
                            &dwx, &dwy, &dwz
                        );
                    }
                }
            }
#endif
            for (; k < k_end; ++k) {
                const float *p4 = &sxyr[k * 4u];
                float dx = p4[0] - xi;
                float dy = p4[1] - yi;
                float dz = p4[2] - zi;
                float rs = p4[3] + ri;
                if ((dx * dx + dy * dy) + dz * dz < rs * rs) {
                    uint32_t j = sorted_ids[k];
                    if (j != i) {
                        had_hit = 1;
                        resolve_pair_impulse(
                            i, j,
                            xi, yi, zi, vx[i], vy[i], vz[i], inv_mi, ri,
                            p4[0], p4[1], p4[2],
                            vx[j], vy[j], vz[j], inv_mass[j], p4[3],
                            rest, fric,
                            &dvx, &dvy, &dvz,
                            &dpx, &dpy, &dpz,
                            &dwx, &dwy, &dwz
                        );
                    }
                }
            }
        }

        hit_flag[i] = (uint8_t)had_hit;
        if (had_hit) {
            w->acc_dvx[i] = dvx;
            w->acc_dvy[i] = dvy;
            w->acc_dvz[i] = dvz;
            w->acc_dpx[i] = dpx;
            w->acc_dpy[i] = dpy;
            w->acc_dpz[i] = dpz;
            w->acc_dwx[i] = dwx;
            w->acc_dwy[i] = dwy;
            w->acc_dwz[i] = dwz;
        }
    }
}

/* ============================================================================
 * Phase 3: Sparse-Aware Apply of Accumulated Impulses
 * ============================================================================ */

static void apply_accum_range_simd(
    phase_physics_world_t *w,
    uint32_t start,
    uint32_t end
) {
    uint32_t i = start;
    const uint8_t * restrict flags = w->hit_flag;

    for (; i + 8u <= end; i += 8u) {
        uint64_t mask8 = 0ULL;
        memcpy(&mask8, &flags[i], sizeof(mask8));
        if (mask8 == 0ULL) {
            continue;
        }
        for (uint32_t k = i; k < i + 8u; ++k) {
            if (flags[k]) {
                w->x[k]  += w->acc_dpx[k];
                w->y[k]  += w->acc_dpy[k];
                w->z[k]  += w->acc_dpz[k];
                w->vx[k] += w->acc_dvx[k];
                w->vy[k] += w->acc_dvy[k];
                w->vz[k] += w->acc_dvz[k];
                w->wx[k] += w->acc_dwx[k];
                w->wy[k] += w->acc_dwy[k];
                w->wz[k] += w->acc_dwz[k];
            }
        }
    }
    for (; i < end; ++i) {
        if (flags[i]) {
            w->x[i]  += w->acc_dpx[i];
            w->y[i]  += w->acc_dpy[i];
            w->z[i]  += w->acc_dpz[i];
            w->vx[i] += w->acc_dvx[i];
            w->vy[i] += w->acc_dvy[i];
            w->vz[i] += w->acc_dvz[i];
            w->wx[i] += w->acc_dwx[i];
            w->wy[i] += w->acc_dwy[i];
            w->wz[i] += w->acc_dwz[i];
        }
    }
}

/* ============================================================================
 * Parallel Chunk Helpers (16-Element Aligned Ranges for 64B SIMD Alignment)
 * ============================================================================ */

typedef struct step_job_ctx {
    phase_physics_world_t *w;
    const phase_physics_config_t *cfg;
    float ldamp;
    float adamp;
    float wall_damp;
    float inv_cell;
} step_job_ctx_t;

static inline void compute_aligned_chunk(
    uint32_t total,
    uint32_t chunk_idx,
    uint32_t num_chunks,
    uint32_t *out_start,
    uint32_t *out_end
) {
    uint32_t blocks = (total + 15u) / 16u;
    uint32_t b_start = (blocks * chunk_idx) / num_chunks;
    uint32_t b_end = (blocks * (chunk_idx + 1u)) / num_chunks;
    uint32_t s = b_start * 16u;
    uint32_t e = b_end * 16u;
    if (s > total) s = total;
    if (e > total) e = total;
    *out_start = s;
    *out_end = e;
}

static void job_integrate_and_hash(void *raw_ctx, uint32_t chunk_idx, uint32_t num_chunks) {
    step_job_ctx_t *ctx = (step_job_ctx_t *)raw_ctx;
    uint32_t s = 0u, e = 0u;
    compute_aligned_chunk(ctx->w->count, chunk_idx, num_chunks, &s, &e);
    if (s >= e) {
        return;
    }
    integrate_range_simd(ctx->w, ctx->cfg, s, e, ctx->ldamp, ctx->adamp, ctx->wall_damp);
    hash_range_simd(ctx->w, s, e, ctx->inv_cell);
}

static void job_pack_sxyr(void *raw_ctx, uint32_t chunk_idx, uint32_t num_chunks) {
    step_job_ctx_t *ctx = (step_job_ctx_t *)raw_ctx;
    phase_physics_world_t *w = ctx->w;
    uint32_t s = 0u, e = 0u;
    compute_aligned_chunk(w->count, chunk_idx, num_chunks, &s, &e);
    const uint32_t * restrict sorted_ids = w->sorted_ids;
    const float * restrict x = w->x;
    const float * restrict y = w->y;
    const float * restrict z = w->z;
    const float * restrict radius = w->radius;
    float * restrict sxyr = w->sxyr;

    for (uint32_t k = s; k < e; ++k) {
        uint32_t id = sorted_ids[k];
        float *dst = &sxyr[k * 4u];
        dst[0] = x[id];
        dst[1] = y[id];
        dst[2] = z[id];
        dst[3] = radius[id];
    }
}

static void job_collide(void *raw_ctx, uint32_t chunk_idx, uint32_t num_chunks) {
    step_job_ctx_t *ctx = (step_job_ctx_t *)raw_ctx;
    uint32_t s = 0u, e = 0u;
    compute_aligned_chunk(ctx->w->count, chunk_idx, num_chunks, &s, &e);
    if (s >= e) {
        return;
    }
    collide_range_simd(ctx->w, ctx->cfg, s, e, ctx->inv_cell);
}

static void job_apply_accum(void *raw_ctx, uint32_t chunk_idx, uint32_t num_chunks) {
    step_job_ctx_t *ctx = (step_job_ctx_t *)raw_ctx;
    uint32_t s = 0u, e = 0u;
    compute_aligned_chunk(ctx->w->count, chunk_idx, num_chunks, &s, &e);
    if (s >= e) {
        return;
    }
    apply_accum_range_simd(ctx->w, s, e);
}

/* ============================================================================
 * Public Step API: Production SIMD + Parallel (`phase_physics_step`)
 * ============================================================================ */

void phase_physics_step(
    phase_physics_world_t *w,
    const phase_physics_config_t *cfg
) {
    if (w == NULL || cfg == NULL || w->count == 0u) {
        return;
    }

    const uint32_t n = w->count;
    const float cell_size = (cfg->cell_size > 1e-4f) ? cfg->cell_size : 1.0f;
    const float inv_cell = 1.0f / cell_size;

    float ldamp = 1.0f - cfg->linear_damping * cfg->dt;
    if (ldamp < 0.0f) ldamp = 0.0f;
    float adamp = 1.0f - cfg->angular_damping * cfg->dt;
    if (adamp < 0.0f) adamp = 0.0f;
    float wall_damp = 1.0f - cfg->friction * PHASE_WALL_FRIC_SCALE;
    if (wall_damp < 0.0f) wall_damp = 0.0f;

    uint32_t threads = cfg->num_threads;
    if (threads == 0u) {
        threads = phase_physics_default_threads();
    }
    if (n < PHASE_PHYS_MT_THRESHOLD) {
        threads = 1u;
    }

    step_job_ctx_t ctx;
    ctx.w = w;
    ctx.cfg = cfg;
    ctx.ldamp = ldamp;
    ctx.adamp = adamp;
    ctx.wall_damp = wall_damp;
    ctx.inv_cell = inv_cell;

    /* Phase 1 + 2A.1: Symplectic Euler + Quaternion + Boundary + Spatial Hash Keys */
    phase_phys_parallel_for(threads, job_integrate_and_hash, &ctx);

    /* Phase 2A.2: Deterministic Counting Sort into CSR Buckets + L1 Occupancy Bitset */
    uint32_t * restrict cell_count = w->cell_count;
    uint32_t * restrict cell_offset = w->cell_offset;
    uint32_t * restrict cell_cursor = w->cell_cursor;
    uint64_t * restrict cell_nonempty = w->cell_nonempty;
    const uint32_t * restrict body_hash = w->body_hash;
    uint32_t * restrict sorted_ids = w->sorted_ids;

    memset(cell_count, 0, (size_t)w->hash_size * sizeof(uint32_t));
    memset(cell_nonempty, 0, ((size_t)w->hash_size / 64u) * sizeof(uint64_t));
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t h = body_hash[i];
        cell_count[h]++;
        cell_nonempty[h >> 6] |= (1ULL << (h & 63u));
    }

    uint32_t running = 0u;
    for (uint32_t b = 0u; b < w->hash_size; ++b) {
        cell_offset[b] = running;
        cell_cursor[b] = running;
        running += cell_count[b];
    }
    cell_offset[w->hash_size] = running;

    for (uint32_t i = 0u; i < n; ++i) {
        sorted_ids[cell_cursor[body_hash[i]]++] = i;
    }

    /* Phase 2A.3: Parallel sequential-write pack of 16-byte {x, y, z, r} spheres */
    phase_phys_parallel_for(threads, job_pack_sxyr, &ctx);

    /* Phase 2B: Deterministic Parallel SIMD Broadphase + Narrowphase Impulse Accumulation */
    phase_phys_parallel_for(threads, job_collide, &ctx);

    /* Phase 3: Apply Accumulated Impulses & Positional Corrections */
    phase_phys_parallel_for(threads, job_apply_accum, &ctx);
}

/* ============================================================================
 * Public Step API: Clean Scalar Reference Baseline (`phase_physics_step_ref`)
 * ============================================================================ */

void phase_physics_step_ref(
    phase_physics_world_t *w,
    const phase_physics_config_t *cfg
) {
    if (w == NULL || cfg == NULL || w->count == 0u) {
        return;
    }

    const uint32_t n = w->count;
    const float cell_size = (cfg->cell_size > 1e-4f) ? cfg->cell_size : 1.0f;
    const float inv_cell = 1.0f / cell_size;

    float ldamp = 1.0f - cfg->linear_damping * cfg->dt;
    if (ldamp < 0.0f) ldamp = 0.0f;
    float adamp = 1.0f - cfg->angular_damping * cfg->dt;
    if (adamp < 0.0f) adamp = 0.0f;
    float wall_damp = 1.0f - cfg->friction * PHASE_WALL_FRIC_SCALE;
    if (wall_damp < 0.0f) wall_damp = 0.0f;

    /* Phase 1: Scalar integration + quaternion + box boundary */
    PHASE_PHYS_NO_VECTORIZE
    for (uint32_t i = 0u; i < n; ++i) {
        integrate_body_scalar(w, cfg, i, ldamp, adamp, wall_damp);
    }

    /* Phase 2A: Scalar spatial hash grid build */
    memset(w->cell_count, 0, (size_t)w->hash_size * sizeof(uint32_t));
    PHASE_PHYS_NO_VECTORIZE
    for (uint32_t i = 0u; i < n; ++i) {
        int32_t cx = coord_to_cell(w->x[i], inv_cell);
        int32_t cy = coord_to_cell(w->y[i], inv_cell);
        int32_t cz = coord_to_cell(w->z[i], inv_cell);
        uint32_t h = spatial_hash_coords(cx, cy, cz, w->hash_mask);
        w->body_hash[i] = h;
        w->cell_count[h]++;
    }

    uint32_t running = 0u;
    PHASE_PHYS_NO_VECTORIZE
    for (uint32_t b = 0u; b < w->hash_size; ++b) {
        w->cell_offset[b] = running;
        w->cell_cursor[b] = running;
        running += w->cell_count[b];
    }
    w->cell_offset[w->hash_size] = running;

    PHASE_PHYS_NO_VECTORIZE
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t pos = w->cell_cursor[w->body_hash[i]]++;
        w->sorted_ids[pos] = i;
    }

    /* Phase 2B: Scalar broadphase + narrowphase collision resolution */
    const float rest = cfg->restitution;
    const float fric = cfg->friction;
    const uint32_t mask = w->hash_mask;

    PHASE_PHYS_NO_VECTORIZE
    for (uint32_t i = 0u; i < n; ++i) {
        float inv_mi = w->inv_mass[i];
        if (inv_mi <= 0.0f) {
            w->acc_dvx[i] = 0.0f;
            w->acc_dvy[i] = 0.0f;
            w->acc_dvz[i] = 0.0f;
            w->acc_dpx[i] = 0.0f;
            w->acc_dpy[i] = 0.0f;
            w->acc_dpz[i] = 0.0f;
            w->acc_dwx[i] = 0.0f;
            w->acc_dwy[i] = 0.0f;
            w->acc_dwz[i] = 0.0f;
            continue;
        }

        float xi = w->x[i];
        float yi = w->y[i];
        float zi = w->z[i];
        float vxi = w->vx[i];
        float vyi = w->vy[i];
        float vzi = w->vz[i];
        float ri = w->radius[i];

        int32_t cx = coord_to_cell(xi, inv_cell);
        int32_t cy = coord_to_cell(yi, inv_cell);
        int32_t cz = coord_to_cell(zi, inv_cell);

        uint32_t uniq_buckets[27];
        uint32_t uniq_cnt = 0u;
        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    uint32_t b = spatial_hash_coords(cx + dx, cy + dy, cz + dz, mask);
                    if (w->cell_count[b] == 0u) {
                        continue;
                    }
                    int dup = 0;
                    for (uint32_t u = 0u; u < uniq_cnt; ++u) {
                        if (uniq_buckets[u] == b) {
                            dup = 1;
                            break;
                        }
                    }
                    if (!dup) {
                        uniq_buckets[uniq_cnt++] = b;
                    }
                }
            }
        }

        float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
        float dpx = 0.0f, dpy = 0.0f, dpz = 0.0f;
        float dwx = 0.0f, dwy = 0.0f, dwz = 0.0f;

        for (uint32_t u = 0u; u < uniq_cnt; ++u) {
            uint32_t b = uniq_buckets[u];
            uint32_t k_start = w->cell_offset[b];
            uint32_t k_end = w->cell_offset[b + 1u];
            PHASE_PHYS_NO_VECTORIZE
            for (uint32_t k = k_start; k < k_end; ++k) {
                uint32_t j = w->sorted_ids[k];
                if (j == i) {
                    continue;
                }
                resolve_pair_impulse(
                    i, j,
                    xi, yi, zi, vxi, vyi, vzi, inv_mi, ri,
                    w->x[j], w->y[j], w->z[j],
                    w->vx[j], w->vy[j], w->vz[j], w->inv_mass[j], w->radius[j],
                    rest, fric,
                    &dvx, &dvy, &dvz,
                    &dpx, &dpy, &dpz,
                    &dwx, &dwy, &dwz
                );
            }
        }

        w->acc_dvx[i] = dvx;
        w->acc_dvy[i] = dvy;
        w->acc_dvz[i] = dvz;
        w->acc_dpx[i] = dpx;
        w->acc_dpy[i] = dpy;
        w->acc_dpz[i] = dpz;
        w->acc_dwx[i] = dwx;
        w->acc_dwy[i] = dwy;
        w->acc_dwz[i] = dwz;
    }

    /* Phase 3: Scalar apply accumulated impulses & positional corrections */
    PHASE_PHYS_NO_VECTORIZE
    for (uint32_t i = 0u; i < n; ++i) {
        w->x[i]  += w->acc_dpx[i];
        w->y[i]  += w->acc_dpy[i];
        w->z[i]  += w->acc_dpz[i];
        w->vx[i] += w->acc_dvx[i];
        w->vy[i] += w->acc_dvy[i];
        w->vz[i] += w->acc_dvz[i];
        w->wx[i] += w->acc_dwx[i];
        w->wy[i] += w->acc_dwy[i];
        w->wz[i] += w->acc_dwz[i];
    }
}

/* ============================================================================
 * Verification Utilities: FNV-1a Checksum & Max Absolute Error
 * ============================================================================ */

static inline uint64_t fnv1a_mix_f32(uint64_t h, float v) {
    if (v == 0.0f) {
        v = 0.0f; /* canonicalize -0.0f to +0.0f */
    }
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    for (int b = 0; b < 4; ++b) {
        h ^= (uint64_t)((bits >> (b * 8)) & 0xFFu);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t phase_physics_checksum_fnv1a(const phase_physics_world_t *w) {
    if (w == NULL) {
        return 0ULL;
    }
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < w->count; ++i) {
        h = fnv1a_mix_f32(h, w->x[i]);
        h = fnv1a_mix_f32(h, w->y[i]);
        h = fnv1a_mix_f32(h, w->z[i]);
        h = fnv1a_mix_f32(h, w->vx[i]);
        h = fnv1a_mix_f32(h, w->vy[i]);
        h = fnv1a_mix_f32(h, w->vz[i]);
        h = fnv1a_mix_f32(h, w->qx[i]);
        h = fnv1a_mix_f32(h, w->qy[i]);
        h = fnv1a_mix_f32(h, w->qz[i]);
        h = fnv1a_mix_f32(h, w->qw[i]);
        h = fnv1a_mix_f32(h, w->wx[i]);
        h = fnv1a_mix_f32(h, w->wy[i]);
        h = fnv1a_mix_f32(h, w->wz[i]);
    }
    return h;
}

float phase_physics_max_abs_err(
    const phase_physics_world_t *a,
    const phase_physics_world_t *b
) {
    if (a == NULL || b == NULL || a->count != b->count) {
        return INFINITY;
    }
    float max_err = 0.0f;
    for (uint32_t i = 0u; i < a->count; ++i) {
        const float diffs[13] = {
            fabsf(a->x[i]  - b->x[i]),
            fabsf(a->y[i]  - b->y[i]),
            fabsf(a->z[i]  - b->z[i]),
            fabsf(a->vx[i] - b->vx[i]),
            fabsf(a->vy[i] - b->vy[i]),
            fabsf(a->vz[i] - b->vz[i]),
            fabsf(a->qx[i] - b->qx[i]),
            fabsf(a->qy[i] - b->qy[i]),
            fabsf(a->qz[i] - b->qz[i]),
            fabsf(a->qw[i] - b->qw[i]),
            fabsf(a->wx[i] - b->wx[i]),
            fabsf(a->wy[i] - b->wy[i]),
            fabsf(a->wz[i] - b->wz[i])
        };
        for (int k = 0; k < 13; ++k) {
            if (diffs[k] > max_err) {
                max_err = diffs[k];
            }
        }
    }
    return max_err;
}
