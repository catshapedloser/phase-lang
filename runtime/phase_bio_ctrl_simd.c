#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_bio_ctrl_simd.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(PHASE_BACKEND_AVX512) || defined(PHASE_BACKEND_AVX2)
#include <immintrin.h>
#elif defined(PHASE_BACKEND_NEON)
#include <arm_neon.h>
#endif

#define PHASE_MAX_THREADS 64
#define PHASE_DNA_HASH_MULT 0x9E3779B97F4A7C15ULL

/* --------------------------------------------------------------------------
 * Metadata & 64-byte aligned allocator helpers (setup/teardown only)
 * -------------------------------------------------------------------------- */
const char *phase_bio_ctrl_backend_name(void) {
#if defined(PHASE_BACKEND_AVX512)
    return "AVX-512F";
#elif defined(PHASE_BACKEND_AVX2)
    return "AVX2+FMA";
#elif defined(PHASE_BACKEND_NEON)
    return "ARM64-NEON";
#else
    return "SCALAR";
#endif
}

int phase_bio_ctrl_default_threads(void) {
#if defined(__APPLE__)
    int ncpu = 0;
    size_t len = sizeof(ncpu);
    if (sysctlbyname("hw.logicalcpu", &ncpu, &len, NULL, 0) == 0 && ncpu > 0) {
        return ncpu > PHASE_MAX_THREADS ? PHASE_MAX_THREADS : ncpu;
    }
    return 1;
#else
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) {
        return 1;
    }
    if (ncpu > PHASE_MAX_THREADS) {
        return PHASE_MAX_THREADS;
    }
    return (int)ncpu;
#endif
}

void *phase_aligned_alloc64(size_t bytes) {
    if (bytes == 0) {
        bytes = 64;
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0) {
        return NULL;
    }
    return ptr;
}

void phase_aligned_free64(void *ptr) {
    free(ptr);
}

/* --------------------------------------------------------------------------
 * Zero-allocation parallel dispatch:
 * - __APPLE__: Grand Central Dispatch (dispatch_apply_f)
 * - Linux/POSIX: persistent static spin-wait pthread pool
 * -------------------------------------------------------------------------- */
typedef void (*phase_task_fn_t)(void *ctx, size_t task_idx, size_t num_tasks);

#if defined(__APPLE__)

typedef struct {
    phase_task_fn_t fn;
    void *ctx;
    size_t num_tasks;
} phase_gcd_pack_t;

static void phase_gcd_trampoline(void *packed, size_t idx) {
    const phase_gcd_pack_t *p = (const phase_gcd_pack_t *)packed;
    p->fn(p->ctx, idx, p->num_tasks);
}

static void phase_parallel_for(int num_threads, phase_task_fn_t fn, void *ctx) {
    size_t nt = (num_threads > 0) ? (size_t)num_threads : (size_t)phase_bio_ctrl_default_threads();
    if (nt <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    if (nt > PHASE_MAX_THREADS) {
        nt = PHASE_MAX_THREADS;
    }
    phase_gcd_pack_t pack;
    pack.fn = fn;
    pack.ctx = ctx;
    pack.num_tasks = nt;
    dispatch_apply_f(nt,
                     dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                     &pack,
                     phase_gcd_trampoline);
}

void phase_bio_ctrl_pool_shutdown(void) {
    /* No-op: Apple GCD manages its own thread pool. */
}

#else

static inline void phase_cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

typedef struct {
    pthread_mutex_t init_mu;
    int initialized;
    int worker_count; /* number of spawned background threads (excluding caller) */
    pthread_t threads[PHASE_MAX_THREADS];
    size_t ids[PHASE_MAX_THREADS];

    _Atomic uint64_t epoch;
    _Atomic size_t active_tasks;
    _Atomic size_t done_count;
    _Atomic int shutdown;

    phase_task_fn_t fn;
    void *ctx;
} phase_pool_t;

static phase_pool_t g_pool = {
    .init_mu = PTHREAD_MUTEX_INITIALIZER,
    .initialized = 0,
    .worker_count = 0,
};

static void *phase_worker_main(void *arg) {
    const size_t my_idx = *(const size_t *)arg; /* 1 .. worker_count */
    uint64_t seen_epoch = 0;

    for (;;) {
        uint64_t cur_epoch;
        while ((cur_epoch = atomic_load_explicit(&g_pool.epoch, memory_order_acquire)) == seen_epoch) {
            if (atomic_load_explicit(&g_pool.shutdown, memory_order_acquire)) {
                return NULL;
            }
            phase_cpu_relax();
        }
        seen_epoch = cur_epoch;
        if (atomic_load_explicit(&g_pool.shutdown, memory_order_acquire)) {
            return NULL;
        }

        const size_t nt = atomic_load_explicit(&g_pool.active_tasks, memory_order_relaxed);
        if (my_idx < nt) {
            g_pool.fn(g_pool.ctx, my_idx, nt);
            atomic_fetch_add_explicit(&g_pool.done_count, 1, memory_order_release);
        }
    }
}

static void phase_pool_ensure_workers(int needed_total) {
    if (needed_total <= 1) {
        return;
    }
    if (needed_total > PHASE_MAX_THREADS) {
        needed_total = PHASE_MAX_THREADS;
    }
    const int needed_bg = needed_total - 1;
    if (g_pool.initialized && g_pool.worker_count >= needed_bg) {
        return;
    }

    pthread_mutex_lock(&g_pool.init_mu);
    if (atomic_load_explicit(&g_pool.shutdown, memory_order_relaxed)) {
        atomic_store_explicit(&g_pool.shutdown, 0, memory_order_release);
    }
    while (g_pool.worker_count < needed_bg) {
        int slot = g_pool.worker_count;
        g_pool.ids[slot] = (size_t)(slot + 1);
        if (pthread_create(&g_pool.threads[slot], NULL, phase_worker_main, &g_pool.ids[slot]) != 0) {
            break;
        }
        g_pool.worker_count++;
    }
    g_pool.initialized = 1;
    pthread_mutex_unlock(&g_pool.init_mu);
}

static void phase_parallel_for(int num_threads, phase_task_fn_t fn, void *ctx) {
    int nt = (num_threads > 0) ? num_threads : phase_bio_ctrl_default_threads();
    if (nt <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    if (nt > PHASE_MAX_THREADS) {
        nt = PHASE_MAX_THREADS;
    }

    phase_pool_ensure_workers(nt);
    const int avail_total = g_pool.worker_count + 1;
    if (nt > avail_total) {
        nt = avail_total;
    }
    if (nt <= 1) {
        fn(ctx, 0, 1);
        return;
    }

    g_pool.fn = fn;
    g_pool.ctx = ctx;
    atomic_store_explicit(&g_pool.active_tasks, (size_t)nt, memory_order_relaxed);
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_release);

    /* Calling thread executes task 0 directly (zero idle waste). */
    fn(ctx, 0, (size_t)nt);

    const size_t expected_bg = (size_t)(nt - 1);
    while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < expected_bg) {
        phase_cpu_relax();
    }
}

void phase_bio_ctrl_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool.init_mu);
    if (!g_pool.initialized || g_pool.worker_count == 0) {
        pthread_mutex_unlock(&g_pool.init_mu);
        return;
    }
    atomic_store_explicit(&g_pool.shutdown, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_release);
    for (int i = 0; i < g_pool.worker_count; ++i) {
        pthread_join(g_pool.threads[i], NULL);
    }
    g_pool.worker_count = 0;
    g_pool.initialized = 0;
    atomic_store_explicit(&g_pool.shutdown, 0, memory_order_release);
    pthread_mutex_unlock(&g_pool.init_mu);
}

#endif

/* --------------------------------------------------------------------------
 * Kernel A: Batch 6-State EKF Predict + Scalar Measurement Update
 * -------------------------------------------------------------------------- */
static inline float ekf_clamp_pos_f(float x) {
    if (!(x >= 1e-12f)) {
        return 1e-12f;
    }
    if (x > 1e6f) {
        return 1e6f;
    }
    return x;
}

static inline float ekf_clamp_state_f(float x) {
    if (!(x == x)) {
        return 0.0f;
    }
    if (x < -1e6f) {
        return -1e6f;
    }
    if (x > 1e6f) {
        return 1e6f;
    }
    return x;
}

static void ekf6_range_scalar(phase_ekf6_soa_t *s, size_t begin, size_t end, size_t ticks) {
    const float dt = s->dt;
    const float dt2 = dt * dt;
    const float q_pos = s->q_pos;
    const float q_vel = s->q_vel;
    const float r_safe = ekf_clamp_pos_f(s->r_meas);

    for (size_t i = begin; i < end; ++i) {
        float px = s->px[i], py = s->py[i], pz = s->pz[i];
        float vx = s->vx[i], vy = s->vy[i], vz = s->vz[i];
        float pp = s->p_pos[i];
        float pv = s->p_vel[i];
        const float mx = s->mx[i], my = s->my[i], mz = s->mz[i];

        for (size_t t = 0; t < ticks; ++t) {
            /* Constant-velocity predict */
            px += vx * dt;
            py += vy * dt;
            pz += vz * dt;
            pp = ekf_clamp_pos_f(pp + dt2 * pv + q_pos);
            pv = ekf_clamp_pos_f(pv + q_vel);

            /* Scalar Kalman gain */
            const float denom = ekf_clamp_pos_f(pp + r_safe);
            const float kp = pp / denom;
            const float kv = (pv * dt) / denom;
            const float omkp = 1.0f - kp;
            const float omkv = 1.0f - kv * dt;

            /* Measurement innovation + state update */
            const float rx = mx - px;
            const float ry = my - py;
            const float rz = mz - pz;

            px = ekf_clamp_state_f(px + kp * rx);
            py = ekf_clamp_state_f(py + kp * ry);
            pz = ekf_clamp_state_f(pz + kp * rz);
            vx = ekf_clamp_state_f(vx + kv * rx);
            vy = ekf_clamp_state_f(vy + kv * ry);
            vz = ekf_clamp_state_f(vz + kv * rz);

            /* Joseph-form covariance update */
            pp = ekf_clamp_pos_f((omkp * omkp) * pp + (kp * kp) * r_safe);
            pv = ekf_clamp_pos_f((omkv * omkv) * pv + (kv * kv) * r_safe);
        }

        s->px[i] = px;
        s->py[i] = py;
        s->pz[i] = pz;
        s->vx[i] = vx;
        s->vy[i] = vy;
        s->vz[i] = vz;
        s->p_pos[i] = pp;
        s->p_vel[i] = pv;
    }
}

void phase_ekf6_batch_scalar(phase_ekf6_soa_t *state, size_t ticks) {
    if (!state || state->count == 0 || ticks == 0) {
        return;
    }
    ekf6_range_scalar(state, 0, state->count, ticks);
}

#if defined(PHASE_BACKEND_AVX512)
static inline __m512 ekf_clamp_pos_512(__m512 x, __m512 lo, __m512 hi) {
    /* _mm512_max_ps(x, lo): if x is NaN, mask keeps lo via cmp. */
    __mmask16 ge_lo = _mm512_cmp_ps_mask(x, lo, _CMP_GE_OQ);
    x = _mm512_mask_blend_ps(ge_lo, lo, x);
    return _mm512_min_ps(x, hi);
}

static inline __m512 ekf_clamp_state_512(__m512 x, __m512 lo, __m512 hi, __m512 zero) {
    __mmask16 ok = _mm512_cmp_ps_mask(x, x, _CMP_ORD_Q);
    x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
    return _mm512_mask_blend_ps(ok, zero, x);
}

static void ekf6_range_simd(phase_ekf6_soa_t *s, size_t begin, size_t end, size_t ticks) {
    const __m512 v_dt = _mm512_set1_ps(s->dt);
    const __m512 v_dt2 = _mm512_set1_ps(s->dt * s->dt);
    const __m512 v_qp = _mm512_set1_ps(s->q_pos);
    const __m512 v_qv = _mm512_set1_ps(s->q_vel);
    const __m512 v_r = _mm512_set1_ps(ekf_clamp_pos_f(s->r_meas));
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_plo = _mm512_set1_ps(1e-12f);
    const __m512 v_phi = _mm512_set1_ps(1e6f);
    const __m512 v_slo = _mm512_set1_ps(-1e6f);
    const __m512 v_shi = _mm512_set1_ps(1e6f);

    size_t i = begin;
    for (; i + 16 <= end; i += 16) {
        __m512 px = _mm512_loadu_ps(s->px + i);
        __m512 py = _mm512_loadu_ps(s->py + i);
        __m512 pz = _mm512_loadu_ps(s->pz + i);
        __m512 vx = _mm512_loadu_ps(s->vx + i);
        __m512 vy = _mm512_loadu_ps(s->vy + i);
        __m512 vz = _mm512_loadu_ps(s->vz + i);
        __m512 pp = _mm512_loadu_ps(s->p_pos + i);
        __m512 pv = _mm512_loadu_ps(s->p_vel + i);
        const __m512 mx = _mm512_loadu_ps(s->mx + i);
        const __m512 my = _mm512_loadu_ps(s->my + i);
        const __m512 mz = _mm512_loadu_ps(s->mz + i);

        for (size_t t = 0; t < ticks; ++t) {
            px = _mm512_fmadd_ps(vx, v_dt, px);
            py = _mm512_fmadd_ps(vy, v_dt, py);
            pz = _mm512_fmadd_ps(vz, v_dt, pz);
            pp = ekf_clamp_pos_512(_mm512_add_ps(_mm512_fmadd_ps(v_dt2, pv, pp), v_qp), v_plo, v_phi);
            pv = ekf_clamp_pos_512(_mm512_add_ps(pv, v_qv), v_plo, v_phi);

            const __m512 denom = ekf_clamp_pos_512(_mm512_add_ps(pp, v_r), v_plo, v_phi);
            const __m512 kp = _mm512_div_ps(pp, denom);
            const __m512 kv = _mm512_div_ps(_mm512_mul_ps(pv, v_dt), denom);
            const __m512 omkp = _mm512_sub_ps(v_one, kp);
            const __m512 omkv = _mm512_fnmadd_ps(kv, v_dt, v_one);

            const __m512 rx = _mm512_sub_ps(mx, px);
            const __m512 ry = _mm512_sub_ps(my, py);
            const __m512 rz = _mm512_sub_ps(mz, pz);

            px = ekf_clamp_state_512(_mm512_fmadd_ps(kp, rx, px), v_slo, v_shi, v_zero);
            py = ekf_clamp_state_512(_mm512_fmadd_ps(kp, ry, py), v_slo, v_shi, v_zero);
            pz = ekf_clamp_state_512(_mm512_fmadd_ps(kp, rz, pz), v_slo, v_shi, v_zero);
            vx = ekf_clamp_state_512(_mm512_fmadd_ps(kv, rx, vx), v_slo, v_shi, v_zero);
            vy = ekf_clamp_state_512(_mm512_fmadd_ps(kv, ry, vy), v_slo, v_shi, v_zero);
            vz = ekf_clamp_state_512(_mm512_fmadd_ps(kv, rz, vz), v_slo, v_shi, v_zero);

            pp = ekf_clamp_pos_512(
                _mm512_fmadd_ps(_mm512_mul_ps(omkp, omkp), pp, _mm512_mul_ps(_mm512_mul_ps(kp, kp), v_r)),
                v_plo, v_phi);
            pv = ekf_clamp_pos_512(
                _mm512_fmadd_ps(_mm512_mul_ps(omkv, omkv), pv, _mm512_mul_ps(_mm512_mul_ps(kv, kv), v_r)),
                v_plo, v_phi);
        }

        _mm512_storeu_ps(s->px + i, px);
        _mm512_storeu_ps(s->py + i, py);
        _mm512_storeu_ps(s->pz + i, pz);
        _mm512_storeu_ps(s->vx + i, vx);
        _mm512_storeu_ps(s->vy + i, vy);
        _mm512_storeu_ps(s->vz + i, vz);
        _mm512_storeu_ps(s->p_pos + i, pp);
        _mm512_storeu_ps(s->p_vel + i, pv);
    }

    if (i < end) {
        ekf6_range_scalar(s, i, end, ticks);
    }
}

#elif defined(PHASE_BACKEND_AVX2)
static inline __m256 ekf_clamp_pos_256(__m256 x, __m256 lo, __m256 hi) {
    __m256 ge_lo = _mm256_cmp_ps(x, lo, _CMP_GE_OQ);
    x = _mm256_blendv_ps(lo, x, ge_lo);
    return _mm256_min_ps(x, hi);
}

static inline __m256 ekf_clamp_state_256(__m256 x, __m256 lo, __m256 hi, __m256 zero) {
    __m256 ok = _mm256_cmp_ps(x, x, _CMP_ORD_Q);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    return _mm256_blendv_ps(zero, x, ok);
}

static void ekf6_range_simd(phase_ekf6_soa_t *s, size_t begin, size_t end, size_t ticks) {
    const __m256 v_dt = _mm256_set1_ps(s->dt);
    const __m256 v_dt2 = _mm256_set1_ps(s->dt * s->dt);
    const __m256 v_qp = _mm256_set1_ps(s->q_pos);
    const __m256 v_qv = _mm256_set1_ps(s->q_vel);
    const __m256 v_r = _mm256_set1_ps(ekf_clamp_pos_f(s->r_meas));
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_plo = _mm256_set1_ps(1e-12f);
    const __m256 v_phi = _mm256_set1_ps(1e6f);
    const __m256 v_slo = _mm256_set1_ps(-1e6f);
    const __m256 v_shi = _mm256_set1_ps(1e6f);

    size_t i = begin;
    for (; i + 8 <= end; i += 8) {
        __m256 px = _mm256_loadu_ps(s->px + i);
        __m256 py = _mm256_loadu_ps(s->py + i);
        __m256 pz = _mm256_loadu_ps(s->pz + i);
        __m256 vx = _mm256_loadu_ps(s->vx + i);
        __m256 vy = _mm256_loadu_ps(s->vy + i);
        __m256 vz = _mm256_loadu_ps(s->vz + i);
        __m256 pp = _mm256_loadu_ps(s->p_pos + i);
        __m256 pv = _mm256_loadu_ps(s->p_vel + i);
        const __m256 mx = _mm256_loadu_ps(s->mx + i);
        const __m256 my = _mm256_loadu_ps(s->my + i);
        const __m256 mz = _mm256_loadu_ps(s->mz + i);

        for (size_t t = 0; t < ticks; ++t) {
            px = _mm256_fmadd_ps(vx, v_dt, px);
            py = _mm256_fmadd_ps(vy, v_dt, py);
            pz = _mm256_fmadd_ps(vz, v_dt, pz);
            pp = ekf_clamp_pos_256(_mm256_add_ps(_mm256_fmadd_ps(v_dt2, pv, pp), v_qp), v_plo, v_phi);
            pv = ekf_clamp_pos_256(_mm256_add_ps(pv, v_qv), v_plo, v_phi);

            const __m256 denom = ekf_clamp_pos_256(_mm256_add_ps(pp, v_r), v_plo, v_phi);
            const __m256 kp = _mm256_div_ps(pp, denom);
            const __m256 kv = _mm256_div_ps(_mm256_mul_ps(pv, v_dt), denom);
            const __m256 omkp = _mm256_sub_ps(v_one, kp);
            const __m256 omkv = _mm256_fnmadd_ps(kv, v_dt, v_one);

            const __m256 rx = _mm256_sub_ps(mx, px);
            const __m256 ry = _mm256_sub_ps(my, py);
            const __m256 rz = _mm256_sub_ps(mz, pz);

            px = ekf_clamp_state_256(_mm256_fmadd_ps(kp, rx, px), v_slo, v_shi, v_zero);
            py = ekf_clamp_state_256(_mm256_fmadd_ps(kp, ry, py), v_slo, v_shi, v_zero);
            pz = ekf_clamp_state_256(_mm256_fmadd_ps(kp, rz, pz), v_slo, v_shi, v_zero);
            vx = ekf_clamp_state_256(_mm256_fmadd_ps(kv, rx, vx), v_slo, v_shi, v_zero);
            vy = ekf_clamp_state_256(_mm256_fmadd_ps(kv, ry, vy), v_slo, v_shi, v_zero);
            vz = ekf_clamp_state_256(_mm256_fmadd_ps(kv, rz, vz), v_slo, v_shi, v_zero);

            pp = ekf_clamp_pos_256(
                _mm256_fmadd_ps(_mm256_mul_ps(omkp, omkp), pp, _mm256_mul_ps(_mm256_mul_ps(kp, kp), v_r)),
                v_plo, v_phi);
            pv = ekf_clamp_pos_256(
                _mm256_fmadd_ps(_mm256_mul_ps(omkv, omkv), pv, _mm256_mul_ps(_mm256_mul_ps(kv, kv), v_r)),
                v_plo, v_phi);
        }

        _mm256_storeu_ps(s->px + i, px);
        _mm256_storeu_ps(s->py + i, py);
        _mm256_storeu_ps(s->pz + i, pz);
        _mm256_storeu_ps(s->vx + i, vx);
        _mm256_storeu_ps(s->vy + i, vy);
        _mm256_storeu_ps(s->vz + i, vz);
        _mm256_storeu_ps(s->p_pos + i, pp);
        _mm256_storeu_ps(s->p_vel + i, pv);
    }

    if (i < end) {
        ekf6_range_scalar(s, i, end, ticks);
    }
}

#elif defined(PHASE_BACKEND_NEON)
static inline float32x4_t ekf_clamp_pos_neon(float32x4_t x, float32x4_t lo, float32x4_t hi) {
    uint32x4_t ge_lo = vcgeq_f32(x, lo);
    x = vbslq_f32(ge_lo, x, lo);
    return vminq_f32(x, hi);
}

static inline float32x4_t ekf_clamp_state_neon(float32x4_t x, float32x4_t lo, float32x4_t hi, float32x4_t zero) {
    uint32x4_t ok = vceqq_f32(x, x);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    return vbslq_f32(ok, x, zero);
}

static void ekf6_range_simd(phase_ekf6_soa_t *s, size_t begin, size_t end, size_t ticks) {
    const float32x4_t v_dt = vdupq_n_f32(s->dt);
    const float32x4_t v_dt2 = vdupq_n_f32(s->dt * s->dt);
    const float32x4_t v_qp = vdupq_n_f32(s->q_pos);
    const float32x4_t v_qv = vdupq_n_f32(s->q_vel);
    const float32x4_t v_r = vdupq_n_f32(ekf_clamp_pos_f(s->r_meas));
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_plo = vdupq_n_f32(1e-12f);
    const float32x4_t v_phi = vdupq_n_f32(1e6f);
    const float32x4_t v_slo = vdupq_n_f32(-1e6f);
    const float32x4_t v_shi = vdupq_n_f32(1e6f);

    size_t i = begin;
    for (; i + 4 <= end; i += 4) {
        float32x4_t px = vld1q_f32(s->px + i);
        float32x4_t py = vld1q_f32(s->py + i);
        float32x4_t pz = vld1q_f32(s->pz + i);
        float32x4_t vx = vld1q_f32(s->vx + i);
        float32x4_t vy = vld1q_f32(s->vy + i);
        float32x4_t vz = vld1q_f32(s->vz + i);
        float32x4_t pp = vld1q_f32(s->p_pos + i);
        float32x4_t pv = vld1q_f32(s->p_vel + i);
        const float32x4_t mx = vld1q_f32(s->mx + i);
        const float32x4_t my = vld1q_f32(s->my + i);
        const float32x4_t mz = vld1q_f32(s->mz + i);

        for (size_t t = 0; t < ticks; ++t) {
            px = vmlaq_f32(px, vx, v_dt);
            py = vmlaq_f32(py, vy, v_dt);
            pz = vmlaq_f32(pz, vz, v_dt);
            pp = ekf_clamp_pos_neon(vaddq_f32(vmlaq_f32(pp, v_dt2, pv), v_qp), v_plo, v_phi);
            pv = ekf_clamp_pos_neon(vaddq_f32(pv, v_qv), v_plo, v_phi);

            const float32x4_t denom = ekf_clamp_pos_neon(vaddq_f32(pp, v_r), v_plo, v_phi);
#if defined(__aarch64__)
            const float32x4_t kp = vdivq_f32(pp, denom);
            const float32x4_t kv = vdivq_f32(vmulq_f32(pv, v_dt), denom);
#else
            float32x4_t inv = vrecpeq_f32(denom);
            inv = vmulq_f32(vrecpsq_f32(denom, inv), inv);
            inv = vmulq_f32(vrecpsq_f32(denom, inv), inv);
            const float32x4_t kp = vmulq_f32(pp, inv);
            const float32x4_t kv = vmulq_f32(vmulq_f32(pv, v_dt), inv);
#endif
            const float32x4_t omkp = vsubq_f32(v_one, kp);
            const float32x4_t omkv = vmlsq_f32(v_one, kv, v_dt);

            const float32x4_t rx = vsubq_f32(mx, px);
            const float32x4_t ry = vsubq_f32(my, py);
            const float32x4_t rz = vsubq_f32(mz, pz);

            px = ekf_clamp_state_neon(vmlaq_f32(px, kp, rx), v_slo, v_shi, v_zero);
            py = ekf_clamp_state_neon(vmlaq_f32(py, kp, ry), v_slo, v_shi, v_zero);
            pz = ekf_clamp_state_neon(vmlaq_f32(pz, kp, rz), v_slo, v_shi, v_zero);
            vx = ekf_clamp_state_neon(vmlaq_f32(vx, kv, rx), v_slo, v_shi, v_zero);
            vy = ekf_clamp_state_neon(vmlaq_f32(vy, kv, ry), v_slo, v_shi, v_zero);
            vz = ekf_clamp_state_neon(vmlaq_f32(vz, kv, rz), v_slo, v_shi, v_zero);

            pp = ekf_clamp_pos_neon(
                vmlaq_f32(vmulq_f32(vmulq_f32(omkp, omkp), pp), vmulq_f32(kp, kp), v_r),
                v_plo, v_phi);
            pv = ekf_clamp_pos_neon(
                vmlaq_f32(vmulq_f32(vmulq_f32(omkv, omkv), pv), vmulq_f32(kv, kv), v_r),
                v_plo, v_phi);
        }

        vst1q_f32(s->px + i, px);
        vst1q_f32(s->py + i, py);
        vst1q_f32(s->pz + i, pz);
        vst1q_f32(s->vx + i, vx);
        vst1q_f32(s->vy + i, vy);
        vst1q_f32(s->vz + i, vz);
        vst1q_f32(s->p_pos + i, pp);
        vst1q_f32(s->p_vel + i, pv);
    }

    if (i < end) {
        ekf6_range_scalar(s, i, end, ticks);
    }
}

#else
static void ekf6_range_simd(phase_ekf6_soa_t *s, size_t begin, size_t end, size_t ticks) {
    ekf6_range_scalar(s, begin, end, ticks);
}
#endif

typedef struct {
    phase_ekf6_soa_t *state;
    size_t ticks;
} ekf6_task_ctx_t;

static void ekf6_task_worker(void *ctx, size_t task_idx, size_t num_tasks) {
    const ekf6_task_ctx_t *p = (const ekf6_task_ctx_t *)ctx;
    const size_t n = p->state->count;
    const size_t base = n / num_tasks;
    const size_t rem = n % num_tasks;
    size_t begin = task_idx * base + (task_idx < rem ? task_idx : rem);
    size_t end = begin + base + (task_idx < rem ? 1 : 0);
    if (begin < end) {
        ekf6_range_simd(p->state, begin, end, p->ticks);
    }
}

void phase_ekf6_batch_simd(phase_ekf6_soa_t *state, size_t ticks, int num_threads) {
    if (!state || state->count == 0 || ticks == 0) {
        return;
    }
    ekf6_task_ctx_t ctx = {state, ticks};
    if (state->count < 2048 || num_threads == 1) {
        ekf6_range_simd(state, 0, state->count, ticks);
        return;
    }
    phase_parallel_for(num_threads, ekf6_task_worker, &ctx);
}

/* --------------------------------------------------------------------------
 * Kernel B: Bioinformatics DNA Base-Count + GC/CpG + 2-Bit Rolling 16-mer Hash
 * -------------------------------------------------------------------------- */
static inline uint32_t dna_encode_2bit(uint8_t b) {
    /* 'A'(0x41)->0, 'C'(0x43)->1, 'T'(0x54)->2, 'G'(0x47)->3 */
    return (uint32_t)((b >> 1) & 3u);
}

static inline uint64_t dna_hash_range_scalar(const uint8_t *seq, size_t begin, size_t end) {
    if (end <= 15 || begin >= end) {
        return 0;
    }
    size_t start_idx = (begin < 15) ? 15 : begin;
    uint32_t h = 0;
    for (size_t k = start_idx - 15; k < start_idx; ++k) {
        h = (h << 2) | dna_encode_2bit(seq[k]);
    }
    uint64_t xsum = 0;
    for (size_t i = start_idx; i < end; ++i) {
        h = (h << 2) | dna_encode_2bit(seq[i]);
        xsum ^= (uint64_t)h * PHASE_DNA_HASH_MULT;
    }
    return xsum;
}

typedef struct {
    PHASE_ALIGN64 phase_dna_stats_t stats;
} dna_slot_t;

static void dna_range_scalar(const uint8_t *seq, size_t begin, size_t end, phase_dna_stats_t *out) {
    uint64_t ca = 0, cc = 0, cg = 0, ct = 0, cpg = 0;
    uint8_t prev = (begin > 0) ? seq[begin - 1] : 0;

    for (size_t i = begin; i < end; ++i) {
        const uint8_t b = seq[i];
        if (b == 'A') {
            ca++;
        } else if (b == 'C') {
            cc++;
        } else if (b == 'G') {
            cg++;
            if (prev == 'C') {
                cpg++;
            }
        } else if (b == 'T') {
            ct++;
        }
        prev = b;
    }

    out->count_a = ca;
    out->count_c = cc;
    out->count_g = cg;
    out->count_t = ct;
    out->count_cpg = cpg;
    out->kmer_xor_hash = dna_hash_range_scalar(seq, begin, end);
    out->gc_fraction = 0.0;
}

void phase_dna_scan_scalar(const uint8_t *seq, size_t n, phase_dna_stats_t *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!seq || n == 0) {
        return;
    }
    dna_range_scalar(seq, 0, n, out);
    const uint64_t total = out->count_a + out->count_c + out->count_g + out->count_t;
    out->gc_fraction = (total > 0) ? (double)(out->count_c + out->count_g) / (double)total : 0.0;
}

#if defined(PHASE_BACKEND_AVX512) && defined(__AVX512BW__)
static void dna_range_simd(const uint8_t *seq, size_t begin, size_t end, phase_dna_stats_t *out) {
    uint64_t ca = 0, cc = 0, cg = 0, ct = 0, cpg = 0;
    const __m512i va = _mm512_set1_epi8('A');
    const __m512i vc = _mm512_set1_epi8('C');
    const __m512i vg = _mm512_set1_epi8('G');
    const __m512i vt = _mm512_set1_epi8('T');

    uint64_t prev_c = (begin > 0 && seq[begin - 1] == 'C') ? 1ULL : 0ULL;
    size_t i = begin;
    for (; i + 64 <= end; i += 64) {
        const __m512i v = _mm512_loadu_si512((const void *)(seq + i));
        const uint64_t ma = (uint64_t)_mm512_cmpeq_epi8_mask(v, va);
        const uint64_t mc = (uint64_t)_mm512_cmpeq_epi8_mask(v, vc);
        const uint64_t mg = (uint64_t)_mm512_cmpeq_epi8_mask(v, vg);
        const uint64_t mt = (uint64_t)_mm512_cmpeq_epi8_mask(v, vt);

        ca += (uint64_t)__builtin_popcountll(ma);
        cc += (uint64_t)__builtin_popcountll(mc);
        cg += (uint64_t)__builtin_popcountll(mg);
        ct += (uint64_t)__builtin_popcountll(mt);
        cpg += (uint64_t)__builtin_popcountll(((mc << 1) | prev_c) & mg);
        prev_c = (mc >> 63) & 1ULL;
    }

    if (i < end) {
        uint8_t prev = (i > 0) ? seq[i - 1] : 0;
        for (; i < end; ++i) {
            const uint8_t b = seq[i];
            if (b == 'A') {
                ca++;
            } else if (b == 'C') {
                cc++;
            } else if (b == 'G') {
                cg++;
                if (prev == 'C') {
                    cpg++;
                }
            } else if (b == 'T') {
                ct++;
            }
            prev = b;
        }
    }

    out->count_a = ca;
    out->count_c = cc;
    out->count_g = cg;
    out->count_t = ct;
    out->count_cpg = cpg;
    out->kmer_xor_hash = dna_hash_range_scalar(seq, begin, end);
    out->gc_fraction = 0.0;
}

#elif defined(PHASE_BACKEND_AVX2) || defined(PHASE_BACKEND_AVX512)
static void dna_range_simd(const uint8_t *seq, size_t begin, size_t end, phase_dna_stats_t *out) {
    uint64_t ca = 0, cc = 0, cg = 0, ct = 0, cpg = 0;
    const __m256i va = _mm256_set1_epi8('A');
    const __m256i vc = _mm256_set1_epi8('C');
    const __m256i vg = _mm256_set1_epi8('G');
    const __m256i vt = _mm256_set1_epi8('T');

    uint32_t prev_c = (begin > 0 && seq[begin - 1] == 'C') ? 1u : 0u;
    size_t i = begin;
    for (; i + 32 <= end; i += 32) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(seq + i));
        const uint32_t ma = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, va));
        const uint32_t mc = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vc));
        const uint32_t mg = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vg));
        const uint32_t mt = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vt));

        ca += (uint64_t)__builtin_popcount(ma);
        cc += (uint64_t)__builtin_popcount(mc);
        cg += (uint64_t)__builtin_popcount(mg);
        ct += (uint64_t)__builtin_popcount(mt);
        cpg += (uint64_t)__builtin_popcount(((mc << 1) | prev_c) & mg);
        prev_c = (mc >> 31) & 1u;
    }

    if (i < end) {
        uint8_t prev = (i > 0) ? seq[i - 1] : 0;
        for (; i < end; ++i) {
            const uint8_t b = seq[i];
            if (b == 'A') {
                ca++;
            } else if (b == 'C') {
                cc++;
            } else if (b == 'G') {
                cg++;
                if (prev == 'C') {
                    cpg++;
                }
            } else if (b == 'T') {
                ct++;
            }
            prev = b;
        }
    }

    out->count_a = ca;
    out->count_c = cc;
    out->count_g = cg;
    out->count_t = ct;
    out->count_cpg = cpg;
    out->kmer_xor_hash = dna_hash_range_scalar(seq, begin, end);
    out->gc_fraction = 0.0;
}

#elif defined(PHASE_BACKEND_NEON)
static inline uint64_t neon_sum_eq_u8(uint8x16_t eq_mask) {
    /* eq_mask lanes are 0xFF when equal, 0x00 otherwise; negate via vsubq from 0? Use vshrq_n_u8(..., 7). */
    const uint8x16_t bits = vshrq_n_u8(eq_mask, 7);
#if defined(__aarch64__)
    return (uint64_t)vaddvq_u8(bits);
#else
    const uint16x8_t s1 = vpaddlq_u8(bits);
    const uint32x4_t s2 = vpaddlq_u16(s1);
    const uint64x2_t s3 = vpaddlq_u32(s2);
    return (uint64_t)(vgetq_lane_u64(s3, 0) + vgetq_lane_u64(s3, 1));
#endif
}

static void dna_range_simd(const uint8_t *seq, size_t begin, size_t end, phase_dna_stats_t *out) {
    uint64_t ca = 0, cc = 0, cg = 0, ct = 0, cpg = 0;
    const uint8x16_t va = vdupq_n_u8('A');
    const uint8x16_t vc = vdupq_n_u8('C');
    const uint8x16_t vg = vdupq_n_u8('G');
    const uint8x16_t vt = vdupq_n_u8('T');

    uint8_t prev_c_val = (begin > 0 && seq[begin - 1] == 'C') ? 0xFFu : 0x00u;
    uint8x16_t prev_mc = vdupq_n_u8(prev_c_val);

    size_t i = begin;
    for (; i + 16 <= end; i += 16) {
        const uint8x16_t v = vld1q_u8(seq + i);
        const uint8x16_t ma = vceqq_u8(v, va);
        const uint8x16_t mc = vceqq_u8(v, vc);
        const uint8x16_t mg = vceqq_u8(v, vg);
        const uint8x16_t mt = vceqq_u8(v, vt);

        const uint8x16_t shifted_mc = vextq_u8(prev_mc, mc, 15);
        const uint8x16_t mcpg = vandq_u8(shifted_mc, mg);

        ca += neon_sum_eq_u8(ma);
        cc += neon_sum_eq_u8(mc);
        cg += neon_sum_eq_u8(mg);
        ct += neon_sum_eq_u8(mt);
        cpg += neon_sum_eq_u8(mcpg);
        prev_mc = mc;
    }

    if (i < end) {
        uint8_t prev = (i > 0) ? seq[i - 1] : 0;
        for (; i < end; ++i) {
            const uint8_t b = seq[i];
            if (b == 'A') {
                ca++;
            } else if (b == 'C') {
                cc++;
            } else if (b == 'G') {
                cg++;
                if (prev == 'C') {
                    cpg++;
                }
            } else if (b == 'T') {
                ct++;
            }
            prev = b;
        }
    }

    out->count_a = ca;
    out->count_c = cc;
    out->count_g = cg;
    out->count_t = ct;
    out->count_cpg = cpg;
    out->kmer_xor_hash = dna_hash_range_scalar(seq, begin, end);
    out->gc_fraction = 0.0;
}

#else
static void dna_range_simd(const uint8_t *seq, size_t begin, size_t end, phase_dna_stats_t *out) {
    dna_range_scalar(seq, begin, end, out);
}
#endif

typedef struct {
    const uint8_t *seq;
    size_t n;
    dna_slot_t slots[PHASE_MAX_THREADS];
} dna_task_ctx_t;

static void dna_task_worker(void *ctx, size_t task_idx, size_t num_tasks) {
    dna_task_ctx_t *p = (dna_task_ctx_t *)ctx;
    const size_t base = p->n / num_tasks;
    const size_t rem = p->n % num_tasks;
    size_t begin = task_idx * base + (task_idx < rem ? task_idx : rem);
    size_t end = begin + base + (task_idx < rem ? 1 : 0);
    if (begin < end) {
        dna_range_simd(p->seq, begin, end, &p->slots[task_idx].stats);
    } else {
        memset(&p->slots[task_idx].stats, 0, sizeof(p->slots[task_idx].stats));
    }
}

void phase_dna_scan_simd(const uint8_t *seq, size_t n, phase_dna_stats_t *out, int num_threads) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!seq || n == 0) {
        return;
    }

    if (n < 4096 || num_threads == 1) {
        dna_range_simd(seq, 0, n, out);
        const uint64_t total = out->count_a + out->count_c + out->count_g + out->count_t;
        out->gc_fraction = (total > 0) ? (double)(out->count_c + out->count_g) / (double)total : 0.0;
        return;
    }

    int nt = (num_threads > 0) ? num_threads : phase_bio_ctrl_default_threads();
    if (nt > PHASE_MAX_THREADS) {
        nt = PHASE_MAX_THREADS;
    }

    dna_task_ctx_t ctx;
    ctx.seq = seq;
    ctx.n = n;
    memset(ctx.slots, 0, (size_t)nt * sizeof(ctx.slots[0]));

    phase_parallel_for(nt, dna_task_worker, &ctx);

    for (int t = 0; t < nt; ++t) {
        out->count_a += ctx.slots[t].stats.count_a;
        out->count_c += ctx.slots[t].stats.count_c;
        out->count_g += ctx.slots[t].stats.count_g;
        out->count_t += ctx.slots[t].stats.count_t;
        out->count_cpg += ctx.slots[t].stats.count_cpg;
        out->kmer_xor_hash ^= ctx.slots[t].stats.kmer_xor_hash;
    }
    const uint64_t total = out->count_a + out->count_c + out->count_g + out->count_t;
    out->gc_fraction = (total > 0) ? (double)(out->count_c + out->count_g) / (double)total : 0.0;
}

/* --------------------------------------------------------------------------
 * Kernel C: Quantum Controlled-Phase (CP) 2-Qubit Statevector Butterfly
 * -------------------------------------------------------------------------- */
static void cphase_range_scalar(double *re,
                                double *im,
                                size_t begin,
                                size_t end,
                                size_t mask_both,
                                double cos_t,
                                double sin_t) {
    for (size_t idx = begin; idx < end; ++idx) {
        if ((idx & mask_both) == mask_both) {
            const double r = re[idx];
            const double v = im[idx];
            re[idx] = r * cos_t - v * sin_t;
            im[idx] = r * sin_t + v * cos_t;
        }
    }
}

void phase_quantum_cphase_scalar(phase_quantum_state_t *state,
                                 const phase_cphase_gate_t *gates,
                                 size_t num_gates) {
    if (!state || !state->re || !state->im || !gates || num_gates == 0) {
        return;
    }
    const size_t dim = (size_t)1ULL << state->num_qubits;
    for (size_t g = 0; g < num_gates; ++g) {
        const size_t mask_both = ((size_t)1ULL << gates[g].control_q) | ((size_t)1ULL << gates[g].target_q);
        const double cos_t = cos(gates[g].theta);
        const double sin_t = sin(gates[g].theta);
        cphase_range_scalar(state->re, state->im, 0, dim, mask_both, cos_t, sin_t);
    }
}

#if defined(PHASE_BACKEND_AVX512)
static void cphase_range_simd(double *re,
                              double *im,
                              size_t begin,
                              size_t end,
                              size_t control_q,
                              size_t target_q,
                              double cos_t,
                              double sin_t) {
    const size_t mask_both = ((size_t)1ULL << control_q) | ((size_t)1ULL << target_q);
    const __m512d v_cos = _mm512_set1_pd(cos_t);
    const __m512d v_sin = _mm512_set1_pd(sin_t);

    size_t i = begin;
    if (control_q >= 3 && target_q >= 3) {
        /* Align to 8-element boundary first. */
        size_t aligned_start = (i + 7u) & ~(size_t)7u;
        if (aligned_start > end) {
            aligned_start = end;
        }
        if (i < aligned_start) {
            cphase_range_scalar(re, im, i, aligned_start, mask_both, cos_t, sin_t);
            i = aligned_start;
        }
        for (; i + 8 <= end; i += 8) {
            if ((i & mask_both) == mask_both) {
                const __m512d r = _mm512_loadu_pd(re + i);
                const __m512d v = _mm512_loadu_pd(im + i);
                const __m512d nr = _mm512_fmsub_pd(r, v_cos, _mm512_mul_pd(v, v_sin));
                const __m512d ni = _mm512_fmadd_pd(r, v_sin, _mm512_mul_pd(v, v_cos));
                _mm512_storeu_pd(re + i, nr);
                _mm512_storeu_pd(im + i, ni);
            }
        }
    } else {
        size_t aligned_start = (i + 7u) & ~(size_t)7u;
        if (aligned_start > end) {
            aligned_start = end;
        }
        if (i < aligned_start) {
            cphase_range_scalar(re, im, i, aligned_start, mask_both, cos_t, sin_t);
            i = aligned_start;
        }
        const size_t low_mask = mask_both & 7u;
        const size_t high_mask = mask_both & ~(size_t)7u;
        unsigned m = 0;
        for (size_t lane = 0; lane < 8; ++lane) {
            if ((lane & low_mask) == low_mask) {
                m |= (1u << lane);
            }
        }
        const __mmask8 km = (__mmask8)m;
        for (; i + 8 <= end; i += 8) {
            if ((i & high_mask) == high_mask) {
                const __m512d r = _mm512_loadu_pd(re + i);
                const __m512d v = _mm512_loadu_pd(im + i);
                const __m512d nr = _mm512_fmsub_pd(r, v_cos, _mm512_mul_pd(v, v_sin));
                const __m512d ni = _mm512_fmadd_pd(r, v_sin, _mm512_mul_pd(v, v_cos));
                _mm512_storeu_pd(re + i, _mm512_mask_blend_pd(km, r, nr));
                _mm512_storeu_pd(im + i, _mm512_mask_blend_pd(km, v, ni));
            }
        }
    }

    if (i < end) {
        cphase_range_scalar(re, im, i, end, mask_both, cos_t, sin_t);
    }
}

#elif defined(PHASE_BACKEND_AVX2)
static void cphase_range_simd(double *re,
                              double *im,
                              size_t begin,
                              size_t end,
                              size_t control_q,
                              size_t target_q,
                              double cos_t,
                              double sin_t) {
    const size_t mask_both = ((size_t)1ULL << control_q) | ((size_t)1ULL << target_q);
    const __m256d v_cos = _mm256_set1_pd(cos_t);
    const __m256d v_sin = _mm256_set1_pd(sin_t);

    size_t i = begin;
    size_t aligned_start = (i + 3u) & ~(size_t)3u;
    if (aligned_start > end) {
        aligned_start = end;
    }
    if (i < aligned_start) {
        cphase_range_scalar(re, im, i, aligned_start, mask_both, cos_t, sin_t);
        i = aligned_start;
    }

    if (control_q >= 2 && target_q >= 2) {
        for (; i + 4 <= end; i += 4) {
            if ((i & mask_both) == mask_both) {
                const __m256d r = _mm256_loadu_pd(re + i);
                const __m256d v = _mm256_loadu_pd(im + i);
                const __m256d nr = _mm256_fmsub_pd(r, v_cos, _mm256_mul_pd(v, v_sin));
                const __m256d ni = _mm256_fmadd_pd(r, v_sin, _mm256_mul_pd(v, v_cos));
                _mm256_storeu_pd(re + i, nr);
                _mm256_storeu_pd(im + i, ni);
            }
        }
    } else {
        const size_t low_mask = mask_both & 3u;
        const size_t high_mask = mask_both & ~(size_t)3u;
        const __m256d blend_mask = _mm256_castsi256_pd(_mm256_set_epi64x(
            ((3u & low_mask) == low_mask) ? -1LL : 0LL,
            ((2u & low_mask) == low_mask) ? -1LL : 0LL,
            ((1u & low_mask) == low_mask) ? -1LL : 0LL,
            ((0u & low_mask) == low_mask) ? -1LL : 0LL));
        for (; i + 4 <= end; i += 4) {
            if ((i & high_mask) == high_mask) {
                const __m256d r = _mm256_loadu_pd(re + i);
                const __m256d v = _mm256_loadu_pd(im + i);
                const __m256d nr = _mm256_fmsub_pd(r, v_cos, _mm256_mul_pd(v, v_sin));
                const __m256d ni = _mm256_fmadd_pd(r, v_sin, _mm256_mul_pd(v, v_cos));
                _mm256_storeu_pd(re + i, _mm256_blendv_pd(r, nr, blend_mask));
                _mm256_storeu_pd(im + i, _mm256_blendv_pd(v, ni, blend_mask));
            }
        }
    }

    if (i < end) {
        cphase_range_scalar(re, im, i, end, mask_both, cos_t, sin_t);
    }
}

#elif defined(PHASE_BACKEND_NEON) && defined(__aarch64__)
static void cphase_range_simd(double *re,
                              double *im,
                              size_t begin,
                              size_t end,
                              size_t control_q,
                              size_t target_q,
                              double cos_t,
                              double sin_t) {
    const size_t mask_both = ((size_t)1ULL << control_q) | ((size_t)1ULL << target_q);
    const float64x2_t v_cos = vdupq_n_f64(cos_t);
    const float64x2_t v_sin = vdupq_n_f64(sin_t);

    size_t i = begin;
    size_t aligned_start = (i + 1u) & ~(size_t)1u;
    if (aligned_start > end) {
        aligned_start = end;
    }
    if (i < aligned_start) {
        cphase_range_scalar(re, im, i, aligned_start, mask_both, cos_t, sin_t);
        i = aligned_start;
    }

    if (control_q >= 1 && target_q >= 1) {
        for (; i + 2 <= end; i += 2) {
            if ((i & mask_both) == mask_both) {
                const float64x2_t r = vld1q_f64(re + i);
                const float64x2_t v = vld1q_f64(im + i);
                const float64x2_t nr = vfmsq_f64(vmulq_f64(r, v_cos), v, v_sin);
                const float64x2_t ni = vfmaq_f64(vmulq_f64(v, v_cos), r, v_sin);
                vst1q_f64(re + i, nr);
                vst1q_f64(im + i, ni);
            }
        }
    } else {
        const size_t low_mask = mask_both & 1u;
        const size_t high_mask = mask_both & ~(size_t)1u;
        const uint64_t m0 = ((0u & low_mask) == low_mask) ? ~0ULL : 0ULL;
        const uint64_t m1 = ((1u & low_mask) == low_mask) ? ~0ULL : 0ULL;
        uint64x2_t bm = vdupq_n_u64(0);
        bm = vsetq_lane_u64(m0, bm, 0);
        bm = vsetq_lane_u64(m1, bm, 1);
        for (; i + 2 <= end; i += 2) {
            if ((i & high_mask) == high_mask) {
                const float64x2_t r = vld1q_f64(re + i);
                const float64x2_t v = vld1q_f64(im + i);
                const float64x2_t nr = vfmsq_f64(vmulq_f64(r, v_cos), v, v_sin);
                const float64x2_t ni = vfmaq_f64(vmulq_f64(v, v_cos), r, v_sin);
                vst1q_f64(re + i, vbslq_f64(bm, nr, r));
                vst1q_f64(im + i, vbslq_f64(bm, ni, v));
            }
        }
    }

    if (i < end) {
        cphase_range_scalar(re, im, i, end, mask_both, cos_t, sin_t);
    }
}

#else
static void cphase_range_simd(double *re,
                              double *im,
                              size_t begin,
                              size_t end,
                              size_t control_q,
                              size_t target_q,
                              double cos_t,
                              double sin_t) {
    const size_t mask_both = ((size_t)1ULL << control_q) | ((size_t)1ULL << target_q);
    cphase_range_scalar(re, im, begin, end, mask_both, cos_t, sin_t);
}
#endif

typedef struct {
    double *re;
    double *im;
    size_t dim;
    const phase_cphase_gate_t *gates;
    size_t num_gates;
} cphase_task_ctx_t;

static void cphase_task_worker(void *ctx, size_t task_idx, size_t num_tasks) {
    const cphase_task_ctx_t *p = (const cphase_task_ctx_t *)ctx;
    const size_t base = p->dim / num_tasks;
    const size_t rem = p->dim % num_tasks;
    size_t begin = task_idx * base + (task_idx < rem ? task_idx : rem);
    size_t end = begin + base + (task_idx < rem ? 1 : 0);
    if (begin >= end) {
        return;
    }
    /* Apply all gate layers to this disjoint slice (zero inter-layer barriers). */
    for (size_t g = 0; g < p->num_gates; ++g) {
        const double cos_t = cos(p->gates[g].theta);
        const double sin_t = sin(p->gates[g].theta);
        cphase_range_simd(p->re,
                          p->im,
                          begin,
                          end,
                          p->gates[g].control_q,
                          p->gates[g].target_q,
                          cos_t,
                          sin_t);
    }
}

void phase_quantum_cphase_simd(phase_quantum_state_t *state,
                               const phase_cphase_gate_t *gates,
                               size_t num_gates,
                               int num_threads) {
    if (!state || !state->re || !state->im || !gates || num_gates == 0) {
        return;
    }
    const size_t dim = (size_t)1ULL << state->num_qubits;
    if (dim < 4096 || num_threads == 1) {
        for (size_t g = 0; g < num_gates; ++g) {
            const double cos_t = cos(gates[g].theta);
            const double sin_t = sin(gates[g].theta);
            cphase_range_simd(state->re,
                              state->im,
                              0,
                              dim,
                              gates[g].control_q,
                              gates[g].target_q,
                              cos_t,
                              sin_t);
        }
        return;
    }
    cphase_task_ctx_t ctx = {state->re, state->im, dim, gates, num_gates};
    phase_parallel_for(num_threads, cphase_task_worker, &ctx);
}
