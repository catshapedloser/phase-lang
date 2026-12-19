#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#pragma STDC FP_CONTRACT OFF

#include "phase_sci_dsp_simd.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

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

#define PHASE_SCI_MAX_THREADS       64u
#define PHASE_SCI_FIR_MT_MIN_CH     4u
#define PHASE_SCI_LIDAR_MT_MIN_PTS  16384u
#define PHASE_SCI_NBODY_MT_MIN_BOD  256u

#if defined(__clang__)
#define PHASE_SCI_NO_VECTORIZE \
    _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
#define PHASE_SCI_NO_VECTORIZE
#endif

const char *phase_sci_isa_name(void) {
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

uint32_t phase_sci_default_threads(void) {
#if defined(__APPLE__)
    int ncpu = 1;
    size_t len = sizeof(ncpu);
    if (sysctlbyname("hw.logicalcpu", &ncpu, &len, NULL, 0) != 0 || ncpu < 1) {
        ncpu = 1;
    }
    if ((uint32_t)ncpu > PHASE_SCI_MAX_THREADS) {
        return PHASE_SCI_MAX_THREADS;
    }
    return (uint32_t)ncpu;
#else
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) {
        return 1u;
    }
    if ((uint32_t)ncpu > PHASE_SCI_MAX_THREADS) {
        return PHASE_SCI_MAX_THREADS;
    }
    return (uint32_t)ncpu;
#endif
}

static inline uint32_t resolve_threads(uint32_t num_threads) {
    if (num_threads == 0u) {
        return phase_sci_default_threads();
    }
    if (num_threads > PHASE_SCI_MAX_THREADS) {
        return PHASE_SCI_MAX_THREADS;
    }
    return num_threads;
}

/* ============================================================================
 * Multi-Threaded Dispatch: Static Zero-Alloc Pthread Pool (Linux/POSIX)
 *                          & GCD dispatch_apply_f (macOS)
 * ============================================================================ */

typedef void (*phase_sci_chunk_fn)(void *ctx, uint32_t chunk_idx, uint32_t num_chunks);

#if defined(__APPLE__)

typedef struct phase_sci_gcd_ctx {
    phase_sci_chunk_fn fn;
    void *user_ctx;
    uint32_t num_chunks;
} phase_sci_gcd_ctx_t;

static void phase_sci_gcd_trampoline(void *ctx, size_t idx) {
    const phase_sci_gcd_ctx_t *g = (const phase_sci_gcd_ctx_t *)ctx;
    g->fn(g->user_ctx, (uint32_t)idx, g->num_chunks);
}

static void phase_sci_parallel_for(
    uint32_t num_chunks,
    phase_sci_chunk_fn fn,
    void *user_ctx
) {
    if (num_chunks <= 1u) {
        fn(user_ctx, 0u, 1u);
        return;
    }
    phase_sci_gcd_ctx_t g;
    g.fn = fn;
    g.user_ctx = user_ctx;
    g.num_chunks = num_chunks;
    dispatch_apply_f(
        (size_t)num_chunks,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &g,
        phase_sci_gcd_trampoline
    );
}

#else /* POSIX static zero-alloc pthread pool */

typedef struct phase_sci_pool {
    pthread_t workers[PHASE_SCI_MAX_THREADS - 1u];
    uint32_t started_workers;
    uint32_t active_chunks;
    uint32_t generation;
    uint32_t pending;
    int shutdown;
    phase_sci_chunk_fn fn;
    void *user_ctx;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
} phase_sci_pool_t;

static phase_sci_pool_t g_pool = {
    .started_workers = 0u,
    .active_chunks = 0u,
    .generation = 0u,
    .pending = 0u,
    .shutdown = 0,
    .fn = NULL,
    .user_ctx = NULL,
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER
};

typedef struct phase_sci_worker_arg {
    uint32_t worker_idx;
} phase_sci_worker_arg_t;

static phase_sci_worker_arg_t g_worker_args[PHASE_SCI_MAX_THREADS - 1u];

static void *phase_sci_worker_main(void *arg) {
    const uint32_t worker_idx = ((const phase_sci_worker_arg_t *)arg)->worker_idx;
    const uint32_t chunk_idx = worker_idx + 1u;
    uint32_t seen_gen = 0u;

    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.shutdown && g_pool.generation == seen_gen) {
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
        }
        if (g_pool.shutdown) {
            pthread_mutex_unlock(&g_pool.mu);
            break;
        }
        seen_gen = g_pool.generation;
        const uint32_t num_chunks = g_pool.active_chunks;
        const phase_sci_chunk_fn fn = g_pool.fn;
        void *const user_ctx = g_pool.user_ctx;
        pthread_mutex_unlock(&g_pool.mu);

        if (chunk_idx < num_chunks && fn != NULL) {
            fn(user_ctx, chunk_idx, num_chunks);
            pthread_mutex_lock(&g_pool.mu);
            g_pool.pending--;
            if (g_pool.pending == 0u) {
                pthread_cond_signal(&g_pool.cv_done);
            }
            pthread_mutex_unlock(&g_pool.mu);
        }
    }
    return NULL;
}

static void phase_sci_pool_ensure(uint32_t needed_workers) {
    if (needed_workers > PHASE_SCI_MAX_THREADS - 1u) {
        needed_workers = PHASE_SCI_MAX_THREADS - 1u;
    }
    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.started_workers < needed_workers) {
        const uint32_t idx = g_pool.started_workers;
        g_worker_args[idx].worker_idx = idx;
        if (pthread_create(&g_pool.workers[idx], NULL, phase_sci_worker_main, &g_worker_args[idx]) == 0) {
            g_pool.started_workers++;
        } else {
            break;
        }
    }
    pthread_mutex_unlock(&g_pool.mu);
}

static void phase_sci_parallel_for(
    uint32_t num_chunks,
    phase_sci_chunk_fn fn,
    void *user_ctx
) {
    if (num_chunks <= 1u) {
        fn(user_ctx, 0u, 1u);
        return;
    }
    if (num_chunks > PHASE_SCI_MAX_THREADS) {
        num_chunks = PHASE_SCI_MAX_THREADS;
    }

    const uint32_t needed_workers = num_chunks - 1u;
    phase_sci_pool_ensure(needed_workers);

    pthread_mutex_lock(&g_pool.mu);
    const uint32_t actual_workers = (g_pool.started_workers < needed_workers)
                                        ? g_pool.started_workers
                                        : needed_workers;
    const uint32_t actual_chunks = actual_workers + 1u;
    if (actual_chunks <= 1u) {
        pthread_mutex_unlock(&g_pool.mu);
        fn(user_ctx, 0u, 1u);
        return;
    }

    g_pool.fn = fn;
    g_pool.user_ctx = user_ctx;
    g_pool.active_chunks = actual_chunks;
    g_pool.pending = actual_workers;
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    fn(user_ctx, 0u, actual_chunks);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.pending != 0u) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
}

#endif /* __APPLE__ */

/* ============================================================================
 * Kernel A: Multi-channel 64-tap FIR Filter (Medical EEG/ECG)
 * ============================================================================ */

static void fir_channel_scalar_tail(
    const float * restrict sig,
    const float * restrict coeffs,
    float * restrict dst,
    uint32_t s_start,
    uint32_t s_end
) {
    for (uint32_t s = s_start; s < s_end; ++s) {
        float acc = 0.0f;
        const uint32_t max_k = (s < (PHASE_SCI_FIR_TAPS - 1u)) ? (s + 1u) : PHASE_SCI_FIR_TAPS;
        for (uint32_t k = 0u; k < max_k; ++k) {
            acc = acc + coeffs[k] * sig[s - k];
        }
        dst[s] = acc;
    }
}

static void fir_channel_simd(
    const float * restrict sig,
    const float * restrict coeffs,
    float * restrict dst,
    uint32_t n_samples
) {
    const uint32_t prologue_end = (n_samples < (PHASE_SCI_FIR_TAPS - 1u))
                                      ? n_samples
                                      : (PHASE_SCI_FIR_TAPS - 1u);
    fir_channel_scalar_tail(sig, coeffs, dst, 0u, prologue_end);

    uint32_t s = prologue_end;

#if defined(__AVX512F__)
    for (; s + 16u <= n_samples; s += 16u) {
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t k = 0u; k < PHASE_SCI_FIR_TAPS; ++k) {
            const __m512 c = _mm512_set1_ps(coeffs[k]);
            const __m512 x = _mm512_loadu_ps(sig + (s - k));
            acc = _mm512_add_ps(acc, _mm512_mul_ps(c, x));
        }
        _mm512_storeu_ps(dst + s, acc);
    }
#elif defined(__AVX2__)
    for (; s + 8u <= n_samples; s += 8u) {
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t k = 0u; k < PHASE_SCI_FIR_TAPS; ++k) {
            const __m256 c = _mm256_set1_ps(coeffs[k]);
            const __m256 x = _mm256_loadu_ps(sig + (s - k));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(c, x));
        }
        _mm256_storeu_ps(dst + s, acc);
    }
#elif defined(__ARM_NEON)
    for (; s + 4u <= n_samples; s += 4u) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (uint32_t k = 0u; k < PHASE_SCI_FIR_TAPS; ++k) {
            const float32x4_t c = vdupq_n_f32(coeffs[k]);
            const float32x4_t x = vld1q_f32(sig + (s - k));
            acc = vaddq_f32(acc, vmulq_f32(c, x));
        }
        vst1q_f32(dst + s, acc);
    }
#endif

    fir_channel_scalar_tail(sig, coeffs, dst, s, n_samples);
}

typedef struct fir_job {
    const float *signals;
    const float *coeffs;
    float *out;
    uint32_t n_channels;
    uint32_t n_samples;
    uint32_t stride;
} fir_job_t;

static void fir_chunk_fn(void *ctx, uint32_t chunk_idx, uint32_t num_chunks) {
    const fir_job_t *job = (const fir_job_t *)ctx;
    const uint32_t ch_per_chunk = (job->n_channels + num_chunks - 1u) / num_chunks;
    const uint32_t c_begin = chunk_idx * ch_per_chunk;
    uint32_t c_end = c_begin + ch_per_chunk;
    if (c_end > job->n_channels) {
        c_end = job->n_channels;
    }
    for (uint32_t c = c_begin; c < c_end; ++c) {
        const size_t offset = (size_t)c * (size_t)job->stride;
        fir_channel_simd(job->signals + offset, job->coeffs, job->out + offset, job->n_samples);
    }
}

void phase_sci_fir_batch(
    const float * restrict signals,
    const float * restrict coeffs,
    float * restrict out,
    uint32_t n_channels,
    uint32_t n_samples,
    uint32_t stride,
    uint32_t num_threads
) {
    if (n_channels == 0u || n_samples == 0u || signals == NULL || coeffs == NULL || out == NULL) {
        return;
    }
    uint32_t threads = resolve_threads(num_threads);
    if (n_channels < PHASE_SCI_FIR_MT_MIN_CH) {
        threads = 1u;
    }
    if (threads > n_channels) {
        threads = n_channels;
    }

    fir_job_t job;
    job.signals = signals;
    job.coeffs = coeffs;
    job.out = out;
    job.n_channels = n_channels;
    job.n_samples = n_samples;
    job.stride = stride;

    phase_sci_parallel_for(threads, fir_chunk_fn, &job);
}

void phase_sci_fir_batch_ref(
    const float * restrict signals,
    const float * restrict coeffs,
    float * restrict out,
    uint32_t n_channels,
    uint32_t n_samples,
    uint32_t stride
) {
    if (n_channels == 0u || n_samples == 0u || signals == NULL || coeffs == NULL || out == NULL) {
        return;
    }
    for (uint32_t c = 0u; c < n_channels; ++c) {
        const float *sig = signals + (size_t)c * (size_t)stride;
        float *dst = out + (size_t)c * (size_t)stride;
        PHASE_SCI_NO_VECTORIZE
        for (uint32_t s = 0u; s < n_samples; ++s) {
            float acc = 0.0f;
            const uint32_t max_k = (s < (PHASE_SCI_FIR_TAPS - 1u)) ? (s + 1u) : PHASE_SCI_FIR_TAPS;
            PHASE_SCI_NO_VECTORIZE
            for (uint32_t k = 0u; k < max_k; ++k) {
                acc = acc + coeffs[k] * sig[s - k];
            }
            dst[s] = acc;
        }
    }
}

/* ============================================================================
 * Kernel B: Robotics 3D LiDAR SE(3) Rigid Transform + Squared-Range Filter
 * ============================================================================ */

static uint32_t lidar_range_simd(
    const float * restrict px,
    const float * restrict py,
    const float * restrict pz,
    float * restrict ox,
    float * restrict oy,
    float * restrict oz,
    uint8_t * restrict valid_mask,
    uint32_t begin,
    uint32_t end,
    const float R[9],
    const float t[3],
    float min_range_sq,
    float max_range_sq
) {
    uint32_t valid_count = 0u;
    uint32_t i = begin;

#if defined(__AVX512F__)
    const __m512 r00 = _mm512_set1_ps(R[0]);
    const __m512 r01 = _mm512_set1_ps(R[1]);
    const __m512 r02 = _mm512_set1_ps(R[2]);
    const __m512 r10 = _mm512_set1_ps(R[3]);
    const __m512 r11 = _mm512_set1_ps(R[4]);
    const __m512 r12 = _mm512_set1_ps(R[5]);
    const __m512 r20 = _mm512_set1_ps(R[6]);
    const __m512 r21 = _mm512_set1_ps(R[7]);
    const __m512 r22 = _mm512_set1_ps(R[8]);
    const __m512 tx  = _mm512_set1_ps(t[0]);
    const __m512 ty  = _mm512_set1_ps(t[1]);
    const __m512 tz  = _mm512_set1_ps(t[2]);
    const __m512 vmin = _mm512_set1_ps(min_range_sq);
    const __m512 vmax = _mm512_set1_ps(max_range_sq);

    for (; i + 16u <= end; i += 16u) {
        const __m512 vx = _mm512_loadu_ps(px + i);
        const __m512 vy = _mm512_loadu_ps(py + i);
        const __m512 vz = _mm512_loadu_ps(pz + i);

        const __m512 rx = _mm512_add_ps(
            _mm512_add_ps(
                _mm512_add_ps(_mm512_mul_ps(r00, vx), _mm512_mul_ps(r01, vy)),
                _mm512_mul_ps(r02, vz)
            ),
            tx
        );
        const __m512 ry = _mm512_add_ps(
            _mm512_add_ps(
                _mm512_add_ps(_mm512_mul_ps(r10, vx), _mm512_mul_ps(r11, vy)),
                _mm512_mul_ps(r12, vz)
            ),
            ty
        );
        const __m512 rz = _mm512_add_ps(
            _mm512_add_ps(
                _mm512_add_ps(_mm512_mul_ps(r20, vx), _mm512_mul_ps(r21, vy)),
                _mm512_mul_ps(r22, vz)
            ),
            tz
        );

        _mm512_storeu_ps(ox + i, rx);
        _mm512_storeu_ps(oy + i, ry);
        _mm512_storeu_ps(oz + i, rz);

        const __m512 d2 = _mm512_add_ps(
            _mm512_add_ps(_mm512_mul_ps(rx, rx), _mm512_mul_ps(ry, ry)),
            _mm512_mul_ps(rz, rz)
        );
        const __mmask16 m_ge = _mm512_cmp_ps_mask(d2, vmin, _CMP_GE_OQ);
        const __mmask16 m_le = _mm512_cmp_ps_mask(d2, vmax, _CMP_LE_OQ);
        const __mmask16 m = (uint16_t)(m_ge & m_le);
        valid_count += (uint32_t)__builtin_popcount((unsigned int)m);

        uint32_t bits = (uint32_t)m;
        for (uint32_t k = 0u; k < 16u; ++k) {
            valid_mask[i + k] = (uint8_t)((bits >> k) & 1u);
        }
    }
#elif defined(__AVX2__)
    const __m256 r00 = _mm256_set1_ps(R[0]);
    const __m256 r01 = _mm256_set1_ps(R[1]);
    const __m256 r02 = _mm256_set1_ps(R[2]);
    const __m256 r10 = _mm256_set1_ps(R[3]);
    const __m256 r11 = _mm256_set1_ps(R[4]);
    const __m256 r12 = _mm256_set1_ps(R[5]);
    const __m256 r20 = _mm256_set1_ps(R[6]);
    const __m256 r21 = _mm256_set1_ps(R[7]);
    const __m256 r22 = _mm256_set1_ps(R[8]);
    const __m256 tx  = _mm256_set1_ps(t[0]);
    const __m256 ty  = _mm256_set1_ps(t[1]);
    const __m256 tz  = _mm256_set1_ps(t[2]);
    const __m256 vmin = _mm256_set1_ps(min_range_sq);
    const __m256 vmax = _mm256_set1_ps(max_range_sq);

    for (; i + 8u <= end; i += 8u) {
        const __m256 vx = _mm256_loadu_ps(px + i);
        const __m256 vy = _mm256_loadu_ps(py + i);
        const __m256 vz = _mm256_loadu_ps(pz + i);

        const __m256 rx = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(r00, vx), _mm256_mul_ps(r01, vy)),
                _mm256_mul_ps(r02, vz)
            ),
            tx
        );
        const __m256 ry = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(r10, vx), _mm256_mul_ps(r11, vy)),
                _mm256_mul_ps(r12, vz)
            ),
            ty
        );
        const __m256 rz = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(r20, vx), _mm256_mul_ps(r21, vy)),
                _mm256_mul_ps(r22, vz)
            ),
            tz
        );

        _mm256_storeu_ps(ox + i, rx);
        _mm256_storeu_ps(oy + i, ry);
        _mm256_storeu_ps(oz + i, rz);

        const __m256 d2 = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(rx, rx), _mm256_mul_ps(ry, ry)),
            _mm256_mul_ps(rz, rz)
        );
        const __m256 m_ge = _mm256_cmp_ps(d2, vmin, _CMP_GE_OQ);
        const __m256 m_le = _mm256_cmp_ps(d2, vmax, _CMP_LE_OQ);
        const __m256 m = _mm256_and_ps(m_ge, m_le);
        const uint32_t bits = (uint32_t)_mm256_movemask_ps(m);
        valid_count += (uint32_t)__builtin_popcount(bits);

        for (uint32_t k = 0u; k < 8u; ++k) {
            valid_mask[i + k] = (uint8_t)((bits >> k) & 1u);
        }
    }
#elif defined(__ARM_NEON)
    const float32x4_t r00 = vdupq_n_f32(R[0]);
    const float32x4_t r01 = vdupq_n_f32(R[1]);
    const float32x4_t r02 = vdupq_n_f32(R[2]);
    const float32x4_t r10 = vdupq_n_f32(R[3]);
    const float32x4_t r11 = vdupq_n_f32(R[4]);
    const float32x4_t r12 = vdupq_n_f32(R[5]);
    const float32x4_t r20 = vdupq_n_f32(R[6]);
    const float32x4_t r21 = vdupq_n_f32(R[7]);
    const float32x4_t r22 = vdupq_n_f32(R[8]);
    const float32x4_t tx  = vdupq_n_f32(t[0]);
    const float32x4_t ty  = vdupq_n_f32(t[1]);
    const float32x4_t tz  = vdupq_n_f32(t[2]);
    const float32x4_t vmin = vdupq_n_f32(min_range_sq);
    const float32x4_t vmax = vdupq_n_f32(max_range_sq);

    for (; i + 4u <= end; i += 4u) {
        const float32x4_t vx = vld1q_f32(px + i);
        const float32x4_t vy = vld1q_f32(py + i);
        const float32x4_t vz = vld1q_f32(pz + i);

        const float32x4_t rx = vaddq_f32(
            vaddq_f32(
                vaddq_f32(vmulq_f32(r00, vx), vmulq_f32(r01, vy)),
                vmulq_f32(r02, vz)
            ),
            tx
        );
        const float32x4_t ry = vaddq_f32(
            vaddq_f32(
                vaddq_f32(vmulq_f32(r10, vx), vmulq_f32(r11, vy)),
                vmulq_f32(r12, vz)
            ),
            ty
        );
        const float32x4_t rz = vaddq_f32(
            vaddq_f32(
                vaddq_f32(vmulq_f32(r20, vx), vmulq_f32(r21, vy)),
                vmulq_f32(r22, vz)
            ),
            tz
        );

        vst1q_f32(ox + i, rx);
        vst1q_f32(oy + i, ry);
        vst1q_f32(oz + i, rz);

        const float32x4_t d2 = vaddq_f32(
            vaddq_f32(vmulq_f32(rx, rx), vmulq_f32(ry, ry)),
            vmulq_f32(rz, rz)
        );
        const uint32x4_t m = vandq_u32(vcgeq_f32(d2, vmin), vcleq_f32(d2, vmax));
        const uint8_t b0 = (uint8_t)(vgetq_lane_u32(m, 0) & 1u);
        const uint8_t b1 = (uint8_t)(vgetq_lane_u32(m, 1) & 1u);
        const uint8_t b2 = (uint8_t)(vgetq_lane_u32(m, 2) & 1u);
        const uint8_t b3 = (uint8_t)(vgetq_lane_u32(m, 3) & 1u);
        valid_mask[i + 0u] = b0;
        valid_mask[i + 1u] = b1;
        valid_mask[i + 2u] = b2;
        valid_mask[i + 3u] = b3;
        valid_count += (uint32_t)(b0 + b1 + b2 + b3);
    }
#endif

    for (; i < end; ++i) {
        const float vx = px[i];
        const float vy = py[i];
        const float vz = pz[i];
        const float rx = ((R[0] * vx + R[1] * vy) + R[2] * vz) + t[0];
        const float ry = ((R[3] * vx + R[4] * vy) + R[5] * vz) + t[1];
        const float rz = ((R[6] * vx + R[7] * vy) + R[8] * vz) + t[2];
        ox[i] = rx;
        oy[i] = ry;
        oz[i] = rz;
        const float d2 = (rx * rx + ry * ry) + rz * rz;
        const uint8_t ok = (uint8_t)(d2 >= min_range_sq && d2 <= max_range_sq);
        valid_mask[i] = ok;
        valid_count += (uint32_t)ok;
    }

    return valid_count;
}

typedef struct lidar_job {
    const float *px;
    const float *py;
    const float *pz;
    float *ox;
    float *oy;
    float *oz;
    uint8_t *valid_mask;
    uint32_t n_points;
    const float *R;
    const float *t;
    float min_range_sq;
    float max_range_sq;
    uint32_t chunk_counts[PHASE_SCI_MAX_THREADS];
} lidar_job_t;

static void lidar_chunk_fn(void *ctx, uint32_t chunk_idx, uint32_t num_chunks) {
    lidar_job_t *job = (lidar_job_t *)ctx;
    const uint32_t raw_chunk = (job->n_points + num_chunks - 1u) / num_chunks;
    const uint32_t aligned_chunk = (raw_chunk + 15u) & ~15u;
    const uint32_t begin = chunk_idx * aligned_chunk;
    if (begin >= job->n_points) {
        job->chunk_counts[chunk_idx] = 0u;
        return;
    }
    uint32_t end = begin + aligned_chunk;
    if (end > job->n_points) {
        end = job->n_points;
    }
    job->chunk_counts[chunk_idx] = lidar_range_simd(
        job->px, job->py, job->pz,
        job->ox, job->oy, job->oz,
        job->valid_mask,
        begin, end,
        job->R, job->t,
        job->min_range_sq, job->max_range_sq
    );
}

uint32_t phase_sci_lidar_transform_filter(
    const float * restrict px,
    const float * restrict py,
    const float * restrict pz,
    float * restrict ox,
    float * restrict oy,
    float * restrict oz,
    uint8_t * restrict valid_mask,
    uint32_t n_points,
    const float R[9],
    const float t[3],
    float min_range_sq,
    float max_range_sq,
    uint32_t num_threads
) {
    if (n_points == 0u || px == NULL || py == NULL || pz == NULL ||
        ox == NULL || oy == NULL || oz == NULL || valid_mask == NULL ||
        R == NULL || t == NULL) {
        return 0u;
    }

    uint32_t threads = resolve_threads(num_threads);
    if (n_points < PHASE_SCI_LIDAR_MT_MIN_PTS) {
        threads = 1u;
    }

    lidar_job_t job;
    job.px = px;
    job.py = py;
    job.pz = pz;
    job.ox = ox;
    job.oy = oy;
    job.oz = oz;
    job.valid_mask = valid_mask;
    job.n_points = n_points;
    job.R = R;
    job.t = t;
    job.min_range_sq = min_range_sq;
    job.max_range_sq = max_range_sq;
    for (uint32_t c = 0u; c < threads; ++c) {
        job.chunk_counts[c] = 0u;
    }

    phase_sci_parallel_for(threads, lidar_chunk_fn, &job);

    uint32_t total = 0u;
    for (uint32_t c = 0u; c < threads; ++c) {
        total += job.chunk_counts[c];
    }
    return total;
}

uint32_t phase_sci_lidar_transform_filter_ref(
    const float * restrict px,
    const float * restrict py,
    const float * restrict pz,
    float * restrict ox,
    float * restrict oy,
    float * restrict oz,
    uint8_t * restrict valid_mask,
    uint32_t n_points,
    const float R[9],
    const float t[3],
    float min_range_sq,
    float max_range_sq
) {
    if (n_points == 0u || px == NULL || py == NULL || pz == NULL ||
        ox == NULL || oy == NULL || oz == NULL || valid_mask == NULL ||
        R == NULL || t == NULL) {
        return 0u;
    }
    uint32_t valid_count = 0u;
    PHASE_SCI_NO_VECTORIZE
    for (uint32_t i = 0u; i < n_points; ++i) {
        const float vx = px[i];
        const float vy = py[i];
        const float vz = pz[i];
        const float rx = ((R[0] * vx + R[1] * vy) + R[2] * vz) + t[0];
        const float ry = ((R[3] * vx + R[4] * vy) + R[5] * vz) + t[1];
        const float rz = ((R[6] * vx + R[7] * vy) + R[8] * vz) + t[2];
        ox[i] = rx;
        oy[i] = ry;
        oz[i] = rz;
        const float d2 = (rx * rx + ry * ry) + rz * rz;
        const uint8_t ok = (uint8_t)(d2 >= min_range_sq && d2 <= max_range_sq);
        valid_mask[i] = ok;
        valid_count += (uint32_t)ok;
    }
    return valid_count;
}

/* ============================================================================
 * Kernel C: Scientific Pairwise Gravitational N-Body Acceleration
 * ============================================================================ */

static void nbody_range_simd(
    const float * restrict px,
    const float * restrict py,
    const float * restrict pz,
    const float * restrict mass,
    float * restrict ax,
    float * restrict ay,
    float * restrict az,
    uint32_t begin,
    uint32_t end,
    uint32_t n_bodies,
    float eps2
) {
    uint32_t i = begin;

#if defined(__AVX512F__)
    const __m512 veps2 = _mm512_set1_ps(eps2);
    const __m512 vone  = _mm512_set1_ps(1.0f);
    for (; i + 16u <= end; i += 16u) {
        const __m512 xi = _mm512_loadu_ps(px + i);
        const __m512 yi = _mm512_loadu_ps(py + i);
        const __m512 zi = _mm512_loadu_ps(pz + i);
        __m512 aix = _mm512_setzero_ps();
        __m512 aiy = _mm512_setzero_ps();
        __m512 aiz = _mm512_setzero_ps();

        for (uint32_t j = 0u; j < n_bodies; ++j) {
            const __m512 dx = _mm512_sub_ps(_mm512_set1_ps(px[j]), xi);
            const __m512 dy = _mm512_sub_ps(_mm512_set1_ps(py[j]), yi);
            const __m512 dz = _mm512_sub_ps(_mm512_set1_ps(pz[j]), zi);
            const __m512 dist2 = _mm512_add_ps(
                _mm512_add_ps(
                    _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)),
                    _mm512_mul_ps(dz, dz)
                ),
                veps2
            );
            const __m512 inv_dist = _mm512_div_ps(vone, _mm512_sqrt_ps(dist2));
            const __m512 inv_dist3 = _mm512_mul_ps(_mm512_mul_ps(inv_dist, inv_dist), inv_dist);
            const __m512 s = _mm512_mul_ps(_mm512_set1_ps(mass[j]), inv_dist3);
            aix = _mm512_add_ps(aix, _mm512_mul_ps(s, dx));
            aiy = _mm512_add_ps(aiy, _mm512_mul_ps(s, dy));
            aiz = _mm512_add_ps(aiz, _mm512_mul_ps(s, dz));
        }

        _mm512_storeu_ps(ax + i, aix);
        _mm512_storeu_ps(ay + i, aiy);
        _mm512_storeu_ps(az + i, aiz);
    }
#elif defined(__AVX2__)
    const __m256 veps2 = _mm256_set1_ps(eps2);
    const __m256 vone  = _mm256_set1_ps(1.0f);
    for (; i + 8u <= end; i += 8u) {
        const __m256 xi = _mm256_loadu_ps(px + i);
        const __m256 yi = _mm256_loadu_ps(py + i);
        const __m256 zi = _mm256_loadu_ps(pz + i);
        __m256 aix = _mm256_setzero_ps();
        __m256 aiy = _mm256_setzero_ps();
        __m256 aiz = _mm256_setzero_ps();

        for (uint32_t j = 0u; j < n_bodies; ++j) {
            const __m256 dx = _mm256_sub_ps(_mm256_set1_ps(px[j]), xi);
            const __m256 dy = _mm256_sub_ps(_mm256_set1_ps(py[j]), yi);
            const __m256 dz = _mm256_sub_ps(_mm256_set1_ps(pz[j]), zi);
            const __m256 dist2 = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                    _mm256_mul_ps(dz, dz)
                ),
                veps2
            );
            const __m256 inv_dist = _mm256_div_ps(vone, _mm256_sqrt_ps(dist2));
            const __m256 inv_dist3 = _mm256_mul_ps(_mm256_mul_ps(inv_dist, inv_dist), inv_dist);
            const __m256 s = _mm256_mul_ps(_mm256_set1_ps(mass[j]), inv_dist3);
            aix = _mm256_add_ps(aix, _mm256_mul_ps(s, dx));
            aiy = _mm256_add_ps(aiy, _mm256_mul_ps(s, dy));
            aiz = _mm256_add_ps(aiz, _mm256_mul_ps(s, dz));
        }

        _mm256_storeu_ps(ax + i, aix);
        _mm256_storeu_ps(ay + i, aiy);
        _mm256_storeu_ps(az + i, aiz);
    }
#elif defined(__ARM_NEON)
    const float32x4_t veps2 = vdupq_n_f32(eps2);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    for (; i + 4u <= end; i += 4u) {
        const float32x4_t xi = vld1q_f32(px + i);
        const float32x4_t yi = vld1q_f32(py + i);
        const float32x4_t zi = vld1q_f32(pz + i);
        float32x4_t aix = vdupq_n_f32(0.0f);
        float32x4_t aiy = vdupq_n_f32(0.0f);
        float32x4_t aiz = vdupq_n_f32(0.0f);

        for (uint32_t j = 0u; j < n_bodies; ++j) {
            const float32x4_t dx = vsubq_f32(vdupq_n_f32(px[j]), xi);
            const float32x4_t dy = vsubq_f32(vdupq_n_f32(py[j]), yi);
            const float32x4_t dz = vsubq_f32(vdupq_n_f32(pz[j]), zi);
            const float32x4_t dist2 = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)),
                    vmulq_f32(dz, dz)
                ),
                veps2
            );
#if defined(__aarch64__)
            const float32x4_t inv_dist = vdivq_f32(vone, vsqrtq_f32(dist2));
#else
            float32x4_t inv_dist = vrsqrteq_f32(dist2);
            inv_dist = vmulq_f32(inv_dist, vrsqrtsq_f32(vmulq_f32(dist2, inv_dist), inv_dist));
            inv_dist = vmulq_f32(inv_dist, vrsqrtsq_f32(vmulq_f32(dist2, inv_dist), inv_dist));
#endif
            const float32x4_t inv_dist3 = vmulq_f32(vmulq_f32(inv_dist, inv_dist), inv_dist);
            const float32x4_t s = vmulq_f32(vdupq_n_f32(mass[j]), inv_dist3);
            aix = vaddq_f32(aix, vmulq_f32(s, dx));
            aiy = vaddq_f32(aiy, vmulq_f32(s, dy));
            aiz = vaddq_f32(aiz, vmulq_f32(s, dz));
        }

        vst1q_f32(ax + i, aix);
        vst1q_f32(ay + i, aiy);
        vst1q_f32(az + i, aiz);
    }
#endif

    for (; i < end; ++i) {
        const float xi = px[i];
        const float yi = py[i];
        const float zi = pz[i];
        float aix = 0.0f;
        float aiy = 0.0f;
        float aiz = 0.0f;

        for (uint32_t j = 0u; j < n_bodies; ++j) {
            const float dx = px[j] - xi;
            const float dy = py[j] - yi;
            const float dz = pz[j] - zi;
            const float dist2 = ((dx * dx + dy * dy) + dz * dz) + eps2;
            const float inv_dist = 1.0f / sqrtf(dist2);
            const float inv_dist3 = (inv_dist * inv_dist) * inv_dist;
            const float s = mass[j] * inv_dist3;
            aix = aix + s * dx;
            aiy = aiy + s * dy;
            aiz = aiz + s * dz;
        }

        ax[i] = aix;
        ay[i] = aiy;
        az[i] = aiz;
    }
}

typedef struct nbody_job {
    const float *px;
    const float *py;
    const float *pz;
    const float *mass;
    float *ax;
    float *ay;
    float *az;
    uint32_t n_bodies;
    float eps2;
} nbody_job_t;

static void nbody_chunk_fn(void *ctx, uint32_t chunk_idx, uint32_t num_chunks) {
    const nbody_job_t *job = (const nbody_job_t *)ctx;
    const uint32_t raw_chunk = (job->n_bodies + num_chunks - 1u) / num_chunks;
    const uint32_t aligned_chunk = (raw_chunk + 15u) & ~15u;
    const uint32_t begin = chunk_idx * aligned_chunk;
    if (begin >= job->n_bodies) {
        return;
    }
    uint32_t end = begin + aligned_chunk;
    if (end > job->n_bodies) {
        end = job->n_bodies;
    }
    nbody_range_simd(
        job->px, job->py, job->pz, job->mass,
        job->ax, job->ay, job->az,
        begin, end,
        job->n_bodies, job->eps2
    );
}

void phase_sci_nbody_accel(
    const float * restrict px,
    const float * restrict py,
    const float * restrict pz,
    const float * restrict mass,
    float * restrict ax,
    float * restrict ay,
    float * restrict az,
    uint32_t n_bodies,
    float eps2,
    uint32_t num_threads
) {
    if (n_bodies == 0u || px == NULL || py == NULL || pz == NULL ||
        mass == NULL || ax == NULL || ay == NULL || az == NULL) {
        return;
    }

    uint32_t threads = resolve_threads(num_threads);
    if (n_bodies < PHASE_SCI_NBODY_MT_MIN_BOD) {
        threads = 1u;
    }

    nbody_job_t job;
    job.px = px;
    job.py = py;
    job.pz = pz;
    job.mass = mass;
    job.ax = ax;
    job.ay = ay;
    job.az = az;
    job.n_bodies = n_bodies;
    job.eps2 = eps2;

    phase_sci_parallel_for(threads, nbody_chunk_fn, &job);
}

void phase_sci_nbody_accel_ref(
    const float * restrict px,
    const float * restrict py,
    const float * restrict pz,
    const float * restrict mass,
    float * restrict ax,
    float * restrict ay,
    float * restrict az,
    uint32_t n_bodies,
    float eps2
) {
    if (n_bodies == 0u || px == NULL || py == NULL || pz == NULL ||
        mass == NULL || ax == NULL || ay == NULL || az == NULL) {
        return;
    }
    for (uint32_t i = 0u; i < n_bodies; ++i) {
        const float xi = px[i];
        const float yi = py[i];
        const float zi = pz[i];
        float aix = 0.0f;
        float aiy = 0.0f;
        float aiz = 0.0f;

        PHASE_SCI_NO_VECTORIZE
        for (uint32_t j = 0u; j < n_bodies; ++j) {
            const float dx = px[j] - xi;
            const float dy = py[j] - yi;
            const float dz = pz[j] - zi;
            const float dist2 = ((dx * dx + dy * dy) + dz * dz) + eps2;
            const float inv_dist = 1.0f / sqrtf(dist2);
            const float inv_dist3 = (inv_dist * inv_dist) * inv_dist;
            const float s = mass[j] * inv_dist3;
            aix = aix + s * dx;
            aiy = aiy + s * dy;
            aiz = aiz + s * dz;
        }

        ax[i] = aix;
        ay[i] = aiy;
        az[i] = aiz;
    }
}
