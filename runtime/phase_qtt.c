#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include "phase_qtt.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Atomic Allocation Counters (Deterministic Zero-Leak Proof)
 * ============================================================================ */

static _Atomic int64_t g_qtt_live_allocs = 0;
static _Atomic int64_t g_qtt_live_bytes  = 0;

int64_t phase_qtt_cpu_live_allocs(void) {
    return atomic_load_explicit(&g_qtt_live_allocs, memory_order_acquire);
}

int64_t phase_qtt_cpu_live_bytes(void) {
    return atomic_load_explicit(&g_qtt_live_bytes, memory_order_acquire);
}

void *phase_qtt_cpu_alloc128(size_t bytes) {
    size_t req = bytes ? bytes : 128u;
    size_t aligned = (req + 127u) & ~(size_t)127u;
    if (aligned < req) return NULL;
    void *p = NULL;
    if (posix_memalign(&p, 128u, aligned) != 0 || !p) {
        return NULL;
    }
    memset(p, 0, aligned);
    atomic_fetch_add_explicit(&g_qtt_live_allocs, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_qtt_live_bytes, (int64_t)aligned, memory_order_relaxed);
    return p;
}

void phase_qtt_cpu_free_mem(void *ptr, size_t bytes) {
    if (!ptr) return;
    size_t req = bytes ? bytes : 128u;
    size_t aligned = (req + 127u) & ~(size_t)127u;
    free(ptr);
    atomic_fetch_sub_explicit(&g_qtt_live_allocs, 1, memory_order_relaxed);
    atomic_fetch_sub_explicit(&g_qtt_live_bytes, (int64_t)aligned, memory_order_relaxed);
}

/* ============================================================================
 * Octree Morton Indexing & Precomputed 512-Entry Metal-Native 3D Brick LUT
 * Maps 3-level fine Morton code -> Metal 3D `[lz * 64 + ly * 8 + lx]` (0 transpose!)
 * ============================================================================ */

static uint16_t g_fine_morton_to_metal3d[512];
static pthread_once_t g_lut_once = PTHREAD_ONCE_INIT;

static void phase_qtt_init_lut(void) {
    for (size_t code = 0; code < 512u; ++code) {
        size_t o0 = (code >> 6) & 7u;
        size_t o1 = (code >> 3) & 7u;
        size_t o2 = code & 7u;
        size_t lx = (((o0 >> 2) & 1u) << 2) | (((o1 >> 2) & 1u) << 1) | ((o2 >> 2) & 1u);
        size_t ly = (((o0 >> 1) & 1u) << 2) | (((o1 >> 1) & 1u) << 1) | ((o2 >> 1) & 1u);
        size_t lz = ((o0 & 1u) << 2) | ((o1 & 1u) << 1) | (o2 & 1u);
        g_fine_morton_to_metal3d[code] = (uint16_t)(lz * 64u + ly * 8u + lx);
    }
}

static inline size_t qtt_octant_at_level(size_t x, size_t y, size_t z, size_t shift) {
    return ((((x >> shift) & 1u) << 2) | (((y >> shift) & 1u) << 1) | ((z >> shift) & 1u));
}

static inline size_t qtt_xyz_to_morton(size_t x, size_t y, size_t z, size_t levels) {
    size_t idx = 0;
    for (size_t s = 0; s < levels; ++s) {
        size_t shift = levels - 1u - s;
        idx = (idx << 3) | qtt_octant_at_level(x, y, z, shift);
    }
    return idx;
}

/* ============================================================================
 * Real Oseledets TT-SVD Step via Apple Accelerate LAPACK (dgeqrf + dgesdd + dormqr)
 * ============================================================================ */

static int phase_qtt_lapack_dsvd_step(
    const double *restrict A_rm,
    size_t m,
    size_t n,
    size_t max_rank,
    double trunc_tol,
    size_t *restrict r_out_ptr,
    double *restrict trunc_err_sq_out,
    double *restrict U_out,
    double *restrict VS_out
) {
    if (!A_rm || !U_out || !VS_out || !r_out_ptr || !trunc_err_sq_out) return -1;
    if (m == 0 || n == 0 || max_rank == 0) return -1;
    if (!isfinite(trunc_tol) || trunc_tol < 0.0) return -1;
    if (m > (size_t)INT32_MAX || n > (size_t)INT32_MAX) return -1;

    const size_t k = (m < n) ? m : n;
    const size_t r_cap = (max_rank < k) ? max_rank : k;
    __LAPACK_int lm = (__LAPACK_int)m;
    __LAPACK_int ln = (__LAPACK_int)n;
    __LAPACK_int info = 0;

    size_t mn_bytes = m * n * sizeof(double);
    size_t k_bytes  = k * sizeof(double);
    double *B = (double *)phase_qtt_cpu_alloc128(mn_bytes);
    double *S = (double *)phase_qtt_cpu_alloc128(k_bytes);
    if (!B || !S) {
        phase_qtt_cpu_free_mem(B, mn_bytes);
        phase_qtt_cpu_free_mem(S, k_bytes);
        return -2;
    }
    memcpy(B, A_rm, mn_bytes);

    if (m <= n) {
        size_t tau_b = m * sizeof(double);
        size_t mm_b  = m * m * sizeof(double);
        size_t iw_b  = 8u * m * sizeof(__LAPACK_int);
        double *tau  = (double *)phase_qtt_cpu_alloc128(tau_b);
        double *R_B  = (double *)phase_qtt_cpu_alloc128(mm_b);
        double *U_R  = (double *)phase_qtt_cpu_alloc128(mm_b);
        double *Vt_R = (double *)phase_qtt_cpu_alloc128(mm_b);
        __LAPACK_int *iwork = (__LAPACK_int *)phase_qtt_cpu_alloc128(iw_b);
        if (!tau || !R_B || !U_R || !Vt_R || !iwork) {
            phase_qtt_cpu_free_mem(B, mn_bytes);
            phase_qtt_cpu_free_mem(S, k_bytes);
            phase_qtt_cpu_free_mem(tau, tau_b);
            phase_qtt_cpu_free_mem(R_B, mm_b);
            phase_qtt_cpu_free_mem(U_R, mm_b);
            phase_qtt_cpu_free_mem(Vt_R, mm_b);
            phase_qtt_cpu_free_mem(iwork, iw_b);
            return -2;
        }

        __LAPACK_int lwork = -1;
        double wq_qr = 0.0, wq_svd = 0.0, wq_mqr = 0.0;
        char jobz = 'A', side = 'L', trans = 'N';
        __LAPACK_int lr_cap = (__LAPACK_int)r_cap;
        dgeqrf_(&ln, &lm, B, &ln, tau, &wq_qr, &lwork, &info);
        if (info == 0) dgesdd_(&jobz, &lm, &lm, R_B, &lm, S, U_R, &lm, Vt_R, &lm, &wq_svd, &lwork, iwork, &info);
        if (info == 0) dormqr_(&side, &trans, &ln, &lr_cap, &lm, B, &ln, tau, VS_out, &ln, &wq_mqr, &lwork, &info);
        if (info != 0) {
            phase_qtt_cpu_free_mem(B, mn_bytes);
            phase_qtt_cpu_free_mem(S, k_bytes);
            phase_qtt_cpu_free_mem(tau, tau_b);
            phase_qtt_cpu_free_mem(R_B, mm_b);
            phase_qtt_cpu_free_mem(U_R, mm_b);
            phase_qtt_cpu_free_mem(Vt_R, mm_b);
            phase_qtt_cpu_free_mem(iwork, iw_b);
            return (int)info;
        }
        __LAPACK_int lw = (__LAPACK_int)wq_qr;
        if ((__LAPACK_int)wq_svd > lw) lw = (__LAPACK_int)wq_svd;
        if ((__LAPACK_int)wq_mqr > lw) lw = (__LAPACK_int)wq_mqr;
        if (lw < 1) lw = 1;
        size_t work_b = (size_t)lw * sizeof(double);
        double *work = (double *)phase_qtt_cpu_alloc128(work_b);
        if (!work) {
            phase_qtt_cpu_free_mem(B, mn_bytes);
            phase_qtt_cpu_free_mem(S, k_bytes);
            phase_qtt_cpu_free_mem(tau, tau_b);
            phase_qtt_cpu_free_mem(R_B, mm_b);
            phase_qtt_cpu_free_mem(U_R, mm_b);
            phase_qtt_cpu_free_mem(Vt_R, mm_b);
            phase_qtt_cpu_free_mem(iwork, iw_b);
            return -2;
        }

        dgeqrf_(&ln, &lm, B, &ln, tau, work, &lw, &info);
        if (info == 0) {
            for (size_t col = 0; col < m; ++col) {
                for (size_t row = 0; row <= col; ++row) {
                    R_B[col * m + row] = B[col * n + row];
                }
            }
            dgesdd_(&jobz, &lm, &lm, R_B, &lm, S, U_R, &lm, Vt_R, &lm, work, &lw, iwork, &info);
        }
        if (info == 0) {
            double tail_sq = 0.0;
            size_t r = r_cap;
            for (size_t i = m; i > r_cap; --i) {
                double sv = S[i - 1u];
                tail_sq += sv * sv;
            }
            if (trunc_tol > 0.0) {
                double tol_sq = trunc_tol * trunc_tol;
                while (r > 1u) {
                    double sv = S[r - 1u];
                    if (tail_sq + sv * sv <= tol_sq) {
                        tail_sq += sv * sv;
                        r -= 1u;
                    } else {
                        break;
                    }
                }
            }

            for (size_t q = 0; q < m; ++q) {
                for (size_t p = 0; p < r; ++p) {
                    U_out[q * r + p] = Vt_R[q * m + p];
                }
            }

            memset(VS_out, 0, r * n * sizeof(double));
            for (size_t p = 0; p < r; ++p) {
                double sp = S[p];
                for (size_t i = 0; i < m; ++i) {
                    VS_out[p * n + i] = U_R[p * m + i] * sp;
                }
            }
            __LAPACK_int lr = (__LAPACK_int)r;
            dormqr_(&side, &trans, &ln, &lr, &lm, B, &ln, tau, VS_out, &ln, work, &lw, &info);

            *r_out_ptr = r;
            *trunc_err_sq_out = tail_sq;
        }

        phase_qtt_cpu_free_mem(work, work_b);
        phase_qtt_cpu_free_mem(B, mn_bytes);
        phase_qtt_cpu_free_mem(S, k_bytes);
        phase_qtt_cpu_free_mem(tau, tau_b);
        phase_qtt_cpu_free_mem(R_B, mm_b);
        phase_qtt_cpu_free_mem(U_R, mm_b);
        phase_qtt_cpu_free_mem(Vt_R, mm_b);
        phase_qtt_cpu_free_mem(iwork, iw_b);
        return (int)info;
    } else {
        size_t nn_b = n * n * sizeof(double);
        size_t nm_b = n * m * sizeof(double);
        size_t iw_b = 8u * n * sizeof(__LAPACK_int);
        double *U_B  = (double *)phase_qtt_cpu_alloc128(nn_b);
        double *Vt_B = (double *)phase_qtt_cpu_alloc128(nm_b);
        __LAPACK_int *iwork = (__LAPACK_int *)phase_qtt_cpu_alloc128(iw_b);
        if (!U_B || !Vt_B || !iwork) {
            phase_qtt_cpu_free_mem(B, mn_bytes);
            phase_qtt_cpu_free_mem(S, k_bytes);
            phase_qtt_cpu_free_mem(U_B, nn_b);
            phase_qtt_cpu_free_mem(Vt_B, nm_b);
            phase_qtt_cpu_free_mem(iwork, iw_b);
            return -2;
        }
        char jobz = 'S';
        __LAPACK_int lwork = -1;
        double wq = 0.0;
        dgesdd_(&jobz, &ln, &lm, B, &ln, S, U_B, &ln, Vt_B, &ln, &wq, &lwork, iwork, &info);
        if (info != 0) {
            phase_qtt_cpu_free_mem(B, mn_bytes);
            phase_qtt_cpu_free_mem(S, k_bytes);
            phase_qtt_cpu_free_mem(U_B, nn_b);
            phase_qtt_cpu_free_mem(Vt_B, nm_b);
            phase_qtt_cpu_free_mem(iwork, iw_b);
            return (int)info;
        }
        __LAPACK_int lw = (__LAPACK_int)wq;
        if (lw < 1) lw = 1;
        size_t work_b = (size_t)lw * sizeof(double);
        double *work = (double *)phase_qtt_cpu_alloc128(work_b);
        if (!work) {
            phase_qtt_cpu_free_mem(B, mn_bytes);
            phase_qtt_cpu_free_mem(S, k_bytes);
            phase_qtt_cpu_free_mem(U_B, nn_b);
            phase_qtt_cpu_free_mem(Vt_B, nm_b);
            phase_qtt_cpu_free_mem(iwork, iw_b);
            return -2;
        }
        dgesdd_(&jobz, &ln, &lm, B, &ln, S, U_B, &ln, Vt_B, &ln, work, &lw, iwork, &info);
        if (info == 0) {
            double tail_sq = 0.0;
            size_t r = r_cap;
            for (size_t i = n; i > r_cap; --i) {
                double sv = S[i - 1u];
                tail_sq += sv * sv;
            }
            if (trunc_tol > 0.0) {
                double tol_sq = trunc_tol * trunc_tol;
                while (r > 1u) {
                    double sv = S[r - 1u];
                    if (tail_sq + sv * sv <= tol_sq) {
                        tail_sq += sv * sv;
                        r -= 1u;
                    } else {
                        break;
                    }
                }
            }

            for (size_t q = 0; q < m; ++q) {
                for (size_t p = 0; p < r; ++p) {
                    U_out[q * r + p] = Vt_B[q * n + p];
                }
            }
            for (size_t p = 0; p < r; ++p) {
                double sp = S[p];
                for (size_t j = 0; j < n; ++j) {
                    VS_out[p * n + j] = sp * U_B[p * n + j];
                }
            }
            *r_out_ptr = r;
            *trunc_err_sq_out = tail_sq;
        }

        phase_qtt_cpu_free_mem(work, work_b);
        phase_qtt_cpu_free_mem(B, mn_bytes);
        phase_qtt_cpu_free_mem(S, k_bytes);
        phase_qtt_cpu_free_mem(U_B, nn_b);
        phase_qtt_cpu_free_mem(Vt_B, nm_b);
        phase_qtt_cpu_free_mem(iwork, iw_b);
        return (int)info;
    }
}

/* ============================================================================
 * QTT Handle Table (Thread-Safe via pthread_rwlock_t)
 * ============================================================================ */

typedef struct {
    int in_use;
    uint64_t generation;
    uint64_t content_version;
    size_t levels;
    size_t side;
    size_t channels;
    size_t max_spatial_rank;
    size_t ranks[PHASE_QTT_MAX_LEVELS + 1u];
    size_t core_lens[PHASE_QTT_MAX_LEVELS];
    float *cores[PHASE_QTT_MAX_LEVELS];
    double tt_bound_rel;
    double rmse;

    /* Lazy-initialized Reverse-Mode AD + AdamW buffers */
    int ad_ready;
    uint32_t ad_step_t;
    float *ad_grads[PHASE_QTT_MAX_LEVELS];
    float *ad_m1[PHASE_QTT_MAX_LEVELS];
    float *ad_v1[PHASE_QTT_MAX_LEVELS];
    float *ad_prefix[PHASE_QTT_MAX_LEVELS + 1u];
    float *ad_r_cur;
    float *ad_r_next;
    size_t ad_r_cap;
} PhaseQttSlot;

static pthread_rwlock_t g_qtt_lock = PTHREAD_RWLOCK_INITIALIZER;
static PhaseQttSlot g_qtt_slots[PHASE_QTT_MAX_HANDLES];
static _Atomic(phase_qtt_free_hook_fn) g_qtt_gpu_free_hook = NULL;

void phase_qtt_cpu_set_gpu_free_hook(phase_qtt_free_hook_fn fn) {
    atomic_store_explicit(&g_qtt_gpu_free_hook, fn, memory_order_release);
}

static void phase_qtt_free_slot_contents(PhaseQttSlot *slot) {
    if (!slot) return;
    for (size_t s = 0; s < slot->levels && s < PHASE_QTT_MAX_LEVELS; ++s) {
        size_t cb = slot->core_lens[s] * sizeof(float);
        if (slot->cores[s]) {
            phase_qtt_cpu_free_mem(slot->cores[s], cb);
            slot->cores[s] = NULL;
        }
        if (slot->ad_grads[s]) {
            phase_qtt_cpu_free_mem(slot->ad_grads[s], cb);
            slot->ad_grads[s] = NULL;
        }
        if (slot->ad_m1[s]) {
            phase_qtt_cpu_free_mem(slot->ad_m1[s], cb);
            slot->ad_m1[s] = NULL;
        }
        if (slot->ad_v1[s]) {
            phase_qtt_cpu_free_mem(slot->ad_v1[s], cb);
            slot->ad_v1[s] = NULL;
        }
    }
    for (size_t s = 0; s <= slot->levels && s <= PHASE_QTT_MAX_LEVELS; ++s) {
        if (slot->ad_prefix[s]) {
            phase_qtt_cpu_free_mem(slot->ad_prefix[s], slot->ranks[s] * sizeof(float));
            slot->ad_prefix[s] = NULL;
        }
    }
    if (slot->ad_r_cur) {
        phase_qtt_cpu_free_mem(slot->ad_r_cur, slot->ad_r_cap * sizeof(float));
        slot->ad_r_cur = NULL;
    }
    if (slot->ad_r_next) {
        phase_qtt_cpu_free_mem(slot->ad_r_next, slot->ad_r_cap * sizeof(float));
        slot->ad_r_next = NULL;
    }
    uint64_t next_gen = ((slot->generation + 1ULL) & 0x007FFFFFFFFFFFFFULL);
    if (next_gen == 0ULL) next_gen = 1ULL;
    memset(slot, 0, sizeof(*slot));
    slot->generation = next_gen;
}

static int phase_qtt_ensure_ad_locked(PhaseQttSlot *slot) {
    if (slot->ad_ready) return 0;
    size_t r_cap = slot->max_spatial_rank;
    if (slot->channels > r_cap) r_cap = slot->channels;
    if (r_cap == 0) r_cap = 1;
    slot->ad_r_cap = r_cap;

    for (size_t s = 0; s < slot->levels; ++s) {
        size_t cb = slot->core_lens[s] * sizeof(float);
        slot->ad_grads[s] = (float *)phase_qtt_cpu_alloc128(cb);
        slot->ad_m1[s]    = (float *)phase_qtt_cpu_alloc128(cb);
        slot->ad_v1[s]    = (float *)phase_qtt_cpu_alloc128(cb);
        if (!slot->ad_grads[s] || !slot->ad_m1[s] || !slot->ad_v1[s]) {
            goto oom;
        }
    }
    for (size_t s = 0; s <= slot->levels; ++s) {
        slot->ad_prefix[s] = (float *)phase_qtt_cpu_alloc128(slot->ranks[s] * sizeof(float));
        if (!slot->ad_prefix[s]) goto oom;
    }
    slot->ad_r_cur  = (float *)phase_qtt_cpu_alloc128(r_cap * sizeof(float));
    slot->ad_r_next = (float *)phase_qtt_cpu_alloc128(r_cap * sizeof(float));
    if (!slot->ad_r_cur || !slot->ad_r_next) goto oom;

    slot->ad_step_t = 0;
    slot->ad_ready = 1;
    return 0;

oom:
    for (size_t s = 0; s < slot->levels; ++s) {
        size_t cb = slot->core_lens[s] * sizeof(float);
        phase_qtt_cpu_free_mem(slot->ad_grads[s], cb); slot->ad_grads[s] = NULL;
        phase_qtt_cpu_free_mem(slot->ad_m1[s], cb);    slot->ad_m1[s] = NULL;
        phase_qtt_cpu_free_mem(slot->ad_v1[s], cb);    slot->ad_v1[s] = NULL;
    }
    for (size_t s = 0; s <= slot->levels; ++s) {
        phase_qtt_cpu_free_mem(slot->ad_prefix[s], slot->ranks[s] * sizeof(float));
        slot->ad_prefix[s] = NULL;
    }
    phase_qtt_cpu_free_mem(slot->ad_r_cur, r_cap * sizeof(float));  slot->ad_r_cur = NULL;
    phase_qtt_cpu_free_mem(slot->ad_r_next, r_cap * sizeof(float)); slot->ad_r_next = NULL;
    slot->ad_r_cap = 0;
    return -2;
}

static inline int64_t qtt_encode_handle(size_t idx, uint64_t gen) {
    uint64_t g = gen & 0x007FFFFFFFFFFFFFULL;
    if (g == 0ULL) g = 1ULL;
    return (int64_t)((g << 8) | (uint64_t)(idx + 1u));
}

static inline PhaseQttSlot *qtt_get_slot_locked(int64_t handle) {
    if (handle < 1) return NULL;
    uint64_t raw = (uint64_t)handle;
    uint64_t slot_id = raw & 0xFFULL;
    uint64_t gen = raw >> 8;
    if (slot_id < 1ULL || slot_id > (uint64_t)PHASE_QTT_MAX_HANDLES || gen == 0ULL) return NULL;
    PhaseQttSlot *s = &g_qtt_slots[slot_id - 1ULL];
    return (s->in_use && s->generation == gen) ? s : NULL;
}

/* ============================================================================
 * Canonical Physical 4-Emitter Non-Separable Volumetric GI Field Generator
 * ============================================================================ */

static void phase_qtt_generate_physical_gi(float *out_xyzc, size_t side, size_t channels) {
    static const float lights[4][5] = {
        {0.24f, 0.28f, 0.72f, 0.14f, 0.22f},
        {0.76f, 0.30f, 0.58f, 0.16f, 0.25f},
        {0.45f, 0.78f, 0.38f, 0.18f, 0.28f},
        {0.68f, 0.72f, 0.80f, 0.12f, 0.20f},
    };
    const float inv = 1.0f / (float)side;
    for (size_t x = 0; x < side; ++x) {
        float fx = ((float)x + 0.5f) * inv;
        float ox = (fx - 0.5f) * 3.0f;
        for (size_t y = 0; y < side; ++y) {
            float fy = ((float)y + 0.5f) * inv;
            float oy = (fy - 0.5f) * 3.0f;
            float occ = 1.0f - 0.18f * expf(-(ox * ox + oy * oy));
            size_t row_base = (x * side + y) * side;
            for (size_t z = 0; z < side; ++z) {
                float fz = ((float)z + 0.5f) * inv;
                float sky = 0.12f + 0.22f * (0.5f + 0.5f * tanhf(fz * 2.4f - 0.8f));
                float l0 = sky * occ;
                float shx = 0.0f;
                float shy = 0.0f;
                float shz = 0.35f * sky * occ;
                for (int l = 0; l < 4; ++l) {
                    float dx = lights[l][0] - fx;
                    float dy = lights[l][1] - fy;
                    float dz = lights[l][2] - fz;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    float sig = lights[l][4];
                    float atten = lights[l][3] / (d2 + sig * sig);
                    l0 += atten;
                    if (channels == 4u) {
                        float inv_r = 1.0f / sqrtf(d2 + 0.04f);
                        shx += atten * (dx * inv_r);
                        shy += atten * (dy * inv_r);
                        shz += atten * (dz * inv_r);
                    }
                }
                size_t dst = (row_base + z) * channels;
                out_xyzc[dst] = l0 * 0.15f;
                if (channels == 4u) {
                    out_xyzc[dst + 1u] = shx * 0.15f;
                    out_xyzc[dst + 2u] = shy * 0.15f;
                    out_xyzc[dst + 3u] = shz * 0.15f;
                }
            }
        }
    }
}

/* ============================================================================
 * Zero-Alloc Internal 8^3 Brick Decompression (Metal-Native `[lz][ly][lx][C]`)
 * ============================================================================ */

static int32_t phase_qtt_decompress_brick_impl(
    const PhaseQttSlot *slot,
    size_t bx,
    size_t by,
    size_t bz,
    float dyn_gain,
    float *out_brick,
    size_t out_len
) {
    size_t bricks_per_side = slot->side >> 3;
    if (bx >= bricks_per_side || by >= bricks_per_side || bz >= bricks_per_side) {
        return -3;
    }
    if (!out_brick || out_len < 512u * slot->channels) {
        return -4;
    }
    if (!isfinite(dyn_gain)) {
        return -5;
    }

    pthread_once(&g_lut_once, phase_qtt_init_lut);

    const size_t mr = slot->max_spatial_rank;
    /* Zero-alloc stack scratch covers the entire valid `max_chi <= 256` range (74 KB total). */
    float stack_v0[256];
    float stack_v1[256];
    float stack_m1[8 * 256];
    float stack_m2[64 * 256];

    float *v0 = stack_v0;
    float *v1 = stack_v1;
    float *m1 = stack_m1;
    float *m2 = stack_m2;
    int heap_scratch = 0;
    size_t v_bytes = mr * sizeof(float);
    size_t m1_bytes = 8u * mr * sizeof(float);
    size_t m2_bytes = 64u * mr * sizeof(float);

    if (mr > 256u) {
        heap_scratch = 1;
        v0 = (float *)phase_qtt_cpu_alloc128(v_bytes);
        v1 = (float *)phase_qtt_cpu_alloc128(v_bytes);
        m1 = (float *)phase_qtt_cpu_alloc128(m1_bytes);
        m2 = (float *)phase_qtt_cpu_alloc128(m2_bytes);
        if (!v0 || !v1 || !m1 || !m2) {
            phase_qtt_cpu_free_mem(v0, v_bytes);
            phase_qtt_cpu_free_mem(v1, v_bytes);
            phase_qtt_cpu_free_mem(m1, m1_bytes);
            phase_qtt_cpu_free_mem(m2, m2_bytes);
            return -2;
        }
    }

    const size_t coarse_levels = slot->levels - 3u;
    v0[0] = dyn_gain;
    int use_v0 = 1;
    for (size_t s = 0; s < coarse_levels; ++s) {
        size_t shift = coarse_levels - 1u - s;
        size_t sigma = qtt_octant_at_level(bx, by, bz, shift);
        size_t r_in = slot->ranks[s];
        size_t r_out = slot->ranks[s + 1u];
        const float *core = slot->cores[s];
        const float *src = use_v0 ? v0 : v1;
        float *dst = use_v0 ? v1 : v0;
        memset(dst, 0, r_out * sizeof(float));
        for (size_t a = 0; a < r_in; ++a) {
            float va = src[a];
            const float *row = core + (a * 8u + sigma) * r_out;
            for (size_t b = 0; b < r_out; ++b) {
                dst[b] += va * row[b];
            }
        }
        use_v0 = !use_v0;
    }

    /* Fine level L-3 -> m1[8, r1] */
    const size_t s0 = coarse_levels;
    const size_t r0 = slot->ranks[s0];
    const size_t r1 = slot->ranks[s0 + 1u];
    const float *g0 = slot->cores[s0];
    const float *v_brick = use_v0 ? v0 : v1;
    memset(m1, 0, 8u * r1 * sizeof(float));
    for (size_t a = 0; a < r0; ++a) {
        float va = v_brick[a];
        const float *g_a = g0 + a * 8u * r1;
        for (size_t o0 = 0; o0 < 8u; ++o0) {
            const float *src_row = g_a + o0 * r1;
            float *dst_row = m1 + o0 * r1;
            for (size_t b = 0; b < r1; ++b) {
                dst_row[b] += va * src_row[b];
            }
        }
    }

    /* Fine level L-2 -> m2[64, r2] */
    const size_t s1 = coarse_levels + 1u;
    const size_t r2 = slot->ranks[s1 + 1u];
    const float *g1 = slot->cores[s1];
    memset(m2, 0, 64u * r2 * sizeof(float));
    for (size_t o0 = 0; o0 < 8u; ++o0) {
        const float *m1_row = m1 + o0 * r1;
        float *m2_blk = m2 + o0 * 8u * r2;
        for (size_t a = 0; a < r1; ++a) {
            float va = m1_row[a];
            const float *g_a = g1 + a * 8u * r2;
            for (size_t o1 = 0; o1 < 8u; ++o1) {
                const float *src_row = g_a + o1 * r2;
                float *dst_row = m2_blk + o1 * r2;
                for (size_t b = 0; b < r2; ++b) {
                    dst_row[b] += va * src_row[b];
                }
            }
        }
    }

    /* Fine leaf level L-1 [r2, 8, C] -> 512 Metal-native [lz*64 + ly*8 + lx][C] */
    const size_t s2 = coarse_levels + 2u;
    const float *g2 = slot->cores[s2];
    int overflow_err = 0;
    if (slot->channels == 4u) {
        for (size_t p = 0; p < 64u && !overflow_err; ++p) {
            const float *m2_row = m2 + p * r2;
            float acc[8][4];
            memset(acc, 0, sizeof(acc));
            for (size_t a = 0; a < r2; ++a) {
                float va = m2_row[a];
                const float *g_a = g2 + a * 32u;
                for (size_t o2 = 0; o2 < 8u; ++o2) {
                    const float *go = g_a + o2 * 4u;
                    acc[o2][0] += va * go[0];
                    acc[o2][1] += va * go[1];
                    acc[o2][2] += va * go[2];
                    acc[o2][3] += va * go[3];
                }
            }
            size_t code_base = p * 8u;
            for (size_t o2 = 0; o2 < 8u; ++o2) {
                if (!isfinite(acc[o2][0]) || !isfinite(acc[o2][1]) ||
                    !isfinite(acc[o2][2]) || !isfinite(acc[o2][3])) {
                    overflow_err = 1;
                    break;
                }
                size_t mlin = (size_t)g_fine_morton_to_metal3d[code_base + o2] * 4u;
                out_brick[mlin + 0u] = acc[o2][0];
                out_brick[mlin + 1u] = acc[o2][1];
                out_brick[mlin + 2u] = acc[o2][2];
                out_brick[mlin + 3u] = acc[o2][3];
            }
        }
    } else {
        for (size_t p = 0; p < 64u && !overflow_err; ++p) {
            const float *m2_row = m2 + p * r2;
            float acc[8];
            memset(acc, 0, sizeof(acc));
            for (size_t a = 0; a < r2; ++a) {
                float va = m2_row[a];
                const float *g_a = g2 + a * 8u;
                for (size_t o2 = 0; o2 < 8u; ++o2) {
                    acc[o2] += va * g_a[o2];
                }
            }
            size_t code_base = p * 8u;
            for (size_t o2 = 0; o2 < 8u; ++o2) {
                if (!isfinite(acc[o2])) {
                    overflow_err = 1;
                    break;
                }
                size_t mlin = (size_t)g_fine_morton_to_metal3d[code_base + o2];
                out_brick[mlin] = acc[o2];
            }
        }
    }

    if (heap_scratch) {
        phase_qtt_cpu_free_mem(v0, v_bytes);
        phase_qtt_cpu_free_mem(v1, v_bytes);
        phase_qtt_cpu_free_mem(m1, m1_bytes);
        phase_qtt_cpu_free_mem(m2, m2_bytes);
    }
    if (overflow_err) {
        memset(out_brick, 0, 512u * slot->channels * sizeof(float));
        return -5;
    }
    return 0;
}

/* ============================================================================
 * Public Compression, Metadata & Decompression API
 * ============================================================================ */

int64_t phase_qtt_cpu_compress(
    const float *dense_vol,
    size_t dense_len,
    size_t side,
    size_t channels,
    size_t max_chi,
    double rel_tol
) {
    if (channels != 1u && channels != 4u) return -1;
    if (max_chi == 0 || max_chi > 256u) return -1;
    if (!isfinite(rel_tol) || rel_tol < 0.0) return -1;

    size_t levels = 0;
    size_t tmp_side = side;
    while (tmp_side > 1u && (tmp_side & 1u) == 0u) {
        tmp_side >>= 1;
        levels++;
    }
    if (tmp_side != 1u || levels < PHASE_QTT_MIN_LEVELS || levels > PHASE_QTT_MAX_LEVELS) {
        return -1;
    }

    size_t vox = side * side * side;
    size_t total = vox * channels;
    if (dense_vol != NULL && dense_len < total) {
        return -4;
    }

    pthread_once(&g_lut_once, phase_qtt_init_lut);

    /* Generate canonical physical field if caller passed NULL */
    float *owned_dense = NULL;
    size_t owned_dense_bytes = total * sizeof(float);
    const float *src_vol = dense_vol;
    if (!src_vol) {
        owned_dense = (float *)phase_qtt_cpu_alloc128(owned_dense_bytes);
        if (!owned_dense) return -2;
        phase_qtt_generate_physical_gi(owned_dense, side, channels);
        src_vol = owned_dense;
    }

    /* Validate finite inputs and permute to Octree Morton order in f64 */
    size_t cur_bytes = total * sizeof(double);
    double *cur = (double *)phase_qtt_cpu_alloc128(cur_bytes);
    if (!cur) {
        phase_qtt_cpu_free_mem(owned_dense, owned_dense_bytes);
        return -2;
    }

    double norm_sq = 0.0;
    for (size_t x = 0; x < side; ++x) {
        for (size_t y = 0; y < side; ++y) {
            size_t row_base = (x * side + y) * side;
            for (size_t z = 0; z < side; ++z) {
                size_t src = (row_base + z) * channels;
                size_t dst = qtt_xyz_to_morton(x, y, z, levels) * channels;
                for (size_t c = 0; c < channels; ++c) {
                    float fv = src_vol[src + c];
                    if (!isfinite(fv)) {
                        phase_qtt_cpu_free_mem(cur, cur_bytes);
                        phase_qtt_cpu_free_mem(owned_dense, owned_dense_bytes);
                        return -5;
                    }
                    double dv = (double)fv;
                    norm_sq += dv * dv;
                    cur[dst + c] = dv;
                }
            }
        }
    }
    double norm_f = sqrt(norm_sq);
    if (!isfinite(norm_sq) || !isfinite(norm_f)) {
        phase_qtt_cpu_free_mem(cur, cur_bytes);
        phase_qtt_cpu_free_mem(owned_dense, owned_dense_bytes);
        return -5;
    }
    if (norm_f < 1e-30) norm_f = 1e-30;
    double step_tol = (rel_tol > 0.0) ? (rel_tol * norm_f / sqrt((double)(levels - 1u))) : 0.0;
    if (!isfinite(step_tol)) {
        phase_qtt_cpu_free_mem(cur, cur_bytes);
        phase_qtt_cpu_free_mem(owned_dense, owned_dense_bytes);
        return -5;
    }

    PhaseQttSlot local;
    memset(&local, 0, sizeof(local));
    local.levels = levels;
    local.side = side;
    local.channels = channels;
    local.ranks[0] = 1u;

    double total_trunc_sq = 0.0;
    size_t rem_cols = total;
    size_t r_prev = 1u;
    int err = 0;

    for (size_t s = 0; s + 1u < levels; ++s) {
        size_t m = r_prev * 8u;
        size_t n = rem_cols / 8u;
        size_t k = (m < n) ? m : n;
        size_t r_cap = (max_chi < k) ? max_chi : k;

        size_t u_bytes  = m * r_cap * sizeof(double);
        size_t vs_bytes = r_cap * n * sizeof(double);
        double *u_out  = (double *)phase_qtt_cpu_alloc128(u_bytes);
        double *vs_out = (double *)phase_qtt_cpu_alloc128(vs_bytes);
        if (!u_out || !vs_out) {
            phase_qtt_cpu_free_mem(u_out, u_bytes);
            phase_qtt_cpu_free_mem(vs_out, vs_bytes);
            err = -2;
            break;
        }

        size_t r_out = 0;
        double err_sq = 0.0;
        int rc = phase_qtt_lapack_dsvd_step(cur, m, n, max_chi, step_tol, &r_out, &err_sq, u_out, vs_out);
        if (rc != 0 || r_out == 0) {
            phase_qtt_cpu_free_mem(u_out, u_bytes);
            phase_qtt_cpu_free_mem(vs_out, vs_bytes);
            err = -6;
            break;
        }
        total_trunc_sq += err_sq;

        size_t clen = m * r_out;
        float *core_f32 = (float *)phase_qtt_cpu_alloc128(clen * sizeof(float));
        if (!core_f32) {
            phase_qtt_cpu_free_mem(u_out, u_bytes);
            phase_qtt_cpu_free_mem(vs_out, vs_bytes);
            err = -2;
            break;
        }
        for (size_t i = 0; i < clen; ++i) {
            float cf = (float)u_out[i];
            if (!isfinite(cf)) {
                err = -5;
                break;
            }
            core_f32[i] = cf;
        }
        local.cores[s] = core_f32;
        local.core_lens[s] = clen;
        local.ranks[s + 1u] = r_out;

        phase_qtt_cpu_free_mem(u_out, u_bytes);
        phase_qtt_cpu_free_mem(cur, cur_bytes);
        cur = vs_out;
        cur_bytes = vs_bytes;
        r_prev = r_out;
        rem_cols = n;
        if (err != 0) break;
    }

    if (err == 0) {
        size_t last_len = r_prev * 8u * channels;
        float *last_core = (float *)phase_qtt_cpu_alloc128(last_len * sizeof(float));
        if (!last_core) {
            err = -2;
        } else {
            for (size_t i = 0; i < last_len; ++i) {
                float cf = (float)cur[i];
                if (!isfinite(cf)) {
                    err = -5;
                    break;
                }
                last_core[i] = cf;
            }
            local.cores[levels - 1u] = last_core;
            local.core_lens[levels - 1u] = last_len;
            local.ranks[levels] = channels;
        }
    }
    phase_qtt_cpu_free_mem(cur, cur_bytes);

    if (err != 0) {
        phase_qtt_free_slot_contents(&local);
        phase_qtt_cpu_free_mem(owned_dense, owned_dense_bytes);
        return (int64_t)err;
    }

    size_t max_r = 1u;
    for (size_t s = 0; s < levels; ++s) {
        if (local.ranks[s] > max_r) max_r = local.ranks[s];
    }
    local.max_spatial_rank = max_r;
    local.tt_bound_rel = sqrt(total_trunc_sq) / norm_f;

    /* Compute exact whole-volume RMSE via our zero-alloc brick decompressor */
    float brick_buf[512u * 4u];
    size_t bricks_per_side = side >> 3;
    double sse = 0.0;
    int rmse_err = 0;
    for (size_t bx = 0; bx < bricks_per_side && rmse_err == 0; ++bx) {
        for (size_t by = 0; by < bricks_per_side && rmse_err == 0; ++by) {
            for (size_t bz = 0; bz < bricks_per_side; ++bz) {
                int32_t drc = phase_qtt_decompress_brick_impl(&local, bx, by, bz, 1.0f, brick_buf, 512u * channels);
                if (drc != 0) {
                    rmse_err = drc;
                    break;
                }
                for (size_t lx = 0; lx < 8u; ++lx) {
                    size_t gx = bx * 8u + lx;
                    for (size_t ly = 0; ly < 8u; ++ly) {
                        size_t gy = by * 8u + ly;
                        size_t row_base = (gx * side + gy) * side;
                        for (size_t lz = 0; lz < 8u; ++lz) {
                            size_t gz = bz * 8u + lz;
                            size_t bsrc = (lz * 64u + ly * 8u + lx) * channels;
                            size_t dsrc = (row_base + gz) * channels;
                            for (size_t c = 0; c < channels; ++c) {
                                float bv = brick_buf[bsrc + c];
                                if (!isfinite(bv)) {
                                    rmse_err = -5;
                                    break;
                                }
                                double d = (double)bv - (double)src_vol[dsrc + c];
                                sse += d * d;
                            }
                            if (rmse_err != 0) break;
                        }
                        if (rmse_err != 0) break;
                    }
                    if (rmse_err != 0) break;
                }
            }
        }
    }
    phase_qtt_cpu_free_mem(owned_dense, owned_dense_bytes);
    if (rmse_err != 0 || !isfinite(sse)) {
        phase_qtt_free_slot_contents(&local);
        return (int64_t)(rmse_err != 0 ? rmse_err : -5);
    }
    local.rmse = sqrt(sse / (double)total);
    if (!isfinite(local.rmse)) {
        phase_qtt_free_slot_contents(&local);
        return -5;
    }
    local.content_version = 1ULL;

    /* Insert into handle table under write lock */
    int64_t out_handle = -7;
    pthread_rwlock_wrlock(&g_qtt_lock);
    for (size_t i = 0; i < PHASE_QTT_MAX_HANDLES; ++i) {
        if (!g_qtt_slots[i].in_use) {
            uint64_t gen = g_qtt_slots[i].generation;
            if (gen == 0ULL) gen = 1ULL;
            local.in_use = 1;
            local.generation = gen;
            g_qtt_slots[i] = local;
            out_handle = qtt_encode_handle(i, gen);
            break;
        }
    }
    pthread_rwlock_unlock(&g_qtt_lock);

    if (out_handle < 0) {
        phase_qtt_free_slot_contents(&local);
    }
    return out_handle;
}

int64_t phase_qtt_cpu_compress_l1sh(
    const float *dense_vol,
    size_t dense_len,
    size_t side,
    size_t max_chi,
    double rel_tol
) {
    return phase_qtt_cpu_compress(dense_vol, dense_len, side, 4u, max_chi, rel_tol);
}

int64_t phase_qtt_cpu_side(int64_t handle) {
    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    int64_t res = s ? (int64_t)s->side : -1;
    pthread_rwlock_unlock(&g_qtt_lock);
    return res;
}

int64_t phase_qtt_cpu_channels(int64_t handle) {
    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    int64_t res = s ? (int64_t)s->channels : -1;
    pthread_rwlock_unlock(&g_qtt_lock);
    return res;
}

int64_t phase_qtt_cpu_compressed_bytes(int64_t handle) {
    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    int64_t bytes = -1;
    if (s) {
        size_t b = (s->levels + 1u) * sizeof(size_t) + 2u * sizeof(size_t);
        for (size_t i = 0; i < s->levels; ++i) {
            b += s->core_lens[i] * sizeof(float);
        }
        bytes = (int64_t)b;
    }
    pthread_rwlock_unlock(&g_qtt_lock);
    return bytes;
}

int64_t phase_qtt_cpu_dense_bytes(int64_t handle) {
    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    int64_t bytes = s ? (int64_t)(s->side * s->side * s->side * s->channels * sizeof(float)) : -1;
    pthread_rwlock_unlock(&g_qtt_lock);
    return bytes;
}

double phase_qtt_cpu_rmse(int64_t handle) {
    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    double r = s ? s->rmse : NAN;
    pthread_rwlock_unlock(&g_qtt_lock);
    return r;
}

int64_t phase_qtt_cpu_max_rank(int64_t handle) {
    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    int64_t r = s ? (int64_t)s->max_spatial_rank : -1;
    pthread_rwlock_unlock(&g_qtt_lock);
    return r;
}

int32_t phase_qtt_cpu_free(int64_t handle) {
    size_t slot_idx = 0;
    pthread_rwlock_wrlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    if (!s) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return -1;
    }
    slot_idx = (size_t)(s - g_qtt_slots);
    phase_qtt_free_slot_contents(s);
    pthread_rwlock_unlock(&g_qtt_lock);

    /* Notify GPU backend OUTSIDE g_qtt_lock to keep lock order acyclic (g_qtt_gpu_mu -> g_qtt_lock) */
    phase_qtt_free_hook_fn hook = atomic_load_explicit(&g_qtt_gpu_free_hook, memory_order_acquire);
    if (hook) {
        hook(handle, slot_idx);
    }
    return 0;
}

int32_t phase_qtt_cpu_query_meta(
    int64_t handle,
    size_t *out_side,
    size_t *out_channels,
    uint64_t *out_content_version,
    size_t *out_slot_idx
) {
    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    if (!s) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return -1;
    }
    if (out_side) *out_side = s->side;
    if (out_channels) *out_channels = s->channels;
    if (out_content_version) *out_content_version = s->content_version;
    if (out_slot_idx) *out_slot_idx = (size_t)(s - g_qtt_slots);
    pthread_rwlock_unlock(&g_qtt_lock);
    return 0;
}

int32_t phase_qtt_cpu_snapshot_bricks_rgba(
    int64_t handle,
    int full_volume,
    uint64_t expected_version,
    const int32_t *brick_coords_xyz,
    size_t n_bricks,
    float dyn_gain,
    float *out_stage_rgba,
    size_t out_stage_floats,
    uint64_t *out_content_version
) {
    if (!out_stage_rgba || !isfinite(dyn_gain)) return -5;
    if (n_bricks > 0 && !brick_coords_xyz) return -1;

    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    if (!s) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return -1;
    }
    if (!full_volume && s->content_version != expected_version) {
        if (out_content_version) *out_content_version = s->content_version;
        pthread_rwlock_unlock(&g_qtt_lock);
        return 1; /* Content mutated (e.g. concurrent AD); caller must refresh full texture */
    }

    const size_t bps = s->side >> 3;
    const size_t total_vol_bricks = bps * bps * bps;
    const size_t req_bricks = full_volume ? total_vol_bricks : n_bricks;
    if (out_stage_floats < req_bricks * 512u * 4u) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return -4;
    }

    float scalar_tmp[512];
    int32_t rc = 0;

    if (full_volume) {
        const float base_gain = (n_bricks == 0) ? dyn_gain : 1.0f;
        size_t b_idx = 0;
        for (size_t bx = 0; bx < bps && rc == 0; ++bx) {
            for (size_t by = 0; by < bps && rc == 0; ++by) {
                for (size_t bz = 0; bz < bps; ++bz) {
                    float *dst = out_stage_rgba + b_idx * (512u * 4u);
                    if (s->channels == 4u) {
                        rc = phase_qtt_decompress_brick_impl(s, bx, by, bz, base_gain, dst, 512u * 4u);
                    } else {
                        rc = phase_qtt_decompress_brick_impl(s, bx, by, bz, base_gain, scalar_tmp, 512u);
                        if (rc == 0) {
                            for (size_t v = 0; v < 512u; ++v) {
                                dst[v * 4u + 0u] = scalar_tmp[v];
                                dst[v * 4u + 1u] = 0.0f;
                                dst[v * 4u + 2u] = 0.0f;
                                dst[v * 4u + 3u] = 1.0f;
                            }
                        }
                    }
                    if (rc != 0) break;
                    b_idx++;
                }
            }
        }
        /* Apply explicit dirty-brick gain overrides inside the same atomic snapshot */
        if (rc == 0 && n_bricks > 0) {
            for (size_t b = 0; b < n_bricks; ++b) {
                int32_t ibx = brick_coords_xyz[b * 3u + 0u];
                int32_t iby = brick_coords_xyz[b * 3u + 1u];
                int32_t ibz = brick_coords_xyz[b * 3u + 2u];
                if (ibx < 0 || iby < 0 || ibz < 0 ||
                    (size_t)ibx >= bps || (size_t)iby >= bps || (size_t)ibz >= bps) {
                    rc = -3;
                    break;
                }
                size_t bx = (size_t)ibx, by = (size_t)iby, bz = (size_t)ibz;
                size_t idx = (bx * bps + by) * bps + bz;
                float *dst = out_stage_rgba + idx * (512u * 4u);
                if (s->channels == 4u) {
                    rc = phase_qtt_decompress_brick_impl(s, bx, by, bz, dyn_gain, dst, 512u * 4u);
                } else {
                    rc = phase_qtt_decompress_brick_impl(s, bx, by, bz, dyn_gain, scalar_tmp, 512u);
                    if (rc == 0) {
                        for (size_t v = 0; v < 512u; ++v) {
                            dst[v * 4u + 0u] = scalar_tmp[v];
                            dst[v * 4u + 1u] = 0.0f;
                            dst[v * 4u + 2u] = 0.0f;
                            dst[v * 4u + 3u] = 1.0f;
                        }
                    }
                }
                if (rc != 0) break;
            }
        }
    } else {
        for (size_t b = 0; b < n_bricks; ++b) {
            int32_t ibx = brick_coords_xyz[b * 3u + 0u];
            int32_t iby = brick_coords_xyz[b * 3u + 1u];
            int32_t ibz = brick_coords_xyz[b * 3u + 2u];
            if (ibx < 0 || iby < 0 || ibz < 0 ||
                (size_t)ibx >= bps || (size_t)iby >= bps || (size_t)ibz >= bps) {
                rc = -3;
                break;
            }
            size_t bx = (size_t)ibx, by = (size_t)iby, bz = (size_t)ibz;
            float *dst = out_stage_rgba + b * (512u * 4u);
            if (s->channels == 4u) {
                rc = phase_qtt_decompress_brick_impl(s, bx, by, bz, dyn_gain, dst, 512u * 4u);
            } else {
                rc = phase_qtt_decompress_brick_impl(s, bx, by, bz, dyn_gain, scalar_tmp, 512u);
                if (rc == 0) {
                    for (size_t v = 0; v < 512u; ++v) {
                        dst[v * 4u + 0u] = scalar_tmp[v];
                        dst[v * 4u + 1u] = 0.0f;
                        dst[v * 4u + 2u] = 0.0f;
                        dst[v * 4u + 3u] = 1.0f;
                    }
                }
            }
            if (rc != 0) break;
        }
    }

    if (rc == 0 && out_content_version) {
        *out_content_version = s->content_version;
    }
    pthread_rwlock_unlock(&g_qtt_lock);
    return rc;
}

int32_t phase_qtt_cpu_decompress_brick(
    int64_t handle,
    size_t bx,
    size_t by,
    size_t bz,
    float dyn_gain,
    float *out_brick,
    size_t out_len
) {
    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *s = qtt_get_slot_locked(handle);
    if (!s) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return -1;
    }
    int32_t rc = phase_qtt_decompress_brick_impl(s, bx, by, bz, dyn_gain, out_brick, out_len);
    pthread_rwlock_unlock(&g_qtt_lock);
    return rc;
}

float phase_qtt_cpu_eval_voxel(
    int64_t handle,
    size_t x,
    size_t y,
    size_t z,
    size_t channel
) {
    pthread_rwlock_rdlock(&g_qtt_lock);
    PhaseQttSlot *slot = qtt_get_slot_locked(handle);
    if (!slot || x >= slot->side || y >= slot->side || z >= slot->side || channel >= slot->channels) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return NAN;
    }

    size_t mr = slot->max_spatial_rank;
    if (slot->channels > mr) mr = slot->channels;
    float stack_v0[256];
    float stack_v1[256];
    float *v0 = stack_v0;
    float *v1 = stack_v1;
    int heap = 0;
    size_t v_bytes = mr * sizeof(float);
    if (mr > 256u) {
        heap = 1;
        v0 = (float *)phase_qtt_cpu_alloc128(v_bytes);
        v1 = (float *)phase_qtt_cpu_alloc128(v_bytes);
        if (!v0 || !v1) {
            phase_qtt_cpu_free_mem(v0, v_bytes);
            phase_qtt_cpu_free_mem(v1, v_bytes);
            pthread_rwlock_unlock(&g_qtt_lock);
            return NAN;
        }
    }

    v0[0] = 1.0f;
    int use_v0 = 1;
    for (size_t s = 0; s < slot->levels; ++s) {
        size_t r_in = slot->ranks[s];
        size_t r_out = slot->ranks[s + 1u];
        size_t sigma = qtt_octant_at_level(x, y, z, slot->levels - 1u - s);
        const float *core = slot->cores[s];
        const float *src = use_v0 ? v0 : v1;
        float *dst = use_v0 ? v1 : v0;
        memset(dst, 0, r_out * sizeof(float));
        for (size_t a = 0; a < r_in; ++a) {
            float va = src[a];
            const float *row = core + (a * 8u + sigma) * r_out;
            for (size_t b = 0; b < r_out; ++b) {
                dst[b] += va * row[b];
            }
        }
        use_v0 = !use_v0;
    }

    float out_val = (use_v0 ? v0 : v1)[channel];
    if (heap) {
        phase_qtt_cpu_free_mem(v0, v_bytes);
        phase_qtt_cpu_free_mem(v1, v_bytes);
    }
    pthread_rwlock_unlock(&g_qtt_lock);
    return out_val;
}

/* ============================================================================
 * Reverse-Mode AD Directly on Compressed QTT Cores + Decoupled AdamW
 * ============================================================================ */

static double phase_qtt_forward_backward_locked(
    PhaseQttSlot *slot,
    const int32_t *probe_xyz,
    const float *targets,
    size_t n_probes
) {
    if (phase_qtt_ensure_ad_locked(slot) != 0) return NAN;

    for (size_t s = 0; s < slot->levels; ++s) {
        memset(slot->ad_grads[s], 0, slot->core_lens[s] * sizeof(float));
    }
    if (n_probes == 0) return 0.0;

    const size_t C = slot->channels;
    const size_t L = slot->levels;
    const float inv_pc = 1.0f / (float)(n_probes * C);
    double loss_sum = 0.0;

    for (size_t p = 0; p < n_probes; ++p) {
        int32_t ix = probe_xyz[p * 3u + 0u];
        int32_t iy = probe_xyz[p * 3u + 1u];
        int32_t iz = probe_xyz[p * 3u + 2u];
        if (ix < 0 || iy < 0 || iz < 0 ||
            (size_t)ix >= slot->side || (size_t)iy >= slot->side || (size_t)iz >= slot->side) {
            return NAN;
        }
        size_t px = (size_t)ix;
        size_t py = (size_t)iy;
        size_t pz = (size_t)iz;

        /* Forward pass: populate prefix tape L_0 .. L_L */
        slot->ad_prefix[0][0] = 1.0f;
        for (size_t s = 0; s < L; ++s) {
            size_t r_in = slot->ranks[s];
            size_t r_out = slot->ranks[s + 1u];
            size_t sigma = qtt_octant_at_level(px, py, pz, L - 1u - s);
            const float *core = slot->cores[s];
            const float *src = slot->ad_prefix[s];
            float *dst = slot->ad_prefix[s + 1u];
            memset(dst, 0, r_out * sizeof(float));
            for (size_t a = 0; a < r_in; ++a) {
                float va = src[a];
                const float *row = core + (a * 8u + sigma) * r_out;
                for (size_t b = 0; b < r_out; ++b) {
                    dst[b] += va * row[b];
                }
            }
        }

        const float *y_hat = slot->ad_prefix[L];
        for (size_t c = 0; c < C; ++c) {
            float tc = targets[p * C + c];
            if (!isfinite(tc) || !isfinite(y_hat[c])) return NAN;
            float diff = y_hat[c] - tc;
            if (!isfinite(diff)) return NAN;
            loss_sum += 0.5 * (double)diff * (double)diff;
            if (!isfinite(loss_sum)) return NAN;
            slot->ad_r_next[c] = diff * inv_pc;
        }

        /* Reverse sweep s = L-1 .. 0 */
        for (size_t s = L; s-- > 0;) {
            size_t r_in = slot->ranks[s];
            size_t r_out = slot->ranks[s + 1u];
            size_t sigma = qtt_octant_at_level(px, py, pz, L - 1u - s);
            const float *core = slot->cores[s];
            float *grad = slot->ad_grads[s];
            const float *l_s = slot->ad_prefix[s];
            const float *r_s1 = slot->ad_r_next;

            for (size_t a = 0; a < r_in; ++a) {
                float la = l_s[a];
                size_t off = (a * 8u + sigma) * r_out;
                float acc = 0.0f;
                for (size_t b = 0; b < r_out; ++b) {
                    float rb = r_s1[b];
                    grad[off + b] += la * rb;
                    acc += core[off + b] * rb;
                }
                slot->ad_r_cur[a] = acc;
            }
            memcpy(slot->ad_r_next, slot->ad_r_cur, r_in * sizeof(float));
        }
    }

    return loss_sum / (double)(n_probes * C);
}

double phase_qtt_cpu_ad_step(
    int64_t handle,
    const int32_t *probe_xyz,
    const float *targets,
    size_t n_probes,
    float lr,
    float weight_decay,
    size_t trainable_cores
) {
    if (!probe_xyz || !targets) return NAN;
    if (!isfinite(lr) || lr < 0.0f || !isfinite(weight_decay) || weight_decay < 0.0f) return NAN;

    pthread_rwlock_wrlock(&g_qtt_lock);
    PhaseQttSlot *slot = qtt_get_slot_locked(handle);
    if (!slot) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return NAN;
    }

    double loss = phase_qtt_forward_backward_locked(slot, probe_xyz, targets, n_probes);
    if (!isfinite(loss)) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return NAN;
    }

    if (lr > 0.0f && n_probes > 0) {
        size_t active = (trainable_cores == 0 || trainable_cores > slot->levels)
            ? slot->levels
            : trainable_cores;

        /* Verify all gradients and proposed AdamW updates are finite BEFORE mutating any core */
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps   = 1e-8f;
        uint32_t next_t = slot->ad_step_t + 1u;
        float bc1 = 1.0f - powf(beta1, (float)next_t);
        float bc2 = 1.0f - powf(beta2, (float)next_t);
        float step_size = lr / bc1;
        float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);
        if (!isfinite(step_size) || !isfinite(inv_sqrt_bc2) || !isfinite(lr * weight_decay)) {
            pthread_rwlock_unlock(&g_qtt_lock);
            return NAN;
        }
        for (size_t s = 0; s < active; ++s) {
            const float *core = slot->cores[s];
            const float *grad = slot->ad_grads[s];
            const float *m = slot->ad_m1[s];
            const float *v = slot->ad_v1[s];
            size_t n = slot->core_lens[s];
            for (size_t i = 0; i < n; ++i) {
                float g = grad[i];
                if (!isfinite(g)) {
                    pthread_rwlock_unlock(&g_qtt_lock);
                    return NAN;
                }
                float mi = beta1 * m[i] + (1.0f - beta1) * g;
                float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
                float denom = sqrtf(vi) * inv_sqrt_bc2 + eps;
                float new_w = core[i] * (1.0f - lr * weight_decay) - step_size * (mi / denom);
                if (!isfinite(mi) || !isfinite(vi) || !isfinite(new_w)) {
                    pthread_rwlock_unlock(&g_qtt_lock);
                    return NAN;
                }
            }
        }

        slot->ad_step_t = next_t;
        for (size_t s = 0; s < active; ++s) {
            float *core = slot->cores[s];
            const float *grad = slot->ad_grads[s];
            float *m = slot->ad_m1[s];
            float *v = slot->ad_v1[s];
            size_t n = slot->core_lens[s];
            for (size_t i = 0; i < n; ++i) {
                float g = grad[i];
                float mi = beta1 * m[i] + (1.0f - beta1) * g;
                float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
                m[i] = mi;
                v[i] = vi;
                float denom = sqrtf(vi) * inv_sqrt_bc2 + eps;
                core[i] = core[i] * (1.0f - lr * weight_decay) - step_size * (mi / denom);
            }
        }
        /* Cores were mutated: invalidate stale pre-AD compression RMSE and bump content version */
        slot->rmse = NAN;
        slot->content_version += 1ULL;
    }

    pthread_rwlock_unlock(&g_qtt_lock);
    return loss;
}

static double phase_qtt_eval_loss_f64_perturbed_locked(
    const PhaseQttSlot *slot,
    const int32_t *probe_xyz,
    const float *targets,
    size_t n_probes,
    size_t pert_s,
    size_t pert_idx,
    double delta
) {
    size_t r_cap = slot->max_spatial_rank;
    if (slot->channels > r_cap) r_cap = slot->channels;
    size_t vb = r_cap * sizeof(double);
    double *v0 = (double *)phase_qtt_cpu_alloc128(vb);
    double *v1 = (double *)phase_qtt_cpu_alloc128(vb);
    if (!v0 || !v1) {
        phase_qtt_cpu_free_mem(v0, vb);
        phase_qtt_cpu_free_mem(v1, vb);
        return NAN;
    }

    const size_t C = slot->channels;
    const size_t L = slot->levels;
    double sum = 0.0;
    for (size_t p = 0; p < n_probes; ++p) {
        size_t px = (size_t)probe_xyz[p * 3u + 0u];
        size_t py = (size_t)probe_xyz[p * 3u + 1u];
        size_t pz = (size_t)probe_xyz[p * 3u + 2u];
        v0[0] = 1.0;
        int use_v0 = 1;
        for (size_t s = 0; s < L; ++s) {
            size_t r_in = slot->ranks[s];
            size_t r_out = slot->ranks[s + 1u];
            size_t sigma = qtt_octant_at_level(px, py, pz, L - 1u - s);
            const float *core = slot->cores[s];
            const double *src = use_v0 ? v0 : v1;
            double *dst = use_v0 ? v1 : v0;
            memset(dst, 0, r_out * sizeof(double));
            for (size_t a = 0; a < r_in; ++a) {
                double va = src[a];
                size_t off = (a * 8u + sigma) * r_out;
                for (size_t b = 0; b < r_out; ++b) {
                    double w = (double)core[off + b];
                    if (s == pert_s && (off + b) == pert_idx) {
                        w += delta;
                    }
                    dst[b] += va * w;
                }
            }
            use_v0 = !use_v0;
        }
        const double *y = use_v0 ? v0 : v1;
        for (size_t c = 0; c < C; ++c) {
            double d = y[c] - (double)targets[p * C + c];
            sum += 0.5 * d * d;
        }
    }

    phase_qtt_cpu_free_mem(v0, vb);
    phase_qtt_cpu_free_mem(v1, vb);
    return sum / (double)(n_probes * C);
}

double phase_qtt_cpu_ad_verify_fd(
    int64_t handle,
    const int32_t *probe_xyz,
    const float *targets,
    size_t n_probes,
    size_t samples_per_core
) {
    if (!probe_xyz || !targets || n_probes == 0) return NAN;
    if (samples_per_core == 0) samples_per_core = 8u;

    pthread_rwlock_wrlock(&g_qtt_lock);
    PhaseQttSlot *slot = qtt_get_slot_locked(handle);
    if (!slot) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return NAN;
    }

    double loss = phase_qtt_forward_backward_locked(slot, probe_xyz, targets, n_probes);
    if (isnan(loss)) {
        pthread_rwlock_unlock(&g_qtt_lock);
        return NAN;
    }

    const double h = 1e-5;
    double max_err = 0.0;
    for (size_t s = 0; s < slot->levels; ++s) {
        size_t len = slot->core_lens[s];
        size_t step = (len > samples_per_core) ? (len / samples_per_core) : 1u;
        size_t tested = 0;
        for (size_t idx = 0; idx < len && tested < samples_per_core; idx += step, ++tested) {
            double lp = phase_qtt_eval_loss_f64_perturbed_locked(slot, probe_xyz, targets, n_probes, s, idx, +h);
            double lm = phase_qtt_eval_loss_f64_perturbed_locked(slot, probe_xyz, targets, n_probes, s, idx, -h);
            if (isnan(lp) || isnan(lm)) {
                pthread_rwlock_unlock(&g_qtt_lock);
                return NAN;
            }
            double fd = (lp - lm) / (2.0 * h);
            double ad = (double)slot->ad_grads[s][idx];
            double err = fabs(fd - ad);
            if (err > max_err) max_err = err;
        }
    }

    pthread_rwlock_unlock(&g_qtt_lock);
    return max_err;
}
