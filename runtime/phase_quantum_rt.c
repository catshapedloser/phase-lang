#define _POSIX_C_SOURCE 200809L
#include "phase_quantum_rt.h"
#include "phase_rt.h"

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__x86_64__) && defined(__SSE2__)
#include <immintrin.h>
typedef __m128d float64x2_t;
static inline float64x2_t vld1q_f64(const double *p) { return _mm_loadu_pd(p); }
static inline void vst1q_f64(double *p, float64x2_t v) { _mm_storeu_pd(p, v); }
static inline float64x2_t vdupq_n_f64(double x) { return _mm_set1_pd(x); }
static inline float64x2_t vnegq_f64(float64x2_t v) { return _mm_xor_pd(v, _mm_set1_pd(-0.0)); }
#else
typedef struct { double v[2]; } float64x2_t;
static inline float64x2_t vld1q_f64(const double *p) { float64x2_t r = {{ p[0], p[1] }}; return r; }
static inline void vst1q_f64(double *p, float64x2_t x) { p[0] = x.v[0]; p[1] = x.v[1]; }
static inline float64x2_t vdupq_n_f64(double x) { float64x2_t r = {{ x, x }}; return r; }
static inline float64x2_t vnegq_f64(float64x2_t x) { float64x2_t r = {{ -x.v[0], -x.v[1] }}; return r; }
#endif

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
static inline void phase_quantum_dispatch_apply(size_t count, void *ctx, void (*fn)(void *, size_t)) {
    dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ctx, fn);
}
#else
static inline void phase_quantum_dispatch_apply(size_t count, void *ctx, void (*fn)(void *, size_t)) {
    phase_par_for(count, ctx, fn);
}
#endif
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Part 1: Dense Statevector V4 Fused-Permutation + ARMv8.3 FCMA Engine
 * ========================================================================= */

typedef struct {
    double re;
    double im;
} phase_c64_t;

typedef struct {
    double u[8]; /* [u00.re, u00.im, u01.re, u01.im, u10.re, u10.im, u11.re, u11.im] */
} phase_mat2_t;

static inline phase_c64_t c64_add(phase_c64_t a, phase_c64_t b) {
    phase_c64_t r = { a.re + b.re, a.im + b.im };
    return r;
}

static inline phase_c64_t c64_mul(phase_c64_t a, phase_c64_t b) {
    phase_c64_t r = { a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re };
    return r;
}

static inline phase_mat2_t mat2_mul(phase_mat2_t a, phase_mat2_t b) {
    phase_c64_t a00 = { a.u[0], a.u[1] }, a01 = { a.u[2], a.u[3] };
    phase_c64_t a10 = { a.u[4], a.u[5] }, a11 = { a.u[6], a.u[7] };
    phase_c64_t b00 = { b.u[0], b.u[1] }, b01 = { b.u[2], b.u[3] };
    phase_c64_t b10 = { b.u[4], b.u[5] }, b11 = { b.u[6], b.u[7] };
    phase_c64_t c00 = c64_add(c64_mul(a00, b00), c64_mul(a01, b10));
    phase_c64_t c01 = c64_add(c64_mul(a00, b01), c64_mul(a01, b11));
    phase_c64_t c10 = c64_add(c64_mul(a10, b00), c64_mul(a11, b10));
    phase_c64_t c11 = c64_add(c64_mul(a10, b01), c64_mul(a11, b11));
    phase_mat2_t out = { { c00.re, c00.im, c01.re, c01.im, c10.re, c10.im, c11.re, c11.im } };
    return out;
}

static inline phase_mat2_t mat2_h(void) {
    const double s = 0.70710678118654752440;
    phase_mat2_t out = { { s, 0.0, s, 0.0, s, 0.0, -s, 0.0 } };
    return out;
}

static inline phase_mat2_t mat2_fuse_ry_rz_rx(double ty, double tz, double tx, int prepend_h) {
    double cy = cos(0.5 * ty), sy = sin(0.5 * ty);
    double cz = cos(0.5 * tz), sz = sin(0.5 * tz);
    double cx = cos(0.5 * tx), sx = sin(0.5 * tx);

    phase_mat2_t m = { { cy, 0.0, -sy, 0.0, sy, 0.0, cy, 0.0 } };
    if (prepend_h) {
        m = mat2_mul(m, mat2_h());
    }
    phase_mat2_t rz = { { cz, -sz, 0.0, 0.0, 0.0, 0.0, cz, sz } };
    phase_mat2_t rx = { { cx, 0.0, 0.0, -sx, 0.0, -sx, cx, 0.0 } };
    m = mat2_mul(rz, m);
    return mat2_mul(rx, m);
}

#if defined(__ARM_FEATURE_COMPLEX)
#define PHASE_FCMA_STEP(acc, u, a) vcmlaq_rot90_f64(vcmlaq_f64((acc), (u), (a)), (u), (a))
#elif defined(__x86_64__) && defined(__SSE3__) && defined(__FMA__)
static inline float64x2_t phase_cmul_add_f64(float64x2_t acc, float64x2_t u, float64x2_t a) {
    __m128d u_re = _mm_movedup_pd(u);
    __m128d u_im = _mm_unpackhi_pd(u, u);
    __m128d a_sw = _mm_shuffle_pd(a, a, 1);
    __m128d prod = _mm_fmaddsub_pd(u_re, a, _mm_mul_pd(u_im, a_sw));
    return _mm_add_pd(acc, prod);
}
#define PHASE_FCMA_STEP(acc, u, a) phase_cmul_add_f64((acc), (u), (a))
#elif defined(__x86_64__) && defined(__SSE3__)
static inline float64x2_t phase_cmul_add_f64(float64x2_t acc, float64x2_t u, float64x2_t a) {
    __m128d u_re = _mm_movedup_pd(u);
    __m128d u_im = _mm_unpackhi_pd(u, u);
    __m128d a_sw = _mm_shuffle_pd(a, a, 1);
    __m128d prod = _mm_addsub_pd(_mm_mul_pd(u_re, a), _mm_mul_pd(u_im, a_sw));
    return _mm_add_pd(acc, prod);
}
#define PHASE_FCMA_STEP(acc, u, a) phase_cmul_add_f64((acc), (u), (a))
#elif defined(__aarch64__) || defined(__ARM_NEON)
static inline float64x2_t phase_cmul_add_f64(float64x2_t acc, float64x2_t u, float64x2_t a) {
    double ur = vgetq_lane_f64(u, 0);
    double ui = vgetq_lane_f64(u, 1);
    double ar = vgetq_lane_f64(a, 0);
    double ai = vgetq_lane_f64(a, 1);
    double cr = vgetq_lane_f64(acc, 0) + (ur * ar - ui * ai);
    double ci = vgetq_lane_f64(acc, 1) + (ur * ai + ui * ar);
    float64x2_t res = { cr, ci };
    return res;
}
#define PHASE_FCMA_STEP(acc, u, a) phase_cmul_add_f64((acc), (u), (a))
#else
static inline float64x2_t phase_cmul_add_f64(float64x2_t acc, float64x2_t u, float64x2_t a) {
    double cr = acc.v[0] + (u.v[0] * a.v[0] - u.v[1] * a.v[1]);
    double ci = acc.v[1] + (u.v[0] * a.v[1] + u.v[1] * a.v[0]);
    float64x2_t res = {{ cr, ci }};
    return res;
}
#define PHASE_FCMA_STEP(acc, u, a) phase_cmul_add_f64((acc), (u), (a))
#endif

static inline void fcma_apply_u2_block(double *restrict blk, size_t len, uint32_t q, phase_mat2_t m) {
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    const float64x2_t u00 = vld1q_f64(m.u + 0);
    const float64x2_t u01 = vld1q_f64(m.u + 2);
    const float64x2_t u10 = vld1q_f64(m.u + 4);
    const float64x2_t u11 = vld1q_f64(m.u + 6);
    const float64x2_t zero = vdupq_n_f64(0.0);

    for (size_t base = 0; base < len; base += stride) {
        double *restrict p0 = blk + 2u * base;
        double *restrict p1 = blk + 2u * (base + step);
        for (size_t off = 0; off < step; ++off) {
            float64x2_t a0 = vld1q_f64(p0 + 2u * off);
            float64x2_t a1 = vld1q_f64(p1 + 2u * off);

            float64x2_t o0 = PHASE_FCMA_STEP(zero, u00, a0);
            o0 = PHASE_FCMA_STEP(o0, u01, a1);

            float64x2_t o1 = PHASE_FCMA_STEP(zero, u10, a0);
            o1 = PHASE_FCMA_STEP(o1, u11, a1);

            vst1q_f64(p0 + 2u * off, o0);
            vst1q_f64(p1 + 2u * off, o1);
        }
    }
}

static inline void neon_apply_cnot_adj_block(double *restrict blk, size_t len, uint32_t q) {
    const size_t lo_step = (size_t)1u << q;
    const size_t hi_step = lo_step << 1u;
    const size_t hi_stride = hi_step << 1u;
    for (size_t base = 0; base < len; base += hi_stride) {
        double *restrict p0 = blk + 2u * (base + lo_step);
        double *restrict p1 = blk + 2u * (base + lo_step + hi_step);
        for (size_t off = 0; off < lo_step; ++off) {
            float64x2_t v0 = vld1q_f64(p0 + 2u * off);
            float64x2_t v1 = vld1q_f64(p1 + 2u * off);
            vst1q_f64(p0 + 2u * off, v1);
            vst1q_f64(p1 + 2u * off, v0);
        }
    }
}

static inline void fcma_load_and_apply_q0_u2(
    const double *restrict src_row,
    double *restrict dst_row,
    size_t len,
    phase_mat2_t m
) {
    const float64x2_t u00 = vld1q_f64(m.u + 0);
    const float64x2_t u01 = vld1q_f64(m.u + 2);
    const float64x2_t u10 = vld1q_f64(m.u + 4);
    const float64x2_t u11 = vld1q_f64(m.u + 6);
    const float64x2_t zero = vdupq_n_f64(0.0);

    size_t base = 0;
    for (; base + 4u <= len; base += 4u) {
        const double *restrict sp = src_row + 2u * base;
        double *restrict dp = dst_row + 2u * base;
        float64x2_t a0 = vld1q_f64(sp + 0);
        float64x2_t a1 = vld1q_f64(sp + 2);
        float64x2_t b0 = vld1q_f64(sp + 4);
        float64x2_t b1 = vld1q_f64(sp + 6);

#if defined(__ARM_FEATURE_COMPLEX)
        float64x2_t o0 = vcmlaq_f64(zero, u00, a0);
        float64x2_t o1 = vcmlaq_f64(zero, u10, a0);
        float64x2_t r0 = vcmlaq_f64(zero, u00, b0);
        float64x2_t r1 = vcmlaq_f64(zero, u10, b0);

        o0 = vcmlaq_rot90_f64(o0, u00, a0);
        o1 = vcmlaq_rot90_f64(o1, u10, a0);
        r0 = vcmlaq_rot90_f64(r0, u00, b0);
        r1 = vcmlaq_rot90_f64(r1, u10, b0);

        o0 = vcmlaq_f64(o0, u01, a1);
        o1 = vcmlaq_f64(o1, u11, a1);
        r0 = vcmlaq_f64(r0, u01, b1);
        r1 = vcmlaq_f64(r1, u11, b1);

        o0 = vcmlaq_rot90_f64(o0, u01, a1);
        o1 = vcmlaq_rot90_f64(o1, u11, a1);
        r0 = vcmlaq_rot90_f64(r0, u01, b1);
        r1 = vcmlaq_rot90_f64(r1, u11, b1);
#else
        float64x2_t o0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, a0), u01, a1);
        float64x2_t o1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, a0), u11, a1);
        float64x2_t r0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, b0), u01, b1);
        float64x2_t r1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, b0), u11, b1);
#endif

        vst1q_f64(dp + 0, o0);
        vst1q_f64(dp + 2, o1);
        vst1q_f64(dp + 4, r0);
        vst1q_f64(dp + 6, r1);
    }
    for (; base + 2u <= len; base += 2u) {
        const double *restrict sp = src_row + 2u * base;
        double *restrict dp = dst_row + 2u * base;
        float64x2_t a0 = vld1q_f64(sp + 0);
        float64x2_t a1 = vld1q_f64(sp + 2);
        float64x2_t o0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, a0), u01, a1);
        float64x2_t o1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, a0), u11, a1);
        vst1q_f64(dp + 0, o0);
        vst1q_f64(dp + 2, o1);
    }
}

static inline void fcma_apply_q0_inplace_u2(double *restrict blk, size_t len, phase_mat2_t m) {
    const float64x2_t u00 = vld1q_f64(m.u + 0);
    const float64x2_t u01 = vld1q_f64(m.u + 2);
    const float64x2_t u10 = vld1q_f64(m.u + 4);
    const float64x2_t u11 = vld1q_f64(m.u + 6);
    const float64x2_t zero = vdupq_n_f64(0.0);

    size_t base = 0;
    for (; base + 4u <= len; base += 4u) {
        double *restrict p = blk + 2u * base;
        float64x2_t a0 = vld1q_f64(p + 0);
        float64x2_t a1 = vld1q_f64(p + 2);
        float64x2_t b0 = vld1q_f64(p + 4);
        float64x2_t b1 = vld1q_f64(p + 6);

#if defined(__ARM_FEATURE_COMPLEX)
        float64x2_t o0 = vcmlaq_f64(zero, u00, a0);
        float64x2_t o1 = vcmlaq_f64(zero, u10, a0);
        float64x2_t r0 = vcmlaq_f64(zero, u00, b0);
        float64x2_t r1 = vcmlaq_f64(zero, u10, b0);

        o0 = vcmlaq_rot90_f64(o0, u00, a0);
        o1 = vcmlaq_rot90_f64(o1, u10, a0);
        r0 = vcmlaq_rot90_f64(r0, u00, b0);
        r1 = vcmlaq_rot90_f64(r1, u10, b0);

        o0 = vcmlaq_f64(o0, u01, a1);
        o1 = vcmlaq_f64(o1, u11, a1);
        r0 = vcmlaq_f64(r0, u01, b1);
        r1 = vcmlaq_f64(r1, u11, b1);

        o0 = vcmlaq_rot90_f64(o0, u01, a1);
        o1 = vcmlaq_rot90_f64(o1, u11, a1);
        r0 = vcmlaq_rot90_f64(r0, u01, b1);
        r1 = vcmlaq_rot90_f64(r1, u11, b1);
#else
        float64x2_t o0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, a0), u01, a1);
        float64x2_t o1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, a0), u11, a1);
        float64x2_t r0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, b0), u01, b1);
        float64x2_t r1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, b0), u11, b1);
#endif

        vst1q_f64(p + 0, o0);
        vst1q_f64(p + 2, o1);
        vst1q_f64(p + 4, r0);
        vst1q_f64(p + 6, r1);
    }
    for (; base + 2u <= len; base += 2u) {
        double *restrict p = blk + 2u * base;
        float64x2_t a0 = vld1q_f64(p + 0);
        float64x2_t a1 = vld1q_f64(p + 2);
        float64x2_t o0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, a0), u01, a1);
        float64x2_t o1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, a0), u11, a1);
        vst1q_f64(p + 0, o0);
        vst1q_f64(p + 2, o1);
    }
}

static inline void fcma_apply_q1_step2(double *restrict blk, size_t len, phase_mat2_t m) {
    const float64x2_t u00 = vld1q_f64(m.u + 0);
    const float64x2_t u01 = vld1q_f64(m.u + 2);
    const float64x2_t u10 = vld1q_f64(m.u + 4);
    const float64x2_t u11 = vld1q_f64(m.u + 6);
    const float64x2_t zero = vdupq_n_f64(0.0);

    for (size_t base = 0; base < len; base += 4u) {
        double *restrict p = blk + 2u * base;
        float64x2_t a0 = vld1q_f64(p + 0);
        float64x2_t b0 = vld1q_f64(p + 2);
        float64x2_t a1 = vld1q_f64(p + 4);
        float64x2_t b1 = vld1q_f64(p + 6);

#if defined(__ARM_FEATURE_COMPLEX)
        float64x2_t o0 = vcmlaq_f64(zero, u00, a0);
        float64x2_t o1 = vcmlaq_f64(zero, u10, a0);
        float64x2_t r0 = vcmlaq_f64(zero, u00, b0);
        float64x2_t r1 = vcmlaq_f64(zero, u10, b0);

        o0 = vcmlaq_rot90_f64(o0, u00, a0);
        o1 = vcmlaq_rot90_f64(o1, u10, a0);
        r0 = vcmlaq_rot90_f64(r0, u00, b0);
        r1 = vcmlaq_rot90_f64(r1, u10, b0);

        o0 = vcmlaq_f64(o0, u01, a1);
        o1 = vcmlaq_f64(o1, u11, a1);
        r0 = vcmlaq_f64(r0, u01, b1);
        r1 = vcmlaq_f64(r1, u11, b1);

        o0 = vcmlaq_rot90_f64(o0, u01, a1);
        o1 = vcmlaq_rot90_f64(o1, u11, a1);
        r0 = vcmlaq_rot90_f64(r0, u01, b1);
        r1 = vcmlaq_rot90_f64(r1, u11, b1);
#else
        float64x2_t o0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, a0), u01, a1);
        float64x2_t o1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, a0), u11, a1);
        float64x2_t r0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, b0), u01, b1);
        float64x2_t r1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, b0), u11, b1);
#endif

        vst1q_f64(p + 0, o0);
        vst1q_f64(p + 2, r0);
        vst1q_f64(p + 4, o1);
        vst1q_f64(p + 6, r1);
    }
}

static inline void fcma_apply_u2_block_u2(double *restrict blk, size_t len, uint32_t q, phase_mat2_t m) {
    const size_t step = (size_t)1u << q;
    const size_t stride = step << 1u;
    if (step == 1u) {
        if (len >= 4u) {
            fcma_apply_q0_inplace_u2(blk, len, m);
        } else {
            fcma_apply_u2_block(blk, len, 0u, m);
        }
        return;
    }
    if (step == 2u) {
        fcma_apply_q1_step2(blk, len, m);
        return;
    }

    const float64x2_t u00 = vld1q_f64(m.u + 0);
    const float64x2_t u01 = vld1q_f64(m.u + 2);
    const float64x2_t u10 = vld1q_f64(m.u + 4);
    const float64x2_t u11 = vld1q_f64(m.u + 6);
    const float64x2_t zero = vdupq_n_f64(0.0);

    for (size_t base = 0; base < len; base += stride) {
        double *restrict p0 = blk + 2u * base;
        double *restrict p1 = blk + 2u * (base + step);
        for (size_t off = 0; off < step; off += 2u) {
            float64x2_t a0 = vld1q_f64(p0 + 2u * off);
            float64x2_t a1 = vld1q_f64(p1 + 2u * off);
            float64x2_t b0 = vld1q_f64(p0 + 2u * (off + 1u));
            float64x2_t b1 = vld1q_f64(p1 + 2u * (off + 1u));

#if defined(__ARM_FEATURE_COMPLEX)
            float64x2_t o0 = vcmlaq_f64(zero, u00, a0);
            float64x2_t o1 = vcmlaq_f64(zero, u10, a0);
            float64x2_t r0 = vcmlaq_f64(zero, u00, b0);
            float64x2_t r1 = vcmlaq_f64(zero, u10, b0);

            o0 = vcmlaq_rot90_f64(o0, u00, a0);
            o1 = vcmlaq_rot90_f64(o1, u10, a0);
            r0 = vcmlaq_rot90_f64(r0, u00, b0);
            r1 = vcmlaq_rot90_f64(r1, u10, b0);

            o0 = vcmlaq_f64(o0, u01, a1);
            o1 = vcmlaq_f64(o1, u11, a1);
            r0 = vcmlaq_f64(r0, u01, b1);
            r1 = vcmlaq_f64(r1, u11, b1);

            o0 = vcmlaq_rot90_f64(o0, u01, a1);
            o1 = vcmlaq_rot90_f64(o1, u11, a1);
            r0 = vcmlaq_rot90_f64(r0, u01, b1);
            r1 = vcmlaq_rot90_f64(r1, u11, b1);
#else
            float64x2_t o0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, a0), u01, a1);
            float64x2_t o1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, a0), u11, a1);
            float64x2_t r0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, b0), u01, b1);
            float64x2_t r1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, b0), u11, b1);
#endif

            vst1q_f64(p0 + 2u * off, o0);
            vst1q_f64(p1 + 2u * off, o1);
            vst1q_f64(p0 + 2u * (off + 1u), r0);
            vst1q_f64(p1 + 2u * (off + 1u), r1);
        }
    }
}

struct phase_qreg_pool {
    double *buf;
    size_t num_slots;
    size_t slot_doubles;
};

static int phase_qreg_pool_ensure(phase_qreg_pool_t *pool, size_t default_slots, size_t need_slot_doubles) {
    if (default_slots == 0u) default_slots = 1u;
    if (default_slots > 64u) default_slots = 64u;
    size_t target_slots = (pool->num_slots > 0u) ? pool->num_slots : default_slots;
    if (pool->buf != NULL && pool->num_slots >= target_slots && pool->slot_doubles >= need_slot_doubles) {
        return 0;
    }
    size_t target_doubles = (pool->slot_doubles > need_slot_doubles) ? pool->slot_doubles : need_slot_doubles;
    target_doubles = (target_doubles + 15u) & ~(size_t)15u;
    if (target_doubles > SIZE_MAX / target_slots / sizeof(double)) {
        return -1;
    }
    double *new_buf = NULL;
    if (posix_memalign((void **)&new_buf, 128, target_slots * target_doubles * sizeof(double)) != 0 || !new_buf) {
        return -1;
    }
    free(pool->buf);
    pool->buf = new_buf;
    pool->num_slots = target_slots;
    pool->slot_doubles = target_doubles;
    return 0;
}

phase_qreg_pool_t *phase_qreg_pool_create(uint32_t max_qubits, size_t max_slots) {
    if (max_qubits > PHASE_QUANTUM_MAX_QUBITS) {
        return NULL;
    }
    phase_qreg_pool_t *pool = (phase_qreg_pool_t *)calloc(1u, sizeof(phase_qreg_pool_t));
    if (!pool) {
        return NULL;
    }
    if (max_qubits > 11u) {
        uint32_t hi = max_qubits - (max_qubits / 2u);
        size_t max_cols = (size_t)1u << hi;
        size_t row_stride = max_cols + 8u;
        size_t tile_rows = 8u;
        size_t slots = (max_slots == 0u) ? 16u : max_slots;
        if (slots > 64u) slots = 64u;
        if (phase_qreg_pool_ensure(pool, slots, tile_rows * row_stride * 2u) != 0) {
            free(pool);
            return NULL;
        }
    }
    return pool;
}

void phase_qreg_pool_destroy(phase_qreg_pool_t *pool) {
    if (!pool) return;
    free(pool->buf);
    free(pool);
}

typedef struct {
    const double *src;
    double *dst;
    double *tile_pool;
    size_t slot_doubles;
    const phase_mat2_t *u_layer;
    uint32_t local_qubits;
    uint32_t q_offset;
    int do_cnots;
    int do_cross_x0;
    uint32_t cross_bit;
    size_t rows;
    size_t cols;
    size_t row_stride;
    size_t tile_rows;
    size_t chunks;
    _Alignas(128) _Atomic uint64_t free_mask;
    char _pad_end[128 - sizeof(_Atomic uint64_t)];
} fused_stage_ctx_t;

static _Thread_local int tls_qreg_slot_hint = -1;

static void fused_stage_worker(void *raw, size_t idx) {
    fused_stage_ctx_t *ctx = (fused_stage_ctx_t *)raw;
    const size_t rows = ctx->rows;
    const size_t cols = ctx->cols;
    const size_t row_stride = ctx->row_stride;
    const size_t T = ctx->tile_rows;
    const size_t num_strips = (rows + T - 1u) / T;
    const size_t s0 = (idx * num_strips) / ctx->chunks;
    const size_t s1 = ((idx + 1u) * num_strips) / ctx->chunks;
    if (s0 >= s1) return;

    const uint32_t nq = ctx->local_qubits;
    const phase_mat2_t *u_base = ctx->u_layer + ctx->q_offset;
    const size_t col_mask = cols - 1u;
    const int do_cnots = ctx->do_cnots;
    const int do_cross_x0 = ctx->do_cross_x0;
    const uint32_t cross_bit = ctx->cross_bit;

    int slot = -1;
    double *temp_alloc = NULL;
    double *restrict tbuf;
    if (ctx->chunks == 1u) {
        slot = 0;
        tbuf = ctx->tile_pool;
    } else {
        int hint = tls_qreg_slot_hint;
        uint64_t mask = atomic_load_explicit(&ctx->free_mask, memory_order_relaxed);
        while (mask != 0u) {
            int bit = (hint >= 0 && hint < 64 && ((mask >> hint) & 1ULL) != 0ULL)
                ? hint
                : __builtin_ctzll(mask);
            uint64_t next = mask & ~(1ULL << bit);
            if (atomic_compare_exchange_weak_explicit(
                    &ctx->free_mask, &mask, next,
                    memory_order_acquire, memory_order_relaxed)) {
                slot = bit;
                tls_qreg_slot_hint = bit;
                break;
            }
        }
        if (slot >= 0) {
            tbuf = ctx->tile_pool + (size_t)slot * ctx->slot_doubles;
        } else {
            if (posix_memalign((void **)&temp_alloc, 128, ctx->slot_doubles * sizeof(double)) != 0 || !temp_alloc) {
                abort();
            }
            tbuf = temp_alloc;
        }
    }

    for (size_t strip = s0; strip < s1; ++strip) {
        const size_t r0 = strip * T;
        const size_t r_cnt = (r0 + T <= rows) ? T : (rows - r0);

        for (size_t r = 0; r < r_cnt; ++r) {
            const double *restrict srow = ctx->src + 2u * ((r0 + r) * cols);
            double *restrict lrow = tbuf + 2u * (r * row_stride);

            fcma_load_and_apply_q0_u2(srow, lrow, cols, u_base[0]);
            if (nq > 1u) {
                fcma_apply_q1_step2(lrow, cols, u_base[1]);
                for (uint32_t q = 2u; q < nq; ++q) {
                    fcma_apply_u2_block_u2(lrow, cols, q, u_base[q]);
                }
            }
        }

        if (do_cnots) {
            const int uniform_cross = (!do_cross_x0) || (((size_t)1u << cross_bit) >= T);
            if (uniform_cross && r_cnt == 8u) {
                const size_t cross_flip = do_cross_x0 ? (((r0 >> cross_bit) & 1u) ? 1u : 0u) : 0u;
                const double *restrict r0p = tbuf + 2u * (0u * row_stride);
                const double *restrict r1p = tbuf + 2u * (1u * row_stride);
                const double *restrict r2p = tbuf + 2u * (2u * row_stride);
                const double *restrict r3p = tbuf + 2u * (3u * row_stride);
                const double *restrict r4p = tbuf + 2u * (4u * row_stride);
                const double *restrict r5p = tbuf + 2u * (5u * row_stride);
                const double *restrict r6p = tbuf + 2u * (6u * row_stride);
                const double *restrict r7p = tbuf + 2u * (7u * row_stride);
                for (size_t c = 0; c < cols; ++c) {
                    const size_t src_c = (c ^ ((c << 1u) & col_mask)) ^ cross_flip;
                    double *restrict drow = ctx->dst + 2u * (c * rows + r0);
                    vst1q_f64(drow + 0,  vld1q_f64(r0p + 2u * src_c));
                    vst1q_f64(drow + 2,  vld1q_f64(r1p + 2u * src_c));
                    vst1q_f64(drow + 4,  vld1q_f64(r2p + 2u * src_c));
                    vst1q_f64(drow + 6,  vld1q_f64(r3p + 2u * src_c));
                    vst1q_f64(drow + 8,  vld1q_f64(r4p + 2u * src_c));
                    vst1q_f64(drow + 10, vld1q_f64(r5p + 2u * src_c));
                    vst1q_f64(drow + 12, vld1q_f64(r6p + 2u * src_c));
                    vst1q_f64(drow + 14, vld1q_f64(r7p + 2u * src_c));
                }
            } else if (uniform_cross) {
                const size_t cross_flip = do_cross_x0 ? (((r0 >> cross_bit) & 1u) ? 1u : 0u) : 0u;
                for (size_t c = 0; c < cols; ++c) {
                    const size_t src_c = (c ^ ((c << 1u) & col_mask)) ^ cross_flip;
                    double *restrict drow = ctx->dst + 2u * (c * rows + r0);
                    for (size_t r = 0; r < r_cnt; ++r) {
                        vst1q_f64(drow + 2u * r, vld1q_f64(tbuf + 2u * (r * row_stride + src_c)));
                    }
                }
            } else {
                for (size_t c = 0; c < cols; ++c) {
                    const size_t base_c = c ^ ((c << 1u) & col_mask);
                    double *restrict drow = ctx->dst + 2u * (c * rows + r0);
                    for (size_t r = 0; r < r_cnt; ++r) {
                        const size_t cf = (((r0 + r) >> cross_bit) & 1u) ? 1u : 0u;
                        vst1q_f64(drow + 2u * r, vld1q_f64(tbuf + 2u * (r * row_stride + (base_c ^ cf))));
                    }
                }
            }
        } else {
            for (size_t c = 0; c < cols; ++c) {
                double *restrict drow = ctx->dst + 2u * (c * rows + r0);
                for (size_t r = 0; r < r_cnt; ++r) {
                    vst1q_f64(drow + 2u * r, vld1q_f64(tbuf + 2u * (r * row_stride + c)));
                }
            }
        }
    }

    if (ctx->chunks > 1u) {
        if (slot >= 0) {
            atomic_fetch_or_explicit(&ctx->free_mask, 1ULL << slot, memory_order_release);
        } else {
            free(temp_alloc);
        }
    }
}

static void run_fused_stage_and_transpose(
    const double *src,
    double *dst,
    phase_qreg_pool_t *pool,
    const phase_mat2_t *u_layer,
    uint32_t local_qubits,
    uint32_t q_offset,
    int do_cnots,
    int do_cross_x0,
    uint32_t cross_bit,
    size_t rows,
    size_t cols,
    size_t row_stride,
    size_t tile_rows,
    int use_gcd
) {
    const size_t num_strips = (rows + tile_rows - 1u) / tile_rows;
    size_t chunks = use_gcd ? ((num_strips < 64u) ? num_strips : 64u) : 1u;
    if (chunks == 0u) chunks = 1u;

    uint64_t init_mask = (pool->num_slots >= 64u) ? ~0ULL : ((1ULL << pool->num_slots) - 1ULL);
    fused_stage_ctx_t ctx;
    ctx.src = src;
    ctx.dst = dst;
    ctx.tile_pool = pool->buf;
    ctx.slot_doubles = pool->slot_doubles;
    atomic_init(&ctx.free_mask, init_mask);
    ctx.u_layer = u_layer;
    ctx.local_qubits = local_qubits;
    ctx.q_offset = q_offset;
    ctx.do_cnots = do_cnots;
    ctx.do_cross_x0 = do_cross_x0;
    ctx.cross_bit = cross_bit;
    ctx.rows = rows;
    ctx.cols = cols;
    ctx.row_stride = row_stride;
    ctx.tile_rows = tile_rows;
    ctx.chunks = chunks;

    if (chunks == 1u) {
        fused_stage_worker(&ctx, 0u);
    } else {
        phase_quantum_dispatch_apply(chunks, &ctx, fused_stage_worker);
    }
}

void phase_qreg_v4_fused_perm_pooled(
    double *restrict psi,
    double *restrict tmp,
    uint32_t n_qubits,
    uint32_t layers,
    const double *restrict angles,
    int use_gcd,
    phase_qreg_pool_t *external_pool
) {
    if (!psi || (n_qubits > 11u && !tmp) || n_qubits == 0u || n_qubits > PHASE_QUANTUM_MAX_QUBITS) {
        return;
    }
    if (layers > 0u && !angles) {
        return;
    }
    const size_t num_amps = (size_t)1u << n_qubits;

    if (layers == 0u) {
        phase_mat2_t h_gates[PHASE_QUANTUM_MAX_QUBITS];
        phase_mat2_t hm = mat2_h();
        for (uint32_t q = 0; q < n_qubits; ++q) {
            h_gates[q] = hm;
        }
        if (n_qubits <= 11u) {
            for (uint32_t q = 0; q < n_qubits; ++q) {
                fcma_apply_u2_block_u2(psi, num_amps, q, h_gates[q]);
            }
        } else {
            const uint32_t lo = n_qubits / 2u;
            const uint32_t hi = n_qubits - lo;
            const size_t n_lo = (size_t)1u << lo;
            const size_t n_hi = (size_t)1u << hi;
            const size_t max_cols = (n_hi > n_lo) ? n_hi : n_lo;
            const size_t row_stride = max_cols + 8u;
            const size_t tile_rows = 8u;
            const size_t need_slots = use_gcd ? 16u : 1u;

            phase_qreg_pool_t local_pool = { NULL, 0u, 0u };
            phase_qreg_pool_t *pool = external_pool ? external_pool : &local_pool;
            if (phase_qreg_pool_ensure(pool, need_slots, tile_rows * row_stride * 2u) != 0) {
                abort();
            }
            run_fused_stage_and_transpose(psi, tmp, pool, h_gates, lo, 0u, 0, 0, 0u, n_hi, n_lo, row_stride, tile_rows, use_gcd);
            run_fused_stage_and_transpose(tmp, psi, pool, h_gates, hi, lo, 0, 0, 0u, n_lo, n_hi, row_stride, tile_rows, use_gcd);
            if (!external_pool) free(local_pool.buf);
        }
        return;
    }

    const size_t total_u = (size_t)layers * n_qubits;
    phase_mat2_t fused_stack[128];
    phase_mat2_t *fused = (total_u <= 128u)
        ? fused_stack
        : (phase_mat2_t *)malloc(total_u * sizeof(phase_mat2_t));
    if (!fused) abort();

    size_t aidx = 0u;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t q = 0; q < n_qubits; ++q) {
            double ty = angles[aidx++];
            double tz = angles[aidx++];
            double tx = angles[aidx++];
            fused[(size_t)l * n_qubits + q] = mat2_fuse_ry_rz_rx(ty, tz, tx, l == 0u ? 1 : 0);
        }
    }

    if (n_qubits <= 11u) {
        for (uint32_t l = 0; l < layers; ++l) {
            const phase_mat2_t *u_layer = fused + (size_t)l * n_qubits;
            for (uint32_t q = 0; q < n_qubits; ++q) {
                fcma_apply_u2_block_u2(psi, num_amps, q, u_layer[q]);
            }
            for (uint32_t cq = 0; cq + 1u < n_qubits; ++cq) {
                neon_apply_cnot_adj_block(psi, num_amps, cq);
            }
        }
    } else {
        const uint32_t lo = n_qubits / 2u;
        const uint32_t hi = n_qubits - lo;
        const size_t n_lo = (size_t)1u << lo;
        const size_t n_hi = (size_t)1u << hi;
        const size_t max_cols = (n_hi > n_lo) ? n_hi : n_lo;
        const size_t row_stride = max_cols + 8u;
        const size_t tile_rows = 8u;
        const size_t need_slots = use_gcd ? 16u : 1u;

        phase_qreg_pool_t local_pool = { NULL, 0u, 0u };
        phase_qreg_pool_t *pool = external_pool ? external_pool : &local_pool;
        if (phase_qreg_pool_ensure(pool, need_slots, tile_rows * row_stride * 2u) != 0) {
            if (fused != fused_stack) free(fused);
            abort();
        }

        for (uint32_t l = 0; l < layers; ++l) {
            const phase_mat2_t *u_layer = fused + (size_t)l * n_qubits;
            run_fused_stage_and_transpose(
                psi, tmp, pool, u_layer,
                lo, 0u, 1, 0, 0u,
                n_hi, n_lo, row_stride, tile_rows, use_gcd
            );
            run_fused_stage_and_transpose(
                tmp, psi, pool, u_layer,
                hi, lo, 1, 1, lo - 1u,
                n_lo, n_hi, row_stride, tile_rows, use_gcd
            );
        }

        if (!external_pool) free(local_pool.buf);
    }

    if (fused != fused_stack) free(fused);
}

void phase_qreg_v4_fused_perm(
    double *restrict psi,
    double *restrict tmp,
    uint32_t n_qubits,
    uint32_t layers,
    const double *restrict angles,
    int use_gcd
) {
    phase_qreg_v4_fused_perm_pooled(psi, tmp, n_qubits, layers, angles, use_gcd, NULL);
}

/* =========================================================================
 * Part 1B: General 128B-Aligned ARMv8.3 FCMA + GCD Statevector Operations
 * ========================================================================= */

double *phase_sv_alloc(uint32_t n_qubits) {
    if (n_qubits == 0u || n_qubits > PHASE_QUANTUM_MAX_QUBITS) {
        return NULL;
    }
    const size_t n_amps = (size_t)1u << n_qubits;
    const size_t sv_bytes = n_amps * 2u * sizeof(double);
    const size_t alloc_bytes = (sv_bytes + 127u) & ~(size_t)127u;
    double *psi = NULL;
    if (posix_memalign((void **)&psi, 128, alloc_bytes) != 0 || !psi) {
        return NULL;
    }
    memset(psi, 0, sv_bytes);
    psi[0] = 1.0;
    return psi;
}

void phase_sv_free(double *psi) {
    free(psi);
}

typedef struct {
    double *psi;
    size_t n_amps;
    uint32_t q;
    phase_mat2_t m;
    size_t chunks;
} sv_u2_ctx_t;

static void sv_u2_worker(void *raw, size_t idx) {
    sv_u2_ctx_t *ctx = (sv_u2_ctx_t *)raw;
    const size_t step = (size_t)1u << ctx->q;
    const size_t stride = step << 1u;
    const size_t total_pairs = ctx->n_amps >> 1u;
    const size_t p0 = (idx * total_pairs) / ctx->chunks;
    const size_t p1 = ((idx + 1u) * total_pairs) / ctx->chunks;
    if (p0 >= p1) return;

    const float64x2_t u00 = vld1q_f64(ctx->m.u + 0);
    const float64x2_t u01 = vld1q_f64(ctx->m.u + 2);
    const float64x2_t u10 = vld1q_f64(ctx->m.u + 4);
    const float64x2_t u11 = vld1q_f64(ctx->m.u + 6);
    const float64x2_t zero = vdupq_n_f64(0.0);
    double *restrict psi = ctx->psi;

    const size_t mask_lo = step - 1u;
    for (size_t pair = p0; pair < p1; ++pair) {
        const size_t hi = (pair >> ctx->q) * stride;
        const size_t lo = pair & mask_lo;
        const size_t i0 = hi + lo;
        const size_t i1 = i0 + step;
        float64x2_t a0 = vld1q_f64(psi + 2u * i0);
        float64x2_t a1 = vld1q_f64(psi + 2u * i1);
        float64x2_t o0 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u00, a0), u01, a1);
        float64x2_t o1 = PHASE_FCMA_STEP(PHASE_FCMA_STEP(zero, u10, a0), u11, a1);
        vst1q_f64(psi + 2u * i0, o0);
        vst1q_f64(psi + 2u * i1, o1);
    }
}

void phase_sv_apply_u2(double *restrict psi, uint32_t n_qubits, uint32_t q, const double u8[8], int use_gcd) {
    if (!psi || !u8 || n_qubits == 0u || n_qubits > PHASE_QUANTUM_MAX_QUBITS || q >= n_qubits) {
        return;
    }
    phase_mat2_t m;
    memcpy(m.u, u8, sizeof(m.u));
    const size_t n_amps = (size_t)1u << n_qubits;
    if (!use_gcd || n_qubits < 14u) {
        fcma_apply_u2_block_u2(psi, n_amps, q, m);
        return;
    }
    sv_u2_ctx_t ctx = { psi, n_amps, q, m, 16u };
    phase_quantum_dispatch_apply(ctx.chunks, &ctx, sv_u2_worker);
}

void phase_sv_apply_h(double *restrict psi, uint32_t n_qubits, uint32_t q, int use_gcd) {
    const double s = 0.70710678118654752440;
    const double u[8] = { s, 0.0, s, 0.0, s, 0.0, -s, 0.0 };
    phase_sv_apply_u2(psi, n_qubits, q, u, use_gcd);
}

void phase_sv_apply_x(double *restrict psi, uint32_t n_qubits, uint32_t q, int use_gcd) {
    const double u[8] = { 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0 };
    phase_sv_apply_u2(psi, n_qubits, q, u, use_gcd);
}

void phase_sv_apply_y(double *restrict psi, uint32_t n_qubits, uint32_t q, int use_gcd) {
    const double u[8] = { 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0 };
    phase_sv_apply_u2(psi, n_qubits, q, u, use_gcd);
}

void phase_sv_apply_z(double *restrict psi, uint32_t n_qubits, uint32_t q, int use_gcd) {
    const double u[8] = { 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0 };
    phase_sv_apply_u2(psi, n_qubits, q, u, use_gcd);
}

void phase_sv_apply_rx(double *restrict psi, uint32_t n_qubits, uint32_t q, double theta, int use_gcd) {
    const double c = cos(0.5 * theta);
    const double s = sin(0.5 * theta);
    const double u[8] = { c, 0.0, 0.0, -s, 0.0, -s, c, 0.0 };
    phase_sv_apply_u2(psi, n_qubits, q, u, use_gcd);
}

void phase_sv_apply_ry(double *restrict psi, uint32_t n_qubits, uint32_t q, double theta, int use_gcd) {
    const double c = cos(0.5 * theta);
    const double s = sin(0.5 * theta);
    const double u[8] = { c, 0.0, -s, 0.0, s, 0.0, c, 0.0 };
    phase_sv_apply_u2(psi, n_qubits, q, u, use_gcd);
}

void phase_sv_apply_rz(double *restrict psi, uint32_t n_qubits, uint32_t q, double theta, int use_gcd) {
    const double c = cos(0.5 * theta);
    const double s = sin(0.5 * theta);
    const double u[8] = { c, -s, 0.0, 0.0, 0.0, 0.0, c, s };
    phase_sv_apply_u2(psi, n_qubits, q, u, use_gcd);
}

typedef struct {
    double *psi;
    size_t n_amps;
    size_t cm;
    size_t tm;
    size_t chunks;
    int kind; /* 0 = CNOT, 1 = CZ, 2 = SWAP */
} sv_2q_ctx_t;

static void sv_2q_worker(void *raw, size_t idx) {
    sv_2q_ctx_t *ctx = (sv_2q_ctx_t *)raw;
    const size_t i0 = (idx * ctx->n_amps) / ctx->chunks;
    const size_t i1 = ((idx + 1u) * ctx->n_amps) / ctx->chunks;
    double *restrict psi = ctx->psi;
    const size_t cm = ctx->cm;
    const size_t tm = ctx->tm;
    if (ctx->kind == 0) {
        for (size_t i = i0; i < i1; ++i) {
            if ((i & cm) != 0u && (i & tm) == 0u) {
                const size_t j = i | tm;
                float64x2_t v0 = vld1q_f64(psi + 2u * i);
                float64x2_t v1 = vld1q_f64(psi + 2u * j);
                vst1q_f64(psi + 2u * i, v1);
                vst1q_f64(psi + 2u * j, v0);
            }
        }
    } else if (ctx->kind == 1) {
        const size_t both = cm | tm;
        for (size_t i = i0; i < i1; ++i) {
            if ((i & both) == both) {
                float64x2_t v = vld1q_f64(psi + 2u * i);
                vst1q_f64(psi + 2u * i, vnegq_f64(v));
            }
        }
    } else {
        for (size_t i = i0; i < i1; ++i) {
            if ((i & cm) == 0u && (i & tm) != 0u) {
                const size_t j = (i | cm) & ~tm;
                float64x2_t v0 = vld1q_f64(psi + 2u * i);
                float64x2_t v1 = vld1q_f64(psi + 2u * j);
                vst1q_f64(psi + 2u * i, v1);
                vst1q_f64(psi + 2u * j, v0);
            }
        }
    }
}

static void sv_run_2q(double *restrict psi, uint32_t n_qubits, uint32_t a, uint32_t b, int use_gcd, int kind) {
    if (!psi || n_qubits == 0u || n_qubits > PHASE_QUANTUM_MAX_QUBITS || a >= n_qubits || b >= n_qubits || a == b) {
        return;
    }
    const size_t n_amps = (size_t)1u << n_qubits;
    const size_t cm = (size_t)1u << a;
    const size_t tm = (size_t)1u << b;
    /* Partition along high bit above max(a, b) when using GCD so pairs stay strictly within chunks! */
    const uint32_t hi_q = (a > b) ? a : b;
    size_t chunks = 1u;
    if (use_gcd && n_qubits >= 14u && hi_q + 1u < n_qubits) {
        size_t max_c = (size_t)1u << (n_qubits - (hi_q + 1u));
        chunks = (max_c < 16u) ? max_c : 16u;
    }
    sv_2q_ctx_t ctx = { psi, n_amps, cm, tm, chunks, kind };
    if (chunks == 1u) {
        sv_2q_worker(&ctx, 0u);
    } else {
        phase_quantum_dispatch_apply(chunks, &ctx, sv_2q_worker);
    }
}

void phase_sv_apply_cnot(double *restrict psi, uint32_t n_qubits, uint32_t ctrl, uint32_t targ, int use_gcd) {
    sv_run_2q(psi, n_qubits, ctrl, targ, use_gcd, 0);
}

void phase_sv_apply_cz(double *restrict psi, uint32_t n_qubits, uint32_t a, uint32_t b, int use_gcd) {
    sv_run_2q(psi, n_qubits, a, b, use_gcd, 1);
}

void phase_sv_apply_swap(double *restrict psi, uint32_t n_qubits, uint32_t a, uint32_t b, int use_gcd) {
    sv_run_2q(psi, n_qubits, a, b, use_gcd, 2);
}

bool phase_sv_measure_z(double *restrict psi, uint32_t n_qubits, uint32_t q, double u01) {
    if (!psi || n_qubits == 0u || n_qubits > PHASE_QUANTUM_MAX_QUBITS || q >= n_qubits) {
        return false;
    }
    const size_t n_amps = (size_t)1u << n_qubits;
    const size_t mask = (size_t)1u << q;
    double p0 = 0.0;
    double p1 = 0.0;
    for (size_t i = 0; i < n_amps; ++i) {
        const double re = psi[2u * i];
        const double im = psi[2u * i + 1u];
        const double p = re * re + im * im;
        if ((i & mask) == 0u) {
            p0 += p;
        } else {
            p1 += p;
        }
    }
    const double tot = p0 + p1;
    const bool outcome = (p1 > 0.0) && (p0 <= 0.0 || (tot > 0.0 && u01 >= (p0 / tot)));
    const double p_keep = outcome ? p1 : p0;
    const double inv_norm = (p_keep > 0.0) ? (1.0 / sqrt(p_keep)) : 0.0;
    for (size_t i = 0; i < n_amps; ++i) {
        const bool is_one = ((i & mask) != 0u);
        if (is_one == outcome) {
            psi[2u * i] *= inv_norm;
            psi[2u * i + 1u] *= inv_norm;
        } else {
            psi[2u * i] = 0.0;
            psi[2u * i + 1u] = 0.0;
        }
    }
    return outcome;
}

double phase_sv_exp_zz(const double *restrict psi, uint32_t n_qubits, uint32_t q0, uint32_t q1) {
    if (!psi || n_qubits == 0u || n_qubits > PHASE_QUANTUM_MAX_QUBITS || q0 >= n_qubits || q1 >= n_qubits) {
        return 0.0;
    }
    const size_t n_amps = (size_t)1u << n_qubits;
    const size_t m0 = (size_t)1u << q0;
    const size_t m1 = (size_t)1u << q1;
    double acc = 0.0;
    for (size_t i = 0; i < n_amps; ++i) {
        const double re = psi[2u * i];
        const double im = psi[2u * i + 1u];
        const double p = re * re + im * im;
        const int b0 = ((i & m0) != 0u) ? 1 : 0;
        const int b1 = ((i & m1) != 0u) ? 1 : 0;
        acc += (b0 == b1) ? p : -p;
    }
    return acc;
}

/* =========================================================================
 * Part 1C: 2-Level Block-Parallel Hierarchical Walker-Vose O(1) Sampler
 * ========================================================================= */

#define PHASE_WV_BLOCKS 16u

struct phase_wv_sampler {
    size_t n_states;
    uint32_t n_qubits;
    size_t block_len;
    bool use_hier;
    double top_thresh[PHASE_WV_BLOCKS];
    uint32_t top_alias[PHASE_WV_BLOCKS];
    double *thresh;
    uint32_t *alias;
};

static inline uint64_t wv_splitmix64(uint64_t *state) {
    uint64_t s = (*state += 0x9e3779b97f4a7c15ULL);
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

static void vose_build_slice(
    double *restrict scaled,
    double *restrict thresh,
    uint32_t *restrict alias,
    uint32_t *restrict small_buf,
    uint32_t *restrict large_buf,
    size_t n
) {
    size_t ns = 0u;
    size_t nl = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (scaled[i] < 1.0) {
            small_buf[ns++] = (uint32_t)i;
        } else {
            large_buf[nl++] = (uint32_t)i;
        }
    }
    while (ns > 0u && nl > 0u) {
        const uint32_t s = small_buf[--ns];
        const uint32_t l = large_buf[--nl];
        thresh[s] = scaled[s];
        alias[s] = l;
        scaled[l] = (scaled[l] + scaled[s]) - 1.0;
        if (scaled[l] < 1.0) {
            small_buf[ns++] = l;
        } else {
            large_buf[nl++] = l;
        }
    }
    while (nl > 0u) {
        const uint32_t l = large_buf[--nl];
        thresh[l] = 1.0;
        alias[l] = l;
    }
    while (ns > 0u) {
        const uint32_t s = small_buf[--ns];
        thresh[s] = 1.0;
        alias[s] = s;
    }
}

typedef struct {
    const double *psi;
    double *thresh;
    uint32_t *alias;
    double *scaled;
    uint32_t *small_buf;
    uint32_t *large_buf;
    double block_sums[PHASE_WV_BLOCKS];
    size_t block_len;
} wv_hier_build_ctx_t;

static void wv_hier_block_worker(void *raw, size_t blk) {
    wv_hier_build_ctx_t *ctx = (wv_hier_build_ctx_t *)raw;
    const size_t bl = ctx->block_len;
    const size_t base = blk * bl;
    const double *restrict psi = ctx->psi + 2u * base;
    double *restrict sc = ctx->scaled + base;
    double *restrict th = ctx->thresh + base;
    uint32_t *restrict al = ctx->alias + base;
    uint32_t *restrict sm = ctx->small_buf + base;
    uint32_t *restrict lg = ctx->large_buf + base;

    double sum = 0.0;
    for (size_t i = 0; i < bl; ++i) {
        const double re = psi[2u * i];
        const double im = psi[2u * i + 1u];
        const double p = re * re + im * im;
        sc[i] = p;
        sum += p;
    }
    ctx->block_sums[blk] = sum;
    if (sum > 0.0 && isfinite(sum)) {
        const double scale = (double)bl / sum;
        if (isfinite(scale)) {
            for (size_t i = 0; i < bl; ++i) {
                sc[i] *= scale;
            }
        } else {
            for (size_t i = 0; i < bl; ++i) {
                sc[i] = (sc[i] / sum) * (double)bl;
            }
        }
        vose_build_slice(sc, th, al, sm, lg, bl);
    } else {
        for (size_t i = 0; i < bl; ++i) {
            th[i] = 1.0;
            al[i] = (uint32_t)i;
        }
    }
}

phase_wv_sampler_t *phase_wv_sampler_build_from_psi(
    const double *restrict psi,
    uint32_t n_qubits,
    int use_gcd
) {
    if (!psi || n_qubits == 0u || n_qubits > PHASE_QUANTUM_MAX_QUBITS) {
        return NULL;
    }
    const size_t m = (size_t)1u << n_qubits;
    phase_wv_sampler_t *s = (phase_wv_sampler_t *)calloc(1u, sizeof(phase_wv_sampler_t));
    if (!s) return NULL;
    s->n_states = m;
    s->n_qubits = n_qubits;

    const size_t th_bytes = ((m * sizeof(double)) + 127u) & ~(size_t)127u;
    const size_t al_bytes = ((m * sizeof(uint32_t)) + 127u) & ~(size_t)127u;
    if (posix_memalign((void **)&s->thresh, 128, th_bytes) != 0 || !s->thresh) {
        phase_wv_sampler_free(s);
        return NULL;
    }
    if (posix_memalign((void **)&s->alias, 128, al_bytes) != 0 || !s->alias) {
        phase_wv_sampler_free(s);
        return NULL;
    }

    double *scaled = (double *)malloc(m * sizeof(double));
    uint32_t *small_buf = (uint32_t *)malloc(m * sizeof(uint32_t));
    uint32_t *large_buf = (uint32_t *)malloc(m * sizeof(uint32_t));
    if (!scaled || !small_buf || !large_buf) {
        free(scaled);
        free(small_buf);
        free(large_buf);
        phase_wv_sampler_free(s);
        return NULL;
    }

    if (m >= 4096u && (m % PHASE_WV_BLOCKS) == 0u) {
        s->use_hier = true;
        s->block_len = m / PHASE_WV_BLOCKS;
        wv_hier_build_ctx_t ctx;
        ctx.psi = psi;
        ctx.thresh = s->thresh;
        ctx.alias = s->alias;
        ctx.scaled = scaled;
        ctx.small_buf = small_buf;
        ctx.large_buf = large_buf;
        ctx.block_len = s->block_len;
        memset(ctx.block_sums, 0, sizeof(ctx.block_sums));

        if (use_gcd) {
            phase_quantum_dispatch_apply(PHASE_WV_BLOCKS, &ctx, wv_hier_block_worker);
        } else {
            for (size_t b = 0; b < PHASE_WV_BLOCKS; ++b) {
                wv_hier_block_worker(&ctx, b);
            }
        }

        double total = 0.0;
        for (size_t b = 0; b < PHASE_WV_BLOCKS; ++b) {
            total += ctx.block_sums[b];
        }
        double top_sc[PHASE_WV_BLOCKS];
        uint32_t top_sm[PHASE_WV_BLOCKS];
        uint32_t top_lg[PHASE_WV_BLOCKS];
        if (total > 0.0 && isfinite(total)) {
            const double scale = (double)PHASE_WV_BLOCKS / total;
            for (size_t b = 0; b < PHASE_WV_BLOCKS; ++b) {
                top_sc[b] = ctx.block_sums[b] * scale;
            }
            vose_build_slice(top_sc, s->top_thresh, s->top_alias, top_sm, top_lg, PHASE_WV_BLOCKS);
        } else {
            for (size_t b = 0; b < PHASE_WV_BLOCKS; ++b) {
                s->top_thresh[b] = 1.0;
                s->top_alias[b] = (uint32_t)b;
            }
        }
    } else {
        s->use_hier = false;
        s->block_len = m;
        double norm_sq = 0.0;
        for (size_t i = 0; i < m; ++i) {
            const double re = psi[2u * i];
            const double im = psi[2u * i + 1u];
            const double p = re * re + im * im;
            scaled[i] = p;
            norm_sq += p;
        }
        if (norm_sq > 0.0 && isfinite(norm_sq)) {
            const double scale = (double)m / norm_sq;
            if (isfinite(scale)) {
                for (size_t i = 0; i < m; ++i) scaled[i] *= scale;
            } else {
                for (size_t i = 0; i < m; ++i) scaled[i] = (scaled[i] / norm_sq) * (double)m;
            }
            vose_build_slice(scaled, s->thresh, s->alias, small_buf, large_buf, m);
        } else {
            for (size_t i = 0; i < m; ++i) {
                s->thresh[i] = 1.0;
                s->alias[i] = (uint32_t)i;
            }
        }
    }

    free(scaled);
    free(small_buf);
    free(large_buf);
    return s;
}

static _Atomic uint64_t g_wv_thread_seed_ctr = 1ULL;
static _Thread_local uint64_t g_wv_tls_rng = 0ULL;

uint64_t phase_wv_sampler_draw(const phase_wv_sampler_t *s, uint64_t *rng_state) {
    if (!s || s->n_states <= 1u) {
        return 0u;
    }
    uint64_t *rng = rng_state;
    if (!rng) {
        if (g_wv_tls_rng == 0ULL) {
            uint64_t tid_seq = atomic_fetch_add_explicit(&g_wv_thread_seed_ctr, 1ULL, memory_order_relaxed);
            uint64_t seed = 0x243f6a8885a308d3ULL ^ (tid_seq * 0x9e3779b97f4a7c15ULL);
            g_wv_tls_rng = wv_splitmix64(&seed);
            if (g_wv_tls_rng == 0ULL) g_wv_tls_rng = 0x243f6a8885a308d3ULL;
        }
        rng = &g_wv_tls_rng;
    }
    const double inv_2p53 = 1.11022302462515654042e-16; /* 2^-53 */
    if (s->use_hier) {
        const uint64_t r1 = wv_splitmix64(rng);
        const size_t tb = (size_t)(r1 & (PHASE_WV_BLOCKS - 1u));
        const double u_top = (double)(r1 >> 11u) * inv_2p53;
        const size_t blk = (u_top < s->top_thresh[tb]) ? tb : (size_t)s->top_alias[tb];

        const size_t bl = s->block_len;
        const uint64_t r2 = wv_splitmix64(rng);
        const size_t idx = (size_t)(r2 & (bl - 1u));
        const uint64_t r3 = wv_splitmix64(rng);
        const double u_loc = (double)(r3 >> 11u) * inv_2p53;
        const size_t base = blk * bl;
        const size_t off = base + idx;
        const uint32_t local = (u_loc < s->thresh[off]) ? (uint32_t)idx : s->alias[off];
        return (uint64_t)(base + (size_t)local);
    }
    const uint64_t r1 = wv_splitmix64(rng);
    const size_t idx = (size_t)(r1 & (s->n_states - 1u));
    const uint64_t r2 = wv_splitmix64(rng);
    const double u = (double)(r2 >> 11u) * inv_2p53;
    return (u < s->thresh[idx]) ? (uint64_t)idx : (uint64_t)s->alias[idx];
}

void phase_wv_sampler_draw_batch(
    const phase_wv_sampler_t *s,
    size_t n_shots,
    uint64_t *rng_state,
    uint32_t *out_shots
) {
    if (!s || !out_shots) return;
    for (size_t i = 0; i < n_shots; ++i) {
        out_shots[i] = (uint32_t)phase_wv_sampler_draw(s, rng_state);
    }
}

void phase_wv_sampler_free(phase_wv_sampler_t *s) {
    if (!s) return;
    free(s->thresh);
    free(s->alias);
    free(s);
}

/* =========================================================================
 * Part 2: Column-Major Bit-Packed Clifford Stabilizer Tableau
 * ========================================================================= */

struct phase_clifford {
    uint32_t n;
    size_t words;
    uint64_t **x;
    uint64_t **z;
    uint64_t *r;
    uint64_t *xz_slab;
    uint64_t *scratch_mask;
    uint64_t *scratch_c0;
    uint64_t *scratch_c1;
    uint32_t *scratch_destabs;
    uint8_t *scratch_sx;
    uint8_t *scratch_sz;
};

static inline bool cliff_get_bit(const uint64_t *words, size_t row) {
    return ((words[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

static inline void cliff_set_bit(uint64_t *words, size_t row, bool val) {
    const size_t w = row >> 6u;
    const uint64_t m = 1ULL << (row & 63u);
    if (val) {
        words[w] |= m;
    } else {
        words[w] &= ~m;
    }
}

static inline int cliff_pauli_g(bool x1, bool z1, bool x2, bool z2) {
    if (!x1 && !z1) return 0;
    if (x1 && z1) return (int)z2 - (int)x2;
    if (x1) return (int)z2 * (2 * (int)x2 - 1);
    return (int)x2 * (1 - 2 * (int)z2);
}

static inline uint64_t cliff_splitmix64_next(uint64_t *state) {
    uint64_t s = (*state += 0x9e3779b97f4a7c15ULL);
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

phase_clifford_t *phase_clifford_new(uint32_t num_qubits) {
    if (num_qubits == 0u) {
        return NULL;
    }
    const size_t n = (size_t)num_qubits;
    const size_t rows = 2u * n;
    const size_t words = (rows + 63u) / 64u;

    phase_clifford_t *tab = (phase_clifford_t *)calloc(1u, sizeof(phase_clifford_t));
    if (!tab) return NULL;
    tab->n = num_qubits;
    tab->words = words;

    tab->x = (uint64_t **)calloc(n, sizeof(uint64_t *));
    tab->z = (uint64_t **)calloc(n, sizeof(uint64_t *));
    if (!tab->x || !tab->z) {
        phase_clifford_free(tab);
        return NULL;
    }

    if (n > SIZE_MAX / (2u * words * sizeof(uint64_t))) {
        phase_clifford_free(tab);
        return NULL;
    }
    const size_t slab_bytes = 2u * n * words * sizeof(uint64_t);
    if (posix_memalign((void **)&tab->xz_slab, 128, slab_bytes) != 0 || !tab->xz_slab) {
        phase_clifford_free(tab);
        return NULL;
    }
    const size_t r_bytes = ((words * sizeof(uint64_t)) + 127u) & ~(size_t)127u;
    if (posix_memalign((void **)&tab->r, 128, r_bytes) != 0 || !tab->r) {
        phase_clifford_free(tab);
        return NULL;
    }

    tab->scratch_mask = (uint64_t *)calloc(words, sizeof(uint64_t));
    tab->scratch_c0 = (uint64_t *)calloc(words, sizeof(uint64_t));
    tab->scratch_c1 = (uint64_t *)calloc(words, sizeof(uint64_t));
    tab->scratch_destabs = (uint32_t *)calloc(n, sizeof(uint32_t));
    tab->scratch_sx = (uint8_t *)calloc(n, sizeof(uint8_t));
    tab->scratch_sz = (uint8_t *)calloc(n, sizeof(uint8_t));
    if (!tab->scratch_mask || !tab->scratch_c0 || !tab->scratch_c1 ||
        !tab->scratch_destabs || !tab->scratch_sx || !tab->scratch_sz) {
        phase_clifford_free(tab);
        return NULL;
    }

    for (size_t i = 0; i < n; ++i) {
        tab->x[i] = tab->xz_slab + i * words;
        tab->z[i] = tab->xz_slab + (n + i) * words;
    }
    phase_clifford_reset(tab);
    return tab;
}

void phase_clifford_reset(phase_clifford_t *tab) {
    if (!tab) return;
    const size_t n = (size_t)tab->n;
    const size_t words = tab->words;
    memset(tab->xz_slab, 0, 2u * n * words * sizeof(uint64_t));
    memset(tab->r, 0, words * sizeof(uint64_t));
    for (size_t i = 0; i < n; ++i) {
        tab->x[i] = tab->xz_slab + i * words;
        tab->z[i] = tab->xz_slab + (n + i) * words;
        cliff_set_bit(tab->x[i], i, true);
        cliff_set_bit(tab->z[i], n + i, true);
    }
}

void phase_clifford_free(phase_clifford_t *tab) {
    if (!tab) return;
    free(tab->xz_slab);
    free(tab->r);
    free(tab->x);
    free(tab->z);
    free(tab->scratch_mask);
    free(tab->scratch_c0);
    free(tab->scratch_c1);
    free(tab->scratch_destabs);
    free(tab->scratch_sx);
    free(tab->scratch_sz);
    free(tab);
}

uint32_t phase_clifford_num_qubits(const phase_clifford_t *tab) {
    return tab ? tab->n : 0u;
}

size_t phase_clifford_memory_bytes(const phase_clifford_t *tab) {
    if (!tab) return 0u;
    return ((size_t)tab->n * 2u + 1u) * tab->words * sizeof(uint64_t);
}

void phase_clifford_h(phase_clifford_t *tab, uint32_t q) {
    if (!tab || q >= tab->n) return;
    uint64_t *restrict xa = tab->x[q];
    uint64_t *restrict za = tab->z[q];
    uint64_t *restrict r = tab->r;
    const size_t words = tab->words;
    for (size_t w = 0; w < words; ++w) {
        uint64_t xv = xa[w];
        uint64_t zv = za[w];
        r[w] ^= xv & zv;
        xa[w] = zv;
        za[w] = xv;
    }
}

void phase_clifford_s(phase_clifford_t *tab, uint32_t q) {
    if (!tab || q >= tab->n) return;
    const uint64_t *restrict xa = tab->x[q];
    uint64_t *restrict za = tab->z[q];
    uint64_t *restrict r = tab->r;
    const size_t words = tab->words;
    for (size_t w = 0; w < words; ++w) {
        uint64_t xv = xa[w];
        uint64_t zv = za[w];
        r[w] ^= xv & zv;
        za[w] = zv ^ xv;
    }
}

void phase_clifford_sdg(phase_clifford_t *tab, uint32_t q) {
    if (!tab || q >= tab->n) return;
    const uint64_t *restrict xa = tab->x[q];
    uint64_t *restrict za = tab->z[q];
    uint64_t *restrict r = tab->r;
    const size_t words = tab->words;
    for (size_t w = 0; w < words; ++w) {
        uint64_t xv = xa[w];
        uint64_t zv = za[w];
        r[w] ^= xv & ~zv;
        za[w] = zv ^ xv;
    }
}

void phase_clifford_x(phase_clifford_t *tab, uint32_t q) {
    if (!tab || q >= tab->n) return;
    const uint64_t *restrict za = tab->z[q];
    uint64_t *restrict r = tab->r;
    const size_t words = tab->words;
    for (size_t w = 0; w < words; ++w) {
        r[w] ^= za[w];
    }
}

void phase_clifford_z(phase_clifford_t *tab, uint32_t q) {
    if (!tab || q >= tab->n) return;
    const uint64_t *restrict xa = tab->x[q];
    uint64_t *restrict r = tab->r;
    const size_t words = tab->words;
    for (size_t w = 0; w < words; ++w) {
        r[w] ^= xa[w];
    }
}

void phase_clifford_y(phase_clifford_t *tab, uint32_t q) {
    if (!tab || q >= tab->n) return;
    const uint64_t *restrict xa = tab->x[q];
    const uint64_t *restrict za = tab->z[q];
    uint64_t *restrict r = tab->r;
    const size_t words = tab->words;
    for (size_t w = 0; w < words; ++w) {
        r[w] ^= xa[w] ^ za[w];
    }
}

void phase_clifford_cnot(phase_clifford_t *tab, uint32_t ctrl, uint32_t targ) {
    if (!tab || ctrl >= tab->n || targ >= tab->n || ctrl == targ) return;
    const uint64_t *restrict xc = tab->x[ctrl];
    uint64_t *restrict xt = tab->x[targ];
    uint64_t *restrict zc = tab->z[ctrl];
    const uint64_t *restrict zt = tab->z[targ];
    uint64_t *restrict r = tab->r;
    const size_t words = tab->words;
    for (size_t w = 0; w < words; ++w) {
        uint64_t xcv = xc[w];
        uint64_t zcv = zc[w];
        uint64_t xtv = xt[w];
        uint64_t ztv = zt[w];
        r[w] ^= xcv & ztv & (xtv ^ zcv ^ ~0ULL);
        xt[w] = xtv ^ xcv;
        zc[w] = zcv ^ ztv;
    }
}

void phase_clifford_cz(phase_clifford_t *tab, uint32_t a, uint32_t b) {
    if (!tab || a >= tab->n || b >= tab->n || a == b) return;
    const size_t words = tab->words;
    const uint64_t * restrict xa = tab->x[a];
    const uint64_t * restrict xb = tab->x[b];
    uint64_t * restrict za = tab->z[a];
    uint64_t * restrict zb = tab->z[b];
    uint64_t * restrict r = tab->r;
    for (size_t w = 0; w < words; ++w) {
        uint64_t xav = xa[w];
        uint64_t xbv = xb[w];
        uint64_t zav = za[w];
        uint64_t zbv = zb[w];
        r[w] ^= xav & xbv & (zav ^ zbv);
        za[w] = zav ^ xbv;
        zb[w] = zbv ^ xav;
    }
}

void phase_clifford_swap(phase_clifford_t *tab, uint32_t a, uint32_t b) {
    if (!tab || a >= tab->n || b >= tab->n || a == b) return;
    uint64_t *tx = tab->x[a];
    tab->x[a] = tab->x[b];
    tab->x[b] = tx;
    uint64_t *tz = tab->z[a];
    tab->z[a] = tab->z[b];
    tab->z[b] = tz;
}

static size_t cliff_find_anticommuting_stabilizer(const phase_clifford_t *tab, uint32_t a) {
    const size_t n = (size_t)tab->n;
    const uint64_t *xa = tab->x[a];
    const size_t w_start = n >> 6u;
    const size_t bit_start = n & 63u;
    for (size_t w = w_start; w < tab->words; ++w) {
        uint64_t word = xa[w];
        if (w == w_start && bit_start > 0u) {
            word &= ~((1ULL << bit_start) - 1ULL);
        }
        if (word != 0ULL) {
            size_t p = (w << 6u) + (size_t)__builtin_ctzll(word);
            if (p < 2u * n) {
                return p;
            }
        }
    }
    return SIZE_MAX;
}

static bool cliff_deterministic_z_outcome_bufs(
    const phase_clifford_t *tab,
    uint32_t a,
    uint32_t *destabs,
    uint8_t *sx,
    uint8_t *sz
) {
    const size_t n = (size_t)tab->n;
    const uint64_t *xa = tab->x[a];
    const size_t max_w = (n + 63u) >> 6u;

    size_t d_count = 0u;
    for (size_t w = 0; w < max_w; ++w) {
        uint64_t word = xa[w];
        if ((w + 1u) * 64u > n) {
            size_t rem = n - w * 64u;
            if (rem < 64u) {
                word &= (1ULL << rem) - 1ULL;
            }
        }
        while (word != 0ULL) {
            size_t tz = (size_t)__builtin_ctzll(word);
            destabs[d_count++] = (uint32_t)((w << 6u) + tz);
            word &= word - 1ULL;
        }
    }
    if (d_count == 0u) {
        return false;
    }

    (void)sx;
    (void)sz;
    int phase_mod4 = 0;
    const uint64_t * restrict r = tab->r;
    for (size_t idx = 0; idx < d_count; ++idx) {
        const size_t s = n + (size_t)destabs[idx];
        if (cliff_get_bit(r, s)) {
            phase_mod4 += 2;
        }
    }
    for (size_t q = 0; q < n; ++q) {
        const uint64_t * restrict xq = tab->x[q];
        const uint64_t * restrict zq = tab->z[q];
        bool acc_x = false;
        bool acc_z = false;
        for (size_t idx = 0; idx < d_count; ++idx) {
            const size_t s = n + (size_t)destabs[idx];
            bool x1 = cliff_get_bit(xq, s);
            bool z1 = cliff_get_bit(zq, s);
            if (!x1 && !z1) continue;
            phase_mod4 += cliff_pauli_g(x1, z1, acc_x, acc_z);
            acc_x ^= x1;
            acc_z ^= z1;
        }
    }
    int rem = ((phase_mod4 % 4) + 4) % 4;
    return rem == 2;
}

int32_t phase_clifford_expect_z(const phase_clifford_t *tab, uint32_t q) {
    if (!tab || q >= tab->n) return 0;
    if (cliff_find_anticommuting_stabilizer(tab, q) != SIZE_MAX) {
        return 0;
    }
    const size_t n = (size_t)tab->n;
    if (n <= 512u) {
        uint32_t destabs[512];
        uint8_t sx[512];
        uint8_t sz[512];
        return cliff_deterministic_z_outcome_bufs(tab, q, destabs, sx, sz) ? -1 : 1;
    }
    uint32_t *destabs = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint8_t *sx = (uint8_t *)malloc(n * sizeof(uint8_t));
    uint8_t *sz = (uint8_t *)malloc(n * sizeof(uint8_t));
    if (!destabs || !sx || !sz) {
        free(destabs);
        free(sx);
        free(sz);
        abort();
    }
    bool res = cliff_deterministic_z_outcome_bufs(tab, q, destabs, sx, sz);
    free(destabs);
    free(sx);
    free(sz);
    return res ? -1 : 1;
}

bool phase_clifford_measure_z_forced(
    phase_clifford_t *tab,
    uint32_t q_idx,
    bool forced_random_bit,
    bool *out_is_deterministic
) {
    if (!tab || q_idx >= tab->n) {
        if (out_is_deterministic) *out_is_deterministic = true;
        return false;
    }
    const size_t n = (size_t)tab->n;
    const size_t words = tab->words;
    const size_t p = cliff_find_anticommuting_stabilizer(tab, q_idx);
    if (p == SIZE_MAX) {
        if (out_is_deterministic) *out_is_deterministic = true;
        return cliff_deterministic_z_outcome_bufs(
            tab, q_idx, tab->scratch_destabs, tab->scratch_sx, tab->scratch_sz
        );
    }

    uint64_t *mask = tab->scratch_mask;
    uint64_t *c0 = tab->scratch_c0;
    uint64_t *c1 = tab->scratch_c1;
    memcpy(mask, tab->x[q_idx], words * sizeof(uint64_t));
    cliff_set_bit(mask, p, false);
    cliff_set_bit(mask, p - n, false);
    memset(c0, 0, words * sizeof(uint64_t));
    memset(c1, 0, words * sizeof(uint64_t));

    const bool r_p = cliff_get_bit(tab->r, p);
    for (size_t q = 0; q < n; ++q) {
        const bool xp = cliff_get_bit(tab->x[q], p);
        const bool zp = cliff_get_bit(tab->z[q], p);
        if (!xp && !zp) continue;
        uint64_t *restrict xq = tab->x[q];
        uint64_t *restrict zq = tab->z[q];
        for (size_t w = 0; w < words; ++w) {
            const uint64_t m = mask[w];
            if (m == 0ULL) continue;
            const uint64_t x2 = xq[w];
            const uint64_t z2 = zq[w];
            uint64_t pos, neg;
            if (xp && zp) {
                pos = z2 & ~x2;
                neg = x2 & ~z2;
            } else if (xp) {
                pos = z2 & x2;
                neg = z2 & ~x2;
            } else {
                pos = x2 & ~z2;
                neg = x2 & z2;
            }
            const uint64_t pm = pos & m;
            const uint64_t nm = neg & m;
            c1[w] ^= (c0[w] & pm) | ((~c0[w]) & nm);
            c0[w] ^= pm | nm;
            if (xp) xq[w] ^= m;
            if (zp) zq[w] ^= m;
        }
    }

    for (size_t w = 0; w < words; ++w) {
        const uint64_t m = mask[w];
        if (m != 0ULL) {
            const uint64_t rp_m = r_p ? m : 0ULL;
            tab->r[w] ^= (c1[w] & m) ^ rp_m;
        }
    }

    const size_t d_row = p - n;
    for (size_t q = 0; q < n; ++q) {
        const bool xp = cliff_get_bit(tab->x[q], p);
        const bool zp = cliff_get_bit(tab->z[q], p);
        cliff_set_bit(tab->x[q], d_row, xp);
        cliff_set_bit(tab->z[q], d_row, zp);
        cliff_set_bit(tab->x[q], p, false);
        cliff_set_bit(tab->z[q], p, q == (size_t)q_idx);
    }
    cliff_set_bit(tab->r, d_row, r_p);
    cliff_set_bit(tab->r, p, forced_random_bit);

    if (out_is_deterministic) *out_is_deterministic = false;
    return forced_random_bit;
}

static _Atomic uint64_t g_clifford_thread_seed_ctr = 1ULL;
static _Thread_local uint64_t g_clifford_tls_rng = 0ULL;

bool phase_clifford_measure_z(
    phase_clifford_t *tab,
    uint32_t q,
    uint64_t *rng_state,
    bool *out_is_deterministic
) {
    uint64_t *st = rng_state;
    if (!st) {
        if (g_clifford_tls_rng == 0ULL) {
            uint64_t tid_seq = atomic_fetch_add_explicit(&g_clifford_thread_seed_ctr, 1ULL, memory_order_relaxed);
            uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (tid_seq * 0xbf58476d1ce4e5b9ULL);
            g_clifford_tls_rng = cliff_splitmix64_next(&seed);
            if (g_clifford_tls_rng == 0ULL) g_clifford_tls_rng = 0x9e3779b97f4a7c15ULL;
        }
        st = &g_clifford_tls_rng;
    }
    bool bit = (cliff_splitmix64_next(st) & 1ULL) != 0ULL;
    return phase_clifford_measure_z_forced(tab, q, bit, out_is_deterministic);
}

void phase_clifford_reset_z(
    phase_clifford_t *tab,
    uint32_t q,
    uint64_t *rng_state
) {
    if (!tab || q >= tab->n) return;
    if (phase_clifford_measure_z(tab, q, rng_state, NULL)) {
        phase_clifford_x(tab, q);
    }
}

size_t phase_clifford_sample_syndrome(
    phase_clifford_t *tab,
    const uint32_t *ancillas,
    size_t num_ancillas,
    uint64_t *rng_state,
    uint8_t *out_bits,
    bool reset_ancillas
) {
    if (!tab || !ancillas || num_ancillas == 0u) return 0u;
    size_t ones = 0u;
    for (size_t i = 0; i < num_ancillas; ++i) {
        bool bit = phase_clifford_measure_z(tab, ancillas[i], rng_state, NULL);
        if (out_bits) out_bits[i] = bit ? 1u : 0u;
        if (bit) {
            ++ones;
            if (reset_ancillas) {
                phase_clifford_x(tab, ancillas[i]);
            }
        }
    }
    return ones;
}
