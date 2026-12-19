#include "phase_gpu_kernel_simd.h"

#include <math.h>
#include <string.h>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PHASE_GPU_HAS_NEON 1
#elif defined(__AVX512F__)
#include <immintrin.h>
#define PHASE_GPU_HAS_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define PHASE_GPU_HAS_AVX2 1
#endif

const char *phase_gpu_simd_isa_name(void) {
#if defined(PHASE_GPU_HAS_NEON)
    return "ARM64-NEON";
#elif defined(PHASE_GPU_HAS_AVX512)
    return "x86_64-AVX512F";
#elif defined(PHASE_GPU_HAS_AVX2)
    return "x86_64-AVX2";
#else
    return "portable-scalar";
#endif
}

uint64_t phase_gpu_checksum_f32(const float *buf, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        int32_t q = (int32_t)lrintf(buf[i] * 1024.0f);
        h ^= (uint64_t)(uint32_t)q;
        h *= 1099511628211ULL;
    }
    return h;
}

double phase_gpu_saxpy_relu_l2_scalar(
    const float *x, const float *b, float *y, size_t n, float alpha, float neg_slope) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float v = alpha * x[i] + b[i];
        float r = (v > 0.0f) ? v : (neg_slope * v);
        y[i] = r;
        acc += (double)r * (double)r;
    }
    return acc;
}

double phase_gpu_saxpy_relu_l2_simd(
    const float *x, const float *b, float *y, size_t n, float alpha, float neg_slope) {
#if defined(PHASE_GPU_HAS_NEON)
    size_t i = 0;
    float32x4_t valpha = vdupq_n_f32(alpha);
    float32x4_t vslope = vdupq_n_f32(neg_slope);
    float32x4_t vzero = vdupq_n_f32(0.0f);
    float64x2_t vacc0 = vdupq_n_f64(0.0);
    float64x2_t vacc1 = vdupq_n_f64(0.0);

    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vb = vld1q_f32(b + i);
        float32x4_t vv = vfmaq_f32(vb, valpha, vx);
        uint32x4_t mask = vcgtq_f32(vv, vzero);
        float32x4_t vneg = vmulq_f32(vv, vslope);
        float32x4_t vr = vbslq_f32(mask, vv, vneg);
        vst1q_f32(y + i, vr);

        float64x2_t lo = vcvt_f64_f32(vget_low_f32(vr));
        float64x2_t hi = vcvt_f64_f32(vget_high_f32(vr));
        vacc0 = vfmaq_f64(vacc0, lo, lo);
        vacc1 = vfmaq_f64(vacc1, hi, hi);
    }
    double acc = vaddvq_f64(vaddq_f64(vacc0, vacc1));
    for (; i < n; ++i) {
        float v = alpha * x[i] + b[i];
        float r = (v > 0.0f) ? v : (neg_slope * v);
        y[i] = r;
        acc += (double)r * (double)r;
    }
    return acc;
#elif defined(PHASE_GPU_HAS_AVX512)
    size_t i = 0;
    __m512 valpha = _mm512_set1_ps(alpha);
    __m512 vslope = _mm512_set1_ps(neg_slope);
    __m512 vzero = _mm512_setzero_ps();
    __m512d vacc0 = _mm512_setzero_pd();
    __m512d vacc1 = _mm512_setzero_pd();

    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        __m512 vv = _mm512_fmadd_ps(valpha, vx, vb);
        __mmask16 m = _mm512_cmp_ps_mask(vv, vzero, _CMP_GT_OQ);
        __m512 vr = _mm512_mask_mul_ps(vv, ~m, vv, vslope);
        _mm512_storeu_ps(y + i, vr);

        __m512d lo = _mm512_cvtps_pd(_mm512_castps512_ps256(vr));
        __m512d hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vr, 1));
        vacc0 = _mm512_fmadd_pd(lo, lo, vacc0);
        vacc1 = _mm512_fmadd_pd(hi, hi, vacc1);
    }
    double acc = _mm512_reduce_add_pd(_mm512_add_pd(vacc0, vacc1));
    for (; i < n; ++i) {
        float v = alpha * x[i] + b[i];
        float r = (v > 0.0f) ? v : (neg_slope * v);
        y[i] = r;
        acc += (double)r * (double)r;
    }
    return acc;
#else
    return phase_gpu_saxpy_relu_l2_scalar(x, b, y, n, alpha, neg_slope);
#endif
}

typedef struct {
    const float *x;
    const float *b;
    float *y;
    size_t n;
    size_t chunk_sz;
    float alpha;
    float neg_slope;
    double *partials;
} SaxpyCtx;

#if defined(__APPLE__)
static void saxpy_worker(void *raw, size_t tid) {
    SaxpyCtx *ctx = (SaxpyCtx *)raw;
    size_t start = tid * ctx->chunk_sz;
    if (start >= ctx->n) {
        ctx->partials[tid] = 0.0;
        return;
    }
    size_t len = ctx->chunk_sz;
    if (start + len > ctx->n) len = ctx->n - start;
    ctx->partials[tid] = phase_gpu_saxpy_relu_l2_simd(
        ctx->x + start, ctx->b + start, ctx->y + start, len, ctx->alpha, ctx->neg_slope);
}
#endif

double phase_gpu_saxpy_relu_l2_par(
    const float *x, const float *b, float *y, size_t n, float alpha, float neg_slope) {
#if defined(__APPLE__)
    if (n < 65536) {
        return phase_gpu_saxpy_relu_l2_simd(x, b, y, n, alpha, neg_slope);
    }
    const size_t nchunks = 32;
    size_t chunk_sz = (n + nchunks - 1) / nchunks;
    chunk_sz = (chunk_sz + 15U) & ~15U;
    size_t actual_chunks = (n + chunk_sz - 1) / chunk_sz;
    double partials[32] = {0};
    SaxpyCtx ctx = { x, b, y, n, chunk_sz, alpha, neg_slope, partials };
    dispatch_apply_f(
        actual_chunks,
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
        &ctx,
        saxpy_worker);
    double acc = 0.0;
    for (size_t i = 0; i < actual_chunks; ++i) acc += partials[i];
    return acc;
#else
    return phase_gpu_saxpy_relu_l2_simd(x, b, y, n, alpha, neg_slope);
#endif
}

static inline float phase_hsilu_scalar(float h) {
    float g = (h + 3.0f) * (1.0f / 6.0f);
    if (g < 0.0f) g = 0.0f;
    if (g > 1.0f) g = 1.0f;
    return h * g;
}

double phase_gpu_rmsnorm_hsilu_scalar(
    const float *x, const float *w, float *y, size_t rows, size_t cols, float eps) {
    if (rows == 0 || cols == 0) return 0.0;
    double total = 0.0;
    float inv_cols = 1.0f / (float)cols;
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x + r * cols;
        float *yr = y + r * cols;
        double ss = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            double v = (double)xr[c];
            ss += v * v;
        }
        float inv_rms = 1.0f / sqrtf((float)ss * inv_cols + eps);
        double row_sum = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            float h = xr[c] * inv_rms * w[c];
            float out = phase_hsilu_scalar(h);
            yr[c] = out;
            row_sum += (double)out;
        }
        total += row_sum;
    }
    return total;
}

double phase_gpu_rmsnorm_hsilu_simd(
    const float *x, const float *w, float *y, size_t rows, size_t cols, float eps) {
#if defined(PHASE_GPU_HAS_NEON)
    if (rows == 0 || cols == 0) return 0.0;
    double total = 0.0;
    float inv_cols = 1.0f / (float)cols;
    float32x4_t vthree = vdupq_n_f32(3.0f);
    float32x4_t vinv6 = vdupq_n_f32(1.0f / 6.0f);
    float32x4_t vzero = vdupq_n_f32(0.0f);
    float32x4_t vone = vdupq_n_f32(1.0f);

    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x + r * cols;
        float *yr = y + r * cols;
        size_t c = 0;
        float64x2_t vss0 = vdupq_n_f64(0.0);
        float64x2_t vss1 = vdupq_n_f64(0.0);
        for (; c + 4 <= cols; c += 4) {
            float32x4_t vx = vld1q_f32(xr + c);
            float64x2_t lo = vcvt_f64_f32(vget_low_f32(vx));
            float64x2_t hi = vcvt_f64_f32(vget_high_f32(vx));
            vss0 = vfmaq_f64(vss0, lo, lo);
            vss1 = vfmaq_f64(vss1, hi, hi);
        }
        double ss = vaddvq_f64(vaddq_f64(vss0, vss1));
        for (; c < cols; ++c) {
            double v = (double)xr[c];
            ss += v * v;
        }
        float inv_rms = 1.0f / sqrtf((float)ss * inv_cols + eps);
        float32x4_t vir = vdupq_n_f32(inv_rms);

        c = 0;
        float64x2_t rsum0 = vdupq_n_f64(0.0);
        float64x2_t rsum1 = vdupq_n_f64(0.0);
        for (; c + 4 <= cols; c += 4) {
            float32x4_t vx = vld1q_f32(xr + c);
            float32x4_t vw = vld1q_f32(w + c);
            float32x4_t vh = vmulq_f32(vmulq_f32(vx, vir), vw);
            float32x4_t vg = vmulq_f32(vaddq_f32(vh, vthree), vinv6);
            vg = vminq_f32(vmaxq_f32(vg, vzero), vone);
            float32x4_t vo = vmulq_f32(vh, vg);
            vst1q_f32(yr + c, vo);
            rsum0 = vaddq_f64(rsum0, vcvt_f64_f32(vget_low_f32(vo)));
            rsum1 = vaddq_f64(rsum1, vcvt_f64_f32(vget_high_f32(vo)));
        }
        double row_sum = vaddvq_f64(vaddq_f64(rsum0, rsum1));
        for (; c < cols; ++c) {
            float h = xr[c] * inv_rms * w[c];
            float out = phase_hsilu_scalar(h);
            yr[c] = out;
            row_sum += (double)out;
        }
        total += row_sum;
    }
    return total;
#else
    return phase_gpu_rmsnorm_hsilu_scalar(x, w, y, rows, cols, eps);
#endif
}

typedef struct {
    const float *x;
    const float *w;
    float *y;
    size_t rows;
    size_t cols;
    float eps;
    double *partials;
} RmsCtx;

#if defined(__APPLE__)
static void rms_worker(void *raw, size_t r) {
    RmsCtx *ctx = (RmsCtx *)raw;
    ctx->partials[r] = phase_gpu_rmsnorm_hsilu_simd(
        ctx->x + r * ctx->cols, ctx->w, ctx->y + r * ctx->cols, 1, ctx->cols, ctx->eps);
}
#endif

double phase_gpu_rmsnorm_hsilu_par(
    const float *x, const float *w, float *y, size_t rows, size_t cols, float eps) {
#if defined(__APPLE__)
    if (rows < 8 || rows > 128 || rows * cols < 65536) {
        return phase_gpu_rmsnorm_hsilu_simd(x, w, y, rows, cols, eps);
    }
    double partials[128] = {0};
    RmsCtx ctx = { x, w, y, rows, cols, eps, partials };
    dispatch_apply_f(
        rows,
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
        &ctx,
        rms_worker);
    double total = 0.0;
    for (size_t r = 0; r < rows; ++r) total += partials[r];
    return total;
#else
    return phase_gpu_rmsnorm_hsilu_simd(x, w, y, rows, cols, eps);
#endif
}

void phase_gpu_stencil2d_5pt_scalar(const float *src, float *dst, size_t h, size_t w) {
    if (h == 0 || w == 0) return;
    if (h < 3 || w < 3) {
        memcpy(dst, src, h * w * sizeof(float));
        return;
    }
    memcpy(dst, src, w * sizeof(float));
    memcpy(dst + (h - 1) * w, src + (h - 1) * w, w * sizeof(float));
    for (size_t r = 1; r + 1 < h; ++r) {
        const float *up = src + (r - 1) * w;
        const float *mid = src + r * w;
        const float *dn = src + (r + 1) * w;
        float *out = dst + r * w;
        out[0] = mid[0];
        out[w - 1] = mid[w - 1];
        for (size_t c = 1; c + 1 < w; ++c) {
            out[c] = 0.5f * mid[c] + 0.125f * (up[c] + dn[c] + mid[c - 1] + mid[c + 1]);
        }
    }
}

static void stencil_row_simd(const float *src, float *dst, size_t r, size_t w) {
    const float *up = src + (r - 1) * w;
    const float *mid = src + r * w;
    const float *dn = src + (r + 1) * w;
    float *out = dst + r * w;
    out[0] = mid[0];
    out[w - 1] = mid[w - 1];
    size_t c = 1;
#if defined(PHASE_GPU_HAS_NEON)
    if (w >= 12) {
        /* Align SIMD loop to c=4 (16B aligned for pow2 widths), then use a
         * sliding-window vextq_f32 register shift so mid is loaded once per 4 floats
         * instead of 3 overlapping unaligned loads. */
        for (; c < 4; ++c) {
            out[c] = 0.5f * mid[c] + 0.125f * (up[c] + dn[c] + mid[c - 1] + mid[c + 1]);
        }
        float32x4_t half = vdupq_n_f32(0.5f);
        float32x4_t eighth = vdupq_n_f32(0.125f);
        float32x4_t prev_m = vld1q_f32(mid + c - 4);
        float32x4_t curr_m = vld1q_f32(mid + c);
        for (; c + 8 <= w - 1; c += 4) {
            float32x4_t next_m = vld1q_f32(mid + c + 4);
            float32x4_t vl = vextq_f32(prev_m, curr_m, 3);
            float32x4_t vr = vextq_f32(curr_m, next_m, 1);
            float32x4_t vu = vld1q_f32(up + c);
            float32x4_t vd = vld1q_f32(dn + c);
            float32x4_t s = vaddq_f32(vaddq_f32(vaddq_f32(vu, vd), vl), vr);
            float32x4_t res = vfmaq_f32(vmulq_f32(s, eighth), curr_m, half);
            vst1q_f32(out + c, res);
            prev_m = curr_m;
            curr_m = next_m;
        }
    }
#endif
    for (; c + 1 < w; ++c) {
        out[c] = 0.5f * mid[c] + 0.125f * (up[c] + dn[c] + mid[c - 1] + mid[c + 1]);
    }
}

void phase_gpu_stencil2d_5pt_simd(const float *src, float *dst, size_t h, size_t w) {
    if (h == 0 || w == 0) return;
    if (h < 3 || w < 3) {
        memcpy(dst, src, h * w * sizeof(float));
        return;
    }
    memcpy(dst, src, w * sizeof(float));
    memcpy(dst + (h - 1) * w, src + (h - 1) * w, w * sizeof(float));
    for (size_t r = 1; r + 1 < h; ++r) {
        stencil_row_simd(src, dst, r, w);
    }
}

typedef struct {
    const float *src;
    float *dst;
    size_t w;
} StencilCtx;

#if defined(__APPLE__)
static void stencil_worker(void *raw, size_t idx) {
    StencilCtx *ctx = (StencilCtx *)raw;
    stencil_row_simd(ctx->src, ctx->dst, idx + 1, ctx->w);
}
#endif

void phase_gpu_stencil2d_5pt_par(const float *src, float *dst, size_t h, size_t w) {
    if (h == 0 || w == 0) return;
    if (h < 3 || w < 3) {
        memcpy(dst, src, h * w * sizeof(float));
        return;
    }
#if defined(__APPLE__)
    if (h * w < 65536) {
        phase_gpu_stencil2d_5pt_simd(src, dst, h, w);
        return;
    }
    memcpy(dst, src, w * sizeof(float));
    memcpy(dst + (h - 1) * w, src + (h - 1) * w, w * sizeof(float));
    StencilCtx ctx = { src, dst, w };
    dispatch_apply_f(
        h - 2,
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
        &ctx,
        stencil_worker);
#else
    phase_gpu_stencil2d_5pt_simd(src, dst, h, w);
#endif
}

static uint64_t fnv_i8(const int8_t *q, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0u; i < n; ++i) {
        h ^= (uint64_t)(uint8_t)q[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fold_row_hashes(const uint64_t *rh, size_t rows) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t r = 0u; r < rows; ++r) {
        h ^= rh[r];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t phase_gpu_absmean_quant_i8_scalar(
    const float *x, int8_t *q, float *inv_scales, size_t rows, size_t cols
) {
    for (size_t r = 0u; r < rows; ++r) {
        const float *xr = x + r * cols;
        int8_t *qr = q + r * cols;
        double sum_abs = 0.0;
        for (size_t i = 0u; i < cols; ++i) {
            float v = xr[i];
            if (isfinite(v)) sum_abs += (double)fabsf(v);
        }
        double mean_abs = (cols > 0u) ? (sum_abs / (double)cols) : 0.0;
        float scale = (mean_abs > 1e-6) ? (float)(127.0 / mean_abs) : 0.0f;
        inv_scales[r] = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        for (size_t i = 0u; i < cols; ++i) {
            float v = xr[i];
            float s = isfinite(v) ? (v * scale) : 0.0f;
            if (s > 127.0f) s = 127.0f;
            if (s < -127.0f) s = -127.0f;
            qr[i] = (int8_t)lrintf(s);
        }
    }
    uint64_t h = 1469598103934665603ULL;
    for (size_t r = 0u; r < rows; ++r) {
        h ^= fnv_i8(q + r * cols, cols);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t phase_gpu_absmean_quant_i8_simd(
    const float *x, int8_t *q, float *inv_scales, size_t rows, size_t cols
) {
    for (size_t r = 0u; r < rows; ++r) {
        const float *xr = x + r * cols;
        int8_t *qr = q + r * cols;
        float sum_abs = 0.0f;
        size_t i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (; i + 16u <= cols; i += 16u) {
            a0 = vaddq_f32(a0, vabsq_f32(vld1q_f32(xr + i)));
            a1 = vaddq_f32(a1, vabsq_f32(vld1q_f32(xr + i + 4u)));
            a2 = vaddq_f32(a2, vabsq_f32(vld1q_f32(xr + i + 8u)));
            a3 = vaddq_f32(a3, vabsq_f32(vld1q_f32(xr + i + 12u)));
        }
        for (; i + 8u <= cols; i += 8u) {
            a0 = vaddq_f32(a0, vabsq_f32(vld1q_f32(xr + i)));
            a1 = vaddq_f32(a1, vabsq_f32(vld1q_f32(xr + i + 4u)));
        }
        sum_abs = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
        for (; i < cols; ++i) {
            float v = xr[i];
            if (isfinite(v)) sum_abs += fabsf(v);
        }
        float mean_abs = (cols > 0u) ? (sum_abs / (float)cols) : 0.0f;
        /* Fallback to exact scalar if NaN/Inf tainted vector reduction */
        if (!isfinite(mean_abs)) {
            double ds = 0.0;
            for (size_t k = 0u; k < cols; ++k) {
                if (isfinite(xr[k])) ds += (double)fabsf(xr[k]);
            }
            mean_abs = (cols > 0u) ? (float)(ds / (double)cols) : 0.0f;
        }
        float scale = (mean_abs > 1e-6f) ? (127.0f / mean_abs) : 0.0f;
        inv_scales[r] = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vscale = vdupq_n_f32(scale);
        float32x4_t vlo = vdupq_n_f32(-127.0f);
        float32x4_t vhi = vdupq_n_f32(127.0f);
        for (; i + 16u <= cols; i += 16u) {
            float32x4_t s0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i), vscale), vlo), vhi);
            float32x4_t s1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i + 4u), vscale), vlo), vhi);
            float32x4_t s2 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i + 8u), vscale), vlo), vhi);
            float32x4_t s3 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i + 12u), vscale), vlo), vhi);
            int16x8_t lo16 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(s0)), vqmovn_s32(vcvtnq_s32_f32(s1)));
            int16x8_t hi16 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(s2)), vqmovn_s32(vcvtnq_s32_f32(s3)));
            vst1q_s8(qr + i, vcombine_s8(vqmovn_s16(lo16), vqmovn_s16(hi16)));
        }
        for (; i + 8u <= cols; i += 8u) {
            float32x4_t s0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i), vscale), vlo), vhi);
            float32x4_t s1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i + 4u), vscale), vlo), vhi);
            int16x8_t i16 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(s0)), vqmovn_s32(vcvtnq_s32_f32(s1)));
            vst1_s8(qr + i, vqmovn_s16(i16));
        }
#endif
        for (; i < cols; ++i) {
            float v = xr[i];
            float s = isfinite(v) ? (v * scale) : 0.0f;
            if (s > 127.0f) s = 127.0f;
            if (s < -127.0f) s = -127.0f;
            qr[i] = (int8_t)lrintf(s);
        }
    }
    uint64_t h = 1469598103934665603ULL;
    for (size_t r = 0u; r < rows; ++r) {
        h ^= fnv_i8(q + r * cols, cols);
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    const float *x;
    int8_t *q;
    float *inv_scales;
    uint64_t *row_hashes;
    size_t cols;
} AbsmeanCtx;

#if defined(__APPLE__)
static void absmean_quant_i8_row_simd(
    const float *xr, int8_t *qr, float *inv_scale_out, size_t cols
) {
    float sum_abs = 0.0f;
    size_t i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    for (; i + 16u <= cols; i += 16u) {
        a0 = vaddq_f32(a0, vabsq_f32(vld1q_f32(xr + i)));
        a1 = vaddq_f32(a1, vabsq_f32(vld1q_f32(xr + i + 4u)));
        a2 = vaddq_f32(a2, vabsq_f32(vld1q_f32(xr + i + 8u)));
        a3 = vaddq_f32(a3, vabsq_f32(vld1q_f32(xr + i + 12u)));
    }
    for (; i + 8u <= cols; i += 8u) {
        a0 = vaddq_f32(a0, vabsq_f32(vld1q_f32(xr + i)));
        a1 = vaddq_f32(a1, vabsq_f32(vld1q_f32(xr + i + 4u)));
    }
    sum_abs = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
    for (; i < cols; ++i) {
        float v = xr[i];
        if (isfinite(v)) sum_abs += fabsf(v);
    }
    float mean_abs = (cols > 0u) ? (sum_abs / (float)cols) : 0.0f;
    if (!isfinite(mean_abs)) {
        double ds = 0.0;
        for (size_t k = 0u; k < cols; ++k) {
            if (isfinite(xr[k])) ds += (double)fabsf(xr[k]);
        }
        mean_abs = (cols > 0u) ? (float)(ds / (double)cols) : 0.0f;
    }
    float scale = (mean_abs > 1e-6f) ? (127.0f / mean_abs) : 0.0f;
    *inv_scale_out = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vscale = vdupq_n_f32(scale);
    float32x4_t vlo = vdupq_n_f32(-127.0f);
    float32x4_t vhi = vdupq_n_f32(127.0f);
    for (; i + 16u <= cols; i += 16u) {
        float32x4_t s0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i), vscale), vlo), vhi);
        float32x4_t s1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i + 4u), vscale), vlo), vhi);
        float32x4_t s2 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i + 8u), vscale), vlo), vhi);
        float32x4_t s3 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i + 12u), vscale), vlo), vhi);
        int16x8_t lo16 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(s0)), vqmovn_s32(vcvtnq_s32_f32(s1)));
        int16x8_t hi16 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(s2)), vqmovn_s32(vcvtnq_s32_f32(s3)));
        vst1q_s8(qr + i, vcombine_s8(vqmovn_s16(lo16), vqmovn_s16(hi16)));
    }
    for (; i + 8u <= cols; i += 8u) {
        float32x4_t s0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i), vscale), vlo), vhi);
        float32x4_t s1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(xr + i + 4u), vscale), vlo), vhi);
        int16x8_t i16 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(s0)), vqmovn_s32(vcvtnq_s32_f32(s1)));
        vst1_s8(qr + i, vqmovn_s16(i16));
    }
#endif
    for (; i < cols; ++i) {
        float v = xr[i];
        float s = isfinite(v) ? (v * scale) : 0.0f;
        if (s > 127.0f) s = 127.0f;
        if (s < -127.0f) s = -127.0f;
        qr[i] = (int8_t)lrintf(s);
    }
}

static void absmean_worker(void *raw, size_t r) {
    AbsmeanCtx *ctx = (AbsmeanCtx *)raw;
    int8_t *qr = ctx->q + r * ctx->cols;
    absmean_quant_i8_row_simd(
        ctx->x + r * ctx->cols,
        qr,
        ctx->inv_scales + r,
        ctx->cols);
    ctx->row_hashes[r] = fnv_i8(qr, ctx->cols);
}
#endif

uint64_t phase_gpu_absmean_quant_i8_par(
    const float *x, int8_t *q, float *inv_scales, size_t rows, size_t cols
) {
#if defined(__APPLE__)
    if (rows < 8u || rows * cols < 65536u) {
        return phase_gpu_absmean_quant_i8_simd(x, q, inv_scales, rows, cols);
    }
    uint64_t stack_rh[128];
    uint64_t *rh = (rows <= 128u) ? stack_rh : (uint64_t *)malloc(rows * sizeof(uint64_t));
    if (!rh) return phase_gpu_absmean_quant_i8_simd(x, q, inv_scales, rows, cols);
    AbsmeanCtx ctx = { x, q, inv_scales, rh, cols };
    dispatch_apply_f(
        rows,
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
        &ctx,
        absmean_worker);
    uint64_t h = fold_row_hashes(rh, rows);
    if (rh != stack_rh) free(rh);
    return h;
#else
    return phase_gpu_absmean_quant_i8_simd(x, q, inv_scales, rows, cols);
#endif
}

/* =========================================================================
 * Fused ReLU^2 Forward + Backward (BitNet b1.58 / Phase-Native LLM MLP)
 * ========================================================================= */
double phase_gpu_relu2_fwd_bwd_scalar(
    const float *x, const float *dy, float *y, float *dx, size_t n) {
    double sum_y = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float xi = x[i];
        float r = (xi > 0.0f) ? xi : 0.0f;
        float yi = r * r;
        y[i] = yi;
        dx[i] = (xi > 0.0f) ? (2.0f * xi * dy[i]) : 0.0f;
        sum_y += (double)yi;
    }
    return sum_y;
}

double phase_gpu_relu2_fwd_bwd_simd(
    const float *x, const float *dy, float *y, float *dx, size_t n) {
#if defined(__aarch64__) || defined(__ARM_NEON)
    size_t i = 0u;
    float32x4_t vzero = vdupq_n_f32(0.0f);
    float32x4_t vtwo = vdupq_n_f32(2.0f);
    float32x4_t vsum0 = vzero;
    float32x4_t vsum1 = vzero;
    for (; i + 8u <= n; i += 8u) {
        float32x4_t vx0 = vld1q_f32(x + i);
        float32x4_t vx1 = vld1q_f32(x + i + 4u);
        float32x4_t vdy0 = vld1q_f32(dy + i);
        float32x4_t vdy1 = vld1q_f32(dy + i + 4u);
        float32x4_t vr0 = vmaxq_f32(vx0, vzero);
        float32x4_t vr1 = vmaxq_f32(vx1, vzero);
        float32x4_t vy0 = vmulq_f32(vr0, vr0);
        float32x4_t vy1 = vmulq_f32(vr1, vr1);
        float32x4_t vdx0 = vmulq_f32(vmulq_f32(vtwo, vr0), vdy0);
        float32x4_t vdx1 = vmulq_f32(vmulq_f32(vtwo, vr1), vdy1);
        vst1q_f32(y + i, vy0);
        vst1q_f32(y + i + 4u, vy1);
        vst1q_f32(dx + i, vdx0);
        vst1q_f32(dx + i + 4u, vdx1);
        vsum0 = vaddq_f32(vsum0, vy0);
        vsum1 = vaddq_f32(vsum1, vy1);
    }
    float tmp[4];
    vst1q_f32(tmp, vaddq_f32(vsum0, vsum1));
    double sum_y = (double)tmp[0] + (double)tmp[1] + (double)tmp[2] + (double)tmp[3];
    for (; i < n; ++i) {
        float xi = x[i];
        float r = (xi > 0.0f) ? xi : 0.0f;
        float yi = r * r;
        y[i] = yi;
        dx[i] = (xi > 0.0f) ? (2.0f * xi * dy[i]) : 0.0f;
        sum_y += (double)yi;
    }
    return sum_y;
#else
    return phase_gpu_relu2_fwd_bwd_scalar(x, dy, y, dx, n);
#endif
}

#if defined(__APPLE__) || defined(__unix__)
#include <pthread.h>
typedef struct {
    const float *x;
    const float *dy;
    float *y;
    float *dx;
    size_t start;
    size_t end;
    double sum_y;
} PhaseRelu2Work;

static void *phase_relu2_worker(void *arg) {
    PhaseRelu2Work *w = (PhaseRelu2Work *)arg;
    size_t cnt = w->end - w->start;
    w->sum_y = phase_gpu_relu2_fwd_bwd_simd(
        w->x + w->start, w->dy + w->start, w->y + w->start, w->dx + w->start, cnt);
    return NULL;
}

double phase_gpu_relu2_fwd_bwd_par(
    const float *x, const float *dy, float *y, float *dx, size_t n) {
    if (n < 65536u) return phase_gpu_relu2_fwd_bwd_simd(x, dy, y, dx, n);
    enum { NTHREADS = 8 };
    pthread_t th[NTHREADS];
    PhaseRelu2Work work[NTHREADS];
    size_t chunk = (n + NTHREADS - 1u) / NTHREADS;
    for (int t = 0; t < NTHREADS; ++t) {
        size_t s = (size_t)t * chunk;
        size_t e = s + chunk;
        if (s > n) s = n;
        if (e > n) e = n;
        work[t] = (PhaseRelu2Work){ x, dy, y, dx, s, e, 0.0 };
        pthread_create(&th[t], NULL, phase_relu2_worker, &work[t]);
    }
    double total = 0.0;
    for (int t = 0; t < NTHREADS; ++t) {
        pthread_join(th[t], NULL);
        total += work[t].sum_y;
    }
    return total;
}
#else
double phase_gpu_relu2_fwd_bwd_par(
    const float *x, const float *dy, float *y, float *dx, size_t n) {
    return phase_gpu_relu2_fwd_bwd_simd(x, dy, y, dx, n);
}
#endif

double phase_gpu_hswiglu_scalar(const float *gate, const float *up, float *y, size_t n) {
    const float inv6 = 1.0f / 6.0f;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float h = (g + 3.0f) * inv6;
        if (h < 0.0f) h = 0.0f;
        if (h > 1.0f) h = 1.0f;
        float yi = (g * h) * up[i];
        y[i] = yi;
        sum += (double)yi;
    }
    return sum;
}

double phase_gpu_hswiglu_simd(const float *gate, const float *up, float *y, size_t n) {
#if defined(__aarch64__) || defined(__ARM_NEON)
    const float inv6 = 1.0f / 6.0f;
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one  = vdupq_n_f32(1.0f);
    const float32x4_t v_three = vdupq_n_f32(3.0f);
    const float32x4_t v_inv6 = vdupq_n_f32(inv6);
    float32x4_t vsum0 = v_zero;
    float32x4_t vsum1 = v_zero;
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        float32x4_t g0 = vld1q_f32(gate + i);
        float32x4_t u0 = vld1q_f32(up + i);
        float32x4_t h0 = vminq_f32(vmaxq_f32(vmulq_f32(vaddq_f32(g0, v_three), v_inv6), v_zero), v_one);
        float32x4_t y0 = vmulq_f32(vmulq_f32(g0, h0), u0);
        vst1q_f32(y + i, y0);
        vsum0 = vaddq_f32(vsum0, y0);

        float32x4_t g1 = vld1q_f32(gate + i + 4u);
        float32x4_t u1 = vld1q_f32(up + i + 4u);
        float32x4_t h1 = vminq_f32(vmaxq_f32(vmulq_f32(vaddq_f32(g1, v_three), v_inv6), v_zero), v_one);
        float32x4_t y1 = vmulq_f32(vmulq_f32(g1, h1), u1);
        vst1q_f32(y + i + 4u, y1);
        vsum1 = vaddq_f32(vsum1, y1);
    }
    float tmp[4];
    vst1q_f32(tmp, vaddq_f32(vsum0, vsum1));
    double sum = (double)tmp[0] + (double)tmp[1] + (double)tmp[2] + (double)tmp[3];
    for (; i < n; ++i) {
        float g = gate[i];
        float h = (g + 3.0f) * inv6;
        if (h < 0.0f) h = 0.0f;
        if (h > 1.0f) h = 1.0f;
        float yi = (g * h) * up[i];
        y[i] = yi;
        sum += (double)yi;
    }
    return sum;
#else
    return phase_gpu_hswiglu_scalar(gate, up, y, n);
#endif
}

#if defined(__APPLE__) || defined(__unix__)
typedef struct {
    const float *gate;
    const float *up;
    float *y;
    size_t start;
    size_t end;
    double sum;
} PhaseHSwiGLUWork;

static void *phase_hswiglu_worker(void *arg) {
    PhaseHSwiGLUWork *w = (PhaseHSwiGLUWork *)arg;
    size_t cnt = w->end - w->start;
    w->sum = phase_gpu_hswiglu_simd(w->gate + w->start, w->up + w->start, w->y + w->start, cnt);
    return NULL;
}

double phase_gpu_hswiglu_par(const float *gate, const float *up, float *y, size_t n) {
    if (n < 65536u) return phase_gpu_hswiglu_simd(gate, up, y, n);
    enum { NTHREADS = 8 };
    pthread_t th[NTHREADS];
    PhaseHSwiGLUWork work[NTHREADS];
    size_t chunk = (n + NTHREADS - 1u) / NTHREADS;
    for (int t = 0; t < NTHREADS; ++t) {
        size_t s = (size_t)t * chunk;
        size_t e = s + chunk;
        if (s > n) s = n;
        if (e > n) e = n;
        work[t] = (PhaseHSwiGLUWork){ gate, up, y, s, e, 0.0 };
        pthread_create(&th[t], NULL, phase_hswiglu_worker, &work[t]);
    }
    double total = 0.0;
    for (int t = 0; t < NTHREADS; ++t) {
        pthread_join(th[t], NULL);
        total += work[t].sum;
    }
    return total;
}
#else
double phase_gpu_hswiglu_par(const float *gate, const float *up, float *y, size_t n) {
    return phase_gpu_hswiglu_simd(gate, up, y, n);
}
#endif

double phase_gpu_hswiglu_fwd_bwd_scalar(
    const float *gate, const float *up, const float *dy,
    float *y, float *dg, float *du, size_t n
) {
    double sum = 0.0;
    const float inv6 = 1.0f / 6.0f;
    for (size_t i = 0u; i < n; ++i) {
        float g = gate[i];
        float u = up[i];
        float d = dy[i];
        float h = (g + 3.0f) * inv6;
        if (h < 0.0f) h = 0.0f;
        if (h > 1.0f) h = 1.0f;
        float gh = g * h;
        float dgh = (g <= -3.0f) ? 0.0f : ((g >= 3.0f) ? 1.0f : (2.0f * g + 3.0f) * inv6);
        float yi = gh * u;
        y[i] = yi;
        dg[i] = d * u * dgh;
        du[i] = d * gh;
        sum += (double)yi;
    }
    return sum;
}

double phase_gpu_hswiglu_fwd_bwd_simd(
    const float *gate, const float *up, const float *dy,
    float *y, float *dg, float *du, size_t n
) {
#if defined(__aarch64__) || defined(__ARM_NEON)
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one  = vdupq_n_f32(1.0f);
    const float32x4_t v_two  = vdupq_n_f32(2.0f);
    const float32x4_t v_three = vdupq_n_f32(3.0f);
    const float32x4_t v_nthree = vdupq_n_f32(-3.0f);
    const float32x4_t v_inv6 = vdupq_n_f32(1.0f / 6.0f);
    double sum = 0.0;
    size_t i = 0u;
    while (i + 4u <= n) {
        size_t chunk_end = i + 1024u;
        if (chunk_end > n) chunk_end = n;
        float32x4_t acc32 = vdupq_n_f32(0.0f);
        for (; i + 4u <= chunk_end; i += 4u) {
            float32x4_t g = vld1q_f32(gate + i);
            float32x4_t u = vld1q_f32(up + i);
            float32x4_t d = vld1q_f32(dy + i);
            float32x4_t h = vmulq_f32(vaddq_f32(g, v_three), v_inv6);
            h = vminq_f32(vmaxq_f32(h, v_zero), v_one);
            float32x4_t gh = vmulq_f32(g, h);
            float32x4_t yi = vmulq_f32(gh, u);
            float32x4_t dgh_mid = vmulq_f32(vmlaq_f32(v_three, v_two, g), v_inv6);
            uint32x4_t m_le = vcleq_f32(g, v_nthree);
            uint32x4_t m_ge = vcgeq_f32(g, v_three);
            float32x4_t dgh = vbslq_f32(m_le, v_zero, vbslq_f32(m_ge, v_one, dgh_mid));
            vst1q_f32(y + i, yi);
            vst1q_f32(dg + i, vmulq_f32(vmulq_f32(d, u), dgh));
            vst1q_f32(du + i, vmulq_f32(d, gh));
            acc32 = vaddq_f32(acc32, yi);
        }
        sum += (double)vaddvq_f32(acc32);
    }
    const float inv6 = 1.0f / 6.0f;
    for (; i < n; ++i) {
        float g = gate[i];
        float u = up[i];
        float d = dy[i];
        float h = (g + 3.0f) * inv6;
        if (h < 0.0f) h = 0.0f;
        if (h > 1.0f) h = 1.0f;
        float gh = g * h;
        float dgh = (g <= -3.0f) ? 0.0f : ((g >= 3.0f) ? 1.0f : (2.0f * g + 3.0f) * inv6);
        float yi = gh * u;
        y[i] = yi;
        dg[i] = d * u * dgh;
        du[i] = d * gh;
        sum += (double)yi;
    }
    return sum;
#else
    return phase_gpu_hswiglu_fwd_bwd_scalar(gate, up, dy, y, dg, du, n);
#endif
}

#if defined(__APPLE__) || defined(__unix__)
typedef struct {
    const float *gate;
    const float *up;
    const float *dy;
    float *y;
    float *dg;
    float *du;
    size_t start;
    size_t end;
    double sum;
} PhaseHSwiGLUFwdBwdWork;

static void *phase_hswiglu_fwd_bwd_worker(void *arg) {
    PhaseHSwiGLUFwdBwdWork *w = (PhaseHSwiGLUFwdBwdWork *)arg;
    size_t cnt = w->end - w->start;
    w->sum = phase_gpu_hswiglu_fwd_bwd_simd(
        w->gate + w->start, w->up + w->start, w->dy + w->start,
        w->y + w->start, w->dg + w->start, w->du + w->start, cnt);
    return NULL;
}

double phase_gpu_hswiglu_fwd_bwd_par(
    const float *gate, const float *up, const float *dy,
    float *y, float *dg, float *du, size_t n
) {
    if (n < 65536u) return phase_gpu_hswiglu_fwd_bwd_simd(gate, up, dy, y, dg, du, n);
    enum { NTHREADS = 8 };
    pthread_t th[NTHREADS];
    PhaseHSwiGLUFwdBwdWork work[NTHREADS];
    size_t chunk = (n + NTHREADS - 1u) / NTHREADS;
    for (int t = 0; t < NTHREADS; ++t) {
        size_t s = (size_t)t * chunk;
        size_t e = s + chunk;
        if (s > n) s = n;
        if (e > n) e = n;
        work[t] = (PhaseHSwiGLUFwdBwdWork){ gate, up, dy, y, dg, du, s, e, 0.0 };
        pthread_create(&th[t], NULL, phase_hswiglu_fwd_bwd_worker, &work[t]);
    }
    double total = 0.0;
    for (int t = 0; t < NTHREADS; ++t) {
        pthread_join(th[t], NULL);
        total += work[t].sum;
    }
    return total;
}
#else
double phase_gpu_hswiglu_fwd_bwd_par(
    const float *gate, const float *up, const float *dy,
    float *y, float *dg, float *du, size_t n
) {
    return phase_gpu_hswiglu_fwd_bwd_simd(gate, up, dy, y, dg, du, n);
}
#endif

double phase_gpu_leaky_relu_l2_scalar(
    const float *x, float *y, float alpha, size_t n) {
    if (!x || !y || n == 0u) return 0.0;
    double l2 = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        float v = x[i];
        float r = (v > 0.0f) ? v : (alpha * v);
        y[i] = r;
        double rd = (double)r;
        l2 += rd * rd;
    }
    return l2;
}

double phase_gpu_leaky_relu_l2_simd(
    const float *x, float *y, float alpha, size_t n) {
    if (!x || !y || n == 0u) return 0.0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t valpha = vdupq_n_f32(alpha);
    double l2 = 0.0;
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vx = vld1q_f32(x + i);
        uint32x4_t mask = vcgtq_f32(vx, vzero);
        float32x4_t vneg = vmulq_f32(vx, valpha);
        float32x4_t vr = vbslq_f32(mask, vx, vneg);
        vst1q_f32(y + i, vr);
        float32x4_t vsq = vmulq_f32(vr, vr);
        float tmp[4];
        vst1q_f32(tmp, vsq);
        l2 += ((double)tmp[0] + (double)tmp[1]) + ((double)tmp[2] + (double)tmp[3]);
    }
    for (; i < n; ++i) {
        float v = x[i];
        float r = (v > 0.0f) ? v : (alpha * v);
        y[i] = r;
        double rd = (double)r;
        l2 += rd * rd;
    }
    return l2;
#else
    return phase_gpu_leaky_relu_l2_scalar(x, y, alpha, n);
#endif
}
