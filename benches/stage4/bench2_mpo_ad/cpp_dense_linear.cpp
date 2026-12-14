#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <iomanip>
#include <iostream>

static constexpr size_t D = 4096;

// Cache-blocked 16-chunk GCD + ARM64 NEON baseline (batch=1 & batch=64)
static void forward_backward_gcd_blocked(
    const float *__restrict__ x,
    const float *__restrict__ w,
    const float *__restrict__ dy,
    float *__restrict__ y,
    float *__restrict__ dx,
    float *__restrict__ dw,
    size_t batch,
    dispatch_queue_t q
) {
    const size_t chunks = 16;
    if (batch == 1) {
        // 1. Forward: y[j] = sum_k x[k] * w[k*D + j] (cache-blocked in k & j, 16 cols/step in NEON regs)
        dispatch_apply(chunks, q, ^(size_t c) {
            size_t j0 = (D * c) / chunks;
            size_t j1 = (D * (c + 1)) / chunks;
            std::memset(y + j0, 0, (j1 - j0) * sizeof(float));
            constexpr size_t BK = 64;
            for (size_t kb = 0; kb < D; kb += BK) {
                for (size_t j = j0; j < j1; j += 16) {
                    float32x4_t y0 = vld1q_f32(y + j);
                    float32x4_t y1 = vld1q_f32(y + j + 4);
                    float32x4_t y2 = vld1q_f32(y + j + 8);
                    float32x4_t y3 = vld1q_f32(y + j + 12);
                    for (size_t k = kb; k < kb + BK; ++k) {
                        float32x4_t vx = vdupq_n_f32(x[k]);
                        const float *wk = w + k * D + j;
                        y0 = vfmaq_f32(y0, vx, vld1q_f32(wk));
                        y1 = vfmaq_f32(y1, vx, vld1q_f32(wk + 4));
                        y2 = vfmaq_f32(y2, vx, vld1q_f32(wk + 8));
                        y3 = vfmaq_f32(y3, vx, vld1q_f32(wk + 12));
                    }
                    vst1q_f32(y + j, y0);
                    vst1q_f32(y + j + 4, y1);
                    vst1q_f32(y + j + 8, y2);
                    vst1q_f32(y + j + 12, y3);
                }
            }
        });
        // 2. Backward dx[k] = sum_j dy[j] * w[k*D + j] (4-row unrolled NEON)
        dispatch_apply(chunks, q, ^(size_t c) {
            size_t k0 = (D * c) / chunks;
            size_t k1 = (D * (c + 1)) / chunks;
            for (size_t k = k0; k < k1; k += 4) {
                const float *w0 = w + (k + 0) * D;
                const float *w1 = w + (k + 1) * D;
                const float *w2 = w + (k + 2) * D;
                const float *w3 = w + (k + 3) * D;
                float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
                float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
                for (size_t j = 0; j < D; j += 8) {
                    float32x4_t d0 = vld1q_f32(dy + j);
                    float32x4_t d1 = vld1q_f32(dy + j + 4);
                    a0 = vfmaq_f32(a0, d0, vld1q_f32(w0 + j));
                    b0 = vfmaq_f32(b0, d1, vld1q_f32(w0 + j + 4));
                    a1 = vfmaq_f32(a1, d0, vld1q_f32(w1 + j));
                    b1 = vfmaq_f32(b1, d1, vld1q_f32(w1 + j + 4));
                    a2 = vfmaq_f32(a2, d0, vld1q_f32(w2 + j));
                    b2 = vfmaq_f32(b2, d1, vld1q_f32(w2 + j + 4));
                    a3 = vfmaq_f32(a3, d0, vld1q_f32(w3 + j));
                    b3 = vfmaq_f32(b3, d1, vld1q_f32(w3 + j + 4));
                }
                dx[k + 0] = vaddvq_f32(vaddq_f32(a0, b0));
                dx[k + 1] = vaddvq_f32(vaddq_f32(a1, b1));
                dx[k + 2] = vaddvq_f32(vaddq_f32(a2, b2));
                dx[k + 3] = vaddvq_f32(vaddq_f32(a3, b3));
            }
        });
        // 3. Backward dw[k, j] = x[k] * dy[j] (16-element NEON unrolled)
        dispatch_apply(chunks, q, ^(size_t c) {
            size_t k0 = (D * c) / chunks;
            size_t k1 = (D * (c + 1)) / chunks;
            for (size_t k = k0; k < k1; ++k) {
                float32x4_t vx = vdupq_n_f32(x[k]);
                float *dwk = dw + k * D;
                for (size_t j = 0; j < D; j += 16) {
                    vst1q_f32(dwk + j, vmulq_f32(vx, vld1q_f32(dy + j)));
                    vst1q_f32(dwk + j + 4, vmulq_f32(vx, vld1q_f32(dy + j + 4)));
                    vst1q_f32(dwk + j + 8, vmulq_f32(vx, vld1q_f32(dy + j + 8)));
                    vst1q_f32(dwk + j + 12, vmulq_f32(vx, vld1q_f32(dy + j + 12)));
                }
            }
        });
    } else {
        // batch = 64: L1/L2 cache-blocked 8x16 register-tiled NEON SGEMM (reads W ONCE across 8 rows!)
        // 1. Forward Y[64, 4096] = X[64, 4096] * W[4096, 4096]
        dispatch_apply(chunks, q, ^(size_t c) {
            size_t j0 = (D * c) / chunks;
            size_t j1 = (D * (c + 1)) / chunks;
            constexpr size_t BK = 64;
            for (size_t b0 = 0; b0 < batch; b0 += 8) {
                for (size_t b = b0; b < b0 + 8; ++b) {
                    std::memset(y + b * D + j0, 0, (j1 - j0) * sizeof(float));
                }
                for (size_t kb = 0; kb < D; kb += BK) {
                    for (size_t j = j0; j < j1; j += 8) {
                        float32x4_t c00 = vld1q_f32(y + (b0 + 0) * D + j), c01 = vld1q_f32(y + (b0 + 0) * D + j + 4);
                        float32x4_t c10 = vld1q_f32(y + (b0 + 1) * D + j), c11 = vld1q_f32(y + (b0 + 1) * D + j + 4);
                        float32x4_t c20 = vld1q_f32(y + (b0 + 2) * D + j), c21 = vld1q_f32(y + (b0 + 2) * D + j + 4);
                        float32x4_t c30 = vld1q_f32(y + (b0 + 3) * D + j), c31 = vld1q_f32(y + (b0 + 3) * D + j + 4);
                        float32x4_t c40 = vld1q_f32(y + (b0 + 4) * D + j), c41 = vld1q_f32(y + (b0 + 4) * D + j + 4);
                        float32x4_t c50 = vld1q_f32(y + (b0 + 5) * D + j), c51 = vld1q_f32(y + (b0 + 5) * D + j + 4);
                        float32x4_t c60 = vld1q_f32(y + (b0 + 6) * D + j), c61 = vld1q_f32(y + (b0 + 6) * D + j + 4);
                        float32x4_t c70 = vld1q_f32(y + (b0 + 7) * D + j), c71 = vld1q_f32(y + (b0 + 7) * D + j + 4);
                        for (size_t k = kb; k < kb + BK; ++k) {
                            float32x4_t w0 = vld1q_f32(w + k * D + j);
                            float32x4_t w1 = vld1q_f32(w + k * D + j + 4);
                            c00 = vfmaq_f32(c00, w0, vdupq_n_f32(x[(b0 + 0) * D + k]));
                            c01 = vfmaq_f32(c01, w1, vdupq_n_f32(x[(b0 + 0) * D + k]));
                            c10 = vfmaq_f32(c10, w0, vdupq_n_f32(x[(b0 + 1) * D + k]));
                            c11 = vfmaq_f32(c11, w1, vdupq_n_f32(x[(b0 + 1) * D + k]));
                            c20 = vfmaq_f32(c20, w0, vdupq_n_f32(x[(b0 + 2) * D + k]));
                            c21 = vfmaq_f32(c21, w1, vdupq_n_f32(x[(b0 + 2) * D + k]));
                            c30 = vfmaq_f32(c30, w0, vdupq_n_f32(x[(b0 + 3) * D + k]));
                            c31 = vfmaq_f32(c31, w1, vdupq_n_f32(x[(b0 + 3) * D + k]));
                            c40 = vfmaq_f32(c40, w0, vdupq_n_f32(x[(b0 + 4) * D + k]));
                            c41 = vfmaq_f32(c41, w1, vdupq_n_f32(x[(b0 + 4) * D + k]));
                            c50 = vfmaq_f32(c50, w0, vdupq_n_f32(x[(b0 + 5) * D + k]));
                            c51 = vfmaq_f32(c51, w1, vdupq_n_f32(x[(b0 + 5) * D + k]));
                            c60 = vfmaq_f32(c60, w0, vdupq_n_f32(x[(b0 + 6) * D + k]));
                            c61 = vfmaq_f32(c61, w1, vdupq_n_f32(x[(b0 + 6) * D + k]));
                            c70 = vfmaq_f32(c70, w0, vdupq_n_f32(x[(b0 + 7) * D + k]));
                            c71 = vfmaq_f32(c71, w1, vdupq_n_f32(x[(b0 + 7) * D + k]));
                        }
                        vst1q_f32(y + (b0 + 0) * D + j, c00); vst1q_f32(y + (b0 + 0) * D + j + 4, c01);
                        vst1q_f32(y + (b0 + 1) * D + j, c10); vst1q_f32(y + (b0 + 1) * D + j + 4, c11);
                        vst1q_f32(y + (b0 + 2) * D + j, c20); vst1q_f32(y + (b0 + 2) * D + j + 4, c21);
                        vst1q_f32(y + (b0 + 3) * D + j, c30); vst1q_f32(y + (b0 + 3) * D + j + 4, c31);
                        vst1q_f32(y + (b0 + 4) * D + j, c40); vst1q_f32(y + (b0 + 4) * D + j + 4, c41);
                        vst1q_f32(y + (b0 + 5) * D + j, c50); vst1q_f32(y + (b0 + 5) * D + j + 4, c51);
                        vst1q_f32(y + (b0 + 6) * D + j, c60); vst1q_f32(y + (b0 + 6) * D + j + 4, c61);
                        vst1q_f32(y + (b0 + 7) * D + j, c70); vst1q_f32(y + (b0 + 7) * D + j + 4, c71);
                    }
                }
            }
        });
        // 2. Backward dX[64, 4096] = dY[64, 4096] * W^T (tile k in rows of 4 across 8 batch rows -> reads W ONCE!)
        dispatch_apply(chunks, q, ^(size_t c) {
            size_t k0 = (D * c) / chunks;
            size_t k1 = (D * (c + 1)) / chunks;
            for (size_t k = k0; k < k1; k += 4) {
                const float *wr0 = w + (k + 0) * D;
                const float *wr1 = w + (k + 1) * D;
                const float *wr2 = w + (k + 2) * D;
                const float *wr3 = w + (k + 3) * D;
                for (size_t b = 0; b < batch; b += 4) {
                    const float *dy0 = dy + (b + 0) * D;
                    const float *dy1 = dy + (b + 1) * D;
                    const float *dy2 = dy + (b + 2) * D;
                    const float *dy3 = dy + (b + 3) * D;
                    float32x4_t s00 = vdupq_n_f32(0), s01 = vdupq_n_f32(0), s02 = vdupq_n_f32(0), s03 = vdupq_n_f32(0);
                    float32x4_t s10 = vdupq_n_f32(0), s11 = vdupq_n_f32(0), s12 = vdupq_n_f32(0), s13 = vdupq_n_f32(0);
                    float32x4_t s20 = vdupq_n_f32(0), s21 = vdupq_n_f32(0), s22 = vdupq_n_f32(0), s23 = vdupq_n_f32(0);
                    float32x4_t s30 = vdupq_n_f32(0), s31 = vdupq_n_f32(0), s32 = vdupq_n_f32(0), s33 = vdupq_n_f32(0);
                    for (size_t j = 0; j < D; j += 4) {
                        float32x4_t wv0 = vld1q_f32(wr0 + j);
                        float32x4_t wv1 = vld1q_f32(wr1 + j);
                        float32x4_t wv2 = vld1q_f32(wr2 + j);
                        float32x4_t wv3 = vld1q_f32(wr3 + j);
                        float32x4_t d0 = vld1q_f32(dy0 + j);
                        float32x4_t d1 = vld1q_f32(dy1 + j);
                        float32x4_t d2 = vld1q_f32(dy2 + j);
                        float32x4_t d3 = vld1q_f32(dy3 + j);
                        s00 = vfmaq_f32(s00, d0, wv0); s01 = vfmaq_f32(s01, d0, wv1); s02 = vfmaq_f32(s02, d0, wv2); s03 = vfmaq_f32(s03, d0, wv3);
                        s10 = vfmaq_f32(s10, d1, wv0); s11 = vfmaq_f32(s11, d1, wv1); s12 = vfmaq_f32(s12, d1, wv2); s13 = vfmaq_f32(s13, d1, wv3);
                        s20 = vfmaq_f32(s20, d2, wv0); s21 = vfmaq_f32(s21, d2, wv1); s22 = vfmaq_f32(s22, d2, wv2); s23 = vfmaq_f32(s23, d2, wv3);
                        s30 = vfmaq_f32(s30, d3, wv0); s31 = vfmaq_f32(s31, d3, wv1); s32 = vfmaq_f32(s32, d3, wv2); s33 = vfmaq_f32(s33, d3, wv3);
                    }
                    dx[(b + 0) * D + k + 0] = vaddvq_f32(s00); dx[(b + 0) * D + k + 1] = vaddvq_f32(s01);
                    dx[(b + 0) * D + k + 2] = vaddvq_f32(s02); dx[(b + 0) * D + k + 3] = vaddvq_f32(s03);
                    dx[(b + 1) * D + k + 0] = vaddvq_f32(s10); dx[(b + 1) * D + k + 1] = vaddvq_f32(s11);
                    dx[(b + 1) * D + k + 2] = vaddvq_f32(s12); dx[(b + 1) * D + k + 3] = vaddvq_f32(s13);
                    dx[(b + 2) * D + k + 0] = vaddvq_f32(s20); dx[(b + 2) * D + k + 1] = vaddvq_f32(s21);
                    dx[(b + 2) * D + k + 2] = vaddvq_f32(s22); dx[(b + 2) * D + k + 3] = vaddvq_f32(s23);
                    dx[(b + 3) * D + k + 0] = vaddvq_f32(s30); dx[(b + 3) * D + k + 1] = vaddvq_f32(s31);
                    dx[(b + 3) * D + k + 2] = vaddvq_f32(s32); dx[(b + 3) * D + k + 3] = vaddvq_f32(s33);
                }
            }
        });
        // 3. Backward dW[4096, 4096] = X^T * dY (register-accumulated over b=0..64 -> single write to dW!)
        dispatch_apply(chunks, q, ^(size_t c) {
            size_t k0 = (D * c) / chunks;
            size_t k1 = (D * (c + 1)) / chunks;
            for (size_t k = k0; k < k1; ++k) {
                float *dwk = dw + k * D;
                for (size_t j = 0; j < D; j += 16) {
                    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                    for (size_t b = 0; b < batch; ++b) {
                        float32x4_t vx = vdupq_n_f32(x[b * D + k]);
                        const float *dyb = dy + b * D + j;
                        a0 = vfmaq_f32(a0, vx, vld1q_f32(dyb));
                        a1 = vfmaq_f32(a1, vx, vld1q_f32(dyb + 4));
                        a2 = vfmaq_f32(a2, vx, vld1q_f32(dyb + 8));
                        a3 = vfmaq_f32(a3, vx, vld1q_f32(dyb + 12));
                    }
                    vst1q_f32(dwk + j, a0);
                    vst1q_f32(dwk + j + 4, a1);
                    vst1q_f32(dwk + j + 8, a2);
                    vst1q_f32(dwk + j + 12, a3);
                }
            }
        });
    }
}

static void forward_backward_accelerate(
    const float *x,
    const float *w,
    const float *dy,
    float *y,
    float *dx,
    float *dw,
    size_t batch
) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)batch, (int)D, (int)D,
                1.0f, x, (int)D, w, (int)D, 0.0f, y, (int)D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)batch, (int)D, (int)D,
                1.0f, dy, (int)D, w, (int)D, 0.0f, dx, (int)D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)D, (int)D, (int)batch,
                1.0f, x, (int)D, dy, (int)D, 0.0f, dw, (int)D);
}

int main(int argc, char **argv) {
    size_t batch = (argc > 1) ? std::stoull(argv[1]) : 1;
    bool use_accel = (argc > 2 && std::string(argv[2]) == "--accel");
    float *w = static_cast<float *>(std::aligned_alloc(128, D * D * sizeof(float)));
    float *x = static_cast<float *>(std::aligned_alloc(128, batch * D * sizeof(float)));
    float *dy = static_cast<float *>(std::aligned_alloc(128, batch * D * sizeof(float)));
    float *y = static_cast<float *>(std::aligned_alloc(128, batch * D * sizeof(float)));
    float *dx = static_cast<float *>(std::aligned_alloc(128, batch * D * sizeof(float)));
    float *dw = static_cast<float *>(std::aligned_alloc(128, D * D * sizeof(float)));
    for (size_t i = 0; i < D * D; ++i) w[i] = float(i % 19) * 0.01f - 0.09f;
    for (size_t i = 0; i < batch * D; ++i) {
        x[i] = float(i % 13) * 0.05f - 0.3f;
        dy[i] = float(i % 7) * 0.05f - 0.15f;
    }

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    if (use_accel) {
        forward_backward_accelerate(x, w, dy, y, dx, dw, batch);
    } else {
        forward_backward_gcd_blocked(x, w, dy, y, dx, dw, batch, q);
    }

    int iters = use_accel ? ((batch == 1) ? 100 : 20) : ((batch == 1) ? 60 : 8);
    double chk = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        if (use_accel) {
            forward_backward_accelerate(x, w, dy, y, dx, dw, batch);
        } else {
            forward_backward_gcd_blocked(x, w, dy, y, dx, dw, batch, q);
        }
        chk += double(y[0]) + double(dx[0]);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::cout << std::setprecision(9) << ms << "\n" << (D * D) << "\n" << chk << "\n";

    std::free(w); std::free(x); std::free(dy); std::free(y); std::free(dx); std::free(dw);
    return 0;
}
