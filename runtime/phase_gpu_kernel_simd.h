#ifndef PHASE_GPU_KERNEL_SIMD_H
#define PHASE_GPU_KERNEL_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

double phase_gpu_saxpy_relu_l2_scalar(
    const float *x, const float *b, float *y, size_t n, float alpha, float neg_slope);
double phase_gpu_saxpy_relu_l2_simd(
    const float *x, const float *b, float *y, size_t n, float alpha, float neg_slope);
double phase_gpu_saxpy_relu_l2_par(
    const float *x, const float *b, float *y, size_t n, float alpha, float neg_slope);

double phase_gpu_rmsnorm_hsilu_scalar(
    const float *x, const float *w, float *y, size_t rows, size_t cols, float eps);
double phase_gpu_rmsnorm_hsilu_simd(
    const float *x, const float *w, float *y, size_t rows, size_t cols, float eps);
double phase_gpu_rmsnorm_hsilu_par(
    const float *x, const float *w, float *y, size_t rows, size_t cols, float eps);

void phase_gpu_stencil2d_5pt_scalar(const float *src, float *dst, size_t h, size_t w);
void phase_gpu_stencil2d_5pt_simd(const float *src, float *dst, size_t h, size_t w);
void phase_gpu_stencil2d_5pt_par(const float *src, float *dst, size_t h, size_t w);

uint64_t phase_gpu_checksum_f32(const float *buf, size_t n);
const char *phase_gpu_simd_isa_name(void);


/* Fused BitNet b1.58 per-row absmean quantization: FP32 -> int8 [-127, 127].
 * Returns checksum over quantized bytes; writes per-row inverse scale. */
uint64_t phase_gpu_absmean_quant_i8_scalar(
    const float *x, int8_t *q, float *inv_scales, size_t rows, size_t cols);
uint64_t phase_gpu_absmean_quant_i8_simd(
    const float *x, int8_t *q, float *inv_scales, size_t rows, size_t cols);
uint64_t phase_gpu_absmean_quant_i8_par(
    const float *x, int8_t *q, float *inv_scales, size_t rows, size_t cols);


/* Fused ReLU^2 forward+backward kernel for BitNet b1.58 / Phase-native LLM MLP.
 * Forward: y[i] = max(0, x[i])^2; Backward: dx[i] = (x[i] > 0) ? 2*x[i]*dy[i] : 0.
 * Returns sum of y[i] (or checksum parity validated across scalar/simd/par). */
double phase_gpu_relu2_fwd_bwd_scalar(
    const float *x, const float *dy, float *y, float *dx, size_t n);
double phase_gpu_relu2_fwd_bwd_simd(
    const float *x, const float *dy, float *y, float *dx, size_t n);
double phase_gpu_relu2_fwd_bwd_par(
    const float *x, const float *dy, float *y, float *dx, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_GPU_KERNEL_SIMD_H */
