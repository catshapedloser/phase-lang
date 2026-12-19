#ifndef PHASE_ROBO_QUANT_SIMD_H
#define PHASE_ROBO_QUANT_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Multi-ISA SIMD Robotics Kinematics, Quantum Statevector
 * and Scientific PDE Runtime (Wave 35).
 *
 * Compile-time SIMD backends:
 *   - ARM64 NEON      (__aarch64__ || __ARM_NEON)
 *   - x86_64 AVX-512F (__AVX512F__)
 *   - x86_64 AVX2+FMA (__AVX2__)
 *   - Scalar portable fallback
 *
 * Parallel dispatch:
 *   - macOS: Grand Central Dispatch (dispatch_apply_f)
 *   - Linux/POSIX: persistent pthread pool with atexit shutdown
 */

/* Returns active SIMD ISA identifier: "ARM64-NEON", "AVX-512F", "AVX2", or "SCALAR". */
const char *phase_robo_quant_isa_name(void);

/* Returns detected default worker thread count (clamped to [1, 64]). */
size_t phase_robo_quant_default_threads(void);

/*
 * Kernel 1: 6-DOF Robotics Forward Kinematics Batch (Standard DH chain)
 *
 * Inputs:
 *   s[6], c[6] : SoA pointers to precomputed sin/cos of joint angles 0..5,
 *                each of length n.
 *   a[6], d[6] : 6 Denavit-Hartenberg link lengths and link offsets.
 *   n          : Number of robot poses in the batch.
 *
 * Outputs (each of length n):
 *   ex, ey, ez : End-effector position (x, y, z).
 *   zx, zy, zz : End-effector Z-axis unit vector (3rd column of rotation).
 */
void phase_robo_fk6_batch_scalar(
    const float * const s[6],
    const float * const c[6],
    const float a[6],
    const float d[6],
    float *ex,
    float *ey,
    float *ez,
    float *zx,
    float *zy,
    float *zz,
    size_t n
);

void phase_robo_fk6_batch_f32(
    const float * const s[6],
    const float * const c[6],
    const float a[6],
    const float d[6],
    float *ex,
    float *ey,
    float *ez,
    float *zx,
    float *zy,
    float *zz,
    size_t n
);

/*
 * Kernel 2: Quantum Statevector 1-Qubit General Unitary Gate (in-place, f64)
 *
 * Split-complex statevector (re, im) of length N = 1 << num_qubits.
 * Applies the 2x2 complex unitary matrix:
 *   [ u00  u01 ]
 *   [ u10  u11 ]
 * to target qubit target_q across all N/2 amplitude pairs in-place.
 * Handles both target_q == 0 (stride-1 pairs) and target_q >= 1.
 */
void phase_quant_u2_scalar(
    double *re,
    double *im,
    uint32_t num_qubits,
    uint32_t target_q,
    double u00_r,
    double u00_i,
    double u01_r,
    double u01_i,
    double u10_r,
    double u10_i,
    double u11_r,
    double u11_i
);

void phase_quant_u2_f64(
    double *re,
    double *im,
    uint32_t num_qubits,
    uint32_t target_q,
    double u00_r,
    double u00_i,
    double u01_r,
    double u01_i,
    double u10_r,
    double u10_i,
    double u11_r,
    double u11_i
);

/*
 * Kernel 3: 2D 5-Point Scientific/Medical Heat-Diffusion Stencil (FTCS)
 *
 * Computes one explicit FTCS diffusion step on a width x height row-major grid:
 *   out[y, x] = u[y, x] + alpha * (u[y, x-1] + u[y, x+1]
 *                                  + u[y-1, x] + u[y+1, x]
 *                                  - 4.0f * u[y, x])
 * Boundary cells (x == 0, x == width - 1, y == 0, y == height - 1) are
 * copied verbatim from u to out.
 */
void phase_sci_stencil2d_scalar(
    const float *u,
    float *out,
    size_t width,
    size_t height,
    float alpha
);

void phase_sci_stencil2d_f32(
    const float *u,
    float *out,
    size_t width,
    size_t height,
    float alpha
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_ROBO_QUANT_SIMD_H */
