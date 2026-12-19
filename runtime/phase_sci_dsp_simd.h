#ifndef PHASE_SCI_DSP_SIMD_H
#define PHASE_SCI_DSP_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase Language - Multi-ISA Zero-Alloc SIMD Medical DSP, Robotics LiDAR &
 * Scientific N-Body Runtime
 *
 * Design guarantees:
 *   - 64-byte aligned Structure-of-Arrays (SoA) data layout.
 *   - Zero heap allocations during all kernel calls.
 *   - Multi-ISA SIMD kernels: AVX-512F (16-wide), AVX2 (8-wide),
 *     ARM64 NEON (4-wide), and scalar fallback.
 *   - Static zero-alloc pthread pool on Linux/POSIX and GCD dispatch_apply_f
 *     on macOS for multi-threaded execution.
 *   - FP_CONTRACT OFF for exact IEEE-754 parity with scalar reference kernels.
 * ============================================================================ */

#define PHASE_SCI_ALIGN       64u
#define PHASE_SCI_FIR_TAPS    64u
#define PHASE_SCI_NBODY_EPS2  1e-3f

/* Returns the active SIMD ISA name ("AVX-512F", "AVX2", "ARM64-NEON", or "SCALAR"). */
const char *phase_sci_isa_name(void);

/* Returns the default worker thread count for this host (capped at 64). */
uint32_t phase_sci_default_threads(void);

/* ----------------------------------------------------------------------------
 * Kernel A: Multi-channel 64-tap FIR filter over SoA medical EEG/ECG signals.
 *
 * Layout: signals[c * stride + s], out[c * stride + s], coeffs[64].
 * Boundary: causal zero-padded for sample index s < 63.
 * Parallelized across channels; vectorized across samples (16/8/4-wide).
 * num_threads: 0 = auto, 1 = single-threaded, >1 = explicit thread cap.
 * ---------------------------------------------------------------------------- */
void phase_sci_fir_batch(
    const float * restrict signals,
    const float * restrict coeffs,
    float * restrict out,
    uint32_t n_channels,
    uint32_t n_samples,
    uint32_t stride,
    uint32_t num_threads
);

void phase_sci_fir_batch_ref(
    const float * restrict signals,
    const float * restrict coeffs,
    float * restrict out,
    uint32_t n_channels,
    uint32_t n_samples,
    uint32_t stride
);

/* ----------------------------------------------------------------------------
 * Kernel B: Robotics 3D LiDAR SE(3) rigid transform (R * p + t) +
 * squared-range min/max filter over SoA points.
 *
 * R is row-major 3x3 rotation matrix; t is 3-element translation vector.
 * Returns total count of in-range (valid) points.
 * ---------------------------------------------------------------------------- */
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
);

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
);

/* ----------------------------------------------------------------------------
 * Kernel C: Scientific pairwise gravitational acceleration with Plummer
 * softening (eps2).
 *
 * Parallelized across target bodies i; SIMD-vectorized across i (16/8/4-wide).
 * ---------------------------------------------------------------------------- */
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
);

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
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_SCI_DSP_SIMD_H */
