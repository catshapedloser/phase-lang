#ifndef PHASE_GFX_SHADING_SIMD_H
#define PHASE_GFX_SHADING_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase Language - Multi-ISA SIMD 3D Shading, Skeletal Skinning &
 * Procedural Noise Runtime
 *
 * Design guarantees:
 *   - Structure-of-Arrays (SoA) data layout for vectorized throughput.
 *   - Zero heap allocations inside compute kernels and scalar reference paths.
 *   - Multi-ISA SIMD: AVX-512F (16-wide), AVX2+FMA (8-wide),
 *     ARM64 NEON (4-wide), and portable scalar fallback.
 *   - Multi-core parallel dispatch via GCD dispatch_apply_f on macOS and
 *     a clean POSIX pthread pool on Linux/POSIX (zero leaks under ASan/LSan).
 * ============================================================================ */

#define PHASE_GFX_SHADING_ALIGN 64u

/* ----------------------------------------------------------------------------
 * Kernel 1: Cook-Torrance GGX PBR Batch Deferred Shading
 *   SoA inputs for `count` pixels:
 *     nx, ny, nz   : unit surface normals
 *     vx, vy, vz   : unit view directions (from surface toward camera)
 *     albedo_r/g/b : linear surface albedo RGB
 *     metallic     : metallic factor in [0, 1]
 *     roughness    : perceptual roughness in [0, 1] (clamped internally)
 *   Uniform directional sun light:
 *     lx, ly, lz   : unit light direction (from surface toward light)
 *     lr, lg, lb   : light radiance RGB
 *   Outputs:
 *     out_r, out_g, out_b : shaded linear RGB radiance
 * ---------------------------------------------------------------------------- */
void phase_pbr_shade_batch_scalar(
    const float *nx, const float *ny, const float *nz,
    const float *vx, const float *vy, const float *vz,
    const float *albedo_r, const float *albedo_g, const float *albedo_b,
    const float *metallic, const float *roughness,
    float lx, float ly, float lz,
    float lr, float lg, float lb,
    float *out_r, float *out_g, float *out_b,
    size_t count
);

void phase_pbr_shade_batch_f32(
    const float *nx, const float *ny, const float *nz,
    const float *vx, const float *vy, const float *vz,
    const float *albedo_r, const float *albedo_g, const float *albedo_b,
    const float *metallic, const float *roughness,
    float lx, float ly, float lz,
    float lr, float lg, float lb,
    float *out_r, float *out_g, float *out_b,
    size_t count
);

/* ----------------------------------------------------------------------------
 * Kernel 2: 4-Bone Skeletal Linear Blend Skinning (LBS4)
 *   Inputs:
 *     px, py, pz         : rest-pose vertex positions (SoA)
 *     nx, ny, nz         : rest-pose vertex normals (SoA)
 *     b0, b1, b2, b3     : bone indices per vertex (uint16_t)
 *     w0, w1, w2, w3     : bone weights per vertex (float)
 *     bones              : num_bones * 12 floats (3x4 row-major affine)
 *     num_bones          : number of bone matrices in `bones`
 *   Outputs:
 *     out_px, out_py, out_pz : skinned vertex positions
 *     out_nx, out_ny, out_nz : skinned & normalized vertex normals
 * ---------------------------------------------------------------------------- */
void phase_skin_lbs4_scalar(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *bones, size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t count
);

void phase_skin_lbs4_f32(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *bones, size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t count
);

/* ----------------------------------------------------------------------------
 * Kernel 3: 4-Octave 2D Value fBm Procedural Terrain Noise
 *   Evaluates deterministic 4-octave smooth value-noise fBm on a
 *   `width x height` row-major grid into `out_height`.
 * ---------------------------------------------------------------------------- */
void phase_fbm2d_grid_scalar(
    float *out_height,
    size_t width, size_t height,
    float scale, uint32_t seed
);

void phase_fbm2d_grid_f32(
    float *out_height,
    size_t width, size_t height,
    float scale, uint32_t seed
);

/* ----------------------------------------------------------------------------
 * Utility & Introspection
 * ---------------------------------------------------------------------------- */
const char *phase_gfx_shading_isa_name(void);
uint32_t phase_gfx_shading_default_threads(void);
void phase_gfx_shading_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_GFX_SHADING_SIMD_H */
