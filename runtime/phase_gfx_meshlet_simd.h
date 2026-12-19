#ifndef PHASE_GFX_MESHLET_SIMD_H
#define PHASE_GFX_MESHLET_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase Language - Wave 37 Multi-ISA SIMD Graphics Runtime
 *
 * Kernels:
 *   A. Meshlet Frustum + Backface Normal-Cone Culling (phase_meshlet_cull_simd)
 *   B. 4-Bone Dual-Quaternion Skeletal Skinning       (phase_dqs_skinning_simd)
 *   C. 2D SDF Rounded-Rect + Soft Drop-Shadow Tile    (phase_sdf_2d_composite_simd)
 *
 * Design guarantees:
 *   - 64-byte aligned Structure-of-Arrays (SoA) layouts.
 *   - Zero heap allocations inside compute kernels and hot loops.
 *   - 4 ISA backends: AVX-512F (16-wide), AVX2+FMA (8-wide),
 *     ARM64 NEON (4-wide), and portable scalar fallback.
 *   - Apple GCD (dispatch_apply_f) on macOS and a persistent zero-alloc
 *     static spin-wait pthread pool on Linux/POSIX.
 * ============================================================================ */

#define PHASE_GFX_MESHLET_ALIGN 64u

/* ----------------------------------------------------------------------------
 * Kernel A: Meshlet Frustum + Backface Normal-Cone Culling
 *
 * Inputs (SoA, length = count):
 *   cx, cy, cz          : meshlet bounding sphere center coordinates
 *   radius              : meshlet bounding sphere radius
 *   cone_nx/ny/nz       : unit normal-cone axis
 *   cone_cutoff         : cos(half_angle + pi/2); if >= 1.0f cone is disabled
 *   planes              : 6 normalized frustum planes (a, b, c, d) * 6 = 24 floats
 *                         point p is inside plane if a*x + b*y + c*z + d >= -r
 *   ex, ey, ez          : camera eye position
 *
 * Outputs:
 *   visible             : uint8_t[count], 1 if visible, 0 if culled
 * Returns:
 *   total number of visible meshlets
 * ---------------------------------------------------------------------------- */
size_t phase_meshlet_cull_scalar(
    const float *cx, const float *cy, const float *cz,
    const float *radius,
    const float *cone_nx, const float *cone_ny, const float *cone_nz,
    const float *cone_cutoff,
    const float planes[24],
    float ex, float ey, float ez,
    uint8_t *visible,
    size_t count
);

size_t phase_meshlet_cull_simd(
    const float *cx, const float *cy, const float *cz,
    const float *radius,
    const float *cone_nx, const float *cone_ny, const float *cone_nz,
    const float *cone_cutoff,
    const float planes[24],
    float ex, float ey, float ez,
    uint8_t *visible,
    size_t count
);

/* ----------------------------------------------------------------------------
 * Kernel B: 4-Bone Dual-Quaternion Skeletal Skinning (DQS)
 *
 * Inputs (SoA, length = count vertices):
 *   px, py, pz          : rest-pose vertex positions
 *   nx, ny, nz          : rest-pose vertex normals
 *   b0, b1, b2, b3      : bone indices per vertex (uint16_t)
 *   w0, w1, w2, w3      : bone weights per vertex (float)
 *
 * Bone palette (SoA, length = num_bones):
 *   qr_x/y/z/w          : real rotation quaternion (x, y, z, w)
 *   qd_x/y/z/w          : dual translation quaternion (x, y, z, w)
 *
 * Outputs (SoA, length = count vertices):
 *   out_px/py/pz        : skinned vertex positions
 *   out_nx/ny/nz        : skinned vertex normals
 * ---------------------------------------------------------------------------- */
void phase_dqs_skinning_scalar(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *qr_x, const float *qr_y, const float *qr_z, const float *qr_w,
    const float *qd_x, const float *qd_y, const float *qd_z, const float *qd_w,
    size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t count
);

void phase_dqs_skinning_simd(
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const uint16_t *b0, const uint16_t *b1,
    const uint16_t *b2, const uint16_t *b3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *qr_x, const float *qr_y, const float *qr_z, const float *qr_w,
    const float *qd_x, const float *qd_y, const float *qd_z, const float *qd_w,
    size_t num_bones,
    float *out_px, float *out_py, float *out_pz,
    float *out_nx, float *out_ny, float *out_nz,
    size_t count
);

/* ----------------------------------------------------------------------------
 * Kernel C: 2D SDF Rounded-Rect + Soft Drop-Shadow Tile Compositor
 *
 * Tile buffer (in-place SoA RGBA32F, length = width * height):
 *   dst_r, dst_g, dst_b, dst_a
 *
 * Primitives (num_prims rounded-rect UI primitives):
 *   phase_sdf_rect_t is 64 bytes (cache-line aligned).
 * ---------------------------------------------------------------------------- */
typedef struct {
    float cx;
    float cy;
    float hx;
    float hy;
    float radius;
    float shadow_blur;
    float shadow_ox;
    float shadow_oy;
    float r;
    float g;
    float b;
    float a;
    float sr;
    float sg;
    float sb;
    float sa;
} phase_sdf_rect_t;

void phase_sdf_2d_composite_scalar(
    float *dst_r, float *dst_g, float *dst_b, float *dst_a,
    size_t width, size_t height,
    const phase_sdf_rect_t *prims, size_t num_prims
);

void phase_sdf_2d_composite_simd(
    float *dst_r, float *dst_g, float *dst_b, float *dst_a,
    size_t width, size_t height,
    const phase_sdf_rect_t *prims, size_t num_prims
);

/* ----------------------------------------------------------------------------
 * Utility & Introspection
 * ---------------------------------------------------------------------------- */
const char *phase_gfx_meshlet_isa_name(void);
uint32_t phase_gfx_meshlet_default_threads(void);
void phase_gfx_meshlet_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_GFX_MESHLET_SIMD_H */
