#ifndef PHASE_GFX_MATH_SIMD_H
#define PHASE_GFX_MATH_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase Language - Multi-ISA SIMD 3D Math, Frustum Culling & BVH Ray Runtime
 *
 * Design guarantees:
 *   - 64-byte aligned Structure-of-Arrays (SoA) data layout.
 *   - Zero heap allocations inside all three compute kernels and `_ref` paths.
 *   - Multi-ISA SIMD kernels: AVX-512F, AVX2, ARM64 NEON, and scalar fallback.
 *   - `#pragma STDC FP_CONTRACT OFF` with IEEE-754 parity between SIMD and
 *     scalar reference kernels (exact visible/hit counts and FNV-1a checksums).
 *   - Static zero-alloc pthread pool on Linux/POSIX and GCD `dispatch_apply_f`
 *     on macOS for large batch counts.
 * ============================================================================ */

#define PHASE_GFX_ALIGN 64u

/* 6 frustum planes in Hessian form: dot(n, p) + d >= 0 is inside.
 * Plane order is arbitrary; all 6 planes must pass for an AABB to be visible. */
typedef struct phase_gfx_frustum {
    float nx[6];
    float ny[6];
    float nz[6];
    float d[6];
} phase_gfx_frustum_t;

/* 4x4 row-major transform matrix:
 *   out_x = m[0]*x  + m[1]*y  + m[2]*z  + m[3]
 *   out_y = m[4]*x  + m[5]*y  + m[6]*z  + m[7]
 *   out_z = m[8]*x  + m[9]*y  + m[10]*z + m[11]
 *   out_w = m[12]*x + m[13]*y + m[14]*z + m[15] */
typedef struct phase_gfx_mat4 {
    float m[16];
} phase_gfx_mat4_t;

/* SoA center-extent AABBs (length >= count, recommended 64-byte aligned). */
typedef struct phase_gfx_aabb_ce_soa {
    const float *cx;
    const float *cy;
    const float *cz;
    const float *ex;
    const float *ey;
    const float *ez;
} phase_gfx_aabb_ce_soa_t;

/* SoA min-max AABBs (length >= count, recommended 64-byte aligned). */
typedef struct phase_gfx_aabb_mm_soa {
    const float *min_x;
    const float *min_y;
    const float *min_z;
    const float *max_x;
    const float *max_y;
    const float *max_z;
} phase_gfx_aabb_mm_soa_t;

/* SoA 3D input points (length >= count, recommended 64-byte aligned). */
typedef struct phase_gfx_vec3_soa {
    const float *x;
    const float *y;
    const float *z;
} phase_gfx_vec3_soa_t;

/* SoA 4D output homogeneous points (length >= count, recommended 64-byte aligned). */
typedef struct phase_gfx_vec4_soa {
    float *x;
    float *y;
    float *z;
    float *w;
} phase_gfx_vec4_soa_t;

/* SoA rays with precomputed reciprocal directions (length >= count). */
typedef struct phase_gfx_ray_soa {
    const float *ox;
    const float *oy;
    const float *oz;
    const float *inv_dx;
    const float *inv_dy;
    const float *inv_dz;
    const float *tmin;
    const float *tmax;
} phase_gfx_ray_soa_t;

/* ----------------------------------------------------------------------------
 * Kernel A: 6-plane frustum culling over SoA center-extent AABBs.
 *   Branchless p-vertex test: dot(n, c) + dot(|n|, e) + d >= 0 for all 6 planes.
 *   Writes 0 or 1 into out_visible[i]. Returns total visible count.
 *   num_threads: 0 = auto, 1 = single-threaded, >1 = explicit cap.
 * ---------------------------------------------------------------------------- */
uint32_t phase_gfx_frustum_cull_aabb(
    const phase_gfx_frustum_t *frustum,
    const phase_gfx_aabb_ce_soa_t *aabbs,
    uint8_t *out_visible,
    uint32_t count,
    uint32_t num_threads
);

uint32_t phase_gfx_frustum_cull_aabb_ref(
    const phase_gfx_frustum_t *frustum,
    const phase_gfx_aabb_ce_soa_t *aabbs,
    uint8_t *out_visible,
    uint32_t count
);

/* ----------------------------------------------------------------------------
 * Kernel B: Batch 4x4 perspective/affine matrix transform over SoA 3D points.
 *   Transforms (x, y, z, 1) -> (out_x, out_y, out_z, out_w).
 *   num_threads: 0 = auto, 1 = single-threaded, >1 = explicit cap.
 * ---------------------------------------------------------------------------- */
void phase_gfx_transform_points_mat4(
    const phase_gfx_mat4_t *mat,
    const phase_gfx_vec3_soa_t *in_pts,
    phase_gfx_vec4_soa_t *out_pts,
    uint32_t count,
    uint32_t num_threads
);

void phase_gfx_transform_points_mat4_ref(
    const phase_gfx_mat4_t *mat,
    const phase_gfx_vec3_soa_t *in_pts,
    phase_gfx_vec4_soa_t *out_pts,
    uint32_t count
);

/* ----------------------------------------------------------------------------
 * Kernel C: Slab-method Ray-AABB intersection over SoA rays and SoA min-max AABBs.
 *   Writes 1 on hit (with entry distance in out_t_hit[i]) or 0 on miss
 *   (with 0.0f in out_t_hit[i]). Returns total hit count.
 *   num_threads: 0 = auto, 1 = single-threaded, >1 = explicit cap.
 * ---------------------------------------------------------------------------- */
uint32_t phase_gfx_ray_aabb_batch(
    const phase_gfx_ray_soa_t *rays,
    const phase_gfx_aabb_mm_soa_t *aabbs,
    uint8_t *out_hit,
    float *out_t_hit,
    uint32_t count,
    uint32_t num_threads
);

uint32_t phase_gfx_ray_aabb_batch_ref(
    const phase_gfx_ray_soa_t *rays,
    const phase_gfx_aabb_mm_soa_t *aabbs,
    uint8_t *out_hit,
    float *out_t_hit,
    uint32_t count
);

/* ----------------------------------------------------------------------------
 * Utility & Introspection
 * ---------------------------------------------------------------------------- */

/* Active SIMD ISA name ("AVX-512F", "AVX2", "ARM64-NEON", or "SCALAR"). */
const char *phase_gfx_isa_name(void);

/* Active hardware concurrency thread count used when num_threads == 0. */
uint32_t phase_gfx_default_threads(void);

/* Explicitly join and shut down the static POSIX worker pool (no-op on macOS GCD). */
void phase_gfx_pool_shutdown(void);

/* 64-byte aligned allocation helpers. */
void *phase_gfx_aligned_alloc(size_t size);
void phase_gfx_aligned_free(void *ptr);

/* Deterministic 64-bit FNV-1a checksum helper. */
uint64_t phase_gfx_fnv1a_init(void);
uint64_t phase_gfx_fnv1a_update(uint64_t hash, const void *data, size_t nbytes);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_GFX_MATH_SIMD_H */
