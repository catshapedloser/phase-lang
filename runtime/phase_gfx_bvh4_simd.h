#ifndef PHASE_GFX_BVH4_SIMD_H
#define PHASE_GFX_BVH4_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Multi-ISA SIMD BVH4 Ray-Box Traversal & Broadphase AABB Runtime
 *
 * Compile-time SIMD backends:
 *   - ARM64 NEON   (__aarch64__ || __ARM_NEON)  -- native float32x4 (zero sse2neon)
 *   - x86_64 AVX-512F (__AVX512F__)             -- 4-ray packet x 4-wide BVH4 (16 lanes)
 *   - x86_64 AVX2+FMA (__AVX2__)                -- 8-wide fallback
 *   - Portable scalar reference
 */

typedef struct __attribute__((aligned(64))) {
    float min_x[4];
    float min_y[4];
    float min_z[4];
    float max_x[4];
    float max_y[4];
    float max_z[4];
    int32_t child[4];   /* >= 0: internal node index; < 0: ~(prim_start); INT32_MIN: empty */
    int32_t count[4];   /* leaf primitive count when child[i] < 0 */
} phase_bvh4_node_t;

typedef struct {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;
    int32_t prim_id;
    int32_t mat_id;
} phase_aabb_prim_t;

typedef struct {
    phase_bvh4_node_t *nodes;
    size_t node_count;
    size_t node_cap;
    phase_aabb_prim_t *prims;
    size_t prim_count;
} phase_bvh4_t;

typedef struct {
    float ox, oy, oz;
    float dx, dy, dz;
    float t_max;
} phase_ray_t;

typedef struct {
    float t_hit;
    int32_t prim_id;
    int32_t mat_id;
    int32_t steps;
} phase_hit_t;

const char *phase_gfx_bvh4_isa_name(void);

/* Build balanced 4-ary SoA BVH4 over N axis-aligned boxes/primitives. */
int phase_gfx_bvh4_build(phase_bvh4_t *bvh, const phase_aabb_prim_t *prims, size_t n_prims);
void phase_gfx_bvh4_free(phase_bvh4_t *bvh);

/* Single-ray / batch traversal: scalar reference vs multi-ISA SIMD (4-ray packet on AVX-512F / 4-wide on NEON). */
void phase_gfx_bvh4_trace_scalar(
    const phase_bvh4_t *bvh,
    const phase_ray_t *rays,
    phase_hit_t *hits,
    size_t n_rays
);

void phase_gfx_bvh4_trace_simd(
    const phase_bvh4_t *bvh,
    const phase_ray_t *rays,
    phase_hit_t *hits,
    size_t n_rays
);

/* Jolt-style 4-wide / 16-wide SIMD Broadphase AABB overlap counter (SoA query boxes vs SoA target boxes). */
int64_t phase_gfx_broadphase_overlap_scalar(
    const float *q_min_x, const float *q_min_y, const float *q_min_z,
    const float *q_max_x, const float *q_max_y, const float *q_max_z,
    size_t n_queries,
    const float *t_min_x, const float *t_min_y, const float *t_min_z,
    const float *t_max_x, const float *t_max_y, const float *t_max_z,
    size_t n_targets
);

int64_t phase_gfx_broadphase_overlap_simd(
    const float *q_min_x, const float *q_min_y, const float *q_min_z,
    const float *q_max_x, const float *q_max_y, const float *q_max_z,
    size_t n_queries,
    const float *t_min_x, const float *t_min_y, const float *t_min_z,
    const float *t_max_x, const float *t_max_y, const float *t_max_z,
    size_t n_targets
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_GFX_BVH4_SIMD_H */
