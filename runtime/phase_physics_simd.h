#ifndef PHASE_PHYSICS_SIMD_H
#define PHASE_PHYSICS_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase Language - Multi-ISA SIMD 3D Rigid-Body Physics & Spatial-Hash Runtime
 *
 * Design guarantees:
 *   - 64-byte aligned Structure-of-Arrays (SoA) rigid-body state.
 *   - Zero heap allocations during simulation steps (`phase_physics_step` and
 *     `phase_physics_step_ref`).
 *   - Multi-ISA SIMD kernels: AVX-512F, AVX2, ARM64 NEON, and scalar fallback.
 *   - Deterministic spatial-hash broadphase + narrowphase sphere-sphere
 *     elastic/friction/angular impulse resolution (identical results across
 *     thread counts and exact IEEE-754 parity with scalar reference).
 *   - Static zero-alloc pthread pool on Linux/POSIX and GCD `dispatch_apply_f`
 *     on macOS for large body counts.
 * ============================================================================ */

typedef struct phase_physics_config {
    float dt;               /* Timestep in seconds (e.g., 1.0f / 60.0f) */
    float gx;               /* Gravity X (m/s^2) */
    float gy;               /* Gravity Y (m/s^2) */
    float gz;               /* Gravity Z (m/s^2) */
    float linear_damping;   /* Linear damping rate (1/s), applied as max(0, 1 - d*dt) */
    float angular_damping;  /* Angular damping rate (1/s) */
    float restitution;      /* Coefficient of restitution [0, 1] */
    float friction;         /* Coulomb friction coefficient [0, +inf) */
    float box_min[3];       /* World bounding box min (x, y, z) */
    float box_max[3];       /* World bounding box max (x, y, z) */
    float cell_size;        /* Spatial hash grid cell size (> 0) */
    uint32_t num_threads;   /* 0 = auto, 1 = single-threaded, >1 = explicit cap */
} phase_physics_config_t;

typedef struct phase_physics_world {
    uint32_t count;         /* Active number of rigid bodies */
    uint32_t capacity;      /* Allocated capacity (multiple of 16) */
    uint32_t hash_size;     /* Spatial hash table bucket count (power of 2) */
    uint32_t hash_mask;     /* hash_size - 1 */

    /* 64-byte aligned SoA rigid-body state arrays (length = capacity) */
    float *x;
    float *y;
    float *z;
    float *vx;
    float *vy;
    float *vz;
    float *inv_mass;        /* 0.0f indicates a static (immovable) body */
    float *radius;
    float *qx;
    float *qy;
    float *qz;
    float *qw;
    float *wx;
    float *wy;
    float *wz;

    /* Pre-allocated 64-byte aligned spatial-hash & Jacobi scratch buffers */
    uint32_t *body_hash;
    uint32_t *cell_count;
    uint32_t *cell_offset;   /* length = hash_size + 1 (CSR range: [offset[b], offset[b+1])) */
    uint32_t *cell_cursor;
    uint32_t *sorted_ids;
    uint64_t *cell_nonempty; /* L1-resident 1-bit bucket occupancy bitset */
    uint8_t *hit_flag;       /* 1 if body i accumulated collision impulses */

    /* Cache-line-packed bucket-sorted spheres: [x, y, z, r] x capacity (16B/sphere) */
    float *sxyr;

    /* Deterministic per-body impulse and positional correction accumulators */
    float *acc_dvx;
    float *acc_dvy;
    float *acc_dvz;
    float *acc_dpx;
    float *acc_dpy;
    float *acc_dpz;
    float *acc_dwx;
    float *acc_dwy;
    float *acc_dwz;

    /* Single contiguous 64-byte aligned backing slab */
    void *backing_mem;
    size_t backing_bytes;
} phase_physics_world_t;

/* Default configuration with standard Earth gravity and 100m^3 arena */
phase_physics_config_t phase_physics_config_default(void);

/* Initialize a physics world with single 64-byte aligned allocation.
 * If hash_size == 0, automatically chooses next power of 2 >= 2 * capacity (min 64).
 * Returns 0 on success, non-zero on failure. */
int phase_physics_world_init(
    phase_physics_world_t *world,
    uint32_t capacity,
    uint32_t hash_size
);

/* Release all memory owned by the world. */
void phase_physics_world_destroy(phase_physics_world_t *world);

/* Copy active rigid-body state from src into dst (dst->capacity must be >= src->count).
 * Returns 0 on success, non-zero on error. */
int phase_physics_world_copy(
    phase_physics_world_t *dst,
    const phase_physics_world_t *src
);

/* Production multi-ISA SIMD + multi-threaded physics step (zero heap allocations). */
void phase_physics_step(
    phase_physics_world_t *world,
    const phase_physics_config_t *cfg
);

/* Clean scalar baseline reference implementation for parity and speedup verification
 * (zero heap allocations). */
void phase_physics_step_ref(
    phase_physics_world_t *world,
    const phase_physics_config_t *cfg
);

/* Active SIMD ISA name ("AVX-512F", "AVX2", "ARM64-NEON", or "SCALAR"). */
const char *phase_physics_isa_name(void);

/* Active hardware concurrency thread count used when cfg->num_threads == 0. */
uint32_t phase_physics_default_threads(void);

/* Deterministic 64-bit FNV-1a checksum over all active body state fields. */
uint64_t phase_physics_checksum_fnv1a(const phase_physics_world_t *world);

/* Maximum absolute element-wise difference across all 13 dynamic state fields. */
float phase_physics_max_abs_err(
    const phase_physics_world_t *a,
    const phase_physics_world_t *b
);

/* Explicitly join and shut down the static POSIX worker pool (no-op on macOS GCD). */
void phase_physics_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_PHYSICS_SIMD_H */
