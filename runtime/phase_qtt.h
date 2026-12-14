#ifndef PHASE_QTT_H
#define PHASE_QTT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase v2 Milestone V2.3 — First-Class Native Octree-QTT Compressed Volumetric
 * Tensor (Accelerate LAPACK Oseledets TT-SVD + Zero-Alloc 8^3 Brick Decompress
 * + Reverse-Mode AD + Zero-Copy Metal `MTLTextureType3D`)
 *
 * Linking Architecture (Conditional Metal Linking Guarantee):
 *   - Pure-CPU QTT programs link ONLY `runtime/phase_qtt.c` + `-framework Accelerate`
 *     (`@phase_qtt_cpu_*`), ZERO Metal/Foundation link!
 *   - GPU 3D texture streaming additionally links `runtime/phase_qtt.m` +
 *     `-framework Metal -framework Foundation` (`@phase_qtt_gpu_*`).
 * ============================================================================ */

#define PHASE_QTT_MIN_LEVELS  3u   /* 8^3 */
#define PHASE_QTT_MAX_LEVELS  7u   /* 128^3 */
#define PHASE_QTT_MAX_HANDLES 64u

/* Atomic allocation-balance counters (deterministic zero-leak verification) */
int64_t phase_qtt_cpu_live_allocs(void);
int64_t phase_qtt_cpu_live_bytes(void);
void   *phase_qtt_cpu_alloc128(size_t bytes);
void    phase_qtt_cpu_free_mem(void *ptr, size_t bytes);

/* Compress a dense `[side][side][side][channels]` volume (channels in {1, 4},
 * side in {8, 16, 32, 64, 128}) via real Accelerate LAPACK Oseledets TT-SVD.
 * If `dense_vol == NULL`, generates the canonical non-separable 4-emitter physical
 * volumetric GI field (L1-SH for channels==4, scalar irradiance for channels==1).
 * Returns handle >= 1 on success, negative error code on failure. */
int64_t phase_qtt_cpu_compress(
    const float *dense_vol,
    size_t dense_len,
    size_t side,
    size_t channels,
    size_t max_chi,
    double rel_tol
);

/* Convenience wrapper for 64^3 x 4 L1-SH volumetric GI compression (`dense_vol` optional) */
int64_t phase_qtt_cpu_compress_l1sh(
    const float *dense_vol,
    size_t dense_len,
    size_t side,
    size_t max_chi,
    double rel_tol
);

/* Inspect QTT metadata */
int64_t phase_qtt_cpu_side(int64_t handle);
int64_t phase_qtt_cpu_channels(int64_t handle);
int64_t phase_qtt_cpu_compressed_bytes(int64_t handle);
int64_t phase_qtt_cpu_dense_bytes(int64_t handle);
double  phase_qtt_cpu_rmse(int64_t handle);
int64_t phase_qtt_cpu_max_rank(int64_t handle);

/* Free QTT handle and all associated cores / AD state */
int32_t phase_qtt_cpu_free(int64_t handle);

/* Zero-allocation lazy `8^3` brick decompression DIRECTLY into Metal-native
 * `[lz * 64 + ly * 8 + lx][channels]` layout (zero transpose!) with linear `dyn_gain`.
 * Returns 0 on success, negative error code on invalid handle / OOB brick / short buffer. */
int32_t phase_qtt_cpu_decompress_brick(
    int64_t handle,
    size_t bx,
    size_t by,
    size_t bz,
    float dyn_gain,
    float *out_brick,
    size_t out_len
);

/* Zero-allocation single-voxel evaluation `QTT(x, y, z, channel)`.
 * Returns `NAN` on invalid handle or OOB `(x, y, z, channel)`. */
float phase_qtt_cpu_eval_voxel(
    int64_t handle,
    size_t x,
    size_t y,
    size_t z,
    size_t channel
);

/* Reverse-mode AD forward + backward + decoupled AdamW step directly on compressed QTT cores!
 *   - `probe_xyz`: `3 * n_probes` i32 coordinates `[x0, y0, z0, x1, y1, z1, ...]`
 *   - `targets`:   `n_probes * channels` f32 target values
 *   - `lr`:        AdamW learning rate (`lr == 0.0f` computes exact loss + grads without stepping)
 *   - `weight_decay`: AdamW decoupled weight decay
 *   - `trainable_cores`: number of leading cores `[0..trainable_cores)` to update (`0` = all cores)
 * Returns exact MSE loss `0.5 / (P * C) * sum (y_hat - target)^2`, or `NAN` on error. */
double phase_qtt_cpu_ad_step(
    int64_t handle,
    const int32_t *probe_xyz,
    const float *targets,
    size_t n_probes,
    float lr,
    float weight_decay,
    size_t trainable_cores
);

/* Standalone exact gradient check helper (central finite differences vs reverse-mode AD)
 * returning max absolute error across sampled core weights (for verification tests). */
double phase_qtt_cpu_ad_verify_fd(
    int64_t handle,
    const int32_t *probe_xyz,
    const float *targets,
    size_t n_probes,
    size_t samples_per_core
);

/* Internal CPU<->GPU coherence hooks (zero Metal dependency in phase_qtt.c) */
typedef void (*phase_qtt_free_hook_fn)(int64_t handle, size_t slot_idx);
void    phase_qtt_cpu_set_gpu_free_hook(phase_qtt_free_hook_fn fn);
int32_t phase_qtt_cpu_query_meta(
    int64_t handle,
    size_t *out_side,
    size_t *out_channels,
    uint64_t *out_content_version,
    size_t *out_slot_idx
);
/* Atomically snapshots requested bricks under a single `rdlock` into Metal RGBA32F
 * staging layout `[brick_idx * 512 * 4]`.
 *   - If `full_volume != 0`: decompresses all `(side/8)^3` bricks (with `base_gain` = 1.0f if
 *     `n_bricks > 0` else `dyn_gain`), then overwrites the `n_bricks` explicit bricks with
 *     `dyn_gain`.
 *   - If `full_volume == 0`: verifies `slot->content_version == expected_version` (returning `1`
 *     if AD mutated the cores so caller upgrades to `full_volume = 1`), else decompresses only
 *     the `n_bricks` explicit bricks with `dyn_gain`.
 * Returns `0` on success, `1` if version changed and full refresh is required, `< 0` on error. */
int32_t phase_qtt_cpu_snapshot_bricks_rgba(
    int64_t handle,
    int full_volume,
    uint64_t expected_version,
    const int32_t *brick_coords_xyz,
    size_t n_bricks,
    float dyn_gain,
    float *out_stage_rgba,
    size_t out_stage_floats,
    uint64_t *out_content_version
);

/* ============================================================================
 * Metal 4 `MTLTextureType3D` Streaming & Sampling API (`runtime/phase_qtt.m`)
 * Only linked when `@phase_qtt_gpu_*` symbols appear in emitted LLVM IR!
 * ============================================================================ */

int  phase_qtt_gpu_available(void);
void phase_qtt_gpu_shutdown(void);

/* Zero-copy UMA async `MTLBlitCommandEncoder` brick upload + `MTLTextureType3D` sampling:
 *   - If `n_bricks == 0`, decompresses & uploads all `(side/8)^3` bricks into the 3D texture.
 *   - Else decompresses & uploads `n_bricks` bricks whose brick indices `(bx, by, bz)` are
 *     stored in `brick_coords_xyz[3 * b + 0..2]`.
 *   - Samples `n_queries` normalized `(u, v, w, pad)` float4 coordinates from `coords_xyzw`
 *     into `out_rgba[4 * n_queries]` using `filter_mode`:
 *       0 = nearest, 1 = hardware 32-bit float trilinear (or SW fallback), 2 = forced SW trilinear.
 * Returns 0 on success, negative error code on failure. */
int32_t phase_qtt_gpu_upload_sample(
    int64_t handle,
    const int32_t *brick_coords_xyz,
    size_t n_bricks,
    const float *coords_xyzw,
    float *out_rgba,
    size_t n_queries,
    float dyn_gain,
    int32_t filter_mode
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_QTT_H */
