#ifndef PHASE_METAL_BRIDGE_H
#define PHASE_METAL_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct phase_metal_ctx phase_metal_ctx_t;

/* Lifecycle: create/destroy explicit Metal context, or use process-wide lazy context */
phase_metal_ctx_t *phase_metal_create(const char *metallib_path);
void phase_metal_destroy(phase_metal_ctx_t *ctx);

/* Default shared context helpers (cleanly torn down by phase_metal_shutdown) */
int phase_metal_init(const char *metallib_path);
void phase_metal_shutdown(void);
int phase_metal_available(void);

/* 1 = loaded from precompiled .metallib, 2 = compiled from embedded MSL source, 0 = none */
int phase_metal_library_source_kind(const phase_metal_ctx_t *ctx);

/* Page-aligned (16 KiB on Apple Silicon) Unified Memory allocator for zero-copy UMA buffers */
void *phase_metal_alloc(size_t size);
void phase_metal_free(void *ptr);

/* Diagnostics from last Metal dispatch (verifies zero-copy vs fallback copy counts) */
uint64_t phase_metal_last_zero_copy_count(const phase_metal_ctx_t *ctx);
uint64_t phase_metal_last_copy_fallback_count(const phase_metal_ctx_t *ctx);

/* Compute kernels (return 0 on success, non-zero on error). If ctx == NULL, uses default context. */
int phase_metal_sgemm(
    phase_metal_ctx_t *ctx,
    const float *A,
    const float *B,
    float *C,
    size_t M,
    size_t N,
    size_t K
);

int phase_metal_sgemm_bias_relu(
    phase_metal_ctx_t *ctx,
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K
);

int phase_metal_reduce_sum_f32(
    phase_metal_ctx_t *ctx,
    const float *input,
    size_t count,
    float *out_sum
);

int phase_metal_ecs_step_f32(
    phase_metal_ctx_t *ctx,
    float *px,
    float *py,
    float *pz,
    float *vx,
    float *vy,
    float *vz,
    const float *mass,
    float *energy,
    size_t count,
    float dt,
    float damping,
    float gravity
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_METAL_BRIDGE_H */
