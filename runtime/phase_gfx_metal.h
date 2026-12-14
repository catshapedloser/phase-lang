#ifndef PHASE_GFX_METAL_H
#define PHASE_GFX_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase v2.6B Native Metal Compute Shader Dispatch (`runtime/phase_gfx_metal.m`)
 *
 * Linking Guarantee:
 *   Linked ONLY when `@phase_gfx_metal_*` symbols appear in emitted LLVM IR,
 *   so pure-CPU Phase binaries NEVER link Metal or Foundation frameworks.
 *
 * Kernel Buffer Binding ABI (for MSL compute shaders):
 *   buffer(0): device uchar *out_rgb     (w * h * 3 RGB24 bytes, StorageModeShared)
 *   buffer(1): constant float *uniforms  (uniforms_len floats, StorageModeShared)
 *   buffer(2): constant uint2 &dims      ({ (uint)w, (uint)h })
 *   grid:      MTLSize(w, h, 1), [[thread_position_in_grid]] uint2 gid
 * ============================================================================ */

int64_t phase_gfx_metal_shader_load(
    const char *metal_src,
    size_t src_len,
    const char *kernel_name,
    size_t name_len
);

int32_t phase_gfx_metal_dispatch_rgb(
    int64_t shader,
    const float *uniforms_f32,
    size_t uniforms_len,
    uint8_t *out_rgb,
    size_t out_rgb_len,
    size_t w,
    size_t h
);

void phase_gfx_metal_shader_free(int64_t shader);

int64_t phase_gfx_metal_live_allocs(void);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_GFX_METAL_H */
