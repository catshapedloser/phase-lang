#ifndef PHASE_PORTABLE_KERNEL_H
#define PHASE_PORTABLE_KERNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Freestanding Zero-Bridge Portable Kernel (Wave 41)
 *
 * Compiles with zero libc/std dependencies across:
 *   - macOS ARM64 (native)
 *   - iOS ARM64 device (iPhoneOS SDK)
 *   - iOS Simulator ARM64 (iPhoneSimulator SDK)
 *   - WASM32 standalone (wasm32-unknown-unknown + wasm-ld)
 *
 * Matches the WebGPU compute shader in targets/phase_saxpy_relu.wgsl.
 */

void phase_portable_saxpy_relu(
    float a,
    const float *x,
    const float *y,
    float *out,
    uint32_t count
);

uint64_t phase_portable_fnv1a64_bytes(const uint8_t *data, uint32_t len);
uint64_t phase_portable_checksum_f32(const float *data, uint32_t count);
uint32_t phase_portable_hdr_crc32(const uint8_t *data20);

/* Self-contained deterministic smoke test using caller-supplied scratch memory
 * (requires at least count * 3 * sizeof(float) bytes, or NULL in freestanding
 * mode where a fixed internal buffer is used for up to 1024 floats). */
uint64_t phase_portable_smoke_checksum(uint32_t count, float *scratch);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_PORTABLE_KERNEL_H */
