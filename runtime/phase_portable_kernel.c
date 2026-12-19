#include "phase_portable_kernel.h"

#if defined(__wasm__)
#define PHASE_EXPORT __attribute__((visibility("default")))
#else
#define PHASE_EXPORT
#endif

/* Static arena for zero-malloc freestanding WASM smoke tests (1024 * 3 floats = 12 KB) */
static float g_x[1024];
static float g_y[1024];
static float g_out[1024];

PHASE_EXPORT void phase_portable_saxpy_relu(
    float a,
    const float *x,
    const float *y,
    float *out,
    uint32_t count
) {
    for (uint32_t i = 0; i < count; ++i) {
        float v = a * x[i] + y[i];
        out[i] = (v > 0.0f) ? v : 0.0f;
    }
}

PHASE_EXPORT uint64_t phase_portable_fnv1a64_bytes(const uint8_t *data, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

PHASE_EXPORT uint64_t phase_portable_checksum_f32(const float *data, uint32_t count) {
    const uint8_t *bytes = (const uint8_t *)data;
    return phase_portable_fnv1a64_bytes(bytes, count * 4u);
}

PHASE_EXPORT uint32_t phase_portable_hdr_crc32(const uint8_t *data20) {
    uint32_t x = 0x811c9dc5u;
    for (uint32_t i = 0; i < 20u; ++i) {
        x ^= (uint32_t)data20[i];
        x *= 0x01000193u;
    }
    return x;
}

PHASE_EXPORT uint64_t phase_portable_smoke_checksum(uint32_t count, float *scratch) {
    float *x = g_x;
    float *y = g_y;
    float *out = g_out;
    if (scratch != 0) {
        x = scratch;
        y = scratch + count;
        out = scratch + (count * 2u);
    } else if (count > 1024u) {
        count = 1024u;
    }

    /* Deterministic exact-representable integer-valued floats for bit-exact cross-ISA parity */
    for (uint32_t i = 0; i < count; ++i) {
        int32_t xi = (int32_t)(i % 64u) - 32;
        int32_t yi = (int32_t)((i * 3u) % 48u) - 20;
        x[i] = (float)xi;
        y[i] = (float)yi;
    }
    phase_portable_saxpy_relu(1.5f, x, y, out, count);
    return phase_portable_checksum_f32(out, count);
}
