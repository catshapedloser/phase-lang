#ifndef PHASE_JSON_SIMD_H
#define PHASE_JSON_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase Language - Multi-ISA Zero-Alloc SIMD JSON & UTF-8 Runtime
 *
 * Design guarantees:
 *   - Zero heap allocations inside all three compute kernels and `_ref` paths.
 *   - Multi-ISA SIMD kernels:
 *       * AVX-512BW / AVX-512F (__AVX512BW__ && __AVX512F__)
 *       * AVX2                 (__AVX2__)
 *       * ARM64 NEON           (__ARM_NEON)
 *       * Scalar fallback
 *   - Static zero-alloc pthread pool on Linux/POSIX and GCD `dispatch_apply_f`
 *     on macOS for parallel NDJSON batch indexing.
 *   - Exact bit-for-bit parity between SIMD and `_ref` baselines.
 * ============================================================================ */

/* Returns the active SIMD ISA backend name compiled into this translation unit. */
const char *phase_json_simd_isa_name(void);

/* Deterministic FNV-1a 64-bit checksum over an array of uint32_t indices. */
uint64_t phase_json_fnv1a_u32(const uint32_t *data, size_t count);

/* ----------------------------------------------------------------------------
 * Kernel A: simdjson-style Stage-1 JSON structural indexer.
 *
 * Scans `buf[0..len)` and writes the byte offsets of all unquoted structural
 * characters ('{', '}', '[', ']', ':', ',') and all unescaped string quotes
 * ('"') into `out_indices` (up to `max_out` entries; pass out_indices = NULL
 * or max_out = 0 to count only).
 *
 * Tracks backslash-escaped quotes accurately across 64-byte block boundaries
 * and computes in-string masks via prefix XOR.
 *
 * Returns total structural token count (including quotes).
 * ---------------------------------------------------------------------------- */
size_t phase_json_index_structural(
    const uint8_t *buf,
    size_t len,
    uint32_t *out_indices,
    size_t max_out
);

size_t phase_json_index_structural_ref(
    const uint8_t *buf,
    size_t len,
    uint32_t *out_indices,
    size_t max_out
);

/* ----------------------------------------------------------------------------
 * Kernel B: RFC 3629 UTF-8 validator with SIMD ASCII fast-path.
 *
 * Validates `buf[0..len)`:
 *   - ASCII fast-path: 64 bytes/iter on AVX-512, 32 bytes/iter on AVX2,
 *     64 bytes/iter on ARM64 NEON (vorrq_u8 high-bit check).
 *   - Full RFC 3629 multi-byte validation (rejects overlong sequences,
 *     UTF-16 surrogates U+D800..U+DFFF, codepoints > U+10FFFF, truncated
 *     trailing bytes, stray continuation bytes).
 *
 * Returns 1 if valid UTF-8, 0 if invalid.
 * ---------------------------------------------------------------------------- */
int phase_utf8_validate(const uint8_t *buf, size_t len);

int phase_utf8_validate_ref(const uint8_t *buf, size_t len);

/* ----------------------------------------------------------------------------
 * Kernel C: Multi-core zero-alloc chunked NDJSON stream indexer.
 *
 * Splits `buf[0..len)` on '\n' boundaries into deterministic chunks and runs
 * Kernel A (structural index) + Kernel B (UTF-8 validation) across all cores.
 *
 * `num_threads`: 0 = auto-detect cores, 1 = single-threaded, >1 = explicit cap.
 * Outputs total structural tokens, UTF-8 validity flag (1/0), and deterministic
 * FNV-1a 64-bit checksum of all structural indices (exact match vs `_ref`).
 * ---------------------------------------------------------------------------- */
typedef struct phase_ndjson_batch_result {
    uint64_t total_tokens;
    int utf8_valid;
    uint64_t checksum;
} phase_ndjson_batch_result_t;

void phase_ndjson_batch_index(
    const uint8_t *buf,
    size_t len,
    uint32_t num_threads,
    phase_ndjson_batch_result_t *out_result
);

void phase_ndjson_batch_index_ref(
    const uint8_t *buf,
    size_t len,
    phase_ndjson_batch_result_t *out_result
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_JSON_SIMD_H */
