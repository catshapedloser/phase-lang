#ifndef PHASE_AI_ATTN_SIMD_H
#define PHASE_AI_ATTN_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Multi-ISA SIMD AI/ML Fused Attention, RoPE & RMSNorm Runtime
 *
 * Compile-time SIMD backends:
 *   - ARM64 NEON   (__aarch64__ || __ARM_NEON)
 *   - x86_64 AVX-512F (__AVX512F__)
 *   - x86_64 AVX2+FMA (__AVX2__)
 *   - Portable scalar fallback
 *
 * Parallel dispatch:
 *   - macOS: Grand Central Dispatch (dispatch_apply_f)
 *   - Linux/POSIX: pthread worker dispatch (zero leaks under ASan/LSan)
 */

/* Returns active SIMD ISA identifier: "ARM64-NEON", "AVX-512F", "AVX2", or "SCALAR". */
const char *phase_ai_attn_isa_name(void);

/* Returns detected default worker thread count (clamped to [1, 64]). */
size_t phase_ai_attn_default_threads(void);

/*
 * Kernel 1: Fused RMSNorm
 *   out[b * dim + i] = (x[b * dim + i] / sqrt(mean(x[b, :]^2) + eps)) * weight[i]
 *
 * Shapes:
 *   x, out: [batch_size, dim] contiguous row-major
 *   weight: [dim]
 */
void phase_ai_rmsnorm_scalar(
    const float *x,
    const float *weight,
    float *out,
    size_t batch_size,
    size_t dim,
    float eps
);

void phase_ai_rmsnorm_f32(
    const float *x,
    const float *weight,
    float *out,
    size_t batch_size,
    size_t dim,
    float eps
);

/*
 * Kernel 2: Rotary Position Embedding (RoPE)
 *   Pairwise rotation for each position pos, head h, pair p = 0 .. (head_dim / 2 - 1):
 *     out_even = x_even * c - x_odd * s
 *     out_odd  = x_even * s + x_odd * c
 *   If head_dim is odd, the last element in each head vector is copied unchanged.
 *
 * Shapes:
 *   x, out: [seq_len, num_heads, head_dim] contiguous
 *   cos_table, sin_table: [seq_len, head_dim / 2] contiguous
 */
void phase_ai_rope_scalar(
    const float *x,
    const float *cos_table,
    const float *sin_table,
    float *out,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim
);

void phase_ai_rope_f32(
    const float *x,
    const float *cos_table,
    const float *sin_table,
    float *out,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim
);

/*
 * Kernel 3: Zero-Alloc Online-Softmax Flash-Style Scaled Dot-Product Attention (SDPA)
 *   O[h, q, d] = sum_k softmax(Q[h, q] . K[h, k] / sqrt(head_dim)) * V[h, k, d]
 *
 * Uses 1-pass streaming online softmax with zero O(seq_len^2) heap allocation.
 * Shapes:
 *   q, k, v, out: [num_heads, seq_len, head_dim] contiguous
 */
void phase_ai_sdpa_scalar(
    const float *q,
    const float *k,
    const float *v,
    float *out,
    size_t num_heads,
    size_t seq_len,
    size_t head_dim
);

void phase_ai_sdpa_f32(
    const float *q,
    const float *k,
    const float *v,
    float *out,
    size_t num_heads,
    size_t seq_len,
    size_t head_dim
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_AI_ATTN_SIMD_H */
