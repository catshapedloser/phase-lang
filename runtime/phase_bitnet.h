#ifndef PHASE_BITNET_H
#define PHASE_BITNET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase v2 Milestone V2.2 — Native `b1` (1-Bit Binary) & `t2` (1.58-Bit Ternary)
 * Linear Algebra + Race-Free Metal 4 `1.60 bpw M5-One16` & FlashDecoding Split-K
 *
 * Linking Architecture (Zero-Dependency Pure-CPU Guarantee):
 *   - Pure-CPU binaries link ONLY `runtime/phase_bitnet.c` (+ `phase_sme2.c`),
 *     referencing `@phase_bitnet_cpu_*` symbols (ZERO Metal/Foundation link!).
 *   - GPU / `#gpu` binaries additionally link `runtime/phase_bitnet.m` +
 *     `-framework Metal -framework Foundation`, referencing `@phase_bitnet_gpu_*`.
 * ============================================================================ */

/* Opaque packed ternary (`t2`, 1.58-bit) and binary (`b1`, 1-bit) weight tensors.
 * Backing `phase_bitnet_t2_t` stores:
 *   - `1.6000 bpw` M-axis 5-rows/byte layout (`ceil(M/5) * K` bytes, -20.0% DRAM vs 2.00 bpw)
 *   - `2.0000 bpw` SME2 `BMOPA`/`BMOPS` block-16 layout (`ceil(M/16) * K32 * 32` u32 + `row_net_sum[M]`)
 *   - `2.0000 bpw` row-major GPU bitplane layout (`M * K32 * 2` u32) for exact cross-verification
 * Backing `phase_bitnet_b1_t` stores:
 *   - `1.0000 bpw` SME2 `BMOPA` block-16 layout (`ceil(M/16) * K32 * 16` u32 + `row_neg_count[M]`)
 *   - `1.0000 bpw` row-major GPU layout (`M * K32` u32)
 */
typedef struct phase_bitnet_t2 phase_bitnet_t2_t;
typedef struct phase_bitnet_b1 phase_bitnet_b1_t;

/* Deterministic allocation balance counters (for zero-leak verification independent of host `leaks` daemon) */
int64_t phase_bitnet_cpu_live_allocs(void);
int64_t phase_bitnet_cpu_live_bytes(void);

/* Tracked 128B-aligned allocator shared between `phase_bitnet.c` and `phase_bitnet.m` */
void *phase_bitnet_cpu_alloc128(size_t bytes);
void phase_bitnet_cpu_free(void *ptr, size_t bytes);

/* Unbiased rejection-sampled 5-trit byte draw in exact uniform `0..242` (`3^5 = 243`) */
uint8_t phase_bitnet_cpu_draw_trit5_unbiased(uint64_t *rng_state);

/* ============================================================================
 * CPU API (`runtime/phase_bitnet.c` — zero Metal/Foundation dependency!)
 * ============================================================================ */

/* Create / pack / inspect / free `tensor<t2>[M, K]` */
phase_bitnet_t2_t *phase_bitnet_cpu_t2_new_seeded(size_t M, size_t K, uint64_t seed);
phase_bitnet_t2_t *phase_bitnet_cpu_t2_pack_i8(const int8_t *trits, size_t M, size_t K);
void phase_bitnet_cpu_t2_free(phase_bitnet_t2_t *t);
size_t phase_bitnet_cpu_t2_rows(const phase_bitnet_t2_t *t);
size_t phase_bitnet_cpu_t2_cols(const phase_bitnet_t2_t *t);
size_t phase_bitnet_cpu_t2_bytes_160bpw(const phase_bitnet_t2_t *t);
size_t phase_bitnet_cpu_t2_bytes_200bpw(const phase_bitnet_t2_t *t);
const uint8_t *phase_bitnet_cpu_t2_data_160m5(const phase_bitnet_t2_t *t);
const uint32_t *phase_bitnet_cpu_t2_data_200rm(const phase_bitnet_t2_t *t);

/* Create / pack / inspect / free `tensor<b1>[M, K]` */
phase_bitnet_b1_t *phase_bitnet_cpu_b1_new_seeded(size_t M, size_t K, uint64_t seed);
phase_bitnet_b1_t *phase_bitnet_cpu_b1_pack_i8(const int8_t *bits, size_t M, size_t K);
void phase_bitnet_cpu_b1_free(phase_bitnet_b1_t *b);
size_t phase_bitnet_cpu_b1_rows(const phase_bitnet_b1_t *b);
size_t phase_bitnet_cpu_b1_cols(const phase_bitnet_b1_t *b);
size_t phase_bitnet_cpu_b1_bytes_100bpw(const phase_bitnet_b1_t *b);
const uint32_t *phase_bitnet_cpu_b1_data_100rm(const phase_bitnet_b1_t *b);

/* Quantize FP32 activation vector x[K] -> int8 q[K] & bitplanes x_bp16[K32][16] */
float phase_bitnet_cpu_quant_act_f32_to_i8(
    const float *x,
    size_t K,
    int8_t *q_out,
    uint32_t *x_bp16_out
);

/* SIMD-accelerated CPU GEMV/MatMul/GEMM: ARMv9 SME2, x86_64 AVX-512F/BW & AVX2, ARM64 NEON, and LUT-4 scalar fallback */
void phase_bitnet_cpu_gemv_t2(
    const phase_bitnet_t2_t *w,
    const float *x,
    float *y,
    float w_scale
);
void phase_bitnet_cpu_matmul_t2(
    const phase_bitnet_t2_t *w,
    const float *X, /* [K x N] row-major */
    float *Y,       /* [M x N] row-major */
    size_t N,
    float w_scale
);
/* Batched row-major 1.58-bit ternary GEMM: x_batch [batch x K] -> y_batch [batch x M], bit-exact vs ref */
int32_t phase_bitnet_cpu_gemm_t2(
    const phase_bitnet_t2_t *w,
    const float *x_batch,
    size_t x_len,
    float *y_batch,
    size_t y_len,
    size_t batch,
    float w_scale
);
void phase_bitnet_cpu_ref_gemv_t2(
    const phase_bitnet_t2_t *w,
    const float *x,
    float *y,
    float w_scale
);

void phase_bitnet_cpu_gemv_b1(
    const phase_bitnet_b1_t *w,
    const float *x,
    float *y,
    float w_scale
);
void phase_bitnet_cpu_matmul_b1(
    const phase_bitnet_b1_t *w,
    const float *X, /* [K x N] row-major */
    float *Y,       /* [M x N] row-major */
    size_t N,
    float w_scale
);
void phase_bitnet_cpu_ref_gemv_b1(
    const phase_bitnet_b1_t *w,
    const float *x,
    float *y,
    float w_scale
);

/* Exact CPU GQA Attention reference over pre-RoPE'd `(q, k_cache, v_cache)` in `[0, seq_len)`
 * (`head_dim <= 256`, `(head_dim & 3) == 0` guarded).
 * Note: `pos` is ABI-reserved for parity with fused-RoPE attention and is intentionally ignored. */
int64_t phase_bitnet_cpu_flash_gqa_decode(
    const float *q,
    const float *k_cache,
    const float *v_cache,
    float *out,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t seq_len,
    size_t kv_stride,
    size_t pos
);

/* Deterministic vocabulary tokenizer / detokenizer (pure CPU, 1024-token vocabulary) */
uint32_t phase_bitnet_cpu_vocab_encode(const char *word, size_t len);
const char *phase_bitnet_cpu_vocab_decode(uint32_t tok_id);
void phase_bitnet_cpu_vocab_print(uint32_t tok_id);

/* ============================================================================
 * Metal 4 GPU API (`runtime/phase_bitnet.m` + `runtime/phase_bitnet.metal`)
 * Only linked when `@phase_bitnet_gpu_*` symbols appear in emitted LLVM IR!
 * ============================================================================ */

void phase_bitnet_gpu_gemv_t2(
    const phase_bitnet_t2_t *w,
    const float *x,
    float *y,
    float w_scale
);
void phase_bitnet_gpu_matmul_t2(
    const phase_bitnet_t2_t *w,
    const float *X,
    float *Y,
    size_t N,
    float w_scale
);
void phase_bitnet_gpu_gemv_b1(
    const phase_bitnet_b1_t *w,
    const float *x,
    float *y,
    float w_scale
);
void phase_bitnet_gpu_matmul_b1(
    const phase_bitnet_b1_t *w,
    const float *X,
    float *Y,
    size_t N,
    float w_scale
);

/* Race-Free Generalized FlashDecoding Split-K on Metal 4 GPU over pre-RoPE'd `(q, k_cache, v_cache)`
 * (`tg_size == 32` reduce guard, `(tg_size & 31) == 0` split guard, `head_dim <= 256`).
 * Note: `pos` is ABI-reserved for parity with fused-RoPE attention and is intentionally ignored. */
int64_t phase_bitnet_gpu_flash_gqa_decode(
    const float *q,
    const float *k_cache,
    const float *v_cache,
    float *out,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t seq_len,
    size_t kv_stride,
    size_t pos
);

/* Wave 5 `bitnet_v11` In-Register Near-Bent Signed FWHT (`R = H_128 * D_bent`) +
 * Per-Head `float`-INT8 KV FlashDecoding Split-K (`-48.4%` KV DRAM, `head_dim == 128` guarded,
 * pre-add NaN/Inf sanitized). Quantizes `(k_cache, v_cache)` via `R` into INT8 + float scale,
 * then executes `gpu_flashdecoding_splitk_gen_v11_q8_fwht_blk4` + exact split-K reduce.
 * Returns 0 on success, negative error code on invalid args (including `head_dim != 128`). */
int64_t phase_bitnet_gpu_flash_gqa_q8_fwht_decode(
    const float *q,
    const float *k_cache,
    const float *v_cache,
    float *out,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t seq_len,
    size_t kv_stride
);

/* Full Multi-Layer BitNet-b1.58 Autoregressive LLM Engine (55-bit generational handle table):
 *   mode 0 = 1.60b M5-One16 tern lm_head (FP16 KV)
 *   mode 1 = 2.00b tern lm_head (FP16 KV)
 *   mode 2 = 1.60b FP16 lm_head (FP16 KV)
 *   mode 3 = CPU exact ref (independent KV)
 *   mode 4 = CPU exact ref (matched GPU KV)
 *   mode 5 = 1.60b M5-One16 + Wave 5 Near-Bent FWHT Per-Head float-INT8 KV (-48.4% KV DRAM, requires head_dim == 128)
 * Returns token id in `[0, vocab)` on success, or `UINT32_MAX` on invalid handle/token_id/cur_seq/mode. */
uint64_t phase_bitnet_gpu_llm_init(
    size_t n_layers,
    size_t d_model,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t d_ff,
    size_t vocab,
    size_t seq0,
    size_t kv_stride,
    uint64_t seed
);
uint32_t phase_bitnet_gpu_decode_step(
    uint64_t handle,
    uint32_t token_id,
    size_t cur_seq,
    uint32_t mode
);
void phase_bitnet_gpu_llm_reset_kv(uint64_t handle);
int64_t phase_bitnet_gpu_llm_verify_numerics(
    uint64_t handle,
    uint32_t token_id,
    size_t cur_seq,
    double *out_metrics,
    size_t metrics_len
);
void phase_bitnet_gpu_llm_free(uint64_t handle);

/* Paired Cold-DRAM Apple M5 Pro Throughput Benchmarks (`config_id`: 0=2B-4T, 1=7B;
 * `lm_mode`: 0=1.60b tern, 1=2.00b tern, 2=1.60b FP16, 3=2.00b FP16, 4=1.60b tern + Bent-FWHT INT8 KV) */
int64_t phase_bitnet_gpu_bench_m5(
    uint32_t config_id,
    size_t seq_len,
    uint32_t lm_mode,
    double *out_metrics,
    size_t metrics_len
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_BITNET_H */
