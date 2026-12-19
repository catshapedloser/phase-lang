#ifndef PHASE_LLM_KV_MTP_H
#define PHASE_LLM_KV_MTP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Paged KV-Cache, MLA Compression & MTP Speculative Decode Runtime
 *
 * Zero-dependency pure C11 runtime with compile-time SIMD backends:
 *   - ARM64 NEON (__aarch64__ || __ARM_NEON)
 *   - Portable scalar fallback
 *
 * Subsystems:
 *   1. Paged KV-Cache block table allocator with FNV-1a prefix sharing,
 *      reference counting, and LRU eviction of unreferenced cached blocks.
 *   2. Multi-Head Latent Attention (MLA) compressed latent KV storage
 *      (optional per-token INT8 symmetric quantization) and absorbed-weight
 *      paged decode matching reference uncompressed attention.
 *   3. Multi-Token Prediction (MTP) speculative decode verify loops
 *      (lossless greedy and exact rejection-sampling) with KV rollback.
 */

#define PHASE_KV_INVALID_BLOCK UINT32_MAX
#define PHASE_KV_MAX_PREFIX_BUCKETS 1024u

/* Returns active SIMD ISA identifier: "ARM64-NEON" or "SCALAR". */
const char *phase_kv_mtp_isa_name(void);

/* 64-bit FNV-1a hash helper for prefix-cache block keying. */
uint64_t phase_kv_fnv1a64(const void *data, size_t nbytes, uint64_t seed);

/* =========================================================================
 * 1. Paged KV-Cache Block Pool & Prefix Sharing
 * ========================================================================= */

typedef struct {
    uint32_t refcount;       /* Active sequence references (0 = free or cached-LRU). */
    uint8_t  in_freelist;    /* 1 if currently available on the free stack. */
    uint8_t  is_cached;      /* 1 if indexed in the prefix hash table. */
    uint16_t filled_tokens;  /* Number of populated token slots in [0, page_size]. */
    uint64_t prefix_hash;    /* Rolling FNV-1a hash covering prefix through this block. */
    uint64_t last_access;    /* Monotonic LRU tick. */
    uint32_t hash_next;      /* Intrusive hash-bucket chain link. */
} PhaseKvBlockMeta;

typedef struct {
    uint32_t num_blocks;     /* Total physical blocks in the pool. */
    uint32_t page_size;      /* Tokens per physical block. */
    uint32_t d_entry;        /* Float32 elements stored per token slot. */
    float   *data;           /* Contiguous slab: [num_blocks, page_size, d_entry]. */
    PhaseKvBlockMeta *meta;  /* Per-block metadata [num_blocks]. */
    uint32_t *freelist;      /* Stack of free block IDs. */
    uint32_t freelist_top;   /* Count of blocks on freelist. */
    uint32_t buckets[PHASE_KV_MAX_PREFIX_BUCKETS];
    uint64_t access_clock;

    /* Telemetry counters */
    uint32_t active_blocks;
    uint32_t peak_blocks;
    uint64_t alloc_ops;
    uint64_t prefix_hits;
    uint64_t prefix_misses;
    uint64_t evictions;
} PhaseKvPool;

typedef struct {
    uint32_t *block_ids;     /* Logical -> physical block table. */
    uint32_t num_blocks;     /* Allocated logical block entries. */
    uint32_t cap_blocks;     /* Capacity of block_ids array. */
    uint32_t len_tokens;     /* Logical token length of sequence. */
    uint64_t rolling_hash;   /* Prefix hash through last completed block. */
} PhaseKvSeq;

/* Initializes a paged KV pool. Returns 0 on success, -1 on invalid args or OOM. */
int phase_kv_pool_init(PhaseKvPool *pool, uint32_t num_blocks, uint32_t page_size, uint32_t d_entry);
void phase_kv_pool_free(PhaseKvPool *pool);

/* Bytes stored per token in this pool (payload only, excluding metadata). */
size_t phase_kv_pool_bytes_per_token(const PhaseKvPool *pool);

/* Allocates a physical block (evicting LRU unreferenced cached block if needed). */
uint32_t phase_kv_pool_alloc_block(PhaseKvPool *pool);

/* Drops one reference to a block; returns to freelist (or keeps cached if full+hashed). */
void phase_kv_pool_release_block(PhaseKvPool *pool, uint32_t block_id);

/* Registers a full block in the prefix hash table under prefix_hash. */
int phase_kv_pool_insert_prefix(PhaseKvPool *pool, uint32_t block_id, uint64_t prefix_hash);

/* Looks up a cached full block by prefix_hash. Returns block_id or PHASE_KV_INVALID_BLOCK. */
uint32_t phase_kv_pool_lookup_prefix(PhaseKvPool *pool, uint64_t prefix_hash);

/* Sequence management */
int phase_kv_seq_init(PhaseKvSeq *seq, uint32_t initial_cap_blocks);
void phase_kv_seq_free(PhaseKvPool *pool, PhaseKvSeq *seq);

/* Appends one token vector [d_entry] to the sequence. Returns 0 on success, -1 on OOM. */
int phase_kv_seq_append(PhaseKvPool *pool, PhaseKvSeq *seq, const float *token_vec, uint64_t token_id);

/* Attaches a shared prefix block if present in cache. Returns 1 on hit, 0 on miss. */
int phase_kv_seq_try_share_prefix(PhaseKvPool *pool, PhaseKvSeq *seq, uint64_t prefix_hash);

/* Truncates sequence back to new_len_tokens (used for MTP speculative rollback). */
int phase_kv_seq_truncate(PhaseKvPool *pool, PhaseKvSeq *seq, uint32_t new_len_tokens);

/* Returns read-only pointer to token at logical index pos, or NULL if out of bounds. */
const float *phase_kv_seq_token_ptr(const PhaseKvPool *pool, const PhaseKvSeq *seq, uint32_t pos);

/* =========================================================================
 * 2. Multi-Head Latent Attention (MLA) Compression & Absorbed Decode
 * ========================================================================= */

typedef struct {
    size_t num_heads;
    size_t head_dim;    /* Per-head Q/K_nope/V dimension. */
    size_t d_latent;    /* Shared compressed KV latent dimension (c_kv). */
    size_t d_rope;      /* Decoupled RoPE key/query dimension (k_rope / q_rope). */
} PhaseMlaConfig;

/* Theoretical bytes per token for standard MHA vs MLA float32 vs MLA INT8. */
size_t phase_mla_mha_bytes_per_token(const PhaseMlaConfig *cfg);
size_t phase_mla_f32_bytes_per_token(const PhaseMlaConfig *cfg);
size_t phase_mla_int8_bytes_per_token(const PhaseMlaConfig *cfg);

/* Quantize / dequantize a single MLA entry [d_latent + d_rope]. */
void phase_mla_quantize_entry_i8(const float *src, size_t dim, int8_t *dst_q, float *out_scale);
void phase_mla_dequantize_entry_i8(const int8_t *src_q, float scale, size_t dim, float *dst);

/* Packed symmetric INT4 MLA latent KV codec (2 nibbles/byte in [-7, +7] + float scale).
 * Achieves ~93x compression vs standard MHA (e.g. 44 B/tok vs 4096 B/tok at d_latent=64, d_rope=16). */
size_t phase_mla_int4_bytes_per_token(const PhaseMlaConfig *cfg);
void phase_mla_quantize_entry_i4(const float *src, size_t dim, uint8_t *dst_packed, float *out_scale);
void phase_mla_dequantize_entry_i4(const uint8_t *src_packed, float scale, size_t dim, float *dst);

/*
 * Reference uncompressed MLA decode (single query token against paged latent KV).
 * Matrix layouts (row-major):
 *   q_nope:  [num_heads, head_dim]
 *   q_rope:  [num_heads, d_rope]
 *   w_uk:    [num_heads, head_dim, d_latent]
 *   w_uv:    [num_heads, head_dim, d_latent]
 *   out:     [num_heads, head_dim]
 */
int phase_mla_decode_reference_f32(
    const PhaseMlaConfig *cfg,
    const PhaseKvPool *pool,
    const PhaseKvSeq *seq,
    const float *q_nope,
    const float *q_rope,
    const float *w_uk,
    const float *w_uv,
    float *out,
    float *scratch,
    size_t scratch_len
);

/*
 * Absorbed-weight MLA decode (NEON-accelerated):
 *   q_abs[h] = q_nope[h] @ W_uk[h]   (dim d_latent, computed once per step)
 *   Scores directly against cached c_kv[t], accumulates o_lat[h] = sum_t attn_t * c_kv[t],
 *   then projects up once: out[h] = o_lat[h] @ W_uv[h]^T.
 */
int phase_mla_decode_absorbed_f32(
    const PhaseMlaConfig *cfg,
    const PhaseKvPool *pool,
    const PhaseKvSeq *seq,
    const float *q_nope,
    const float *q_rope,
    const float *w_uk,
    const float *w_uv,
    float *out,
    float *scratch,
    size_t scratch_len
);

/*
 * Absorbed-weight MLA decode over INT8-quantized latent KV entries.
 *   kv_q:     [seq_len, d_latent + d_rope] int8_t contiguous
 *   kv_scale: [seq_len] float per-token symmetric scales
 */
int phase_mla_decode_absorbed_i8(
    const PhaseMlaConfig *cfg,
    const int8_t *kv_q,
    const float *kv_scale,
    uint32_t seq_len,
    const float *q_nope,
    const float *q_rope,
    const float *w_uk,
    const float *w_uv,
    float *out,
    float *scratch,
    size_t scratch_len
);

/* =========================================================================
 * 3. Multi-Token Prediction (MTP) Speculative Decode Verification
 * ========================================================================= */

typedef struct {
    size_t accepted_draft;  /* Number of draft tokens accepted in [0, k_draft]. */
    uint32_t bonus_token;   /* Next verified token (correction or bonus). */
    uint32_t emitted_count; /* Always accepted_draft + 1. */
} PhaseMtpVerifyResult;

/* Lossless greedy MTP verification (bit-exact parity with autoregressive decode). */
PhaseMtpVerifyResult phase_mtp_verify_greedy(
    const uint32_t *draft_tokens,
    size_t k_draft,
    const float *target_logits,
    size_t vocab_size,
    uint32_t *out_tokens
);

/* Exact speculative rejection sampling with residual distribution recovery. */
PhaseMtpVerifyResult phase_mtp_verify_sampling(
    const uint32_t *draft_tokens,
    size_t k_draft,
    const float *draft_probs,
    const float *target_probs,
    size_t vocab_size,
    const float *uniform_u,
    float fallback_u,
    uint32_t *out_tokens
);


/* 1-pass online-softmax FlashDecoding MLA decode over packed symmetric INT4
 * latent KV entries (44 B/tok, 93.09x compression vs MHA at d_latent=64, d_rope=16).
 *   kv_packed: [seq_len, (d_latent + d_rope + 1) / 2] uint8_t contiguous
 *   kv_scale:  [seq_len] float per-token symmetric scales */
int phase_mla_decode_absorbed_i4(
    const PhaseMlaConfig *cfg,
    const uint8_t *kv_packed,
    const float *kv_scale,
    uint32_t seq_len,
    const float *q_nope,
    const float *q_rope,
    const float *w_uk,
    const float *w_uv,
    float *out,
    float *scratch,
    size_t scratch_len
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_LLM_KV_MTP_H */
