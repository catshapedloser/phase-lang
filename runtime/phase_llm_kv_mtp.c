#include "phase_llm_kv_mtp.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PHASE_KV_USE_NEON 1
#else
#define PHASE_KV_USE_NEON 0
#endif

const char *phase_kv_mtp_isa_name(void) {
#if PHASE_KV_USE_NEON
    return "ARM64-NEON";
#else
    return "SCALAR";
#endif
}

uint64_t phase_kv_fnv1a64(const void *data, size_t nbytes, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = (seed == 0u) ? 14695981039346656037ULL : seed;
    for (size_t i = 0; i < nbytes; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline float phase_dot_f32(const float *a, const float *b, size_t n) {
#if PHASE_KV_USE_NEON
    size_t i = 0;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc0);
    for (; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

static inline void phase_axpy_f32(float *dst, const float *src, float alpha, size_t n) {
#if PHASE_KV_USE_NEON
    size_t i = 0;
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vd = vld1q_f32(dst + i);
        float32x4_t vs = vld1q_f32(src + i);
        vst1q_f32(dst + i, vfmaq_f32(vd, vs, va));
    }
    for (; i < n; i++) {
        dst[i] += alpha * src[i];
    }
#else
    for (size_t i = 0; i < n; i++) {
        dst[i] += alpha * src[i];
    }
#endif
}

static inline float phase_dot_f32_i8(const float *a, const int8_t *b, size_t n) {
#if PHASE_KV_USE_NEON
    size_t i = 0;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        int8x16_t bq = vld1q_s8(b + i);
        int16x8_t b16_lo = vmovl_s8(vget_low_s8(bq));
        int16x8_t b16_hi = vmovl_s8(vget_high_s8(bq));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16_lo))));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16_lo))));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16_hi))));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16_hi))));
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        int8x8_t b8 = vld1_s8(b + i);
        int16x8_t b16 = vmovl_s8(b8);
        acc = vfmaq_f32(acc, vld1q_f32(a + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16))));
        acc = vfmaq_f32(acc, vld1q_f32(a + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16))));
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; i++) {
        sum += a[i] * (float)b[i];
    }
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        sum += a[i] * (float)b[i];
    }
    return sum;
#endif
}

static inline void phase_axpy_i8_f32(float *dst, const int8_t *src, float alpha, size_t n) {
#if PHASE_KV_USE_NEON
    size_t i = 0;
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 8 <= n; i += 8) {
        int8x8_t s8 = vld1_s8(src + i);
        int16x8_t s16 = vmovl_s8(s8);
        float32x4_t sf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
        float32x4_t sf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16)));
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), sf0, va));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), sf1, va));
    }
    for (; i < n; i++) {
        dst[i] += alpha * (float)src[i];
    }
#else
    for (size_t i = 0; i < n; i++) {
        dst[i] += alpha * (float)src[i];
    }
#endif
}

/* =========================================================================
 * 1. Paged KV-Cache Block Pool & Prefix Sharing
 * ========================================================================= */

static void kv_hash_remove(PhaseKvPool *pool, uint32_t block_id) {
    if (!pool->meta[block_id].is_cached) {
        return;
    }
    uint32_t bkt = (uint32_t)(pool->meta[block_id].prefix_hash & (PHASE_KV_MAX_PREFIX_BUCKETS - 1u));
    uint32_t *pp = &pool->buckets[bkt];
    while (*pp != PHASE_KV_INVALID_BLOCK) {
        if (*pp == block_id) {
            *pp = pool->meta[block_id].hash_next;
            pool->meta[block_id].hash_next = PHASE_KV_INVALID_BLOCK;
            pool->meta[block_id].is_cached = 0;
            return;
        }
        pp = &pool->meta[*pp].hash_next;
    }
    pool->meta[block_id].is_cached = 0;
}

int phase_kv_pool_init(PhaseKvPool *pool, uint32_t num_blocks, uint32_t page_size, uint32_t d_entry) {
    if (!pool || num_blocks == 0 || page_size == 0 || d_entry == 0) {
        return -1;
    }
    memset(pool, 0, sizeof(*pool));
    size_t slab_elems = (size_t)num_blocks * (size_t)page_size * (size_t)d_entry;
    pool->data = (float *)calloc(slab_elems, sizeof(float));
    pool->meta = (PhaseKvBlockMeta *)calloc(num_blocks, sizeof(PhaseKvBlockMeta));
    pool->freelist = (uint32_t *)malloc((size_t)num_blocks * sizeof(uint32_t));
    if (!pool->data || !pool->meta || !pool->freelist) {
        phase_kv_pool_free(pool);
        return -1;
    }
    pool->num_blocks = num_blocks;
    pool->page_size = page_size;
    pool->d_entry = d_entry;
    pool->freelist_top = num_blocks;
    for (uint32_t i = 0; i < num_blocks; i++) {
        pool->freelist[i] = (num_blocks - 1u) - i;
        pool->meta[i].in_freelist = 1u;
        pool->meta[i].hash_next = PHASE_KV_INVALID_BLOCK;
    }
    for (uint32_t b = 0; b < PHASE_KV_MAX_PREFIX_BUCKETS; b++) {
        pool->buckets[b] = PHASE_KV_INVALID_BLOCK;
    }
    return 0;
}

void phase_kv_pool_free(PhaseKvPool *pool) {
    if (!pool) return;
    free(pool->data);
    free(pool->meta);
    free(pool->freelist);
    memset(pool, 0, sizeof(*pool));
}

size_t phase_kv_pool_bytes_per_token(const PhaseKvPool *pool) {
    if (!pool) return 0;
    return (size_t)pool->d_entry * sizeof(float);
}

static uint32_t kv_evict_lru_cached(PhaseKvPool *pool) {
    uint32_t victim = PHASE_KV_INVALID_BLOCK;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < pool->num_blocks; i++) {
        if (pool->meta[i].refcount == 0u && pool->meta[i].is_cached) {
            if (pool->meta[i].last_access < oldest) {
                oldest = pool->meta[i].last_access;
                victim = i;
            }
        }
    }
    if (victim != PHASE_KV_INVALID_BLOCK) {
        kv_hash_remove(pool, victim);
        pool->evictions++;
    }
    return victim;
}

uint32_t phase_kv_pool_alloc_block(PhaseKvPool *pool) {
    if (!pool) return PHASE_KV_INVALID_BLOCK;
    uint32_t bid = PHASE_KV_INVALID_BLOCK;
    if (pool->freelist_top > 0u) {
        bid = pool->freelist[--pool->freelist_top];
        pool->meta[bid].in_freelist = 0u;
    } else {
        bid = kv_evict_lru_cached(pool);
        if (bid == PHASE_KV_INVALID_BLOCK) {
            return PHASE_KV_INVALID_BLOCK;
        }
    }
    pool->meta[bid].refcount = 1u;
    pool->meta[bid].filled_tokens = 0u;
    pool->meta[bid].prefix_hash = 0u;
    pool->meta[bid].last_access = ++pool->access_clock;
    pool->active_blocks++;
    if (pool->active_blocks > pool->peak_blocks) {
        pool->peak_blocks = pool->active_blocks;
    }
    pool->alloc_ops++;
    return bid;
}

void phase_kv_pool_release_block(PhaseKvPool *pool, uint32_t block_id) {
    if (!pool || block_id >= pool->num_blocks) return;
    PhaseKvBlockMeta *m = &pool->meta[block_id];
    if (m->refcount == 0u) return;
    m->refcount--;
    if (m->refcount == 0u) {
        pool->active_blocks--;
        m->last_access = ++pool->access_clock;
        if (!m->is_cached && !m->in_freelist) {
            m->filled_tokens = 0u;
            m->prefix_hash = 0u;
            pool->freelist[pool->freelist_top++] = block_id;
            m->in_freelist = 1u;
        }
    }
}

int phase_kv_pool_insert_prefix(PhaseKvPool *pool, uint32_t block_id, uint64_t prefix_hash) {
    if (!pool || block_id >= pool->num_blocks || prefix_hash == 0u) return -1;
    PhaseKvBlockMeta *m = &pool->meta[block_id];
    if (m->filled_tokens != pool->page_size) return -1;
    if (m->is_cached) {
        if (m->prefix_hash == prefix_hash) return 0;
        kv_hash_remove(pool, block_id);
    }
    uint32_t existing = phase_kv_pool_lookup_prefix(pool, prefix_hash);
    if (existing != PHASE_KV_INVALID_BLOCK) {
        return 0;
    }
    uint32_t bkt = (uint32_t)(prefix_hash & (PHASE_KV_MAX_PREFIX_BUCKETS - 1u));
    m->prefix_hash = prefix_hash;
    m->hash_next = pool->buckets[bkt];
    m->is_cached = 1u;
    pool->buckets[bkt] = block_id;
    return 0;
}

uint32_t phase_kv_pool_lookup_prefix(PhaseKvPool *pool, uint64_t prefix_hash) {
    if (!pool || prefix_hash == 0u) return PHASE_KV_INVALID_BLOCK;
    uint32_t bkt = (uint32_t)(prefix_hash & (PHASE_KV_MAX_PREFIX_BUCKETS - 1u));
    uint32_t cur = pool->buckets[bkt];
    while (cur != PHASE_KV_INVALID_BLOCK) {
        if (pool->meta[cur].is_cached && pool->meta[cur].prefix_hash == prefix_hash) {
            pool->meta[cur].last_access = ++pool->access_clock;
            return cur;
        }
        cur = pool->meta[cur].hash_next;
    }
    return PHASE_KV_INVALID_BLOCK;
}

int phase_kv_seq_init(PhaseKvSeq *seq, uint32_t initial_cap_blocks) {
    if (!seq) return -1;
    memset(seq, 0, sizeof(*seq));
    uint32_t cap = (initial_cap_blocks == 0u) ? 8u : initial_cap_blocks;
    seq->block_ids = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    if (!seq->block_ids) return -1;
    seq->cap_blocks = cap;
    seq->rolling_hash = 14695981039346656037ULL;
    return 0;
}

void phase_kv_seq_free(PhaseKvPool *pool, PhaseKvSeq *seq) {
    if (!seq) return;
    if (pool && seq->block_ids) {
        for (uint32_t i = 0; i < seq->num_blocks; i++) {
            phase_kv_pool_release_block(pool, seq->block_ids[i]);
        }
    }
    free(seq->block_ids);
    memset(seq, 0, sizeof(*seq));
}

static int seq_ensure_cap(PhaseKvSeq *seq, uint32_t needed) {
    if (needed <= seq->cap_blocks) return 0;
    uint32_t new_cap = seq->cap_blocks ? seq->cap_blocks * 2u : 8u;
    while (new_cap < needed) new_cap *= 2u;
    uint32_t *nb = (uint32_t *)realloc(seq->block_ids, (size_t)new_cap * sizeof(uint32_t));
    if (!nb) return -1;
    seq->block_ids = nb;
    seq->cap_blocks = new_cap;
    return 0;
}

int phase_kv_seq_append(PhaseKvPool *pool, PhaseKvSeq *seq, const float *token_vec, uint64_t token_id) {
    if (!pool || !seq || !token_vec) return -1;
    uint32_t pos = seq->len_tokens;
    uint32_t log_blk = pos / pool->page_size;
    uint32_t offset = pos % pool->page_size;

    if (log_blk >= seq->num_blocks) {
        if (seq_ensure_cap(seq, log_blk + 1u) != 0) return -1;
        uint32_t bid = phase_kv_pool_alloc_block(pool);
        if (bid == PHASE_KV_INVALID_BLOCK) return -1;
        seq->block_ids[seq->num_blocks++] = bid;
    }

    uint32_t phys = seq->block_ids[log_blk];
    float *dst = pool->data + ((size_t)phys * pool->page_size + offset) * pool->d_entry;
    memcpy(dst, token_vec, (size_t)pool->d_entry * sizeof(float));

    seq->rolling_hash = phase_kv_fnv1a64(&token_id, sizeof(token_id), seq->rolling_hash);
    seq->len_tokens++;
    if (offset + 1u > pool->meta[phys].filled_tokens) {
        pool->meta[phys].filled_tokens = (uint16_t)(offset + 1u);
    }
    pool->meta[phys].last_access = ++pool->access_clock;

    if (offset + 1u == pool->page_size) {
        (void)phase_kv_pool_insert_prefix(pool, phys, seq->rolling_hash);
    }
    return 0;
}

int phase_kv_seq_try_share_prefix(PhaseKvPool *pool, PhaseKvSeq *seq, uint64_t prefix_hash) {
    if (!pool || !seq) return 0;
    if ((seq->len_tokens % pool->page_size) != 0u) return 0;
    uint32_t bid = phase_kv_pool_lookup_prefix(pool, prefix_hash);
    if (bid == PHASE_KV_INVALID_BLOCK) {
        pool->prefix_misses++;
        return 0;
    }
    if (seq_ensure_cap(seq, seq->num_blocks + 1u) != 0) return 0;
    if (pool->meta[bid].refcount == 0u) {
        pool->active_blocks++;
        if (pool->active_blocks > pool->peak_blocks) {
            pool->peak_blocks = pool->active_blocks;
        }
    }
    pool->meta[bid].refcount++;
    pool->meta[bid].last_access = ++pool->access_clock;
    seq->block_ids[seq->num_blocks++] = bid;
    seq->len_tokens += pool->page_size;
    seq->rolling_hash = prefix_hash;
    pool->prefix_hits++;
    return 1;
}

int phase_kv_seq_truncate(PhaseKvPool *pool, PhaseKvSeq *seq, uint32_t new_len_tokens) {
    if (!pool || !seq || new_len_tokens > seq->len_tokens) return -1;
    uint32_t keep_blocks = (new_len_tokens == 0u)
        ? 0u
        : ((new_len_tokens + pool->page_size - 1u) / pool->page_size);
    while (seq->num_blocks > keep_blocks) {
        uint32_t bid = seq->block_ids[--seq->num_blocks];
        phase_kv_pool_release_block(pool, bid);
    }
    seq->len_tokens = new_len_tokens;
    return 0;
}

const float *phase_kv_seq_token_ptr(const PhaseKvPool *pool, const PhaseKvSeq *seq, uint32_t pos) {
    if (!pool || !seq || pos >= seq->len_tokens) return NULL;
    uint32_t log_blk = pos / pool->page_size;
    uint32_t offset = pos % pool->page_size;
    if (log_blk >= seq->num_blocks) return NULL;
    uint32_t phys = seq->block_ids[log_blk];
    return pool->data + ((size_t)phys * pool->page_size + offset) * pool->d_entry;
}

/* =========================================================================
 * 2. Multi-Head Latent Attention (MLA) Compression & Absorbed Decode
 * ========================================================================= */

size_t phase_mla_mha_bytes_per_token(const PhaseMlaConfig *cfg) {
    if (!cfg) return 0;
    return 2u * cfg->num_heads * cfg->head_dim * sizeof(float);
}

size_t phase_mla_f32_bytes_per_token(const PhaseMlaConfig *cfg) {
    if (!cfg) return 0;
    return (cfg->d_latent + cfg->d_rope) * sizeof(float);
}

size_t phase_mla_int8_bytes_per_token(const PhaseMlaConfig *cfg) {
    if (!cfg) return 0;
    return (cfg->d_latent + cfg->d_rope) * sizeof(int8_t) + sizeof(float);
}

void phase_mla_quantize_entry_i8(const float *src, size_t dim, int8_t *dst_q, float *out_scale) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < dim; i++) {
        float a = fabsf(src[i]);
        if (a > max_abs) max_abs = a;
    }
    float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
    float inv_scale = 1.0f / scale;
    for (size_t i = 0; i < dim; i++) {
        float v = src[i] * inv_scale;
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        dst_q[i] = (int8_t)lrintf(v);
    }
    if (out_scale) *out_scale = scale;
}

void phase_mla_dequantize_entry_i8(const int8_t *src_q, float scale, size_t dim, float *dst) {
    for (size_t i = 0; i < dim; i++) {
        dst[i] = (float)src_q[i] * scale;
    }
}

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
) {
    if (!cfg || !pool || !seq || !q_nope || !q_rope || !w_uk || !w_uv || !out) return -1;
    if (pool->d_entry != cfg->d_latent + cfg->d_rope) return -1;
    uint32_t T = seq->len_tokens;
    if (T == 0u) return -1;

    size_t H = cfg->num_heads, D = cfg->head_dim, L = cfg->d_latent, R = cfg->d_rope;
    size_t need = (size_t)T + 2u * D;
    int own_scratch = 0;
    float *buf = scratch;
    if (!buf || scratch_len < need) {
        buf = (float *)malloc(need * sizeof(float));
        if (!buf) return -1;
        own_scratch = 1;
    }
    float *scores = buf;
    float *k_tmp = scores + T;
    float *v_tmp = k_tmp + D;
    float inv_sqrt = 1.0f / sqrtf((float)(D + R));

    for (size_t h = 0; h < H; h++) {
        const float *qh_nope = q_nope + h * D;
        const float *qh_rope = q_rope + h * R;
        const float *wk_h = w_uk + h * D * L;
        const float *wv_h = w_uv + h * D * L;

        float max_s = -FLT_MAX;
        for (uint32_t t = 0; t < T; t++) {
            const float *kv_t = phase_kv_seq_token_ptr(pool, seq, t);
            const float *c_kv = kv_t;
            const float *k_rope = kv_t + L;
            for (size_t d = 0; d < D; d++) {
                k_tmp[d] = phase_dot_f32(wk_h + d * L, c_kv, L);
            }
            float s = (phase_dot_f32(qh_nope, k_tmp, D) + phase_dot_f32(qh_rope, k_rope, R)) * inv_sqrt;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }

        float sum_e = 0.0f;
        for (uint32_t t = 0; t < T; t++) {
            scores[t] = expf(scores[t] - max_s);
            sum_e += scores[t];
        }
        float inv_sum = 1.0f / sum_e;
        float *oh = out + h * D;
        memset(oh, 0, D * sizeof(float));

        for (uint32_t t = 0; t < T; t++) {
            const float *c_kv = phase_kv_seq_token_ptr(pool, seq, t);
            for (size_t d = 0; d < D; d++) {
                v_tmp[d] = phase_dot_f32(wv_h + d * L, c_kv, L);
            }
            float p = scores[t] * inv_sum;
            phase_axpy_f32(oh, v_tmp, p, D);
        }
    }

    if (own_scratch) free(buf);
    return 0;
}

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
) {
    if (!cfg || !pool || !seq || !q_nope || !q_rope || !w_uk || !w_uv || !out) return -1;
    if (pool->d_entry != cfg->d_latent + cfg->d_rope) return -1;
    uint32_t T = seq->len_tokens;
    if (T == 0u) return -1;

    size_t H = cfg->num_heads, D = cfg->head_dim, L = cfg->d_latent, R = cfg->d_rope;
    size_t need = (size_t)T + 2u * L;
    int own_scratch = 0;
    float *buf = scratch;
    if (!buf || scratch_len < need) {
        buf = (float *)malloc(need * sizeof(float));
        if (!buf) return -1;
        own_scratch = 1;
    }
    float *scores = buf;
    float *q_abs = scores + T;
    float *o_lat = q_abs + L;
    float inv_sqrt = 1.0f / sqrtf((float)(D + R));

    for (size_t h = 0; h < H; h++) {
        const float *qh_nope = q_nope + h * D;
        const float *qh_rope = q_rope + h * R;
        const float *wk_h = w_uk + h * D * L;
        const float *wv_h = w_uv + h * D * L;

        /* Absorb W_uk into q_nope ONCE per head (pre-scaled by 1/sqrt(D+R)) */
        memset(q_abs, 0, L * sizeof(float));
        for (size_t d = 0; d < D; d++) {
            phase_axpy_f32(q_abs, wk_h + d * L, qh_nope[d] * inv_sqrt, L);
        }

        /* Single-pass online softmax (FlashDecoding) over paged latent KV cache */
        memset(o_lat, 0, L * sizeof(float));
        float max_s = -FLT_MAX;
        float sum_e = 0.0f;
        uint32_t pos = 0u;
        for (uint32_t bi = 0u; bi < seq->num_blocks && pos < T; bi++) {
            uint32_t phys = seq->block_ids[bi];
            const float *blk_base = pool->data + (size_t)phys * pool->page_size * pool->d_entry;
            uint32_t lim = T - pos;
            if (lim > pool->page_size) lim = pool->page_size;
            for (uint32_t off = 0u; off < lim; off++, pos++) {
                const float *kv_t = blk_base + (size_t)off * pool->d_entry;
                float s = phase_dot_f32(q_abs, kv_t, L) + phase_dot_f32(qh_rope, kv_t + L, R) * inv_sqrt;
                if (s > max_s) {
                    float alpha = (pos == 0u) ? 0.0f : expf(max_s - s);
                    if (pos > 0u) {
                        for (size_t l = 0; l < L; l++) o_lat[l] *= alpha;
                        sum_e *= alpha;
                    }
                    max_s = s;
                    sum_e += 1.0f;
                    phase_axpy_f32(o_lat, kv_t, 1.0f, L);
                } else {
                    float w = expf(s - max_s);
                    sum_e += w;
                    phase_axpy_f32(o_lat, kv_t, w, L);
                }
            }
        }
        float inv_sum = 1.0f / sum_e;
        for (size_t l = 0; l < L; l++) o_lat[l] *= inv_sum;

        /* Project latent output up ONCE per head: out[h] = o_lat @ W_uv^T */
        float *oh = out + h * D;
        for (size_t d = 0; d < D; d++) {
            oh[d] = phase_dot_f32(wv_h + d * L, o_lat, L);
        }
    }

    if (own_scratch) free(buf);
    return 0;
}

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
) {
    if (!cfg || !kv_q || !kv_scale || seq_len == 0u || !q_nope || !q_rope || !w_uk || !w_uv || !out) {
        return -1;
    }
    size_t H = cfg->num_heads, D = cfg->head_dim, L = cfg->d_latent, R = cfg->d_rope;
    size_t stride = L + R;
    /* 1-pass online softmax FlashDecoding + pre-scaled q_abs/q_rope_sc:
     * eliminates scores[seq_len] buffer traffic, 2 extra kv_q passes,
     * and per-token inv_sqrt scaling while keeping exact numerical parity. */
    size_t need = 2u * L + R;
    int own_scratch = 0;
    float *buf = scratch;
    if (!buf || scratch_len < need) {
        buf = (float *)malloc(need * sizeof(float));
        if (!buf) return -1;
        own_scratch = 1;
    }
    float *q_abs = buf;
    float *o_lat = q_abs + L;
    float *q_rope_sc = o_lat + L;
    float inv_sqrt = 1.0f / sqrtf((float)(D + R));

    for (size_t h = 0; h < H; h++) {
        const float *qh_nope = q_nope + h * D;
        const float *qh_rope = q_rope + h * R;
        const float *wk_h = w_uk + h * D * L;
        const float *wv_h = w_uv + h * D * L;

        memset(q_abs, 0, L * sizeof(float));
        for (size_t d = 0; d < D; d++) {
            phase_axpy_f32(q_abs, wk_h + d * L, qh_nope[d] * inv_sqrt, L);
        }
        for (size_t r = 0; r < R; r++) {
            q_rope_sc[r] = qh_rope[r] * inv_sqrt;
        }

        float max_s = -FLT_MAX;
        float sum_e = 0.0f;
        memset(o_lat, 0, L * sizeof(float));
        for (uint32_t t = 0u; t < seq_len; t++) {
            const int8_t *row = kv_q + (size_t)t * stride;
            float sc = kv_scale[t];
            float s = (phase_dot_f32_i8(q_abs, row, L) + phase_dot_f32_i8(q_rope_sc, row + L, R)) * sc;
            if (s > max_s) {
                float alpha = (t == 0u) ? 0.0f : expf(max_s - s);
                max_s = s;
                sum_e = sum_e * alpha + 1.0f;
                for (size_t l = 0; l < L; l++) o_lat[l] *= alpha;
                phase_axpy_i8_f32(o_lat, row, sc, L);
            } else {
                float w = expf(s - max_s);
                sum_e += w;
                phase_axpy_i8_f32(o_lat, row, w * sc, L);
            }
        }
        float inv_sum = 1.0f / sum_e;
        for (size_t l = 0; l < L; l++) o_lat[l] *= inv_sum;

        float *oh = out + h * D;
        for (size_t d = 0; d < D; d++) {
            oh[d] = phase_dot_f32(wv_h + d * L, o_lat, L);
        }
    }

    if (own_scratch) free(buf);
    return 0;
}

/* =========================================================================
 * 3. Multi-Token Prediction (MTP) Speculative Decode Verification
 * ========================================================================= */

static uint32_t argmax_f32(const float *v, size_t n) {
    uint32_t best = 0u;
    float best_val = v[0];
    for (size_t i = 1; i < n; i++) {
        if (v[i] > best_val) {
            best_val = v[i];
            best = (uint32_t)i;
        }
    }
    return best;
}

PhaseMtpVerifyResult phase_mtp_verify_greedy(
    const uint32_t *draft_tokens,
    size_t k_draft,
    const float *target_logits,
    size_t vocab_size,
    uint32_t *out_tokens
) {
    PhaseMtpVerifyResult res;
    res.accepted_draft = 0u;
    res.bonus_token = 0u;
    res.emitted_count = 0u;
    if (!target_logits || vocab_size == 0u || !out_tokens) return res;

    size_t accepted = 0u;
    for (size_t i = 0; i < k_draft; i++) {
        uint32_t tgt = argmax_f32(target_logits + i * vocab_size, vocab_size);
        if (draft_tokens && draft_tokens[i] == tgt) {
            out_tokens[accepted++] = tgt;
        } else {
            out_tokens[accepted] = tgt;
            res.accepted_draft = accepted;
            res.bonus_token = tgt;
            res.emitted_count = (uint32_t)(accepted + 1u);
            return res;
        }
    }

    uint32_t bonus = argmax_f32(target_logits + k_draft * vocab_size, vocab_size);
    out_tokens[accepted] = bonus;
    res.accepted_draft = accepted;
    res.bonus_token = bonus;
    res.emitted_count = (uint32_t)(accepted + 1u);
    return res;
}

static uint32_t sample_categorical(const float *probs, size_t n, float u) {
    float c = 0.0f;
    for (size_t i = 0; i < n; i++) {
        c += probs[i];
        if (u < c) return (uint32_t)i;
    }
    return (uint32_t)(n - 1u);
}

PhaseMtpVerifyResult phase_mtp_verify_sampling(
    const uint32_t *draft_tokens,
    size_t k_draft,
    const float *draft_probs,
    const float *target_probs,
    size_t vocab_size,
    const float *uniform_u,
    float fallback_u,
    uint32_t *out_tokens
) {
    PhaseMtpVerifyResult res;
    res.accepted_draft = 0u;
    res.bonus_token = 0u;
    res.emitted_count = 0u;
    if (!target_probs || vocab_size == 0u || !out_tokens) return res;

    size_t accepted = 0u;
    for (size_t i = 0; i < k_draft; i++) {
        uint32_t d = draft_tokens[i];
        const float *pt = target_probs + i * vocab_size;
        const float *pd = draft_probs + i * vocab_size;
        float pd_val = (d < vocab_size && pd[d] > 1e-12f) ? pd[d] : 1e-12f;
        float pt_val = (d < vocab_size) ? pt[d] : 0.0f;
        float accept_prob = pt_val / pd_val;
        if (accept_prob > 1.0f) accept_prob = 1.0f;

        if (uniform_u[i] <= accept_prob) {
            out_tokens[accepted++] = d;
        } else {
            float z = 0.0f;
            for (size_t v = 0; v < vocab_size; v++) {
                float diff = pt[v] - pd[v];
                if (diff > 0.0f) z += diff;
            }
            uint32_t corr = 0u;
            if (z > 1e-12f) {
                float target = fallback_u * z;
                float c = 0.0f;
                for (size_t v = 0; v < vocab_size; v++) {
                    float diff = pt[v] - pd[v];
                    if (diff > 0.0f) {
                        c += diff;
                        if (target <= c) {
                            corr = (uint32_t)v;
                            break;
                        }
                    }
                }
            } else {
                corr = sample_categorical(pt, vocab_size, fallback_u);
            }
            out_tokens[accepted] = corr;
            res.accepted_draft = accepted;
            res.bonus_token = corr;
            res.emitted_count = (uint32_t)(accepted + 1u);
            return res;
        }
    }

    uint32_t bonus = sample_categorical(target_probs + k_draft * vocab_size, vocab_size, fallback_u);
    out_tokens[accepted] = bonus;
    res.accepted_draft = accepted;
    res.bonus_token = bonus;
    res.emitted_count = (uint32_t)(accepted + 1u);
    return res;
}

/* =========================================================================
 * Packed Symmetric INT4 MLA Latent KV Codec (2 values/byte in [-7, +7])
 * ========================================================================= */
size_t phase_mla_int4_bytes_per_token(const PhaseMlaConfig *cfg) {
    if (!cfg) return 0u;
    size_t dim = cfg->d_latent + cfg->d_rope;
    return ((dim + 1u) / 2u) + sizeof(float);
}

static inline uint8_t phase_mla_pack_i4(int v) {
    if (v > 7) v = 7;
    if (v < -7) v = -7;
    return (uint8_t)(v & 0x0F);
}

static inline int phase_mla_unpack_i4(uint8_t nib) {
    int v = (int)(nib & 0x0F);
    return (v >= 8) ? (v - 16) : v;
}

void phase_mla_quantize_entry_i4(const float *src, size_t dim, uint8_t *dst_packed, float *out_scale) {
    if (!src || !dst_packed || !out_scale || dim == 0u) return;
    float max_abs = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float a = fabsf(src[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        *out_scale = 0.0f;
        memset(dst_packed, 0, (dim + 1u) / 2u);
        return;
    }
    float scale = max_abs / 7.0f;
    float inv_scale = 1.0f / scale;
    *out_scale = scale;
    size_t nbytes = (dim + 1u) / 2u;
    for (size_t b = 0; b < nbytes; ++b) {
        size_t i0 = b * 2u;
        size_t i1 = i0 + 1u;
        int q0 = (int)lrintf(src[i0] * inv_scale);
        int q1 = (i1 < dim) ? (int)lrintf(src[i1] * inv_scale) : 0;
        dst_packed[b] = (uint8_t)(phase_mla_pack_i4(q0) | (uint8_t)(phase_mla_pack_i4(q1) << 4));
    }
}

void phase_mla_dequantize_entry_i4(const uint8_t *src_packed, float scale, size_t dim, float *dst) {
    if (!src_packed || !dst || dim == 0u) return;
    for (size_t i = 0; i < dim; ++i) {
        uint8_t byte = src_packed[i >> 1];
        uint8_t nib = (i & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
        dst[i] = (float)phase_mla_unpack_i4(nib) * scale;
    }
}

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
) {
    if (!cfg || !kv_packed || !kv_scale || seq_len == 0u || !q_nope || !q_rope || !w_uk || !w_uv || !out) {
        return -1;
    }
    size_t H = cfg->num_heads, D = cfg->head_dim, L = cfg->d_latent, R = cfg->d_rope;
    size_t dim = L + R;
    size_t packed_stride = (dim + 1u) / 2u;
    size_t need = 3u * L + 2u * R;
    int own_scratch = 0;
    float *buf = scratch;
    if (!buf || scratch_len < need) {
        buf = (float *)malloc(need * sizeof(float));
        if (!buf) return -1;
        own_scratch = 1;
    }
    float *q_abs = buf;
    float *o_lat = q_abs + L;
    float *q_rope_sc = o_lat + L;
    float *kv_tmp = q_rope_sc + R; /* dim = L + R */
    float inv_sqrt = 1.0f / sqrtf((float)(D + R));

    for (size_t h = 0; h < H; h++) {
        const float *qh_nope = q_nope + h * D;
        const float *qh_rope = q_rope + h * R;
        const float *wk_h = w_uk + h * D * L;
        const float *wv_h = w_uv + h * D * L;

        memset(q_abs, 0, L * sizeof(float));
        for (size_t d = 0; d < D; d++) {
            phase_axpy_f32(q_abs, wk_h + d * L, qh_nope[d] * inv_sqrt, L);
        }
        for (size_t r = 0; r < R; r++) {
            q_rope_sc[r] = qh_rope[r] * inv_sqrt;
        }

        /* 1-pass online softmax FlashDecoding (branch-skip alpha + fused nibble dot/scale) */
        static const float k_i4_lo[16] = {
            0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
           -8.f,-7.f,-6.f,-5.f,-4.f,-3.f,-2.f,-1.f
        };
        float m_prev = -1e30f;
        float denom = 0.0f;
        memset(o_lat, 0, L * sizeof(float));
        for (uint32_t t = 0; t < seq_len; t++) {
            const uint8_t *pk = kv_packed + (size_t)t * packed_stride;
            float sc = kv_scale[t];
            float dot_l = 0.0f;
            size_t i = 0u;
            for (; i + 1u < L; i += 2u) {
                uint8_t b = pk[i >> 1];
                float v0 = k_i4_lo[b & 0x0Fu];
                float v1 = k_i4_lo[b >> 4];
                kv_tmp[i] = v0;
                kv_tmp[i + 1u] = v1;
                dot_l += q_abs[i] * v0 + q_abs[i + 1u] * v1;
            }
            if (i < L) {
                uint8_t b = pk[i >> 1];
                float v0 = ((i & 1u) == 0u) ? k_i4_lo[b & 0x0Fu] : k_i4_lo[b >> 4];
                kv_tmp[i] = v0;
                dot_l += q_abs[i] * v0;
            }
            float dot_r = 0.0f;
            for (size_t r = 0u; r < R; r++) {
                size_t idx = L + r;
                uint8_t b = pk[idx >> 1];
                float vr = ((idx & 1u) == 0u) ? k_i4_lo[b & 0x0Fu] : k_i4_lo[b >> 4];
                dot_r += q_rope_sc[r] * vr;
            }
            float score = (dot_l + dot_r) * sc;
            float p;
            if (score > m_prev) {
                float alpha = (t == 0u) ? 0.0f : expf(m_prev - score);
                m_prev = score;
                denom = denom * alpha + 1.0f;
                p = sc;
                if (t == 0u) {
                    for (size_t l = 0; l < L; l++) o_lat[l] = p * kv_tmp[l];
                } else {
                    for (size_t l = 0; l < L; l++) o_lat[l] = o_lat[l] * alpha + p * kv_tmp[l];
                }
            } else {
                p = expf(score - m_prev);
                denom += p;
                float ps = p * sc;
                for (size_t l = 0; l < L; l++) o_lat[l] += ps * kv_tmp[l];
            }
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (size_t l = 0; l < L; l++) o_lat[l] *= inv_denom;

        float *out_h = out + h * D;
        for (size_t d = 0; d < D; d++) {
            out_h[d] = phase_dot_f32(o_lat, wv_h + d * L, L);
        }
    }
    if (own_scratch) free(buf);
    return 0;
}
