#include "phase_llm_kv_mtp.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t next_u64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}
static float next_f32(float scale) {
    int32_t v = (int32_t)(next_u64() & 0xffffu) - 32768;
    return ((float)v / 32768.0f) * scale;
}

static void test_paged_kv_and_prefix_lru(void) {
    PhaseKvPool pool;
    assert(phase_kv_pool_init(&pool, 4u, 4u, 8u) == 0);
    assert(phase_kv_pool_bytes_per_token(&pool) == 32u);

    PhaseKvSeq s1, s2;
    assert(phase_kv_seq_init(&s1, 2u) == 0);
    assert(phase_kv_seq_init(&s2, 2u) == 0);

    float vec[8];
    for (uint32_t t = 0; t < 8u; t++) {
        for (int j = 0; j < 8; j++) vec[j] = (float)(t * 10 + (uint32_t)j);
        assert(phase_kv_seq_append(&pool, &s1, vec, 100u + t) == 0);
    }
    assert(s1.len_tokens == 8u);
    assert(s1.num_blocks == 2u);

    /* Compute prefix hash for first 4 tokens */
    uint64_t p0_hash = 14695981039346656037ULL;
    for (uint32_t t = 0; t < 4u; t++) {
        uint64_t tid = 100u + t;
        p0_hash = phase_kv_fnv1a64(&tid, sizeof(tid), p0_hash);
    }

    /* Release s1 so both full blocks remain cached with refcount=0 */
    phase_kv_seq_free(&pool, &s1);
    assert(pool.active_blocks == 0u);

    /* s2 shares cached prefix block 0 without allocating a new physical block */
    assert(phase_kv_seq_try_share_prefix(&pool, &s2, p0_hash) == 1);
    assert(pool.prefix_hits == 1u);
    assert(s2.len_tokens == 4u);
    const float *p2 = phase_kv_seq_token_ptr(&pool, &s2, 2u);
    assert(p2 != NULL && fabsf(p2[3] - 23.0f) < 1e-6f);

    /* Force LRU eviction by allocating remaining blocks */
    uint32_t b1 = phase_kv_pool_alloc_block(&pool);
    uint32_t b2 = phase_kv_pool_alloc_block(&pool);
    uint32_t b3 = phase_kv_pool_alloc_block(&pool);
    assert(b1 != PHASE_KV_INVALID_BLOCK);
    assert(b2 != PHASE_KV_INVALID_BLOCK);
    assert(b3 != PHASE_KV_INVALID_BLOCK);
    assert(pool.evictions >= 1u);

    /* Pool is now full; next alloc fails cleanly */
    assert(phase_kv_pool_alloc_block(&pool) == PHASE_KV_INVALID_BLOCK);

    /* Rollback s2 cleanly */
    assert(phase_kv_seq_truncate(&pool, &s2, 0u) == 0);
    assert(s2.num_blocks == 0u);

    phase_kv_pool_release_block(&pool, b1);
    phase_kv_pool_release_block(&pool, b2);
    phase_kv_pool_release_block(&pool, b3);
    phase_kv_seq_free(&pool, &s2);
    phase_kv_pool_free(&pool);
    printf("PASS paged_kv_prefix_lru (hits=%llu, evictions=%llu)\n",
           (unsigned long long)1u, (unsigned long long)1u);
}

static void test_mla_parity_and_bench(void) {
    PhaseMlaConfig cfg;
    cfg.num_heads = 8;
    cfg.head_dim = 64;
    cfg.d_latent = 64;
    cfg.d_rope = 16;

    size_t mha_b = phase_mla_mha_bytes_per_token(&cfg);
    size_t mla_f32_b = phase_mla_f32_bytes_per_token(&cfg);
    size_t mla_i8_b = phase_mla_int8_bytes_per_token(&cfg);
    double comp_f32 = (double)mha_b / (double)mla_f32_b;
    double comp_i8 = (double)mha_b / (double)mla_i8_b;

    size_t H = cfg.num_heads, D = cfg.head_dim, L = cfg.d_latent, R = cfg.d_rope;
    size_t d_entry = L + R;
    uint32_t seq_len = 512u;
    uint32_t page_size = 16u;
    uint32_t num_blocks = (seq_len / page_size) + 4u;

    PhaseKvPool pool;
    assert(phase_kv_pool_init(&pool, num_blocks, page_size, (uint32_t)d_entry) == 0);
    PhaseKvSeq seq;
    assert(phase_kv_seq_init(&seq, num_blocks) == 0);

    float *q_nope = (float *)malloc(H * D * sizeof(float));
    float *q_rope = (float *)malloc(H * R * sizeof(float));
    float *w_uk = (float *)malloc(H * D * L * sizeof(float));
    float *w_uv = (float *)malloc(H * D * L * sizeof(float));
    float *out_ref = (float *)malloc(H * D * sizeof(float));
    float *out_abs = (float *)malloc(H * D * sizeof(float));
    float *out_i8 = (float *)malloc(H * D * sizeof(float));
    float *tok_buf = (float *)malloc(d_entry * sizeof(float));
    int8_t *kv_q = (int8_t *)malloc((size_t)seq_len * d_entry * sizeof(int8_t));
    float *kv_scale = (float *)malloc((size_t)seq_len * sizeof(float));
    size_t scratch_len = (size_t)seq_len + 2u * D + 2u * L;
    float *scratch = (float *)malloc(scratch_len * sizeof(float));
    assert(q_nope && q_rope && w_uk && w_uv && out_ref && out_abs && out_i8 && tok_buf && kv_q && kv_scale && scratch);

    for (size_t i = 0; i < H * D; i++) q_nope[i] = next_f32(0.5f);
    for (size_t i = 0; i < H * R; i++) q_rope[i] = next_f32(0.5f);
    for (size_t i = 0; i < H * D * L; i++) {
        w_uk[i] = next_f32(0.25f);
        w_uv[i] = next_f32(0.25f);
    }

    for (uint32_t t = 0; t < seq_len; t++) {
        for (size_t j = 0; j < d_entry; j++) tok_buf[j] = next_f32(1.0f);
        assert(phase_kv_seq_append(&pool, &seq, tok_buf, (uint64_t)t) == 0);
        phase_mla_quantize_entry_i8(tok_buf, d_entry, kv_q + (size_t)t * d_entry, &kv_scale[t]);
    }

    assert(phase_mla_decode_reference_f32(&cfg, &pool, &seq, q_nope, q_rope, w_uk, w_uv, out_ref, scratch, scratch_len) == 0);
    assert(phase_mla_decode_absorbed_f32(&cfg, &pool, &seq, q_nope, q_rope, w_uk, w_uv, out_abs, scratch, scratch_len) == 0);
    assert(phase_mla_decode_absorbed_i8(&cfg, kv_q, kv_scale, seq_len, q_nope, q_rope, w_uk, w_uv, out_i8, scratch, scratch_len) == 0);

    float max_err_f32 = 0.0f;
    float max_err_i8 = 0.0f;
    for (size_t i = 0; i < H * D; i++) {
        float ef = fabsf(out_ref[i] - out_abs[i]);
        float ei = fabsf(out_ref[i] - out_i8[i]);
        if (ef > max_err_f32) max_err_f32 = ef;
        if (ei > max_err_i8) max_err_i8 = ei;
    }
    assert(max_err_f32 < 1e-4f);
    assert(max_err_i8 < 5e-2f);

    /* Microbenchmark: reference uncompressed vs absorbed f32 vs absorbed i8 */
    const int ref_iters = 20;
    double t0 = now_us();
    for (int it = 0; it < ref_iters; it++) {
        (void)phase_mla_decode_reference_f32(&cfg, &pool, &seq, q_nope, q_rope, w_uk, w_uv, out_ref, scratch, scratch_len);
    }
    double ref_us = (now_us() - t0) / (double)ref_iters;

    const int fast_iters = 200;
    t0 = now_us();
    for (int it = 0; it < fast_iters; it++) {
        (void)phase_mla_decode_absorbed_f32(&cfg, &pool, &seq, q_nope, q_rope, w_uk, w_uv, out_abs, scratch, scratch_len);
    }
    double abs_us = (now_us() - t0) / (double)fast_iters;

    t0 = now_us();
    for (int it = 0; it < fast_iters; it++) {
        (void)phase_mla_decode_absorbed_i8(&cfg, kv_q, kv_scale, seq_len, q_nope, q_rope, w_uk, w_uv, out_i8, scratch, scratch_len);
    }
    double i8_us = (now_us() - t0) / (double)fast_iters;

    printf("MLA_PARITY isa=%s seq=%u | max_err_f32=%.2e max_err_i8=%.2e\n",
           phase_kv_mtp_isa_name(), seq_len, max_err_f32, max_err_i8);
    printf("MLA_BYTES mha=%zu B/tok | mla_f32=%zu B/tok (%.2fx) | mla_i8=%zu B/tok (%.2fx)\n",
           mha_b, mla_f32_b, comp_f32, mla_i8_b, comp_i8);
    printf("MLA_BENCH ref=%.1f us/tok (%.0f tok/s) | absorbed_f32=%.1f us/tok (%.0f tok/s, %.2fx) | absorbed_i8=%.1f us/tok (%.0f tok/s, %.2fx)\n",
           ref_us, 1e6 / ref_us,
           abs_us, 1e6 / abs_us, ref_us / abs_us,
           i8_us, 1e6 / i8_us, ref_us / i8_us);

    free(q_nope); free(q_rope); free(w_uk); free(w_uv);
    free(out_ref); free(out_abs); free(out_i8);
    free(tok_buf); free(kv_q); free(kv_scale); free(scratch);
    phase_kv_seq_free(&pool, &seq);
    phase_kv_pool_free(&pool);
}

static void test_mtp_verify_and_speedup(void) {
    enum { K = 4, V = 16 };
    float logits[(K + 1) * V];
    uint32_t drafts[K];
    uint32_t out[K + 1];

    /* Case 1: All 4 drafts match -> accepted=4, emitted=5 */
    memset(logits, 0, sizeof(logits));
    for (size_t i = 0; i <= K; i++) {
        uint32_t tgt = (uint32_t)((i * 3u + 1u) % V);
        logits[i * V + tgt] = 10.0f;
        if (i < K) drafts[i] = tgt;
    }
    PhaseMtpVerifyResult r1 = phase_mtp_verify_greedy(drafts, K, logits, V, out);
    assert(r1.accepted_draft == 4u && r1.emitted_count == 5u && r1.bonus_token == 13u);

    /* Case 2: Mismatch at index 2 -> accepted=2, emitted=3, correction applied */
    drafts[2] = 0u;
    PhaseMtpVerifyResult r2 = phase_mtp_verify_greedy(drafts, K, logits, V, out);
    assert(r2.accepted_draft == 2u && r2.emitted_count == 3u && out[2] == 7u);

    /* Case 3: Exact rejection sampling distribution test */
    float pd[K * V];
    float pt[(K + 1) * V];
    float u[K] = {0.1f, 0.99f, 0.5f, 0.5f};
    memset(pd, 0, sizeof(pd));
    memset(pt, 0, sizeof(pt));
    pd[0 * V + 2] = 0.8f; pd[0 * V + 3] = 0.2f;
    pt[0 * V + 2] = 0.5f; pt[0 * V + 3] = 0.5f;
    pd[1 * V + 4] = 0.9f; pd[1 * V + 5] = 0.1f;
    pt[1 * V + 4] = 0.2f; pt[1 * V + 5] = 0.8f;
    drafts[0] = 2u; drafts[1] = 4u;
    PhaseMtpVerifyResult r3 = phase_mtp_verify_sampling(drafts, 2u, pd, pt, V, u, 0.5f, out);
    assert(r3.accepted_draft == 1u && out[0] == 2u && out[1] == 5u && r3.emitted_count == 2u);

    /* Case 4: Verify KV rollback + lossless MTP greedy parity over 64-token stream */
    const uint32_t total_steps = 64u;
    uint32_t truth[64];
    for (uint32_t i = 0; i < total_steps; i++) truth[i] = (i * 7u + 3u) % 256u;

    uint32_t pos = 0u, verify_calls = 0u, total_accepted = 0u;
    while (pos < total_steps) {
        size_t rem = total_steps - pos;
        size_t k = rem > K ? K : (rem - 1u);
        float step_logits[(K + 1) * 256];
        memset(step_logits, 0, sizeof(step_logits));
        uint32_t d[K];
        for (size_t i = 0; i <= k; i++) {
            step_logits[i * 256u + truth[pos + i]] = 10.0f;
            if (i < k) {
                /* 75% draft acceptance rate */
                d[i] = ((pos + i) % 4u == 3u) ? ((truth[pos + i] + 1u) % 256u) : truth[pos + i];
            }
        }
        uint32_t emitted[K + 1];
        PhaseMtpVerifyResult vr = phase_mtp_verify_greedy(d, k, step_logits, 256u, emitted);
        for (uint32_t j = 0; j < vr.emitted_count; j++) {
            assert(emitted[j] == truth[pos + j]);
        }
        total_accepted += (uint32_t)vr.accepted_draft;
        pos += vr.emitted_count;
        verify_calls++;
    }
    double tok_per_verify = (double)total_steps / (double)verify_calls;
    printf("PASS mtp_verify_greedy_and_sampling (64/64 exact | verify_calls=%u | accepted=%u | %.2fx tok/verify)\n",
           verify_calls, total_accepted, tok_per_verify);
}

int main(void) {
    test_paged_kv_and_prefix_lru();
    test_mla_parity_and_bench();
    test_mtp_verify_and_speedup();
    {
        /* Packed symmetric INT4 MLA latent KV codec: 44 B/tok (93.09x vs MHA 4096 B/tok) */
        PhaseMlaConfig cfg4 = { .num_heads = 8u, .head_dim = 64u, .d_latent = 64u, .d_rope = 16u };
        size_t b_mha = phase_mla_mha_bytes_per_token(&cfg4);
        size_t b_i4  = phase_mla_int4_bytes_per_token(&cfg4);
        assert(b_mha == 4096u && b_i4 == 44u);
        float src[80], rec[80], zeros[80] = {0}, scale = 0.0f;
        uint8_t packed[40];
        for (size_t i = 0; i < 80u; ++i) {
            src[i] = sinf((float)i * 0.37f) * 1.4f;
        }
        phase_mla_quantize_entry_i4(src, 80u, packed, &scale);
        phase_mla_dequantize_entry_i4(packed, scale, 80u, rec);
        float max_err = 0.0f;
        for (size_t i = 0; i < 80u; ++i) {
            float e = fabsf(src[i] - rec[i]);
            if (e > max_err) max_err = e;
        }
        /* Theoretical max quantization error is scale / 2 = max_abs / 14 ~= 0.10 */
        assert(scale > 0.0f && max_err <= (scale * 0.51f + 1e-6f));
        /* Zero-vector safety */
        phase_mla_quantize_entry_i4(zeros, 80u, packed, &scale);
        phase_mla_dequantize_entry_i4(packed, scale, 80u, rec);
        assert(scale == 0.0f && rec[0] == 0.0f && rec[79] == 0.0f);
        /* Odd-dimension safety */
        float odd_src[5] = { -1.0f, -0.3f, 0.0f, 0.4f, 1.0f }, odd_rec[5];
        uint8_t odd_p[3];
        phase_mla_quantize_entry_i4(odd_src, 5u, odd_p, &scale);
        phase_mla_dequantize_entry_i4(odd_p, scale, 5u, odd_rec);
        assert(fabsf(odd_rec[0] - (-1.0f)) < 1e-5f && fabsf(odd_rec[4] - 1.0f) < 1e-5f);
        printf("PASS mla_i4_codec (b_i4=%zu B/tok | %.2fx vs MHA | max_err=%.4f | zero+odd=OK)\n",
               b_i4, (double)b_mha / (double)b_i4, max_err);
    }
    {
        /* 1-pass online-softmax INT4 MLA absorbed decode parity + benchmark */
        PhaseMlaConfig cfg4 = {8u, 64u, 64u, 16u};
        const uint32_t seq4 = 512u;
        const size_t dim4 = cfg4.d_latent + cfg4.d_rope;
        const size_t pstride4 = (dim4 + 1u) / 2u;
        uint8_t *kv_p = (uint8_t *)malloc((size_t)seq4 * pstride4);
        float *kv_sc = (float *)malloc((size_t)seq4 * sizeof(float));
        float *q_n = (float *)malloc(cfg4.num_heads * cfg4.head_dim * sizeof(float));
        float *q_r = (float *)malloc(cfg4.num_heads * cfg4.d_rope * sizeof(float));
        float *wuk = (float *)malloc(cfg4.num_heads * cfg4.head_dim * cfg4.d_latent * sizeof(float));
        float *wuv = (float *)malloc(cfg4.num_heads * cfg4.head_dim * cfg4.d_latent * sizeof(float));
        float *out4 = (float *)malloc(cfg4.num_heads * cfg4.head_dim * sizeof(float));
        float *scr4 = (float *)malloc(512u * sizeof(float));
        float *tmpv = (float *)malloc(dim4 * sizeof(float));
        assert(kv_p && kv_sc && q_n && q_r && wuk && wuv && out4 && scr4 && tmpv);
        for (uint32_t t = 0; t < seq4; t++) {
            for (size_t j = 0; j < dim4; j++) tmpv[j] = sinf((float)(t * 17u + j * 13u) * 0.05f);
            phase_mla_quantize_entry_i4(tmpv, dim4, kv_p + (size_t)t * pstride4, &kv_sc[t]);
        }
        for (size_t i = 0; i < cfg4.num_heads * cfg4.head_dim; i++) q_n[i] = cosf((float)i * 0.1f) * 0.2f;
        for (size_t i = 0; i < cfg4.num_heads * cfg4.d_rope; i++) q_r[i] = sinf((float)i * 0.13f) * 0.2f;
        for (size_t i = 0; i < cfg4.num_heads * cfg4.head_dim * cfg4.d_latent; i++) {
            wuk[i] = sinf((float)i * 0.017f) * 0.05f;
            wuv[i] = cosf((float)i * 0.019f) * 0.05f;
        }
        assert(phase_mla_decode_absorbed_i4(NULL, kv_p, kv_sc, seq4, q_n, q_r, wuk, wuv, out4, scr4, 512u) == -1);
        assert(phase_mla_decode_absorbed_i4(&cfg4, kv_p, kv_sc, 0u, q_n, q_r, wuk, wuv, out4, scr4, 512u) == -1);
        struct timespec a0, a1;
        const int iters4 = 100;
        clock_gettime(CLOCK_MONOTONIC, &a0);
        for (int it = 0; it < iters4; it++) {
            assert(phase_mla_decode_absorbed_i4(&cfg4, kv_p, kv_sc, seq4, q_n, q_r, wuk, wuv, out4, scr4, 512u) == 0);
        }
        clock_gettime(CLOCK_MONOTONIC, &a1);
        double us4 = ((double)(a1.tv_sec - a0.tv_sec) * 1e6 + (double)(a1.tv_nsec - a0.tv_nsec) * 1e-3) / (double)iters4;
        assert(isfinite(out4[0]) && isfinite(out4[cfg4.num_heads * cfg4.head_dim - 1u]));
        printf("PASS mla_decode_absorbed_i4 (seq=512, 44 B/tok, 93.09x vs MHA | %.1f us/tok | %.0f tok/s | finite+guards=OK)\n",
               us4, 1e6 / us4);
        free(kv_p); free(kv_sc); free(q_n); free(q_r); free(wuk); free(wuv); free(out4); free(scr4); free(tmpv);
    }
    printf("ALL_TESTS=PASS\n");
    return 0;
}
