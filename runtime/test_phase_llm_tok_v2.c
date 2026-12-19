#define _POSIX_C_SOURCE 200809L
#include "phase_llm_tok_v2.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint8_t *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return NULL; }
    *out_len = got;
    return buf;
}

static uint64_t xorshift_state = 0x517cc1b727220a95ULL;
static uint64_t next_u64(void) {
    uint64_t x = xorshift_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    xorshift_state = x;
    return x * 2685821657736338717ULL;
}

static void eval_corpus(const char *label, const PhaseTokV2 *tok, const uint8_t *data, size_t len) {
    uint16_t *ids = (uint16_t *)malloc(len * sizeof(uint16_t));
    uint8_t *dec = (uint8_t *)malloc(len + 128u);
    assert(ids && dec);

    double t0 = now_ms();
    int n_tok = phase_tok_v2_encode(tok, data, len, ids, len);
    double enc_ms = now_ms() - t0;
    assert(n_tok > 0);

    t0 = now_ms();
    int n_dec = phase_tok_v2_decode(tok, ids, (size_t)n_tok, dec, len + 128u);
    double dec_ms = now_ms() - t0;
    assert(n_dec == (int)len);
    assert(memcmp(data, dec, len) == 0);

    double bpt = (double)len / (double)n_tok;
    double enc_mbps = ((double)len / 1048576.0) / (enc_ms > 1e-6 ? enc_ms / 1000.0 : 1e-6);
    double dec_mbps = ((double)len / 1048576.0) / (dec_ms > 1e-6 ? dec_ms / 1000.0 : 1e-6);
    printf("EVAL %-14s V=%4u | raw=%5zu B | tok=%5d | B/tok=%.3f | enc=%.2f ms (%.1f MiB/s) | dec=%.3f ms (%.1f MiB/s) | RT=PASS\n",
           label, tok->vocab_size, len, n_tok, bpt, enc_ms, enc_mbps, dec_ms, dec_mbps);

    free(ids);
    free(dec);
}

static void test_multimodal_framing(const PhaseTokV2 *tok) {
    const char *mm =
        "<|bos|><|phase|>fn add(a: Int, b: Int) -> Int requires a >= 0 { return a + b; }"
        "<|proof|>PASS<|qasm|>OPENQASM 3; qubit q; h q; measure q;"
        "<|img|>\x01\x02\x03<|/img|><|audio|>\xfe\xff<|/audio|><|eos|>";
    size_t mlen = strlen(mm);
    uint16_t ids[256];
    uint8_t dec[512];
    int nt = phase_tok_v2_encode(tok, (const uint8_t *)mm, mlen, ids, 256);
    assert(nt > 0);
    assert(ids[0] == PHASE_TOK_BOS);
    assert(ids[1] == PHASE_TOK_PHASE);
    assert(ids[nt - 1] == PHASE_TOK_EOS);
    int nd = phase_tok_v2_decode(tok, ids, (size_t)nt, dec, sizeof(dec));
    assert(nd == (int)mlen && memcmp(mm, dec, mlen) == 0);
    printf("PASS multimodal_framing (raw=%zu B -> tok=%d, B/tok=%.3f, special_bounds=EXACT)\n",
           mlen, nt, (double)mlen / (double)nt);
}

static void test_fuzz_roundtrip(const PhaseTokV2 *tok) {
    uint8_t in[128], out[256];
    uint16_t ids[128];
    for (int i = 0; i < 10000; i++) {
        size_t len = (size_t)(next_u64() % 128u);
        for (size_t j = 0; j < len; j++) {
            in[j] = (uint8_t)(next_u64() & 0xffu);
        }
        int nt = phase_tok_v2_encode(tok, in, len, ids, 128);
        assert(nt == 0 || nt > 0);
        int nd = phase_tok_v2_decode(tok, ids, (size_t)nt, out, sizeof(out));
        assert(nd == (int)len);
        if (len > 0) assert(memcmp(in, out, len) == 0);
    }
    printf("PASS fuzz_roundtrip (10000/10000 binary buffers, 0 crashes, 100%% lossless)\n");
}

int main(void) {
    const char *train_files[] = {
        "/Users/anastasia/phase-lang/runtime/phase_llm_kv_mtp.c",
        "/Users/anastasia/phase-lang/runtime/phase_net_io.c",
        "/Users/anastasia/phase-lang/runtime/phase_dbg_prof_lsp.c"
    };
    size_t train_cap = 0, train_len = 0;
    uint8_t *train_buf = NULL;
    for (size_t i = 0; i < 3; i++) {
        size_t fl = 0;
        uint8_t *fb = read_file_all(train_files[i], &fl);
        assert(fb != NULL);
        train_cap += fl;
        uint8_t *nb = (uint8_t *)realloc(train_buf, train_cap);
        assert(nb != NULL);
        train_buf = nb;
        memcpy(train_buf + train_len, fb, fl);
        train_len += fl;
        free(fb);
    }

    size_t eval_len = 0;
    uint8_t *eval_buf = read_file_all("/Users/anastasia/phase-lang/runtime/phase_llm_safety.c", &eval_len);
    assert(eval_buf != NULL);

    PhaseTokV2 *tok = (PhaseTokV2 *)malloc(sizeof(PhaseTokV2));
    assert(tok != NULL);

    /* Baseline 1: AST/proof atomic base vocab (V=328, 0 BPE merges) */
    phase_tok_v2_init(tok);
    eval_corpus("heldout_base", tok, eval_buf, eval_len);
    test_multimodal_framing(tok);

    /* V=1024 trained BPE */
    double t0 = now_ms();
    int m1 = phase_tok_v2_train_bpe(tok, train_buf, train_len, 1024u);
    double tr1_ms = now_ms() - t0;
    assert(m1 > 0);
    printf("TRAIN V=1024 merges=%d train_bytes=%zu time=%.1f ms crc64=%016llx\n",
           m1, train_len, tr1_ms, (unsigned long long)phase_tok_v2_vocab_checksum(tok));
    eval_corpus("heldout_1024", tok, eval_buf, eval_len);

    /* V=2048 trained BPE (incremental from V=1024) */
    t0 = now_ms();
    int m2 = phase_tok_v2_train_bpe(tok, train_buf, train_len, 2048u);
    double tr2_ms = now_ms() - t0;
    assert(m2 > 0);
    printf("TRAIN V=2048 total_merges=%u (+%d) time=%.1f ms crc64=%016llx\n",
           tok->num_merges, m2, tr2_ms, (unsigned long long)phase_tok_v2_vocab_checksum(tok));
    eval_corpus("heldout_2048", tok, eval_buf, eval_len);

    test_multimodal_framing(tok);
    test_fuzz_roundtrip(tok);

    free(tok);
    free(train_buf);
    free(eval_buf);
    printf("ALL_TESTS=PASS\n");
    return 0;
}
