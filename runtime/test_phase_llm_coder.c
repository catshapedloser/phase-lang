#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_llm_coder.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void test_symbol_index_real_file(void) {
    FILE *fp = fopen("bootstrap/phasec_self.ph", "rb");
    assert(fp != NULL);
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    assert(fsz > 0);
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)fsz + 1u);
    assert(buf != NULL);
    size_t nread = fread(buf, 1u, (size_t)fsz, fp);
    fclose(fp);
    buf[nread] = '\0';

    phase_coder_index_t idx;
    uint64_t t0 = now_ns();
    size_t count = 0u;
    for (int r = 0; r < 200; ++r) {
        count = phase_coder_index_buf(&idx, buf, nread);
    }
    uint64_t dt = now_ns() - t0;
    double mb_s = ((double)nread * 200.0 / (1024.0 * 1024.0)) / ((double)dt / 1e9);

    const phase_sym_entry_t *pe = phase_coder_find_sym(&idx, "parse_expr");
    assert(pe != NULL && pe->kind == PHASE_SYM_FN && pe->line > 100u);
    assert(phase_coder_find_sym(&idx, "nonexistent_symbol") == NULL);
    printf("[PASS] sym_index (bootstrap/phasec_self.ph, %zu B): %zu syms, parse_expr@L%u, %.1f MB/s\n",
           nread, count, pe->line, mb_s);
    free(buf);
}

static void test_patch_and_repair_loop(void) {
    const char *orig = "pub fn main() -> i64 { let x: i64 = 42 / 0; return x; }";
    char out[256];

    /* Unique patch succeeds */
    phase_patch_result_t r1 = phase_coder_apply_patch(
        orig, strlen(orig), "42 / 0", 6u, "if d != 0 { 42 / d } else { 0 }", 31u, out, sizeof(out)
    );
    assert(r1.status == PHASE_PATCH_OK);
    assert(r1.before_hash != r1.after_hash);

    /* Ambiguous patch rejected */
    const char *dup = "let a = 1; let b = 1;";
    phase_patch_result_t r2 = phase_coder_apply_patch(dup, strlen(dup), "1", 1u, "2", 1u, out, sizeof(out));
    assert(r2.status == PHASE_PATCH_AMBIGUOUS);

    /* Missing patch rejected */
    phase_patch_result_t r3 = phase_coder_apply_patch(orig, strlen(orig), "MISSING", 7u, "X", 1u, out, sizeof(out));
    assert(r3.status == PHASE_PATCH_NOT_FOUND);

    /* Overflow rejected */
    char tiny[8];
    phase_patch_result_t r4 = phase_coder_apply_patch(orig, strlen(orig), "42 / 0", 6u, "1234567890", 10u, tiny, sizeof(tiny));
    assert(r4.status == PHASE_PATCH_OVERFLOW);

    /* Repair state machine maps errors and aborts oscillation loops */
    phase_repair_state_t st;
    phase_repair_init(&st, 4u);
    assert(phase_repair_next(&st, 8, "div by zero at L1") == PHASE_REPAIR_GUARD_DIV);
    assert(phase_repair_next(&st, 4, "expected ';' at L2") == PHASE_REPAIR_INSERT_DELIM);
    assert(phase_repair_next(&st, 7, "arity mismatch foo") == PHASE_REPAIR_FIX_ARITY);
    assert(phase_repair_next(&st, 8, "div by zero at L1") == PHASE_REPAIR_ABORT_LOOP);
    assert(phase_repair_next(&st, 0, "") == PHASE_REPAIR_NONE);

    printf("[PASS] patch_verifier + repair_loop: unique=OK, ambiguous/missing/overflow=REJECTED, cycle_abort=OK\n");
}


static void test_multi_hunk_atomic_and_rollback(void) {
    const char *broken =
        "fn add(a: i64, b: i64) -> i64 {\n"
        "    return a + c\n"
        "}\n"
        "fn main() -> i64 {\n"
        "    return ad(2, 3)\n"
        "}\n";
    size_t blen = strlen(broken);
    char out[512], scratch[512];

    /* 1. Multi-hunk atomic success (2 hunks repaired together) */
    phase_patch_hunk_t ok_hunks[2] = {
        { "return a + c", 12, "return a + b", 12 },
        { "ad(2, 3)", 8, "add(2, 3)", 9 }
    };
    phase_multi_patch_result_t r_ok = phase_coder_apply_patches(
        broken, blen, ok_hunks, 2u, out, scratch, sizeof(out)
    );
    assert(r_ok.status == PHASE_PATCH_OK && r_ok.applied_count == 2u);
    assert(r_ok.before_hash != r_ok.after_hash);

    /* Write repaired file for live phasec check */
    FILE *fp = fopen("/tmp/phase_coder_e2e_repaired.ph", "wb");
    assert(fp != NULL);
    assert(fwrite(out, 1u, r_ok.out_len, fp) == r_ok.out_len);
    fclose(fp);

    /* 2. Atomic rollback when hunk #2 fails (NOT_FOUND) */
    phase_patch_hunk_t bad_hunks[2] = {
        { "return a + c", 12, "return a + b", 12 },
        { "NONEXISTENT_TOKEN", 17, "replacement", 11 }
    };
    phase_multi_patch_result_t r_bad = phase_coder_apply_patches(
        broken, blen, bad_hunks, 2u, out, scratch, sizeof(out)
    );
    assert(r_bad.status == PHASE_PATCH_NOT_FOUND && r_bad.failed_hunk_idx == 1u);
    assert(r_bad.applied_count == 0u && r_bad.after_hash == r_bad.before_hash);
    assert(r_bad.out_len == blen && memcmp(out, broken, blen) == 0);

    printf("[PASS] multi_hunk_atomic: 2-hunk_apply=OK, rollback_on_hunk1_fail=EXACT (0 partial edits)\n");
}

int main(void) {
    test_symbol_index_real_file();
    test_patch_and_repair_loop();
    test_multi_hunk_atomic_and_rollback();
    {
        const char *fake_src =
            "/* struct Phantom { x: i64 }\n"
            "   enum Ghost { A } */\n"
            "let s = \"fn fake_in_str() {}\";\n"
            "fn real_after_skips() {}\n";
        phase_coder_index_t idx2;
        size_t n2 = phase_coder_index_buf(&idx2, fake_src, strlen(fake_src));
        assert(n2 == 1u);
        assert(phase_coder_find_sym(&idx2, "Phantom") == NULL);
        assert(phase_coder_find_sym(&idx2, "Ghost") == NULL);
        assert(phase_coder_find_sym(&idx2, "fake_in_str") == NULL);
        const phase_sym_entry_t *rs = phase_coder_find_sym(&idx2, "real_after_skips");
        assert(rs != NULL && rs->line == 4u && rs->kind == PHASE_SYM_FN);
        printf("[PASS] sym_index_skip: block_comment+string phantoms ignored, real_after_skips@L4\n");
    }
    {
        /* Zero-copy balanced-brace symbol slice extractor (ignores comment/string braces) */
        const char *sample =
            "fn demo(x: i64) -> i64 {\n"
            "    // } phantom close in line comment\n"
            "    /* } phantom close in block comment */\n"
            "    let s = \"}}\"\n"
            "    if x > 0 { return x }\n"
            "    return 0\n"
            "}\n"
            "fn after_demo() -> i64 { return 7 }\n";
        phase_coder_index_t sidx;
        assert(phase_coder_index_buf(&sidx, sample, strlen(sample)) == 2u);
        phase_sym_slice_t sl;
        assert(phase_coder_extract_sym_slice(&sidx, sample, strlen(sample), "demo", &sl));
        assert(sl.start_line == 1u && sl.end_line == 7u);
        assert(sl.offset == 0u && sl.len > 0u);
        assert(sample[sl.offset + sl.len - 1u] == '}');
        /* Missing symbol guard */
        assert(!phase_coder_extract_sym_slice(&sidx, sample, strlen(sample), "missing_fn", &sl));
        /* Unclosed brace guard */
        const char *broken = "fn oops() { let x = 1\n";
        phase_coder_index_t bidx;
        assert(phase_coder_index_buf(&bidx, broken, strlen(broken)) == 1u);
        assert(!phase_coder_extract_sym_slice(&bidx, broken, strlen(broken), "oops", &sl));
        /* Context-token reduction on real bootstrap/phasec_self.ph */
        FILE *fp = fopen("bootstrap/phasec_self.ph", "rb");
        assert(fp != NULL);
        char fbuf[65536];
        size_t flen = fread(fbuf, 1u, sizeof(fbuf), fp);
        fclose(fp);
        phase_coder_index_t fidx;
        (void)phase_coder_index_buf(&fidx, fbuf, flen);
        assert(phase_coder_extract_sym_slice(&fidx, fbuf, flen, "parse_expr", &sl));
        assert(sl.len > 0u && sl.len < flen);
        double reduction = (1.0 - (double)sl.len / (double)flen) * 100.0;
        printf("[PASS] sym_slice_extract: parse_expr@L%u-L%u (%zu/%zu B, %.1f%% ctx saved, guards=OK)\n",
               sl.start_line, sl.end_line, sl.len, flen, reduction);
    }
    {
        /* Zero-alloc JSON proof receipt for atomic patch transactions */
        phase_multi_patch_result_t ok_res;
        ok_res.status = PHASE_PATCH_OK;
        ok_res.applied_count = 2u;
        ok_res.failed_hunk_idx = 0u;
        ok_res.out_len = 128u;
        ok_res.before_hash = 0x0123456789abcdefULL;
        ok_res.after_hash  = 0xfedcba9876543210ULL;
        char rbuf[256];
        int rn = phase_coder_format_patch_receipt_json(&ok_res, rbuf, sizeof(rbuf));
        assert(rn > 0 && (size_t)rn < sizeof(rbuf));
        assert(strstr(rbuf, "\"status\":0") != NULL);
        assert(strstr(rbuf, "\"applied_count\":2") != NULL);
        assert(strstr(rbuf, "\"changed\":true") != NULL);
        assert(strstr(rbuf, "\"before_hash\":\"0123456789abcdef\"") != NULL);
        /* Failed rollback receipt must report changed:false */
        phase_multi_patch_result_t fail_res = ok_res;
        fail_res.status = PHASE_PATCH_NOT_FOUND;
        fail_res.failed_hunk_idx = 1u;
        fail_res.after_hash = fail_res.before_hash;
        int fn = phase_coder_format_patch_receipt_json(&fail_res, rbuf, sizeof(rbuf));
        assert(fn > 0 && strstr(rbuf, "\"changed\":false") != NULL);
        /* Truncation & NULL guards */
        char tiny[16];
        assert(phase_coder_format_patch_receipt_json(&ok_res, tiny, sizeof(tiny)) == -1);
        assert(phase_coder_format_patch_receipt_json(NULL, rbuf, sizeof(rbuf)) == -1);
        printf("[PASS] patch_receipt_json: ok=%d B (changed=true), rollback=%d B (changed=false), guards=OK\n", rn, fn);
    }
    {
        /* Zero-alloc JSON symbol index serializer + guards */
        const char *sample = "struct Pair { a: i64 }\nenum Mode { Fast }\nfn run() -> i64 { return 0 }\n";
        phase_coder_index_t sidx;
        size_t scount = phase_coder_index_buf(&sidx, sample, strlen(sample));
        assert(scount == 3u);
        char jbuf[512];
        int jn = phase_coder_format_sym_index_json(&sidx, jbuf, sizeof(jbuf));
        assert(jn > 0 && (size_t)jn < sizeof(jbuf));
        assert(jbuf[0] == '[' && jbuf[jn - 1] == ']');
        assert(strstr(jbuf, "\"name\":\"Pair\",\"kind\":\"struct\",\"line\":1") != NULL);
        assert(strstr(jbuf, "\"name\":\"Mode\",\"kind\":\"enum\",\"line\":2") != NULL);
        assert(strstr(jbuf, "\"name\":\"run\",\"kind\":\"fn\",\"line\":3") != NULL);
        /* Empty index returns "[]" */
        phase_coder_index_t empty_idx;
        empty_idx.count = 0u;
        int en = phase_coder_format_sym_index_json(&empty_idx, jbuf, sizeof(jbuf));
        assert(en == 2 && strcmp(jbuf, "[]") == 0);
        /* NULL and truncation guards */
        char tiny[8];
        assert(phase_coder_format_sym_index_json(NULL, jbuf, sizeof(jbuf)) == -1);
        assert(phase_coder_format_sym_index_json(&sidx, tiny, sizeof(tiny)) == -1);
        printf("[PASS] sym_index_json: 3 syms=%d B, empty=\"[]\", guards=OK\n", jn);
    }
    {
        /* Zero-alloc AST symbol slice JSON receipt + escaping + guards */
        phase_sym_slice_t sl = { 1234u, 3561u, 394u, 503u };
        char jbuf[256];
        int n = phase_coder_format_sym_slice_json("parse_expr", &sl, 0x0123456789abcdefULL, jbuf, sizeof(jbuf));
        assert(n > 0);
        assert(strcmp(jbuf, "{\"name\":\"parse_expr\",\"start_line\":394,\"end_line\":503,\"offset\":1234,\"len\":3561,\"hash\":\"0123456789abcdef\"}") == 0);
        /* Escape quote + backslash safely */
        int ne = phase_coder_format_sym_slice_json("a\"b\\c", &sl, 0x42ULL, jbuf, sizeof(jbuf));
        assert(ne > 0 && strstr(jbuf, "a\\\"b\\\\c") != NULL);
        /* Truncation & NULL/order guards */
        assert(phase_coder_format_sym_slice_json("parse_expr", &sl, 0ULL, jbuf, 16u) == -1);
        assert(phase_coder_format_sym_slice_json(NULL, &sl, 0ULL, jbuf, sizeof(jbuf)) == -1);
        assert(phase_coder_format_sym_slice_json("parse_expr", NULL, 0ULL, jbuf, sizeof(jbuf)) == -1);
        assert(phase_coder_format_sym_slice_json("parse_expr", &sl, 0ULL, NULL, sizeof(jbuf)) == -1);
        phase_sym_slice_t bad = { 0u, 10u, 50u, 10u };
        assert(phase_coder_format_sym_slice_json("bad", &bad, 0ULL, jbuf, sizeof(jbuf)) == -1);
        printf("[PASS] sym_slice_json: ok=%d B (escaped=OK, trunc_guard=OK, null_order_guards=5/5)\n", n);
    }
    {
        /* Zero-alloc JSON repair-step telemetry receipt + guards */
        char jbuf[160];
        int n_ok = phase_coder_format_repair_step_json(1u, 5u, 0, 0x0123456789abcdefULL, jbuf, sizeof(jbuf));
        assert(n_ok > 0);
        assert(strcmp(jbuf, "{\"attempt\":1,\"max_attempts\":5,\"status\":\"ok\",\"diag_hash\":\"0123456789abcdef\"}") == 0);
        int n_cy = phase_coder_format_repair_step_json(3u, 5u, 2, 0xdeadbeefULL, jbuf, sizeof(jbuf));
        assert(n_cy > 0);
        assert(strstr(jbuf, "\"status\":\"cycle\"") != NULL);
        int n_rt = phase_coder_format_repair_step_json(2u, 5u, 1, 0ULL, jbuf, sizeof(jbuf));
        assert(n_rt > 0 && strstr(jbuf, "\"status\":\"retry\"") != NULL);
        int n_ex = phase_coder_format_repair_step_json(5u, 5u, 3, 1ULL, jbuf, sizeof(jbuf));
        assert(n_ex > 0 && strstr(jbuf, "\"status\":\"exhausted\"") != NULL);
        /* 5 guards: NULL, zero cap, zero max, attempt > max, truncation */
        assert(phase_coder_format_repair_step_json(1u, 5u, 0, 0ULL, NULL, sizeof(jbuf)) == -1);
        assert(phase_coder_format_repair_step_json(1u, 5u, 0, 0ULL, jbuf, 0u) == -1);
        assert(phase_coder_format_repair_step_json(0u, 0u, 0, 0ULL, jbuf, sizeof(jbuf)) == -1);
        assert(phase_coder_format_repair_step_json(6u, 5u, 0, 0ULL, jbuf, sizeof(jbuf)) == -1);
        assert(phase_coder_format_repair_step_json(1u, 5u, 0, 0ULL, jbuf, 16u) == -1);
        printf("[PASS] repair_step_json: ok=%d B, statuses=4/4, guards=5/5\n", n_ok);
    }
    {
        /* Minimal-patch bounds & rewrite-budget safety gate */
        assert(phase_coder_verify_patch_bounds(100u, 10u, 12u, 4u, 5u, 2u) == 0);
        assert(phase_coder_verify_patch_bounds(100u, 10u, 12u, 2u, 5u, 2u) == 0);
        assert(phase_coder_verify_patch_bounds(0u, 1u, 1u, 1u, 5u, 5u) == -1);
        assert(phase_coder_verify_patch_bounds(10u, 0u, 2u, 1u, 5u, 5u) == -1);
        assert(phase_coder_verify_patch_bounds(10u, 5u, 3u, 1u, 5u, 5u) == -1);
        assert(phase_coder_verify_patch_bounds(10u, 8u, 11u, 2u, 5u, 5u) == -2);
        assert(phase_coder_verify_patch_bounds(100u, 10u, 11u, 12u, 5u, 5u) == -3);
        assert(phase_coder_verify_patch_bounds(100u, 10u, 20u, 1u, 5u, 5u) == -4);
        printf("[PASS] coder_verify_patch_bounds: cases=8/8 codes={0,-1,-2,-3,-4}\n");
    }
    return 0;
}
