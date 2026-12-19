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
    return 0;
}
