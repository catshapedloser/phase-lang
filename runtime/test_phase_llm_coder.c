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

int main(void) {
    test_symbol_index_real_file();
    test_patch_and_repair_loop();
    return 0;
}
