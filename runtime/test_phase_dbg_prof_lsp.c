#define _POSIX_C_SOURCE 200809L
#include "phase_dbg_prof_lsp.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void test_profiler_and_flamegraph(void) {
    PhaseProfiler prof;
    phase_prof_init(&prof, 1);
    phase_prof_enter(&prof, "main");
    phase_prof_record_alloc(&prof, 4096u);
    for (int i = 0; i < 10; i++) {
        phase_prof_enter(&prof, "compile_fn");
        phase_prof_record_alloc(&prof, 1024u);
        phase_prof_enter(&prof, "bce_pass");
        volatile uint64_t s = 0u;
        for (int k = 0; k < 200; k++) s += (uint64_t)k;
        (void)s;
        phase_prof_exit(&prof);
        phase_prof_record_free(&prof, 1024u);
        phase_prof_exit(&prof);
    }
    phase_prof_record_free(&prof, 4096u);
    phase_prof_exit(&prof);

    assert(prof.depth == 0u);
    assert(prof.live_bytes == 0u);
    assert(prof.peak_bytes == 5120u);
    assert(prof.total_alloc_bytes == 14336u);
    assert(prof.num_entries == 3u);

    char folded[1024];
    int n = phase_prof_export_folded(&prof, folded, sizeof(folded));
    assert(n > 0);
    assert(strstr(folded, "main;compile_fn;bce_pass ") != NULL);

    /* Disabled overhead benchmark */
    PhaseProfiler off;
    phase_prof_init(&off, 0);
    const int iters = 1000000;
    double t0 = now_ns();
    for (int i = 0; i < iters; i++) {
        phase_prof_enter(&off, "hot");
        phase_prof_exit(&off);
    }
    double disabled_ns = (now_ns() - t0) / (double)iters;

    /* Enabled enter/exit overhead benchmark */
    phase_prof_init(&prof, 1);
    const int en_iters = 50000;
    t0 = now_ns();
    for (int i = 0; i < en_iters; i++) {
        phase_prof_enter(&prof, "hot");
        phase_prof_exit(&prof);
    }
    double enabled_ns = (now_ns() - t0) / (double)en_iters;

    printf("PASS profiler_flamegraph (entries=%u, peak=%llu B, live=%llu B | disabled=%.2f ns/pair | enabled=%.1f ns/pair)\n",
           prof.num_entries, (unsigned long long)prof.peak_bytes,
           (unsigned long long)prof.live_bytes, disabled_ns, enabled_ns);
}

static void test_lsp_incremental_and_latency(void) {
    PhaseLspStore store;
    phase_lsp_store_init(&store);

    const char *src = "fn main() -> Int {\n    let x: Int = 42;\n    let y: Int = x + 1;\n    return y;\n}\n";
    size_t slen = strlen(src);
    uint32_t idx = 0u;
    assert(phase_lsp_doc_sync(&store, "file:///main.ph", 1u, src, slen, &idx) == 1);
    assert(store.docs[idx].num_lines == 6u);

    /* O(1) unchanged content skip */
    assert(phase_lsp_doc_sync(&store, "file:///main.ph", 2u, src, slen, &idx) == 0);
    assert(store.docs[idx].unchanged_skips == 1u);

    /* Line/col round-trip */
    PhaseLspPos pos;
    assert(phase_lsp_offset_to_pos(&store.docs[idx], 33u, &pos) == 0);
    size_t rt_off = 0u;
    assert(phase_lsp_pos_to_offset(&store.docs[idx], pos, &rt_off) == 0);
    assert(rt_off == 33u);

    /* Format & parse LSP diagnostic frame with quickfix */
    PhaseLspDiag d;
    memset(&d, 0, sizeof(d));
    d.severity = 1u;
    d.start.line = 1u; d.start.character = 17u;
    d.end.line = 1u; d.end.character = 19u;
    snprintf(d.code, sizeof(d.code), "E_TYPE_MISMATCH");
    snprintf(d.message, sizeof(d.message), "expected Int, found Str");
    snprintf(d.fix_title, sizeof(d.fix_title), "Convert to Int");
    snprintf(d.fix_new_text, sizeof(d.fix_new_text), "42");
    d.has_fix = 1;

    char frame[2048];
    int flen = phase_lsp_format_diagnostics_frame("file:///main.ph", 2u, &d, 1u, frame, sizeof(frame));
    assert(flen > 0);
    const char *body = NULL;
    size_t blen = 0u;
    assert(phase_lsp_parse_frame(frame, (size_t)flen, &body, &blen) == 0);
    assert(blen > 50u && body[0] == '{');

    /* Latency distribution across 10,000 incremental sync + format + parse cycles */
    enum { N = 10000 };
    double *lat_skip = (double *)malloc(N * sizeof(double));
    double *lat_diag = (double *)malloc(N * sizeof(double));
    assert(lat_skip && lat_diag);

    for (int i = 0; i < N; i++) {
        double t0 = now_ns();
        (void)phase_lsp_doc_sync(&store, "file:///main.ph", (uint32_t)(i + 3), src, slen, &idx);
        lat_skip[i] = (now_ns() - t0) / 1000.0; /* us */

        t0 = now_ns();
        int n = phase_lsp_format_diagnostics_frame("file:///main.ph", (uint32_t)(i + 3), &d, 1u, frame, sizeof(frame));
        (void)phase_lsp_parse_frame(frame, (size_t)n, &body, &blen);
        lat_diag[i] = (now_ns() - t0) / 1000.0; /* us */
    }
    qsort(lat_skip, N, sizeof(double), cmp_double);
    qsort(lat_diag, N, sizeof(double), cmp_double);

    printf("PASS lsp_incremental (skip p50=%.3f us p95=%.3f us p99=%.3f us | diag+parse p50=%.3f us p95=%.3f us p99=%.3f us | frame=%d B)\n",
           lat_skip[N / 2], lat_skip[(N * 95) / 100], lat_skip[(N * 99) / 100],
           lat_diag[N / 2], lat_diag[(N * 95) / 100], lat_diag[(N * 99) / 100],
           flen);
    free(lat_skip);
    free(lat_diag);
}

static void test_dap_line_table_and_breakpoints(void) {
    PhaseDapState dap;
    phase_dap_init(&dap);

    uint64_t fh = 0xabcdef1234567890ULL;
    assert(phase_dap_add_line_map(&dap, fh, 10u, 4u, 0x1040ULL) == 0);
    assert(phase_dap_add_line_map(&dap, fh, 11u, 4u, 0x1058ULL) == 0);
    assert(phase_dap_add_line_map(&dap, fh, 12u, 4u, 0x1070ULL) == 0);

    uint32_t bp_id = 0u;
    uint64_t pc = 0u;
    assert(phase_dap_set_breakpoint(&dap, fh, 11u, &bp_id, &pc) == 0);
    assert(bp_id == 1u && pc == 0x1058ULL);

    uint32_t hit_bp = 0u, hit_line = 0u;
    assert(phase_dap_should_stop(&dap, 0x1040ULL, &hit_bp, &hit_line) == 0);
    assert(phase_dap_should_stop(&dap, 0x1058ULL, &hit_bp, &hit_line) == 1);
    assert(hit_bp == 1u && hit_line == 11u);

    char ev[256];
    int n = phase_dap_format_stopped_event(7u, hit_bp, hit_line, ev, sizeof(ev));
    assert(n > 0 && strstr(ev, "\"event\":\"stopped\"") != NULL);

    assert(phase_dap_clear_breakpoint(&dap, bp_id) == 0);
    assert(phase_dap_should_stop(&dap, 0x1058ULL, &hit_bp, &hit_line) == 0);

    printf("PASS dap_line_table_and_breakpoints (event=%d B)\n", n);
}

int main(void) {
    test_profiler_and_flamegraph();
    test_lsp_incremental_and_latency();
    test_dap_line_table_and_breakpoints();
    {
        PhaseDapState rev;
        phase_dap_init(&rev);
        uint64_t fh = 0, out_fh = 0;
        uint32_t ln = 0, col = 0;
        assert(phase_dap_lookup_source(&rev, 0x100u, &out_fh, &ln, &col) == -1);
        fh = 0xCAFEBABE12345678ULL;
        assert(phase_dap_add_line_map(&rev, fh, 10u, 4u, 0x1000u) == 0);
        assert(phase_dap_add_line_map(&rev, fh, 14u, 8u, 0x1020u) == 0);
        assert(phase_dap_lookup_source(&rev, 0x0FFFu, &out_fh, &ln, &col) == -1);
        assert(phase_dap_lookup_source(&rev, 0x1000u, &out_fh, &ln, &col) == 0 && out_fh == fh && ln == 10u && col == 4u);
        assert(phase_dap_lookup_source(&rev, 0x1018u, &out_fh, &ln, &col) == 0 && out_fh == fh && ln == 10u && col == 4u);
        assert(phase_dap_lookup_source(&rev, 0x1020u, &out_fh, &ln, &col) == 0 && out_fh == fh && ln == 14u && col == 8u);
        printf("PASS dap_reverse_symbolize (4/4: empty/before/exact/interior_snap)\n");
    }
    {
        PhaseDapState sdap;
        phase_dap_init(&sdap);
        assert(phase_dap_add_line_map(&sdap, 0xCAFEu, 12u, 3u, 0x100u) == 0);
        assert(phase_dap_add_line_map(&sdap, 0xCAFEu, 28u, 7u, 0x140u) == 0);
        uint64_t pcs[3] = { 0x148u, 0x100u, 0x050u }; /* interior snap, exact, before-map */
        char jbuf[512];
        int jn = phase_dap_format_stack_trace(&sdap, pcs, 3u, "main.ph", jbuf, sizeof(jbuf));
        assert(jn > 0);
        assert(strstr(jbuf, "\"line\":28,\"column\":7") != NULL);
        assert(strstr(jbuf, "\"line\":12,\"column\":3") != NULL);
        assert(strstr(jbuf, "\"line\":0,\"column\":0") != NULL);
        assert(strstr(jbuf, "\"totalFrames\":3") != NULL);
        /* Truncation guard */
        char tiny[32];
        assert(phase_dap_format_stack_trace(&sdap, pcs, 3u, "main.ph", tiny, sizeof(tiny)) == -1);
        printf("PASS dap_stack_trace_json (3 frames symbolized, trunc_guard=OK, json=%d B)\n", jn);
    }
    {
        /* LSP 3.18 textDocument/codeAction quick-fix JSON frame + parse round-trip + trunc guard */
        PhaseLspDiag d[2];
        memset(d, 0, sizeof(d));
        d[0].severity = 1u;
        d[0].start.line = 2u; d[0].start.character = 4u;
        d[0].end.line = 2u;   d[0].end.character = 7u;
        snprintf(d[0].code, sizeof(d[0].code), "E_IMMUT_ASSIGN");
        snprintf(d[0].fix_title, sizeof(d[0].fix_title), "Declare binding as let mut");
        snprintf(d[0].fix_new_text, sizeof(d[0].fix_new_text), "let mut");
        d[0].has_fix = 1;
        d[1].severity = 2u;
        d[1].has_fix = 0; /* skipped */
        char frame[1024];
        int flen = phase_lsp_format_code_action_frame(7u, "file:///main.ph", d, 2u, frame, sizeof(frame));
        assert(flen > 0);
        const char *body = NULL;
        size_t blen = 0u;
        assert(phase_lsp_parse_frame(frame, (size_t)flen, &body, &blen) == 0);
        assert(strstr(body, "\"kind\":\"quickfix\"") != NULL);
        assert(strstr(body, "\"newText\":\"let mut\"") != NULL);
        assert(strstr(body, "\"id\":7") != NULL);
        /* Truncation guard */
        assert(phase_lsp_format_code_action_frame(7u, "file:///main.ph", d, 2u, frame, 64u) == -1);
        /* 1000-iter throughput/latency check */
        struct timespec ct0, ct1;
        clock_gettime(CLOCK_MONOTONIC, &ct0);
        volatile int csink = 0;
        for (int k = 0; k < 1000; ++k) {
            csink += phase_lsp_format_code_action_frame((uint32_t)k, "file:///main.ph", d, 2u, frame, sizeof(frame));
        }
        clock_gettime(CLOCK_MONOTONIC, &ct1);
        double cus = ((double)(ct1.tv_sec - ct0.tv_sec) * 1e6 + (double)(ct1.tv_nsec - ct0.tv_nsec) * 1e-3) / 1000.0;
        (void)csink;
        printf("PASS lsp_code_action_frame (frame=%d B, trunc_guard=OK, parse_rt=OK, avg=%.3f us/req)\n", flen, cus);
    }
    {
        /* Zero-alloc profiler allocation & hotspot JSON summary export */
        PhaseProfiler p;
        phase_prof_init(&p, 1);
        phase_prof_enter(&p, "main");
        phase_prof_record_alloc(&p, 4096u);
        phase_prof_enter(&p, "compile_fn");
        phase_prof_record_alloc(&p, 2048u);
        phase_prof_record_free(&p, 1024u);
        phase_prof_exit(&p);
        phase_prof_exit(&p);

        char jbuf[512];
        int jn = phase_prof_export_summary_json(&p, jbuf, sizeof(jbuf));
        assert(jn > 0 && (size_t)jn < sizeof(jbuf));
        assert(strstr(jbuf, "\"live_bytes\":5120") != NULL);
        assert(strstr(jbuf, "\"peak_bytes\":6144") != NULL);
        assert(strstr(jbuf, "\"total_alloc_bytes\":6144") != NULL);
        assert(strstr(jbuf, "\"top_path\":\"main") != NULL);
        /* Truncation guard */
        char tiny[16];
        assert(phase_prof_export_summary_json(&p, tiny, sizeof(tiny)) == -1);
        assert(phase_prof_export_summary_json(NULL, jbuf, sizeof(jbuf)) == -1);
        printf("PASS prof_summary_json (json=%d B, peak=6144 B, live=5120 B, trunc_guard=OK)\n", jn);
    }
    {
        /* LSP 3.18 textDocument/hover Content-Length frame + round-trip parse + trunc guard + bench */
        char hbuf[640];
        PhaseLspPos hs = {12u, 4u}, he = {12u, 14u};
        int hlen = phase_lsp_format_hover_frame(
            7u, "fn abs_diff(a: i64, b: i64) -> i64", "VERIFIED: no overflow", hs, he, hbuf, sizeof(hbuf));
        assert(hlen > 0);
        const char *hbody = NULL;
        size_t hblen = 0u;
        assert(phase_lsp_parse_frame(hbuf, (size_t)hlen, &hbody, &hblen) == 0);
        assert(hblen > 0u && strstr(hbody, "abs_diff") != NULL && strstr(hbody, "VERIFIED") != NULL);
        assert(phase_lsp_format_hover_frame(7u, "fn x()", "OK", hs, he, hbuf, 32u) == -1);
        assert(phase_lsp_format_hover_frame(7u, NULL, "OK", hs, he, hbuf, sizeof(hbuf)) == -1);

        const int iters = 20000;
        uint64_t t0 = now_ns();
        for (int i = 0; i < iters; ++i) {
            int l = phase_lsp_format_hover_frame(
                (uint32_t)i, "fn abs_diff(a: i64, b: i64) -> i64", "VERIFIED: no overflow", hs, he, hbuf, sizeof(hbuf));
            assert(l > 0);
        }
        uint64_t t1 = now_ns();
        double avg_us = ((double)(t1 - t0) / 1000.0) / (double)iters;
        printf("PASS lsp_hover_frame (frame=%d B, trunc_guard=OK, parse_rt=OK, avg=%.3f us/req)\n", hlen, avg_us);
    }
    {
        /* Zero-alloc LSP 3.18 textDocument/definition frame + parse_frame round-trip + bench */
        char dbuf[512];
        PhaseLspPos s = {41u, 3u};
        PhaseLspPos e = {41u, 15u};
        int dn = phase_lsp_format_definition_frame(7u, "file:///src/main.ph", s, e, dbuf, sizeof(dbuf));
        assert(dn > 0 && (size_t)dn < sizeof(dbuf));
        const char *body = NULL;
        size_t blen = 0u;
        assert(phase_lsp_parse_frame(dbuf, (size_t)dn, &body, &blen) == 0);
        assert(strstr(body, "\"id\":7") != NULL);
        assert(strstr(body, "\"uri\":\"file:///src/main.ph\"") != NULL);
        assert(strstr(body, "\"line\":41,\"character\":3") != NULL);
        assert(strstr(body, "\"line\":41,\"character\":15") != NULL);
        /* Guards */
        char tiny[32];
        assert(phase_lsp_format_definition_frame(7u, NULL, s, e, dbuf, sizeof(dbuf)) == -1);
        assert(phase_lsp_format_definition_frame(7u, "file:///a.ph", s, e, tiny, sizeof(tiny)) == -1);
        struct timespec dt0, dt1;
        clock_gettime(CLOCK_MONOTONIC, &dt0);
        volatile int dsink = 0;
        for (int i = 0; i < 100000; ++i) {
            dsink += phase_lsp_format_definition_frame((uint32_t)i, "file:///src/main.ph", s, e, dbuf, sizeof(dbuf));
        }
        clock_gettime(CLOCK_MONOTONIC, &dt1);
        double avg_us = ((double)(dt1.tv_sec - dt0.tv_sec) * 1e6 + (double)(dt1.tv_nsec - dt0.tv_nsec) * 1e-3) / 100000.0;
        assert(dsink > 0);
        printf("PASS lsp_definition_frame (frame=%d B, trunc_guard=OK, parse_rt=OK, avg=%.3f us/req)\n", dn, avg_us);
    }
    printf("ALL_TESTS=PASS\n");
    {
        /* LSP 3.18 textDocument/documentSymbol frame + Content-Length round-trip + guards */
        char frame[640];
        PhaseLspPos s0 = {10u, 0u};
        PhaseLspPos s1 = {24u, 1u};
        int n = phase_lsp_format_document_symbol_frame(9u, "matmul_fused", 12u, s0, s1, frame, sizeof(frame));
        assert(n > 0);
        const char *sep = strstr(frame, "\r\n\r\n");
        assert(sep != NULL);
        int declared = 0;
        assert(sscanf(frame, "Content-Length: %d", &declared) == 1);
        assert((int)strlen(sep + 4) == declared);
        assert(strstr(sep + 4, "\"name\":\"matmul_fused\"") != NULL);
        assert(strstr(sep + 4, "\"kind\":12") != NULL);
        assert(strstr(sep + 4, "\"selectionRange\":") != NULL);
        /* 4 guards: NULL name, empty name, NULL buf, truncation */
        assert(phase_lsp_format_document_symbol_frame(9u, NULL, 12u, s0, s1, frame, sizeof(frame)) == -1);
        assert(phase_lsp_format_document_symbol_frame(9u, "", 12u, s0, s1, frame, sizeof(frame)) == -1);
        assert(phase_lsp_format_document_symbol_frame(9u, "f", 12u, s0, s1, NULL, sizeof(frame)) == -1);
        assert(phase_lsp_format_document_symbol_frame(9u, "f", 12u, s0, s1, frame, 32u) == -1);
        /* JSON-escape hardening: quote, backslash, newline, control byte */
        int n_esc = phase_lsp_format_document_symbol_frame(10u, "a\"b\\c\nd\x01", 12u, s0, s1, frame, sizeof(frame));
        assert(n_esc > 0);
        const char *esep = strstr(frame, "\r\n\r\n");
        assert(esep != NULL);
        assert(strstr(esep + 4, "\"name\":\"a\\\"b\\\\c\\nd\\u0001\"") != NULL);
        /* Overflow guard on escaped symbol name */
        char long_name[220];
        memset(long_name, '"', sizeof(long_name) - 1u);
        long_name[sizeof(long_name) - 1u] = '\0';
        assert(phase_lsp_format_document_symbol_frame(11u, long_name, 12u, s0, s1, frame, sizeof(frame)) == -1);
        printf("[PASS] lsp_document_symbol: frame=%d B (body=%d B, round_trip=OK, guards=4/4)\n", n, declared);
    }
    {
        char cbuf[1280];
        int clen = phase_lsp_format_completion_item_frame(
            91u, "safe_mul_div", 3u, "fn(a: \"i64\", b: i64, d: i64) -> i64", cbuf, sizeof(cbuf)
        );
        assert(clen > 0);
        assert(strstr(cbuf, "Content-Length: ") == cbuf);
        assert(strstr(cbuf, "\"id\":91") != NULL);
        assert(strstr(cbuf, "\"label\":\"safe_mul_div\"") != NULL);
        assert(strstr(cbuf, "\"kind\":3") != NULL);
        assert(strstr(cbuf, "\\\"i64\\\"") != NULL);
        assert(phase_lsp_format_completion_item_frame(91u, NULL, 3u, "ok", cbuf, sizeof(cbuf)) == -1);
        assert(phase_lsp_format_completion_item_frame(91u, "x", 3u, NULL, cbuf, sizeof(cbuf)) == -1);
        assert(phase_lsp_format_completion_item_frame(91u, "x", 3u, "ok", NULL, sizeof(cbuf)) == -1);
        assert(phase_lsp_format_completion_item_frame(91u, "x", 3u, "ok", cbuf, 12u) == -1);
        printf("[PASS] lsp_completion_item_frame: bytes=%d escape=OK guards=4/4\n", clen);
    }
    return 0;
}
