#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_json_simd.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BENCH_TARGET_BYTES (32u * 1024u * 1024u)
#define BENCH_RUNS 5

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    return arr[n / 2];
}

static int g_failures = 0;

static void check_cond(int cond, const char *label) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", label);
        g_failures++;
    }
}

static void verify_json_case(const char *label, const uint8_t *buf, size_t len) {
    size_t cap = len + 16u;
    uint32_t *idx_ref = (uint32_t *)malloc(cap * sizeof(uint32_t));
    uint32_t *idx_simd = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (!idx_ref || !idx_simd) {
        fprintf(stderr, "OOM in verify_json_case\n");
        exit(1);
    }
    memset(idx_ref, 0xAA, cap * sizeof(uint32_t));
    memset(idx_simd, 0x55, cap * sizeof(uint32_t));

    size_t n_ref = phase_json_index_structural_ref(buf, len, idx_ref, cap);
    size_t n_simd = phase_json_index_structural(buf, len, idx_simd, cap);

    if (n_ref != n_simd) {
        fprintf(stderr, "FAIL [%s]: token count mismatch ref=%zu simd=%zu (len=%zu)\n",
                label, n_ref, n_simd, len);
        g_failures++;
    } else {
        size_t cmp_n = (n_ref < cap) ? n_ref : cap;
        if (cmp_n > 0 && memcmp(idx_ref, idx_simd, cmp_n * sizeof(uint32_t)) != 0) {
            for (size_t i = 0; i < cmp_n; ++i) {
                if (idx_ref[i] != idx_simd[i]) {
                    fprintf(stderr, "FAIL [%s]: idx[%zu] mismatch ref=%u simd=%u (len=%zu)\n",
                            label, i, idx_ref[i], idx_simd[i], len);
                    break;
                }
            }
            g_failures++;
        }
        uint64_t h_ref = phase_json_fnv1a_u32(idx_ref, cmp_n);
        uint64_t h_simd = phase_json_fnv1a_u32(idx_simd, cmp_n);
        if (h_ref != h_simd) {
            fprintf(stderr, "FAIL [%s]: checksum mismatch\n", label);
            g_failures++;
        }
    }

    /* Count-only mode parity */
    size_t nc_ref = phase_json_index_structural_ref(buf, len, NULL, 0);
    size_t nc_simd = phase_json_index_structural(buf, len, NULL, 0);
    if (nc_ref != n_ref || nc_simd != n_simd) {
        fprintf(stderr, "FAIL [%s]: count-only mismatch ref=%zu simd=%zu expected=%zu\n",
                label, nc_ref, nc_simd, n_ref);
        g_failures++;
    }

    free(idx_ref);
    free(idx_simd);
}

static void test_kernel_a_edges(void) {
    /* Empty buffer */
    verify_json_case("empty", (const uint8_t *)"", 0);

    /* Specific tricky JSON patterns */
    const char *patterns[] = {
        "{}",
        "[]",
        "\"\"",
        "\"{}\"",
        "\"{}[]:,\"",
        "{\"a\":\"hello \\\"world\\\"\",\"b\":\"trail\\\\\",\"c\":\"esc\\\\\\\"quote\"}",
        "{\"k1\":[\"a\",\"b,c\",\"d:e\",\"f{g}h\"],\"k2\":{\"nested\":true,\"n\":-12.5e+3}}",
        "\"\\\\\\\\\"",
        "\"\\\\\\\\\\\"\"",
        "{\"x\":\"a\\\\b\\\\\\\"c\\\\\\\\\\\"d\"}"
    };
    for (size_t i = 0; i < sizeof(patterns) / sizeof(patterns[0]); ++i) {
        verify_json_case(patterns[i], (const uint8_t *)patterns[i], strlen(patterns[i]));
    }

    /* Lengths 1..129 bytes */
    uint8_t seq[140];
    const char alpha[] = "{\"k\":\"v1,v2:{\\\"x\\\":[1,2]}\",\"a\":\"b\\\\\"}";
    size_t alen = strlen(alpha);
    for (size_t i = 0; i < sizeof(seq); ++i) {
        seq[i] = (uint8_t)alpha[i % alen];
    }
    for (size_t len = 1; len <= 129; ++len) {
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "len_%zu", len);
        verify_json_case(lbl, seq, len);
    }

    /* Escaped quotes and backslash runs specifically crossing byte 64 boundary */
    for (size_t pos = 55; pos <= 68; ++pos) {
        for (size_t run = 1; run <= 6; ++run) {
            uint8_t buf[128];
            memset(buf, 'a', sizeof(buf));
            buf[0] = '"';
            for (size_t r = 0; r < run; ++r) {
                buf[pos + r] = '\\';
            }
            buf[pos + run] = '"';
            buf[pos + run + 1] = ':';
            buf[pos + run + 2] = '{';
            buf[pos + run + 3] = '}';
            buf[pos + run + 4] = '"';
            char lbl[48];
            snprintf(lbl, sizeof(lbl), "esc_cross_p%zu_r%zu", pos, run);
            verify_json_case(lbl, buf, sizeof(buf));
        }
    }

    /* Truncated max_out behavior */
    const char *sample = "{\"a\":[1,2,3],\"b\":{\"c\":\"d\"}}";
    uint32_t tiny_ref[4], tiny_simd[4];
    size_t tr = phase_json_index_structural_ref((const uint8_t *)sample, strlen(sample), tiny_ref, 4);
    size_t ts = phase_json_index_structural((const uint8_t *)sample, strlen(sample), tiny_simd, 4);
    check_cond(tr == ts && memcmp(tiny_ref, tiny_simd, 4 * sizeof(uint32_t)) == 0, "truncated max_out parity");
}

static void verify_utf8_case(const char *label, const uint8_t *buf, size_t len, int expected) {
    int vr = phase_utf8_validate_ref(buf, len);
    int vs = phase_utf8_validate(buf, len);
    if (vr != expected || vs != expected) {
        fprintf(stderr, "FAIL UTF8 [%s]: expected=%d ref=%d simd=%d (len=%zu)\n",
                label, expected, vr, vs, len);
        g_failures++;
    }
}

static void test_kernel_b_edges(void) {
    verify_utf8_case("empty", (const uint8_t *)"", 0, 1);

    /* Valid 1, 2, 3, 4-byte boundary sequences */
    const uint8_t valid_1_min[] = {0x00};
    const uint8_t valid_1_max[] = {0x7F};
    const uint8_t valid_2_min[] = {0xC2, 0x80};             /* U+0080 */
    const uint8_t valid_2_max[] = {0xDF, 0xBF};             /* U+07FF */
    const uint8_t valid_3_min[] = {0xE0, 0xA0, 0x80};       /* U+0800 */
    const uint8_t valid_3_pre_sur[] = {0xED, 0x9F, 0xBF};   /* U+D7FF */
    const uint8_t valid_3_post_sur[] = {0xEE, 0x80, 0x80};  /* U+E000 */
    const uint8_t valid_3_max[] = {0xEF, 0xBF, 0xBF};       /* U+FFFF */
    const uint8_t valid_4_min[] = {0xF0, 0x90, 0x80, 0x80}; /* U+10000 */
    const uint8_t valid_4_max[] = {0xF4, 0x8F, 0xBF, 0xBF}; /* U+10FFFF */

    verify_utf8_case("valid_1_min", valid_1_min, sizeof(valid_1_min), 1);
    verify_utf8_case("valid_1_max", valid_1_max, sizeof(valid_1_max), 1);
    verify_utf8_case("valid_2_min", valid_2_min, sizeof(valid_2_min), 1);
    verify_utf8_case("valid_2_max", valid_2_max, sizeof(valid_2_max), 1);
    verify_utf8_case("valid_3_min", valid_3_min, sizeof(valid_3_min), 1);
    verify_utf8_case("valid_3_pre_sur", valid_3_pre_sur, sizeof(valid_3_pre_sur), 1);
    verify_utf8_case("valid_3_post_sur", valid_3_post_sur, sizeof(valid_3_post_sur), 1);
    verify_utf8_case("valid_3_max", valid_3_max, sizeof(valid_3_max), 1);
    verify_utf8_case("valid_4_min", valid_4_min, sizeof(valid_4_min), 1);
    verify_utf8_case("valid_4_max", valid_4_max, sizeof(valid_4_max), 1);

    /* Mixed valid UTF-8 across lengths 1..129 */
    const uint8_t *mixed = (const uint8_t *)"Hello cafe\xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \xF0\x9F\x9A\x80 ok!";
    size_t mlen = strlen((const char *)mixed);
    verify_utf8_case("mixed_valid", mixed, mlen, 1);

    uint8_t ascii_buf[129];
    memset(ascii_buf, 'A', sizeof(ascii_buf));
    for (size_t len = 1; len <= 129; ++len) {
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "ascii_len_%zu", len);
        verify_utf8_case(lbl, ascii_buf, len, 1);
    }

    /* Invalid sequences tested at multiple ASCII prefix offsets */
    struct bad_seq {
        const char *name;
        uint8_t bytes[4];
        size_t len;
    };
    const struct bad_seq bads[] = {
        {"overlong_2_c0",    {0xC0, 0xAF, 0, 0},       2},
        {"overlong_2_c1",    {0xC1, 0x80, 0, 0},       2},
        {"overlong_3_e0_80", {0xE0, 0x80, 0xAF, 0},    3},
        {"overlong_3_e0_9f", {0xE0, 0x9F, 0xBF, 0},    3},
        {"overlong_4_f0_80", {0xF0, 0x80, 0x80, 0xAF}, 4},
        {"overlong_4_f0_8f", {0xF0, 0x8F, 0xBF, 0xBF}, 4},
        {"surrogate_d800",   {0xED, 0xA0, 0x80, 0},    3},
        {"surrogate_dfff",   {0xED, 0xBF, 0xBF, 0},    3},
        {"gt_10ffff_f4_90",  {0xF4, 0x90, 0x80, 0x80}, 4},
        {"gt_10ffff_f5",     {0xF5, 0x80, 0x80, 0x80}, 4},
        {"invalid_ff",       {0xFF, 0, 0, 0},          1},
        {"stray_cont_80",    {0x80, 0, 0, 0},          1},
        {"stray_cont_bf",    {0xBF, 0, 0, 0},          1},
        {"trunc_2",          {0xC3, 0, 0, 0},          1},
        {"trunc_3_1",        {0xE2, 0x82, 0, 0},       2},
        {"trunc_4_2",        {0xF0, 0x9F, 0x9A, 0},    3},
        {"bad_cont_2",       {0xC3, 'a', 0, 0},        2},
        {"bad_cont_3",       {0xE2, 0x82, 'a', 0},     3},
        {"bad_cont_4",       {0xF0, 0x9F, 0x9A, 'a'},  4}
    };
    const size_t offsets[] = {0, 31, 32, 63, 64, 65};
    for (size_t b = 0; b < sizeof(bads) / sizeof(bads[0]); ++b) {
        for (size_t o = 0; o < sizeof(offsets) / sizeof(offsets[0]); ++o) {
            uint8_t buf[128];
            memset(buf, 'z', sizeof(buf));
            size_t off = offsets[o];
            memcpy(buf + off, bads[b].bytes, bads[b].len);
            size_t total = off + bads[b].len;
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "%s_off%zu", bads[b].name, off);
            verify_utf8_case(lbl, buf, total, 0);
        }
    }
}

static void test_kernel_c_edges(void) {
    phase_ndjson_batch_result_t r_ref, r_simd;
    phase_ndjson_batch_index_ref((const uint8_t *)"", 0, &r_ref);
    phase_ndjson_batch_index((const uint8_t *)"", 0, 0, &r_simd);
    check_cond(r_ref.total_tokens == 0 && r_simd.total_tokens == 0 &&
               r_ref.utf8_valid == 1 && r_simd.utf8_valid == 1 &&
               r_ref.checksum == r_simd.checksum, "ndjson empty parity");

    const char *sample =
        "{\"id\":1,\"msg\":\"hello \\\"world\\\" \xC3\xA9\",\"arr\":[1,2,3]}\n"
        "{\"id\":2,\"msg\":\"\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \\\\ path\",\"ok\":true}\n"
        "{\"id\":3,\"msg\":\"{}[]:, inside\",\"emoji\":\"\xF0\x9F\x9A\x80\"}\n";
    size_t slen = strlen(sample);
    phase_ndjson_batch_index_ref((const uint8_t *)sample, slen, &r_ref);
    phase_ndjson_batch_index((const uint8_t *)sample, slen, 0, &r_simd);
    check_cond(r_ref.total_tokens == r_simd.total_tokens &&
               r_ref.utf8_valid == 1 && r_simd.utf8_valid == 1 &&
               r_ref.checksum == r_simd.checksum, "ndjson sample parity");
}

static uint8_t *build_32mib_ndjson(size_t *out_len) {
    const char *lines[] = {
        "{\"ts\":1766098800123,\"svc\":\"api-gw\",\"region\":\"us-east-1\",\"status\":200,\"lat_ms\":12.4,\"path\":\"/v2/items?q=caf\\u00e9\",\"msg\":\"ok: \\\"cached\\\"\",\"tags\":[\"edge\",\"tls13\",\"http3\"],\"note\":\"caf\xC3\xA9 r\xC3\xA9sum\xC3\xA9\"}\n",
        "{\"ts\":1766098800456,\"svc\":\"ml-infer\",\"region\":\"eu-west-1\",\"status\":201,\"lat_ms\":48.9,\"path\":\"/v2/embed\",\"msg\":\"batch\\\\ready\",\"tags\":[\"fp16\",\"avx512\"],\"note\":\"\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E telemetry \xF0\x9F\x9A\x80\"}\n",
        "{\"ts\":1766098800789,\"svc\":\"wasm-rt\",\"region\":\"ap-south-1\",\"status\":200,\"lat_ms\":3.1,\"path\":\"/v1/run/{id}\",\"msg\":\"chars: {}[]:,\",\"tags\":[\"zero-alloc\",\"simd\"],\"metrics\":[0.91,0.94,0.99,1.00]}\n",
        "{\"ts\":1766098801012,\"svc\":\"auth\",\"region\":\"us-west-2\",\"status\":403,\"lat_ms\":1.7,\"path\":\"/v2/token\",\"msg\":\"denied\\\\\\\"retry\\\"\",\"tags\":[\"strict\",\"audit\"],\"extra\":{\"attempt\":2,\"max\":5}}\n"
    };
    size_t n_lines = sizeof(lines) / sizeof(lines[0]);
    size_t lens[4];
    for (size_t i = 0; i < n_lines; ++i) {
        lens[i] = strlen(lines[i]);
    }

    uint8_t *buf = (uint8_t *)malloc(BENCH_TARGET_BYTES + 1024u);
    if (!buf) {
        fprintf(stderr, "OOM allocating 32 MiB payload\n");
        exit(1);
    }

    size_t pos = 0;
    size_t li = 0;
    while (pos < BENCH_TARGET_BYTES) {
        const char *ln = lines[li % n_lines];
        size_t ll = lens[li % n_lines];
        if (pos + ll > BENCH_TARGET_BYTES + 1024u) {
            break;
        }
        memcpy(buf + pos, ln, ll);
        pos += ll;
        li++;
    }
    *out_len = pos;
    return buf;
}

int main(void) {
    printf("Phase JSON/UTF-8 SIMD Test & Benchmark (ISA: %s)\n", phase_json_simd_isa_name());

    test_kernel_a_edges();
    test_kernel_b_edges();
    test_kernel_c_edges();

    if (g_failures > 0) {
        fprintf(stderr, "Edge-case suite FAILED with %d errors.\n", g_failures);
        return 1;
    }
    printf("Edge-case suite: 100%% PASS (0 errors)\n\n");

    size_t payload_len = 0;
    uint8_t *payload = build_32mib_ndjson(&payload_len);
    double payload_gb = (double)payload_len / 1e9;
    printf("Payload size: %zu bytes (%.2f MiB)\n\n", payload_len, (double)payload_len / (1024.0 * 1024.0));

    /* Allocate worst-case structural index buffer (at most 1 token per byte) */
    size_t idx_cap = payload_len;
    uint32_t *idx_buf = (uint32_t *)malloc(idx_cap * sizeof(uint32_t));
    if (!idx_buf) {
        fprintf(stderr, "OOM allocating index buffer\n");
        free(payload);
        return 1;
    }

    /* Warmup */
    size_t ref_tok = phase_json_index_structural_ref(payload, payload_len, idx_buf, idx_cap);
    uint64_t ref_a_hash = phase_json_fnv1a_u32(idx_buf, ref_tok);
    size_t simd_tok = phase_json_index_structural(payload, payload_len, idx_buf, idx_cap);
    uint64_t simd_a_hash = phase_json_fnv1a_u32(idx_buf, simd_tok);
    check_cond(ref_tok == simd_tok && ref_a_hash == simd_a_hash, "32 MiB Kernel A parity");

    /* Kernel A Benchmark */
    double t_ref[BENCH_RUNS], t_simd[BENCH_RUNS];
    for (int r = 0; r < BENCH_RUNS; ++r) {
        double t0 = now_ms();
        ref_tok = phase_json_index_structural_ref(payload, payload_len, idx_buf, idx_cap);
        t_ref[r] = now_ms() - t0;
    }
    for (int r = 0; r < BENCH_RUNS; ++r) {
        double t0 = now_ms();
        simd_tok = phase_json_index_structural(payload, payload_len, idx_buf, idx_cap);
        t_simd[r] = now_ms() - t0;
    }
    double a_ref_ms = median_of(t_ref, BENCH_RUNS);
    double a_simd_ms = median_of(t_simd, BENCH_RUNS);
    printf("[Kernel A] Single-Buffer JSON Structural Index (5-run median)\n");
    printf("  BEFORE (scalar ref): %7.3f ms (%6.3f GB/s)\n", a_ref_ms, payload_gb / (a_ref_ms * 1e-3));
    printf("  AFTER  (SIMD):       %7.3f ms (%6.3f GB/s)  speedup: %.2fx\n",
           a_simd_ms, payload_gb / (a_simd_ms * 1e-3), a_ref_ms / a_simd_ms);
    printf("  tokens=%zu  fnv1a=0x%016llx  parity=%s\n\n",
           simd_tok, (unsigned long long)simd_a_hash,
           (ref_tok == simd_tok && ref_a_hash == simd_a_hash) ? "EXACT" : "MISMATCH");

    /* Kernel B Benchmark */
    int ref_u = phase_utf8_validate_ref(payload, payload_len);
    int simd_u = phase_utf8_validate(payload, payload_len);
    check_cond(ref_u == 1 && simd_u == 1, "32 MiB Kernel B parity");

    for (int r = 0; r < BENCH_RUNS; ++r) {
        double t0 = now_ms();
        ref_u = phase_utf8_validate_ref(payload, payload_len);
        t_ref[r] = now_ms() - t0;
    }
    for (int r = 0; r < BENCH_RUNS; ++r) {
        double t0 = now_ms();
        simd_u = phase_utf8_validate(payload, payload_len);
        t_simd[r] = now_ms() - t0;
    }
    double b_ref_ms = median_of(t_ref, BENCH_RUNS);
    double b_simd_ms = median_of(t_simd, BENCH_RUNS);
    printf("[Kernel B] UTF-8 Validation (5-run median)\n");
    printf("  BEFORE (scalar ref): %7.3f ms (%6.3f GB/s)\n", b_ref_ms, payload_gb / (b_ref_ms * 1e-3));
    printf("  AFTER  (SIMD):       %7.3f ms (%6.3f GB/s)  speedup: %.2fx\n",
           b_simd_ms, payload_gb / (b_simd_ms * 1e-3), b_ref_ms / b_simd_ms);
    printf("  valid=%d  parity=%s\n\n", simd_u, (ref_u == simd_u) ? "EXACT" : "MISMATCH");

    /* Kernel C Benchmark */
    phase_ndjson_batch_result_t c_ref, c_simd;
    phase_ndjson_batch_index_ref(payload, payload_len, &c_ref);
    phase_ndjson_batch_index(payload, payload_len, 0, &c_simd);
    check_cond(c_ref.total_tokens == c_simd.total_tokens &&
               c_ref.total_tokens == (uint64_t)simd_tok &&
               c_ref.utf8_valid == 1 && c_simd.utf8_valid == 1 &&
               c_ref.checksum == c_simd.checksum, "32 MiB Kernel C parity");

    for (int r = 0; r < BENCH_RUNS; ++r) {
        double t0 = now_ms();
        phase_ndjson_batch_index_ref(payload, payload_len, &c_ref);
        t_ref[r] = now_ms() - t0;
    }
    for (int r = 0; r < BENCH_RUNS; ++r) {
        double t0 = now_ms();
        phase_ndjson_batch_index(payload, payload_len, 0, &c_simd);
        t_simd[r] = now_ms() - t0;
    }
    double c_ref_ms = median_of(t_ref, BENCH_RUNS);
    double c_simd_ms = median_of(t_simd, BENCH_RUNS);
    printf("[Kernel C] Parallel Multi-Core NDJSON Index + UTF-8 Validate (5-run median)\n");
    printf("  BEFORE (scalar ref): %7.3f ms (%6.3f GB/s)\n", c_ref_ms, payload_gb / (c_ref_ms * 1e-3));
    printf("  AFTER  (SIMD+pool):  %7.3f ms (%6.3f GB/s)  speedup: %.2fx\n",
           c_simd_ms, payload_gb / (c_simd_ms * 1e-3), c_ref_ms / c_simd_ms);
    printf("  tokens=%llu  utf8_valid=%d  fnv1a=0x%016llx  parity=%s\n",
           (unsigned long long)c_simd.total_tokens,
           c_simd.utf8_valid,
           (unsigned long long)c_simd.checksum,
           (c_ref.total_tokens == c_simd.total_tokens &&
            c_ref.utf8_valid == c_simd.utf8_valid &&
            c_ref.checksum == c_simd.checksum) ? "EXACT" : "MISMATCH");

    free(idx_buf);
    free(payload);

    if (g_failures > 0) {
        fprintf(stderr, "OVERALL: FAIL (%d errors)\n", g_failures);
        return 1;
    }
    printf("\nOVERALL: 100%% PASS\n");
    return 0;
}
