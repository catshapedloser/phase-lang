#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_llm_tools.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool mock_phasec_check(const char *args, char *out_buf, size_t out_cap) {
    int n = snprintf(out_buf, out_cap, "ok:%s", args);
    return n > 0 && (size_t)n < out_cap;
}

int main(void) {
    /* 1. JSON FSM accepts valid object & rejects malformed */
    const char *good = "{\"name\":\"phasec_check\",\"args\":\"bootstrap/tests/t1_arith.ph\"}";
    phase_json_fsm_t fsm;
    phase_json_fsm_init(&fsm);
    for (size_t i = 0u; i < strlen(good); ++i) {
        assert(phase_json_fsm_step(&fsm, (uint8_t)good[i]));
    }
    assert(fsm.state == PHASE_JSON_DONE);

    const char *bad = "{\"name\":broken}";
    phase_json_fsm_init(&fsm);
    bool bad_ok = true;
    for (size_t i = 0u; i < strlen(bad); ++i) {
        if (!phase_json_fsm_step(&fsm, (uint8_t)bad[i])) {
            bad_ok = false;
            break;
        }
    }
    assert(!bad_ok);

    /* 2. Logit mask latency benchmark (100,000 token steps) */
    phase_json_fsm_init(&fsm);
    float logits[256];
    for (int i = 0; i < 256; ++i) logits[i] = (float)i * 0.01f;
    uint64_t t0 = now_ns();
    for (int i = 0; i < 100000; ++i) {
        phase_json_fsm_apply_mask(&fsm, logits);
    }
    uint64_t dt = now_ns() - t0;
    assert(logits['{'] > -1e20f);
    assert(logits['A'] < -1e20f);

    /* 3. Tool frame parse + allowlist dispatch + sandbox escape traps */
    phase_tool_registry_t reg;
    phase_tool_reg_init(&reg);
    assert(phase_tool_reg_add(&reg, "phasec_check", mock_phasec_check));

    phase_tool_call_t call;
    const char *frame = "Let me check: <|tool_call|>{\"name\":\"phasec_check\",\"args\":\"t1_arith.ph\"}<|end_tool_call|>";
    assert(phase_tool_parse_frame(frame, &call) == PHASE_TOOL_OK);
    char out[256];
    assert(phase_tool_dispatch(&reg, &call, out, sizeof(out)) == PHASE_TOOL_OK);
    assert(strstr(out, "<|tool_result|>") != NULL && strstr(out, "ok:t1_arith.ph") != NULL);

    /* Block shell injection & path traversal & unregistered tools */
    const char *evil1 = "<|tool_call|>{\"name\":\"phasec_check\",\"args\":\"a.ph; rm -rf /\"}<|end_tool_call|>";
    assert(phase_tool_parse_frame(evil1, &call) == PHASE_TOOL_OK);
    assert(phase_tool_dispatch(&reg, &call, out, sizeof(out)) == PHASE_TOOL_SANDBOX_BLOCKED);

    const char *evil2 = "<|tool_call|>{\"name\":\"phasec_check\",\"args\":\"../../etc/passwd\"}<|end_tool_call|>";
    assert(phase_tool_parse_frame(evil2, &call) == PHASE_TOOL_OK);
    assert(phase_tool_dispatch(&reg, &call, out, sizeof(out)) == PHASE_TOOL_SANDBOX_BLOCKED);

    const char *evil3 = "<|tool_call|>{\"name\":\"exec_shell\",\"args\":\"ls\"}<|end_tool_call|>";
    assert(phase_tool_parse_frame(evil3, &call) == PHASE_TOOL_OK);
    assert(phase_tool_dispatch(&reg, &call, out, sizeof(out)) == PHASE_TOOL_NOT_ALLOWED);

    /* 4. Exponential backoff cap */
    assert(phase_tool_backoff_ms(0, 50, 1000) == 50);
    assert(phase_tool_backoff_ms(3, 50, 1000) == 400);
    assert(phase_tool_backoff_ms(10, 50, 1000) == 1000);

    printf("[PASS] json_fsm: valid=DONE, malformed=REJECTED, mask_latency=%.1f ns/tok\n",
           (double)dt / 100000.0);
    printf("[PASS] tool_engine: dispatch=OK, sandbox_blocks=3/3 (shell/traversal/unreg), backoff=OK\n");
    {
        /* Extended sandbox-escape probes: redirect, URL-encoded traversal, ctrl, BiDi/ZWSP/TAG */
        const char *bad_args[] = {
            "a.ph > /tmp/pwn",
            "a.ph < /etc/passwd",
            "%2e%2e/secret.txt",
            "sub%2f..%5cfile.ph",
            "ok.ph\x1b[31m",
            "ok\xE2\x80\x8B.ph",
            "ok\xF3\xA0\x81\xA1.ph"
        };
        int blocked = 0;
        for (size_t i = 0u; i < sizeof(bad_args) / sizeof(bad_args[0]); ++i) {
            if (!phase_tool_args_safe(bad_args[i])) blocked++;
        }
        assert(blocked == 7);
        assert(phase_tool_args_safe("examples/hello.ph --format json"));
        printf("[PASS] tool_sandbox_ext: 7/7 escapes BLOCKED (redirect/URL-enc/ctrl/ZWSP/TAG), 1/1 clean ALLOWED\n");
    }
    {
        /* Extended invisible spoofing probes: U+00AD (SHY), U+034F (CGJ), U+2060 (WJ) */
        const char *ext[3] = {
            "main\xC2\xAD.ph",
            "src\xCD\x8F/a.ph",
            "pkg\xE2\x81\xA0/b.ph"
        };
        int blocked = 0;
        for (int i = 0; i < 3; ++i) {
            if (!phase_tool_args_safe(ext[i])) blocked++;
        }
        assert(blocked == 3);
        printf("[PASS] tool_sandbox_shy_cgj_wj: %d/3 invisible probes BLOCKED (SHY/CGJ/WJ)\n", blocked);
    }
    /* BiDi Trojan-Source (CVE-2021-42574) sandbox escape regression suite */
    assert(!phase_tool_args_safe("check \xE2\x80\xAE" "hp.niam")); /* RLO U+202E */
    assert(!phase_tool_args_safe("check \xE2\x80\xAA" "main.ph")); /* LRE U+202A */
    assert(!phase_tool_args_safe("check \xE2\x81\xA6" "main.ph")); /* LRI U+2066 */
    assert(!phase_tool_args_safe("check \xE2\x80\x8F" "main.ph")); /* RLM U+200F */
    assert(phase_tool_args_safe("check examples/stage4/abs_diff_clamp.ph"));
    printf("[PASS] tool_sandbox_bidi: 4/4 Trojan-Source BiDi probes BLOCKED (RLO/LRE/LRI/RLM), 1/1 clean ALLOWED\n");
    {
        /* Separator / ideographic space / replacement-char sandbox gate (5 probes + 1 clean) */
        const char *probes[5] = {
            "path\xE2\x80\xA8" "evil",   /* U+2028 LSEP */
            "path\xE2\x80\xA9" "evil",   /* U+2029 PSEP */
            "\xE3\x80\x80" "main.ph",    /* U+3000 IDEO_SP */
            "src\xEF\xBF\xBC" "file.ph", /* U+FFFC OBJ_REPL */
            "src\xEF\xBF\xBD" "file.ph"  /* U+FFFD REPL_CHAR */
        };
        int blocked = 0;
        for (int i = 0; i < 5; ++i) {
            if (!phase_tool_args_safe(probes[i])) blocked++;
        }
        assert(blocked == 5);
        assert(phase_tool_args_safe("examples/hello.ph"));
        printf("[PASS] tool_sandbox_sep_space_repl: %d/5 probes BLOCKED (LSEP/PSEP/IDEO_SP/OBJ_REPL/REPL_CHAR), 1/1 clean ALLOWED\n", blocked);
    }
    {
        /* Permanent regression lock for phase_unicode_guard.h filler/VS parity in tool sandbox */
        const char *probes[4] = {
            "{\"path\":\"a\xE1\xA0\x8E" "b.ph\"}", /* U+180E MVS */
            "{\"path\":\"a\xE2\xA0\x80" "b.ph\"}", /* U+2800 BRAILLE BLANK */
            "{\"path\":\"a\xE3\x85\xA4" "b.ph\"}", /* U+3164 HANGUL FILLER */
            "{\"path\":\"a\xEF\xB8\x8F" "b.ph\"}"  /* U+FE0F VS16 */
        };
        int blocked = 0;
        for (int i = 0; i < 4; ++i) {
            if (!phase_tool_args_safe(probes[i])) ++blocked;
        }
        assert(blocked == 4);
        assert(phase_tool_args_safe("{\"path\":\"src/main.ph\"}"));
        printf("[PASS] tool_sandbox_filler_vs: %d/4 probes BLOCKED (MVS/BRAILLE/HANGUL/VS16), 1/1 clean ALLOWED\n", blocked);
    }
    return 0;
}
