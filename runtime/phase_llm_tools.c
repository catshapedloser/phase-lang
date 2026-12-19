#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_llm_tools.h"

#include <stdio.h>
#include <string.h>

static bool is_ws(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

static bool is_digit(uint8_t b) {
    return b >= '0' && b <= '9';
}

void phase_json_fsm_init(phase_json_fsm_t *fsm) {
    if (fsm == NULL) return;
    fsm->state = PHASE_JSON_EXPECT_OBJ_OPEN;
    fsm->depth = 0u;
}

bool phase_json_fsm_allow_byte(const phase_json_fsm_t *fsm, uint8_t b) {
    if (fsm == NULL) return false;
    switch (fsm->state) {
        case PHASE_JSON_EXPECT_OBJ_OPEN:
            return is_ws(b) || b == '{';
        case PHASE_JSON_EXPECT_KEY_OR_CLOSE:
            return is_ws(b) || b == '"' || b == '}';
        case PHASE_JSON_IN_KEY:
        case PHASE_JSON_IN_STR:
            return b >= 0x20u && b != 0x7Fu;
        case PHASE_JSON_IN_KEY_ESC:
        case PHASE_JSON_IN_STR_ESC:
            return b == '"' || b == '\\' || b == '/' || b == 'n' || b == 'r' || b == 't';
        case PHASE_JSON_EXPECT_COLON:
            return is_ws(b) || b == ':';
        case PHASE_JSON_EXPECT_VALUE:
            return is_ws(b) || b == '"' || b == '-' || is_digit(b) || (b == '{' && fsm->depth < PHASE_JSON_MAX_DEPTH);
        case PHASE_JSON_IN_NUM:
            return is_digit(b) || b == '.' || b == ',' || b == '}' || is_ws(b);
        case PHASE_JSON_EXPECT_COMMA_OR_CLOSE:
            return is_ws(b) || b == ',' || b == '}';
        case PHASE_JSON_DONE:
        case PHASE_JSON_ERROR:
        default:
            return false;
    }
}

bool phase_json_fsm_step(phase_json_fsm_t *fsm, uint8_t b) {
    if (fsm == NULL || !phase_json_fsm_allow_byte(fsm, b)) {
        if (fsm != NULL) fsm->state = PHASE_JSON_ERROR;
        return false;
    }
    switch (fsm->state) {
        case PHASE_JSON_EXPECT_OBJ_OPEN:
            if (b == '{') {
                fsm->depth = 1u;
                fsm->state = PHASE_JSON_EXPECT_KEY_OR_CLOSE;
            }
            break;
        case PHASE_JSON_EXPECT_KEY_OR_CLOSE:
            if (b == '"') fsm->state = PHASE_JSON_IN_KEY;
            else if (b == '}') {
                fsm->depth -= 1u;
                fsm->state = (fsm->depth == 0u) ? PHASE_JSON_DONE : PHASE_JSON_EXPECT_COMMA_OR_CLOSE;
            }
            break;
        case PHASE_JSON_IN_KEY:
            if (b == '\\') fsm->state = PHASE_JSON_IN_KEY_ESC;
            else if (b == '"') fsm->state = PHASE_JSON_EXPECT_COLON;
            break;
        case PHASE_JSON_IN_KEY_ESC:
            fsm->state = PHASE_JSON_IN_KEY;
            break;
        case PHASE_JSON_EXPECT_COLON:
            if (b == ':') fsm->state = PHASE_JSON_EXPECT_VALUE;
            break;
        case PHASE_JSON_EXPECT_VALUE:
            if (b == '"') fsm->state = PHASE_JSON_IN_STR;
            else if (b == '-' || is_digit(b)) fsm->state = PHASE_JSON_IN_NUM;
            else if (b == '{') {
                fsm->depth += 1u;
                fsm->state = PHASE_JSON_EXPECT_KEY_OR_CLOSE;
            }
            break;
        case PHASE_JSON_IN_STR:
            if (b == '\\') fsm->state = PHASE_JSON_IN_STR_ESC;
            else if (b == '"') fsm->state = PHASE_JSON_EXPECT_COMMA_OR_CLOSE;
            break;
        case PHASE_JSON_IN_STR_ESC:
            fsm->state = PHASE_JSON_IN_STR;
            break;
        case PHASE_JSON_IN_NUM:
            if (b == ',') fsm->state = PHASE_JSON_EXPECT_KEY_OR_CLOSE;
            else if (b == '}') {
                fsm->depth -= 1u;
                fsm->state = (fsm->depth == 0u) ? PHASE_JSON_DONE : PHASE_JSON_EXPECT_COMMA_OR_CLOSE;
            } else if (is_ws(b)) {
                fsm->state = PHASE_JSON_EXPECT_COMMA_OR_CLOSE;
            }
            break;
        case PHASE_JSON_EXPECT_COMMA_OR_CLOSE:
            if (b == ',') fsm->state = PHASE_JSON_EXPECT_KEY_OR_CLOSE;
            else if (b == '}') {
                fsm->depth -= 1u;
                fsm->state = (fsm->depth == 0u) ? PHASE_JSON_DONE : PHASE_JSON_EXPECT_COMMA_OR_CLOSE;
            }
            break;
        default:
            fsm->state = PHASE_JSON_ERROR;
            return false;
    }
    return true;
}

static uint64_t g_json_allow_lut[12][4];
static int g_json_lut_ready = 0;

static void ensure_json_allow_lut(void) {
    if (g_json_lut_ready) return;
    for (int st = 0; st < 12; ++st) {
        phase_json_fsm_t tmp;
        tmp.state = (phase_json_state_t)st;
        tmp.depth = 0u;
        for (int w = 0; w < 4; ++w) {
            uint64_t bits = 0ULL;
            for (int bit = 0; bit < 64; ++bit) {
                uint8_t b = (uint8_t)(w * 64 + bit);
                if (phase_json_fsm_allow_byte(&tmp, b)) {
                    bits |= (1ULL << bit);
                }
            }
            g_json_allow_lut[st][w] = bits;
        }
    }
    g_json_lut_ready = 1;
}

void phase_json_fsm_apply_mask(const phase_json_fsm_t *fsm, float *logits_256) {
    if (fsm == NULL || logits_256 == NULL) return;
    int st = (int)fsm->state;
    if (st < 0 || st >= 12) st = (int)PHASE_JSON_ERROR;
    ensure_json_allow_lut();
    uint64_t m0 = g_json_allow_lut[st][0];
    uint64_t m1 = g_json_allow_lut[st][1];
    uint64_t m2 = g_json_allow_lut[st][2];
    uint64_t m3 = g_json_allow_lut[st][3];
    if (st == (int)PHASE_JSON_EXPECT_VALUE && fsm->depth >= PHASE_JSON_MAX_DEPTH) {
        m1 &= ~(1ULL << ('{' - 64));
    }
    const float neg_inf = -1e30f;
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (!((m0 >> i) & 1ULL)) logits_256[i] = neg_inf;
        if (!((m1 >> i) & 1ULL)) logits_256[i + 64u] = neg_inf;
        if (!((m2 >> i) & 1ULL)) logits_256[i + 128u] = neg_inf;
        if (!((m3 >> i) & 1ULL)) logits_256[i + 192u] = neg_inf;
    }
}

void phase_tool_reg_init(phase_tool_registry_t *reg) {
    if (reg == NULL) return;
    memset(reg, 0, sizeof(*reg));
}

bool phase_tool_reg_add(phase_tool_registry_t *reg, const char *name, phase_tool_fn_t fn) {
    if (reg == NULL || name == NULL || fn == NULL || reg->count >= PHASE_TOOL_MAX_REG) return false;
    size_t len = strlen(name);
    if (len == 0u || len >= PHASE_TOOL_MAX_NAME) return false;
    phase_tool_entry_t *e = &reg->entries[reg->count++];
    memcpy(e->name, name, len + 1u);
    e->fn = fn;
    return true;
}

static bool tool_args_has_url_traversal(const char *s) {
    for (const char *p = s; *p != '\0'; ++p) {
        if (p[0] == '%' && p[1] != '\0' && p[2] != '\0') {
            char a = p[1], b = p[2];
            if (a >= 'A' && a <= 'F') a = (char)(a + 32);
            if (b >= 'A' && b <= 'F') b = (char)(b + 32);
            /* Block %2e ('.'), %2f ('/'), %5c ('\\') encoded traversal */
            if ((a == '2' && (b == 'e' || b == 'f')) || (a == '5' && b == 'c')) {
                return true;
            }
        }
    }
    return false;
}

static bool tool_args_has_invisible_spoof(const char *s) {
    const unsigned char *u = (const unsigned char *)s;
    for (size_t i = 0u; u[i] != 0u; ++i) {
        /* 2-byte invisible spoofing marks: U+00AD (soft hyphen), U+034F (combining grapheme joiner) */
        if (u[i + 1u] != 0u &&
            ((u[i] == 0xC2 && u[i + 1] == 0xAD) ||
             (u[i] == 0xCD && u[i + 1] == 0x8F))) {
            return true;
        }
        if (u[i + 1u] != 0u && u[i + 2u] != 0u) {
            /* BiDi overrides/isolates (CVE-2021-42574: U+202A..202E, U+2066..2069) */
            if ((u[i] == 0xE2 && u[i + 1] == 0x80 && (u[i + 2] >= 0xAA && u[i + 2] <= 0xAE)) ||
                (u[i] == 0xE2 && u[i + 1] == 0x81 && (u[i + 2] >= 0xA6 && u[i + 2] <= 0xA9))) {
                return true;
            }
            /* Zero-width / format marks (U+200B..200F), word joiner (U+2060) & BOM (U+FEFF) */
            if ((u[i] == 0xE2 && u[i + 1] == 0x80 && (u[i + 2] >= 0x8B && u[i + 2] <= 0x8F)) ||
                (u[i] == 0xE2 && u[i + 1] == 0x81 && u[i + 2] == 0xA0) ||
                (u[i] == 0xEF && u[i + 1] == 0xBB && u[i + 2] == 0xBF) ||
                /* BiDi Trojan-Source overrides/isolates (CVE-2021-42574): U+202A..202E, U+2066..2069 */
                (u[i] == 0xE2 && u[i + 1] == 0x80 && (u[i + 2] >= 0xAA && u[i + 2] <= 0xAE)) ||
                (u[i] == 0xE2 && u[i + 1] == 0x81 && (u[i + 2] >= 0xA6 && u[i + 2] <= 0xA9))) {
                return true;
            }
            /* Line/paragraph separators, ideographic space, replacement chars (U+2028, U+2029, U+3000, U+FFFC, U+FFFD) */
            if ((u[i] == 0xE2 && u[i + 1] == 0x80 && (u[i + 2] == 0xA8 || u[i + 2] == 0xA9)) ||
                (u[i] == 0xE3 && u[i + 1] == 0x80 && u[i + 2] == 0x80) ||
                (u[i] == 0xEF && u[i + 1] == 0xBF && (u[i + 2] == 0xBC || u[i + 2] == 0xBD))) {
                return true;
            }
            /* Unicode TAG ASCII-smuggling (U+E0001..U+E007F) */
            if (u[i] == 0xF3 && u[i + 1] == 0xA0 && u[i + 3u] != 0u &&
                ((u[i + 2] == 0x80 && u[i + 3] >= 0x81 && u[i + 3] <= 0xBF) ||
                 (u[i + 2] == 0x81 && u[i + 3] >= 0x80 && u[i + 3] <= 0xBF))) {
                return true;
            }
        }
    }
    return false;
}

bool phase_tool_args_safe(const char *args) {
    if (args == NULL) return false;
    if (strstr(args, "..") != NULL) return false;
    if (tool_args_has_url_traversal(args)) return false;
    if (tool_args_has_invisible_spoof(args)) return false;
    for (const unsigned char *p = (const unsigned char *)args; *p != 0u; ++p) {
        unsigned char c = *p;
        if (c < 0x20u || c == 0x7Fu) return false;
        if (c == ';' || c == '|' || c == '&' || c == '`' || c == '$' ||
            c == '<' || c == '>') {
            return false;
        }
    }
    return true;
}

static bool extract_json_str(const char *json, const char *key, char *out, size_t out_cap) {
    char pat[64];
    int pn = snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return false;
    const char *pos = strstr(json, pat);
    if (pos == NULL) return false;
    pos += (size_t)pn;
    size_t i = 0u;
    while (*pos != '\0' && *pos != '"') {
        if (i + 1u >= out_cap) return false;
        out[i++] = *pos++;
    }
    if (*pos != '"') return false;
    out[i] = '\0';
    return true;
}

phase_tool_status_t phase_tool_parse_frame(const char *text, phase_tool_call_t *out_call) {
    static const char *OPEN = "<|tool_call|>";
    static const char *CLOSE = "<|end_tool_call|>";
    if (text == NULL || out_call == NULL) return PHASE_TOOL_BAD_FRAME;
    const char *s = strstr(text, OPEN);
    if (s == NULL) return PHASE_TOOL_BAD_FRAME;
    s += strlen(OPEN);
    const char *e = strstr(s, CLOSE);
    if (e == NULL || e <= s) return PHASE_TOOL_BAD_FRAME;

    size_t jlen = (size_t)(e - s);
    char jbuf[PHASE_TOOL_MAX_ARGS + 128u];
    if (jlen >= sizeof(jbuf)) return PHASE_TOOL_BUF_OVERFLOW;
    memcpy(jbuf, s, jlen);
    jbuf[jlen] = '\0';

    /* Validate JSON framing strictly via FSM */
    phase_json_fsm_t fsm;
    phase_json_fsm_init(&fsm);
    for (size_t i = 0u; i < jlen; ++i) {
        if (!phase_json_fsm_step(&fsm, (uint8_t)jbuf[i])) return PHASE_TOOL_BAD_FRAME;
    }
    if (fsm.state != PHASE_JSON_DONE) return PHASE_TOOL_BAD_FRAME;

    if (!extract_json_str(jbuf, "name", out_call->name, sizeof(out_call->name))) {
        return PHASE_TOOL_BAD_FRAME;
    }
    if (!extract_json_str(jbuf, "args", out_call->args, sizeof(out_call->args))) {
        return PHASE_TOOL_BAD_FRAME;
    }
    return PHASE_TOOL_OK;
}

phase_tool_status_t phase_tool_dispatch(
    const phase_tool_registry_t *reg,
    const phase_tool_call_t *call,
    char *wrapped_out,
    size_t wrapped_cap
) {
    if (reg == NULL || call == NULL || wrapped_out == NULL || wrapped_cap == 0u) {
        return PHASE_TOOL_BAD_FRAME;
    }
    if (!phase_tool_args_safe(call->args)) {
        return PHASE_TOOL_SANDBOX_BLOCKED;
    }
    for (size_t i = 0u; i < reg->count; ++i) {
        if (strcmp(reg->entries[i].name, call->name) == 0) {
            char raw_out[PHASE_TOOL_MAX_OUT];
            raw_out[0] = '\0';
            bool ok = reg->entries[i].fn(call->args, raw_out, sizeof(raw_out));
            int wn = snprintf(
                wrapped_out,
                wrapped_cap,
                "<|tool_result|>{\"ok\":%s,\"output\":\"%s\"}<|end_tool_result|>",
                ok ? "true" : "false",
                raw_out
            );
            if (wn < 0 || (size_t)wn >= wrapped_cap) return PHASE_TOOL_BUF_OVERFLOW;
            return PHASE_TOOL_OK;
        }
    }
    return PHASE_TOOL_NOT_ALLOWED;
}

uint32_t phase_tool_backoff_ms(uint32_t attempt, uint32_t base_ms, uint32_t max_ms) {
    if (attempt >= 20u) return max_ms;
    uint64_t val = (uint64_t)base_ms << attempt;
    return (val > (uint64_t)max_ms) ? max_ms : (uint32_t)val;
}
