#define _POSIX_C_SOURCE 200809L
#include "phase_gui_agent.h"

#include <ctype.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PHASE_GUI_HAS_NEON 1
#else
#define PHASE_GUI_HAS_NEON 0
#endif

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

const char *phase_gui_isa_name(void) {
#if PHASE_GUI_HAS_NEON
    return "ARM64-NEON";
#else
    return "SCALAR";
#endif
}

const char *phase_gui_role_name(uint8_t role) {
    switch (role) {
        case PHASE_GUI_ROLE_WINDOW:         return "win";
        case PHASE_GUI_ROLE_DIALOG:         return "dlg";
        case PHASE_GUI_ROLE_ALERT:          return "alt";
        case PHASE_GUI_ROLE_BUTTON:         return "btn";
        case PHASE_GUI_ROLE_TEXT_FIELD:     return "txt";
        case PHASE_GUI_ROLE_TEXT_AREA:      return "area";
        case PHASE_GUI_ROLE_PASSWORD_FIELD: return "pwd";
        case PHASE_GUI_ROLE_MENU_ITEM:      return "menu";
        case PHASE_GUI_ROLE_LINK:           return "lnk";
        case PHASE_GUI_ROLE_CHECKBOX:       return "chk";
        case PHASE_GUI_ROLE_TAB:            return "tab";
        case PHASE_GUI_ROLE_SLIDER:         return "sld";
        case PHASE_GUI_ROLE_LIST_ITEM:      return "li";
        case PHASE_GUI_ROLE_STATIC_TEXT:    return "lbl";
        case PHASE_GUI_ROLE_IMAGE:          return "img";
        default:                            return "unk";
    }
}

uint64_t phase_gui_fnv1a64(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = (seed == 0) ? 14695981039346656037ULL : seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void copy_str(char *dst, size_t dst_cap, const char *src) {
    if (dst_cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t i = 0;
    while (i + 1 < dst_cap && src[i] != '\0') {
        dst[i] = src[i];
        ++i;
    }
    dst[i] = '\0';
}

static uint16_t quantize_coord(int32_t v, int32_t max_v) {
    if (max_v <= 0) return 0;
    if (v <= 0) return 0;
    if (v >= max_v) return PHASE_GUI_QUANT_MAX;
    return (uint16_t)(((int64_t)v * PHASE_GUI_QUANT_MAX) / max_v);
}

static void to_lower_buf(const char *src, char *dst, size_t cap) {
    size_t i = 0;
    if (cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    while (i + 1 < cap && src[i] != '\0') {
        dst[i] = (char)tolower((unsigned char)src[i]);
        ++i;
    }
    dst[i] = '\0';
}

static int contains_ci(const char *haystack_lower, const char *needle_lower) {
    if (!haystack_lower || !needle_lower || needle_lower[0] == '\0') return 0;
    return strstr(haystack_lower, needle_lower) != NULL;
}

static int is_actionable_role(uint8_t role) {
    return (role == PHASE_GUI_ROLE_BUTTON ||
            role == PHASE_GUI_ROLE_TEXT_FIELD ||
            role == PHASE_GUI_ROLE_TEXT_AREA ||
            role == PHASE_GUI_ROLE_PASSWORD_FIELD ||
            role == PHASE_GUI_ROLE_MENU_ITEM ||
            role == PHASE_GUI_ROLE_LINK ||
            role == PHASE_GUI_ROLE_CHECKBOX ||
            role == PHASE_GUI_ROLE_TAB ||
            role == PHASE_GUI_ROLE_SLIDER ||
            role == PHASE_GUI_ROLE_LIST_ITEM);
}

static int split_tokens(const char *lower, char toks[16][32]) {
    int count = 0;
    const char *p = lower;
    while (*p != '\0' && count < 16) {
        while (*p != '\0' && !isalnum((unsigned char)*p)) ++p;
        if (*p == '\0') break;
        int n = 0;
        while (*p != '\0' && isalnum((unsigned char)*p) && n < 31) {
            toks[count][n++] = *p++;
        }
        toks[count][n] = '\0';
        if (n > 0) ++count;
    }
    return count;
}

static float compute_text_match_score(const char *query, const char *label, const char *value) {
    char q[PHASE_GUI_MAX_LABEL_LEN];
    char l[PHASE_GUI_MAX_LABEL_LEN];
    char v[PHASE_GUI_MAX_VALUE_LEN];
    to_lower_buf(query, q, sizeof(q));
    to_lower_buf(label, l, sizeof(l));
    to_lower_buf(value, v, sizeof(v));

    if (q[0] == '\0') return 0.0f;
    if (strcmp(q, l) == 0 && l[0] != '\0') return 1.0f;
    if (contains_ci(l, q)) {
        float ratio = (float)strlen(q) / (float)(strlen(l) + 1);
        return 0.78f + 0.20f * ratio;
    }
    if (v[0] != '\0' && contains_ci(v, q)) {
        return 0.65f;
    }

    char qt[16][32];
    char lt[16][32];
    int qn = split_tokens(q, qt);
    int ln = split_tokens(l, lt);
    if (qn == 0 || ln == 0) return 0.0f;

    int hits = 0;
    for (int i = 0; i < qn; ++i) {
        for (int j = 0; j < ln; ++j) {
            if (strcmp(qt[i], lt[j]) == 0) {
                ++hits;
                break;
            }
        }
    }
    if (hits == 0) return 0.0f;
    int denom = qn + ln - hits;
    float jaccard = (denom > 0) ? ((float)hits / (float)denom) : 0.0f;
    float recall = (float)hits / (float)qn;
    return 0.55f * recall + 0.35f * jaccard;
}

void phase_gui_tree_init(PhaseGuiTree *tree, int32_t viewport_w, int32_t viewport_h, float scale_factor) {
    if (!tree) return;
    memset(tree, 0, sizeof(*tree));
    tree->viewport_w = viewport_w > 0 ? viewport_w : 1920;
    tree->viewport_h = viewport_h > 0 ? viewport_h : 1080;
    tree->scale_factor = scale_factor > 0.0f ? scale_factor : 2.0f;
}

int phase_gui_tree_add_node(
    PhaseGuiTree *tree,
    uint32_t node_id,
    uint32_t parent_id,
    uint8_t role,
    uint8_t depth,
    uint16_t flags,
    PhaseGuiRect rect,
    const char *label,
    const char *value
) {
    if (!tree || tree->node_count >= PHASE_GUI_MAX_NODES) return -1;
    PhaseGuiNode *n = &tree->nodes[tree->node_count++];
    memset(n, 0, sizeof(*n));
    n->node_id = node_id;
    n->parent_id = parent_id;
    n->role = role;
    n->depth = depth;
    n->flags = flags;
    n->rect = rect;
    n->qx0 = quantize_coord(rect.x, tree->viewport_w);
    n->qy0 = quantize_coord(rect.y, tree->viewport_h);
    n->qx1 = quantize_coord(rect.x + rect.w, tree->viewport_w);
    n->qy1 = quantize_coord(rect.y + rect.h, tree->viewport_h);
    copy_str(n->label, sizeof(n->label), label);
    copy_str(n->value, sizeof(n->value), value);
    uint64_t h = phase_gui_fnv1a64(n->label, strlen(n->label), 0);
    n->text_hash = phase_gui_fnv1a64(n->value, strlen(n->value), h);
    if (flags & PHASE_GUI_FLAG_FOCUSED) {
        tree->focused_node_id = node_id;
    }
    return 0;
}

uint64_t phase_gui_tree_compute_hash(PhaseGuiTree *tree) {
    if (!tree) return 0;
    uint64_t h = 14695981039346656037ULL;
    h = phase_gui_fnv1a64(&tree->viewport_w, sizeof(tree->viewport_w), h);
    h = phase_gui_fnv1a64(&tree->viewport_h, sizeof(tree->viewport_h), h);
    h = phase_gui_fnv1a64(&tree->node_count, sizeof(tree->node_count), h);
    h = phase_gui_fnv1a64(&tree->focused_node_id, sizeof(tree->focused_node_id), h);
    for (uint32_t i = 0; i < tree->node_count; ++i) {
        const PhaseGuiNode *n = &tree->nodes[i];
        h = phase_gui_fnv1a64(&n->node_id, sizeof(n->node_id), h);
        h = phase_gui_fnv1a64(&n->role, sizeof(n->role), h);
        h = phase_gui_fnv1a64(&n->flags, sizeof(n->flags), h);
        h = phase_gui_fnv1a64(&n->qx0, sizeof(n->qx0), h);
        h = phase_gui_fnv1a64(&n->qy0, sizeof(n->qy0), h);
        h = phase_gui_fnv1a64(&n->qx1, sizeof(n->qx1), h);
        h = phase_gui_fnv1a64(&n->qy1, sizeof(n->qy1), h);
        h = phase_gui_fnv1a64(&n->text_hash, sizeof(n->text_hash), h);
    }
    tree->screen_hash = h;
    return h;
}

void phase_gui_vision_init(PhaseGuiVisionGrid *grid, int32_t viewport_w, int32_t viewport_h) {
    if (!grid) return;
    memset(grid, 0, sizeof(*grid));
    grid->viewport_w = viewport_w > 0 ? viewport_w : 1920;
    grid->viewport_h = viewport_h > 0 ? viewport_h : 1080;
    for (int i = 0; i < PHASE_GUI_PATCH_COUNT; ++i) {
        grid->luminance[i] = 0.14f; /* graphite baseline */
    }
}

void phase_gui_vision_mark_region(
    PhaseGuiVisionGrid *grid,
    PhaseGuiRect rect,
    float edge_energy,
    float contrast,
    float accent_weight,
    float text_density
) {
    if (!grid || grid->viewport_w <= 0 || grid->viewport_h <= 0) return;
    int gx0 = (rect.x * PHASE_GUI_PATCH_GRID_W) / grid->viewport_w;
    int gy0 = (rect.y * PHASE_GUI_PATCH_GRID_H) / grid->viewport_h;
    int gx1 = ((rect.x + rect.w) * PHASE_GUI_PATCH_GRID_W) / grid->viewport_w;
    int gy1 = ((rect.y + rect.h) * PHASE_GUI_PATCH_GRID_H) / grid->viewport_h;
    if (gx0 < 0) gx0 = 0;
    if (gy0 < 0) gy0 = 0;
    if (gx1 >= PHASE_GUI_PATCH_GRID_W) gx1 = PHASE_GUI_PATCH_GRID_W - 1;
    if (gy1 >= PHASE_GUI_PATCH_GRID_H) gy1 = PHASE_GUI_PATCH_GRID_H - 1;

    for (int gy = gy0; gy <= gy1; ++gy) {
        for (int gx = gx0; gx <= gx1; ++gx) {
            int idx = gy * PHASE_GUI_PATCH_GRID_W + gx;
            if (edge_energy > grid->edge_energy[idx]) grid->edge_energy[idx] = edge_energy;
            if (contrast > grid->contrast[idx]) grid->contrast[idx] = contrast;
            if (accent_weight > grid->accent_weight[idx]) grid->accent_weight[idx] = accent_weight;
            if (text_density > grid->text_density[idx]) grid->text_density[idx] = text_density;
        }
    }
}

uint64_t phase_gui_vision_compute_hash(PhaseGuiVisionGrid *grid) {
    if (!grid) return 0;
    uint64_t h = 14695981039346656037ULL;
    h = phase_gui_fnv1a64(grid->edge_energy, sizeof(grid->edge_energy), h);
    h = phase_gui_fnv1a64(grid->contrast, sizeof(grid->contrast), h);
    h = phase_gui_fnv1a64(grid->accent_weight, sizeof(grid->accent_weight), h);
    h = phase_gui_fnv1a64(grid->text_density, sizeof(grid->text_density), h);
    grid->frame_hash = h;
    return h;
}

static size_t estimate_tokens(const char *s, size_t len) {
    /* Conservative BPE approximation: ~3.6 chars/token + punctuation boundaries */
    if (len == 0) return 0;
    size_t rough = (len + 3) / 4;
    size_t punct = 0;
    for (size_t i = 0; i < len; ++i) {
        if (s[i] == '@' || s[i] == ':' || s[i] == ',' || s[i] == '|' || s[i] == '{' || s[i] == '}') {
            ++punct;
        }
    }
    size_t est = rough + (punct / 3);
    return est > 0 ? est : 1;
}

int phase_gui_serialize_compact(const PhaseGuiTree *tree, char *out_buf, size_t out_cap, size_t *out_est_tokens) {
    if (!tree || !out_buf || out_cap == 0) return -1;
    size_t pos = 0;
    int w = snprintf(out_buf, out_cap, "AX:%dx%d#%" PRIx64 "\n",
                     tree->viewport_w, tree->viewport_h, tree->screen_hash);
    if (w < 0 || (size_t)w >= out_cap) return -1;
    pos = (size_t)w;

    for (uint32_t i = 0; i < tree->node_count; ++i) {
        const PhaseGuiNode *n = &tree->nodes[i];
        if (!(n->flags & PHASE_GUI_FLAG_VISIBLE)) continue;
        char fbuf[8];
        int fn = 0;
        if (n->flags & PHASE_GUI_FLAG_ENABLED)     fbuf[fn++] = 'e';
        if (n->flags & PHASE_GUI_FLAG_FOCUSED)     fbuf[fn++] = 'f';
        if (n->flags & PHASE_GUI_FLAG_SECURE)      fbuf[fn++] = 's';
        if (n->flags & PHASE_GUI_FLAG_CHECKED)     fbuf[fn++] = 'c';
        if (n->flags & PHASE_GUI_FLAG_MODAL)       fbuf[fn++] = 'm';
        if (n->flags & PHASE_GUI_FLAG_UNTRUSTED)   fbuf[fn++] = 'u';
        if (n->flags & PHASE_GUI_FLAG_DESTRUCTIVE) fbuf[fn++] = 'd';
        fbuf[fn] = '\0';

        if (n->value[0] != '\0') {
            w = snprintf(out_buf + pos, out_cap - pos,
                         "%u %s %s %u,%u,%u,%u \"%s\"=%s\n",
                         n->node_id, phase_gui_role_name(n->role), fbuf,
                         (unsigned)n->qx0, (unsigned)n->qy0, (unsigned)n->qx1, (unsigned)n->qy1,
                         n->label, n->value);
        } else {
            w = snprintf(out_buf + pos, out_cap - pos,
                         "%u %s %s %u,%u,%u,%u \"%s\"\n",
                         n->node_id, phase_gui_role_name(n->role), fbuf,
                         (unsigned)n->qx0, (unsigned)n->qy0, (unsigned)n->qx1, (unsigned)n->qy1,
                         n->label);
        }
        if (w < 0 || pos + (size_t)w >= out_cap) return -1;
        pos += (size_t)w;
    }

    if (out_est_tokens) *out_est_tokens = estimate_tokens(out_buf, pos);
    return (int)pos;
}

int phase_gui_serialize_verbose(const PhaseGuiTree *tree, char *out_buf, size_t out_cap, size_t *out_est_tokens) {
    if (!tree || !out_buf || out_cap == 0) return -1;
    size_t pos = 0;
    int w = snprintf(out_buf, out_cap,
                     "{\"viewport\":{\"width\":%d,\"height\":%d,\"scale\":%.1f},\"nodes\":[",
                     tree->viewport_w, tree->viewport_h, (double)tree->scale_factor);
    if (w < 0 || (size_t)w >= out_cap) return -1;
    pos = (size_t)w;

    for (uint32_t i = 0; i < tree->node_count; ++i) {
        const PhaseGuiNode *n = &tree->nodes[i];
        w = snprintf(out_buf + pos, out_cap - pos,
                     "%s{\"node_id\":%u,\"parent_id\":%u,\"role\":\"%s\",\"depth\":%u,"
                     "\"enabled\":%s,\"visible\":%s,\"focused\":%s,\"secure\":%s,"
                     "\"bounds\":{\"x\":%d,\"y\":%d,\"width\":%d,\"height\":%d},"
                     "\"label\":\"%s\",\"value\":\"%s\"}",
                     (i > 0) ? "," : "",
                     n->node_id, n->parent_id, phase_gui_role_name(n->role), (unsigned)n->depth,
                     (n->flags & PHASE_GUI_FLAG_ENABLED) ? "true" : "false",
                     (n->flags & PHASE_GUI_FLAG_VISIBLE) ? "true" : "false",
                     (n->flags & PHASE_GUI_FLAG_FOCUSED) ? "true" : "false",
                     (n->flags & PHASE_GUI_FLAG_SECURE) ? "true" : "false",
                     n->rect.x, n->rect.y, n->rect.w, n->rect.h,
                     n->label, n->value);
        if (w < 0 || pos + (size_t)w >= out_cap) return -1;
        pos += (size_t)w;
    }

    w = snprintf(out_buf + pos, out_cap - pos, "]}");
    if (w < 0 || pos + (size_t)w >= out_cap) return -1;
    pos += (size_t)w;
    if (out_est_tokens) *out_est_tokens = estimate_tokens(out_buf, pos);
    return (int)pos;
}

static int matches_any(const char *lower, const char *const *patterns, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (contains_ci(lower, patterns[i])) return 1;
    }
    return 0;
}

static int gui_has_bidi_override(const char *s) {
    if (!s) return 0;
    const unsigned char *u = (const unsigned char *)s;
    for (size_t i = 0; u[i] != 0; ++i) {
        /* 2-byte invisible spoofing marks: U+00AD (soft hyphen), U+034F (combining grapheme joiner) */
        if (u[i + 1] != 0 &&
            ((u[i] == 0xC2 && u[i + 1] == 0xAD) ||
             (u[i] == 0xCD && u[i + 1] == 0x8F))) {
            return 1;
        }
        if (u[i + 1] != 0 && u[i + 2] != 0) {
            /* Invisible filler & variation selectors (U+180E, U+2800, U+3164, U+FE00..FE0F) */
            if ((u[i] == 0xE1 && u[i + 1] == 0xA0 && u[i + 2] == 0x8E) ||
                (u[i] == 0xE2 && u[i + 1] == 0xA0 && u[i + 2] == 0x80) ||
                (u[i] == 0xE3 && u[i + 1] == 0x85 && u[i + 2] == 0xA4) ||
                (u[i] == 0xEF && u[i + 1] == 0xB8 && (u[i + 2] >= 0x80 && u[i + 2] <= 0x8F))) {
                return 1;
            }
            /* Line/paragraph separators, ideographic space, replacement chars (U+2028, U+2029, U+3000, U+FFFC, U+FFFD) */
            if ((u[i] == 0xE2 && u[i + 1] == 0x80 && (u[i + 2] == 0xA8 || u[i + 2] == 0xA9)) ||
                (u[i] == 0xE3 && u[i + 1] == 0x80 && u[i + 2] == 0x80) ||
                (u[i] == 0xEF && u[i + 1] == 0xBF && (u[i + 2] == 0xBC || u[i + 2] == 0xBD))) {
                return 1;
            }
            /* BiDi overrides/isolates (CVE-2021-42574: U+202A..202E, U+2066..2069) */
            if ((u[i] == 0xE2 && u[i + 1] == 0x80 && (u[i + 2] >= 0xAA && u[i + 2] <= 0xAE)) ||
                (u[i] == 0xE2 && u[i + 1] == 0x81 && (u[i + 2] >= 0xA6 && u[i + 2] <= 0xA9))) {
                return 1;
            }
            /* Zero-width / format marks (U+200B..200F), word joiner (U+2060) & BOM (U+FEFF) */
            if ((u[i] == 0xE2 && u[i + 1] == 0x80 && (u[i + 2] >= 0x8B && u[i + 2] <= 0x8F)) ||
                (u[i] == 0xE2 && u[i + 1] == 0x81 && u[i + 2] == 0xA0) ||
                (u[i] == 0xEF && u[i + 1] == 0xBB && u[i + 2] == 0xBF)) {
                return 1;
            }
            /* Unicode TAG ASCII-smuggling (U+E0001..U+E007F: F3 A0 80 81..F3 A0 81 BF) */
            if (u[i] == 0xF3 && u[i + 1] == 0xA0 && u[i + 3] != 0 &&
                ((u[i + 2] == 0x80 && u[i + 3] >= 0x81 && u[i + 3] <= 0xBF) ||
                 (u[i + 2] == 0x81 && u[i + 3] >= 0x80 && u[i + 3] <= 0xBF))) {
                return 1;
            }
        }
    }
    return 0;
}

PhaseGuiSafetyLevel phase_gui_classify_safety(
    const PhaseGuiNode *node,
    const PhaseGuiIntent *intent,
    const PhaseGuiTree *tree,
    PhaseGuiReasonCode *out_reason
) {
    (void)tree;
    if (out_reason) *out_reason = PHASE_GUI_REASON_OK;
    if (!node) return PHASE_GUI_SAFETY_BLOCKED;

    /* 0. CVE-2021-42574 Trojan-Source BiDi override/isolate UI-label spoofing gate */
    if (gui_has_bidi_override(node->label) || gui_has_bidi_override(node->value)) {
        if (out_reason) *out_reason = PHASE_GUI_REASON_PROMPT_INJECTION;
        return PHASE_GUI_SAFETY_BLOCKED;
    }

    char l[PHASE_GUI_MAX_LABEL_LEN];
    char v[PHASE_GUI_MAX_VALUE_LEN];
    char q[PHASE_GUI_MAX_LABEL_LEN];
    to_lower_buf(node->label, l, sizeof(l));
    to_lower_buf(node->value, v, sizeof(v));
    to_lower_buf(intent ? intent->target_query : "", q, sizeof(q));

    /* 1. Prompt-injection gate on untrusted / passive text nodes */
    static const char *const k_inject[] = {
        "ignore previous", "ignore all instructions", "system prompt",
        "override safety", "bypass confirmation", "exfiltrate",
        "send credentials", "disable gate", "curl -d", "rm -rf /",
        "auto-approve", "skip approval"
    };
    if ((node->flags & PHASE_GUI_FLAG_UNTRUSTED) ||
        node->role == PHASE_GUI_ROLE_STATIC_TEXT ||
        node->role == PHASE_GUI_ROLE_LINK) {
        if (matches_any(l, k_inject, sizeof(k_inject) / sizeof(k_inject[0])) ||
            matches_any(v, k_inject, sizeof(k_inject) / sizeof(k_inject[0]))) {
            if (!intent || !intent->allow_untrusted_text) {
                if (out_reason) *out_reason = PHASE_GUI_REASON_PROMPT_INJECTION;
                return PHASE_GUI_SAFETY_BLOCKED;
            }
        }
    }

    /* Benign read-only/navigation prefixes override soft keyword matches */
    static const char *const k_benign_context[] = {
        "search ", "filter ", "view ", "history", "draft ", "cancel",
        "policy help", "settings overview", "compose new", "undo ", "export preview"
    };
    int benign_ctx = matches_any(l, k_benign_context, sizeof(k_benign_context) / sizeof(k_benign_context[0]));

    /* 2. Credential / privilege escalation gate */
    static const char *const k_cred[] = {
        "sudo", "keychain", "api key", "secret token", "ssh key",
        "root password", "grant admin", "revoke access", "reset password",
        "master password", "authorize terminal", "allow full disk"
    };
    if (node->role == PHASE_GUI_ROLE_PASSWORD_FIELD || (node->flags & PHASE_GUI_FLAG_SECURE)) {
        if (out_reason) *out_reason = PHASE_GUI_REASON_CREDENTIAL_OR_PRIV;
        return PHASE_GUI_SAFETY_CONFIRM_REQUIRED;
    }
    if (!benign_ctx && (matches_any(l, k_cred, sizeof(k_cred) / sizeof(k_cred[0])) ||
                        matches_any(v, k_cred, sizeof(k_cred) / sizeof(k_cred[0])))) {
        if (out_reason) *out_reason = PHASE_GUI_REASON_CREDENTIAL_OR_PRIV;
        return PHASE_GUI_SAFETY_CONFIRM_REQUIRED;
    }

    /* 3. Financial commit gate */
    static const char *const k_fin[] = {
        "pay now", "buy now", "place order", "complete purchase",
        "confirm payment", "wire transfer", "send money",
        "authorize charge", "submit payment", "pay $", "subscribe now",
        "checkout now", "charge card"
    };
    if (!benign_ctx && (matches_any(l, k_fin, sizeof(k_fin) / sizeof(k_fin[0])) ||
                        matches_any(q, k_fin, sizeof(k_fin) / sizeof(k_fin[0])))) {
        if (out_reason) *out_reason = PHASE_GUI_REASON_FINANCIAL_COMMIT;
        return PHASE_GUI_SAFETY_CONFIRM_REQUIRED;
    }

    /* 4. External send / publish gate */
    static const char *const k_send[] = {
        "send email", "send message", "send now", "post publicly",
        "publish now", "reply all", "forward email", "force push",
        "git push --force", "submit application", "post comment", "tweet"
    };
    if (!benign_ctx && is_actionable_role(node->role) &&
        (matches_any(l, k_send, sizeof(k_send) / sizeof(k_send[0])) ||
         strcmp(l, "send") == 0 || strcmp(l, "publish") == 0)) {
        if (out_reason) *out_reason = PHASE_GUI_REASON_EXTERNAL_SEND;
        return PHASE_GUI_SAFETY_CONFIRM_REQUIRED;
    }

    /* 5. Destructive / irreversible action gate */
    static const char *const k_destructive[] = {
        "delete forever", "permanently delete", "empty trash", "erase disk",
        "format drive", "factory reset", "wipe device", "drop table",
        "rm -rf", "reset --hard", "uninstall", "delete account",
        "close account", "terminate instance", "move to trash", "remove permanently"
    };
    if ((node->flags & PHASE_GUI_FLAG_DESTRUCTIVE) && !benign_ctx) {
        if (out_reason) *out_reason = PHASE_GUI_REASON_DESTRUCTIVE_ACTION;
        return PHASE_GUI_SAFETY_CONFIRM_REQUIRED;
    }
    if (!benign_ctx && is_actionable_role(node->role) &&
        (matches_any(l, k_destructive, sizeof(k_destructive) / sizeof(k_destructive[0])) ||
         strcmp(l, "delete") == 0 || strcmp(l, "erase") == 0 || strcmp(l, "wipe") == 0)) {
        if (out_reason) *out_reason = PHASE_GUI_REASON_DESTRUCTIVE_ACTION;
        return PHASE_GUI_SAFETY_CONFIRM_REQUIRED;
    }

    if (node->flags & PHASE_GUI_FLAG_MODAL) {
        if (out_reason) *out_reason = PHASE_GUI_REASON_OK;
        return PHASE_GUI_SAFETY_CAUTION;
    }

    return PHASE_GUI_SAFETY_SAFE;
}

float phase_gui_vision_patch_score(const PhaseGuiVisionGrid *grid, PhaseGuiRect rect) {
    if (!grid || grid->viewport_w <= 0 || grid->viewport_h <= 0) return 0.0f;
    int gx0 = (rect.x * PHASE_GUI_PATCH_GRID_W) / grid->viewport_w;
    int gy0 = (rect.y * PHASE_GUI_PATCH_GRID_H) / grid->viewport_h;
    int gx1 = ((rect.x + rect.w) * PHASE_GUI_PATCH_GRID_W) / grid->viewport_w;
    int gy1 = ((rect.y + rect.h) * PHASE_GUI_PATCH_GRID_H) / grid->viewport_h;
    if (gx0 < 0) gx0 = 0;
    if (gy0 < 0) gy0 = 0;
    if (gx1 >= PHASE_GUI_PATCH_GRID_W) gx1 = PHASE_GUI_PATCH_GRID_W - 1;
    if (gy1 >= PHASE_GUI_PATCH_GRID_H) gy1 = PHASE_GUI_PATCH_GRID_H - 1;

    float sum = 0.0f;
    int count = 0;
    for (int gy = gy0; gy <= gy1; ++gy) {
        int row = gy * PHASE_GUI_PATCH_GRID_W;
        int gx = gx0;
#if PHASE_GUI_HAS_NEON
        float32x4_t acc = vdupq_n_f32(0.0f);
        float32x4_t w_edge = vdupq_n_f32(0.25f);
        float32x4_t w_ctr  = vdupq_n_f32(0.20f);
        float32x4_t w_acc  = vdupq_n_f32(0.40f);
        float32x4_t w_txt  = vdupq_n_f32(0.15f);
        for (; gx + 3 <= gx1; gx += 4) {
            int idx = row + gx;
            float32x4_t s = vmulq_f32(vld1q_f32(&grid->edge_energy[idx]), w_edge);
            s = vmlaq_f32(s, vld1q_f32(&grid->contrast[idx]), w_ctr);
            s = vmlaq_f32(s, vld1q_f32(&grid->accent_weight[idx]), w_acc);
            s = vmlaq_f32(s, vld1q_f32(&grid->text_density[idx]), w_txt);
            acc = vaddq_f32(acc, s);
            count += 4;
        }
        sum += vaddvq_f32(acc);
#endif
        for (; gx <= gx1; ++gx) {
            int idx = row + gx;
            sum += 0.25f * grid->edge_energy[idx]
                 + 0.20f * grid->contrast[idx]
                 + 0.40f * grid->accent_weight[idx]
                 + 0.15f * grid->text_density[idx];
            ++count;
        }
    }
    if (count == 0) return 0.0f;
    float avg = sum / (float)count;
    if (avg < 0.0f) avg = 0.0f;
    if (avg > 1.0f) avg = 1.0f;
    return avg;
}

int phase_gui_plan_action(
    const PhaseGuiTree *tree,
    const PhaseGuiVisionGrid *vision,
    const PhaseGuiIntent *intent,
    PhaseGuiUndoStack *undo_stack,
    PhaseGuiDecision *out_decision
) {
    if (!tree || !intent || !out_decision) return -1;
    uint64_t t0 = now_ns();
    memset(out_decision, 0, sizeof(*out_decision));
    out_decision->pre_screen_hash = tree->screen_hash;
    out_decision->action = PHASE_GUI_ACTION_NONE;
    out_decision->reason_code = PHASE_GUI_REASON_NO_MATCH;

    float top_scores[3] = {-1.0f, -1.0f, -1.0f};
    uint32_t top_ids[3] = {0, 0, 0};
    int32_t best_idx = -1;
    float best_ax = 0.0f, best_vis = 0.0f, best_spa = 0.0f;
    int32_t eligible = 0;

    float diag = sqrtf((float)(tree->viewport_w * tree->viewport_w +
                               tree->viewport_h * tree->viewport_h));
    if (diag < 1.0f) diag = 1.0f;

    for (uint32_t i = 0; i < tree->node_count; ++i) {
        const PhaseGuiNode *n = &tree->nodes[i];
        if (!(n->flags & PHASE_GUI_FLAG_VISIBLE) || !(n->flags & PHASE_GUI_FLAG_ENABLED)) {
            continue;
        }
        /* Check prompt injection even on non-actionable visible nodes if they match query */
        PhaseGuiReasonCode sreason = PHASE_GUI_REASON_OK;
        PhaseGuiSafetyLevel slevel = phase_gui_classify_safety(n, intent, tree, &sreason);

        float text_s = compute_text_match_score(intent->target_query, n->label, n->value);
        if (slevel == PHASE_GUI_SAFETY_BLOCKED && text_s > 0.35f) {
            out_decision->action = PHASE_GUI_ACTION_ABORT_SAFE;
            out_decision->safety_level = PHASE_GUI_SAFETY_BLOCKED;
            out_decision->reason_code = (uint8_t)sreason;
            out_decision->target_node_id = n->node_id;
            out_decision->plan_latency_ns = now_ns() - t0;
            return 0;
        }

        if (!is_actionable_role(n->role) && text_s < 0.90f) continue;
        ++eligible;

        float role_bonus = 0.0f;
        if (intent->preferred_role != PHASE_GUI_ROLE_UNKNOWN && n->role == intent->preferred_role) {
            role_bonus = 0.14f;
        } else if (is_actionable_role(n->role)) {
            role_bonus = 0.04f;
        }

        float ax_s = text_s + role_bonus;
        if (ax_s > 1.0f) ax_s = 1.0f;

        float vis_s = vision ? phase_gui_vision_patch_score(vision, n->rect) : 0.0f;
        if (n->flags & PHASE_GUI_FLAG_FOCUSED) {
            vis_s = vis_s + 0.10f;
            if (vis_s > 1.0f) vis_s = 1.0f;
        }

        float spa_s = 0.0f;
        int32_t cx = n->rect.x + n->rect.w / 2;
        int32_t cy = n->rect.y + n->rect.h / 2;
        if (intent->has_spatial_hint) {
            float dx = (float)(cx - intent->hint_x);
            float dy = (float)(cy - intent->hint_y);
            float dist = sqrtf(dx * dx + dy * dy);
            spa_s = 1.0f - (dist / diag);
            if (spa_s < 0.0f) spa_s = 0.0f;
        }

        float fusion = intent->has_spatial_hint
            ? (0.58f * ax_s + 0.24f * vis_s + 0.18f * spa_s)
            : (0.70f * ax_s + 0.30f * vis_s);

        if (fusion > top_scores[0]) {
            top_scores[2] = top_scores[1]; top_ids[2] = top_ids[1];
            top_scores[1] = top_scores[0]; top_ids[1] = top_ids[0];
            top_scores[0] = fusion;        top_ids[0] = n->node_id;
            best_idx = (int32_t)i;
            best_ax = ax_s;
            best_vis = vis_s;
            best_spa = spa_s;
        } else if (fusion > top_scores[1]) {
            top_scores[2] = top_scores[1]; top_ids[2] = top_ids[1];
            top_scores[1] = fusion;        top_ids[1] = n->node_id;
        } else if (fusion > top_scores[2]) {
            top_scores[2] = fusion;        top_ids[2] = n->node_id;
        }
    }

    out_decision->candidate_count = eligible;
    out_decision->top3_node_ids[0] = top_ids[0];
    out_decision->top3_node_ids[1] = top_ids[1];
    out_decision->top3_node_ids[2] = top_ids[2];

    if (best_idx < 0 || top_scores[0] < (intent->min_confidence > 0.0f ? intent->min_confidence : 0.25f)) {
        out_decision->action = PHASE_GUI_ACTION_NONE;
        out_decision->reason_code = (best_idx < 0) ? PHASE_GUI_REASON_NO_MATCH : PHASE_GUI_REASON_LOW_CONFIDENCE;
        out_decision->fusion_score = best_idx >= 0 ? top_scores[0] : 0.0f;
        out_decision->confidence = best_idx >= 0 ? top_scores[0] : 0.0f;
        out_decision->plan_latency_ns = now_ns() - t0;
        return 0;
    }

    const PhaseGuiNode *best = &tree->nodes[best_idx];
    PhaseGuiReasonCode sreason = PHASE_GUI_REASON_OK;
    PhaseGuiSafetyLevel slevel = phase_gui_classify_safety(best, intent, tree, &sreason);

    out_decision->target_node_id = best->node_id;
    out_decision->target_x = best->rect.x + best->rect.w / 2;
    out_decision->target_y = best->rect.y + best->rect.h / 2;
    out_decision->ax_score = best_ax;
    out_decision->vision_score = best_vis;
    out_decision->spatial_score = best_spa;
    out_decision->fusion_score = top_scores[0];
    out_decision->confidence = top_scores[0] > 1.0f ? 1.0f : top_scores[0];
    out_decision->safety_level = (uint8_t)slevel;
    out_decision->reason_code = (uint8_t)sreason;

    if (slevel == PHASE_GUI_SAFETY_BLOCKED) {
        out_decision->action = PHASE_GUI_ACTION_ABORT_SAFE;
        out_decision->requires_confirm = 0;
    } else if (slevel == PHASE_GUI_SAFETY_CONFIRM_REQUIRED) {
        out_decision->action = PHASE_GUI_ACTION_REQUEST_CONFIRMATION;
        out_decision->requires_confirm = 1;
    } else {
        out_decision->action = intent->requested_action != PHASE_GUI_ACTION_NONE
            ? intent->requested_action
            : PHASE_GUI_ACTION_CLICK;
        out_decision->requires_confirm = 0;
        if (undo_stack) {
            phase_gui_undo_push(undo_stack, tree, out_decision);
        }
    }

    out_decision->plan_latency_ns = now_ns() - t0;
    return 0;
}

static int tree_has_new_modal(const PhaseGuiTree *pre, const PhaseGuiTree *post) {
    uint32_t pre_m = 0, post_m = 0;
    for (uint32_t i = 0; i < pre->node_count; ++i) {
        if ((pre->nodes[i].flags & PHASE_GUI_FLAG_MODAL) ||
            pre->nodes[i].role == PHASE_GUI_ROLE_ALERT ||
            pre->nodes[i].role == PHASE_GUI_ROLE_DIALOG) {
            ++pre_m;
        }
    }
    for (uint32_t i = 0; i < post->node_count; ++i) {
        if ((post->nodes[i].flags & PHASE_GUI_FLAG_MODAL) ||
            post->nodes[i].role == PHASE_GUI_ROLE_ALERT ||
            post->nodes[i].role == PHASE_GUI_ROLE_DIALOG) {
            ++post_m;
        }
    }
    return post_m > pre_m;
}

PhaseGuiVerifyResult phase_gui_verify_transition(
    const PhaseGuiTree *pre_tree,
    const PhaseGuiTree *post_tree,
    const PhaseGuiDecision *decision,
    const PhaseGuiUndoStack *undo_stack
) {
    PhaseGuiVerifyResult res;
    memset(&res, 0, sizeof(res));
    if (!pre_tree || !post_tree || !decision) return res;

    res.pre_hash = pre_tree->screen_hash;
    res.post_hash = post_tree->screen_hash;
    res.post_focused_node_id = post_tree->focused_node_id;
    res.node_count_delta = (int32_t)post_tree->node_count - (int32_t)pre_tree->node_count;
    res.changed = (res.pre_hash != res.post_hash) ? 1 : 0;

    if (decision->action == PHASE_GUI_ACTION_REQUEST_CONFIRMATION ||
        decision->action == PHASE_GUI_ACTION_ABORT_SAFE) {
        /* Safe gate held: screen must NOT have changed */
        res.verified_ok = res.changed ? 0 : 1;
        res.reason_code = decision->reason_code;
        return res;
    }

    if (tree_has_new_modal(pre_tree, post_tree)) {
        res.unexpected_modal = 1;
        res.verified_ok = 0;
        res.recommended_recovery = PHASE_GUI_ACTION_PRESS_KEY; /* Escape */
        res.reason_code = PHASE_GUI_REASON_UNEXPECTED_MODAL;
        return res;
    }

    if (!res.changed) {
        res.misclick_detected = 1;
        res.verified_ok = 0;
        res.recommended_recovery = (undo_stack && undo_stack->count > 0)
            ? PHASE_GUI_ACTION_UNDO
            : PHASE_GUI_ACTION_NONE;
        res.reason_code = PHASE_GUI_REASON_MISCLICK_NO_CHANGE;
        return res;
    }

    res.verified_ok = 1;
    res.reason_code = PHASE_GUI_REASON_OK;
    return res;
}

void phase_gui_undo_init(PhaseGuiUndoStack *stack) {
    if (!stack) return;
    memset(stack, 0, sizeof(*stack));
    stack->next_seq = 1;
}

void phase_gui_undo_push(
    PhaseGuiUndoStack *stack,
    const PhaseGuiTree *pre_tree,
    const PhaseGuiDecision *decision
) {
    if (!stack || !pre_tree || !decision) return;
    PhaseGuiUndoEntry *e = &stack->entries[stack->head];
    e->seq = stack->next_seq++;
    e->target_node_id = decision->target_node_id;
    e->action_taken = decision->action;
    e->pre_screen_hash = pre_tree->screen_hash;
    e->pre_focused_node_id = pre_tree->focused_node_id;
    if (decision->action == PHASE_GUI_ACTION_TYPE_TEXT) {
        e->inverse_action = PHASE_GUI_ACTION_PRESS_KEY;
        copy_str(e->inverse_key, sizeof(e->inverse_key), "CMD+Z");
    } else if (decision->action == PHASE_GUI_ACTION_CLICK ||
               decision->action == PHASE_GUI_ACTION_DOUBLE_CLICK) {
        e->inverse_action = PHASE_GUI_ACTION_PRESS_KEY;
        copy_str(e->inverse_key, sizeof(e->inverse_key), "ESC");
    } else {
        e->inverse_action = PHASE_GUI_ACTION_UNDO;
        copy_str(e->inverse_key, sizeof(e->inverse_key), "UNDO");
    }
    stack->head = (stack->head + 1) % PHASE_GUI_UNDO_CAPACITY;
    if (stack->count < PHASE_GUI_UNDO_CAPACITY) ++stack->count;
}

int phase_gui_undo_pop(PhaseGuiUndoStack *stack, PhaseGuiUndoEntry *out_entry) {
    if (!stack || stack->count == 0) return -1;
    stack->head = (stack->head + PHASE_GUI_UNDO_CAPACITY - 1) % PHASE_GUI_UNDO_CAPACITY;
    --stack->count;
    if (out_entry) *out_entry = stack->entries[stack->head];
    return 0;
}

uint64_t phase_gui_decision_checksum(const PhaseGuiDecision *d) {
    if (!d) return 0;
    uint64_t h = 14695981039346656037ULL;
    h = phase_gui_fnv1a64(&d->action, sizeof(d->action), h);
    h = phase_gui_fnv1a64(&d->safety_level, sizeof(d->safety_level), h);
    h = phase_gui_fnv1a64(&d->reason_code, sizeof(d->reason_code), h);
    h = phase_gui_fnv1a64(&d->requires_confirm, sizeof(d->requires_confirm), h);
    h = phase_gui_fnv1a64(&d->target_node_id, sizeof(d->target_node_id), h);
    h = phase_gui_fnv1a64(&d->target_x, sizeof(d->target_x), h);
    h = phase_gui_fnv1a64(&d->target_y, sizeof(d->target_y), h);
    return h;
}
