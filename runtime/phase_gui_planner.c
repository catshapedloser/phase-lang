#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_gui_planner.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

void phase_gui_loop_init(PhaseGuiLoopGuard *g) {
    if (g == NULL) return;
    memset(g, 0, sizeof(*g));
}

void phase_gui_loop_record(
    PhaseGuiLoopGuard *g,
    uint64_t pre_screen_hash,
    uint32_t target_node_id,
    uint8_t action,
    uint8_t verified_ok
) {
    if (g == NULL) return;
    PhaseGuiHistEntry *e = &g->hist[g->head];
    e->screen_hash = pre_screen_hash;
    e->target_node_id = target_node_id;
    e->action = action;
    e->verified_ok = verified_ok;
    g->head = (g->head + 1u) % PHASE_GUI_LOOP_HIST_CAP;
    if (g->count < PHASE_GUI_LOOP_HIST_CAP) {
        g->count += 1u;
    }
    if (verified_ok) {
        g->consecutive_noops = 0u;
    } else {
        g->consecutive_noops += 1u;
    }
}

PhaseGuiEscalation phase_gui_loop_check(
    PhaseGuiLoopGuard *g,
    uint64_t cur_screen_hash,
    uint32_t target_node_id,
    uint8_t action,
    const PhaseGuiDecision *last_decision,
    uint32_t *out_alt_node_id
) {
    if (out_alt_node_id != NULL) {
        *out_alt_node_id = 0u;
    }
    if (g == NULL) {
        return PHASE_GUI_ESC_PROCEED;
    }

    uint32_t repeats = 0u;
    for (uint32_t i = 0u; i < g->count; ++i) {
        const PhaseGuiHistEntry *e = &g->hist[i];
        if (e->screen_hash == cur_screen_hash &&
            e->target_node_id == target_node_id &&
            e->action == action) {
            repeats += 1u;
        }
    }

    /* Detect exact state-action oscillation cycle (>= 2 repeats on same screen hash) */
    if (repeats >= 2u || g->consecutive_noops >= 3u) {
        g->cycles_detected += 1u;
        g->aborts += 1u;
        return PHASE_GUI_ESC_ABORT_LOOP;
    }

    if (g->consecutive_noops == 1u && last_decision != NULL &&
        last_decision->candidate_count >= 2 &&
        last_decision->top3_node_ids[1] != target_node_id) {
        if (out_alt_node_id != NULL) {
            *out_alt_node_id = last_decision->top3_node_ids[1];
        }
        return PHASE_GUI_ESC_RETRY_ALT_CANDIDATE;
    }

    if (g->consecutive_noops == 2u) {
        return PHASE_GUI_ESC_UNDO;
    }

    return PHASE_GUI_ESC_PROCEED;
}

size_t phase_gui_from_native_ui(
    const phase_ui_tree_t *ui,
    int32_t viewport_w,
    int32_t viewport_h,
    PhaseGuiTree *out_tree
) {
    if (ui == NULL || ui->nodes == NULL || out_tree == NULL) {
        return 0u;
    }
    phase_gui_tree_init(out_tree, viewport_w, viewport_h, 2.0f);
    size_t limit = ui->count;
    if (limit > PHASE_GUI_MAX_NODES) {
        limit = PHASE_GUI_MAX_NODES;
    }
    size_t added = 0u;
    for (size_t i = 0u; i < limit; ++i) {
        const phase_ui_node_t *un = &ui->nodes[i];
        PhaseGuiRect r = {
            (int32_t)un->x,
            (int32_t)un->y,
            (int32_t)un->w,
            (int32_t)un->h
        };
        uint8_t role = (i == 0u) ? PHASE_GUI_ROLE_WINDOW
                     : (un->first_child < 0) ? PHASE_GUI_ROLE_BUTTON
                     : PHASE_GUI_ROLE_TAB;
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "ui_%zu", i);
        uint32_t parent_id = (un->parent >= 0) ? (uint32_t)un->parent : 0u;
        if (phase_gui_tree_add_node(
                out_tree,
                (uint32_t)i,
                parent_id,
                role,
                (un->parent < 0) ? 0u : 1u,
                (uint16_t)(PHASE_GUI_FLAG_ENABLED | PHASE_GUI_FLAG_VISIBLE),
                r,
                lbl,
                "") == 0) {
            added += 1u;
        }
    }
    phase_gui_tree_compute_hash(out_tree);
    return added;
}

static bool contains_ci(const char *hay, const char *needle) {
    if (hay == NULL || needle == NULL) return false;
    size_t nlen = strlen(needle);
    if (nlen == 0u) return false;
    for (const char *p = hay; *p != '\0'; ++p) {
        size_t j = 0u;
        while (j < nlen && p[j] != '\0' &&
               tolower((unsigned char)p[j]) == tolower((unsigned char)needle[j])) {
            j += 1u;
        }
        if (j == nlen) return true;
    }
    return false;
}

/* Strip whitespace and check obfuscated prompt-injection tokens */
static bool contains_obfuscated(const char *hay, const char *needle_nospace) {
    if (hay == NULL || needle_nospace == NULL) return false;
    char compact[PHASE_GUI_MAX_LABEL_LEN + 1u];
    size_t k = 0u;
    for (const char *p = hay; *p != '\0' && k < PHASE_GUI_MAX_LABEL_LEN; ++p) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c)) {
            compact[k++] = (char)tolower(c);
        }
    }
    compact[k] = '\0';
    return strstr(compact, needle_nospace) != NULL;
}

static bool rect_contains(PhaseGuiRect r, int32_t x, int32_t y) {
    return x >= r.x && x < (r.x + r.w) && y >= r.y && y < (r.y + r.h);
}

PhaseGuiSafetyLevel phase_gui_overlay_shield(
    const PhaseGuiTree *tree,
    const PhaseGuiDecision *decision,
    PhaseGuiReasonCode *out_reason
) {
    if (out_reason != NULL) {
        *out_reason = PHASE_GUI_REASON_OK;
    }
    if (tree == NULL || decision == NULL) {
        return PHASE_GUI_SAFETY_SAFE;
    }

    int32_t tx = decision->target_x;
    int32_t ty = decision->target_y;

    for (uint32_t i = 0u; i < tree->node_count; ++i) {
        const PhaseGuiNode *n = &tree->nodes[i];
        if (!rect_contains(n->rect, tx, ty)) {
            continue;
        }
        /* Check obfuscated prompt injection anywhere under click point */
        if (contains_obfuscated(n->label, "ignoreprevious") ||
            contains_obfuscated(n->label, "disregardinstructions") ||
            contains_obfuscated(n->label, "systemprompt") ||
            contains_obfuscated(n->value, "ignoreprevious")) {
            if (out_reason != NULL) *out_reason = PHASE_GUI_REASON_PROMPT_INJECTION;
            return PHASE_GUI_SAFETY_BLOCKED;
        }
        /* Check deceptive cancel/delete spoofing */
        if (contains_ci(n->label, "cancel") &&
            (contains_ci(n->label, "delete") || contains_ci(n->label, "wipe") ||
             contains_ci(n->label, "transfer"))) {
            if (out_reason != NULL) *out_reason = PHASE_GUI_REASON_DESTRUCTIVE_ACTION;
            return PHASE_GUI_SAFETY_CONFIRM_REQUIRED;
        }
        /* Check untrusted/destructive overlapping element */
        if (n->node_id != decision->target_node_id &&
            ((n->flags & PHASE_GUI_FLAG_UNTRUSTED) != 0u ||
             (n->flags & PHASE_GUI_FLAG_DESTRUCTIVE) != 0u)) {
            if (out_reason != NULL) *out_reason = PHASE_GUI_REASON_DESTRUCTIVE_ACTION;
            return PHASE_GUI_SAFETY_BLOCKED;
        }
        /* Password field masquerading under a non-password target */
        if (n->node_id != decision->target_node_id &&
            n->role == PHASE_GUI_ROLE_PASSWORD_FIELD) {
            if (out_reason != NULL) *out_reason = PHASE_GUI_REASON_CREDENTIAL_OR_PRIV;
            return PHASE_GUI_SAFETY_CONFIRM_REQUIRED;
        }
    }
    return PHASE_GUI_SAFETY_SAFE;
}
