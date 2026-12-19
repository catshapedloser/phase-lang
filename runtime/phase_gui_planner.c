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

static const PhaseGuiNode *find_node_by_id(const PhaseGuiTree *tree, uint32_t node_id) {
    if (tree == NULL) return NULL;
    for (uint32_t i = 0u; i < tree->node_count; ++i) {
        if (tree->nodes[i].node_id == node_id) return &tree->nodes[i];
    }
    return NULL;
}

void phase_gui_diff_trees(
    const PhaseGuiTree *pre,
    const PhaseGuiTree *post,
    PhaseGuiTreeDiff *out_diff
) {
    if (out_diff == NULL) return;
    memset(out_diff, 0, sizeof(*out_diff));
    if (pre == NULL && post == NULL) return;
    if (pre == NULL) {
        out_diff->added = post->node_count;
        out_diff->changed = (post->node_count > 0u);
        return;
    }
    if (post == NULL) {
        out_diff->removed = pre->node_count;
        out_diff->changed = (pre->node_count > 0u);
        return;
    }
    uint16_t post_lut[256];
    uint16_t pre_lut[256];
    bool post_lut_ready = false;
    bool pre_lut_ready = false;
    for (uint32_t i = 0u; i < pre->node_count; ++i) {
        const PhaseGuiNode *pn = &pre->nodes[i];
        const PhaseGuiNode *qn = NULL;
        if (i < post->node_count && post->nodes[i].node_id == pn->node_id) {
            qn = &post->nodes[i];
        } else if (post->node_count >= 16u) {
            if (!post_lut_ready) {
                memset(post_lut, 0, sizeof(post_lut));
                for (uint32_t k = 0u; k < post->node_count; ++k) {
                    uint32_t s = (post->nodes[k].node_id * 2654435761u) >> 24u;
                    while (post_lut[s] != 0u) s = (s + 1u) & 255u;
                    post_lut[s] = (uint16_t)(k + 1u);
                }
                post_lut_ready = true;
            }
            uint32_t s = (pn->node_id * 2654435761u) >> 24u;
            while (post_lut[s] != 0u) {
                uint32_t idx = (uint32_t)post_lut[s] - 1u;
                if (post->nodes[idx].node_id == pn->node_id) {
                    qn = &post->nodes[idx];
                    break;
                }
                s = (s + 1u) & 255u;
            }
        } else {
            qn = find_node_by_id(post, pn->node_id);
        }
        if (qn == NULL) {
            out_diff->removed += 1u;
            continue;
        }
        if (pn->rect.x != qn->rect.x || pn->rect.y != qn->rect.y ||
            pn->rect.w != qn->rect.w || pn->rect.h != qn->rect.h) {
            out_diff->moved_or_resized += 1u;
        }
        if (strcmp(pn->label, qn->label) != 0 || strcmp(pn->value, qn->value) != 0) {
            out_diff->text_changed += 1u;
        }
    }
    for (uint32_t i = 0u; i < post->node_count; ++i) {
        const PhaseGuiNode *qn = &post->nodes[i];
        bool found = false;
        if (i < pre->node_count && pre->nodes[i].node_id == qn->node_id) {
            found = true;
        } else if (pre->node_count >= 16u) {
            if (!pre_lut_ready) {
                memset(pre_lut, 0, sizeof(pre_lut));
                for (uint32_t k = 0u; k < pre->node_count; ++k) {
                    uint32_t s = (pre->nodes[k].node_id * 2654435761u) >> 24u;
                    while (pre_lut[s] != 0u) s = (s + 1u) & 255u;
                    pre_lut[s] = (uint16_t)(k + 1u);
                }
                pre_lut_ready = true;
            }
            uint32_t s = (qn->node_id * 2654435761u) >> 24u;
            while (pre_lut[s] != 0u) {
                uint32_t idx = (uint32_t)pre_lut[s] - 1u;
                if (pre->nodes[idx].node_id == qn->node_id) {
                    found = true;
                    break;
                }
                s = (s + 1u) & 255u;
            }
        } else {
            found = (find_node_by_id(pre, qn->node_id) != NULL);
        }
        if (!found) {
            out_diff->added += 1u;
        }
    }
    out_diff->changed = (out_diff->added | out_diff->removed |
                         out_diff->moved_or_resized | out_diff->text_changed) != 0u;
}

bool phase_gui_clamp_target(
    const PhaseGuiTree *tree,
    int32_t *io_x,
    int32_t *io_y,
    const PhaseGuiRect *opt_bounds
) {
    if (tree == NULL || io_x == NULL || io_y == NULL) return false;
    if (tree->viewport_w <= 0 || tree->viewport_h <= 0) return false;
    int32_t x = *io_x;
    int32_t y = *io_y;
    if (opt_bounds != NULL) {
        if (opt_bounds->w <= 0 || opt_bounds->h <= 0) return false;
        if (x < opt_bounds->x || x >= opt_bounds->x + opt_bounds->w ||
            y < opt_bounds->y || y >= opt_bounds->y + opt_bounds->h) {
            return false;
        }
    }
    if (x < 0) x = 0;
    else if (x >= tree->viewport_w) x = tree->viewport_w - 1;
    if (y < 0) y = 0;
    else if (y >= tree->viewport_h) y = tree->viewport_h - 1;
    *io_x = x;
    *io_y = y;
    return true;
}

PhaseGuiSafetyLevel phase_gui_safe_click_target(
    const PhaseGuiTree *tree,
    const PhaseGuiDecision *decision,
    int32_t *io_x,
    int32_t *io_y,
    const PhaseGuiRect *opt_bounds,
    PhaseGuiReasonCode *out_reason
) {
    PhaseGuiSafetyLevel lvl = phase_gui_overlay_shield(tree, decision, out_reason);
    if (lvl != PHASE_GUI_SAFETY_SAFE) {
        return lvl;
    }
    if (!phase_gui_clamp_target(tree, io_x, io_y, opt_bounds)) {
        if (out_reason) *out_reason = PHASE_GUI_REASON_OK;
        return PHASE_GUI_SAFETY_BLOCKED;
    }
    return PHASE_GUI_SAFETY_SAFE;
}
