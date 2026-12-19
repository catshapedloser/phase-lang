#ifndef PHASE_GUI_PLANNER_H
#define PHASE_GUI_PLANNER_H

#include "phase_audio_ui.h"
#include "phase_gui_agent.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase GUI Agent v2 Extension:
 *   1. Loop / oscillation detector & bounded multi-step recovery escalations
 *   2. Zero-copy-style Phase 120Hz Native UI -> PhaseGuiTree bridge (AX = DX = UX)
 *   3. Adversarial clickjacking / hidden-overlay / spoofing safety shield
 */

#define PHASE_GUI_LOOP_HIST_CAP 16u

typedef enum PhaseGuiEscalation {
    PHASE_GUI_ESC_PROCEED = 0,
    PHASE_GUI_ESC_RETRY_ALT_CANDIDATE,
    PHASE_GUI_ESC_UNDO,
    PHASE_GUI_ESC_REQUEST_CONFIRM,
    PHASE_GUI_ESC_ABORT_LOOP
} PhaseGuiEscalation;

typedef struct PhaseGuiHistEntry {
    uint64_t screen_hash;
    uint32_t target_node_id;
    uint8_t action;
    uint8_t verified_ok;
} PhaseGuiHistEntry;

typedef struct PhaseGuiLoopGuard {
    PhaseGuiHistEntry hist[PHASE_GUI_LOOP_HIST_CAP];
    uint32_t count;
    uint32_t head;
    uint32_t consecutive_noops;
    uint32_t aborts;
    uint32_t cycles_detected;
} PhaseGuiLoopGuard;

void phase_gui_loop_init(PhaseGuiLoopGuard *g);
void phase_gui_loop_record(
    PhaseGuiLoopGuard *g,
    uint64_t pre_screen_hash,
    uint32_t target_node_id,
    uint8_t action,
    uint8_t verified_ok
);
PhaseGuiEscalation phase_gui_loop_check(
    PhaseGuiLoopGuard *g,
    uint64_t cur_screen_hash,
    uint32_t target_node_id,
    uint8_t action,
    const PhaseGuiDecision *last_decision,
    uint32_t *out_alt_node_id
);

/* Bridge a flat 120Hz Phase UI tree into an agent-groundable PhaseGuiTree. */
size_t phase_gui_from_native_ui(
    const phase_ui_tree_t *ui,
    int32_t viewport_w,
    int32_t viewport_h,
    PhaseGuiTree *out_tree
);

/* Adversarial overlay / clickjacking / spoofing check at target (x, y). */
PhaseGuiSafetyLevel phase_gui_overlay_shield(
    const PhaseGuiTree *tree,
    const PhaseGuiDecision *decision,
    PhaseGuiReasonCode *out_reason
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_GUI_PLANNER_H */
