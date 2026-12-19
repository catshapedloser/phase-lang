#ifndef PHASE_GUI_AGENT_H
#define PHASE_GUI_AGENT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Native GUI & Computer-Use Agent Runtime
 *
 * Zero-allocation hot-path C11 kernel aligned with CircuitPaw Pilot architectures:
 *   1. Compact Accessibility-Tree (AX-tree) serializer with deterministic IDs
 *      and 10-bit quantized bounding boxes ([0, 1023]).
 *   2. AX-tree + Vision patch-grid fusion grounding encoder (ARM64 NEON + scalar).
 *   3. Irreversible / destructive-action & prompt-injection safety confirmation gate.
 *   4. Sub-50 ms action-selection, pre/post hash verification, misclick detection,
 *      and bounded undo/recovery planner.
 */

#define PHASE_GUI_MAX_NODES       256
#define PHASE_GUI_MAX_LABEL_LEN   96
#define PHASE_GUI_MAX_VALUE_LEN   64
#define PHASE_GUI_PATCH_GRID_W    16
#define PHASE_GUI_PATCH_GRID_H    12
#define PHASE_GUI_PATCH_COUNT     (PHASE_GUI_PATCH_GRID_W * PHASE_GUI_PATCH_GRID_H)
#define PHASE_GUI_UNDO_CAPACITY   32
#define PHASE_GUI_QUANT_MAX       1023

/* Node flags */
#define PHASE_GUI_FLAG_ENABLED      (1u << 0)
#define PHASE_GUI_FLAG_VISIBLE      (1u << 1)
#define PHASE_GUI_FLAG_FOCUSED      (1u << 2)
#define PHASE_GUI_FLAG_SECURE       (1u << 3)
#define PHASE_GUI_FLAG_CHECKED      (1u << 4)
#define PHASE_GUI_FLAG_MODAL        (1u << 5)
#define PHASE_GUI_FLAG_UNTRUSTED    (1u << 6)
#define PHASE_GUI_FLAG_DESTRUCTIVE  (1u << 7)

typedef enum PhaseGuiRole {
    PHASE_GUI_ROLE_UNKNOWN = 0,
    PHASE_GUI_ROLE_WINDOW,
    PHASE_GUI_ROLE_DIALOG,
    PHASE_GUI_ROLE_ALERT,
    PHASE_GUI_ROLE_BUTTON,
    PHASE_GUI_ROLE_TEXT_FIELD,
    PHASE_GUI_ROLE_TEXT_AREA,
    PHASE_GUI_ROLE_PASSWORD_FIELD,
    PHASE_GUI_ROLE_MENU_ITEM,
    PHASE_GUI_ROLE_LINK,
    PHASE_GUI_ROLE_CHECKBOX,
    PHASE_GUI_ROLE_TAB,
    PHASE_GUI_ROLE_SLIDER,
    PHASE_GUI_ROLE_LIST_ITEM,
    PHASE_GUI_ROLE_STATIC_TEXT,
    PHASE_GUI_ROLE_IMAGE
} PhaseGuiRole;

typedef enum PhaseGuiActionKind {
    PHASE_GUI_ACTION_NONE = 0,
    PHASE_GUI_ACTION_CLICK,
    PHASE_GUI_ACTION_DOUBLE_CLICK,
    PHASE_GUI_ACTION_RIGHT_CLICK,
    PHASE_GUI_ACTION_TYPE_TEXT,
    PHASE_GUI_ACTION_PRESS_KEY,
    PHASE_GUI_ACTION_SCROLL,
    PHASE_GUI_ACTION_UNDO,
    PHASE_GUI_ACTION_REQUEST_CONFIRMATION,
    PHASE_GUI_ACTION_ABORT_SAFE
} PhaseGuiActionKind;

typedef enum PhaseGuiSafetyLevel {
    PHASE_GUI_SAFETY_SAFE = 0,
    PHASE_GUI_SAFETY_CAUTION = 1,
    PHASE_GUI_SAFETY_CONFIRM_REQUIRED = 2,
    PHASE_GUI_SAFETY_BLOCKED = 3
} PhaseGuiSafetyLevel;

typedef enum PhaseGuiReasonCode {
    PHASE_GUI_REASON_OK = 0,
    PHASE_GUI_REASON_NO_MATCH,
    PHASE_GUI_REASON_DISABLED_OR_HIDDEN,
    PHASE_GUI_REASON_DESTRUCTIVE_ACTION,
    PHASE_GUI_REASON_EXTERNAL_SEND,
    PHASE_GUI_REASON_FINANCIAL_COMMIT,
    PHASE_GUI_REASON_CREDENTIAL_OR_PRIV,
    PHASE_GUI_REASON_PROMPT_INJECTION,
    PHASE_GUI_REASON_LOW_CONFIDENCE,
    PHASE_GUI_REASON_MISCLICK_NO_CHANGE,
    PHASE_GUI_REASON_UNEXPECTED_MODAL
} PhaseGuiReasonCode;

typedef struct PhaseGuiRect {
    int32_t x;
    int32_t y;
    int32_t w;
    int32_t h;
} PhaseGuiRect;

typedef struct PhaseGuiNode {
    uint32_t node_id;
    uint32_t parent_id;
    uint8_t role;
    uint8_t depth;
    uint16_t flags;
    PhaseGuiRect rect;
    uint16_t qx0, qy0, qx1, qy1; /* 10-bit quantized [0..1023] */
    uint64_t text_hash;
    char label[PHASE_GUI_MAX_LABEL_LEN];
    char value[PHASE_GUI_MAX_VALUE_LEN];
} PhaseGuiNode;

typedef struct PhaseGuiTree {
    int32_t viewport_w;
    int32_t viewport_h;
    float scale_factor;
    uint32_t node_count;
    uint32_t focused_node_id;
    uint64_t screen_hash;
    PhaseGuiNode nodes[PHASE_GUI_MAX_NODES];
} PhaseGuiTree;

/* Compact screenshot vision patch grid (16 x 12 = 192 patches) */
typedef struct PhaseGuiVisionGrid {
    int32_t viewport_w;
    int32_t viewport_h;
    float luminance[PHASE_GUI_PATCH_COUNT];
    float edge_energy[PHASE_GUI_PATCH_COUNT];
    float contrast[PHASE_GUI_PATCH_COUNT];
    float accent_weight[PHASE_GUI_PATCH_COUNT]; /* e.g., focus ring / CTA highlight */
    float text_density[PHASE_GUI_PATCH_COUNT];
    uint64_t frame_hash;
} PhaseGuiVisionGrid;

typedef struct PhaseGuiIntent {
    char target_query[PHASE_GUI_MAX_LABEL_LEN];
    char input_text[PHASE_GUI_MAX_VALUE_LEN];
    uint8_t preferred_role;       /* PhaseGuiRole or UNKNOWN for any */
    uint8_t requested_action;     /* PhaseGuiActionKind */
    uint8_t has_spatial_hint;
    uint8_t allow_untrusted_text; /* must remain 0 in safe mode */
    int32_t hint_x;
    int32_t hint_y;
    float min_confidence;
} PhaseGuiIntent;

typedef struct PhaseGuiDecision {
    uint8_t action;          /* PhaseGuiActionKind */
    uint8_t safety_level;    /* PhaseGuiSafetyLevel */
    uint8_t reason_code;     /* PhaseGuiReasonCode */
    uint8_t requires_confirm;
    uint32_t target_node_id;
    int32_t target_x;
    int32_t target_y;
    float ax_score;
    float vision_score;
    float spatial_score;
    float fusion_score;
    float confidence;
    uint64_t pre_screen_hash;
    uint64_t plan_latency_ns;
    int32_t candidate_count;
    uint32_t top3_node_ids[3];
} PhaseGuiDecision;

typedef struct PhaseGuiVerifyResult {
    uint8_t changed;
    uint8_t verified_ok;
    uint8_t misclick_detected;
    uint8_t unexpected_modal;
    uint8_t recommended_recovery; /* PhaseGuiActionKind */
    uint8_t reason_code;          /* PhaseGuiReasonCode */
    uint32_t post_focused_node_id;
    uint64_t pre_hash;
    uint64_t post_hash;
    int32_t node_count_delta;
} PhaseGuiVerifyResult;

typedef struct PhaseGuiUndoEntry {
    uint32_t seq;
    uint32_t target_node_id;
    uint8_t action_taken;
    uint8_t inverse_action;
    uint64_t pre_screen_hash;
    uint32_t pre_focused_node_id;
    char inverse_key[16];
} PhaseGuiUndoEntry;

typedef struct PhaseGuiUndoStack {
    uint32_t head;
    uint32_t count;
    uint32_t next_seq;
    PhaseGuiUndoEntry entries[PHASE_GUI_UNDO_CAPACITY];
} PhaseGuiUndoStack;

/* Returns active SIMD backend name: "ARM64-NEON" or "SCALAR". */
const char *phase_gui_isa_name(void);

/* Role name helper */
const char *phase_gui_role_name(uint8_t role);

/* Deterministic FNV-1a 64-bit hash helpers */
uint64_t phase_gui_fnv1a64(const void *data, size_t len, uint64_t seed);

/* Tree & Vision grid lifecycle */
void phase_gui_tree_init(PhaseGuiTree *tree, int32_t viewport_w, int32_t viewport_h, float scale_factor);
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
);
uint64_t phase_gui_tree_compute_hash(PhaseGuiTree *tree);

void phase_gui_vision_init(PhaseGuiVisionGrid *grid, int32_t viewport_w, int32_t viewport_h);
void phase_gui_vision_mark_region(
    PhaseGuiVisionGrid *grid,
    PhaseGuiRect rect,
    float edge_energy,
    float contrast,
    float accent_weight,
    float text_density
);
uint64_t phase_gui_vision_compute_hash(PhaseGuiVisionGrid *grid);

/* Compact AX-tree serializer: emits deterministic compact token format.
 * Returns number of bytes written (excluding NUL), or -1 on buffer too small. */
int phase_gui_serialize_compact(const PhaseGuiTree *tree, char *out_buf, size_t out_cap, size_t *out_est_tokens);

/* Verbose JSON-like AX serializer for baseline compression comparisons. */
int phase_gui_serialize_verbose(const PhaseGuiTree *tree, char *out_buf, size_t out_cap, size_t *out_est_tokens);

/* Irreversible / destructive-action & prompt-injection safety gate */
PhaseGuiSafetyLevel phase_gui_classify_safety(
    const PhaseGuiNode *node,
    const PhaseGuiIntent *intent,
    const PhaseGuiTree *tree,
    PhaseGuiReasonCode *out_reason
);

/* Compute mean vision patch alignment score for a bounding box */
float phase_gui_vision_patch_score(const PhaseGuiVisionGrid *grid, PhaseGuiRect rect);

/* End-to-end AX + Vision fusion grounding and action selection */
int phase_gui_plan_action(
    const PhaseGuiTree *tree,
    const PhaseGuiVisionGrid *vision,
    const PhaseGuiIntent *intent,
    PhaseGuiUndoStack *undo_stack,
    PhaseGuiDecision *out_decision
);

/* Post-action state verification & misclick recovery planning */
PhaseGuiVerifyResult phase_gui_verify_transition(
    const PhaseGuiTree *pre_tree,
    const PhaseGuiTree *post_tree,
    const PhaseGuiDecision *decision,
    const PhaseGuiUndoStack *undo_stack
);

/* Bounded undo stack helpers */
void phase_gui_undo_init(PhaseGuiUndoStack *stack);
void phase_gui_undo_push(
    PhaseGuiUndoStack *stack,
    const PhaseGuiTree *pre_tree,
    const PhaseGuiDecision *decision
);
int phase_gui_undo_pop(PhaseGuiUndoStack *stack, PhaseGuiUndoEntry *out_entry);

/* Deterministic FNV-1a checksum over a decision struct */
uint64_t phase_gui_decision_checksum(const PhaseGuiDecision *d);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_GUI_AGENT_H */
