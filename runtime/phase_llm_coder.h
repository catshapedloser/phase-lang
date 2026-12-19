#ifndef PHASE_LLM_CODER_H
#define PHASE_LLM_CODER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase-Native LLM Coding Agent Core (pure C11, zero external deps):
 *   1. Single-pass symbol indexer (fn / struct / enum) with exact line numbers
 *   2. Minimal grounded search/replace patch verifier (exact unique match + FNV-1a)
 *   3. Diagnostic-driven self-repair loop with cycle/oscillation guard
 */

#define PHASE_CODER_MAX_SYMS     1024u
#define PHASE_CODER_MAX_NAME     64u
#define PHASE_CODER_MAX_HISTORY  16u

typedef enum phase_sym_kind {
    PHASE_SYM_FN     = 1,
    PHASE_SYM_STRUCT = 2,
    PHASE_SYM_ENUM   = 3
} phase_sym_kind_t;

typedef struct phase_sym_entry {
    phase_sym_kind_t kind;
    uint32_t line;
    uint32_t offset;
    uint64_t hash;
    char name[PHASE_CODER_MAX_NAME];
} phase_sym_entry_t;

typedef struct phase_coder_index {
    phase_sym_entry_t syms[PHASE_CODER_MAX_SYMS];
    size_t count;
} phase_coder_index_t;

typedef enum phase_patch_status {
    PHASE_PATCH_OK        = 0,
    PHASE_PATCH_BAD_ARGS  = 1,
    PHASE_PATCH_NOT_FOUND = 2,
    PHASE_PATCH_AMBIGUOUS = 3,
    PHASE_PATCH_OVERFLOW  = 4
} phase_patch_status_t;

typedef struct phase_patch_result {
    phase_patch_status_t status;
    size_t out_len;
    size_t match_offset;
    uint64_t before_hash;
    uint64_t after_hash;
} phase_patch_result_t;

typedef enum phase_repair_action {
    PHASE_REPAIR_NONE         = 0,
    PHASE_REPAIR_INSERT_DELIM = 1,
    PHASE_REPAIR_FIX_VAR      = 2,
    PHASE_REPAIR_FIX_ARITY    = 3,
    PHASE_REPAIR_GUARD_DIV    = 4,
    PHASE_REPAIR_ABORT_LOOP   = 5,
    PHASE_REPAIR_ABORT_MAX    = 6
} phase_repair_action_t;

typedef struct phase_repair_state {
    uint32_t attempt;
    uint32_t max_attempts;
    uint64_t seen_diag_hashes[PHASE_CODER_MAX_HISTORY];
    uint32_t seen_count;
} phase_repair_state_t;

uint64_t phase_coder_fnv1a(const char *data, size_t len);

/* Single-pass symbol indexing for Phase source buffers. */
size_t phase_coder_index_buf(phase_coder_index_t *idx, const char *src, size_t len);
const phase_sym_entry_t *phase_coder_find_sym(const phase_coder_index_t *idx, const char *name);

/* Grounded unique-match search/replace patch verifier. */
phase_patch_result_t phase_coder_apply_patch(
    const char *src,
    size_t src_len,
    const char *old_text,
    size_t old_len,
    const char *new_text,
    size_t new_len,
    char *out_buf,
    size_t out_cap
);

/* Diagnostic-driven self-repair loop state machine. */
void phase_repair_init(phase_repair_state_t *st, uint32_t max_attempts);
phase_repair_action_t phase_repair_next(
    phase_repair_state_t *st,
    int err_code,
    const char *diag_msg
);


/* Multi-hunk atomic patch transaction (all-or-nothing with exact failing index). */
typedef struct phase_patch_hunk {
    const char *old_text;
    size_t old_len;
    const char *new_text;
    size_t new_len;
} phase_patch_hunk_t;

typedef struct phase_multi_patch_result {
    phase_patch_status_t status;
    size_t applied_count;
    size_t failed_hunk_idx;
    size_t out_len;
    uint64_t before_hash;
    uint64_t after_hash;
} phase_multi_patch_result_t;

phase_multi_patch_result_t phase_coder_apply_patches(
    const char *src,
    size_t src_len,
    const phase_patch_hunk_t *hunks,
    size_t hunk_count,
    char *out_buf,
    char *scratch_buf,
    size_t buf_cap
);


/* Zero-copy balanced-brace context slice extractor for AST-guided LLM prompts. */
typedef struct phase_sym_slice {
    size_t   offset;
    size_t   len;
    uint32_t start_line;
    uint32_t end_line;
} phase_sym_slice_t;

bool phase_coder_extract_sym_slice(
    const phase_coder_index_t *idx,
    const char *src,
    size_t src_len,
    const char *name,
    phase_sym_slice_t *out_slice
);


/* Formats a zero-alloc JSON proof receipt for an atomic multi-hunk patch result
 * (status, applied_count, failed_hunk_idx, out_len, before_hash, after_hash, changed).
 * Returns bytes written (excluding NUL), or -1 on invalid args / truncation. */
int phase_coder_format_patch_receipt_json(
    const phase_multi_patch_result_t *res,
    char *out_buf,
    size_t out_cap
);


/* Formats a compact, zero-alloc JSON array of indexed symbols
 * ([{"name":"...","kind":"fn|struct|enum","line":N,"offset":O,"hash":"..."}]).
 * Returns bytes written (excluding NUL), or -1 on invalid args / truncation. */
int phase_coder_format_sym_index_json(
    const phase_coder_index_t *idx,
    char *out_buf,
    size_t out_cap
);


/* Formats a zero-alloc JSON proof receipt for an extracted AST symbol slice
 * ({"name":"...","start_line":N,"end_line":M,"offset":O,"len":L,"hash":"..."}).
 * Escapes quotes/backslashes/control chars in name. Returns bytes written
 * (excluding NUL), or -1 on invalid args / truncation. */
int phase_coder_format_sym_slice_json(
    const char *name,
    const phase_sym_slice_t *slice,
    uint64_t slice_hash,
    char *out_buf,
    size_t out_cap
);


/* Formats a zero-alloc JSON telemetry receipt for one self-repair loop step:
 *   {"attempt":A,"max_attempts":M,"status":"ok|retry|cycle|exhausted","diag_hash":"<16hex>"}
 * Returns bytes written (excluding NUL), or -1 on invalid args / truncation. */
int phase_coder_format_repair_step_json(
    uint32_t attempt,
    uint32_t max_attempts,
    int status_code,
    uint64_t diag_hash,
    char *out_buf,
    size_t out_cap
);


/* Verifies minimal-patch line bounds and rewrite budgets before applying an
 * agent-synthesized edit. Returns 0 on OK, -1 on invalid args, -2 on
 * out-of-bounds line range, -3 if added/net growth exceeds max_delta_lines,
 * or -4 if deleted lines exceed max_deleted_lines. */
int phase_coder_verify_patch_bounds(
    uint32_t orig_lines,
    uint32_t start_line,
    uint32_t end_line,
    uint32_t replacement_lines,
    uint32_t max_delta_lines,
    uint32_t max_deleted_lines
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_LLM_CODER_H */
