#ifndef PHASE_DBG_PROF_LSP_H
#define PHASE_DBG_PROF_LSP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Zero-Overhead Flamegraph/Allocation Profiler,
 * Incremental LSP 3.18 Framing/Diagnostics Engine & DAP Line-Table Runtime.
 *
 * Pure C11, zero external dependencies, deterministic static-capacity hot paths.
 */

#define PHASE_PROF_MAX_DEPTH     64u
#define PHASE_PROF_MAX_STACKS    512u
#define PHASE_PROF_MAX_NAME      64u
#define PHASE_LSP_MAX_DOCS       32u
#define PHASE_LSP_MAX_LINES      4096u
#define PHASE_LSP_MAX_DIAGS      64u
#define PHASE_DAP_MAX_LINE_MAP   1024u
#define PHASE_DAP_MAX_BPS        128u

/* =========================================================================
 * 1. Hierarchical Flamegraph & Allocation Profiler
 * ========================================================================= */

typedef struct {
    const char *name;
    uint64_t    enter_ns;
    uint64_t    child_ns;
} PhaseProfFrame;

typedef struct {
    uint64_t stack_hash;
    char     folded_path[256];
    uint64_t call_count;
    uint64_t self_ns;
    uint64_t incl_ns;
    uint64_t alloc_bytes;
} PhaseProfEntry;

typedef struct {
    int            enabled;
    uint32_t       depth;
    PhaseProfFrame stack[PHASE_PROF_MAX_DEPTH];
    PhaseProfEntry entries[PHASE_PROF_MAX_STACKS];
    uint32_t       num_entries;
    uint64_t       total_alloc_bytes;
    uint64_t       total_free_bytes;
    uint64_t       live_bytes;
    uint64_t       peak_bytes;
    uint64_t       dropped_frames;
} PhaseProfiler;

void phase_prof_init(PhaseProfiler *prof, int enabled);
void phase_prof_reset(PhaseProfiler *prof);
void phase_prof_enter(PhaseProfiler *prof, const char *name);
void phase_prof_exit(PhaseProfiler *prof);
void phase_prof_record_alloc(PhaseProfiler *prof, uint64_t bytes);
void phase_prof_record_free(PhaseProfiler *prof, uint64_t bytes);

/*
 * Exports folded stack representation ("main;foo;bar <self_us>\n")
 * compatible with flamegraph.pl, inferno, and speedscope.
 * Returns bytes written (excluding NUL), or -1 if out_cap is insufficient.
 */
int phase_prof_export_folded(const PhaseProfiler *prof, char *out_buf, size_t out_cap);

/*
 * Exports a zero-alloc JSON summary of profiler allocation & hotspot telemetry
 * for AI agents and IDE panels (entries, live/peak/total bytes, dropped frames,
 * and hottest stack path). Returns bytes written (excluding NUL), or -1 on error.
 */
int phase_prof_export_summary_json(const PhaseProfiler *prof, char *out_buf, size_t out_cap);

/* =========================================================================
 * 2. Incremental LSP 3.18 Document Sync, Line Index & Diagnostics JSON
 * ========================================================================= */

typedef struct {
    uint32_t line;      /* 0-based LSP line. */
    uint32_t character; /* 0-based UTF-8 byte column. */
} PhaseLspPos;

typedef struct {
    uint32_t    used;
    char        uri[128];
    uint64_t    content_hash;
    uint32_t    version;
    size_t      byte_len;
    uint32_t    num_lines;
    uint32_t    line_offsets[PHASE_LSP_MAX_LINES];
    uint64_t    unchanged_skips;
} PhaseLspDoc;

typedef struct {
    uint32_t    severity;      /* 1=Error, 2=Warning, 3=Info, 4=Hint */
    PhaseLspPos start;
    PhaseLspPos end;
    char        code[32];
    char        message[128];
    char        fix_title[64];
    char        fix_new_text[64];
    int         has_fix;
} PhaseLspDiag;

typedef struct {
    PhaseLspDoc docs[PHASE_LSP_MAX_DOCS];
} PhaseLspStore;

void phase_lsp_store_init(PhaseLspStore *store);

/*
 * Upserts a document snapshot and rebuilds the line-offset index ONLY if
 * FNV-1a64 content hash changed.
 * Returns: 1 if re-indexed, 0 if unchanged (O(1) fast-path skip), -1 on error.
 */
int phase_lsp_doc_sync(
    PhaseLspStore *store,
    const char *uri,
    uint32_t version,
    const char *text,
    size_t text_len,
    uint32_t *out_doc_idx
);

/* Converts byte offset <-> LSP 0-based (line, character) in O(log num_lines). */
int phase_lsp_offset_to_pos(const PhaseLspDoc *doc, size_t offset, PhaseLspPos *out_pos);
int phase_lsp_pos_to_offset(const PhaseLspDoc *doc, PhaseLspPos pos, size_t *out_offset);

/*
 * Formats an LSP Content-Length framed textDocument/publishDiagnostics payload.
 * Returns total bytes written, or -1 if out_cap is insufficient.
 */
int phase_lsp_format_diagnostics_frame(
    const char *uri,
    uint32_t version,
    const PhaseLspDiag *diags,
    size_t num_diags,
    char *out_buf,
    size_t out_cap
);

/*
 * Parses the Content-Length header from an incoming LSP frame and returns the
 * pointer to the JSON body and its length. Returns 0 on success, -1 on malformed.
 */
int phase_lsp_parse_frame(
    const char *frame,
    size_t frame_len,
    const char **out_body,
    size_t *out_body_len
);

/* =========================================================================
 * 3. DAP Breakpoints & DWARF-Lite Line Table Registry
 * ========================================================================= */

typedef struct {
    uint64_t file_hash;
    uint32_t line;      /* 1-based source line. */
    uint32_t column;
    uint64_t pc_offset; /* Instruction offset from module base. */
} PhaseDapLineEntry;

typedef struct {
    uint32_t active;
    uint32_t id;
    uint64_t file_hash;
    uint32_t line;
    uint64_t bound_pc;
} PhaseDapBreakpoint;

typedef struct {
    PhaseDapLineEntry  lines[PHASE_DAP_MAX_LINE_MAP];
    uint32_t           num_lines;
    PhaseDapBreakpoint bps[PHASE_DAP_MAX_BPS];
    uint32_t           next_bp_id;
} PhaseDapState;

void phase_dap_init(PhaseDapState *dap);
int  phase_dap_add_line_map(PhaseDapState *dap, uint64_t file_hash, uint32_t line, uint32_t col, uint64_t pc_offset);
int  phase_dap_lookup_pc(const PhaseDapState *dap, uint64_t file_hash, uint32_t line, uint64_t *out_pc);
int  phase_dap_lookup_source(const PhaseDapState *dap, uint64_t pc_offset, uint64_t *out_file_hash, uint32_t *out_line, uint32_t *out_col);
int  phase_dap_set_breakpoint(PhaseDapState *dap, uint64_t file_hash, uint32_t line, uint32_t *out_bp_id, uint64_t *out_pc);
int  phase_dap_clear_breakpoint(PhaseDapState *dap, uint32_t bp_id);
int  phase_dap_should_stop(const PhaseDapState *dap, uint64_t pc_offset, uint32_t *out_bp_id, uint32_t *out_line);
int  phase_dap_format_stopped_event(uint32_t thread_id, uint32_t bp_id, uint32_t line, char *out_buf, size_t out_cap);


/* Formats a zero-alloc DAP stackTrace JSON body by reverse-symbolizing pc_offsets[]
 * through the DWARF-lite line table. Returns bytes written, or -1 on truncation/args. */
int  phase_dap_format_stack_trace(
    const PhaseDapState *dap,
    const uint64_t *pc_offsets,
    size_t num_frames,
    const char *source_name,
    char *out_buf,
    size_t out_cap
);


/*
 * Formats a zero-alloc LSP 3.18 Content-Length framed textDocument/codeAction
 * quick-fix array JSON response for all diagnostics with has_fix != 0.
 * Returns total bytes written (excluding NUL), or -1 on invalid args / truncation.
 */
int phase_lsp_format_code_action_frame(
    uint32_t req_id,
    const char *uri,
    const PhaseLspDiag *diags,
    size_t num_diags,
    char *out_buf,
    size_t out_cap
);


/*
 * Formats a zero-alloc LSP 3.18 Content-Length framed textDocument/hover
 * Markdown JSON-RPC response displaying symbol signature & proof status.
 * Returns total bytes written (excluding NUL), or -1 on invalid args / truncation.
 */
int phase_lsp_format_hover_frame(
    uint32_t req_id,
    const char *symbol,
    const char *proof_status,
    PhaseLspPos start,
    PhaseLspPos end,
    char *out_buf,
    size_t out_cap
);


/*
 * Formats a zero-alloc LSP 3.18 Content-Length framed textDocument/definition
 * Location JSON-RPC response returning target URI and range.
 * Returns total bytes written (excluding NUL), or -1 on invalid args / truncation.
 */
int phase_lsp_format_definition_frame(
    uint32_t req_id,
    const char *target_uri,
    PhaseLspPos start,
    PhaseLspPos end,
    char *out_buf,
    size_t out_cap
);


/* Formats a zero-alloc LSP 3.18 textDocument/documentSymbol JSON-RPC frame
 * containing one symbol (e.g., kind=12 Function, 23 Struct, 10 Enum).
 * Returns total bytes written (excluding NUL), or -1 on invalid args / truncation. */
int phase_lsp_format_document_symbol_frame(
    uint32_t req_id,
    const char *sym_name,
    uint32_t lsp_kind,
    PhaseLspPos start,
    PhaseLspPos end,
    char *out_buf,
    size_t out_cap
);


/* Formats a zero-alloc LSP 3.18 textDocument/completion JSON-RPC frame
 * containing one completion item (e.g., kind=3 Function, 22 Struct).
 * Escapes label and detail for valid JSON output.
 * Returns total bytes written (excluding NUL), or -1 on invalid args / truncation. */
int phase_lsp_format_completion_item_frame(
    uint32_t req_id,
    const char *label,
    uint32_t lsp_kind,
    const char *detail,
    char *out_buf,
    size_t out_cap
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_DBG_PROF_LSP_H */
