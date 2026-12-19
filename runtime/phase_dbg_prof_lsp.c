#define _POSIX_C_SOURCE 200809L
#include "phase_dbg_prof_lsp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t dbg_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t dbg_fnv1a64(const void *data, size_t nbytes, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = (seed == 0u) ? 14695981039346656037ULL : seed;
    for (size_t i = 0; i < nbytes; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* =========================================================================
 * 1. Hierarchical Flamegraph & Allocation Profiler
 * ========================================================================= */

void phase_prof_init(PhaseProfiler *prof, int enabled) {
    if (!prof) return;
    memset(prof, 0, sizeof(*prof));
    prof->enabled = enabled ? 1 : 0;
}

void phase_prof_reset(PhaseProfiler *prof) {
    if (!prof) return;
    int en = prof->enabled;
    memset(prof, 0, sizeof(*prof));
    prof->enabled = en;
}

void phase_prof_enter(PhaseProfiler *prof, const char *name) {
    if (!prof || !prof->enabled) return;
    if (prof->depth >= PHASE_PROF_MAX_DEPTH) {
        prof->dropped_frames++;
        return;
    }
    PhaseProfFrame *f = &prof->stack[prof->depth++];
    f->name = name ? name : "<anon>";
    f->enter_ns = dbg_now_ns();
    f->child_ns = 0u;
}

static uint64_t prof_build_stack_path(const PhaseProfiler *prof, char *out, size_t cap) {
    size_t pos = 0u;
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < prof->depth; i++) {
        const char *nm = prof->stack[i].name ? prof->stack[i].name : "<anon>";
        size_t len = strlen(nm);
        if (i > 0u) {
            char sep = ';';
            h = dbg_fnv1a64(&sep, 1u, h);
            if (pos + 1u < cap) out[pos++] = ';';
        }
        h = dbg_fnv1a64(nm, len, h);
        size_t copy = len;
        if (pos + copy >= cap) copy = (cap > pos + 1u) ? (cap - pos - 1u) : 0u;
        if (copy > 0u) {
            memcpy(out + pos, nm, copy);
            pos += copy;
        }
    }
    if (cap > 0u) out[pos] = '\0';
    return h;
}

void phase_prof_exit(PhaseProfiler *prof) {
    if (!prof || !prof->enabled || prof->depth == 0u) return;
    uint64_t now = dbg_now_ns();
    uint32_t idx = prof->depth - 1u;
    PhaseProfFrame *f = &prof->stack[idx];
    uint64_t incl = (now >= f->enter_ns) ? (now - f->enter_ns) : 0u;
    uint64_t self = (incl >= f->child_ns) ? (incl - f->child_ns) : 0u;

    char path[256];
    uint64_t sh = prof_build_stack_path(prof, path, sizeof(path));

    if (idx > 0u) {
        prof->stack[idx - 1u].child_ns += incl;
    }
    prof->depth = idx;

    for (uint32_t i = 0; i < prof->num_entries; i++) {
        if (prof->entries[i].stack_hash == sh) {
            prof->entries[i].call_count++;
            prof->entries[i].self_ns += self;
            prof->entries[i].incl_ns += incl;
            return;
        }
    }
    if (prof->num_entries < PHASE_PROF_MAX_STACKS) {
        PhaseProfEntry *e = &prof->entries[prof->num_entries++];
        e->stack_hash = sh;
        memcpy(e->folded_path, path, sizeof(e->folded_path));
        e->call_count = 1u;
        e->self_ns = self;
        e->incl_ns = incl;
        e->alloc_bytes = 0u;
    } else {
        prof->dropped_frames++;
    }
}

void phase_prof_record_alloc(PhaseProfiler *prof, uint64_t bytes) {
    if (!prof || !prof->enabled) return;
    prof->total_alloc_bytes += bytes;
    prof->live_bytes += bytes;
    if (prof->live_bytes > prof->peak_bytes) {
        prof->peak_bytes = prof->live_bytes;
    }
    if (prof->depth > 0u) {
        char path[256];
        uint64_t sh = prof_build_stack_path(prof, path, sizeof(path));
        for (uint32_t i = 0; i < prof->num_entries; i++) {
            if (prof->entries[i].stack_hash == sh) {
                prof->entries[i].alloc_bytes += bytes;
                return;
            }
        }
        if (prof->num_entries < PHASE_PROF_MAX_STACKS) {
            PhaseProfEntry *e = &prof->entries[prof->num_entries++];
            e->stack_hash = sh;
            memcpy(e->folded_path, path, sizeof(e->folded_path));
            e->call_count = 0u;
            e->self_ns = 0u;
            e->incl_ns = 0u;
            e->alloc_bytes = bytes;
        }
    }
}

void phase_prof_record_free(PhaseProfiler *prof, uint64_t bytes) {
    if (!prof || !prof->enabled) return;
    prof->total_free_bytes += bytes;
    prof->live_bytes = (prof->live_bytes >= bytes) ? (prof->live_bytes - bytes) : 0u;
}

int phase_prof_export_folded(const PhaseProfiler *prof, char *out_buf, size_t out_cap) {
    if (!prof || !out_buf || out_cap == 0u) return -1;
    size_t pos = 0u;
    for (uint32_t i = 0; i < prof->num_entries; i++) {
        const PhaseProfEntry *e = &prof->entries[i];
        uint64_t self_us = (e->self_ns + 500u) / 1000u;
        if (self_us == 0u && e->call_count > 0u) self_us = 1u;
        int n = snprintf(out_buf + pos, out_cap - pos, "%s %llu\n",
                         e->folded_path, (unsigned long long)self_us);
        if (n < 0 || (size_t)n >= out_cap - pos) return -1;
        pos += (size_t)n;
    }
    return (int)pos;
}

/* =========================================================================
 * 2. Incremental LSP 3.18 Document Sync, Line Index & Diagnostics JSON
 * ========================================================================= */

void phase_lsp_store_init(PhaseLspStore *store) {
    if (!store) return;
    memset(store, 0, sizeof(*store));
}

int phase_lsp_doc_sync(
    PhaseLspStore *store,
    const char *uri,
    uint32_t version,
    const char *text,
    size_t text_len,
    uint32_t *out_doc_idx
) {
    if (!store || !uri || (!text && text_len > 0u)) return -1;
    uint32_t slot = PHASE_LSP_MAX_DOCS;
    uint32_t free_slot = PHASE_LSP_MAX_DOCS;
    for (uint32_t i = 0; i < PHASE_LSP_MAX_DOCS; i++) {
        if (store->docs[i].used && strcmp(store->docs[i].uri, uri) == 0) {
            slot = i;
            break;
        }
        if (!store->docs[i].used && free_slot == PHASE_LSP_MAX_DOCS) {
            free_slot = i;
        }
    }
    if (slot == PHASE_LSP_MAX_DOCS) {
        if (free_slot == PHASE_LSP_MAX_DOCS) return -1;
        slot = free_slot;
        memset(&store->docs[slot], 0, sizeof(store->docs[slot]));
        store->docs[slot].used = 1u;
        snprintf(store->docs[slot].uri, sizeof(store->docs[slot].uri), "%s", uri);
    }

    PhaseLspDoc *doc = &store->docs[slot];
    uint64_t h = dbg_fnv1a64(text ? text : "", text_len, 0u);
    if (doc->byte_len == text_len && doc->content_hash == h && doc->num_lines > 0u) {
        doc->version = version;
        doc->unchanged_skips++;
        if (out_doc_idx) *out_doc_idx = slot;
        return 0; /* O(1) unchanged skip */
    }

    doc->content_hash = h;
    doc->version = version;
    doc->byte_len = text_len;
    doc->num_lines = 1u;
    doc->line_offsets[0] = 0u;
    for (size_t i = 0; i < text_len; i++) {
        if (text[i] == '\n' && doc->num_lines < PHASE_LSP_MAX_LINES) {
            doc->line_offsets[doc->num_lines++] = (uint32_t)(i + 1u);
        }
    }
    if (out_doc_idx) *out_doc_idx = slot;
    return 1; /* Re-indexed */
}

int phase_lsp_offset_to_pos(const PhaseLspDoc *doc, size_t offset, PhaseLspPos *out_pos) {
    if (!doc || !out_pos || doc->num_lines == 0u || offset > doc->byte_len) return -1;
    uint32_t lo = 0u, hi = doc->num_lines;
    while (lo + 1u < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (doc->line_offsets[mid] <= offset) lo = mid;
        else hi = mid;
    }
    out_pos->line = lo;
    out_pos->character = (uint32_t)(offset - doc->line_offsets[lo]);
    return 0;
}

int phase_lsp_pos_to_offset(const PhaseLspDoc *doc, PhaseLspPos pos, size_t *out_offset) {
    if (!doc || !out_offset || pos.line >= doc->num_lines) return -1;
    size_t off = (size_t)doc->line_offsets[pos.line] + (size_t)pos.character;
    if (off > doc->byte_len) return -1;
    *out_offset = off;
    return 0;
}

int phase_lsp_format_diagnostics_frame(
    const char *uri,
    uint32_t version,
    const PhaseLspDiag *diags,
    size_t num_diags,
    char *out_buf,
    size_t out_cap
) {
    if (!uri || !out_buf || out_cap < 64u) return -1;
    char body[4096];
    size_t pos = 0u;
    int n = snprintf(body + pos, sizeof(body) - pos,
                     "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\","
                     "\"params\":{\"uri\":\"%s\",\"version\":%u,\"diagnostics\":[",
                     uri, version);
    if (n < 0 || (size_t)n >= sizeof(body) - pos) return -1;
    pos += (size_t)n;

    for (size_t i = 0; i < num_diags; i++) {
        const PhaseLspDiag *d = &diags[i];
        n = snprintf(body + pos, sizeof(body) - pos,
                     "%s{\"range\":{\"start\":{\"line\":%u,\"character\":%u},"
                     "\"end\":{\"line\":%u,\"character\":%u}},"
                     "\"severity\":%u,\"code\":\"%s\",\"source\":\"phasec\","
                     "\"message\":\"%s\"",
                     (i > 0u) ? "," : "",
                     d->start.line, d->start.character,
                     d->end.line, d->end.character,
                     d->severity, d->code, d->message);
        if (n < 0 || (size_t)n >= sizeof(body) - pos) return -1;
        pos += (size_t)n;
        if (d->has_fix) {
            n = snprintf(body + pos, sizeof(body) - pos,
                         ",\"data\":{\"quickfix\":{\"title\":\"%s\",\"newText\":\"%s\"}}",
                         d->fix_title, d->fix_new_text);
            if (n < 0 || (size_t)n >= sizeof(body) - pos) return -1;
            pos += (size_t)n;
        }
        if (pos + 2u >= sizeof(body)) return -1;
        body[pos++] = '}';
    }
    n = snprintf(body + pos, sizeof(body) - pos, "]}}");
    if (n < 0 || (size_t)n >= sizeof(body) - pos) return -1;
    pos += (size_t)n;

    int total = snprintf(out_buf, out_cap, "Content-Length: %zu\r\n\r\n%s", pos, body);
    if (total < 0 || (size_t)total >= out_cap) return -1;
    return total;
}

int phase_lsp_parse_frame(
    const char *frame,
    size_t frame_len,
    const char **out_body,
    size_t *out_body_len
) {
    if (!frame || frame_len < 20u || !out_body || !out_body_len) return -1;
    const char *prefix = "Content-Length: ";
    size_t plen = strlen(prefix);
    if (strncmp(frame, prefix, plen) != 0) return -1;
    size_t clen = 0u;
    size_t i = plen;
    int saw_digit = 0;
    while (i < frame_len && frame[i] >= '0' && frame[i] <= '9') {
        saw_digit = 1;
        clen = clen * 10u + (size_t)(frame[i] - '0');
        i++;
    }
    if (!saw_digit || i + 4u > frame_len) return -1;
    if (memcmp(frame + i, "\r\n\r\n", 4u) != 0) return -1;
    size_t hdr_end = i + 4u;
    if (hdr_end + clen > frame_len) return -1;
    *out_body = frame + hdr_end;
    *out_body_len = clen;
    return 0;
}

/* =========================================================================
 * 3. DAP Breakpoints & DWARF-Lite Line Table Registry
 * ========================================================================= */

void phase_dap_init(PhaseDapState *dap) {
    if (!dap) return;
    memset(dap, 0, sizeof(*dap));
    dap->next_bp_id = 1u;
}

int phase_dap_add_line_map(PhaseDapState *dap, uint64_t file_hash, uint32_t line, uint32_t col, uint64_t pc_offset) {
    if (!dap || dap->num_lines >= PHASE_DAP_MAX_LINE_MAP) return -1;
    PhaseDapLineEntry *e = &dap->lines[dap->num_lines++];
    e->file_hash = file_hash;
    e->line = line;
    e->column = col;
    e->pc_offset = pc_offset;
    return 0;
}

int phase_dap_lookup_pc(const PhaseDapState *dap, uint64_t file_hash, uint32_t line, uint64_t *out_pc) {
    if (!dap || !out_pc) return -1;
    for (uint32_t i = 0; i < dap->num_lines; i++) {
        if (dap->lines[i].file_hash == file_hash && dap->lines[i].line == line) {
            *out_pc = dap->lines[i].pc_offset;
            return 0;
        }
    }
    return -1;
}

int phase_dap_set_breakpoint(PhaseDapState *dap, uint64_t file_hash, uint32_t line, uint32_t *out_bp_id, uint64_t *out_pc) {
    if (!dap) return -1;
    uint64_t pc = 0u;
    if (phase_dap_lookup_pc(dap, file_hash, line, &pc) != 0) return -1;
    for (uint32_t i = 0; i < PHASE_DAP_MAX_BPS; i++) {
        if (!dap->bps[i].active) {
            dap->bps[i].active = 1u;
            dap->bps[i].id = dap->next_bp_id++;
            dap->bps[i].file_hash = file_hash;
            dap->bps[i].line = line;
            dap->bps[i].bound_pc = pc;
            if (out_bp_id) *out_bp_id = dap->bps[i].id;
            if (out_pc) *out_pc = pc;
            return 0;
        }
    }
    return -1;
}

int phase_dap_clear_breakpoint(PhaseDapState *dap, uint32_t bp_id) {
    if (!dap) return -1;
    for (uint32_t i = 0; i < PHASE_DAP_MAX_BPS; i++) {
        if (dap->bps[i].active && dap->bps[i].id == bp_id) {
            dap->bps[i].active = 0u;
            return 0;
        }
    }
    return -1;
}

int phase_dap_should_stop(const PhaseDapState *dap, uint64_t pc_offset, uint32_t *out_bp_id, uint32_t *out_line) {
    if (!dap) return 0;
    for (uint32_t i = 0; i < PHASE_DAP_MAX_BPS; i++) {
        if (dap->bps[i].active && dap->bps[i].bound_pc == pc_offset) {
            if (out_bp_id) *out_bp_id = dap->bps[i].id;
            if (out_line) *out_line = dap->bps[i].line;
            return 1;
        }
    }
    return 0;
}

int phase_dap_format_stopped_event(uint32_t thread_id, uint32_t bp_id, uint32_t line, char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0u) return -1;
    int n = snprintf(out_buf, out_cap,
                     "{\"type\":\"event\",\"event\":\"stopped\",\"body\":"
                     "{\"reason\":\"breakpoint\",\"threadId\":%u,\"hitBreakpointIds\":[%u],\"line\":%u}}",
                     thread_id, bp_id, line);
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}

int phase_dap_lookup_source(
    const PhaseDapState *dap,
    uint64_t pc_offset,
    uint64_t *out_file_hash,
    uint32_t *out_line,
    uint32_t *out_col
) {
    if (!dap || !out_file_hash || !out_line || !out_col || dap->num_lines == 0u) {
        return -1;
    }
    int best_idx = -1;
    uint64_t best_pc = 0u;
    for (uint32_t i = 0u; i < dap->num_lines; ++i) {
        uint64_t entry_pc = dap->lines[i].pc_offset;
        if (entry_pc <= pc_offset) {
            if (best_idx < 0 || entry_pc > best_pc) {
                best_idx = (int)i;
                best_pc = entry_pc;
                if (entry_pc == pc_offset) {
                    break;
                }
            }
        }
    }
    if (best_idx < 0) {
        return -1;
    }
    *out_file_hash = dap->lines[best_idx].file_hash;
    *out_line = dap->lines[best_idx].line;
    *out_col = dap->lines[best_idx].column;
    return 0;
}

int phase_dap_format_stack_trace(
    const PhaseDapState *dap,
    const uint64_t *pc_offsets,
    size_t num_frames,
    const char *source_name,
    char *out_buf,
    size_t out_cap
) {
    if (!dap || (!pc_offsets && num_frames > 0u) || !out_buf || out_cap == 0u) {
        return -1;
    }
    const char *src = (source_name && source_name[0] != '\0') ? source_name : "unknown.ph";
    int n = snprintf(out_buf, out_cap, "{\"stackFrames\":[");
    if (n < 0 || (size_t)n >= out_cap) return -1;
    size_t off = (size_t)n;
    for (size_t i = 0u; i < num_frames; i++) {
        uint64_t fh = 0ULL;
        uint32_t line = 0u, col = 0u;
        int ok = phase_dap_lookup_source(dap, pc_offsets[i], &fh, &line, &col);
        if (ok != 0) { fh = 0ULL; line = 0u; col = 0u; }
        n = snprintf(
            out_buf + off,
            out_cap - off,
            "%s{\"id\":%zu,\"pc\":%llu,\"fileHash\":%llu,\"source\":\"%s\",\"line\":%u,\"column\":%u}",
            (i == 0u) ? "" : ",",
            i + 1u,
            (unsigned long long)pc_offsets[i],
            (unsigned long long)fh,
            src,
            line,
            col
        );
        if (n < 0 || (size_t)n >= out_cap - off) return -1;
        off += (size_t)n;
    }
    n = snprintf(out_buf + off, out_cap - off, "],\"totalFrames\":%zu}", num_frames);
    if (n < 0 || (size_t)n >= out_cap - off) return -1;
    off += (size_t)n;
    return (int)off;
}

int phase_lsp_format_code_action_frame(
    uint32_t req_id,
    const char *uri,
    const PhaseLspDiag *diags,
    size_t num_diags,
    char *out_buf,
    size_t out_cap
) {
    if (!uri || (!diags && num_diags > 0u) || !out_buf || out_cap < 64u) return -1;
    char body[4096];
    size_t pos = 0u;
    int n = snprintf(body + pos, sizeof(body) - pos,
                     "{\"jsonrpc\":\"2.0\",\"id\":%u,\"result\":[", req_id);
    if (n < 0 || (size_t)n >= sizeof(body) - pos) return -1;
    pos += (size_t)n;

    size_t emitted = 0u;
    for (size_t i = 0; i < num_diags; ++i) {
        const PhaseLspDiag *d = &diags[i];
        if (!d->has_fix) continue;
        if (emitted > 0u) {
            if (pos + 1u >= sizeof(body)) return -1;
            body[pos++] = ',';
        }
        n = snprintf(
            body + pos, sizeof(body) - pos,
            "{\"title\":\"%s\",\"kind\":\"quickfix\",\"isPreferred\":true,"
            "\"edit\":{\"changes\":{\"%s\":[{\"range\":{\"start\":{\"line\":%u,\"character\":%u},"
            "\"end\":{\"line\":%u,\"character\":%u}},\"newText\":\"%s\"}]}}}",
            d->fix_title, uri,
            d->start.line, d->start.character,
            d->end.line, d->end.character,
            d->fix_new_text
        );
        if (n < 0 || (size_t)n >= sizeof(body) - pos) return -1;
        pos += (size_t)n;
        emitted++;
    }
    if (pos + 2u >= sizeof(body)) return -1;
    body[pos++] = ']';
    body[pos++] = '}';
    body[pos] = '\0';

    int total = snprintf(out_buf, out_cap, "Content-Length: %zu\r\n\r\n%s", pos, body);
    if (total < 0 || (size_t)total >= out_cap) return -1;
    return total;
}

int phase_prof_export_summary_json(const PhaseProfiler *prof, char *out_buf, size_t out_cap) {
    if (!prof || !out_buf || out_cap == 0u) return -1;
    const char *top_path = "";
    uint64_t top_self_ns = 0u;
    for (uint32_t i = 0; i < prof->num_entries; ++i) {
        if (prof->entries[i].self_ns >= top_self_ns) {
            top_self_ns = prof->entries[i].self_ns;
            top_path = prof->entries[i].folded_path;
        }
    }
    int n = snprintf(
        out_buf,
        out_cap,
        "{\"entries\":%u,\"total_alloc_bytes\":%llu,\"total_free_bytes\":%llu,"
        "\"live_bytes\":%llu,\"peak_bytes\":%llu,\"dropped_frames\":%llu,"
        "\"top_path\":\"%s\",\"top_self_ns\":%llu}",
        prof->num_entries,
        (unsigned long long)prof->total_alloc_bytes,
        (unsigned long long)prof->total_free_bytes,
        (unsigned long long)prof->live_bytes,
        (unsigned long long)prof->peak_bytes,
        (unsigned long long)prof->dropped_frames,
        top_path,
        (unsigned long long)top_self_ns
    );
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}

int phase_lsp_format_hover_frame(
    uint32_t req_id,
    const char *symbol,
    const char *proof_status,
    PhaseLspPos start,
    PhaseLspPos end,
    char *out_buf,
    size_t out_cap
) {
    if (!symbol || !proof_status || !out_buf || out_cap < 64u) return -1;
    char body[512];
    int blen = snprintf(
        body, sizeof(body),
        "{\"jsonrpc\":\"2.0\",\"id\":%u,\"result\":{\"contents\":{\"kind\":\"markdown\","
        "\"value\":\"```phase\\n%s\\n```\\n%s\"},"
        "\"range\":{\"start\":{\"line\":%u,\"character\":%u},"
        "\"end\":{\"line\":%u,\"character\":%u}}}}",
        req_id, symbol, proof_status,
        start.line, start.character, end.line, end.character
    );
    if (blen < 0 || (size_t)blen >= sizeof(body)) return -1;
    int total = snprintf(out_buf, out_cap, "Content-Length: %d\r\n\r\n%s", blen, body);
    if (total < 0 || (size_t)total >= out_cap) return -1;
    return total;
}

int phase_lsp_format_definition_frame(
    uint32_t req_id,
    const char *target_uri,
    PhaseLspPos start,
    PhaseLspPos end,
    char *out_buf,
    size_t out_cap
) {
    if (!target_uri || !out_buf || out_cap == 0u) return -1;
    char body[512];
    int body_len = snprintf(
        body,
        sizeof(body),
        "{\"jsonrpc\":\"2.0\",\"id\":%u,\"result\":{\"uri\":\"%s\","
        "\"range\":{\"start\":{\"line\":%u,\"character\":%u},"
        "\"end\":{\"line\":%u,\"character\":%u}}}}",
        req_id,
        target_uri,
        start.line,
        start.character,
        end.line,
        end.character
    );
    if (body_len < 0 || (size_t)body_len >= sizeof(body)) return -1;
    int total = snprintf(
        out_buf,
        out_cap,
        "Content-Length: %d\r\n\r\n%s",
        body_len,
        body
    );
    if (total < 0 || (size_t)total >= out_cap) return -1;
    return total;
}

static int lsp_json_escape_str(const char *src, char *dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0u) return -1;
    size_t pos = 0u;
    for (size_t i = 0u; src[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)src[i];
        const char *esc = NULL;
        char ubuf[7];
        if (c == '"') esc = "\\\"";
        else if (c == '\\') esc = "\\\\";
        else if (c == '\b') esc = "\\b";
        else if (c == '\f') esc = "\\f";
        else if (c == '\n') esc = "\\n";
        else if (c == '\r') esc = "\\r";
        else if (c == '\t') esc = "\\t";
        else if (c < 0x20u) {
            snprintf(ubuf, sizeof(ubuf), "\\u%04x", (unsigned)c);
            esc = ubuf;
        }
        if (esc) {
            size_t elen = strlen(esc);
            if (pos + elen >= dst_cap) return -1;
            memcpy(dst + pos, esc, elen);
            pos += elen;
        } else {
            if (pos + 1u >= dst_cap) return -1;
            dst[pos++] = (char)c;
        }
    }
    dst[pos] = '\0';
    return (int)pos;
}

int phase_lsp_format_document_symbol_frame(
    uint32_t req_id,
    const char *sym_name,
    uint32_t lsp_kind,
    PhaseLspPos start,
    PhaseLspPos end,
    char *out_buf,
    size_t out_cap
) {
    if (!sym_name || sym_name[0] == '\0' || !out_buf || out_cap == 0u) return -1;
    char esc_name[192];
    if (lsp_json_escape_str(sym_name, esc_name, sizeof(esc_name)) < 0) return -1;
    char body[512];
    int body_len = snprintf(
        body,
        sizeof(body),
        "{\"jsonrpc\":\"2.0\",\"id\":%u,\"result\":[{\"name\":\"%s\",\"kind\":%u,"
        "\"range\":{\"start\":{\"line\":%u,\"character\":%u},\"end\":{\"line\":%u,\"character\":%u}},"
        "\"selectionRange\":{\"start\":{\"line\":%u,\"character\":%u},\"end\":{\"line\":%u,\"character\":%u}}}]}",
        req_id,
        esc_name,
        lsp_kind,
        start.line, start.character, end.line, end.character,
        start.line, start.character, end.line, end.character
    );
    if (body_len < 0 || (size_t)body_len >= sizeof(body)) return -1;
    int total = snprintf(
        out_buf,
        out_cap,
        "Content-Length: %d\r\n\r\n%s",
        body_len,
        body
    );
    if (total < 0 || (size_t)total >= out_cap) return -1;
    return total;
}

int phase_lsp_format_completion_item_frame(
    uint32_t req_id,
    const char *label,
    uint32_t lsp_kind,
    const char *detail,
    char *out_buf,
    size_t out_cap
) {
    if (!label || !detail || !out_buf || out_cap == 0u) {
        return -1;
    }
    char esc_label[256];
    char esc_detail[512];
    if (lsp_json_escape_str(label, esc_label, sizeof(esc_label)) < 0 ||
        lsp_json_escape_str(detail, esc_detail, sizeof(esc_detail)) < 0) {
        return -1;
    }
    char body[1024];
    int body_len = snprintf(
        body, sizeof(body),
        "{\"jsonrpc\":\"2.0\",\"id\":%u,\"result\":{\"isIncomplete\":false,\"items\":[{\"label\":\"%s\",\"kind\":%u,\"detail\":\"%s\"}]}}",
        req_id, esc_label, lsp_kind, esc_detail
    );
    if (body_len < 0 || (size_t)body_len >= sizeof(body)) {
        return -1;
    }
    int total = snprintf(out_buf, out_cap, "Content-Length: %d\r\n\r\n%s", body_len, body);
    if (total < 0 || (size_t)total >= out_cap) {
        return -1;
    }
    return total;
}
