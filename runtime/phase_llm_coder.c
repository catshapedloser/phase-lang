#include <stdio.h>
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_llm_coder.h"

#include <string.h>

uint64_t phase_coder_fnv1a(const char *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    if (data == NULL) return h;
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint64_t)(unsigned char)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool is_ident_start(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static bool is_ident_char(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

static void record_sym(
    phase_coder_index_t *idx,
    phase_sym_kind_t kind,
    uint32_t line,
    uint32_t offset,
    const char *name,
    size_t nlen
) {
    if (idx->count >= PHASE_CODER_MAX_SYMS || nlen == 0u) return;
    if (nlen >= PHASE_CODER_MAX_NAME) nlen = PHASE_CODER_MAX_NAME - 1u;
    phase_sym_entry_t *e = &idx->syms[idx->count++];
    e->kind = kind;
    e->line = line;
    e->offset = offset;
    memcpy(e->name, name, nlen);
    e->name[nlen] = '\0';
    e->hash = phase_coder_fnv1a(e->name, nlen);
}

size_t phase_coder_index_buf(phase_coder_index_t *idx, const char *src, size_t len) {
    if (idx == NULL) return 0u;
    idx->count = 0u;
    if (src == NULL || len == 0u) return 0u;

    uint32_t line = 1u;
    size_t i = 0u;
    while (i < len) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\n') {
            line += 1u;
            i += 1u;
            continue;
        }
        /* Skip // line comments */
        if (c == '/' && i + 1u < len && src[i + 1u] == '/') {
            i += 2u;
            while (i < len && src[i] != '\n') i += 1u;
            continue;
        }
        /* Skip block comments while preserving line count */
        if (c == '/' && i + 1u < len && src[i + 1u] == '*') {
            i += 2u;
            while (i < len) {
                if (src[i] == '\n') line += 1u;
                if (src[i] == '*' && i + 1u < len && src[i + 1u] == '/') {
                    i += 2u;
                    break;
                }
                i += 1u;
            }
            continue;
        }
        /* Skip double-quoted string literals with escapes while preserving line count */
        if (c == '"') {
            i += 1u;
            while (i < len) {
                if (src[i] == '\\' && i + 1u < len) {
                    if (src[i + 1u] == '\n') line += 1u;
                    i += 2u;
                    continue;
                }
                if (src[i] == '\n') line += 1u;
                if (src[i] == '"') {
                    i += 1u;
                    break;
                }
                i += 1u;
            }
            continue;
        }
        if (is_ident_start(c)) {
            size_t ws = i;
            while (i < len && is_ident_char((unsigned char)src[i])) i += 1u;
            size_t wl = i - ws;
            phase_sym_kind_t kind = 0;
            if (wl == 2u && memcmp(src + ws, "fn", 2u) == 0) kind = PHASE_SYM_FN;
            else if (wl == 6u && memcmp(src + ws, "struct", 6u) == 0) kind = PHASE_SYM_STRUCT;
            else if (wl == 4u && memcmp(src + ws, "enum", 4u) == 0) kind = PHASE_SYM_ENUM;

            if (kind != 0) {
                size_t j = i;
                while (j < len && (src[j] == ' ' || src[j] == '\t')) j += 1u;
                if (j < len && is_ident_start((unsigned char)src[j])) {
                    size_t ns = j;
                    while (j < len && is_ident_char((unsigned char)src[j])) j += 1u;
                    record_sym(idx, kind, line, (uint32_t)ws, src + ns, j - ns);
                    i = j;
                    continue;
                }
            }
            continue;
        }
        i += 1u;
    }
    return idx->count;
}

const phase_sym_entry_t *phase_coder_find_sym(const phase_coder_index_t *idx, const char *name) {
    if (idx == NULL || name == NULL) return NULL;
    size_t nlen = strlen(name);
    uint64_t h = phase_coder_fnv1a(name, nlen);
    for (size_t i = 0u; i < idx->count; ++i) {
        if (idx->syms[i].hash == h && strcmp(idx->syms[i].name, name) == 0) {
            return &idx->syms[i];
        }
    }
    return NULL;
}

phase_patch_result_t phase_coder_apply_patch(
    const char *src,
    size_t src_len,
    const char *old_text,
    size_t old_len,
    const char *new_text,
    size_t new_len,
    char *out_buf,
    size_t out_cap
) {
    phase_patch_result_t res;
    memset(&res, 0, sizeof(res));
    if (src == NULL || old_text == NULL || new_text == NULL || out_buf == NULL || old_len == 0u) {
        res.status = PHASE_PATCH_BAD_ARGS;
        return res;
    }
    res.before_hash = phase_coder_fnv1a(src, src_len);

    size_t hits = 0u;
    size_t first_off = 0u;
    if (old_len <= src_len) {
        for (size_t i = 0u; i <= src_len - old_len; ++i) {
            if (memcmp(src + i, old_text, old_len) == 0) {
                if (hits == 0u) first_off = i;
                hits += 1u;
                if (hits > 1u) {
                    res.status = PHASE_PATCH_AMBIGUOUS;
                    return res;
                }
            }
        }
    }
    if (hits == 0u) {
        res.status = PHASE_PATCH_NOT_FOUND;
        return res;
    }

    size_t needed = (src_len - old_len) + new_len;
    if (needed + 1u > out_cap) {
        res.status = PHASE_PATCH_OVERFLOW;
        return res;
    }

    memcpy(out_buf, src, first_off);
    memcpy(out_buf + first_off, new_text, new_len);
    size_t tail = src_len - (first_off + old_len);
    memcpy(out_buf + first_off + new_len, src + first_off + old_len, tail);
    out_buf[needed] = '\0';

    res.status = PHASE_PATCH_OK;
    res.out_len = needed;
    res.match_offset = first_off;
    res.after_hash = phase_coder_fnv1a(out_buf, needed);
    return res;
}

void phase_repair_init(phase_repair_state_t *st, uint32_t max_attempts) {
    if (st == NULL) return;
    memset(st, 0, sizeof(*st));
    st->max_attempts = (max_attempts == 0u) ? 4u : max_attempts;
}

phase_repair_action_t phase_repair_next(
    phase_repair_state_t *st,
    int err_code,
    const char *diag_msg
) {
    if (st == NULL || err_code == 0) return PHASE_REPAIR_NONE;
    if (st->attempt >= st->max_attempts) return PHASE_REPAIR_ABORT_MAX;

    uint64_t dh = phase_coder_fnv1a(diag_msg ? diag_msg : "", diag_msg ? strlen(diag_msg) : 0u);
    dh ^= (uint64_t)(uint32_t)err_code * 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0u; i < st->seen_count; ++i) {
        if (st->seen_diag_hashes[i] == dh) {
            return PHASE_REPAIR_ABORT_LOOP;
        }
    }
    if (st->seen_count < PHASE_CODER_MAX_HISTORY) {
        st->seen_diag_hashes[st->seen_count++] = dh;
    }
    st->attempt += 1u;

    /* Maps phasec_self.ph error codes to targeted deterministic repair actions. */
    switch (err_code) {
        case 4: return PHASE_REPAIR_INSERT_DELIM; /* E_PARSE_EXPECTED_DELIM */
        case 5: return PHASE_REPAIR_FIX_VAR;      /* E_TYPE_UNDEF_VAR */
        case 7: return PHASE_REPAIR_FIX_ARITY;    /* E_TYPE_ARITY_MISMATCH */
        case 8: return PHASE_REPAIR_GUARD_DIV;    /* E_PROOF_DIV_BY_ZERO */
        default: return PHASE_REPAIR_FIX_VAR;
    }
}

phase_multi_patch_result_t phase_coder_apply_patches(
    const char *src,
    size_t src_len,
    const phase_patch_hunk_t *hunks,
    size_t hunk_count,
    char *out_buf,
    char *scratch_buf,
    size_t buf_cap
) {
    phase_multi_patch_result_t res;
    memset(&res, 0, sizeof(res));
    if (src == NULL || out_buf == NULL || scratch_buf == NULL || buf_cap == 0u ||
        (hunk_count > 0u && hunks == NULL)) {
        res.status = PHASE_PATCH_BAD_ARGS;
        return res;
    }
    res.before_hash = phase_coder_fnv1a(src, src_len);
    if (hunk_count == 0u) {
        if (src_len > buf_cap) {
            res.status = PHASE_PATCH_OVERFLOW;
            return res;
        }
        memcpy(out_buf, src, src_len);
        res.status = PHASE_PATCH_OK;
        res.out_len = src_len;
        res.after_hash = res.before_hash;
        return res;
    }

    const char *cur_in = src;
    size_t cur_len = src_len;
    char *cur_out = scratch_buf;

    for (size_t i = 0u; i < hunk_count; ++i) {
        phase_patch_result_t step = phase_coder_apply_patch(
            cur_in, cur_len,
            hunks[i].old_text, hunks[i].old_len,
            hunks[i].new_text, hunks[i].new_len,
            cur_out, buf_cap
        );
        if (step.status != PHASE_PATCH_OK) {
            /* Rollback: restore original source into out_buf unchanged */
            if (src_len <= buf_cap) {
                memcpy(out_buf, src, src_len);
                res.out_len = src_len;
            }
            res.status = step.status;
            res.failed_hunk_idx = i;
            res.after_hash = res.before_hash;
            return res;
        }
        cur_in = cur_out;
        cur_len = step.out_len;
        cur_out = (cur_out == scratch_buf) ? out_buf : scratch_buf;
    }

    if (cur_in != out_buf) {
        memcpy(out_buf, cur_in, cur_len);
    }
    res.status = PHASE_PATCH_OK;
    res.applied_count = hunk_count;
    res.out_len = cur_len;
    res.after_hash = phase_coder_fnv1a(out_buf, cur_len);
    return res;
}

bool phase_coder_extract_sym_slice(
    const phase_coder_index_t *idx,
    const char *src,
    size_t src_len,
    const char *name,
    phase_sym_slice_t *out_slice
) {
    if (!idx || !src || !name || !out_slice) return false;
    const phase_sym_entry_t *ent = phase_coder_find_sym(idx, name);
    if (!ent || ent->offset >= src_len) return false;

    size_t start = (size_t)ent->offset;
    uint32_t cur_line = ent->line;
    /* Rewind start to beginning of symbol declaration line for clean context */
    while (start > 0u && src[start - 1u] != '\n') {
        start--;
    }

    size_t i = (size_t)ent->offset;
    int depth = 0;
    bool seen_open = false;
    bool in_line_cmt = false;
    bool in_blk_cmt = false;
    bool in_str = false;

    while (i < src_len) {
        char c = src[i];
        char n = (i + 1u < src_len) ? src[i + 1u] : '\0';
        if (c == '\n') {
            cur_line++;
            in_line_cmt = false;
            i++;
            continue;
        }
        if (in_line_cmt) {
            i++;
            continue;
        }
        if (in_blk_cmt) {
            if (c == '*' && n == '/') { in_blk_cmt = false; i += 2u; continue; }
            i++;
            continue;
        }
        if (in_str) {
            if (c == '\\' && i + 1u < src_len) { i += 2u; continue; }
            if (c == '"') in_str = false;
            i++;
            continue;
        }
        if (c == '/' && n == '/') { in_line_cmt = true; i += 2u; continue; }
        if (c == '/' && n == '*') { in_blk_cmt = true; i += 2u; continue; }
        if (c == '"') { in_str = true; i++; continue; }
        if (c == '{') {
            depth++;
            seen_open = true;
        } else if (c == '}' && seen_open) {
            depth--;
            if (depth == 0) {
                out_slice->offset = start;
                out_slice->len = (i + 1u) - start;
                out_slice->start_line = ent->line;
                out_slice->end_line = cur_line;
                return true;
            }
        }
        i++;
    }
    return false;
}

int phase_coder_format_patch_receipt_json(
    const phase_multi_patch_result_t *res,
    char *out_buf,
    size_t out_cap
) {
    if (!res || !out_buf || out_cap == 0u) return -1;
    int changed = (res->status == PHASE_PATCH_OK && res->before_hash != res->after_hash) ? 1 : 0;
    int n = snprintf(
        out_buf,
        out_cap,
        "{\"status\":%d,\"applied_count\":%zu,\"failed_hunk_idx\":%zu,"
        "\"out_len\":%zu,\"before_hash\":\"%016llx\",\"after_hash\":\"%016llx\","
        "\"changed\":%s}",
        (int)res->status,
        res->applied_count,
        res->failed_hunk_idx,
        res->out_len,
        (unsigned long long)res->before_hash,
        (unsigned long long)res->after_hash,
        changed ? "true" : "false"
    );
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}

static const char *phase_sym_kind_str(phase_sym_kind_t k) {
    switch (k) {
        case PHASE_SYM_FN:     return "fn";
        case PHASE_SYM_STRUCT: return "struct";
        case PHASE_SYM_ENUM:   return "enum";
        default:               return "unknown";
    }
}

int phase_coder_format_sym_index_json(
    const phase_coder_index_t *idx,
    char *out_buf,
    size_t out_cap
) {
    if (!idx || !out_buf || out_cap < 3u) return -1;
    size_t pos = 0u;
    out_buf[pos++] = '[';
    for (size_t i = 0u; i < idx->count; ++i) {
        const phase_sym_entry_t *e = &idx->syms[i];
        int n = snprintf(
            out_buf + pos,
            out_cap - pos,
            "%s{\"name\":\"%s\",\"kind\":\"%s\",\"line\":%u,\"offset\":%u,\"hash\":\"%016llx\"}",
            (i == 0u) ? "" : ",",
            e->name,
            phase_sym_kind_str(e->kind),
            e->line,
            e->offset,
            (unsigned long long)e->hash
        );
        if (n < 0 || (size_t)n >= out_cap - pos) return -1;
        pos += (size_t)n;
    }
    if (pos + 2u > out_cap) return -1;
    out_buf[pos++] = ']';
    out_buf[pos] = '\0';
    return (int)pos;
}

int phase_coder_format_sym_slice_json(
    const char *name,
    const phase_sym_slice_t *slice,
    uint64_t slice_hash,
    char *out_buf,
    size_t out_cap
) {
    if (!name || !slice || !out_buf || out_cap == 0u) return -1;
    if (slice->start_line > slice->end_line) return -1;
    size_t pos = 0u;
    const char *pfx = "{\"name\":\"";
    size_t pfx_len = strlen(pfx);
    if (pos + pfx_len >= out_cap) return -1;
    memcpy(out_buf + pos, pfx, pfx_len);
    pos += pfx_len;

    for (const unsigned char *p = (const unsigned char *)name; *p; ++p) {
        if (*p == '"' || *p == '\\') {
            if (pos + 2u >= out_cap) return -1;
            out_buf[pos++] = '\\';
            out_buf[pos++] = (char)*p;
        } else if (*p < 0x20u) {
            int wn = snprintf(out_buf + pos, out_cap - pos, "\\u%04x", (unsigned)*p);
            if (wn < 0 || (size_t)wn >= out_cap - pos) return -1;
            pos += (size_t)wn;
        } else {
            if (pos + 1u >= out_cap) return -1;
            out_buf[pos++] = (char)*p;
        }
    }

    int wn = snprintf(
        out_buf + pos,
        out_cap - pos,
        "\",\"start_line\":%u,\"end_line\":%u,\"offset\":%zu,\"len\":%zu,\"hash\":\"%016llx\"}",
        (unsigned)slice->start_line,
        (unsigned)slice->end_line,
        slice->offset,
        slice->len,
        (unsigned long long)slice_hash
    );
    if (wn < 0 || (size_t)wn >= out_cap - pos) return -1;
    pos += (size_t)wn;
    return (int)pos;
}

int phase_coder_format_repair_step_json(
    uint32_t attempt,
    uint32_t max_attempts,
    int status_code,
    uint64_t diag_hash,
    char *out_buf,
    size_t out_cap
) {
    if (!out_buf || out_cap == 0u || max_attempts == 0u || attempt > max_attempts) {
        return -1;
    }
    const char *st = "exhausted";
    if (status_code == 0) st = "ok";
    else if (status_code == 1) st = "retry";
    else if (status_code == 2) st = "cycle";
    int n = snprintf(
        out_buf, out_cap,
        "{\"attempt\":%u,\"max_attempts\":%u,\"status\":\"%s\",\"diag_hash\":\"%016llx\"}",
        (unsigned)attempt,
        (unsigned)max_attempts,
        st,
        (unsigned long long)diag_hash
    );
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}

int phase_coder_verify_patch_bounds(
    uint32_t orig_lines,
    uint32_t start_line,
    uint32_t end_line,
    uint32_t replacement_lines,
    uint32_t max_delta_lines,
    uint32_t max_deleted_lines
) {
    if (orig_lines == 0u || start_line == 0u || end_line < start_line) {
        return -1;
    }
    if (end_line > orig_lines) {
        return -2;
    }
    uint32_t span_lines = (end_line - start_line) + 1u;
    if (replacement_lines > span_lines &&
        (replacement_lines - span_lines) > max_delta_lines) {
        return -3;
    }
    if (span_lines > replacement_lines &&
        (span_lines - replacement_lines) > max_deleted_lines) {
        return -4;
    }
    return 0;
}
