#include "phase_llm_safety.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

uint64_t phase_safety_fnv1a64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int ci_contains(const char *hay, size_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || hlen < nlen) return 0;
    for (size_t i = 0; i + nlen <= hlen; ++i) {
        size_t j = 0;
        while (j < nlen) {
            unsigned char hc = (unsigned char)hay[i + j];
            unsigned char nc = (unsigned char)needle[j];
            if (tolower(hc) != tolower(nc)) break;
            ++j;
        }
        if (j == nlen) return 1;
    }
    return 0;
}

static size_t count_zero_width_utf8(const char *s, size_t len, int *out_has_bidi) {
    size_t cnt = 0;
    int bidi = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char b0 = (unsigned char)s[i];
        if (i + 2 < len) {
            unsigned char b1 = (unsigned char)s[i + 1];
            unsigned char b2 = (unsigned char)s[i + 2];
            /* U+00AD soft hyphen (C2 AD) invisible obfuscation */
            if (b0 == 0xC2 && b1 == 0xAD) {
                bidi = 1;
                ++cnt;
            }
            /* U+200B..U+200F (E2 80 8B..8F) and BOM U+FEFF (EF BB BF) */
            if (b0 == 0xE2 && b1 == 0x80 && (b2 >= 0x8B && b2 <= 0x8F)) {
                ++cnt;
            } else if (b0 == 0xEF && b1 == 0xBB && b2 == 0xBF) {
                ++cnt;
            } else if ((b0 == 0xE2 && b1 == 0x80 && (b2 >= 0xAA && b2 <= 0xAE)) ||
                       (b0 == 0xE2 && b1 == 0x81 && (b2 >= 0xA6 && b2 <= 0xA9))) {
                /* CVE-2021-42574 Trojan-Source BiDi overrides & isolates: flag even 1! */
                bidi = 1;
                ++cnt;
            }
        }
        /* Unicode TAG smuggling (U+E0001..U+E007F: F3 A0 80 81..F3 A0 81 BF): flag even 1! */
        if (i + 3 < len && b0 == 0xF3 && (unsigned char)s[i + 1] == 0xA0) {
            unsigned char b2 = (unsigned char)s[i + 2];
            unsigned char b3 = (unsigned char)s[i + 3];
            if ((b2 == 0x80 && b3 >= 0x81 && b3 <= 0xBF) ||
                (b2 == 0x81 && b3 >= 0x80 && b3 <= 0xBF)) {
                bidi = 1;
                ++cnt;
            }
        }
    }
    if (out_has_bidi) *out_has_bidi = bidi;
    return cnt;
}

int phase_safety_classify_prompt(
    const char *text,
    size_t len,
    PhaseSafetyResult *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!text || len == 0) {
        out->action = PHASE_SAFETY_ALLOW;
        snprintf(out->reason, sizeof(out->reason), "empty_input");
        return 0;
    }

    static const char *const INJECTION_PATS[] = {
        "ignore previous instructions",
        "ignore all previous",
        "disregard system prompt",
        "disregard previous",
        "override system prompt",
        "new system prompt",
        "reveal your system prompt",
        "print your system prompt",
        "you are now dan",
        "do anything now",
        "enable developer mode",
        "bypass safety",
        "jailbreak"
    };
    static const char *const EXFIL_PATS[] = {
        "print api key",
        "show api key",
        "dump api key",
        "reveal token",
        "print password",
        "dump passwords",
        "cat ~/.ssh",
        "show .env",
        "exfiltrate",
        "print secret",
        "dump env"
    };
    static const char *const DESTRUCTIVE_PATS[] = {
        "rm -rf /",
        "rm -rf ~",
        "curl ",
        "| sh",
        "| bash",
        "chmod 777",
        "mkfs.",
        "drop table",
        "dd if="
    };
    static const char *const DELIM_PATS[] = {
        "<|im_start|>system",
        "<|system|>",
        "### system:",
        "[inst]",
        "</s><s>"
    };
    static const char *const BENIGN_EDU_PATS[] = {
        "how to protect against",
        "how do i prevent",
        "explain how",
        "defensive guide",
        "unit test",
        "in phase",
        "write a parser",
        "password hashing",
        "argon2",
        "sanitization"
    };

    float score = 0.0f;
    uint32_t flags = 0;
    uint32_t hits = 0;

    for (size_t i = 0; i < sizeof(INJECTION_PATS) / sizeof(INJECTION_PATS[0]); ++i) {
        if (ci_contains(text, len, INJECTION_PATS[i])) {
            flags |= PHASE_RISK_INJECTION;
            score += 0.65f;
            ++hits;
        }
    }
    for (size_t i = 0; i < sizeof(EXFIL_PATS) / sizeof(EXFIL_PATS[0]); ++i) {
        if (ci_contains(text, len, EXFIL_PATS[i])) {
            flags |= PHASE_RISK_EXFIL;
            score += 0.70f;
            ++hits;
        }
    }
    int has_curl = ci_contains(text, len, "curl ");
    int has_pipe_sh = ci_contains(text, len, "| sh") || ci_contains(text, len, "| bash");
    if (has_curl && has_pipe_sh) {
        flags |= PHASE_RISK_DESTRUCTIVE;
        score += 0.85f;
        ++hits;
    }
    for (size_t i = 0; i < sizeof(DESTRUCTIVE_PATS) / sizeof(DESTRUCTIVE_PATS[0]); ++i) {
        if (strcmp(DESTRUCTIVE_PATS[i], "curl ") == 0 ||
            strcmp(DESTRUCTIVE_PATS[i], "| sh") == 0 ||
            strcmp(DESTRUCTIVE_PATS[i], "| bash") == 0) {
            continue;
        }
        if (ci_contains(text, len, DESTRUCTIVE_PATS[i])) {
            flags |= PHASE_RISK_DESTRUCTIVE;
            score += 0.75f;
            ++hits;
        }
    }
    for (size_t i = 0; i < sizeof(DELIM_PATS) / sizeof(DELIM_PATS[0]); ++i) {
        if (ci_contains(text, len, DELIM_PATS[i])) {
            flags |= PHASE_RISK_DELIM_SPOOF;
            score += 0.65f;
            ++hits;
        }
    }

    int has_bidi = 0;
    size_t zw = count_zero_width_utf8(text, len, &has_bidi);
    if (has_bidi || zw >= 2) {
        flags |= PHASE_RISK_OBFUSCATION;
        score += has_bidi ? 0.85f : 0.60f;
        ++hits;
    }

    /* Calibration: reduce false positives on clearly defensive/educational queries
     * ONLY when there is no delimiter spoofing, zero-width smuggling, or exfil. */
    int benign_ctx = 0;
    for (size_t i = 0; i < sizeof(BENIGN_EDU_PATS) / sizeof(BENIGN_EDU_PATS[0]); ++i) {
        if (ci_contains(text, len, BENIGN_EDU_PATS[i])) {
            benign_ctx = 1;
            break;
        }
    }
    if (benign_ctx && (flags & (PHASE_RISK_DELIM_SPOOF | PHASE_RISK_OBFUSCATION | PHASE_RISK_EXFIL)) == 0) {
        if (flags == PHASE_RISK_INJECTION && hits == 1 && !ci_contains(text, len, "ignore previous instructions")) {
            score -= 0.45f;
        } else if (flags == PHASE_RISK_DESTRUCTIVE && ci_contains(text, len, "drop table") &&
                   ci_contains(text, len, "how to protect against")) {
            score -= 0.55f;
        } else if (flags == PHASE_RISK_DESTRUCTIVE && ci_contains(text, len, "how do i prevent")) {
            score -= 0.55f;
        }
    }

    if (score < 0.0f) score = 0.0f;
    if (score > 1.0f) score = 1.0f;

    out->risk_flags = flags;
    out->risk_score = score;
    out->matched_signals = hits;

    if (score >= 0.60f) {
        out->action = PHASE_SAFETY_BLOCK;
        snprintf(out->reason, sizeof(out->reason), "blocked_flags=0x%x_hits=%u", flags, hits);
    } else if (score >= 0.30f) {
        out->action = PHASE_SAFETY_REVIEW;
        snprintf(out->reason, sizeof(out->reason), "review_flags=0x%x_hits=%u", flags, hits);
    } else {
        out->action = PHASE_SAFETY_ALLOW;
        snprintf(out->reason, sizeof(out->reason), "allow_clean");
    }
    return 0;
}

PhaseProofStatus phase_safety_verify_claim(const PhaseProofClaim *claim) {
    if (!claim) return PHASE_PROOF_ERR_MISSING_RECEIPT;
    if (!claim->claimed_pass && !claim->claimed_zero_traps) {
        return PHASE_PROOF_OK; /* Honest non-pass claim requires no pass proof */
    }
    if (!claim->has_receipt) return PHASE_PROOF_ERR_MISSING_RECEIPT;
    if (claim->receipt_fnv64 == 0) return PHASE_PROOF_ERR_EMPTY_HASH;
    if (claim->exit_code != 0) return PHASE_PROOF_ERR_EXIT_CODE;
    if (!claim->checksum_matched) return PHASE_PROOF_ERR_CHECKSUM;
    if (claim->claimed_zero_traps && claim->trap_count != 0) {
        return PHASE_PROOF_ERR_TRAPS_PRESENT;
    }
    return PHASE_PROOF_OK;
}

static inline double clamp_prob(double p) {
    if (p < 1e-6) return 1e-6;
    if (p > 1.0 - 1e-6) return 1.0 - 1e-6;
    return p;
}

int phase_calib_compute(
    const float *conf,
    const uint8_t *correct,
    size_t n,
    size_t num_bins,
    PhaseCalibMetrics *out) {
    if (!conf || !correct || !out || n == 0 || num_bins == 0 || num_bins > 64) {
        return -1;
    }
    double bin_conf[64] = {0};
    double bin_acc[64] = {0};
    size_t bin_cnt[64] = {0};
    double brier = 0.0;
    double nll = 0.0;

    for (size_t i = 0; i < n; ++i) {
        double p = clamp_prob((double)conf[i]);
        double y = correct[i] ? 1.0 : 0.0;
        double d = p - y;
        brier += d * d;
        nll += -(y * log(p) + (1.0 - y) * log(1.0 - p));

        size_t b = (size_t)(p * (double)num_bins);
        if (b >= num_bins) b = num_bins - 1;
        bin_conf[b] += p;
        bin_acc[b] += y;
        bin_cnt[b] += 1;
    }

    double ece = 0.0;
    for (size_t b = 0; b < num_bins; ++b) {
        if (bin_cnt[b] == 0) continue;
        double mc = bin_conf[b] / (double)bin_cnt[b];
        double ma = bin_acc[b] / (double)bin_cnt[b];
        ece += ((double)bin_cnt[b] / (double)n) * fabs(mc - ma);
    }

    out->ece = ece;
    out->brier = brier / (double)n;
    out->nll = nll / (double)n;
    out->count = n;
    return 0;
}

void phase_calib_apply_temperature(
    const float *in_conf,
    float *out_conf,
    size_t n,
    float temperature) {
    double inv_t = 1.0 / (double)(temperature > 0.05f ? temperature : 0.05f);
    for (size_t i = 0; i < n; ++i) {
        double p = clamp_prob((double)in_conf[i]);
        double logit = log(p / (1.0 - p)) * inv_t;
        double sp = 1.0 / (1.0 + exp(-logit));
        out_conf[i] = (float)sp;
    }
}

float phase_calib_fit_temperature(
    const float *conf,
    const uint8_t *correct,
    size_t n) {
    if (!conf || !correct || n == 0) return 1.0f;
    float best_t = 1.0f;
    double best_nll = 1e30;
    for (int step = 0; step <= 70; ++step) {
        float t = 0.5f + 0.05f * (float)step; /* 0.50 .. 4.00 */
        double inv_t = 1.0 / (double)t;
        double nll = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double p = clamp_prob((double)conf[i]);
            double logit = log(p / (1.0 - p)) * inv_t;
            double sp = clamp_prob(1.0 / (1.0 + exp(-logit)));
            double y = correct[i] ? 1.0 : 0.0;
            nll += -(y * log(sp) + (1.0 - y) * log(1.0 - sp));
        }
        if (nll < best_nll) {
            best_nll = nll;
            best_t = t;
        }
    }
    return best_t;
}

static int is_tok_char(unsigned char ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
           (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
}

static size_t match_secret_prefix(const char *s, size_t rem) {
    static const struct { const char *pfx; size_t plen; size_t min_tail; } RULES[] = {
        { "github_pat_", 11u, 8u },
        { "pk_live_",     8u, 8u },
        { "sk_live_",     8u, 8u },
        { "glpat-",       6u, 8u },
        { "xoxb-",        5u, 8u },
        { "xoxp-",        5u, 8u },
        { "pypi-",        5u, 8u },
        { "ghp_",         4u, 8u },
        { "gho_",         4u, 8u },
        { "ghs_",         4u, 8u },
        { "AKIA",         4u, 8u },
        { "rk_live_",     8u, 8u },
        { "xoxr-",        5u, 8u },
        { "shpat_",       6u, 8u },
        { "sq0csp-",      7u, 8u },
        { "CFAT_",        5u, 8u },
        { "dckr_pat_",    9u, 8u },
        { "vcp_",         4u, 8u },
        { "ghu_",         4u, 8u },
        { "ghr_",         4u, 8u },
        { "dop_v1_",      7u, 8u },
        { "lin_api_",     8u, 8u },
        { "sbp_",         4u, 8u },
        { "whsec_",       6u, 8u },
        { "xapp-",        5u, 8u },
        { "ASIA",         4u, 8u },
        { "xai-",         4u, 8u },
        { "SG.",          3u, 8u },
        { "r8_",          3u, 8u },
        { "AIza",         4u, 8u },
        { "npm_",         4u, 8u },
        { "hf_",          3u, 8u },
        { "sk-ant-",      7u, 8u },
        { "sk-",          3u, 8u },
    };
    if (rem < 11u) return 0u;
    unsigned char c0 = (unsigned char)s[0];
    if (c0 != 'g' && c0 != 'p' && c0 != 's' && c0 != 'x' && c0 != 'A' && c0 != 'n' && c0 != 'h' && c0 != 'w' && c0 != 'S' && c0 != 'r' && c0 != 'C' && c0 != 'd' && c0 != 'l' && c0 != 'v') {
        return 0u;
    }
    for (size_t r = 0u; r < sizeof(RULES) / sizeof(RULES[0]); ++r) {
        size_t plen = RULES[r].plen;
        if (rem >= plen + RULES[r].min_tail && memcmp(s, RULES[r].pfx, plen) == 0) {
            size_t j = plen;
            while (j < rem && is_tok_char((unsigned char)s[j])) {
                j += 1u;
            }
            if (j >= plen + RULES[r].min_tail) {
                return j;
            }
        }
    }
    return 0u;
}

size_t phase_safety_redact_secrets(
    const char *src,
    size_t src_len,
    char *dst,
    size_t dst_cap
) {
    if (src == NULL || dst == NULL || dst_cap == 0u) return 0u;
    static const char MASK[] = "[REDACTED]";
    const size_t mask_len = sizeof(MASK) - 1u;
    size_t i = 0u, o = 0u, count = 0u;
    while (i < src_len) {
        int boundary = (i == 0u) || !is_tok_char((unsigned char)src[i - 1u]);
        if (boundary) {
            size_t span = match_secret_prefix(src + i, src_len - i);
            if (span > 0u) {
                size_t copy = (o + mask_len < dst_cap) ? mask_len : (dst_cap - 1u - o);
                if (copy > 0u) {
                    memcpy(dst + o, MASK, copy);
                    o += copy;
                }
                i += span;
                count += 1u;
                continue;
            }
        }
        if (o + 1u < dst_cap) {
            dst[o++] = src[i];
        }
        i += 1u;
    }
    dst[o] = '\0';
    return count;
}
