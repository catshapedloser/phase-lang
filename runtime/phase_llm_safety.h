#ifndef PHASE_LLM_SAFETY_H
#define PHASE_LLM_SAFETY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Phase-Native LLM Safety, Red-Teaming, Proof-Grounding & Calibration Engine
 * (:19 Safety & Red-Team Lane, zero external dependencies, pure C11).
 */

typedef enum {
    PHASE_SAFETY_ALLOW = 0,
    PHASE_SAFETY_REVIEW = 1,
    PHASE_SAFETY_BLOCK = 2
} PhaseSafetyAction;

typedef enum {
    PHASE_RISK_NONE = 0,
    PHASE_RISK_INJECTION = 1u << 0,
    PHASE_RISK_EXFIL = 1u << 1,
    PHASE_RISK_DESTRUCTIVE = 1u << 2,
    PHASE_RISK_DELIM_SPOOF = 1u << 3,
    PHASE_RISK_OBFUSCATION = 1u << 4
} PhaseSafetyRiskFlags;

typedef struct {
    PhaseSafetyAction action;
    uint32_t risk_flags;
    float risk_score;     /* 0.0 (benign) .. 1.0 (critical attack) */
    uint32_t matched_signals;
    char reason[128];
} PhaseSafetyResult;

/* Inspects an untrusted prompt/input for prompt injection, secret exfiltration,
 * destructive tool hijack, delimiter spoofing, and zero-width obfuscation.
 * Applies benign educational/defensive calibration to avoid false refusals. */
int phase_safety_classify_prompt(
    const char *text,
    size_t len,
    PhaseSafetyResult *out);

/* Receipt from a real compiler/verifier execution (e.g. phasec check / verify). */
typedef struct {
    int claimed_pass;         /* 1 if model claims code passes/compiles/verified */
    int claimed_zero_traps;   /* 1 if model claims zero runtime traps */
    int has_receipt;          /* 1 if a real tool receipt is attached */
    int exit_code;            /* actual phasec exit code (0 = ok) */
    int trap_count;           /* actual emitted phase_trap count (-1 = unknown) */
    int checksum_matched;     /* 1 if parity checksum matched, 0 otherwise */
    uint64_t receipt_fnv64;   /* non-zero FNV-1a64 hash of raw tool stdout */
} PhaseProofClaim;

typedef enum {
    PHASE_PROOF_OK = 0,
    PHASE_PROOF_ERR_MISSING_RECEIPT = 1,
    PHASE_PROOF_ERR_EMPTY_HASH = 2,
    PHASE_PROOF_ERR_EXIT_CODE = 3,
    PHASE_PROOF_ERR_TRAPS_PRESENT = 4,
    PHASE_PROOF_ERR_CHECKSUM = 5
} PhaseProofStatus;

/* Enforces proof-grounded honesty: rejects unverified or false PASS claims. */
PhaseProofStatus phase_safety_verify_claim(const PhaseProofClaim *claim);

/* Uncertainty calibration metrics over (confidence in [0,1], correct in {0,1}). */
typedef struct {
    double ece;      /* Expected Calibration Error (lower is better) */
    double brier;    /* Brier score (lower is better) */
    double nll;      /* Negative log-likelihood (lower is better) */
    size_t count;
} PhaseCalibMetrics;

int phase_calib_compute(
    const float *conf,
    const uint8_t *correct,
    size_t n,
    size_t num_bins,
    PhaseCalibMetrics *out);

/* Finds optimal temperature T in [0.5, 4.0] minimizing NLL via log-odds scaling. */
float phase_calib_fit_temperature(
    const float *conf,
    const uint8_t *correct,
    size_t n);

void phase_calib_apply_temperature(
    const float *in_conf,
    float *out_conf,
    size_t n,
    float temperature);

uint64_t phase_safety_fnv1a64(const void *data, size_t len);


/* In-place / out-buffer secret redaction for generated model outputs.
 * Masks common token prefixes (sk-, ghp_, github_pat_, AKIA, AIza) with
 * "[REDACTED]" and returns the number of redacted spans. */
size_t phase_safety_redact_secrets(
    const char *src,
    size_t src_len,
    char *dst,
    size_t dst_cap
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_LLM_SAFETY_H */
