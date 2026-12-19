#ifndef PHASE_LLM_ALIGN_H
#define PHASE_LLM_ALIGN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase-Native LLM Chat Template, Response-Only SFT Loss Masking,
 * and DPO / SimPO Preference Alignment Primitives (pure C11, zero deps).
 */

typedef enum phase_align_role {
    PHASE_ROLE_SYSTEM      = 0,
    PHASE_ROLE_USER        = 1,
    PHASE_ROLE_ASSISTANT   = 2,
    PHASE_ROLE_TOOL_CALL   = 3,
    PHASE_ROLE_TOOL_RESULT = 4
} phase_align_role_t;

typedef struct phase_align_turn {
    phase_align_role_t role;
    const char *content;
    size_t content_len;
} phase_align_turn_t;

typedef struct phase_align_pref_out {
    double loss;
    double margin;          /* beta * delta - gamma */
    double grad_logp_w;     /* dL / d(logp_w) */
    double grad_logp_l;     /* dL / d(logp_l) */
    bool win;               /* margin > 0 */
} phase_align_pref_out_t;

/*
 * Formats a multi-turn conversation using unified Phase chat tags:
 *   <|system|>\n...<|end|>\n
 *   <|user|>\n...<|end|>\n
 *   <|assistant|>\n...<|end|>\n
 *   <|tool_call|>\n...<|end|>\n
 *   <|tool_result|>\n...<|end|>\n
 *
 * Sets out_loss_mask[i] = 1 ONLY on assistant content bytes (0 on system/user/tool/tags).
 * Returns total bytes written, or -1 on invalid args / insufficient buffer.
 */
int phase_align_format_chat(
    const phase_align_turn_t *turns,
    size_t num_turns,
    char *out_buf,
    uint8_t *out_loss_mask,
    size_t out_cap
);

/* Exact numerically stable softplus(-x) = log(1 + exp(-x)) */
double phase_align_softplus_neg(double x);

/*
 * Direct Preference Optimization (DPO) loss + analytic gradients.
 *   delta = (logp_w - ref_logp_w) - (logp_l - ref_logp_l)
 *   loss  = softplus(-(beta * delta))
 */
phase_align_pref_out_t phase_align_dpo_loss(
    double logp_w,
    double logp_l,
    double ref_logp_w,
    double ref_logp_l,
    double beta
);

/*
 * Reference-free Simple Preference Optimization (SimPO) loss + analytic gradients.
 *   delta = (logp_w / len_w) - (logp_l / len_l)
 *   loss  = softplus(-(beta * delta - gamma))
 */
phase_align_pref_out_t phase_align_simpo_loss(
    double logp_w,
    size_t len_w,
    double logp_l,
    size_t len_l,
    double beta,
    double gamma
);


/*
 * Identity Preference Optimization (IPO) loss + analytic gradients (zero exp()).
 *   delta  = (logp_w - ref_logp_w) - (logp_l - ref_logp_l)
 *   target = 1 / (2 * beta)
 *   loss   = (delta - target)^2
 * Avoids unbounded DPO reward-margin overfitting on deterministic compiler pairs.
 */
phase_align_pref_out_t phase_align_ipo_loss(
    double logp_w,
    double logp_l,
    double ref_logp_w,
    double ref_logp_l,
    double beta
);


/*
 * Kahneman-Tversky Optimization (KTO) unpaired binary preference loss + gradient.
 * Works directly on standalone `phasec check` / `phasec verify` pass (desirable=1)
 * or fail (desirable=0) outputs with zero matched-pair requirement:
 *   r = logp - ref_logp
 *   z = is_desirable ? beta * (r - z_ref) : beta * (z_ref - r)
 *   loss = lambda * (1 - sigmoid(z))
 *   grad_logp = (is_desirable ? -lambda * beta : +lambda * beta) * sig * (1 - sig)
 */
phase_align_pref_out_t phase_align_kto_loss(
    double logp,
    double ref_logp,
    double z_ref,
    double beta,
    double lambda,
    bool is_desirable
);


/* 5. ORPO (Odds-Ratio Preference Optimization, Hong et al. 2024; ref-free, single-stage).
 * Operates on length-normalized average log-probabilities avg_logp_w, avg_logp_l in (-inf, 0). */
double phase_orpo_loss_grad(
    double avg_logp_w,
    double avg_logp_l,
    double lambda_or,
    double *out_grad_w,
    double *out_grad_l,
    double *out_log_odds_ratio
);


/*
 * Contrastive Preference Optimization (CPO, Xu et al. 2024; ref-free + NLL anchor).
 *   delta = logp_w - logp_l
 *   loss  = softplus(-(beta * delta)) + lambda_nll * (-logp_w / len_w)
 * Cuts reference-model memory by 50% and prevents chosen-likelihood displacement
 * on deterministic compiler-verified Phase code pairs.
 */
phase_align_pref_out_t phase_align_cpo_loss(
    double logp_w,
    size_t len_w,
    double logp_l,
    double beta,
    double lambda_nll
);


/*
 * GRPO (Group Relative Policy Optimization, DeepSeekMath / DeepSeek-R1)
 * zero-alloc group-normalized advantage computer for compiler/proof rollout rewards.
 *   mu  = mean(rewards[0..n-1])
 *   std = sqrt(mean((r_i - mu)^2))
 *   out_adv[i] = (std < 1e-12) ? 0.0 : (rewards[i] - mu) / (std + eps)
 * Returns false on NULL pointers, n == 0, or eps < 0.
 */
bool phase_align_grpo_advantages(
    const double *rewards,
    size_t n,
    double eps,
    double *out_adv
);


/*
 * SLiC-HF (Sequence Likelihood Calibration, Zhao et al. 2023; ref-free hinge + NLL).
 * Zero exp(), zero log(), zero reference-model memory:
 *   delta = logp_w - logp_l
 *   loss  = max(0, gamma - delta) + lambda_cal * (-logp_w / len_w)
 * Stops updating the ranking margin once delta >= gamma, preventing overfitting
 * on deterministic compiler-verified Phase pass/fail pairs.
 */
phase_align_pref_out_t phase_align_slic_loss(
    double logp_w,
    size_t len_w,
    double logp_l,
    double gamma,
    double lambda_cal
);


/*
 * RLOO (REINFORCE Leave-One-Out, Ahmadian et al. 2024):
 * Zero-alloc, exact unbiased leave-one-out baseline for G >= 2 rollout rewards:
 *   sum = sum(rewards[0..n-1])
 *   out_adv[i] = (n * rewards[i] - sum) / (n - 1)
 * Zero-mean by construction, no sqrt/division-by-std explosion on near-tied rewards.
 * Returns false on NULL pointers or n < 2.
 */
bool phase_align_rloo_advantages(
    const double *rewards,
    size_t n,
    double *out_adv
);


/*
 * cDPO (Conservative / Label-Smoothed DPO, Mitchell 2023):
 *   z    = beta * ((logp_w - ref_w) - (logp_l - ref_l))
 *   loss = (1 - eps) * softplus(-z) + eps * softplus(z)
 * Exact finite minimum at z* = log((1 - eps) / eps) for eps in (0, 0.5).
 * Reduces identically to phase_align_dpo_loss() when eps == 0.0.
 * Returns zeroed struct if beta <= 0, eps < 0, eps >= 0.5, or non-finite.
 */
phase_align_pref_out_t phase_align_cdpo_loss(
    double logp_w,
    double logp_l,
    double ref_w,
    double ref_l,
    double beta,
    double eps
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_LLM_ALIGN_H */
