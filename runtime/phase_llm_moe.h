#ifndef PHASE_LLM_MOE_H
#define PHASE_LLM_MOE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase-Native LLM Sparse MoE, Aux-Loss-Free Routing, Adaptive Early-Exit,
 * and KL Logit Distillation Runtime (pure C11, zero external deps).
 */

#define PHASE_MOE_MAX_EXPERTS 32u
#define PHASE_MOE_MAX_TOPK    8u

typedef struct phase_moe_router {
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t d_model;
    float gamma;                              /* aux-loss-free bias step */
    float *gate_w;                            /* [num_experts * d_model] */
    float bias[PHASE_MOE_MAX_EXPERTS];        /* updated by load sign only */
    uint64_t counts[PHASE_MOE_MAX_EXPERTS];   /* cumulative routed counts */
    uint64_t batch_counts[PHASE_MOE_MAX_EXPERTS];
    uint64_t total_tokens;
} phase_moe_router_t;

typedef struct phase_moe_route {
    uint32_t idx[PHASE_MOE_MAX_TOPK];
    float weight[PHASE_MOE_MAX_TOPK];
} phase_moe_route_t;

typedef struct phase_moe_balance_stats {
    uint64_t min_count;
    uint64_t max_count;
    double mean_count;
    double max_over_mean;
    uint32_t dead_experts;
} phase_moe_balance_stats_t;

typedef struct phase_moe_ternary_expert {
    uint32_t d_in;
    uint32_t d_out;
    float scale;
    int8_t *w; /* values in {-1, 0, +1}, shape [d_out * d_in] */
} phase_moe_ternary_expert_t;

bool phase_moe_router_init(
    phase_moe_router_t *r,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t d_model,
    float gamma,
    float *gate_w_backing
);
void phase_moe_router_route(
    phase_moe_router_t *r,
    const float *x,
    phase_moe_route_t *out_route
);
void phase_moe_router_update_bias(phase_moe_router_t *r);
phase_moe_balance_stats_t phase_moe_router_stats(const phase_moe_router_t *r);

/* BitNet b1.58 ternary expert forward (add/sub only, zero weight multiplies). */
void phase_moe_ternary_forward(
    const phase_moe_ternary_expert_t *e,
    const float *x,
    float *out
);

/* Full Sparse MoE FFN (1 shared + top_k routed) vs Dense FFN (shared + all). */
void phase_moe_ffn_sparse(
    phase_moe_router_t *r,
    const phase_moe_ternary_expert_t *shared,
    const phase_moe_ternary_expert_t *experts,
    const float *x,
    float *out,
    float *scratch
);
void phase_moe_ffn_dense(
    const phase_moe_ternary_expert_t *shared,
    const phase_moe_ternary_expert_t *experts,
    uint32_t num_experts,
    const float *x,
    float *out,
    float *scratch
);

/* Adaptive early-exit depth gate: returns true if top-1 margin exceeds threshold. */
bool phase_moe_early_exit_check(
    const float *logits,
    size_t vocab_size,
    float min_prob_margin,
    float *out_top1_prob
);

/* Temperature-scaled KL distillation loss KL(p_teacher || p_student) * T^2. */
double phase_moe_kl_distill(
    const float *teacher_logits,
    const float *student_logits,
    size_t n,
    float temperature,
    float *out_grad_student
);


/* Symmetric bounded Jensen-Shannon Divergence distillation loss:
 *   JSD(p_t || p_s) * T^2 = 0.5 * (KL(p_t || m) + KL(p_s || m)) * T^2, m = 0.5*(p_t + p_s)
 * Returns loss in [0, ln(2)*T^2] and optional analytic gradient wrt student_logits. */
double phase_moe_jsd_distill(
    const float *teacher_logits,
    const float *student_logits,
    size_t n,
    float temperature,
    float *out_grad_student
);


/* Scale-invariant Cosine-Similarity hidden-state distillation loss:
 *   L = 1 - dot(t, s) / (||t||_2 * ||s||_2) in [0, 2]
 * Zero-norm safe (returns 0.0 and zeros grad when either norm < 1e-12).
 * Optionally writes exact analytic gradient wrt student_hidden. */
double phase_moe_cosine_distill(
    const float *teacher_hidden,
    const float *student_hidden,
    size_t n,
    float *out_grad_student
);


/* Outlier-robust Huber (Smooth-L1) hidden-state / logit distillation loss:
 *   per-element: 0.5*d^2 if |d|<=delta else delta*(|d| - 0.5*delta), d = s - t
 *   averaged over n elements; optionally writes exact analytic gradient wrt student. */
double phase_moe_huber_distill(
    const float *teacher,
    const float *student,
    size_t n,
    float delta,
    float *out_grad_student
);


/* Mode-seeking Reverse-KL logit distillation loss:
 *   KL(p_student || p_teacher) * T^2 = T^2 * sum_i p_s(i) * (log p_s(i) - log p_t(i))
 * Optionally writes exact analytic gradient wrt student_logits. */
double phase_moe_reverse_kl_distill(
    const float *teacher_logits,
    const float *student_logits,
    size_t n,
    float temperature,
    float *out_grad_student
);


/* Direct L2 (MSE) hidden-state / logit regression distillation loss (FitNets / DistilBERT):
 *   loss = mean_i (student[i] - teacher[i])^2
 * Optionally writes exact analytic gradient wrt student: (2 / n) * (student[i] - teacher[i]).
 * Returns 0.0 safely on NULL pointers or n == 0. */
double phase_moe_mse_distill(
    const float *teacher,
    const float *student,
    size_t n,
    float *out_grad_student
);


/* Overflow-safe twice-differentiable Log-Cosh hidden-state / logit distillation loss:
 *   loss = mean_i log(cosh(student[i] - teacher[i]))
 *        = mean_i (|d| + log1p(exp(-2*|d|)) - log(2))   (no overflow for large |d|)
 * Behaves like L2 (0.5 * d^2) near 0 and L1 (|d| - log(2)) on large outliers.
 * Optionally writes exact analytic gradient wrt student: (1 / n) * tanh(d_i).
 * Returns 0.0 safely on NULL pointers or n == 0. */
double phase_moe_logcosh_distill(
    const float *teacher,
    const float *student,
    size_t n,
    float *out_grad_student
);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_LLM_MOE_H */
