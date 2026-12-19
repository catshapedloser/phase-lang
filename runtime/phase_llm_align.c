#include "phase_llm_align.h"

#include <math.h>
#include <string.h>

static const char *role_tag(phase_align_role_t role) {
    switch (role) {
        case PHASE_ROLE_SYSTEM:      return "<|system|>\n";
        case PHASE_ROLE_USER:        return "<|user|>\n";
        case PHASE_ROLE_ASSISTANT:   return "<|assistant|>\n";
        case PHASE_ROLE_TOOL_CALL:   return "<|tool_call|>\n";
        case PHASE_ROLE_TOOL_RESULT: return "<|tool_result|>\n";
        default:                     return NULL;
    }
}

static bool append_bytes(
    char *out_buf,
    uint8_t *out_loss_mask,
    size_t out_cap,
    size_t *pos,
    const char *src,
    size_t len,
    uint8_t mask_val
) {
    if (*pos + len > out_cap) return false;
    if (len > 0u) {
        memcpy(out_buf + *pos, src, len);
        if (out_loss_mask != NULL) {
            memset(out_loss_mask + *pos, mask_val, len);
        }
        *pos += len;
    }
    return true;
}

int phase_align_format_chat(
    const phase_align_turn_t *turns,
    size_t num_turns,
    char *out_buf,
    uint8_t *out_loss_mask,
    size_t out_cap
) {
    if (out_buf == NULL || (num_turns > 0u && turns == NULL)) return -1;
    size_t pos = 0u;
    const char *end_tag = "<|end|>\n";
    const size_t end_len = 8u;

    for (size_t i = 0u; i < num_turns; ++i) {
        const char *tag = role_tag(turns[i].role);
        if (tag == NULL) return -1;
        size_t tag_len = strlen(tag);
        if (turns[i].content == NULL && turns[i].content_len > 0u) return -1;

        if (!append_bytes(out_buf, out_loss_mask, out_cap, &pos, tag, tag_len, 0u)) {
            return -1;
        }
        uint8_t mask = (turns[i].role == PHASE_ROLE_ASSISTANT) ? 1u : 0u;
        if (!append_bytes(out_buf, out_loss_mask, out_cap, &pos,
                          turns[i].content, turns[i].content_len, mask)) {
            return -1;
        }
        if (!append_bytes(out_buf, out_loss_mask, out_cap, &pos, end_tag, end_len, 0u)) {
            return -1;
        }
    }
    return (int)pos;
}

double phase_align_softplus_neg(double x) {
    /* log(1 + exp(-x)) without overflow for large positive or negative x */
    if (x >= 0.0) {
        return log1p(exp(-x));
    }
    return -x + log1p(exp(x));
}

static double sigmoid_neg(double x) {
    /* 1 / (1 + exp(x)) = sigmoid(-x), numerically stable */
    if (x >= 0.0) {
        double e = exp(-x);
        return e / (1.0 + e);
    }
    return 1.0 / (1.0 + exp(x));
}

phase_align_pref_out_t phase_align_dpo_loss(
    double logp_w,
    double logp_l,
    double ref_logp_w,
    double ref_logp_l,
    double beta
) {
    phase_align_pref_out_t out;
    double delta = (logp_w - ref_logp_w) - (logp_l - ref_logp_l);
    double z = beta * delta;
    double sig_n = sigmoid_neg(z);
    out.margin = z;
    out.loss = phase_align_softplus_neg(z);
    out.grad_logp_w = -beta * sig_n;
    out.grad_logp_l =  beta * sig_n;
    out.win = (z > 0.0);
    return out;
}

phase_align_pref_out_t phase_align_simpo_loss(
    double logp_w,
    size_t len_w,
    double logp_l,
    size_t len_l,
    double beta,
    double gamma
) {
    phase_align_pref_out_t out;
    memset(&out, 0, sizeof(out));
    if (len_w == 0u || len_l == 0u) return out;
    double inv_w = 1.0 / (double)len_w;
    double inv_l = 1.0 / (double)len_l;
    double delta = (logp_w * inv_w) - (logp_l * inv_l);
    double z = beta * delta - gamma;
    double sig_n = sigmoid_neg(z);
    out.margin = z;
    out.loss = phase_align_softplus_neg(z);
    out.grad_logp_w = -beta * sig_n * inv_w;
    out.grad_logp_l =  beta * sig_n * inv_l;
    out.win = (z > 0.0);
    return out;
}

phase_align_pref_out_t phase_align_ipo_loss(
    double logp_w,
    double logp_l,
    double ref_logp_w,
    double ref_logp_l,
    double beta
) {
    phase_align_pref_out_t out;
    out.loss = 0.0;
    out.margin = 0.0;
    out.grad_logp_w = 0.0;
    out.grad_logp_l = 0.0;
    out.win = false;
    if (!(beta > 0.0)) return out;
    double delta = (logp_w - ref_logp_w) - (logp_l - ref_logp_l);
    double diff = delta - (0.5 / beta);
    out.loss = diff * diff;
    out.margin = beta * delta;
    out.grad_logp_w = 2.0 * diff;
    out.grad_logp_l = -2.0 * diff;
    out.win = (delta > 0.0);
    return out;
}

phase_align_pref_out_t phase_align_kto_loss(
    double logp,
    double ref_logp,
    double z_ref,
    double beta,
    double lambda,
    bool is_desirable
) {
    phase_align_pref_out_t out;
    out.loss = 0.0;
    out.margin = 0.0;
    out.grad_logp_w = 0.0;
    out.grad_logp_l = 0.0;
    out.win = false;
    if (!(beta > 0.0) || !(lambda >= 0.0)) return out;
    double r = logp - ref_logp;
    double z = is_desirable ? (beta * (r - z_ref)) : (beta * (z_ref - r));
    double sig_n = sigmoid_neg(z);   /* 1 - sigmoid(z), overflow-safe */
    double sig = 1.0 - sig_n;        /* sigmoid(z) */
    double grad = lambda * beta * sig * sig_n;
    out.margin = z;
    out.loss = lambda * sig_n;
    if (is_desirable) {
        out.grad_logp_w = -grad;
        out.grad_logp_l = 0.0;
    } else {
        out.grad_logp_w = 0.0;
        out.grad_logp_l = grad;
    }
    out.win = (z > 0.0);
    return out;
}

/* 5. ORPO (Odds-Ratio Preference Optimization, Hong et al. 2024) */
static double phase_safe_softplus(double x) {
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

static double phase_safe_sigmoid(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

double phase_orpo_loss_grad(
    double avg_logp_w,
    double avg_logp_l,
    double lambda_or,
    double *out_grad_w,
    double *out_grad_l,
    double *out_log_odds_ratio
) {
    /* Clamp away from p=0 and p=1 for exact finite odds/gradients */
    const double lp_min = -40.0;
    const double lp_max = -1e-6;
    double lw = avg_logp_w;
    double ll = avg_logp_l;
    if (lw < lp_min) lw = lp_min;
    if (lw > lp_max) lw = lp_max;
    if (ll < lp_min) ll = lp_min;
    if (ll > lp_max) ll = lp_max;

    double pw = exp(lw);
    double pl = exp(ll);
    double om_w = 1.0 - pw;
    double om_l = 1.0 - pl;
    double log_odds_w = lw - log(om_w);
    double log_odds_l = ll - log(om_l);
    double delta = log_odds_w - log_odds_l;

    double loss = lambda_or * phase_safe_softplus(-delta);
    double d_sp = -lambda_or * phase_safe_sigmoid(-delta);
    if (out_grad_w) *out_grad_w = d_sp / om_w;
    if (out_grad_l) *out_grad_l = -d_sp / om_l;
    if (out_log_odds_ratio) *out_log_odds_ratio = delta;
    return loss;
}

phase_align_pref_out_t phase_align_cpo_loss(
    double logp_w,
    size_t len_w,
    double logp_l,
    double beta,
    double lambda_nll
) {
    phase_align_pref_out_t out = {0};
    double denom = (len_w > 0u) ? (double)len_w : 1.0;
    double delta = logp_w - logp_l;
    double margin = beta * delta;
    double loss_pref = phase_align_softplus_neg(margin);
    double loss_nll = lambda_nll * (-logp_w / denom);
    /* sigmoid(-margin) = 1 / (1 + exp(margin)), numerically stable */
    double sig_neg = (margin >= 0.0)
        ? (exp(-margin) / (1.0 + exp(-margin)))
        : (1.0 / (1.0 + exp(margin)));
    out.loss = loss_pref + loss_nll;
    out.margin = margin;
    out.grad_logp_w = -beta * sig_neg - (lambda_nll / denom);
    out.grad_logp_l =  beta * sig_neg;
    out.win = (margin > 0.0);
    return out;
}

bool phase_align_grpo_advantages(
    const double *rewards,
    size_t n,
    double eps,
    double *out_adv
) {
    if (!rewards || !out_adv || n == 0u || eps < 0.0) return false;
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) sum += rewards[i];
    double mean = sum / (double)n;
    double var = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double d = rewards[i] - mean;
        var += d * d;
    }
    double std = sqrt(var / (double)n);
    if (std < 1e-12) {
        for (size_t i = 0u; i < n; ++i) out_adv[i] = 0.0;
        return true;
    }
    double inv = 1.0 / (std + eps);
    for (size_t i = 0u; i < n; ++i) {
        out_adv[i] = (rewards[i] - mean) * inv;
    }
    return true;
}

phase_align_pref_out_t phase_align_slic_loss(
    double logp_w,
    size_t len_w,
    double logp_l,
    double gamma,
    double lambda_cal
) {
    phase_align_pref_out_t out = {0.0, 0.0, 0.0, 0.0, false};
    if (len_w == 0u) return out;
    double delta = logp_w - logp_l;
    double hinge = gamma - delta;
    double nll_scale = lambda_cal / (double)len_w;
    out.margin = delta - gamma;
    out.win = (delta > gamma);
    if (hinge > 0.0) {
        out.loss = hinge + nll_scale * (-logp_w);
        out.grad_logp_w = -1.0 - nll_scale;
        out.grad_logp_l = 1.0;
    } else {
        out.loss = nll_scale * (-logp_w);
        out.grad_logp_w = -nll_scale;
        out.grad_logp_l = 0.0;
    }
    return out;
}

bool phase_align_rloo_advantages(
    const double *rewards,
    size_t n,
    double *out_adv
) {
    if (!rewards || !out_adv || n < 2u) {
        return false;
    }
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(rewards[i])) return false;
        sum += rewards[i];
    }
    double inv_nm1 = 1.0 / (double)(n - 1u);
    double nd = (double)n;
    for (size_t i = 0u; i < n; ++i) {
        out_adv[i] = (nd * rewards[i] - sum) * inv_nm1;
    }
    return true;
}

phase_align_pref_out_t phase_align_cdpo_loss(
    double logp_w,
    double logp_l,
    double ref_w,
    double ref_l,
    double beta,
    double eps
) {
    phase_align_pref_out_t out;
    memset(&out, 0, sizeof(out));
    if (!(beta > 0.0) || !(eps >= 0.0) || !(eps < 0.5) ||
        !isfinite(beta) || !isfinite(eps) ||
        !isfinite(logp_w) || !isfinite(logp_l) ||
        !isfinite(ref_w) || !isfinite(ref_l)) {
        return out;
    }
    double z = beta * ((logp_w - ref_w) - (logp_l - ref_l));
    double sp_neg = phase_align_softplus_neg(z);
    double sp_pos = phase_align_softplus_neg(-z);
    double sig_z = (z >= 0.0)
        ? (1.0 / (1.0 + exp(-z)))
        : (exp(z) / (1.0 + exp(z)));
    double dloss_dz = sig_z - (1.0 - eps);
    out.loss = (1.0 - eps) * sp_neg + eps * sp_pos;
    out.margin = z;
    out.grad_logp_w = beta * dloss_dz;
    out.grad_logp_l = -beta * dloss_dz;
    out.win = (z > 0.0);
    return out;
}
