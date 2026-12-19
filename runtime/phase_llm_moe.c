#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_llm_moe.h"

#include <math.h>
#include <string.h>

static inline float sigmoid_f32(float x) {
    if (x > 16.0f) return 1.0f;
    if (x < -16.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

bool phase_moe_router_init(
    phase_moe_router_t *r,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t d_model,
    float gamma,
    float *gate_w_backing
) {
    if (r == NULL || gate_w_backing == NULL || d_model == 0u) return false;
    if (num_experts == 0u || num_experts > PHASE_MOE_MAX_EXPERTS) return false;
    if (top_k == 0u || top_k > PHASE_MOE_MAX_TOPK || top_k > num_experts) return false;
    memset(r, 0, sizeof(*r));
    r->num_experts = num_experts;
    r->top_k = top_k;
    r->d_model = d_model;
    r->gamma = gamma;
    r->gate_w = gate_w_backing;
    return true;
}

void phase_moe_router_route(
    phase_moe_router_t *r,
    const float *x,
    phase_moe_route_t *out_route
) {
    float raw_aff[PHASE_MOE_MAX_EXPERTS];
    float biased[PHASE_MOE_MAX_EXPERTS];
    uint32_t ne = r->num_experts;
    uint32_t dm = r->d_model;
    uint32_t k = r->top_k;

    for (uint32_t e = 0u; e < ne; ++e) {
        const float *w = r->gate_w + (size_t)e * dm;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < dm; ++d) {
            dot += w[d] * x[d];
        }
        float aff = sigmoid_f32(dot);
        raw_aff[e] = aff;
        biased[e] = aff + r->bias[e];
    }

    bool used[PHASE_MOE_MAX_EXPERTS];
    memset(used, 0, sizeof(used));
    float wsum = 0.0f;
    for (uint32_t slot = 0u; slot < k; ++slot) {
        uint32_t best_e = 0u;
        float best_s = -1e30f;
        for (uint32_t e = 0u; e < ne; ++e) {
            if (used[e]) continue;
            if (biased[e] > best_s) {
                best_s = biased[e];
                best_e = e;
            }
        }
        used[best_e] = true;
        out_route->idx[slot] = best_e;
        /* Gating weights come from unbiased raw affinity. */
        out_route->weight[slot] = raw_aff[best_e];
        wsum += raw_aff[best_e];
        r->counts[best_e] += 1u;
        r->batch_counts[best_e] += 1u;
    }

    float inv = (wsum > 1e-8f) ? (1.0f / wsum) : (1.0f / (float)k);
    for (uint32_t slot = 0u; slot < k; ++slot) {
        out_route->weight[slot] *= inv;
    }
    r->total_tokens += 1u;
}

void phase_moe_router_update_bias(phase_moe_router_t *r) {
    uint64_t total = 0u;
    for (uint32_t e = 0u; e < r->num_experts; ++e) {
        total += r->batch_counts[e];
    }
    if (total == 0u) return;
    double target = (double)total / (double)r->num_experts;
    for (uint32_t e = 0u; e < r->num_experts; ++e) {
        double c = (double)r->batch_counts[e];
        if (c > target) {
            r->bias[e] -= r->gamma;
        } else if (c < target) {
            r->bias[e] += r->gamma;
        }
        r->batch_counts[e] = 0u;
    }
}

phase_moe_balance_stats_t phase_moe_router_stats(const phase_moe_router_t *r) {
    phase_moe_balance_stats_t st;
    memset(&st, 0, sizeof(st));
    if (r == NULL || r->num_experts == 0u) return st;
    uint64_t min_c = UINT64_MAX;
    uint64_t max_c = 0u;
    uint64_t sum = 0u;
    uint32_t dead = 0u;
    for (uint32_t e = 0u; e < r->num_experts; ++e) {
        uint64_t c = r->counts[e];
        if (c < min_c) min_c = c;
        if (c > max_c) max_c = c;
        if (c == 0u) dead += 1u;
        sum += c;
    }
    double mean = (double)sum / (double)r->num_experts;
    st.min_count = min_c;
    st.max_count = max_c;
    st.mean_count = mean;
    st.max_over_mean = (mean > 0.0) ? ((double)max_c / mean) : 0.0;
    st.dead_experts = dead;
    return st;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

static void phase_moe_ternary_forward_impl(
    const phase_moe_ternary_expert_t *e,
    const float *x,
    float *out,
    float weight,
    int accumulate
) {
    uint32_t dout = e->d_out;
    uint32_t din = e->d_in;
    float sc = e->scale * weight;
    uint32_t o = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; o + 4u <= dout; o += 4u) {
        const int8_t *r0 = e->w + (size_t)o * din;
        const int8_t *r1 = r0 + din;
        const int8_t *r2 = r1 + din;
        const int8_t *r3 = r2 + din;
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f);
        float32x4_t s3 = vdupq_n_f32(0.0f);
        uint32_t i = 0u;
        for (; i + 16u <= din; i += 16u) {
            float32x4_t x0 = vld1q_f32(x + i);
            float32x4_t x1 = vld1q_f32(x + i + 4u);
            float32x4_t x2 = vld1q_f32(x + i + 8u);
            float32x4_t x3 = vld1q_f32(x + i + 12u);
#define MOE_ROW_ACC(R, S) do { \
            int8x16_t wb = vld1q_s8((R) + i); \
            int16x8_t lo = vmovl_s8(vget_low_s8(wb)); \
            int16x8_t hi = vmovl_s8(vget_high_s8(wb)); \
            (S) = vfmaq_f32((S), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  x0); \
            (S) = vfmaq_f32((S), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), x1); \
            (S) = vfmaq_f32((S), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  x2); \
            (S) = vfmaq_f32((S), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), x3); \
        } while (0)
            MOE_ROW_ACC(r0, s0);
            MOE_ROW_ACC(r1, s1);
            MOE_ROW_ACC(r2, s2);
            MOE_ROW_ACC(r3, s3);
#undef MOE_ROW_ACC
        }
        float a0 = vaddvq_f32(s0), a1 = vaddvq_f32(s1);
        float a2 = vaddvq_f32(s2), a3 = vaddvq_f32(s3);
        for (; i < din; ++i) {
            float xv = x[i];
            a0 += (float)r0[i] * xv;
            a1 += (float)r1[i] * xv;
            a2 += (float)r2[i] * xv;
            a3 += (float)r3[i] * xv;
        }
        if (accumulate) {
            out[o]      += a0 * sc;
            out[o + 1u] += a1 * sc;
            out[o + 2u] += a2 * sc;
            out[o + 3u] += a3 * sc;
        } else {
            out[o]      = a0 * sc;
            out[o + 1u] = a1 * sc;
            out[o + 2u] = a2 * sc;
            out[o + 3u] = a3 * sc;
        }
    }
#endif
    for (; o < dout; ++o) {
        const int8_t *row = e->w + (size_t)o * din;
        uint32_t i = 0u;
        float acc = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        for (; i + 16u <= din; i += 16u) {
            int8x16_t w16b = vld1q_s8(row + i);
            int16x8_t lo16 = vmovl_s8(vget_low_s8(w16b));
            int16x8_t hi16 = vmovl_s8(vget_high_s8(w16b));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vld1q_f32(x + i));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(x + i + 4u));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vld1q_f32(x + i + 8u));
            acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(x + i + 12u));
        }
        for (; i + 8u <= din; i += 8u) {
            int8x8_t w8 = vld1_s8(row + i);
            int16x8_t w16 = vmovl_s8(w8);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16))),  vld1q_f32(x + i));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16))), vld1q_f32(x + i + 4u));
        }
        acc = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#endif
        for (; i < din; ++i) {
            acc += (float)row[i] * x[i];
        }
        if (accumulate) {
            out[o] += acc * sc;
        } else {
            out[o] = acc * sc;
        }
    }
}

void phase_moe_ternary_forward(
    const phase_moe_ternary_expert_t *e,
    const float *x,
    float *out
) {
    phase_moe_ternary_forward_impl(e, x, out, 1.0f, 0);
}

void phase_moe_ffn_sparse(
    phase_moe_router_t *r,
    const phase_moe_ternary_expert_t *shared,
    const phase_moe_ternary_expert_t *experts,
    const float *x,
    float *out,
    float *scratch
) {
    phase_moe_route_t route;
    phase_moe_router_route(r, x, &route);
    (void)scratch;
    phase_moe_ternary_forward_impl(shared, x, out, 1.0f, 0);
    for (uint32_t s = 0u; s < r->top_k; ++s) {
        phase_moe_ternary_forward_impl(&experts[route.idx[s]], x, out, route.weight[s], 1);
    }
}

void phase_moe_ffn_dense(
    const phase_moe_ternary_expert_t *shared,
    const phase_moe_ternary_expert_t *experts,
    uint32_t num_experts,
    const float *x,
    float *out,
    float *scratch
) {
    (void)scratch;
    phase_moe_ternary_forward_impl(shared, x, out, 1.0f, 0);
    float w = 1.0f / (float)num_experts;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        phase_moe_ternary_forward_impl(&experts[e], x, out, w, 1);
    }
}

bool phase_moe_early_exit_check(
    const float *logits,
    size_t vocab_size,
    float min_prob_margin,
    float *out_top1_prob
) {
    if (logits == NULL || vocab_size < 2u) return false;
    float max1 = -1e30f;
    float max2 = -1e30f;
    for (size_t i = 0u; i < vocab_size; ++i) {
        float v = logits[i];
        if (v > max1) {
            max2 = max1;
            max1 = v;
        } else if (v > max2) {
            max2 = v;
        }
    }
    double sum_exp = 0.0;
    for (size_t i = 0u; i < vocab_size; ++i) {
        sum_exp += exp((double)(logits[i] - max1));
    }
    float p1 = (float)(1.0 / sum_exp);
    float p2 = (float)(exp((double)(max2 - max1)) / sum_exp);
    if (out_top1_prob != NULL) {
        *out_top1_prob = p1;
    }
    return (p1 - p2) >= min_prob_margin;
}

double phase_moe_kl_distill(
    const float *teacher_logits,
    const float *student_logits,
    size_t n,
    float temperature,
    float *out_grad_student
) {
    if (n == 0u || temperature <= 0.0f) return 0.0;
    double inv_t = 1.0 / (double)temperature;
    double max_t = -1e300, max_s = -1e300;
    for (size_t i = 0u; i < n; ++i) {
        double vt = (double)teacher_logits[i] * inv_t;
        double vs = (double)student_logits[i] * inv_t;
        if (vt > max_t) max_t = vt;
        if (vs > max_s) max_s = vs;
    }
    double sum_t = 0.0, sum_s = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        sum_t += exp((double)teacher_logits[i] * inv_t - max_t);
        sum_s += exp((double)student_logits[i] * inv_t - max_s);
    }
    double kl = 0.0;
    double t2 = (double)temperature * (double)temperature;
    for (size_t i = 0u; i < n; ++i) {
        double log_pt = (double)teacher_logits[i] * inv_t - max_t - log(sum_t);
        double log_ps = (double)student_logits[i] * inv_t - max_s - log(sum_s);
        double pt = exp(log_pt);
        double ps = exp(log_ps);
        kl += pt * (log_pt - log_ps);
        if (out_grad_student != NULL) {
            /* d/dz_s [T^2 * KL(p_t || p_s)] = T * (p_s - p_t) */
            out_grad_student[i] = (float)((double)temperature * (ps - pt));
        }
    }
    return kl * t2;
}

double phase_moe_jsd_distill(
    const float *teacher_logits,
    const float *student_logits,
    size_t n,
    float temperature,
    float *out_grad_student
) {
    if (!teacher_logits || !student_logits || n == 0u || !(temperature > 0.0f)) {
        return 0.0;
    }
    const double inv_t = 1.0 / (double)temperature;
    const double t2 = (double)temperature * (double)temperature;
    double max_t = (double)teacher_logits[0] * inv_t;
    double max_s = (double)student_logits[0] * inv_t;
    for (size_t i = 1u; i < n; ++i) {
        double vt = (double)teacher_logits[i] * inv_t;
        double vs = (double)student_logits[i] * inv_t;
        if (vt > max_t) max_t = vt;
        if (vs > max_s) max_s = vs;
    }
    double sum_t = 0.0, sum_s = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        sum_t += exp((double)teacher_logits[i] * inv_t - max_t);
        sum_s += exp((double)student_logits[i] * inv_t - max_s);
    }
    const double log_sum_t = log(sum_t);
    const double log_sum_s = log(sum_s);
    double kl_tm = 0.0, kl_sm = 0.0, expected_lr = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double pt = exp((double)teacher_logits[i] * inv_t - max_t - log_sum_t);
        double ps = exp((double)student_logits[i] * inv_t - max_s - log_sum_s);
        double m = 0.5 * (pt + ps);
        if (pt > 1e-30 && m > 1e-30) kl_tm += pt * log(pt / m);
        if (ps > 1e-30 && m > 1e-30) {
            double lr = log(ps / m);
            kl_sm += ps * lr;
            expected_lr += ps * lr;
        }
    }
    if (out_grad_student) {
        const double scale = 0.5 * (double)temperature; /* 0.5 * T^2 * (1/T) */
        for (size_t i = 0u; i < n; ++i) {
            double pt = exp((double)teacher_logits[i] * inv_t - max_t - log_sum_t);
            double ps = exp((double)student_logits[i] * inv_t - max_s - log_sum_s);
            double m = 0.5 * (pt + ps);
            double lr = (ps > 1e-30 && m > 1e-30) ? log(ps / m) : 0.0;
            out_grad_student[i] = (float)(scale * ps * (lr - expected_lr));
        }
    }
    return 0.5 * (kl_tm + kl_sm) * t2;
}

double phase_moe_cosine_distill(
    const float *teacher_hidden,
    const float *student_hidden,
    size_t n,
    float *out_grad_student
) {
    if (!teacher_hidden || !student_hidden || n == 0u) return 0.0;
    double dot = 0.0, nt2 = 0.0, ns2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double t = (double)teacher_hidden[i];
        double s = (double)student_hidden[i];
        dot += t * s;
        nt2 += t * t;
        ns2 += s * s;
    }
    if (nt2 < 1e-24 || ns2 < 1e-24) {
        if (out_grad_student) {
            for (size_t i = 0; i < n; ++i) out_grad_student[i] = 0.0f;
        }
        return 0.0;
    }
    double inv_nt = 1.0 / sqrt(nt2);
    double inv_ns = 1.0 / sqrt(ns2);
    double cos_sim = dot * inv_nt * inv_ns;
    if (cos_sim > 1.0) cos_sim = 1.0;
    if (cos_sim < -1.0) cos_sim = -1.0;
    if (out_grad_student) {
        double c_ns = cos_sim * inv_ns;
        for (size_t i = 0; i < n; ++i) {
            double t_hat = (double)teacher_hidden[i] * inv_nt;
            double s_hat = (double)student_hidden[i] * inv_ns;
            out_grad_student[i] = (float)(c_ns * s_hat - inv_ns * t_hat);
        }
    }
    return 1.0 - cos_sim;
}

double phase_moe_huber_distill(
    const float *teacher,
    const float *student,
    size_t n,
    float delta,
    float *out_grad_student
) {
    if (!teacher || !student || n == 0u || !(delta > 0.0f)) {
        if (out_grad_student && n > 0u) {
            for (size_t i = 0u; i < n; ++i) out_grad_student[i] = 0.0f;
        }
        return 0.0;
    }
    const double d_lim = (double)delta;
    const double inv_n = 1.0 / (double)n;
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double diff = (double)student[i] - (double)teacher[i];
        double ad = fabs(diff);
        if (ad <= d_lim) {
            sum += 0.5 * diff * diff;
            if (out_grad_student) out_grad_student[i] = (float)(diff * inv_n);
        } else {
            sum += d_lim * (ad - 0.5 * d_lim);
            double sgn = (diff >= 0.0) ? 1.0 : -1.0;
            if (out_grad_student) out_grad_student[i] = (float)(d_lim * sgn * inv_n);
        }
    }
    return sum * inv_n;
}

double phase_moe_reverse_kl_distill(
    const float *teacher_logits,
    const float *student_logits,
    size_t n,
    float temperature,
    float *out_grad_student
) {
    if (!teacher_logits || !student_logits || n == 0u || temperature <= 0.0f) {
        if (out_grad_student && n > 0u) {
            for (size_t i = 0u; i < n; ++i) out_grad_student[i] = 0.0f;
        }
        return 0.0;
    }
    const double T = (double)temperature;
    const double invT = 1.0 / T;

    /* Numerically stable log-softmax max shifts */
    double max_t = (double)teacher_logits[0] * invT;
    double max_s = (double)student_logits[0] * invT;
    for (size_t i = 1u; i < n; ++i) {
        double vt = (double)teacher_logits[i] * invT;
        double vs = (double)student_logits[i] * invT;
        if (vt > max_t) max_t = vt;
        if (vs > max_s) max_s = vs;
    }
    double sum_t = 0.0, sum_s = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        sum_t += exp((double)teacher_logits[i] * invT - max_t);
        sum_s += exp((double)student_logits[i] * invT - max_s);
    }
    const double lse_t = max_t + log(sum_t);
    const double lse_s = max_s + log(sum_s);

    double kl = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double log_pt = (double)teacher_logits[i] * invT - lse_t;
        double log_ps = (double)student_logits[i] * invT - lse_s;
        double ps = exp(log_ps);
        kl += ps * (log_ps - log_pt);
    }
    if (out_grad_student) {
        for (size_t i = 0u; i < n; ++i) {
            double log_pt = (double)teacher_logits[i] * invT - lse_t;
            double log_ps = (double)student_logits[i] * invT - lse_s;
            double ps = exp(log_ps);
            out_grad_student[i] = (float)(T * ps * ((log_ps - log_pt) - kl));
        }
    }
    return kl * T * T;
}

double phase_moe_mse_distill(
    const float *teacher,
    const float *student,
    size_t n,
    float *out_grad_student
) {
    if (!teacher || !student || n == 0u) return 0.0;
    double sum = 0.0;
    double inv_n = 1.0 / (double)n;
    double scale = 2.0 * inv_n;
    for (size_t i = 0u; i < n; ++i) {
        double d = (double)student[i] - (double)teacher[i];
        sum += d * d;
        if (out_grad_student) {
            out_grad_student[i] = (float)(scale * d);
        }
    }
    return sum * inv_n;
}

double phase_moe_logcosh_distill(
    const float *teacher,
    const float *student,
    size_t n,
    float *out_grad_student
) {
    if (!teacher || !student || n == 0u) return 0.0;
    const double inv_n = 1.0 / (double)n;
    const double ln2 = 0.69314718055994530942;
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double d = (double)student[i] - (double)teacher[i];
        double ad = fabs(d);
        double lc = ad + log1p(exp(-2.0 * ad)) - ln2;
        if (lc < 0.0) lc = 0.0;
        sum += lc;
        if (out_grad_student) {
            out_grad_student[i] = (float)(inv_n * tanh(d));
        }
    }
    return sum * inv_n;
}
