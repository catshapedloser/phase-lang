#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_audio_ui.h"

#include <math.h>
#include <stdatomic.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PHASE_AUDIO_HAS_NEON 1
#else
#define PHASE_AUDIO_HAS_NEON 0
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * 1. Lock-Free SPSC Audio Ring Buffer
 * ========================================================================= */
bool phase_audio_spsc_init(phase_audio_spsc_t *q, float *backing, size_t cap_pow2) {
    if (q == NULL || backing == NULL || cap_pow2 < 2u || (cap_pow2 & (cap_pow2 - 1u)) != 0u) {
        return false;
    }
    q->write_idx = 0u;
    q->read_idx = 0u;
    q->cap = cap_pow2;
    q->mask = cap_pow2 - 1u;
    q->buf = backing;
    return true;
}

size_t phase_audio_spsc_push(phase_audio_spsc_t *q, const float *src, size_t n) {
    if (q == NULL || src == NULL || n == 0u) {
        return 0u;
    }
    uint64_t w = __atomic_load_n(&q->write_idx, __ATOMIC_RELAXED);
    uint64_t r = __atomic_load_n(&q->read_idx, __ATOMIC_ACQUIRE);
    size_t free_slots = q->cap - (size_t)(w - r);
    size_t to_write = (n < free_slots) ? n : free_slots;
    if (to_write == 0u) {
        return 0u;
    }
    size_t pos = (size_t)w & q->mask;
    size_t first = q->cap - pos;
    if (first >= to_write) {
        memcpy(q->buf + pos, src, to_write * sizeof(float));
    } else {
        memcpy(q->buf + pos, src, first * sizeof(float));
        memcpy(q->buf, src + first, (to_write - first) * sizeof(float));
    }
    __atomic_store_n(&q->write_idx, w + to_write, __ATOMIC_RELEASE);
    return to_write;
}

size_t phase_audio_spsc_pop(phase_audio_spsc_t *q, float *dst, size_t n) {
    if (q == NULL || dst == NULL || n == 0u) {
        return 0u;
    }
    uint64_t r = __atomic_load_n(&q->read_idx, __ATOMIC_RELAXED);
    uint64_t w = __atomic_load_n(&q->write_idx, __ATOMIC_ACQUIRE);
    size_t avail = (size_t)(w - r);
    size_t to_read = (n < avail) ? n : avail;
    if (to_read == 0u) {
        return 0u;
    }
    size_t pos = (size_t)r & q->mask;
    size_t first = q->cap - pos;
    if (first >= to_read) {
        memcpy(dst, q->buf + pos, to_read * sizeof(float));
    } else {
        memcpy(dst, q->buf + pos, first * sizeof(float));
        memcpy(dst + first, q->buf, (to_read - first) * sizeof(float));
    }
    __atomic_store_n(&q->read_idx, r + to_read, __ATOMIC_RELEASE);
    return to_read;
}

size_t phase_audio_spsc_available(const phase_audio_spsc_t *q) {
    if (q == NULL) {
        return 0u;
    }
    uint64_t w = __atomic_load_n(&q->write_idx, __ATOMIC_ACQUIRE);
    uint64_t r = __atomic_load_n(&q->read_idx, __ATOMIC_ACQUIRE);
    return (size_t)(w - r);
}

/* =========================================================================
 * 2. Real-Time Multi-Voice DSP Graph
 * ========================================================================= */
static inline float fast_tanh_pade(float x) {
    /* Clamp for numerical stability and NaN safety */
    if (x != x) return 0.0f;
    if (x > 3.0f) return 1.0f;
    if (x < -3.0f) return -1.0f;
    float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

static inline float fast_sin_poly(float p01) {
    /* p01 in [0, 1); parabolic sine with cubic refinement, zero libm calls */
    float x = p01 - 0.5f;
    float s = x * (8.0f - 16.0f * fabsf(x));
    return 0.225f * (s * fabsf(s) - s) + s;
}

void phase_biquad_set_lowpass(phase_biquad_t *bq, float fs, float fc, float q) {
    if (bq == NULL || fs <= 0.0f || q <= 0.0f) {
        return;
    }
    float w0 = 2.0f * (float)M_PI * (fc / fs);
    float cw = cosf(w0);
    float sw = sinf(w0);
    float alpha = sw / (2.0f * q);
    float inv_a0 = 1.0f / (1.0f + alpha);
    bq->b0 = ((1.0f - cw) * 0.5f) * inv_a0;
    bq->b1 = (1.0f - cw) * inv_a0;
    bq->b2 = bq->b0;
    bq->a1 = (-2.0f * cw) * inv_a0;
    bq->a2 = (1.0f - alpha) * inv_a0;
    bq->z1 = 0.0f;
    bq->z2 = 0.0f;
}

void phase_dsp_init(phase_dsp_graph_t *g, float sample_rate, uint32_t num_voices) {
    if (g == NULL) {
        return;
    }
    memset(g, 0, sizeof(*g));
    g->sample_rate = (sample_rate > 0.0f) ? sample_rate : 48000.0f;
    g->num_voices = (num_voices > PHASE_DSP_MAX_VOICES) ? PHASE_DSP_MAX_VOICES : num_voices;
    if (g->num_voices == 0u) {
        g->num_voices = 1u;
    }
    float inv_v = 1.0f / (float)g->num_voices;
    for (uint32_t v = 0u; v < g->num_voices; ++v) {
        float hz = 110.0f + (float)v * 27.5f;
        g->phase[v] = (float)v * 0.03125f;
        if (g->phase[v] >= 1.0f) g->phase[v] -= floorf(g->phase[v]);
        g->phase_inc[v] = hz / g->sample_rate;
        g->gain[v] = inv_v * (0.65f + 0.35f * (float)(v & 3u) * 0.25f);
    }
    const float cutoffs[PHASE_DSP_NUM_BIQUADS] = { 1800.0f, 3200.0f, 5400.0f, 8800.0f };
    for (uint32_t b = 0u; b < PHASE_DSP_NUM_BIQUADS; ++b) {
        phase_biquad_set_lowpass(&g->eq_l[b], g->sample_rate, cutoffs[b], 0.7071f);
        phase_biquad_set_lowpass(&g->eq_r[b], g->sample_rate, cutoffs[b], 0.7071f);
    }
    g->master_gain = 0.85f;
    g->last_peak = 0.0f;
}

static inline float biquad_step(phase_biquad_t *bq, float x) {
    float y = bq->b0 * x + bq->z1;
    bq->z1 = bq->b1 * x - bq->a1 * y + bq->z2;
    bq->z2 = bq->b2 * x - bq->a2 * y;
    /* Flush tiny denormals to zero for deterministic real-time latency */
    if (fabsf(bq->z1) < 1e-20f) bq->z1 = 0.0f;
    if (fabsf(bq->z2) < 1e-20f) bq->z2 = 0.0f;
    return y;
}

void phase_dsp_process_scalar(
    phase_dsp_graph_t *g,
    float *out_l,
    float *out_r,
    size_t frames
) {
    if (g == NULL || out_l == NULL || out_r == NULL || frames == 0u) {
        return;
    }
    float peak = 0.0f;
    uint32_t nv = g->num_voices;
    float mg = g->master_gain;

    for (size_t i = 0u; i < frames; ++i) {
        float acc_l = 0.0f;
        float acc_r = 0.0f;
        for (uint32_t v = 0u; v < nv; ++v) {
            float p = g->phase[v];
            float s = fast_sin_poly(p) * g->gain[v];
            float np = p + g->phase_inc[v];
            if (np >= 1.0f) np -= 1.0f;
            g->phase[v] = np;
            if ((v & 1u) == 0u) {
                acc_l += s;
                acc_r += s * 0.5f;
            } else {
                acc_l += s * 0.5f;
                acc_r += s;
            }
        }
        float l = acc_l;
        float r = acc_r;
        for (uint32_t b = 0u; b < PHASE_DSP_NUM_BIQUADS; ++b) {
            l = biquad_step(&g->eq_l[b], l);
            r = biquad_step(&g->eq_r[b], r);
        }
        l = fast_tanh_pade(l * mg);
        r = fast_tanh_pade(r * mg);
        out_l[i] = l;
        out_r[i] = r;
        float al = fabsf(l);
        float ar = fabsf(r);
        if (al > peak) peak = al;
        if (ar > peak) peak = ar;
    }
    g->last_peak = peak;
}

void phase_dsp_process_simd(
    phase_dsp_graph_t *g,
    float *out_l,
    float *out_r,
    size_t frames
) {
    if (g == NULL || out_l == NULL || out_r == NULL || frames == 0u) {
        return;
    }
#if PHASE_AUDIO_HAS_NEON
    float peak = 0.0f;
    uint32_t nv = g->num_voices;
    float mg = g->master_gain;
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_eight = vdupq_n_f32(8.0f);
    const float32x4_t v_sixteen = vdupq_n_f32(16.0f);
    const float32x4_t v_c225 = vdupq_n_f32(0.225f);
    const float32x4_t v_pan_l = { 1.0f, 0.5f, 1.0f, 0.5f };
    const float32x4_t v_pan_r = { 0.5f, 1.0f, 0.5f, 1.0f };

    for (size_t i = 0u; i < frames; ++i) {
        float32x4_t sum_l0 = vdupq_n_f32(0.0f);
        float32x4_t sum_r0 = vdupq_n_f32(0.0f);
        float32x4_t sum_l1 = vdupq_n_f32(0.0f);
        float32x4_t sum_r1 = vdupq_n_f32(0.0f);
        uint32_t v = 0u;
        for (; v + 8u <= nv; v += 8u) {
            float32x4_t p0 = vld1q_f32(&g->phase[v]);
            float32x4_t p1 = vld1q_f32(&g->phase[v + 4u]);
            float32x4_t inc0 = vld1q_f32(&g->phase_inc[v]);
            float32x4_t inc1 = vld1q_f32(&g->phase_inc[v + 4u]);
            float32x4_t gn0 = vld1q_f32(&g->gain[v]);
            float32x4_t gn1 = vld1q_f32(&g->gain[v + 4u]);

            float32x4_t x0 = vsubq_f32(p0, v_half);
            float32x4_t x1 = vsubq_f32(p1, v_half);
            float32x4_t s0 = vmulq_f32(x0, vmlsq_f32(v_eight, v_sixteen, vabsq_f32(x0)));
            float32x4_t s1 = vmulq_f32(x1, vmlsq_f32(v_eight, v_sixteen, vabsq_f32(x1)));
            float32x4_t ref0 = vmlsq_f32(s0, v_c225, vmlsq_f32(s0, s0, vabsq_f32(s0)));
            float32x4_t ref1 = vmlsq_f32(s1, v_c225, vmlsq_f32(s1, s1, vabsq_f32(s1)));
            float32x4_t sig0 = vmulq_f32(ref0, gn0);
            float32x4_t sig1 = vmulq_f32(ref1, gn1);

            sum_l0 = vmlaq_f32(sum_l0, sig0, v_pan_l);
            sum_r0 = vmlaq_f32(sum_r0, sig0, v_pan_r);
            sum_l1 = vmlaq_f32(sum_l1, sig1, v_pan_l);
            sum_r1 = vmlaq_f32(sum_r1, sig1, v_pan_r);

            float32x4_t np0 = vaddq_f32(p0, inc0);
            float32x4_t np1 = vaddq_f32(p1, inc1);
            np0 = vsubq_f32(np0, vreinterpretq_f32_u32(vandq_u32(vcgeq_f32(np0, v_one), vreinterpretq_u32_f32(v_one))));
            np1 = vsubq_f32(np1, vreinterpretq_f32_u32(vandq_u32(vcgeq_f32(np1, v_one), vreinterpretq_u32_f32(v_one))));
            vst1q_f32(&g->phase[v], np0);
            vst1q_f32(&g->phase[v + 4u], np1);
        }
        for (; v + 4u <= nv; v += 4u) {
            float32x4_t p = vld1q_f32(&g->phase[v]);
            float32x4_t inc = vld1q_f32(&g->phase_inc[v]);
            float32x4_t gn = vld1q_f32(&g->gain[v]);

            float32x4_t x = vsubq_f32(p, v_half);
            float32x4_t ax = vabsq_f32(x);
            float32x4_t s = vmulq_f32(x, vmlsq_f32(v_eight, v_sixteen, ax));
            float32x4_t as = vabsq_f32(s);
            float32x4_t refined = vmlsq_f32(s, v_c225, vmlsq_f32(s, s, as));
            float32x4_t sig = vmulq_f32(refined, gn);

            sum_l0 = vmlaq_f32(sum_l0, sig, v_pan_l);
            sum_r0 = vmlaq_f32(sum_r0, sig, v_pan_r);

            float32x4_t np = vaddq_f32(p, inc);
            uint32x4_t wrap = vcgeq_f32(np, v_one);
            np = vsubq_f32(np, vreinterpretq_f32_u32(vandq_u32(wrap, vreinterpretq_u32_f32(v_one))));
            vst1q_f32(&g->phase[v], np);
        }
        float acc_l = vaddvq_f32(vaddq_f32(sum_l0, sum_l1));
        float acc_r = vaddvq_f32(vaddq_f32(sum_r0, sum_r1));
        for (; v < nv; ++v) {
            float p = g->phase[v];
            float s = fast_sin_poly(p) * g->gain[v];
            float np = p + g->phase_inc[v];
            if (np >= 1.0f) np -= 1.0f;
            g->phase[v] = np;
            if ((v & 1u) == 0u) {
                acc_l += s;
                acc_r += s * 0.5f;
            } else {
                acc_l += s * 0.5f;
                acc_r += s;
            }
        }
        float l = acc_l;
        float r = acc_r;
        for (uint32_t b = 0u; b < PHASE_DSP_NUM_BIQUADS; ++b) {
            l = biquad_step(&g->eq_l[b], l);
            r = biquad_step(&g->eq_r[b], r);
        }
        l = fast_tanh_pade(l * mg);
        r = fast_tanh_pade(r * mg);
        out_l[i] = l;
        out_r[i] = r;
        float al = fabsf(l);
        float ar = fabsf(r);
        if (al > peak) peak = al;
        if (ar > peak) peak = ar;
    }
    g->last_peak = peak;
#else
    phase_dsp_process_scalar(g, out_l, out_r, frames);
#endif
}

/* =========================================================================
 * 3. 120 Hz Reactive Native UI Layout & Minimal-Diff Engine
 * ========================================================================= */
void phase_ui_tree_init(phase_ui_tree_t *t, phase_ui_node_t *backing, size_t cap) {
    if (t == NULL) {
        return;
    }
    t->nodes = backing;
    t->count = 0u;
    t->cap = cap;
}

int32_t phase_ui_add_node(
    phase_ui_tree_t *t,
    int32_t parent,
    uint8_t dir,
    float pref_w,
    float pref_h,
    float flex_grow,
    uint16_t pad_px,
    float gap_px,
    uint32_t color_rgba
) {
    if (t == NULL || t->nodes == NULL || t->count >= t->cap) {
        return -1;
    }
    int32_t id = (int32_t)t->count++;
    phase_ui_node_t *n = &t->nodes[id];
    memset(n, 0, sizeof(*n));
    n->parent = parent;
    n->first_child = -1;
    n->next_sibling = -1;
    n->dir = dir;
    n->dirty = 1u;
    n->pad_px = pad_px;
    n->gap_px = gap_px;
    n->flex_grow = flex_grow;
    n->pref_w = pref_w;
    n->pref_h = pref_h;
    n->color_rgba = color_rgba;

    if (parent >= 0 && (size_t)parent < t->count - 1u) {
        phase_ui_node_t *p = &t->nodes[parent];
        n->next_sibling = p->first_child;
        p->first_child = id;
    }
    return id;
}

static void layout_node(phase_ui_tree_t *t, int32_t id, float x, float y, float w, float h) {
    phase_ui_node_t *n = &t->nodes[id];
    n->x = x;
    n->y = y;
    n->w = w;
    n->h = h;
    if (n->first_child < 0) {
        return;
    }
    float pad = (float)n->pad_px;
    float ix = x + pad;
    float iy = y + pad;
    float iw = w - 2.0f * pad;
    float ih = h - 2.0f * pad;
    if (iw < 0.0f) iw = 0.0f;
    if (ih < 0.0f) ih = 0.0f;

    float fixed_sum = 0.0f;
    float grow_sum = 0.0f;
    int32_t nchild = 0;
    for (int32_t c = n->first_child; c >= 0; c = t->nodes[c].next_sibling) {
        phase_ui_node_t *ch = &t->nodes[c];
        fixed_sum += (n->dir == PHASE_UI_ROW) ? ch->pref_w : ch->pref_h;
        grow_sum += ch->flex_grow;
        nchild += 1;
    }
    float total_gap = (nchild > 1) ? n->gap_px * (float)(nchild - 1) : 0.0f;
    float avail = ((n->dir == PHASE_UI_ROW) ? iw : ih) - fixed_sum - total_gap;
    if (avail < 0.0f) avail = 0.0f;

    float cursor = (n->dir == PHASE_UI_ROW) ? ix : iy;
    for (int32_t c = n->first_child; c >= 0; c = t->nodes[c].next_sibling) {
        phase_ui_node_t *ch = &t->nodes[c];
        float extra = (grow_sum > 0.0f && ch->flex_grow > 0.0f)
            ? avail * (ch->flex_grow / grow_sum)
            : 0.0f;
        if (n->dir == PHASE_UI_ROW) {
            float cw = ch->pref_w + extra;
            float ch_h = (ch->pref_h > 0.0f) ? ch->pref_h : ih;
            layout_node(t, c, cursor, iy, cw, ch_h);
            cursor += cw + n->gap_px;
        } else {
            float ch_h = ch->pref_h + extra;
            float cw = (ch->pref_w > 0.0f) ? ch->pref_w : iw;
            layout_node(t, c, ix, cursor, cw, ch_h);
            cursor += ch_h + n->gap_px;
        }
    }
}

void phase_ui_layout(phase_ui_tree_t *t, float root_w, float root_h) {
    if (t == NULL || t->nodes == NULL || t->count == 0u) {
        return;
    }
    layout_node(t, 0, 0.0f, 0.0f, root_w, root_h);
}

static inline uint64_t hash_ui_node(const phase_ui_node_t *n) {
    uint64_t h = 14695981039346656037ULL;
    uint32_t words[5];
    memcpy(&words[0], &n->x, 4u);
    memcpy(&words[1], &n->y, 4u);
    memcpy(&words[2], &n->w, 4u);
    memcpy(&words[3], &n->h, 4u);
    words[4] = n->color_rgba;
    for (size_t i = 0u; i < 5u; ++i) {
        h ^= (uint64_t)words[i];
        h *= 1099511628211ULL;
    }
    return h;
}

size_t phase_ui_diff(phase_ui_tree_t *t, phase_ui_patch_t *out_patches, size_t max_patches) {
    if (t == NULL || t->nodes == NULL || out_patches == NULL || max_patches == 0u) {
        return 0u;
    }
    size_t emitted = 0u;
    for (size_t i = 0u; i < t->count; ++i) {
        phase_ui_node_t *n = &t->nodes[i];
        uint64_t nh = hash_ui_node(n);
        if (nh != n->prev_hash) {
            if (emitted < max_patches) {
                phase_ui_patch_t *p = &out_patches[emitted];
                p->node_idx = (uint32_t)i;
                p->ops = (uint32_t)(PHASE_UI_OP_MOVE | PHASE_UI_OP_RESIZE | PHASE_UI_OP_RECOLOR);
                p->x = n->x;
                p->y = n->y;
                p->w = n->w;
                p->h = n->h;
                p->color_rgba = n->color_rgba;
            }
            n->prev_hash = nh;
            n->dirty = 0u;
            emitted += 1u;
        }
    }
    return emitted;
}
