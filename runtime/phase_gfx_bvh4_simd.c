#include "phase_gfx_bvh4_simd.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

const char *phase_gfx_bvh4_isa_name(void) {
#if defined(__AVX512F__)
    return "AVX-512F";
#elif defined(__AVX2__)
    return "AVX2";
#elif defined(__aarch64__) || defined(__ARM_NEON)
    return "ARM64-NEON";
#else
    return "SCALAR";
#endif
}

static inline float fminf_fast(float a, float b) { return a < b ? a : b; }
static inline float fmaxf_fast(float a, float b) { return a > b ? a : b; }

typedef struct {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;
} box3_t;

static box3_t bounds_range(const phase_aabb_prim_t *p, size_t start, size_t end) {
    box3_t b = { 1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f };
    for (size_t i = start; i < end; ++i) {
        if (p[i].min_x < b.min_x) b.min_x = p[i].min_x;
        if (p[i].min_y < b.min_y) b.min_y = p[i].min_y;
        if (p[i].min_z < b.min_z) b.min_z = p[i].min_z;
        if (p[i].max_x > b.max_x) b.max_x = p[i].max_x;
        if (p[i].max_y > b.max_y) b.max_y = p[i].max_y;
        if (p[i].max_z > b.max_z) b.max_z = p[i].max_z;
    }
    return b;
}

static size_t partition_mid(phase_aabb_prim_t *p, size_t start, size_t end) {
    box3_t cb = { 1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f };
    for (size_t i = start; i < end; ++i) {
        float cx = 0.5f * (p[i].min_x + p[i].max_x);
        float cy = 0.5f * (p[i].min_y + p[i].max_y);
        float cz = 0.5f * (p[i].min_z + p[i].max_z);
        if (cx < cb.min_x) cb.min_x = cx;
        if (cx > cb.max_x) cb.max_x = cx;
        if (cy < cb.min_y) cb.min_y = cy;
        if (cy > cb.max_y) cb.max_y = cy;
        if (cz < cb.min_z) cb.min_z = cz;
        if (cz > cb.max_z) cb.max_z = cz;
    }
    float ex = cb.max_x - cb.min_x;
    float ey = cb.max_y - cb.min_y;
    float ez = cb.max_z - cb.min_z;
    int axis = (ex >= ey && ex >= ez) ? 0 : ((ey >= ez) ? 1 : 2);
    float mid = (axis == 0) ? 0.5f * (cb.min_x + cb.max_x)
              : (axis == 1) ? 0.5f * (cb.min_y + cb.max_y)
                            : 0.5f * (cb.min_z + cb.max_z);

    size_t i = start, j = end;
    while (i < j) {
        float c = (axis == 0) ? 0.5f * (p[i].min_x + p[i].max_x)
                : (axis == 1) ? 0.5f * (p[i].min_y + p[i].max_y)
                              : 0.5f * (p[i].min_z + p[i].max_z);
        if (c < mid) {
            i++;
        } else {
            j--;
            phase_aabb_prim_t tmp = p[i];
            p[i] = p[j];
            p[j] = tmp;
        }
    }
    if (i == start || i == end) i = start + (end - start) / 2;
    return i;
}

static int32_t build_node_rec(phase_bvh4_t *bvh, size_t start, size_t end) {
    if (bvh->node_count >= bvh->node_cap) {
        size_t new_cap = bvh->node_cap ? bvh->node_cap * 2 : 64;
        phase_bvh4_node_t *nn = (phase_bvh4_node_t *)aligned_alloc(64, new_cap * sizeof(phase_bvh4_node_t));
        if (!nn) return -1;
        if (bvh->nodes) {
            memcpy(nn, bvh->nodes, bvh->node_count * sizeof(phase_bvh4_node_t));
            free(bvh->nodes);
        }
        bvh->nodes = nn;
        bvh->node_cap = new_cap;
    }

    int32_t idx = (int32_t)bvh->node_count++;
    phase_bvh4_node_t init;
    for (int c = 0; c < 4; ++c) {
        init.min_x[c] = 1e30f; init.min_y[c] = 1e30f; init.min_z[c] = 1e30f;
        init.max_x[c] = -1e30f; init.max_y[c] = -1e30f; init.max_z[c] = -1e30f;
        init.child[c] = INT32_MIN;
        init.count[c] = 0;
    }
    bvh->nodes[idx] = init;

    /* Split [start, end) into up to 4 children via 2 levels of midpoint partitioning */
    size_t spans_s[4], spans_e[4];
    int n_ch = 0;
    if (end - start <= 16) {
        /* 4 direct leaves */
        size_t chunk = (end - start + 3) / 4;
        for (size_t s = start; s < end && n_ch < 4; s += chunk) {
            size_t e = s + chunk;
            if (e > end) e = end;
            spans_s[n_ch] = s;
            spans_e[n_ch] = e;
            n_ch++;
        }
    } else {
        size_t m = partition_mid(bvh->prims, start, end);
        size_t ml = partition_mid(bvh->prims, start, m);
        size_t mr = partition_mid(bvh->prims, m, end);
        size_t pts[5] = { start, ml, m, mr, end };
        for (int c = 0; c < 4; ++c) {
            if (pts[c] < pts[c + 1]) {
                spans_s[n_ch] = pts[c];
                spans_e[n_ch] = pts[c + 1];
                n_ch++;
            }
        }
    }

    for (int c = 0; c < n_ch; ++c) {
        size_t s = spans_s[c], e = spans_e[c];
        box3_t b = bounds_range(bvh->prims, s, e);
        int32_t ch_ref;
        int32_t ch_cnt;
        if (e - s <= 4) {
            ch_ref = ~(int32_t)s;
            ch_cnt = (int32_t)(e - s);
        } else {
            ch_ref = build_node_rec(bvh, s, e);
            ch_cnt = 0;
            if (ch_ref < 0) return -1;
        }
        /* Re-index bvh->nodes[idx] after recursive call because realloc may move bvh->nodes */
        bvh->nodes[idx].min_x[c] = b.min_x;
        bvh->nodes[idx].min_y[c] = b.min_y;
        bvh->nodes[idx].min_z[c] = b.min_z;
        bvh->nodes[idx].max_x[c] = b.max_x;
        bvh->nodes[idx].max_y[c] = b.max_y;
        bvh->nodes[idx].max_z[c] = b.max_z;
        bvh->nodes[idx].child[c] = ch_ref;
        bvh->nodes[idx].count[c] = ch_cnt;
    }
    return idx;
}

int phase_gfx_bvh4_build(phase_bvh4_t *bvh, const phase_aabb_prim_t *prims, size_t n_prims) {
    memset(bvh, 0, sizeof(*bvh));
    if (n_prims == 0 || !prims) return -1;
    bvh->prims = (phase_aabb_prim_t *)malloc(n_prims * sizeof(phase_aabb_prim_t));
    if (!bvh->prims) return -1;
    memcpy(bvh->prims, prims, n_prims * sizeof(phase_aabb_prim_t));
    bvh->prim_count = n_prims;
    if (build_node_rec(bvh, 0, n_prims) < 0) {
        phase_gfx_bvh4_free(bvh);
        return -1;
    }
    return 0;
}

void phase_gfx_bvh4_free(phase_bvh4_t *bvh) {
    if (!bvh) return;
    free(bvh->nodes);
    free(bvh->prims);
    memset(bvh, 0, sizeof(*bvh));
}

static inline float slab_intersect_scalar(
    float ox, float oy, float oz,
    float invx, float invy, float invz,
    float bminx, float bminy, float bminz,
    float bmaxx, float bmaxy, float bmaxz,
    float tmax
) {
    float tx1 = (bminx - ox) * invx;
    float tx2 = (bmaxx - ox) * invx;
    float tmin = fminf_fast(tx1, tx2);
    float tfar = fmaxf_fast(tx1, tx2);

    float ty1 = (bminy - oy) * invy;
    float ty2 = (bmaxy - oy) * invy;
    tmin = fmaxf_fast(tmin, fminf_fast(ty1, ty2));
    tfar = fminf_fast(tfar, fmaxf_fast(ty1, ty2));

    float tz1 = (bminz - oz) * invz;
    float tz2 = (bmaxz - oz) * invz;
    tmin = fmaxf_fast(tmin, fminf_fast(tz1, tz2));
    tfar = fminf_fast(tfar, fmaxf_fast(tz1, tz2));

    if (tfar >= tmin && tfar > 0.0f && tmin < tmax) {
        return tmin > 0.0f ? tmin : tfar;
    }
    return -1.0f;
}

void phase_gfx_bvh4_trace_scalar(
    const phase_bvh4_t *bvh,
    const phase_ray_t *rays,
    phase_hit_t *hits,
    size_t n_rays
) {
    if (!bvh || !bvh->nodes || bvh->node_count == 0) return;
    for (size_t r = 0; r < n_rays; ++r) {
        float ox = rays[r].ox, oy = rays[r].oy, oz = rays[r].oz;
        float dx = rays[r].dx, dy = rays[r].dy, dz = rays[r].dz;
        float invx = fabsf(dx) < 1e-8f ? 1e8f : (1.0f / dx);
        float invy = fabsf(dy) < 1e-8f ? 1e8f : (1.0f / dy);
        float invz = fabsf(dz) < 1e-8f ? 1e8f : (1.0f / dz);

        float best_t = rays[r].t_max;
        int32_t best_id = -1;
        int32_t best_mat = -1;
        int32_t steps = 0;

        int32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            int32_t ni = stack[--sp];
            const phase_bvh4_node_t *nd = &bvh->nodes[ni];
            steps++;

            for (int c = 0; c < 4; ++c) {
                int32_t ch = nd->child[c];
                if (ch == INT32_MIN) continue;
                float t = slab_intersect_scalar(
                    ox, oy, oz, invx, invy, invz,
                    nd->min_x[c], nd->min_y[c], nd->min_z[c],
                    nd->max_x[c], nd->max_y[c], nd->max_z[c],
                    best_t
                );
                if (t >= 0.0f) {
                    if (ch < 0) {
                        size_t ps = (size_t)(~ch);
                        size_t pe = ps + (size_t)nd->count[c];
                        for (size_t p = ps; p < pe; ++p) {
                            const phase_aabb_prim_t *pr = &bvh->prims[p];
                            float tp = slab_intersect_scalar(
                                ox, oy, oz, invx, invy, invz,
                                pr->min_x, pr->min_y, pr->min_z,
                                pr->max_x, pr->max_y, pr->max_z,
                                best_t
                            );
                            if (tp >= 0.0f && tp < best_t) {
                                best_t = tp;
                                best_id = pr->prim_id;
                                best_mat = pr->mat_id;
                            }
                        }
                    } else if (sp < 64) {
                        stack[sp++] = ch;
                    }
                }
            }
        }
        hits[r].t_hit = best_t;
        hits[r].prim_id = best_id;
        hits[r].mat_id = best_mat;
        hits[r].steps = steps;
    }
}

void phase_gfx_bvh4_trace_simd(
    const phase_bvh4_t *bvh,
    const phase_ray_t *rays,
    phase_hit_t *hits,
    size_t n_rays
) {
    if (!bvh || !bvh->nodes || bvh->node_count == 0) return;

#if defined(__AVX512F__)
    /* 4-ray packet x 4-wide BVH4 = 16 float lanes in a single __m512 instruction! */
    size_t r = 0;
    for (; r + 4 <= n_rays; r += 4) {
        float ox_a[16], oy_a[16], oz_a[16], ix_a[16], iy_a[16], iz_a[16], bt_a[16];
        float best_t[4];
        int32_t best_id[4] = { -1, -1, -1, -1 };
        int32_t best_mat[4] = { -1, -1, -1, -1 };
        int32_t steps = 0;

        for (int k = 0; k < 4; ++k) {
            float dx = rays[r + k].dx, dy = rays[r + k].dy, dz = rays[r + k].dz;
            float invx = fabsf(dx) < 1e-8f ? 1e8f : (1.0f / dx);
            float invy = fabsf(dy) < 1e-8f ? 1e8f : (1.0f / dy);
            float invz = fabsf(dz) < 1e-8f ? 1e8f : (1.0f / dz);
            best_t[k] = rays[r + k].t_max;
            for (int c = 0; c < 4; ++c) {
                int lane = k * 4 + c;
                ox_a[lane] = rays[r + k].ox;
                oy_a[lane] = rays[r + k].oy;
                oz_a[lane] = rays[r + k].oz;
                ix_a[lane] = invx;
                iy_a[lane] = invy;
                iz_a[lane] = invz;
                bt_a[lane] = best_t[k];
            }
        }
        __m512 vox = _mm512_loadu_ps(ox_a);
        __m512 voy = _mm512_loadu_ps(oy_a);
        __m512 voz = _mm512_loadu_ps(oz_a);
        __m512 vix = _mm512_loadu_ps(ix_a);
        __m512 viy = _mm512_loadu_ps(iy_a);
        __m512 viz = _mm512_loadu_ps(iz_a);
        __m512 vzero = _mm512_setzero_ps();

        int32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            int32_t ni = stack[--sp];
            const phase_bvh4_node_t *nd = &bvh->nodes[ni];
            steps++;

            /* Broadcast 4-float child AABB arrays across all 4 rays in 16 lanes */
            __m128 mn_x4 = _mm_load_ps(nd->min_x);
            __m128 mn_y4 = _mm_load_ps(nd->min_y);
            __m128 mn_z4 = _mm_load_ps(nd->min_z);
            __m128 mx_x4 = _mm_load_ps(nd->max_x);
            __m128 mx_y4 = _mm_load_ps(nd->max_y);
            __m128 mx_z4 = _mm_load_ps(nd->max_z);

            __m512 bminx = _mm512_broadcast_f32x4(mn_x4);
            __m512 bminy = _mm512_broadcast_f32x4(mn_y4);
            __m512 bminz = _mm512_broadcast_f32x4(mn_z4);
            __m512 bmaxx = _mm512_broadcast_f32x4(mx_x4);
            __m512 bmaxy = _mm512_broadcast_f32x4(mx_y4);
            __m512 bmaxz = _mm512_broadcast_f32x4(mx_z4);

            for (int k = 0; k < 4; ++k) {
                bt_a[k * 4 + 0] = best_t[k];
                bt_a[k * 4 + 1] = best_t[k];
                bt_a[k * 4 + 2] = best_t[k];
                bt_a[k * 4 + 3] = best_t[k];
            }
            __m512 vbt = _mm512_loadu_ps(bt_a);

            __m512 tx1 = _mm512_mul_ps(_mm512_sub_ps(bminx, vox), vix);
            __m512 tx2 = _mm512_mul_ps(_mm512_sub_ps(bmaxx, vox), vix);
            __m512 tmin = _mm512_min_ps(tx1, tx2);
            __m512 tfar = _mm512_max_ps(tx1, tx2);

            __m512 ty1 = _mm512_mul_ps(_mm512_sub_ps(bminy, voy), viy);
            __m512 ty2 = _mm512_mul_ps(_mm512_sub_ps(bmaxy, voy), viy);
            tmin = _mm512_max_ps(tmin, _mm512_min_ps(ty1, ty2));
            tfar = _mm512_min_ps(tfar, _mm512_max_ps(ty1, ty2));

            __m512 tz1 = _mm512_mul_ps(_mm512_sub_ps(bminz, voz), viz);
            __m512 tz2 = _mm512_mul_ps(_mm512_sub_ps(bmaxz, voz), viz);
            tmin = _mm512_max_ps(tmin, _mm512_min_ps(tz1, tz2));
            tfar = _mm512_min_ps(tfar, _mm512_max_ps(tz1, tz2));

            __mmask16 m_hit = _mm512_cmp_ps_mask(tfar, tmin, _CMP_GE_OQ)
                            & _mm512_cmp_ps_mask(tfar, vzero, _CMP_GT_OQ)
                            & _mm512_cmp_ps_mask(tmin, vbt, _CMP_LT_OQ);

            /* Collapse 16-bit mask across the 4 rays into 4 child-hit bits */
            unsigned child_mask = (unsigned)((m_hit | (m_hit >> 4) | (m_hit >> 8) | (m_hit >> 12)) & 0xFu);
            for (int c = 0; c < 4; ++c) {
                if (!(child_mask & (1u << c))) continue;
                int32_t ch = nd->child[c];
                if (ch == INT32_MIN) continue;
                if (ch < 0) {
                    size_t ps = (size_t)(~ch);
                    size_t pe = ps + (size_t)nd->count[c];
                    for (int k = 0; k < 4; ++k) {
                        if (!(m_hit & (1u << (k * 4 + c)))) continue;
                        float ox = ox_a[k * 4], oy = oy_a[k * 4], oz = oz_a[k * 4];
                        float ix = ix_a[k * 4], iy = iy_a[k * 4], iz = iz_a[k * 4];
                        for (size_t p = ps; p < pe; ++p) {
                            const phase_aabb_prim_t *pr = &bvh->prims[p];
                            float tp = slab_intersect_scalar(
                                ox, oy, oz, ix, iy, iz,
                                pr->min_x, pr->min_y, pr->min_z,
                                pr->max_x, pr->max_y, pr->max_z,
                                best_t[k]
                            );
                            if (tp >= 0.0f && tp < best_t[k]) {
                                best_t[k] = tp;
                                best_id[k] = pr->prim_id;
                                best_mat[k] = pr->mat_id;
                            }
                        }
                    }
                } else if (sp < 64) {
                    stack[sp++] = ch;
                }
            }
        }

        for (int k = 0; k < 4; ++k) {
            hits[r + k].t_hit = best_t[k];
            hits[r + k].prim_id = best_id[k];
            hits[r + k].mat_id = best_mat[k];
            hits[r + k].steps = steps;
        }
    }
    if (r < n_rays) {
        phase_gfx_bvh4_trace_scalar(bvh, rays + r, hits + r, n_rays - r);
    }
#elif defined(__aarch64__) || defined(__ARM_NEON)
    /* Native 4-wide ARM64 NEON BVH4 traversal (zero sse2neon) */
    for (size_t r = 0; r < n_rays; ++r) {
        float ox = rays[r].ox, oy = rays[r].oy, oz = rays[r].oz;
        float dx = rays[r].dx, dy = rays[r].dy, dz = rays[r].dz;
        float invx = fabsf(dx) < 1e-8f ? 1e8f : (1.0f / dx);
        float invy = fabsf(dy) < 1e-8f ? 1e8f : (1.0f / dy);
        float invz = fabsf(dz) < 1e-8f ? 1e8f : (1.0f / dz);

        float32x4_t vox = vdupq_n_f32(ox), voy = vdupq_n_f32(oy), voz = vdupq_n_f32(oz);
        float32x4_t vix = vdupq_n_f32(invx), viy = vdupq_n_f32(invy), viz = vdupq_n_f32(invz);
        float32x4_t vzero = vdupq_n_f32(0.0f);

        float best_t = rays[r].t_max;
        int32_t best_id = -1, best_mat = -1, steps = 0;
        int32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            int32_t ni = stack[--sp];
            const phase_bvh4_node_t *nd = &bvh->nodes[ni];
            steps++;

            float32x4_t tx1 = vmulq_f32(vsubq_f32(vld1q_f32(nd->min_x), vox), vix);
            float32x4_t tx2 = vmulq_f32(vsubq_f32(vld1q_f32(nd->max_x), vox), vix);
            float32x4_t tmin = vminq_f32(tx1, tx2);
            float32x4_t tfar = vmaxq_f32(tx1, tx2);

            float32x4_t ty1 = vmulq_f32(vsubq_f32(vld1q_f32(nd->min_y), voy), viy);
            float32x4_t ty2 = vmulq_f32(vsubq_f32(vld1q_f32(nd->max_y), voy), viy);
            tmin = vmaxq_f32(tmin, vminq_f32(ty1, ty2));
            tfar = vminq_f32(tfar, vmaxq_f32(ty1, ty2));

            float32x4_t tz1 = vmulq_f32(vsubq_f32(vld1q_f32(nd->min_z), voz), viz);
            float32x4_t tz2 = vmulq_f32(vsubq_f32(vld1q_f32(nd->max_z), voz), viz);
            tmin = vmaxq_f32(tmin, vminq_f32(tz1, tz2));
            tfar = vminq_f32(tfar, vmaxq_f32(tz1, tz2));

            uint32x4_t hit = vandq_u32(
                vcgeq_f32(tfar, tmin),
                vandq_u32(vcgtq_f32(tfar, vzero), vcltq_f32(tmin, vdupq_n_f32(best_t)))
            );
            uint32_t lanes[4];
            vst1q_u32(lanes, hit);
            for (int c = 0; c < 4; ++c) {
                if (!lanes[c] || nd->child[c] == INT32_MIN) continue;
                int32_t ch = nd->child[c];
                if (ch < 0) {
                    size_t ps = (size_t)(~ch), pe = ps + (size_t)nd->count[c];
                    for (size_t p = ps; p < pe; ++p) {
                        const phase_aabb_prim_t *pr = &bvh->prims[p];
                        float tp = slab_intersect_scalar(
                            ox, oy, oz, invx, invy, invz,
                            pr->min_x, pr->min_y, pr->min_z,
                            pr->max_x, pr->max_y, pr->max_z,
                            best_t
                        );
                        if (tp >= 0.0f && tp < best_t) {
                            best_t = tp; best_id = pr->prim_id; best_mat = pr->mat_id;
                        }
                    }
                } else if (sp < 64) {
                    stack[sp++] = ch;
                }
            }
        }
        hits[r].t_hit = best_t;
        hits[r].prim_id = best_id;
        hits[r].mat_id = best_mat;
        hits[r].steps = steps;
    }
#else
    phase_gfx_bvh4_trace_scalar(bvh, rays, hits, n_rays);
#endif
}

int64_t phase_gfx_broadphase_overlap_scalar(
    const float *q_min_x, const float *q_min_y, const float *q_min_z,
    const float *q_max_x, const float *q_max_y, const float *q_max_z,
    size_t n_queries,
    const float *t_min_x, const float *t_min_y, const float *t_min_z,
    const float *t_max_x, const float *t_max_y, const float *t_max_z,
    size_t n_targets
) {
    int64_t count = 0;
    for (size_t q = 0; q < n_queries; ++q) {
        float qnx = q_min_x[q], qny = q_min_y[q], qnz = q_min_z[q];
        float qxx = q_max_x[q], qxy = q_max_y[q], qxz = q_max_z[q];
        for (size_t t = 0; t < n_targets; ++t) {
            if (qnx <= t_max_x[t] && qxx >= t_min_x[t] &&
                qny <= t_max_y[t] && qxy >= t_min_y[t] &&
                qnz <= t_max_z[t] && qxz >= t_min_z[t]) {
                count++;
            }
        }
    }
    return count;
}

int64_t phase_gfx_broadphase_overlap_simd(
    const float *q_min_x, const float *q_min_y, const float *q_min_z,
    const float *q_max_x, const float *q_max_y, const float *q_max_z,
    size_t n_queries,
    const float *t_min_x, const float *t_min_y, const float *t_min_z,
    const float *t_max_x, const float *t_max_y, const float *t_max_z,
    size_t n_targets
) {
    int64_t count = 0;
#if defined(__AVX512F__)
    for (size_t q = 0; q < n_queries; ++q) {
        __m512 qnx = _mm512_set1_ps(q_min_x[q]);
        __m512 qny = _mm512_set1_ps(q_min_y[q]);
        __m512 qnz = _mm512_set1_ps(q_min_z[q]);
        __m512 qxx = _mm512_set1_ps(q_max_x[q]);
        __m512 qxy = _mm512_set1_ps(q_max_y[q]);
        __m512 qxz = _mm512_set1_ps(q_max_z[q]);
        size_t t = 0;
        for (; t + 16 <= n_targets; t += 16) {
            __mmask16 m = _mm512_cmp_ps_mask(qnx, _mm512_loadu_ps(t_max_x + t), _CMP_LE_OQ);
            m &= _mm512_cmp_ps_mask(qxx, _mm512_loadu_ps(t_min_x + t), _CMP_GE_OQ);
            if (!m) continue;
            m &= _mm512_cmp_ps_mask(qny, _mm512_loadu_ps(t_max_y + t), _CMP_LE_OQ);
            m &= _mm512_cmp_ps_mask(qxy, _mm512_loadu_ps(t_min_y + t), _CMP_GE_OQ);
            if (!m) continue;
            m &= _mm512_cmp_ps_mask(qnz, _mm512_loadu_ps(t_max_z + t), _CMP_LE_OQ);
            m &= _mm512_cmp_ps_mask(qxz, _mm512_loadu_ps(t_min_z + t), _CMP_GE_OQ);
            count += __builtin_popcount((unsigned)m);
        }
        for (; t < n_targets; ++t) {
            if (q_min_x[q] <= t_max_x[t] && q_max_x[q] >= t_min_x[t] &&
                q_min_y[q] <= t_max_y[t] && q_max_y[q] >= t_min_y[t] &&
                q_min_z[q] <= t_max_z[t] && q_max_z[q] >= t_min_z[t]) {
                count++;
            }
        }
    }
#elif defined(__aarch64__) || defined(__ARM_NEON)
    for (size_t q = 0; q < n_queries; ++q) {
        float32x4_t qnx = vdupq_n_f32(q_min_x[q]), qny = vdupq_n_f32(q_min_y[q]), qnz = vdupq_n_f32(q_min_z[q]);
        float32x4_t qxx = vdupq_n_f32(q_max_x[q]), qxy = vdupq_n_f32(q_max_y[q]), qxz = vdupq_n_f32(q_max_z[q]);
        size_t t = 0;
        for (; t + 4 <= n_targets; t += 4) {
            uint32x4_t m = vandq_u32(vcleq_f32(qnx, vld1q_f32(t_max_x + t)), vcgeq_f32(qxx, vld1q_f32(t_min_x + t)));
            m = vandq_u32(m, vandq_u32(vcleq_f32(qny, vld1q_f32(t_max_y + t)), vcgeq_f32(qxy, vld1q_f32(t_min_y + t))));
            m = vandq_u32(m, vandq_u32(vcleq_f32(qnz, vld1q_f32(t_max_z + t)), vcgeq_f32(qxz, vld1q_f32(t_min_z + t))));
            uint32_t lanes[4];
            vst1q_u32(lanes, m);
            count += (lanes[0] != 0) + (lanes[1] != 0) + (lanes[2] != 0) + (lanes[3] != 0);
        }
        for (; t < n_targets; ++t) {
            if (q_min_x[q] <= t_max_x[t] && q_max_x[q] >= t_min_x[t] &&
                q_min_y[q] <= t_max_y[t] && q_max_y[q] >= t_min_y[t] &&
                q_min_z[q] <= t_max_z[t] && q_max_z[q] >= t_min_z[t]) {
                count++;
            }
        }
    }
#else
    count = phase_gfx_broadphase_overlap_scalar(
        q_min_x, q_min_y, q_min_z, q_max_x, q_max_y, q_max_z, n_queries,
        t_min_x, t_min_y, t_min_z, t_max_x, t_max_y, t_max_z, n_targets
    );
#endif
    return count;
}
