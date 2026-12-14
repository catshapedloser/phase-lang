#include <metal_stdlib>
using namespace metal;

/* ============================================================================
 * Phase v2 Milestone V2.2 — Production BitNet-b1.58 & Binary (`b1`/`t2`)
 * Metal 4 Kernels (ALL Wave 1 Audit Fixes Baked In):
 *   1. `metal_tern160_m5_lm_head`: exact arbitrary `p.v_offset` row-base addressing
 *   2. Clamped `243..255` LUT safety (`Lut5Half16` entries 243..255 = 0)
 *   3. Disjoint `sh_sg[8], sh_mx[8], sh_inv_rms, sh_inv_q` (zero `sh_sg[0]` WAR race)
 *      + `mem_device | mem_threadgroup` barrier in `gpu_final_rmsnorm`
 *   4. Full `V`-bounds (`gpu_embed_lookup`), `tg_size == 32u` (`splitk_reduce`),
 *      `head_dim <= 256u`, and `tg_size <= 256u` guards across all kernels
 *   5. Hybrid `10r/SG` + `5r/SG` (`M <= 6144`) `1.6000 bpw M5-One16` bit-exact FP16 FMA
 *   6. Native `1.0000 bpw` binary (`b1`) 4r/SG popcount kernel
 *   7. `precise::exp`/`precise::sqrt`/`precise::divide` for exact CPU-vs-GPU parity
 * ============================================================================ */

struct EmbedParams {
    uint D4;
    uint V;
};

struct Tern200LinearParams {
    uint M;
    uint K32;
    float w_scale;
    uint add_residual;
};

struct Bin100LinearParams {
    uint M;
    uint K32;
    float w_scale;
    uint add_residual;
};

struct Tern160M5LinearParams {
    uint M;
    uint K;         /* Padded multiple of 16 */
    float w_scale;
    uint add_residual;
};

struct FusedQkv200Params {
    uint M_q;
    uint M_kv;
    uint K32;
    float w_scale;
};

struct FusedQkv160M5Params {
    uint M_q;
    uint M_kv;
    uint K;
    float w_scale;
};

struct FusedGateUp200Params {
    uint M_ff;
    uint K32;
    float w_scale;
};

struct FusedGateUp160M5Params {
    uint M_ff;
    uint K;
    float w_scale;
};

struct GqaGenParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;  /* Multiple of 4, <= 256 */
    uint seq_len;   /* Active sequence length (1..kv_stride) */
    uint kv_stride; /* Allocated max sequence stride per KV head (>= seq_len) */
    uint num_splits;
    float pos_f;
};

struct LmHeadParams {
    uint V;         /* Chunk rows to compute */
    uint D;         /* Hidden dim */
    uint D_vec;     /* Reserved / D/4 */
    uint v_offset;  /* Global starting vocab row offset */
};

struct ArgmaxParams {
    uint V;
};

struct Lut5Half16 {
    half4 w03;
    half4 w4_pad;
};

/* ============================================================================
 * 0. Bounds-Checked Token Embedding Lookup (`tid < p.V`)
 * ============================================================================ */
kernel void gpu_embed_lookup_f16_to_f32(
    device const half4 *E_table [[buffer(0)]],
    device const uint *tok_id   [[buffer(1)]],
    device float4 *X_out        [[buffer(2)]],
    constant EmbedParams &p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.D4 == 0u || p.V == 0u || gid >= p.D4) return;
    uint tid = tok_id[0];
    if (tid >= p.V) return;
    X_out[gid] = float4(E_table[(size_t)tid * p.D4 + gid]);
}

/* Helper: Neumaier compensated FP32 summation + exact simdgroup pair reduction (~48-bit precision).
 * Bit-level finiteness guard preserves IEEE-754 ±Inf (never corrupts lo to NaN on Inf - Inf). */
static inline void neumaier_add(thread float &hi, thread float &lo, float x) {
    float t = hi + x;
    if ((as_type<uint>(t) & 0x7F800000u) != 0x7F800000u) {
        if (fabs(hi) >= fabs(x)) {
            lo += (hi - t) + x;
        } else {
            lo += (x - t) + hi;
        }
    } else {
        lo = 0.0f;
    }
    hi = t;
}

static inline void simd_sum_dd(thread float &hi, thread float &lo) {
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float o_hi = simd_shuffle_down(hi, off);
        float o_lo = simd_shuffle_down(lo, off);
        neumaier_add(hi, lo, o_hi);
        if ((as_type<uint>(hi) & 0x7F800000u) != 0x7F800000u) {
            lo += o_lo;
        } else {
            lo = 0.0f;
        }
    }
}

static inline void df_mul_add(thread float &hi, thread float &lo, float s, float a, float b) {
    float p1 = hi * s;
    float e1 = fma(hi, s, -p1) + lo * s;
    float p2 = a * b;
    float e2 = fma(a, b, -p2);
    float t = p1 + p2;
    float d = (fabs(p1) >= fabs(p2)) ? ((p1 - t) + p2) : ((p2 - t) + p1);
    hi = t;
    lo = d + e1 + e2;
}

static inline void df_mul_add4(thread float4 &hi, thread float4 &lo, float s, float4 a, float b) {
    float4 vs = float4(s);
    float4 vb = float4(b);
    float4 p1 = hi * vs;
    float4 e1 = fma(hi, vs, -p1) + lo * vs;
    float4 p2 = a * vb;
    float4 e2 = fma(a, vb, -p2);
    float4 t = p1 + p2;
    float4 d_hi = (p1 - t) + p2;
    float4 d_x  = (p2 - t) + p1;
    hi = t;
    lo = select(d_x, d_hi, fabs(p1) >= fabs(p2)) + e1 + e2;
}

static inline float4 df_div4(float4 a_hi, float4 a_lo, float b_hi, float b_lo) {
    float4 q1 = precise::divide(a_hi, float4(b_hi));
    float4 r_hi = fma(-q1, float4(b_hi), a_hi);
    float4 r = r_hi + a_lo - q1 * float4(b_lo);
    float4 q2 = precise::divide(r, float4(b_hi));
    return q1 + q2;
}

static inline float safe_finite_f32(float v) {
    /* Bit-level IEEE-754 exponent check: immune to Metal fast-math elision under libFast! */
    uint bits = as_type<uint>(v);
    return as_type<float>(select(bits, 0u, (bits & 0x7F800000u) == 0x7F800000u));
}

static inline float4 safe_finite_f32_4(float4 v) {
    return float4(safe_finite_f32(v.x), safe_finite_f32(v.y),
                  safe_finite_f32(v.z), safe_finite_f32(v.w));
}

static inline float safe_score_f32(float sc) {
    uint bits = as_type<uint>(sc);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0.0f;
    return clamp(sc, -1e30f, 1e30f);
}

static inline float safe_residual_store_f32(float cur, float delta, uint add_residual) {
    float sd = safe_finite_f32(delta);
    return (add_residual != 0u) ? safe_finite_f32(safe_finite_f32(cur) + sd) : sd;
}

static inline float maxabs_f32_4(float4 v) {
    float4 a = fabs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

static inline float safe_silu_f32(float g) {
    float sg = safe_finite_f32(g);
    return safe_finite_f32(precise::divide(sg, 1.0f + precise::exp(-sg)));
}

static inline float4 safe_silu_f32_4(float4 g) {
    return float4(safe_silu_f32(g.x), safe_silu_f32(g.y),
                  safe_silu_f32(g.z), safe_silu_f32(g.w));
}

/* ============================================================================
 * 1. Standalone Activation Quantizers (for direct `tensor<t2>` & `tensor<b1>` GEMV)
 * ============================================================================ */
kernel void gpu_quant_f32_to_h16(
    device const float *x   [[buffer(0)]],
    device half *X_qh       [[buffer(1)]],
    device float *act_scale [[buffer(2)]],
    constant uint &K        [[buffer(3)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sgid    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (K == 0u || tg_size < 32u || tg_size > 256u || (tg_size & 31u) != 0u) return;
    threadgroup float sh_mx[8];
    threadgroup float sh_inv_q[1];
    uint n_sg = tg_size >> 5;
    uint K_pad16 = (K + 15u) & ~15u;

    float mx = 1e-8f;
    for (uint i = tid; i < K; i += tg_size) {
        float xv = safe_finite_f32(x[i]);
        mx = max(mx, fabs(xv));
    }
    mx = simd_max(mx);
    if (lane == 0u) sh_mx[sgid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_mx = (tid < n_sg) ? sh_mx[tid] : 1e-8f;
    if (sgid == 0u) {
        total_mx = simd_max(total_mx);
        if (lane == 0u) {
            sh_inv_q[0] = precise::divide(127.0f, total_mx);
            act_scale[0] = precise::divide(total_mx, 127.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sh_inv_q[0];

    for (uint i = tid; i < K_pad16; i += tg_size) {
        if (i < K) {
            float xv = safe_finite_f32(x[i]);
            float qf = safe_finite_f32(xv * inv_q);
            X_qh[i] = half(rint(clamp(qf, -127.0f, 127.0f)));
        } else {
            X_qh[i] = 0.0h;
        }
    }
}

kernel void gpu_quant_f32_to_bp(
    device const float *x   [[buffer(0)]],
    device uint4 *X_bp4     [[buffer(1)]],
    device float *act_scale [[buffer(2)]],
    constant uint &K        [[buffer(3)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sgid    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (K == 0u || tg_size < 32u || tg_size > 256u || (tg_size & 31u) != 0u) return;
    threadgroup float sh_mx[8];
    threadgroup float sh_inv_q[1];
    uint n_sg = tg_size >> 5;

    float mx = 1e-8f;
    for (uint i = tid; i < K; i += tg_size) {
        float xv = safe_finite_f32(x[i]);
        mx = max(mx, fabs(xv));
    }
    mx = simd_max(mx);
    if (lane == 0u) sh_mx[sgid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_mx = (tid < n_sg) ? sh_mx[tid] : 1e-8f;
    if (sgid == 0u) {
        total_mx = simd_max(total_mx);
        if (lane == 0u) {
            sh_inv_q[0] = precise::divide(127.0f, total_mx);
            act_scale[0] = precise::divide(total_mx, 127.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sh_inv_q[0];

    uint K32 = (K + 31u) >> 5;
    for (uint k32 = sgid; k32 < K32; k32 += n_sg) {
        uint idx = (k32 << 5) + lane;
        uint u = 0u;
        if (idx < K) {
            float xv = safe_finite_f32(x[idx]);
            float qf = safe_finite_f32(xv * inv_q);
            u = uint(uchar(char(int(rint(clamp(qf, -127.0f, 127.0f))))));
        }
        uint bp0 = uint(simd_vote::vote_t(simd_ballot((u & 0x01u) != 0u)));
        uint bp1 = uint(simd_vote::vote_t(simd_ballot((u & 0x02u) != 0u)));
        uint bp2 = uint(simd_vote::vote_t(simd_ballot((u & 0x04u) != 0u)));
        uint bp3 = uint(simd_vote::vote_t(simd_ballot((u & 0x08u) != 0u)));
        uint bp4 = uint(simd_vote::vote_t(simd_ballot((u & 0x10u) != 0u)));
        uint bp5 = uint(simd_vote::vote_t(simd_ballot((u & 0x20u) != 0u)));
        uint bp6 = uint(simd_vote::vote_t(simd_ballot((u & 0x40u) != 0u)));
        uint bp7 = uint(simd_vote::vote_t(simd_ballot((u & 0x80u) != 0u)));
        if (lane == 0u) {
            X_bp4[k32 * 2u + 0u] = uint4(bp0, bp1, bp2, bp3);
            X_bp4[k32 * 2u + 1u] = uint4(bp4, bp5, bp6, bp7);
        }
    }
}

/* ============================================================================
 * 2. Race-Free RMSNorm / SwiGLU Quantizers (disjoint sh_sg / sh_mx / sh_inv_rms / sh_inv_q)
 *    with Neumaier compensated ss summation (~48-bit precision) matching CPU FP64 ground truth!
 * ============================================================================ */
kernel void gpu_rmsnorm_quant_bp(
    device const float *x     [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device uint4 *X_bp4       [[buffer(2)]],
    device float *act_scale   [[buffer(3)]],
    constant uint &D          [[buffer(4)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sgid    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (D == 0u || tg_size < 32u || tg_size > 256u || (tg_size & 31u) != 0u) return;
    threadgroup float sh_sg_hi[8];
    threadgroup float sh_sg_lo[8];
    threadgroup float sh_mx[8];
    threadgroup float sh_inv_rms[1];
    threadgroup float sh_inv_q[1];
    threadgroup float sh_xsc[1];
    uint n_sg = tg_size >> 5;
    uint D4 = D >> 2;
    uint tail_start = D4 << 2;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *g4 = (device const float4 *)gamma;

    float ss_hi = 0.0f, ss_lo = 0.0f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = safe_finite_f32_4(x4[i]);
        neumaier_add(ss_hi, ss_lo, v.x * v.x);
        neumaier_add(ss_hi, ss_lo, v.y * v.y);
        neumaier_add(ss_hi, ss_lo, v.z * v.z);
        neumaier_add(ss_hi, ss_lo, v.w * v.w);
    }
    for (uint i = tail_start + tid; i < D; i += tg_size) {
        float v = safe_finite_f32(x[i]);
        neumaier_add(ss_hi, ss_lo, v * v);
    }
    simd_sum_dd(ss_hi, ss_lo);
    if (lane == 0u) { sh_sg_hi[sgid] = ss_hi; sh_sg_lo[sgid] = ss_lo; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
        float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
        simd_sum_dd(th, tl);
        if (lane == 0u) {
            float total_ss = th + tl;
            if (isfinite(total_ss) && total_ss <= 1e30f) {
                sh_xsc[0] = 1.0f;
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(total_ss, float(D)) + 1e-5f)));
            } else {
                sh_xsc[0] = 0.0f; /* Cold trigger: safe max-abs rescaling */
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x_sc = sh_xsc[0];
    if (x_sc == 0.0f) {
        float x_mx = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) x_mx = max(x_mx, maxabs_f32_4(safe_finite_f32_4(x4[i])));
        for (uint i = tail_start + tid; i < D; i += tg_size) x_mx = max(x_mx, fabs(safe_finite_f32(x[i])));
        x_mx = simd_max(x_mx);
        if (lane == 0u) sh_mx[sgid] = x_mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_xmx = (tid < n_sg) ? sh_mx[tid] : 0.0f;
        if (sgid == 0u) {
            tot_xmx = simd_max(tot_xmx);
            if (lane == 0u) sh_xsc[0] = max(tot_xmx, 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x_sc = sh_xsc[0];
        float uh = 0.0f, ul = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) {
            float4 u = precise::divide(safe_finite_f32_4(x4[i]), float4(x_sc));
            neumaier_add(uh, ul, u.x * u.x); neumaier_add(uh, ul, u.y * u.y);
            neumaier_add(uh, ul, u.z * u.z); neumaier_add(uh, ul, u.w * u.w);
        }
        for (uint i = tail_start + tid; i < D; i += tg_size) {
            float u = precise::divide(safe_finite_f32(x[i]), x_sc);
            neumaier_add(uh, ul, u * u);
        }
        simd_sum_dd(uh, ul);
        if (lane == 0u) { sh_sg_hi[sgid] = uh; sh_sg_lo[sgid] = ul; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
            float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
            simd_sum_dd(th, tl);
            if (lane == 0u) {
                float tot_u = safe_finite_f32(th + tl);
                float eps_s = precise::divide(precise::divide(1e-5f, x_sc), x_sc);
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(tot_u, float(D)) + eps_s)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = sh_inv_rms[0];

    float mx = 1e-8f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 xv = safe_finite_f32_4(x4[i]);
        if (x_sc != 1.0f) xv = precise::divide(xv, float4(x_sc));
        float4 y = fabs(safe_finite_f32_4(xv * inv_rms * safe_finite_f32_4(g4[i])));
        mx = max(mx, maxabs_f32_4(y));
    }
    for (uint i = tail_start + tid; i < D; i += tg_size) {
        float xv = safe_finite_f32(x[i]);
        if (x_sc != 1.0f) xv = precise::divide(xv, x_sc);
        mx = max(mx, fabs(safe_finite_f32(xv * inv_rms * safe_finite_f32(gamma[i]))));
    }
    mx = simd_max(mx);
    if (lane == 0u) sh_mx[sgid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_mx = (tid < n_sg) ? sh_mx[tid] : 1e-8f;
    if (sgid == 0u) {
        total_mx = simd_max(total_mx);
        if (lane == 0u) {
            sh_inv_q[0] = safe_finite_f32(precise::divide(127.0f, total_mx));
            act_scale[0] = precise::divide(total_mx, 127.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sh_inv_q[0];

    uint K32 = (D + 31u) >> 5;
    for (uint k32 = sgid; k32 < K32; k32 += n_sg) {
        uint idx = (k32 << 5) + lane;
        uint u = 0u;
        if (idx < D) {
            float xv = safe_finite_f32(x[idx]);
            if (x_sc != 1.0f) xv = precise::divide(xv, x_sc);
            float y = safe_finite_f32(xv * inv_rms * safe_finite_f32(gamma[idx]) * inv_q);
            u = uint(uchar(char(int(rint(clamp(y, -127.0f, 127.0f))))));
        }
        uint bp0 = uint(simd_vote::vote_t(simd_ballot((u & 0x01u) != 0u)));
        uint bp1 = uint(simd_vote::vote_t(simd_ballot((u & 0x02u) != 0u)));
        uint bp2 = uint(simd_vote::vote_t(simd_ballot((u & 0x04u) != 0u)));
        uint bp3 = uint(simd_vote::vote_t(simd_ballot((u & 0x08u) != 0u)));
        uint bp4 = uint(simd_vote::vote_t(simd_ballot((u & 0x10u) != 0u)));
        uint bp5 = uint(simd_vote::vote_t(simd_ballot((u & 0x20u) != 0u)));
        uint bp6 = uint(simd_vote::vote_t(simd_ballot((u & 0x40u) != 0u)));
        uint bp7 = uint(simd_vote::vote_t(simd_ballot((u & 0x80u) != 0u)));
        if (lane == 0u) {
            X_bp4[k32 * 2u + 0u] = uint4(bp0, bp1, bp2, bp3);
            X_bp4[k32 * 2u + 1u] = uint4(bp4, bp5, bp6, bp7);
        }
    }
}

kernel void gpu_swiglu_subln_quant_bp(
    device const float *gate  [[buffer(0)]],
    device const float *up    [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device uint4 *X_bp4       [[buffer(3)]],
    device float *act_scale   [[buffer(4)]],
    constant uint &Dff        [[buffer(5)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sgid    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (Dff == 0u || tg_size < 32u || tg_size > 256u || (tg_size & 31u) != 0u) return;
    threadgroup float sh_sg_hi[8];
    threadgroup float sh_sg_lo[8];
    threadgroup float sh_mx[8];
    threadgroup float sh_inv_rms[1];
    threadgroup float sh_inv_q[1];
    threadgroup float sh_xsc[1];
    uint n_sg = tg_size >> 5;
    uint D4 = Dff >> 2;
    uint tail_start = D4 << 2;
    device const float4 *gt4 = (device const float4 *)gate;
    device const float4 *up4 = (device const float4 *)up;
    device const float4 *gm4 = (device const float4 *)gamma;

    float ss_hi = 0.0f, ss_lo = 0.0f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = safe_finite_f32_4(safe_silu_f32_4(gt4[i]) * safe_finite_f32_4(up4[i]));
        neumaier_add(ss_hi, ss_lo, v.x * v.x);
        neumaier_add(ss_hi, ss_lo, v.y * v.y);
        neumaier_add(ss_hi, ss_lo, v.z * v.z);
        neumaier_add(ss_hi, ss_lo, v.w * v.w);
    }
    for (uint i = tail_start + tid; i < Dff; i += tg_size) {
        float v = safe_finite_f32(safe_silu_f32(gate[i]) * safe_finite_f32(up[i]));
        neumaier_add(ss_hi, ss_lo, v * v);
    }
    simd_sum_dd(ss_hi, ss_lo);
    if (lane == 0u) { sh_sg_hi[sgid] = ss_hi; sh_sg_lo[sgid] = ss_lo; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
        float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
        simd_sum_dd(th, tl);
        if (lane == 0u) {
            float total_ss = th + tl;
            if (isfinite(total_ss) && total_ss <= 1e30f) {
                sh_xsc[0] = 1.0f;
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(total_ss, float(Dff)) + 1e-5f)));
            } else {
                sh_xsc[0] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x_sc = sh_xsc[0];
    if (x_sc == 0.0f) {
        float x_mx = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) {
            float4 v = safe_finite_f32_4(safe_silu_f32_4(gt4[i]) * safe_finite_f32_4(up4[i]));
            x_mx = max(x_mx, maxabs_f32_4(v));
        }
        for (uint i = tail_start + tid; i < Dff; i += tg_size) {
            float v = safe_finite_f32(safe_silu_f32(gate[i]) * safe_finite_f32(up[i]));
            x_mx = max(x_mx, fabs(v));
        }
        x_mx = simd_max(x_mx);
        if (lane == 0u) sh_mx[sgid] = x_mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_xmx = (tid < n_sg) ? sh_mx[tid] : 0.0f;
        if (sgid == 0u) { tot_xmx = simd_max(tot_xmx); if (lane == 0u) sh_xsc[0] = max(tot_xmx, 1.0f); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x_sc = sh_xsc[0];
        float uh = 0.0f, ul = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) {
            float4 v = safe_finite_f32_4(safe_silu_f32_4(gt4[i]) * safe_finite_f32_4(up4[i]));
            float4 u = precise::divide(v, float4(x_sc));
            neumaier_add(uh, ul, u.x * u.x); neumaier_add(uh, ul, u.y * u.y);
            neumaier_add(uh, ul, u.z * u.z); neumaier_add(uh, ul, u.w * u.w);
        }
        for (uint i = tail_start + tid; i < Dff; i += tg_size) {
            float v = safe_finite_f32(safe_silu_f32(gate[i]) * safe_finite_f32(up[i]));
            float u = precise::divide(v, x_sc);
            neumaier_add(uh, ul, u * u);
        }
        simd_sum_dd(uh, ul);
        if (lane == 0u) { sh_sg_hi[sgid] = uh; sh_sg_lo[sgid] = ul; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
            float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
            simd_sum_dd(th, tl);
            if (lane == 0u) {
                float tot_u = safe_finite_f32(th + tl);
                float eps_s = precise::divide(precise::divide(1e-5f, x_sc), x_sc);
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(tot_u, float(Dff)) + eps_s)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = sh_inv_rms[0];

    float mx = 1e-8f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = safe_finite_f32_4(safe_silu_f32_4(gt4[i]) * safe_finite_f32_4(up4[i]));
        if (x_sc != 1.0f) v = precise::divide(v, float4(x_sc));
        float4 y = fabs(safe_finite_f32_4(v * inv_rms * safe_finite_f32_4(gm4[i])));
        mx = max(mx, maxabs_f32_4(y));
    }
    for (uint i = tail_start + tid; i < Dff; i += tg_size) {
        float v = safe_finite_f32(safe_silu_f32(gate[i]) * safe_finite_f32(up[i]));
        if (x_sc != 1.0f) v = precise::divide(v, x_sc);
        mx = max(mx, fabs(safe_finite_f32(v * inv_rms * safe_finite_f32(gamma[i]))));
    }
    mx = simd_max(mx);
    if (lane == 0u) sh_mx[sgid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_mx = (tid < n_sg) ? sh_mx[tid] : 1e-8f;
    if (sgid == 0u) {
        total_mx = simd_max(total_mx);
        if (lane == 0u) {
            sh_inv_q[0] = safe_finite_f32(precise::divide(127.0f, total_mx));
            act_scale[0] = precise::divide(total_mx, 127.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sh_inv_q[0];

    uint K32 = (Dff + 31u) >> 5;
    for (uint k32 = sgid; k32 < K32; k32 += n_sg) {
        uint idx = (k32 << 5) + lane;
        uint u = 0u;
        if (idx < Dff) {
            float v = safe_finite_f32(safe_silu_f32(gate[idx]) * safe_finite_f32(up[idx]));
            if (x_sc != 1.0f) v = precise::divide(v, x_sc);
            float y = safe_finite_f32(v * inv_rms * safe_finite_f32(gamma[idx]) * inv_q);
            u = uint(uchar(char(int(rint(clamp(y, -127.0f, 127.0f))))));
        }
        uint bp0 = uint(simd_vote::vote_t(simd_ballot((u & 0x01u) != 0u)));
        uint bp1 = uint(simd_vote::vote_t(simd_ballot((u & 0x02u) != 0u)));
        uint bp2 = uint(simd_vote::vote_t(simd_ballot((u & 0x04u) != 0u)));
        uint bp3 = uint(simd_vote::vote_t(simd_ballot((u & 0x08u) != 0u)));
        uint bp4 = uint(simd_vote::vote_t(simd_ballot((u & 0x10u) != 0u)));
        uint bp5 = uint(simd_vote::vote_t(simd_ballot((u & 0x20u) != 0u)));
        uint bp6 = uint(simd_vote::vote_t(simd_ballot((u & 0x40u) != 0u)));
        uint bp7 = uint(simd_vote::vote_t(simd_ballot((u & 0x80u) != 0u)));
        if (lane == 0u) {
            X_bp4[k32 * 2u + 0u] = uint4(bp0, bp1, bp2, bp3);
            X_bp4[k32 * 2u + 1u] = uint4(bp4, bp5, bp6, bp7);
        }
    }
}

kernel void gpu_rmsnorm_quant_h16(
    device const float *x     [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device half4 *X_qh4       [[buffer(2)]],
    device float *act_scale   [[buffer(3)]],
    constant uint &D          [[buffer(4)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sgid    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (D == 0u || (D & 3u) != 0u || tg_size < 32u || tg_size > 256u || (tg_size & 31u) != 0u) return;
    threadgroup float sh_sg_hi[8];
    threadgroup float sh_sg_lo[8];
    threadgroup float sh_mx[8];
    threadgroup float sh_inv_rms[1];
    threadgroup float sh_inv_q[1];
    threadgroup float sh_xsc[1];
    uint n_sg = tg_size >> 5;
    uint D4 = D >> 2;
    uint D4_pad16 = ((D + 15u) & ~15u) >> 2;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *g4 = (device const float4 *)gamma;

    float ss_hi = 0.0f, ss_lo = 0.0f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = safe_finite_f32_4(x4[i]);
        neumaier_add(ss_hi, ss_lo, v.x * v.x);
        neumaier_add(ss_hi, ss_lo, v.y * v.y);
        neumaier_add(ss_hi, ss_lo, v.z * v.z);
        neumaier_add(ss_hi, ss_lo, v.w * v.w);
    }
    simd_sum_dd(ss_hi, ss_lo);
    if (lane == 0u) { sh_sg_hi[sgid] = ss_hi; sh_sg_lo[sgid] = ss_lo; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
        float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
        simd_sum_dd(th, tl);
        if (lane == 0u) {
            float total_ss = th + tl;
            if (isfinite(total_ss) && total_ss <= 1e30f) {
                sh_xsc[0] = 1.0f;
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(total_ss, float(D)) + 1e-5f)));
            } else {
                sh_xsc[0] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x_sc = sh_xsc[0];
    if (x_sc == 0.0f) {
        float x_mx = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) x_mx = max(x_mx, maxabs_f32_4(safe_finite_f32_4(x4[i])));
        x_mx = simd_max(x_mx);
        if (lane == 0u) sh_mx[sgid] = x_mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_xmx = (tid < n_sg) ? sh_mx[tid] : 0.0f;
        if (sgid == 0u) { tot_xmx = simd_max(tot_xmx); if (lane == 0u) sh_xsc[0] = max(tot_xmx, 1.0f); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x_sc = sh_xsc[0];
        float uh = 0.0f, ul = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) {
            float4 u = precise::divide(safe_finite_f32_4(x4[i]), float4(x_sc));
            neumaier_add(uh, ul, u.x * u.x); neumaier_add(uh, ul, u.y * u.y);
            neumaier_add(uh, ul, u.z * u.z); neumaier_add(uh, ul, u.w * u.w);
        }
        simd_sum_dd(uh, ul);
        if (lane == 0u) { sh_sg_hi[sgid] = uh; sh_sg_lo[sgid] = ul; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
            float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
            simd_sum_dd(th, tl);
            if (lane == 0u) {
                float tot_u = safe_finite_f32(th + tl);
                float eps_s = precise::divide(precise::divide(1e-5f, x_sc), x_sc);
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(tot_u, float(D)) + eps_s)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = sh_inv_rms[0];

    float mx = 1e-8f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 xv = safe_finite_f32_4(x4[i]);
        if (x_sc != 1.0f) xv = precise::divide(xv, float4(x_sc));
        float4 y = fabs(safe_finite_f32_4(xv * inv_rms * safe_finite_f32_4(g4[i])));
        mx = max(mx, maxabs_f32_4(y));
    }
    mx = simd_max(mx);
    if (lane == 0u) sh_mx[sgid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_mx = (tid < n_sg) ? sh_mx[tid] : 1e-8f;
    if (sgid == 0u) {
        total_mx = simd_max(total_mx);
        if (lane == 0u) {
            sh_inv_q[0] = safe_finite_f32(precise::divide(127.0f, total_mx));
            act_scale[0] = precise::divide(total_mx, 127.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sh_inv_q[0];

    for (uint i = tid; i < D4_pad16; i += tg_size) {
        if (i < D4) {
            float4 xv = safe_finite_f32_4(x4[i]);
            if (x_sc != 1.0f) xv = precise::divide(xv, float4(x_sc));
            float4 y = safe_finite_f32_4(xv * inv_rms * safe_finite_f32_4(g4[i]) * inv_q);
            X_qh4[i] = half4(rint(clamp(y, -127.0f, 127.0f)));
        } else {
            X_qh4[i] = half4(0.0h);
        }
    }
}

kernel void gpu_swiglu_subln_quant_h16(
    device const float *gate  [[buffer(0)]],
    device const float *up    [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device half4 *X_qh4       [[buffer(3)]],
    device float *act_scale   [[buffer(4)]],
    constant uint &Dff        [[buffer(5)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sgid    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (Dff == 0u || (Dff & 3u) != 0u || tg_size < 32u || tg_size > 256u || (tg_size & 31u) != 0u) return;
    threadgroup float sh_sg_hi[8];
    threadgroup float sh_sg_lo[8];
    threadgroup float sh_mx[8];
    threadgroup float sh_inv_rms[1];
    threadgroup float sh_inv_q[1];
    threadgroup float sh_xsc[1];
    uint n_sg = tg_size >> 5;
    uint D4 = Dff >> 2;
    uint D4_pad16 = ((Dff + 15u) & ~15u) >> 2;
    device const float4 *gt4 = (device const float4 *)gate;
    device const float4 *up4 = (device const float4 *)up;
    device const float4 *gm4 = (device const float4 *)gamma;

    float ss_hi = 0.0f, ss_lo = 0.0f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = safe_finite_f32_4(safe_silu_f32_4(gt4[i]) * safe_finite_f32_4(up4[i]));
        neumaier_add(ss_hi, ss_lo, v.x * v.x);
        neumaier_add(ss_hi, ss_lo, v.y * v.y);
        neumaier_add(ss_hi, ss_lo, v.z * v.z);
        neumaier_add(ss_hi, ss_lo, v.w * v.w);
    }
    simd_sum_dd(ss_hi, ss_lo);
    if (lane == 0u) { sh_sg_hi[sgid] = ss_hi; sh_sg_lo[sgid] = ss_lo; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
        float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
        simd_sum_dd(th, tl);
        if (lane == 0u) {
            float total_ss = th + tl;
            if (isfinite(total_ss) && total_ss <= 1e30f) {
                sh_xsc[0] = 1.0f;
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(total_ss, float(Dff)) + 1e-5f)));
            } else {
                sh_xsc[0] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x_sc = sh_xsc[0];
    if (x_sc == 0.0f) {
        float x_mx = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) {
            float4 v = safe_finite_f32_4(safe_silu_f32_4(gt4[i]) * safe_finite_f32_4(up4[i]));
            x_mx = max(x_mx, maxabs_f32_4(v));
        }
        x_mx = simd_max(x_mx);
        if (lane == 0u) sh_mx[sgid] = x_mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_xmx = (tid < n_sg) ? sh_mx[tid] : 0.0f;
        if (sgid == 0u) { tot_xmx = simd_max(tot_xmx); if (lane == 0u) sh_xsc[0] = max(tot_xmx, 1.0f); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x_sc = sh_xsc[0];
        float uh = 0.0f, ul = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) {
            float4 v = safe_finite_f32_4(safe_silu_f32_4(gt4[i]) * safe_finite_f32_4(up4[i]));
            float4 u = precise::divide(v, float4(x_sc));
            neumaier_add(uh, ul, u.x * u.x); neumaier_add(uh, ul, u.y * u.y);
            neumaier_add(uh, ul, u.z * u.z); neumaier_add(uh, ul, u.w * u.w);
        }
        simd_sum_dd(uh, ul);
        if (lane == 0u) { sh_sg_hi[sgid] = uh; sh_sg_lo[sgid] = ul; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
            float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
            simd_sum_dd(th, tl);
            if (lane == 0u) {
                float tot_u = safe_finite_f32(th + tl);
                float eps_s = precise::divide(precise::divide(1e-5f, x_sc), x_sc);
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(tot_u, float(Dff)) + eps_s)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = sh_inv_rms[0];

    float mx = 1e-8f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = safe_finite_f32_4(safe_silu_f32_4(gt4[i]) * safe_finite_f32_4(up4[i]));
        if (x_sc != 1.0f) v = precise::divide(v, float4(x_sc));
        float4 y = fabs(safe_finite_f32_4(v * inv_rms * safe_finite_f32_4(gm4[i])));
        mx = max(mx, maxabs_f32_4(y));
    }
    mx = simd_max(mx);
    if (lane == 0u) sh_mx[sgid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_mx = (tid < n_sg) ? sh_mx[tid] : 1e-8f;
    if (sgid == 0u) {
        total_mx = simd_max(total_mx);
        if (lane == 0u) {
            sh_inv_q[0] = safe_finite_f32(precise::divide(127.0f, total_mx));
            act_scale[0] = precise::divide(total_mx, 127.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = sh_inv_q[0];

    for (uint i = tid; i < D4_pad16; i += tg_size) {
        if (i < D4) {
            float4 v = safe_finite_f32_4(safe_silu_f32_4(gt4[i]) * safe_finite_f32_4(up4[i]));
            if (x_sc != 1.0f) v = precise::divide(v, float4(x_sc));
            float4 y = safe_finite_f32_4(v * inv_rms * safe_finite_f32_4(gm4[i]) * inv_q);
            X_qh4[i] = half4(rint(clamp(y, -127.0f, 127.0f)));
        } else {
            X_qh4[i] = half4(0.0h);
        }
    }
}

/* Final RMSNorm with `mem_device | mem_threadgroup` fence emitting X_f16, X_f32, X_bp4, X_qh */
kernel void gpu_final_rmsnorm(
    device const float *x     [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device half *X_f16        [[buffer(2)]],
    device float *X_f32       [[buffer(3)]],
    device uint4 *X_bp4       [[buffer(4)]],
    device half *X_qh         [[buffer(5)]],
    device float *act_scale   [[buffer(6)]],
    constant uint &D          [[buffer(7)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sgid    [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (D == 0u || tg_size < 32u || tg_size > 256u || (tg_size & 31u) != 0u) return;
    threadgroup float sh_sg_hi[8];
    threadgroup float sh_sg_lo[8];
    threadgroup float sh_mx[8];
    threadgroup float sh_inv_rms[1];
    threadgroup float sh_inv_q[1];
    threadgroup float sh_xsc[1];
    uint n_sg = tg_size >> 5;
    uint D4 = D >> 2;
    uint tail_start = D4 << 2;
    uint D_pad16 = (D + 15u) & ~15u;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *g4 = (device const float4 *)gamma;

    float ss_hi = 0.0f, ss_lo = 0.0f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = safe_finite_f32_4(x4[i]);
        neumaier_add(ss_hi, ss_lo, v.x * v.x);
        neumaier_add(ss_hi, ss_lo, v.y * v.y);
        neumaier_add(ss_hi, ss_lo, v.z * v.z);
        neumaier_add(ss_hi, ss_lo, v.w * v.w);
    }
    for (uint i = tail_start + tid; i < D; i += tg_size) {
        float v = safe_finite_f32(x[i]);
        neumaier_add(ss_hi, ss_lo, v * v);
    }
    simd_sum_dd(ss_hi, ss_lo);
    if (lane == 0u) { sh_sg_hi[sgid] = ss_hi; sh_sg_lo[sgid] = ss_lo; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
        float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
        simd_sum_dd(th, tl);
        if (lane == 0u) {
            float total_ss = th + tl;
            if (isfinite(total_ss) && total_ss <= 1e30f) {
                sh_xsc[0] = 1.0f;
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(total_ss, float(D)) + 1e-5f)));
            } else {
                sh_xsc[0] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x_sc = sh_xsc[0];
    if (x_sc == 0.0f) {
        float x_mx = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) x_mx = max(x_mx, maxabs_f32_4(safe_finite_f32_4(x4[i])));
        for (uint i = tail_start + tid; i < D; i += tg_size) x_mx = max(x_mx, fabs(safe_finite_f32(x[i])));
        x_mx = simd_max(x_mx);
        if (lane == 0u) sh_mx[sgid] = x_mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_xmx = (tid < n_sg) ? sh_mx[tid] : 0.0f;
        if (sgid == 0u) { tot_xmx = simd_max(tot_xmx); if (lane == 0u) sh_xsc[0] = max(tot_xmx, 1.0f); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x_sc = sh_xsc[0];
        float uh = 0.0f, ul = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) {
            float4 u = precise::divide(safe_finite_f32_4(x4[i]), float4(x_sc));
            neumaier_add(uh, ul, u.x * u.x); neumaier_add(uh, ul, u.y * u.y);
            neumaier_add(uh, ul, u.z * u.z); neumaier_add(uh, ul, u.w * u.w);
        }
        for (uint i = tail_start + tid; i < D; i += tg_size) {
            float u = precise::divide(safe_finite_f32(x[i]), x_sc);
            neumaier_add(uh, ul, u * u);
        }
        simd_sum_dd(uh, ul);
        if (lane == 0u) { sh_sg_hi[sgid] = uh; sh_sg_lo[sgid] = ul; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float th = (tid < n_sg) ? sh_sg_hi[tid] : 0.0f;
            float tl = (tid < n_sg) ? sh_sg_lo[tid] : 0.0f;
            simd_sum_dd(th, tl);
            if (lane == 0u) {
                float tot_u = safe_finite_f32(th + tl);
                float eps_s = precise::divide(precise::divide(1e-5f, x_sc), x_sc);
                sh_inv_rms[0] = safe_finite_f32(precise::divide(1.0f, precise::sqrt(precise::divide(tot_u, float(D)) + eps_s)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = sh_inv_rms[0];

    float mx = 1e-8f;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 xv = safe_finite_f32_4(x4[i]);
        if (x_sc != 1.0f) xv = precise::divide(xv, float4(x_sc));
        float4 y = safe_finite_f32_4(xv * inv_rms * safe_finite_f32_4(g4[i]));
        ((device float4 *)X_f32)[i] = y;
        ((device half4 *)X_f16)[i] = half4(clamp(y, -65504.0f, 65504.0f));
        mx = max(mx, maxabs_f32_4(y));
    }
    for (uint i = tail_start + tid; i < D; i += tg_size) {
        float xv = safe_finite_f32(x[i]);
        if (x_sc != 1.0f) xv = precise::divide(xv, x_sc);
        float y = safe_finite_f32(xv * inv_rms * safe_finite_f32(gamma[i]));
        X_f32[i] = y;
        X_f16[i] = half(clamp(y, -65504.0f, 65504.0f));
        mx = max(mx, fabs(y));
    }
    mx = simd_max(mx);
    if (lane == 0u) sh_mx[sgid] = mx;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float total_mx = (tid < n_sg) ? sh_mx[tid] : 1e-8f;
    if (sgid == 0u) {
        total_mx = simd_max(total_mx);
        if (lane == 0u) {
            sh_inv_q[0] = safe_finite_f32(precise::divide(127.0f, total_mx));
            act_scale[0] = precise::divide(total_mx, 127.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float inv_q = sh_inv_q[0];

    uint K32 = (D + 31u) >> 5;
    for (uint k32 = sgid; k32 < K32; k32 += n_sg) {
        uint idx = (k32 << 5) + lane;
        uint u = 0u;
        if (idx < D) {
            float y = safe_finite_f32(X_f32[idx] * inv_q);
            float qf = rint(clamp(y, -127.0f, 127.0f));
            u = uint(uchar(char(int(qf))));
            X_qh[idx] = half(qf);
        } else if (idx < D_pad16) {
            X_qh[idx] = 0.0h;
        }
        uint bp0 = uint(simd_vote::vote_t(simd_ballot((u & 0x01u) != 0u)));
        uint bp1 = uint(simd_vote::vote_t(simd_ballot((u & 0x02u) != 0u)));
        uint bp2 = uint(simd_vote::vote_t(simd_ballot((u & 0x04u) != 0u)));
        uint bp3 = uint(simd_vote::vote_t(simd_ballot((u & 0x08u) != 0u)));
        uint bp4 = uint(simd_vote::vote_t(simd_ballot((u & 0x10u) != 0u)));
        uint bp5 = uint(simd_vote::vote_t(simd_ballot((u & 0x20u) != 0u)));
        uint bp6 = uint(simd_vote::vote_t(simd_ballot((u & 0x40u) != 0u)));
        uint bp7 = uint(simd_vote::vote_t(simd_ballot((u & 0x80u) != 0u)));
        if (lane == 0u) {
            X_bp4[k32 * 2u + 0u] = uint4(bp0, bp1, bp2, bp3);
            X_bp4[k32 * 2u + 1u] = uint4(bp4, bp5, bp6, bp7);
        }
    }
}

/* ============================================================================
 * 3. `1.6000 bpw` M-Axis `M5-One16` Bit-Exact FP16-Accumulated Kernels
 *    (BOTH 10-rows/SG for wide M > 6144 AND 5-rows/SG for M <= 6144!)
 * ============================================================================ */
static inline void m5_one16_accum_u32(
    uint w, half4 x, device const Lut5Half16 *lut,
    thread half4 &h03, thread half &h4
) {
    Lut5Half16 e0 = lut[ w        & 255u];
    Lut5Half16 e1 = lut[(w >>  8) & 255u];
    Lut5Half16 e2 = lut[(w >> 16) & 255u];
    Lut5Half16 e3 = lut[(w >> 24) & 255u];
    h03 = fma(e0.w03, half4(x.x), h03); h4 = fma(e0.w4_pad.x, x.x, h4);
    h03 = fma(e1.w03, half4(x.y), h03); h4 = fma(e1.w4_pad.x, x.y, h4);
    h03 = fma(e2.w03, half4(x.z), h03); h4 = fma(e2.w4_pad.x, x.z, h4);
    h03 = fma(e3.w03, half4(x.w), h03); h4 = fma(e3.w4_pad.x, x.w, h4);
}

static inline void tern160_m5_one16_5rows(
    device const uint4 *W_m5,
    device const half4 *X_qh4,
    device const Lut5Half16 *lut,
    uint g0, uint M, uint K,
    float scale, uint add_residual,
    device float *Y,
    uint lane
) {
    uint n_grps = (M + 4u) / 5u;
    if (g0 >= n_grps || K == 0u || (K & 15u) != 0u) return;
    uint K16 = K >> 4;
    device const uint4 *w0 = W_m5 + (size_t)g0 * K16;

    float4 a0 = float4(0.0f);
    float  b0 = 0.0f;
    for (uint k16 = lane; k16 < K16; k16 += 32u) {
        uint k4 = k16 << 2;
        half4 x0 = X_qh4[k4 + 0u], x1 = X_qh4[k4 + 1u], x2 = X_qh4[k4 + 2u], x3 = X_qh4[k4 + 3u];
        uint4 v0 = w0[k16];
        half4 h03 = half4(0.0h); half h4 = 0.0h;
        m5_one16_accum_u32(v0.x, x0, lut, h03, h4);
        m5_one16_accum_u32(v0.y, x1, lut, h03, h4);
        m5_one16_accum_u32(v0.z, x2, lut, h03, h4);
        m5_one16_accum_u32(v0.w, x3, lut, h03, h4);
        a0 += float4(h03); b0 += float(h4);
    }
    a0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));
    b0 = simd_sum(b0);
    if (lane == 0u) {
        uint m0 = g0 * 5u;
        float r0 = a0.x * scale, r1 = a0.y * scale, r2 = a0.z * scale, r3 = a0.w * scale, r4 = b0 * scale;
        if (m0 + 0u < M) Y[m0 + 0u] = safe_residual_store_f32(Y[m0 + 0u], r0, add_residual);
        if (m0 + 1u < M) Y[m0 + 1u] = safe_residual_store_f32(Y[m0 + 1u], r1, add_residual);
        if (m0 + 2u < M) Y[m0 + 2u] = safe_residual_store_f32(Y[m0 + 2u], r2, add_residual);
        if (m0 + 3u < M) Y[m0 + 3u] = safe_residual_store_f32(Y[m0 + 3u], r3, add_residual);
        if (m0 + 4u < M) Y[m0 + 4u] = safe_residual_store_f32(Y[m0 + 4u], r4, add_residual);
    }
}

static inline void tern160_m5_one16_10rows(
    device const uint4 *W_m5,
    device const half4 *X_qh4,
    device const Lut5Half16 *lut,
    uint g0, uint M, uint K,
    float scale, uint add_residual,
    device float *Y,
    uint lane
) {
    uint n_grps = (M + 4u) / 5u;
    if (g0 >= n_grps || K == 0u || (K & 15u) != 0u) return;
    bool has_g1 = (g0 + 1u) < n_grps;
    uint K16 = K >> 4;
    device const uint4 *w0 = W_m5 + (size_t)g0 * K16;
    device const uint4 *w1 = has_g1 ? (w0 + K16) : w0;

    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    float  b0 = 0.0f,         b1 = 0.0f;
    for (uint k16 = lane; k16 < K16; k16 += 32u) {
        uint k4 = k16 << 2;
        half4 x0 = X_qh4[k4 + 0u], x1 = X_qh4[k4 + 1u], x2 = X_qh4[k4 + 2u], x3 = X_qh4[k4 + 3u];
        uint4 v0 = w0[k16];
        half4 h03 = half4(0.0h); half h4 = 0.0h;
        m5_one16_accum_u32(v0.x, x0, lut, h03, h4);
        m5_one16_accum_u32(v0.y, x1, lut, h03, h4);
        m5_one16_accum_u32(v0.z, x2, lut, h03, h4);
        m5_one16_accum_u32(v0.w, x3, lut, h03, h4);
        a0 += float4(h03); b0 += float(h4);

        if (has_g1) {
            uint4 v1 = w1[k16];
            half4 g03 = half4(0.0h); half g4 = 0.0h;
            m5_one16_accum_u32(v1.x, x0, lut, g03, g4);
            m5_one16_accum_u32(v1.y, x1, lut, g03, g4);
            m5_one16_accum_u32(v1.z, x2, lut, g03, g4);
            m5_one16_accum_u32(v1.w, x3, lut, g03, g4);
            a1 += float4(g03); b1 += float(g4);
        }
    }
    a0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));
    b0 = simd_sum(b0);
    if (lane == 0u) {
        uint m0 = g0 * 5u;
        float r0 = a0.x * scale, r1 = a0.y * scale, r2 = a0.z * scale, r3 = a0.w * scale, r4 = b0 * scale;
        if (m0 + 0u < M) Y[m0 + 0u] = safe_residual_store_f32(Y[m0 + 0u], r0, add_residual);
        if (m0 + 1u < M) Y[m0 + 1u] = safe_residual_store_f32(Y[m0 + 1u], r1, add_residual);
        if (m0 + 2u < M) Y[m0 + 2u] = safe_residual_store_f32(Y[m0 + 2u], r2, add_residual);
        if (m0 + 3u < M) Y[m0 + 3u] = safe_residual_store_f32(Y[m0 + 3u], r3, add_residual);
        if (m0 + 4u < M) Y[m0 + 4u] = safe_residual_store_f32(Y[m0 + 4u], r4, add_residual);
    }
    if (has_g1) {
        a1 = float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w));
        b1 = simd_sum(b1);
        if (lane == 0u) {
            uint m1 = (g0 + 1u) * 5u;
            float r0 = a1.x * scale, r1 = a1.y * scale, r2 = a1.z * scale, r3 = a1.w * scale, r4 = b1 * scale;
            if (m1 + 0u < M) Y[m1 + 0u] = safe_residual_store_f32(Y[m1 + 0u], r0, add_residual);
            if (m1 + 1u < M) Y[m1 + 1u] = safe_residual_store_f32(Y[m1 + 1u], r1, add_residual);
            if (m1 + 2u < M) Y[m1 + 2u] = safe_residual_store_f32(Y[m1 + 2u], r2, add_residual);
            if (m1 + 3u < M) Y[m1 + 3u] = safe_residual_store_f32(Y[m1 + 3u], r3, add_residual);
            if (m1 + 4u < M) Y[m1 + 4u] = safe_residual_store_f32(Y[m1 + 4u], r4, add_residual);
        }
    }
}

kernel void gpu_bitnet_160_m5_linear_10r(
    device const uint4 *W_m5   [[buffer(0)]],
    device const half4 *X_qh4  [[buffer(1)]],
    device const float *ascale [[buffer(2)]],
    device float *Y            [[buffer(3)]],
    device const Lut5Half16 *lut [[buffer(4)]],
    constant Tern160M5LinearParams &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.M == 0u || p.K == 0u) return;
    uint g0 = (tgid * sgs + sgid) * 2u;
    tern160_m5_one16_10rows(W_m5, X_qh4, lut, g0, p.M, p.K, ascale[0] * p.w_scale, p.add_residual, Y, lane);
}

kernel void gpu_bitnet_160_m5_linear_5r(
    device const uint4 *W_m5   [[buffer(0)]],
    device const half4 *X_qh4  [[buffer(1)]],
    device const float *ascale [[buffer(2)]],
    device float *Y            [[buffer(3)]],
    device const Lut5Half16 *lut [[buffer(4)]],
    constant Tern160M5LinearParams &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.M == 0u || p.K == 0u) return;
    uint g0 = tgid * sgs + sgid;
    tern160_m5_one16_5rows(W_m5, X_qh4, lut, g0, p.M, p.K, ascale[0] * p.w_scale, p.add_residual, Y, lane);
}

kernel void gpu_bitnet_160_m5_qkv(
    device const uint4 *Wq [[buffer(0)]], device const uint4 *Wk [[buffer(1)]],
    device const uint4 *Wv [[buffer(2)]], device const half4 *X_qh4 [[buffer(3)]],
    device const float *ascale [[buffer(4)]],
    device float *Q_out [[buffer(5)]], device float *K_out [[buffer(6)]], device float *V_out [[buffer(7)]],
    device const Lut5Half16 *lut [[buffer(8)]], constant FusedQkv160M5Params &p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.K == 0u) return;
    uint sg_global = tgid * sgs + sgid;
    uint sg_q  = (((p.M_q + 4u) / 5u) + 1u) >> 1;
    uint sg_kv = (((p.M_kv + 4u) / 5u) + 1u) >> 1;
    float sc = ascale[0] * p.w_scale;
    if (sg_global < sg_q) {
        tern160_m5_one16_10rows(Wq, X_qh4, lut, sg_global * 2u, p.M_q, p.K, sc, 0u, Q_out, lane);
    } else if (sg_global < sg_q + sg_kv) {
        tern160_m5_one16_10rows(Wk, X_qh4, lut, (sg_global - sg_q) * 2u, p.M_kv, p.K, sc, 0u, K_out, lane);
    } else if (sg_global < sg_q + 2u * sg_kv) {
        tern160_m5_one16_10rows(Wv, X_qh4, lut, (sg_global - sg_q - sg_kv) * 2u, p.M_kv, p.K, sc, 0u, V_out, lane);
    }
}

kernel void gpu_bitnet_160_m5_gate_up(
    device const uint4 *Wg [[buffer(0)]], device const uint4 *Wu [[buffer(1)]],
    device const half4 *X_qh4 [[buffer(2)]], device const float *ascale [[buffer(3)]],
    device float *Gate_out [[buffer(4)]], device float *Up_out [[buffer(5)]],
    device const Lut5Half16 *lut [[buffer(6)]], constant FusedGateUp160M5Params &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.M_ff == 0u || p.K == 0u) return;
    uint sg_global = tgid * sgs + sgid;
    uint sg_ff = (((p.M_ff + 4u) / 5u) + 1u) >> 1;
    float sc = ascale[0] * p.w_scale;
    if (sg_global < sg_ff) {
        tern160_m5_one16_10rows(Wg, X_qh4, lut, sg_global * 2u, p.M_ff, p.K, sc, 0u, Gate_out, lane);
    } else if (sg_global < 2u * sg_ff) {
        tern160_m5_one16_10rows(Wu, X_qh4, lut, (sg_global - sg_ff) * 2u, p.M_ff, p.K, sc, 0u, Up_out, lane);
    }
}

/* ============================================================================
 * 4. `2.0000 bpw` Ternary & `1.0000 bpw` Binary (`b1`) Popcount Kernels
 * ============================================================================ */
static inline int popcnt_tern_word(uint2 wp, uint4 lo, uint4 hi) {
    int c0 = int(popcount(wp.x & lo.x)) - int(popcount(wp.y & lo.x));
    int c1 = int(popcount(wp.x & lo.y)) - int(popcount(wp.y & lo.y));
    int c2 = int(popcount(wp.x & lo.z)) - int(popcount(wp.y & lo.z));
    int c3 = int(popcount(wp.x & lo.w)) - int(popcount(wp.y & lo.w));
    int c4 = int(popcount(wp.x & hi.x)) - int(popcount(wp.y & hi.x));
    int c5 = int(popcount(wp.x & hi.y)) - int(popcount(wp.y & hi.y));
    int c6 = int(popcount(wp.x & hi.z)) - int(popcount(wp.y & hi.z));
    int c7 = int(popcount(wp.x & hi.w)) - int(popcount(wp.y & hi.w));
    return c0 + (c1 << 1) + (c2 << 2) + (c3 << 3) + (c4 << 4) + (c5 << 5) + (c6 << 6) - (c7 << 7);
}

static inline void tern200_gemv_2rows(
    device const uint2 *W_pm,
    device const uint4 *X_bp4,
    uint m0, uint M, uint K32,
    float scale, uint add_residual,
    device float *Y,
    uint lane
) {
    if (m0 >= M || K32 == 0u) return;
    bool has_m1 = (m0 + 1u) < M;
    device const uint2 *w0 = W_pm + (size_t)m0 * K32;
    device const uint2 *w1 = has_m1 ? (w0 + K32) : w0;

    int acc0 = 0, acc1 = 0;
    if ((K32 & 1u) == 0u) {
        uint K64 = K32 >> 1;
        device const uint4 *w0_4 = (device const uint4 *)w0;
        device const uint4 *w1_4 = (device const uint4 *)w1;
        for (uint k64 = lane; k64 < K64; k64 += 32u) {
            uint k32 = k64 << 1;
            uint4 x0_lo = X_bp4[k32 * 2u + 0u];
            uint4 x0_hi = X_bp4[k32 * 2u + 1u];
            uint4 x1_lo = X_bp4[k32 * 2u + 2u];
            uint4 x1_hi = X_bp4[k32 * 2u + 3u];
            uint4 ww0 = w0_4[k64];
            acc0 += popcnt_tern_word(ww0.xy, x0_lo, x0_hi) + popcnt_tern_word(ww0.zw, x1_lo, x1_hi);
            if (has_m1) {
                uint4 ww1 = w1_4[k64];
                acc1 += popcnt_tern_word(ww1.xy, x0_lo, x0_hi) + popcnt_tern_word(ww1.zw, x1_lo, x1_hi);
            }
        }
    } else {
        for (uint k32 = lane; k32 < K32; k32 += 32u) {
            uint4 lo = X_bp4[k32 * 2u + 0u];
            uint4 hi = X_bp4[k32 * 2u + 1u];
            acc0 += popcnt_tern_word(w0[k32], lo, hi);
            if (has_m1) acc1 += popcnt_tern_word(w1[k32], lo, hi);
        }
    }
    acc0 = simd_sum(acc0);
    if (has_m1) acc1 = simd_sum(acc1);
    if (lane == 0u) {
        float v0 = float(acc0) * scale;
        Y[m0] = safe_residual_store_f32(Y[m0], v0, add_residual);
        if (has_m1) {
            float v1 = float(acc1) * scale;
            Y[m0 + 1u] = safe_residual_store_f32(Y[m0 + 1u], v1, add_residual);
        }
    }
}

kernel void gpu_bitnet_200_popcnt_linear(
    device const uint2 *W_pm   [[buffer(0)]],
    device const uint4 *X_bp4  [[buffer(1)]],
    device const float *ascale [[buffer(2)]],
    device float *Y            [[buffer(3)]],
    constant Tern200LinearParams &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.M == 0u || p.K32 == 0u) return;
    uint m0 = (tgid * sgs + sgid) * 2u;
    tern200_gemv_2rows(W_pm, X_bp4, m0, p.M, p.K32, ascale[0] * p.w_scale, p.add_residual, Y, lane);
}

kernel void gpu_bitnet_200_qkv(
    device const uint2 *Wq [[buffer(0)]], device const uint2 *Wk [[buffer(1)]],
    device const uint2 *Wv [[buffer(2)]], device const uint4 *X_bp4 [[buffer(3)]],
    device const float *ascale [[buffer(4)]],
    device float *Q_out [[buffer(5)]], device float *K_out [[buffer(6)]], device float *V_out [[buffer(7)]],
    constant FusedQkv200Params &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.K32 == 0u) return;
    uint sg_global = tgid * sgs + sgid;
    uint sg_q  = (p.M_q + 1u) >> 1;
    uint sg_kv = (p.M_kv + 1u) >> 1;
    float sc = ascale[0] * p.w_scale;
    if (sg_global < sg_q) {
        tern200_gemv_2rows(Wq, X_bp4, sg_global * 2u, p.M_q, p.K32, sc, 0u, Q_out, lane);
    } else if (sg_global < sg_q + sg_kv) {
        tern200_gemv_2rows(Wk, X_bp4, (sg_global - sg_q) * 2u, p.M_kv, p.K32, sc, 0u, K_out, lane);
    } else if (sg_global < sg_q + 2u * sg_kv) {
        tern200_gemv_2rows(Wv, X_bp4, (sg_global - sg_q - sg_kv) * 2u, p.M_kv, p.K32, sc, 0u, V_out, lane);
    }
}

kernel void gpu_bitnet_200_gate_up(
    device const uint2 *Wg [[buffer(0)]], device const uint2 *Wu [[buffer(1)]],
    device const uint4 *X_bp4 [[buffer(2)]], device const float *ascale [[buffer(3)]],
    device float *Gate_out [[buffer(4)]], device float *Up_out [[buffer(5)]],
    constant FusedGateUp200Params &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.M_ff == 0u || p.K32 == 0u) return;
    uint sg_global = tgid * sgs + sgid;
    uint sg_ff = (p.M_ff + 1u) >> 1;
    float sc = ascale[0] * p.w_scale;
    if (sg_global < sg_ff) {
        tern200_gemv_2rows(Wg, X_bp4, sg_global * 2u, p.M_ff, p.K32, sc, 0u, Gate_out, lane);
    } else if (sg_global < 2u * sg_ff) {
        tern200_gemv_2rows(Wu, X_bp4, (sg_global - sg_ff) * 2u, p.M_ff, p.K32, sc, 0u, Up_out, lane);
    }
}

/* Native `1.0000 bpw` Binary (`b1`, w in {-1, +1}) 4-rows/SG Popcount GEMV */
static inline int popcnt_bin_pos_sum(uint w, uint4 lo, uint4 hi) {
    int c0 = int(popcount(w & lo.x));
    int c1 = int(popcount(w & lo.y));
    int c2 = int(popcount(w & lo.z));
    int c3 = int(popcount(w & lo.w));
    int c4 = int(popcount(w & hi.x));
    int c5 = int(popcount(w & hi.y));
    int c6 = int(popcount(w & hi.z));
    int c7 = int(popcount(w & hi.w));
    return c0 + (c1 << 1) + (c2 << 2) + (c3 << 3) + (c4 << 4) + (c5 << 5) + (c6 << 6) - (c7 << 7);
}

kernel void gpu_bitnet_100_b1_linear(
    device const uint *W_b1    [[buffer(0)]],
    device const uint4 *X_bp4  [[buffer(1)]],
    device const float *ascale [[buffer(2)]],
    device float *Y            [[buffer(3)]],
    constant Bin100LinearParams &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.M == 0u || p.K32 == 0u) return;
    uint m0 = (tgid * sgs + sgid) * 4u;
    if (m0 >= p.M) return;
    bool h1 = (m0 + 1u) < p.M;
    bool h2 = (m0 + 2u) < p.M;
    bool h3 = (m0 + 3u) < p.M;
    device const uint *w0 = W_b1 + (size_t)m0 * p.K32;
    device const uint *w1 = h1 ? (w0 + p.K32) : w0;
    device const uint *w2 = h2 ? (w0 + 2u * p.K32) : w0;
    device const uint *w3 = h3 ? (w0 + 3u * p.K32) : w0;

    int a0 = 0, a1 = 0, a2 = 0, a3 = 0, xsum = 0;
    for (uint k32 = lane; k32 < p.K32; k32 += 32u) {
        uint4 lo = X_bp4[k32 * 2u + 0u];
        uint4 hi = X_bp4[k32 * 2u + 1u];
        int xs = int(popcount(lo.x)) + (int(popcount(lo.y)) << 1) + (int(popcount(lo.z)) << 2)
               + (int(popcount(lo.w)) << 3) + (int(popcount(hi.x)) << 4) + (int(popcount(hi.y)) << 5)
               + (int(popcount(hi.z)) << 6) - (int(popcount(hi.w)) << 7);
        xsum += xs;
        a0 += popcnt_bin_pos_sum(w0[k32], lo, hi);
        if (h1) a1 += popcnt_bin_pos_sum(w1[k32], lo, hi);
        if (h2) a2 += popcnt_bin_pos_sum(w2[k32], lo, hi);
        if (h3) a3 += popcnt_bin_pos_sum(w3[k32], lo, hi);
    }
    xsum = simd_sum(xsum);
    a0 = simd_sum(a0) * 2 - xsum;
    if (h1) a1 = simd_sum(a1) * 2 - xsum;
    if (h2) a2 = simd_sum(a2) * 2 - xsum;
    if (h3) a3 = simd_sum(a3) * 2 - xsum;
    if (lane == 0u) {
        float sc = ascale[0] * p.w_scale;
        float r0 = float(a0) * sc; Y[m0] = safe_residual_store_f32(Y[m0], r0, p.add_residual);
        if (h1) { float r1 = float(a1) * sc; Y[m0 + 1u] = safe_residual_store_f32(Y[m0 + 1u], r1, p.add_residual); }
        if (h2) { float r2 = float(a2) * sc; Y[m0 + 2u] = safe_residual_store_f32(Y[m0 + 2u], r2, p.add_residual); }
        if (h3) { float r3 = float(a3) * sc; Y[m0 + 3u] = safe_residual_store_f32(Y[m0 + 3u], r3, p.add_residual); }
    }
}

/* ============================================================================
 * 5. Race-Free Generalized FlashDecoding Split-K Attention
 *    (`head_dim <= 256u`, `kv_stride >= seq_len`, `tg_size == 32u` reduce guard!)
 * ============================================================================ */
kernel void gpu_rope_update_kv(
    device float *Q           [[buffer(0)]],
    device const float *K_cur [[buffer(1)]],
    device const float *V_cur [[buffer(2)]],
    device half *K_cache      [[buffer(3)]],
    device half *V_cache      [[buffer(4)]],
    constant GqaGenParams &p  [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (p.head_dim == 0u || p.head_dim > 256u || (p.head_dim & 3u) != 0u
        || p.n_heads == 0u || p.n_kv_heads == 0u || (p.n_heads % p.n_kv_heads) != 0u
        || p.seq_len == 0u || p.kv_stride < p.seq_len) return;
    uint i = gid.x;
    uint h = gid.y;
    uint hd = p.head_dim;
    if (i >= (hd >> 1) || h >= p.n_heads) return;

    float freq = p.pos_f * precise::pow(10000.0f, precise::divide(-2.0f * float(i), float(hd)));
    float c = precise::cos(freq), s = precise::sin(freq);
    uint qoff = h * hd + 2u * i;
    float q0 = safe_finite_f32(Q[qoff]), q1 = safe_finite_f32(Q[qoff + 1u]);
    Q[qoff]      = safe_finite_f32(q0 * c - q1 * s);
    Q[qoff + 1u] = safe_finite_f32(q0 * s + q1 * c);

    if (h < p.n_kv_heads) {
        uint koff = h * hd + 2u * i;
        float k0 = safe_finite_f32(K_cur[koff]), k1 = safe_finite_f32(K_cur[koff + 1u]);
        size_t slot = ((size_t)h * p.kv_stride + (p.seq_len - 1u)) * hd + 2u * i;
        K_cache[slot]      = half(clamp(safe_finite_f32(k0 * c - k1 * s), -65504.0f, 65504.0f));
        K_cache[slot + 1u] = half(clamp(safe_finite_f32(k0 * s + k1 * c), -65504.0f, 65504.0f));
        V_cache[slot]      = half(clamp(safe_finite_f32(V_cur[koff]), -65504.0f, 65504.0f));
        V_cache[slot + 1u] = half(clamp(safe_finite_f32(V_cur[koff + 1u]), -65504.0f, 65504.0f));
    }
}

kernel void gpu_flashdecoding_splitk_gen(
    device const float4 *Q4   [[buffer(0)]],
    device const half4 *K4    [[buffer(1)]],
    device const half4 *V4    [[buffer(2)]],
    device float *part_m      [[buffer(3)]],
    device float *part_l      [[buffer(4)]],
    device float4 *part_o4    [[buffer(5)]],
    constant GqaGenParams &p  [[buffer(6)]],
    uint2 tgid      [[threadgroup_position_in_grid]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint sgid       [[simdgroup_index_in_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]],
    uint2 tg_size2  [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x * tg_size2.y;
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs_per_tg == 0u || p.head_dim == 0u || p.head_dim > 256u || (p.head_dim & 3u) != 0u
        || p.n_kv_heads == 0u || p.n_heads == 0u || (p.n_heads % p.n_kv_heads) != 0u
        || p.seq_len == 0u || p.kv_stride < p.seq_len || p.num_splits == 0u) return;

    uint sp = tgid.x * sgs_per_tg + sgid;
    uint kvh = tgid.y;
    if (sp >= p.num_splits || kvh >= p.n_kv_heads) return;

    uint s_start = (sp * p.seq_len) / p.num_splits;
    uint s_end   = ((sp + 1u) * p.seq_len) / p.num_splits;
    uint kv_ratio = p.n_heads / p.n_kv_heads;
    uint hd4 = p.head_dim >> 2;
    uint ns = p.num_splits;
    float scale = precise::divide(1.0f, precise::sqrt(float(p.head_dim)));
    device const half4 *kc = K4 + (size_t)kvh * p.kv_stride * hd4;
    device const half4 *vc = V4 + (size_t)kvh * p.kv_stride * hd4;

    if (hd4 == 32u && kv_ratio == 4u) {
        uint h0 = kvh * 4u;
        float4 q0 = safe_finite_f32_4(Q4[(size_t)(h0 + 0u) * 32u + lane]);
        float4 q1 = safe_finite_f32_4(Q4[(size_t)(h0 + 1u) * 32u + lane]);
        float4 q2 = safe_finite_f32_4(Q4[(size_t)(h0 + 2u) * 32u + lane]);
        float4 q3 = safe_finite_f32_4(Q4[(size_t)(h0 + 3u) * 32u + lane]);
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        float l0_hi = 0.0f, l0_lo = 0.0f;
        float l1_hi = 0.0f, l1_lo = 0.0f;
        float l2_hi = 0.0f, l2_lo = 0.0f;
        float l3_hi = 0.0f, l3_lo = 0.0f;
        float4 o0_hi = float4(0.0f), o0_lo = float4(0.0f);
        float4 o1_hi = float4(0.0f), o1_lo = float4(0.0f);
        float4 o2_hi = float4(0.0f), o2_lo = float4(0.0f);
        float4 o3_hi = float4(0.0f), o3_lo = float4(0.0f);
        for (uint s = s_start; s < s_end; s++) {
            size_t off = (size_t)s * 32u + lane;
            float4 kv = safe_finite_f32_4(float4(kc[off]));
            float4 vv = safe_finite_f32_4(float4(vc[off]));

            float d0h = 0.0f, d0l = 0.0f;
            neumaier_add(d0h, d0l, q0.x * kv.x); neumaier_add(d0h, d0l, q0.y * kv.y);
            neumaier_add(d0h, d0l, q0.z * kv.z); neumaier_add(d0h, d0l, q0.w * kv.w);
            simd_sum_dd(d0h, d0l);
            float sc0 = safe_score_f32(simd_broadcast_first(d0h + d0l) * scale);

            float d1h = 0.0f, d1l = 0.0f;
            neumaier_add(d1h, d1l, q1.x * kv.x); neumaier_add(d1h, d1l, q1.y * kv.y);
            neumaier_add(d1h, d1l, q1.z * kv.z); neumaier_add(d1h, d1l, q1.w * kv.w);
            simd_sum_dd(d1h, d1l);
            float sc1 = safe_score_f32(simd_broadcast_first(d1h + d1l) * scale);

            float d2h = 0.0f, d2l = 0.0f;
            neumaier_add(d2h, d2l, q2.x * kv.x); neumaier_add(d2h, d2l, q2.y * kv.y);
            neumaier_add(d2h, d2l, q2.z * kv.z); neumaier_add(d2h, d2l, q2.w * kv.w);
            simd_sum_dd(d2h, d2l);
            float sc2 = safe_score_f32(simd_broadcast_first(d2h + d2l) * scale);

            float d3h = 0.0f, d3l = 0.0f;
            neumaier_add(d3h, d3l, q3.x * kv.x); neumaier_add(d3h, d3l, q3.y * kv.y);
            neumaier_add(d3h, d3l, q3.z * kv.z); neumaier_add(d3h, d3l, q3.w * kv.w);
            simd_sum_dd(d3h, d3l);
            float sc3 = safe_score_f32(simd_broadcast_first(d3h + d3l) * scale);

            float nm0 = max(m0, sc0); float eo0 = safe_finite_f32(precise::exp(m0 - nm0)); float ec0 = safe_finite_f32(precise::exp(sc0 - nm0));
            df_mul_add(l0_hi, l0_lo, eo0, 1.0f, ec0); l0_hi = safe_finite_f32(l0_hi); l0_lo = safe_finite_f32(l0_lo);
            df_mul_add4(o0_hi, o0_lo, eo0, vv, ec0);  o0_hi = safe_finite_f32_4(o0_hi); o0_lo = safe_finite_f32_4(o0_lo);
            m0 = nm0;

            float nm1 = max(m1, sc1); float eo1 = safe_finite_f32(precise::exp(m1 - nm1)); float ec1 = safe_finite_f32(precise::exp(sc1 - nm1));
            df_mul_add(l1_hi, l1_lo, eo1, 1.0f, ec1); l1_hi = safe_finite_f32(l1_hi); l1_lo = safe_finite_f32(l1_lo);
            df_mul_add4(o1_hi, o1_lo, eo1, vv, ec1);  o1_hi = safe_finite_f32_4(o1_hi); o1_lo = safe_finite_f32_4(o1_lo);
            m1 = nm1;

            float nm2 = max(m2, sc2); float eo2 = safe_finite_f32(precise::exp(m2 - nm2)); float ec2 = safe_finite_f32(precise::exp(sc2 - nm2));
            df_mul_add(l2_hi, l2_lo, eo2, 1.0f, ec2); l2_hi = safe_finite_f32(l2_hi); l2_lo = safe_finite_f32(l2_lo);
            df_mul_add4(o2_hi, o2_lo, eo2, vv, ec2);  o2_hi = safe_finite_f32_4(o2_hi); o2_lo = safe_finite_f32_4(o2_lo);
            m2 = nm2;

            float nm3 = max(m3, sc3); float eo3 = safe_finite_f32(precise::exp(m3 - nm3)); float ec3 = safe_finite_f32(precise::exp(sc3 - nm3));
            df_mul_add(l3_hi, l3_lo, eo3, 1.0f, ec3); l3_hi = safe_finite_f32(l3_hi); l3_lo = safe_finite_f32(l3_lo);
            df_mul_add4(o3_hi, o3_lo, eo3, vv, ec3);  o3_hi = safe_finite_f32_4(o3_hi); o3_lo = safe_finite_f32_4(o3_lo);
            m3 = nm3;
        }
        float l0_tot = safe_finite_f32(l0_hi + l0_lo);
        float l1_tot = safe_finite_f32(l1_hi + l1_lo);
        float l2_tot = safe_finite_f32(l2_hi + l2_lo);
        float l3_tot = safe_finite_f32(l3_hi + l3_lo);
        if (ns == 1u) {
            part_o4[((size_t)(h0+0u)*ns+sp)*32u + lane] = (l0_tot > 0.0f) ? safe_finite_f32_4(df_div4(o0_hi, o0_lo, l0_hi, l0_lo)) : float4(0.0f);
            part_o4[((size_t)(h0+1u)*ns+sp)*32u + lane] = (l1_tot > 0.0f) ? safe_finite_f32_4(df_div4(o1_hi, o1_lo, l1_hi, l1_lo)) : float4(0.0f);
            part_o4[((size_t)(h0+2u)*ns+sp)*32u + lane] = (l2_tot > 0.0f) ? safe_finite_f32_4(df_div4(o2_hi, o2_lo, l2_hi, l2_lo)) : float4(0.0f);
            part_o4[((size_t)(h0+3u)*ns+sp)*32u + lane] = (l3_tot > 0.0f) ? safe_finite_f32_4(df_div4(o3_hi, o3_lo, l3_hi, l3_lo)) : float4(0.0f);
            if (lane == 0u) {
                part_m[(size_t)(h0+0u)*ns+sp] = m0; part_l[(size_t)(h0+0u)*ns+sp] = (l0_tot > 0.0f) ? 1.0f : 0.0f;
                part_m[(size_t)(h0+1u)*ns+sp] = m1; part_l[(size_t)(h0+1u)*ns+sp] = (l1_tot > 0.0f) ? 1.0f : 0.0f;
                part_m[(size_t)(h0+2u)*ns+sp] = m2; part_l[(size_t)(h0+2u)*ns+sp] = (l2_tot > 0.0f) ? 1.0f : 0.0f;
                part_m[(size_t)(h0+3u)*ns+sp] = m3; part_l[(size_t)(h0+3u)*ns+sp] = (l3_tot > 0.0f) ? 1.0f : 0.0f;
            }
        } else {
            part_o4[((size_t)(h0+0u)*ns+sp)*32u + lane] = safe_finite_f32_4(o0_hi + o0_lo);
            part_o4[((size_t)(h0+1u)*ns+sp)*32u + lane] = safe_finite_f32_4(o1_hi + o1_lo);
            part_o4[((size_t)(h0+2u)*ns+sp)*32u + lane] = safe_finite_f32_4(o2_hi + o2_lo);
            part_o4[((size_t)(h0+3u)*ns+sp)*32u + lane] = safe_finite_f32_4(o3_hi + o3_lo);
            if (lane == 0u) {
                part_m[(size_t)(h0+0u)*ns+sp] = m0; part_l[(size_t)(h0+0u)*ns+sp] = l0_tot;
                part_m[(size_t)(h0+1u)*ns+sp] = m1; part_l[(size_t)(h0+1u)*ns+sp] = l1_tot;
                part_m[(size_t)(h0+2u)*ns+sp] = m2; part_l[(size_t)(h0+2u)*ns+sp] = l2_tot;
                part_m[(size_t)(h0+3u)*ns+sp] = m3; part_l[(size_t)(h0+3u)*ns+sp] = l3_tot;
            }
        }
        return;
    }

    for (uint g = 0u; g < kv_ratio; g++) {
        uint h = kvh * kv_ratio + g;
        device float4 *po_h = part_o4 + ((size_t)h * ns + sp) * hd4;
        float4 o_hi0 = float4(0.0f), o_lo0 = float4(0.0f);
        float4 o_hi1 = float4(0.0f), o_lo1 = float4(0.0f);
        bool has_d0 = (lane < hd4);
        bool has_d1 = (lane + 32u < hd4);
        float4 qv0 = has_d0 ? safe_finite_f32_4(Q4[(size_t)h * hd4 + lane]) : float4(0.0f);
        float4 qv1 = has_d1 ? safe_finite_f32_4(Q4[(size_t)h * hd4 + lane + 32u]) : float4(0.0f);
        float m_cur = -1e30f;
        float l_hi = 0.0f, l_lo = 0.0f;
        for (uint s = s_start; s < s_end; s++) {
            float dh = 0.0f, dl = 0.0f;
            if (has_d0) {
                float4 kv = safe_finite_f32_4(float4(kc[(size_t)s * hd4 + lane]));
                neumaier_add(dh, dl, qv0.x * kv.x);
                neumaier_add(dh, dl, qv0.y * kv.y);
                neumaier_add(dh, dl, qv0.z * kv.z);
                neumaier_add(dh, dl, qv0.w * kv.w);
            }
            if (has_d1) {
                float4 kv = safe_finite_f32_4(float4(kc[(size_t)s * hd4 + lane + 32u]));
                neumaier_add(dh, dl, qv1.x * kv.x);
                neumaier_add(dh, dl, qv1.y * kv.y);
                neumaier_add(dh, dl, qv1.z * kv.z);
                neumaier_add(dh, dl, qv1.w * kv.w);
            }
            simd_sum_dd(dh, dl);
            float sc = safe_score_f32(simd_broadcast_first(dh + dl) * scale);
            float nm = max(m_cur, sc);
            float eo = safe_finite_f32(precise::exp(m_cur - nm));
            float ec = safe_finite_f32(precise::exp(sc - nm));
            df_mul_add(l_hi, l_lo, eo, 1.0f, ec);
            l_hi = safe_finite_f32(l_hi); l_lo = safe_finite_f32(l_lo);
            if (has_d0) {
                float4 vv = safe_finite_f32_4(float4(vc[(size_t)s * hd4 + lane]));
                df_mul_add4(o_hi0, o_lo0, eo, vv, ec);
                o_hi0 = safe_finite_f32_4(o_hi0); o_lo0 = safe_finite_f32_4(o_lo0);
            }
            if (has_d1) {
                float4 vv = safe_finite_f32_4(float4(vc[(size_t)s * hd4 + lane + 32u]));
                df_mul_add4(o_hi1, o_lo1, eo, vv, ec);
                o_hi1 = safe_finite_f32_4(o_hi1); o_lo1 = safe_finite_f32_4(o_lo1);
            }
            m_cur = nm;
        }
        float l_tot = safe_finite_f32(l_hi + l_lo);
        if (ns == 1u && l_tot > 0.0f) {
            if (has_d0) po_h[lane] = safe_finite_f32_4(df_div4(o_hi0, o_lo0, l_hi, l_lo));
            if (has_d1) po_h[lane + 32u] = safe_finite_f32_4(df_div4(o_hi1, o_lo1, l_hi, l_lo));
            if (lane == 0u) {
                part_m[(size_t)h * ns + sp] = m_cur;
                part_l[(size_t)h * ns + sp] = 1.0f;
            }
        } else {
            if (has_d0) po_h[lane] = safe_finite_f32_4(o_hi0 + o_lo0);
            if (has_d1) po_h[lane + 32u] = safe_finite_f32_4(o_hi1 + o_lo1);
            if (lane == 0u) {
                part_m[(size_t)h * ns + sp] = m_cur;
                part_l[(size_t)h * ns + sp] = l_tot;
            }
        }
    }
}

/* FP32 KV-cache variant for standalone `flash_gqa_decode(&q, &k_f32, &v_f32, &mut out, ...)` */
kernel void gpu_flashdecoding_splitk_f32(
    device const float4 *Q4   [[buffer(0)]],
    device const float4 *K4   [[buffer(1)]],
    device const float4 *V4   [[buffer(2)]],
    device float *part_m      [[buffer(3)]],
    device float *part_l      [[buffer(4)]],
    device float4 *part_o4    [[buffer(5)]],
    constant GqaGenParams &p  [[buffer(6)]],
    uint2 tgid      [[threadgroup_position_in_grid]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint sgid       [[simdgroup_index_in_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]],
    uint2 tg_size2  [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x * tg_size2.y;
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs_per_tg == 0u || p.head_dim == 0u || p.head_dim > 256u || (p.head_dim & 3u) != 0u
        || p.n_kv_heads == 0u || p.n_heads == 0u || (p.n_heads % p.n_kv_heads) != 0u
        || p.seq_len == 0u || p.kv_stride < p.seq_len || p.num_splits == 0u) return;

    uint sp = tgid.x * sgs_per_tg + sgid;
    uint kvh = tgid.y;
    if (sp >= p.num_splits || kvh >= p.n_kv_heads) return;

    uint s_start = (sp * p.seq_len) / p.num_splits;
    uint s_end   = ((sp + 1u) * p.seq_len) / p.num_splits;
    uint kv_ratio = p.n_heads / p.n_kv_heads;
    uint hd4 = p.head_dim >> 2;
    uint ns = p.num_splits;
    float scale = precise::divide(1.0f, precise::sqrt(float(p.head_dim)));
    device const float4 *kc = K4 + (size_t)kvh * p.kv_stride * hd4;
    device const float4 *vc = V4 + (size_t)kvh * p.kv_stride * hd4;

    for (uint g = 0u; g < kv_ratio; g++) {
        uint h = kvh * kv_ratio + g;
        device float4 *po_h = part_o4 + ((size_t)h * ns + sp) * hd4;
        for (uint d = lane; d < hd4; d += 32u) po_h[d] = float4(0.0f);
        float m_cur = -1e30f;
        float l_cur = 0.0f;
        for (uint s = s_start; s < s_end; s++) {
            float dh = 0.0f, dl = 0.0f;
            for (uint d = lane; d < hd4; d += 32u) {
                float4 qv = safe_finite_f32_4(Q4[(size_t)h * hd4 + d]);
                float4 kv = safe_finite_f32_4(kc[(size_t)s * hd4 + d]);
                neumaier_add(dh, dl, qv.x * kv.x);
                neumaier_add(dh, dl, qv.y * kv.y);
                neumaier_add(dh, dl, qv.z * kv.z);
                neumaier_add(dh, dl, qv.w * kv.w);
            }
            simd_sum_dd(dh, dl);
            float sc = safe_score_f32(simd_broadcast_first(dh + dl) * scale);
            float nm = max(m_cur, sc);
            float eo = safe_finite_f32(precise::exp(m_cur - nm));
            float ec = safe_finite_f32(precise::exp(sc - nm));
            l_cur = safe_finite_f32(l_cur * eo + ec);
            for (uint d = lane; d < hd4; d += 32u) {
                float4 vv = safe_finite_f32_4(vc[(size_t)s * hd4 + d]);
                po_h[d] = safe_finite_f32_4(po_h[d] * eo + vv * ec);
            }
            m_cur = nm;
        }
        if (lane == 0u) {
            part_m[(size_t)h * ns + sp] = m_cur;
            part_l[(size_t)h * ns + sp] = l_cur;
        }
    }
}

/* Explicitly enforces `tg_size == 32u` AND `head_dim <= 256u`! */
kernel void gpu_flashdecoding_splitk_reduce_gen(
    device const float *part_m   [[buffer(0)]],
    device const float *part_l   [[buffer(1)]],
    device const float4 *part_o4 [[buffer(2)]],
    device float4 *O4_out        [[buffer(3)]],
    constant GqaGenParams &p     [[buffer(4)]],
    uint h       [[threadgroup_position_in_grid]],
    uint lane    [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size != 32u || p.head_dim == 0u || p.head_dim > 256u || (p.head_dim & 3u) != 0u
        || h >= p.n_heads || p.num_splits == 0u || p.seq_len == 0u) return;
    uint ns = p.num_splits;
    uint hd4 = p.head_dim >> 2;
    device const float *pm = part_m + (size_t)h * ns;
    device const float *pl = part_l + (size_t)h * ns;
    device const float4 *po = part_o4 + (size_t)h * ns * hd4;

    float m_glob = -1e30f;
    for (uint sp = 0u; sp < ns; sp++) m_glob = max(m_glob, safe_score_f32(pm[sp]));

    for (uint d = lane; d < hd4; d += 32u) {
        float l_glob = 0.0f;
        float4 o_glob = float4(0.0f);
        for (uint sp = 0u; sp < ns; sp++) {
            float w = safe_finite_f32(precise::exp(safe_score_f32(pm[sp]) - m_glob));
            l_glob = safe_finite_f32(l_glob + safe_finite_f32(pl[sp]) * w);
            o_glob = safe_finite_f32_4(o_glob + safe_finite_f32_4(po[(size_t)sp * hd4 + d]) * w);
        }
        O4_out[(size_t)h * hd4 + d] = (l_glob > 0.0f) ? safe_finite_f32_4(precise::divide(o_glob, l_glob)) : float4(0.0f);
    }
}

/* ============================================================================
 * 6. LM_HEAD KERNELS (FIXED arbitrary `p.v_offset` row-base addressing!)
 * ============================================================================ */
kernel void metal_fp16_lm_head(
    device const half4 *W4   [[buffer(0)]],
    device const half4 *X4   [[buffer(1)]],
    device float *logits     [[buffer(2)]],
    constant LmHeadParams &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.V == 0u || p.D == 0u || (p.D & 7u) != 0u) return;
    uint lv = (tgid * sgs + sgid) * 2u;
    if (lv >= p.V) return;
    uint v0 = p.v_offset + lv;
    bool has_v1 = (lv + 1u) < p.V;
    uint D4 = p.D >> 2;
    uint D8 = D4 >> 1;
    device const half4 *w0 = W4 + (size_t)v0 * D4;
    device const half4 *w1 = has_v1 ? (w0 + D4) : w0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k8 = lane; k8 < D8; k8 += 32u) {
        uint k4 = k8 << 1;
        float4 x0 = float4(X4[k4]);
        float4 x1 = float4(X4[k4 + 1u]);
        a0 += dot(float4(w0[k4]), x0) + dot(float4(w0[k4 + 1u]), x1);
        if (has_v1) a1 += dot(float4(w1[k4]), x0) + dot(float4(w1[k4 + 1u]), x1);
    }
    a0 = simd_sum(a0);
    if (has_v1) a1 = simd_sum(a1);
    if (lane == 0u) {
        logits[v0] = safe_finite_f32(a0);
        if (has_v1) logits[v0 + 1u] = safe_finite_f32(a1);
    }
}

kernel void metal_tern200_lm_head(
    device const uint2 *W_pm   [[buffer(0)]],
    device const float *W_sc   [[buffer(1)]],
    device const uint4 *X_bp4  [[buffer(2)]],
    device const float *ascale [[buffer(3)]],
    device float *logits       [[buffer(4)]],
    constant LmHeadParams &p   [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.V == 0u || p.D == 0u || (p.D & 31u) != 0u) return;
    uint lv = (tgid * sgs + sgid) * 2u;
    if (lv >= p.V) return;
    uint v0 = p.v_offset + lv;
    bool has_v1 = (lv + 1u) < p.V;
    uint K32 = p.D >> 5;
    device const uint2 *w0 = W_pm + (size_t)v0 * K32;
    device const uint2 *w1 = has_v1 ? (w0 + K32) : w0;

    int acc0 = 0, acc1 = 0;
    if ((K32 & 1u) == 0u) {
        uint K64 = K32 >> 1;
        device const uint4 *w0_4 = (device const uint4 *)w0;
        device const uint4 *w1_4 = (device const uint4 *)w1;
        for (uint k64 = lane; k64 < K64; k64 += 32u) {
            uint k32 = k64 << 1;
            uint4 x0_lo = X_bp4[k32 * 2u + 0u], x0_hi = X_bp4[k32 * 2u + 1u];
            uint4 x1_lo = X_bp4[k32 * 2u + 2u], x1_hi = X_bp4[k32 * 2u + 3u];
            uint4 ww0 = w0_4[k64];
            acc0 += popcnt_tern_word(ww0.xy, x0_lo, x0_hi) + popcnt_tern_word(ww0.zw, x1_lo, x1_hi);
            if (has_v1) {
                uint4 ww1 = w1_4[k64];
                acc1 += popcnt_tern_word(ww1.xy, x0_lo, x0_hi) + popcnt_tern_word(ww1.zw, x1_lo, x1_hi);
            }
        }
    } else {
        for (uint k32 = lane; k32 < K32; k32 += 32u) {
            uint4 lo = X_bp4[k32 * 2u + 0u], hi = X_bp4[k32 * 2u + 1u];
            acc0 += popcnt_tern_word(w0[k32], lo, hi);
            if (has_v1) acc1 += popcnt_tern_word(w1[k32], lo, hi);
        }
    }
    acc0 = simd_sum(acc0);
    if (has_v1) acc1 = simd_sum(acc1);
    if (lane == 0u) {
        float asc = ascale[0];
        logits[v0] = safe_finite_f32(float(acc0) * asc * W_sc[v0]);
        if (has_v1) logits[v0 + 1u] = safe_finite_f32(float(acc1) * asc * W_sc[v0 + 1u]);
    }
}

/* [Wave 1 Audit Fix]: Exact row-base addressing for ANY `p.v_offset` (even non-multiple of 5!) */
kernel void metal_tern160_m5_lm_head(
    device const uint4 *W_m5   [[buffer(0)]],
    device const float *W_sc   [[buffer(1)]],
    device const half4 *X_qh4  [[buffer(2)]],
    device const float *ascale [[buffer(3)]],
    device float *logits       [[buffer(4)]],
    device const Lut5Half16 *lut [[buffer(5)]],
    constant LmHeadParams &p   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs == 0u || p.V == 0u || p.D == 0u || (p.D & 15u) != 0u) return;
    uint v_end   = p.v_offset + p.V;
    uint g_start = p.v_offset / 5u;
    uint g_end   = (v_end + 4u) / 5u;
    uint g0      = g_start + (tgid * sgs + sgid) * 2u;
    if (g0 >= g_end) return;
    bool has_g1  = (g0 + 1u) < g_end;
    uint K16 = p.D >> 4;
    device const uint4 *w0 = W_m5 + (size_t)g0 * K16;
    device const uint4 *w1 = has_g1 ? (w0 + K16) : w0;

    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    float  b0 = 0.0f,         b1 = 0.0f;
    for (uint k16 = lane; k16 < K16; k16 += 32u) {
        uint k4 = k16 << 2;
        half4 x0 = X_qh4[k4 + 0u], x1 = X_qh4[k4 + 1u], x2 = X_qh4[k4 + 2u], x3 = X_qh4[k4 + 3u];
        uint4 v0 = w0[k16];
        half4 h03 = half4(0.0h); half h4 = 0.0h;
        m5_one16_accum_u32(v0.x, x0, lut, h03, h4);
        m5_one16_accum_u32(v0.y, x1, lut, h03, h4);
        m5_one16_accum_u32(v0.z, x2, lut, h03, h4);
        m5_one16_accum_u32(v0.w, x3, lut, h03, h4);
        a0 += float4(h03); b0 += float(h4);
        if (has_g1) {
            uint4 v1 = w1[k16];
            half4 g03 = half4(0.0h); half g4 = 0.0h;
            m5_one16_accum_u32(v1.x, x0, lut, g03, g4);
            m5_one16_accum_u32(v1.y, x1, lut, g03, g4);
            m5_one16_accum_u32(v1.z, x2, lut, g03, g4);
            m5_one16_accum_u32(v1.w, x3, lut, g03, g4);
            a1 += float4(g03); b1 += float(g4);
        }
    }
    a0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));
    b0 = simd_sum(b0);
    float asc = ascale[0];
    if (lane == 0u) {
        uint r = g0 * 5u;
        if (r + 0u >= p.v_offset && r + 0u < v_end) logits[r + 0u] = safe_finite_f32(a0.x * asc * W_sc[r + 0u]);
        if (r + 1u >= p.v_offset && r + 1u < v_end) logits[r + 1u] = safe_finite_f32(a0.y * asc * W_sc[r + 1u]);
        if (r + 2u >= p.v_offset && r + 2u < v_end) logits[r + 2u] = safe_finite_f32(a0.z * asc * W_sc[r + 2u]);
        if (r + 3u >= p.v_offset && r + 3u < v_end) logits[r + 3u] = safe_finite_f32(a0.w * asc * W_sc[r + 3u]);
        if (r + 4u >= p.v_offset && r + 4u < v_end) logits[r + 4u] = safe_finite_f32(b0   * asc * W_sc[r + 4u]);
    }
    if (has_g1) {
        a1 = float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w));
        b1 = simd_sum(b1);
        if (lane == 0u) {
            uint r = (g0 + 1u) * 5u;
            if (r + 0u >= p.v_offset && r + 0u < v_end) logits[r + 0u] = safe_finite_f32(a1.x * asc * W_sc[r + 0u]);
            if (r + 1u >= p.v_offset && r + 1u < v_end) logits[r + 1u] = safe_finite_f32(a1.y * asc * W_sc[r + 1u]);
            if (r + 2u >= p.v_offset && r + 2u < v_end) logits[r + 2u] = safe_finite_f32(a1.z * asc * W_sc[r + 2u]);
            if (r + 3u >= p.v_offset && r + 3u < v_end) logits[r + 3u] = safe_finite_f32(a1.w * asc * W_sc[r + 3u]);
            if (r + 4u >= p.v_offset && r + 4u < v_end) logits[r + 4u] = safe_finite_f32(b1   * asc * W_sc[r + 4u]);
        }
    }
}

/* ============================================================================
 * 7. Guarded 2-Stage Deterministic Argmax (`tg_size <= 256u`)
 * ============================================================================ */
kernel void gpu_argmax_stage1(
    device const float *logits [[buffer(0)]],
    device float *part_val     [[buffer(1)]],
    device uint *part_idx      [[buffer(2)]],
    constant ArgmaxParams &p   [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]
) {
    if (p.V == 0u || tg_size == 0u || tg_size > 256u || (tg_size & (tg_size - 1u)) != 0u) return;
    threadgroup float sh_v[256];
    threadgroup uint  sh_i[256];
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    uint stride = num_tgs * tg_size;
    for (uint idx = tgid * tg_size + tid; idx < p.V; idx += stride) {
        float v = logits[idx];
        if (!isnan(v) && (v > best_v || (v == best_v && idx < best_i))) { best_v = v; best_i = idx; }
    }
    sh_v[tid] = best_v; sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = sh_v[tid + s]; uint oi = sh_i[tid + s];
            if (oi != 0xFFFFFFFFu && !isnan(ov) &&
                (sh_i[tid] == 0xFFFFFFFFu || ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid]))) {
                sh_v[tid] = ov; sh_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { part_val[tgid] = sh_v[0]; part_idx[tgid] = sh_i[0]; }
}

kernel void gpu_argmax_stage2(
    device const float *part_val [[buffer(0)]],
    device const uint *part_idx  [[buffer(1)]],
    device uint *out_token_id    [[buffer(2)]],
    device float *out_max_logit  [[buffer(3)]],
    constant uint &n_parts       [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]
) {
    if (n_parts == 0u || tg_size == 0u || tg_size > 256u || (tg_size & (tg_size - 1u)) != 0u) return;
    threadgroup float sh_v[256];
    threadgroup uint  sh_i[256];
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < n_parts; i += tg_size) {
        float v = part_val[i];
        uint idx = part_idx[i];
        if (idx != 0xFFFFFFFFu && !isnan(v) &&
            (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && idx < best_i))) {
            best_v = v; best_i = idx;
        }
    }
    sh_v[tid] = best_v; sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = sh_v[tid + s]; uint oi = sh_i[tid + s];
            if (oi != 0xFFFFFFFFu && !isnan(ov) &&
                (sh_i[tid] == 0xFFFFFFFFu || ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid]))) {
                sh_v[tid] = ov; sh_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* Guard all-NaN logits: fall back deterministically to token 0u (never emit 0xFFFFFFFFu >= V) */
    if (tid == 0u) {
        out_token_id[0]  = (sh_i[0] == 0xFFFFFFFFu) ? 0u : sh_i[0];
        out_max_logit[0] = (sh_i[0] == 0xFFFFFFFFu) ? 0.0f : sh_v[0];
    }
}

/* ============================================================================
 * 8. Wave 5 `bitnet_v11` Port: In-Register Near-Bent Signed FWHT (`R = H_128 * D_bent`)
 *    + Per-Head `float`-INT8 KV (`-48.4%` KV DRAM, `head_dim == 128` Guarded,
 *    Pre-Add NaN/Inf Sanitized)
 * ============================================================================ */
static inline float v11_bent_sign(uint d) {
    uint p = ((d & 1u) & ((d >> 3u) & 1u))
           ^ (((d >> 1u) & 1u) & ((d >> 4u) & 1u))
           ^ (((d >> 2u) & 1u) & ((d >> 5u) & 1u))
           ^ (((d >> 6u) & 1u) & (d & 1u));
    return (p != 0u) ? -1.0f : 1.0f;
}

static inline float4 v11_bent_sign4(uint lane) {
    uint d = lane << 2;
    return float4(v11_bent_sign(d), v11_bent_sign(d + 1u),
                  v11_bent_sign(d + 2u), v11_bent_sign(d + 3u));
}

static inline float4 v11_fwht128_in_reg(float4 v, uint lane) {
    /* Pre-add NaN/Inf sanitization guarantees zero poison propagation across butterflies */
    v = safe_finite_f32_4(v);
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float b0 = v.z + v.w, b1 = v.z - v.w;
    v = safe_finite_f32_4(float4(a0 + b0, a1 + b1, a0 - b0, a1 - b1));
    float4 p1  = simd_shuffle_xor(v, 1u);
    v = safe_finite_f32_4(((lane & 1u)  != 0u) ? (p1  - v) : (v + p1));
    float4 p2  = simd_shuffle_xor(v, 2u);
    v = safe_finite_f32_4(((lane & 2u)  != 0u) ? (p2  - v) : (v + p2));
    float4 p4  = simd_shuffle_xor(v, 4u);
    v = safe_finite_f32_4(((lane & 4u)  != 0u) ? (p4  - v) : (v + p4));
    float4 p8  = simd_shuffle_xor(v, 8u);
    v = safe_finite_f32_4(((lane & 8u)  != 0u) ? (p8  - v) : (v + p8));
    float4 p16 = simd_shuffle_xor(v, 16u);
    v = safe_finite_f32_4(((lane & 16u) != 0u) ? (p16 - v) : (v + p16));
    return safe_finite_f32_4(v * 0.08838834764831844f); /* 1 / sqrt(128) */
}

static inline float4 v11_rot128_fwd(float4 v, uint lane) {
    return v11_fwht128_in_reg(safe_finite_f32_4(v) * v11_bent_sign4(lane), lane);
}

static inline float4 v11_rot128_inv(float4 v, uint lane) {
    return v11_fwht128_in_reg(safe_finite_f32_4(v), lane) * v11_bent_sign4(lane);
}

kernel void gpu_rope_update_kv_q8_fwht_v11(
    device float *Q           [[buffer(0)]],
    device const float *K_cur [[buffer(1)]],
    device const float *V_cur [[buffer(2)]],
    device char *K_cache_q8   [[buffer(3)]],
    device char *V_cache_q8   [[buffer(4)]],
    device float *K_scale     [[buffer(5)]],
    device float *V_scale     [[buffer(6)]],
    constant GqaGenParams &p  [[buffer(7)]],
    uint h       [[threadgroup_position_in_grid]],
    uint lane    [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_size != 32u || p.head_dim != 128u || p.n_heads == 0u || p.n_kv_heads == 0u
        || (p.n_heads % p.n_kv_heads) != 0u || p.seq_len == 0u || p.kv_stride < p.seq_len
        || h >= p.n_heads) return;

    uint p0 = 2u * lane, p1 = p0 + 1u;
    float f0 = p.pos_f * precise::pow(10000.0f, precise::divide(-2.0f * float(p0), 128.0f));
    float f1 = p.pos_f * precise::pow(10000.0f, precise::divide(-2.0f * float(p1), 128.0f));
    float c0 = precise::cos(f0), s0 = precise::sin(f0), c1 = precise::cos(f1), s1 = precise::sin(f1);

    uint off = h * 128u + 4u * lane;
    float q0 = safe_finite_f32(Q[off + 0u]), q1 = safe_finite_f32(Q[off + 1u]);
    float q2 = safe_finite_f32(Q[off + 2u]), q3 = safe_finite_f32(Q[off + 3u]);
    Q[off + 0u] = safe_finite_f32(q0 * c0 - q1 * s0);
    Q[off + 1u] = safe_finite_f32(q0 * s0 + q1 * c0);
    Q[off + 2u] = safe_finite_f32(q2 * c1 - q3 * s1);
    Q[off + 3u] = safe_finite_f32(q2 * s1 + q3 * c1);

    if (h < p.n_kv_heads) {
        float k0 = safe_finite_f32(K_cur[off + 0u]), k1 = safe_finite_f32(K_cur[off + 1u]);
        float k2 = safe_finite_f32(K_cur[off + 2u]), k3 = safe_finite_f32(K_cur[off + 3u]);
        float4 kr = safe_finite_f32_4(float4(k0 * c0 - k1 * s0, k0 * s0 + k1 * c0,
                                             k2 * c1 - k3 * s1, k2 * s1 + k3 * c1));
        float4 vv = safe_finite_f32_4(float4(V_cur[off + 0u], V_cur[off + 1u], V_cur[off + 2u], V_cur[off + 3u]));

        float4 kr_rot = safe_finite_f32_4(v11_rot128_fwd(kr, lane));
        float4 vv_rot = safe_finite_f32_4(v11_rot128_fwd(vv, lane));

        float k_mx = simd_max(max(1e-35f, maxabs_f32_4(kr_rot)));
        float v_mx = simd_max(max(1e-35f, maxabs_f32_4(vv_rot)));
        float k_sc = precise::divide(k_mx, 127.0f), v_sc = precise::divide(v_mx, 127.0f);
        float k_inv = safe_finite_f32(precise::divide(127.0f, k_mx));
        float v_inv = safe_finite_f32(precise::divide(127.0f, v_mx));
        size_t pos_idx = (size_t)h * p.kv_stride + (p.seq_len - 1u);
        if (lane == 0u) {
            K_scale[pos_idx] = k_sc;
            V_scale[pos_idx] = v_sc;
        }
        device char4 *kq4 = (device char4 *)(K_cache_q8 + pos_idx * 128u);
        device char4 *vq4 = (device char4 *)(V_cache_q8 + pos_idx * 128u);
        float4 qk = rint(clamp(safe_finite_f32_4(kr_rot * k_inv), -127.0f, 127.0f));
        float4 qv = rint(clamp(safe_finite_f32_4(vv_rot * v_inv), -127.0f, 127.0f));
        kq4[lane] = char4(int(qk.x), int(qk.y), int(qk.z), int(qk.w));
        vq4[lane] = char4(int(qv.x), int(qv.y), int(qv.z), int(qv.w));
    }
}

kernel void gpu_flashdecoding_splitk_gen_v11_q8_fwht_blk4(
    device const float4 *Q4    [[buffer(0)]],
    device const char4 *K4_q8  [[buffer(1)]],
    device const char4 *V4_q8  [[buffer(2)]],
    device const float *K_sc   [[buffer(3)]],
    device const float *V_sc   [[buffer(4)]],
    device float *part_m       [[buffer(5)]],
    device float *part_l       [[buffer(6)]],
    device float4 *part_o4     [[buffer(7)]],
    constant GqaGenParams &p   [[buffer(8)]],
    uint2 tgid      [[threadgroup_position_in_grid]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint sgid       [[simdgroup_index_in_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]],
    uint2 tg_size2  [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x * tg_size2.y;
    if (tg_size < 32u || (tg_size & 31u) != 0u || sgs_per_tg == 0u || p.head_dim != 128u
        || p.n_kv_heads == 0u || p.n_heads == 0u || (p.n_heads % p.n_kv_heads) != 0u
        || p.seq_len == 0u || p.kv_stride < p.seq_len || p.num_splits == 0u) return;

    uint sp = tgid.x * sgs_per_tg + sgid;
    uint kvh = tgid.y;
    if (sp >= p.num_splits || kvh >= p.n_kv_heads) return;

    uint s_start = (sp * p.seq_len) / p.num_splits;
    uint s_end   = ((sp + 1u) * p.seq_len) / p.num_splits;
    uint kv_ratio = p.n_heads / p.n_kv_heads;
    uint ns = p.num_splits;
    const float LOG2E = 1.44269504089f;
    const float LN2   = 0.69314718056f;
    float scale_log2 = precise::divide(LOG2E, precise::sqrt(128.0f));
    device const char4 *kc = K4_q8 + (size_t)kvh * p.kv_stride * 32u;
    device const char4 *vc = V4_q8 + (size_t)kvh * p.kv_stride * 32u;
    device const float *ksc = K_sc + (size_t)kvh * p.kv_stride;
    device const float *vsc = V_sc + (size_t)kvh * p.kv_stride;

    if (kv_ratio == 4u) {
        uint h0 = kvh * 4u;
        float4 q0 = v11_rot128_fwd(Q4[(size_t)(h0 + 0u) * 32u + lane], lane) * scale_log2;
        float4 q1 = v11_rot128_fwd(Q4[(size_t)(h0 + 1u) * 32u + lane], lane) * scale_log2;
        float4 q2 = v11_rot128_fwd(Q4[(size_t)(h0 + 2u) * 32u + lane], lane) * scale_log2;
        float4 q3 = v11_rot128_fwd(Q4[(size_t)(h0 + 3u) * 32u + lane], lane) * scale_log2;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

        uint s = s_start;
        for (; s + 3u < s_end; s += 4u) {
            size_t b = (size_t)s * 32u + lane;
            char4 ck0 = kc[b], ck1 = kc[b + 32u], ck2 = kc[b + 64u], ck3 = kc[b + 96u];
            char4 cv0 = vc[b], cv1 = vc[b + 32u], cv2 = vc[b + 64u], cv3 = vc[b + 96u];
            float ks0 = safe_finite_f32(ksc[s]), ks1 = safe_finite_f32(ksc[s + 1u]), ks2 = safe_finite_f32(ksc[s + 2u]), ks3 = safe_finite_f32(ksc[s + 3u]);
            float vs0 = safe_finite_f32(vsc[s]), vs1 = safe_finite_f32(vsc[s + 1u]), vs2 = safe_finite_f32(vsc[s + 2u]), vs3 = safe_finite_f32(vsc[s + 3u]);

            #define FD_Q8_BLK4_HEAD(QH, MH, LH, OH) do { \
                float s0 = safe_finite_f32(simd_sum(dot(QH, float4(ck0))) * ks0); \
                float s1 = safe_finite_f32(simd_sum(dot(QH, float4(ck1))) * ks1); \
                float s2 = safe_finite_f32(simd_sum(dot(QH, float4(ck2))) * ks2); \
                float s3 = safe_finite_f32(simd_sum(dot(QH, float4(ck3))) * ks3); \
                float nm = max(MH, max(max(s0, s1), max(s2, s3))); \
                float eo = exp2(MH - nm); \
                float w0 = exp2(s0 - nm), w1 = exp2(s1 - nm), w2 = exp2(s2 - nm), w3 = exp2(s3 - nm); \
                LH = LH * eo + (w0 + w1 + w2 + w3); \
                OH = fma(float4(cv3), float4(w3 * vs3), fma(float4(cv2), float4(w2 * vs2), fma(float4(cv1), float4(w1 * vs1), fma(float4(cv0), float4(w0 * vs0), OH * eo)))); \
                MH = nm; \
            } while (0)
            FD_Q8_BLK4_HEAD(q0, m0, l0, o0);
            FD_Q8_BLK4_HEAD(q1, m1, l1, o1);
            FD_Q8_BLK4_HEAD(q2, m2, l2, o2);
            FD_Q8_BLK4_HEAD(q3, m3, l3, o3);
            #undef FD_Q8_BLK4_HEAD
        }
        for (; s < s_end; s++) {
            size_t b = (size_t)s * 32u + lane;
            float4 kv = float4(kc[b]), vv = float4(vc[b]);
            float ks = safe_finite_f32(ksc[s]), vs = safe_finite_f32(vsc[s]);
            #define FD_FWHT_1H(QH, MH, LH, OH) do { \
                float sc = safe_finite_f32(simd_sum(dot(QH, kv)) * ks); \
                float nm = max(MH, sc); float eo = exp2(MH - nm); float ec = exp2(sc - nm); \
                LH = LH * eo + ec; OH = fma(vv, float4(ec * vs), OH * eo); MH = nm; \
            } while (0)
            FD_FWHT_1H(q0, m0, l0, o0); FD_FWHT_1H(q1, m1, l1, o1);
            FD_FWHT_1H(q2, m2, l2, o2); FD_FWHT_1H(q3, m3, l3, o3);
            #undef FD_FWHT_1H
        }
        o0 = v11_rot128_inv(o0, lane);
        o1 = v11_rot128_inv(o1, lane);
        o2 = v11_rot128_inv(o2, lane);
        o3 = v11_rot128_inv(o3, lane);
        if (lane == 0u) {
            part_m[(size_t)(h0+0u)*ns+sp] = m0 * LN2; part_l[(size_t)(h0+0u)*ns+sp] = l0;
            part_m[(size_t)(h0+1u)*ns+sp] = m1 * LN2; part_l[(size_t)(h0+1u)*ns+sp] = l1;
            part_m[(size_t)(h0+2u)*ns+sp] = m2 * LN2; part_l[(size_t)(h0+2u)*ns+sp] = l2;
            part_m[(size_t)(h0+3u)*ns+sp] = m3 * LN2; part_l[(size_t)(h0+3u)*ns+sp] = l3;
        }
        part_o4[((size_t)(h0+0u)*ns+sp)*32u + lane] = o0;
        part_o4[((size_t)(h0+1u)*ns+sp)*32u + lane] = o1;
        part_o4[((size_t)(h0+2u)*ns+sp)*32u + lane] = o2;
        part_o4[((size_t)(h0+3u)*ns+sp)*32u + lane] = o3;
        return;
    }

    for (uint g_q = 0u; g_q < kv_ratio; g_q++) {
        uint h = kvh * kv_ratio + g_q;
        float4 qh = v11_rot128_fwd(Q4[(size_t)h * 32u + lane], lane) * scale_log2;
        float m_cur = -1e30f, l_cur = 0.0f;
        float4 o_cur = float4(0.0f);
        for (uint s = s_start; s < s_end; s++) {
            size_t b = (size_t)s * 32u + lane;
            float ks = safe_finite_f32(ksc[s]), vs = safe_finite_f32(vsc[s]);
            float sc = safe_finite_f32(simd_sum(dot(qh, float4(kc[b]))) * ks);
            float nm = max(m_cur, sc); float eo = exp2(m_cur - nm); float ec = exp2(sc - nm);
            l_cur = l_cur * eo + ec;
            o_cur = fma(float4(vc[b]), float4(ec * vs), o_cur * eo);
            m_cur = nm;
        }
        if (lane == 0u) { part_m[(size_t)h * ns + sp] = m_cur * LN2; part_l[(size_t)h * ns + sp] = l_cur; }
        part_o4[((size_t)h * ns + sp) * 32u + lane] = v11_rot128_inv(o_cur, lane);
    }
}
