#include <metal_stdlib>
using namespace metal;

kernel void phase_kernel_saxpy_relu_l2(
    device const float *x [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant float &alpha [[buffer(3)]],
    constant float &neg_slope [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    device atomic_float *l2_out [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    float v = 0.0f;
    if (gid < n) {
        float raw = fma(alpha, x[gid], b[gid]);
        v = (raw > 0.0f) ? raw : (neg_slope * raw);
        y[gid] = v;
    }
    float sq = v * v;
    float sg_sum = simd_sum(sq);
    threadgroup float scratch[32];
    if (tid == 0) {
        scratch[sid] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tcount + 31u) / 32u;
    if (sid == 0 && tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < n_sg; ++s) {
            total += scratch[s];
        }
        atomic_fetch_add_explicit(l2_out, total, memory_order_relaxed);
    }
}

kernel void phase_kernel_rmsnorm_hsilu(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &cols [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    device const float *xr = x + row * cols;
    device float *yr = y + row * cols;

    float local_ss = 0.0f;
    for (uint c = tid; c < cols; c += tcount) {
        float v = xr[c];
        local_ss = fma(v, v, local_ss);
    }
    float sg_ss = simd_sum(local_ss);
    threadgroup float scratch[32];
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0) {
        scratch[sg] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tcount + 31u) / 32u;
    threadgroup float inv_rms_shared = 0.0f;
    if (tid == 0) {
        float ss = 0.0f;
        for (uint s = 0; s < n_sg; ++s) {
            ss += scratch[s];
        }
        inv_rms_shared = rsqrt(ss / float(cols) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = inv_rms_shared;

    for (uint c = tid; c < cols; c += tcount) {
        float h = xr[c] * inv_rms * w[c];
        float g = clamp((h + 3.0f) * (1.0f / 6.0f), 0.0f, 1.0f);
        yr[c] = h * g;
    }
}

kernel void phase_kernel_stencil_2d_5pt(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &h [[buffer(2)]],
    constant uint &w [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;
    if (gid.x == 0 || gid.y == 0 || gid.x + 1 == w || gid.y + 1 == h) {
        dst[idx] = src[idx];
        return;
    }
    float center = src[idx];
    float nbr = src[idx - w] + src[idx + w] + src[idx - 1] + src[idx + 1];
    dst[idx] = fma(0.5f, center, 0.125f * nbr);
}

// Fused BitNet b1.58 per-row absmean quantization: FP32 -> int8 [-127, 127]
kernel void phase_fused_absmean_quant_i8(
    device const float* x       [[buffer(0)]],
    device char*        q       [[buffer(1)]],
    device float*       scales  [[buffer(2)]],
    constant uint&      cols    [[buffer(3)]],
    uint2               gid     [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint base = row * cols;
    threadgroup float sg_abs[8];
    uint tid = gid.x % 256u;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    float local_sum = 0.0f;
    for (uint c = tid; c < cols; c += 256u) {
        float v = x[base + c];
        if (isfinite(v)) local_sum += fabs(v);
    }
    float sg_sum = simd_sum(local_sum);
    if (lane == 0u) sg_abs[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float total_abs_shared = 0.0f;
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += sg_abs[s];
        total_abs_shared = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean_abs = (cols > 0u) ? (total_abs_shared / float(cols)) : 0.0f;
    float scale = (mean_abs > 1e-6f) ? (127.0f / mean_abs) : 0.0f;
    if (tid == 0u) scales[row] = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (uint c = tid; c < cols; c += 256u) {
        float v = x[base + c];
        float s = isfinite(v) ? clamp(rint(v * scale), -127.0f, 127.0f) : 0.0f;
        q[base + c] = char(s);
    }
}

// 1-pass online softmax FlashDecoding for INT8-compressed MLA latent KV cache.
// One threadgroup per head; keeps O(1) sequence scratch (q_abs + o_lat in threadgroup).
// Expects pre-scaled q_abs[L] and q_rope_sc[R] (* 1/sqrt(D+R)).
kernel void phase_fused_mla_decode_i8(
    device const char*  kv_q      [[buffer(0)]], // [seq_len, L + R] int8
    device const float* kv_scale  [[buffer(1)]], // [seq_len] fp32
    device const float* q_abs     [[buffer(2)]], // [H, L] fp32 pre-scaled
    device const float* q_rope_sc [[buffer(3)]], // [H, R] fp32 pre-scaled
    device float*       o_lat_out [[buffer(4)]], // [H, L] fp32 latent output
    constant uint&      seq_len   [[buffer(5)]],
    constant uint&      L         [[buffer(6)]],
    constant uint&      R         [[buffer(7)]],
    uint head                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tcount                   [[threads_per_threadgroup]]
) {
    uint stride = L + R;
    device const float* qh_l = q_abs + head * L;
    device const float* qh_r = q_rope_sc + head * R;
    device float* oh_l = o_lat_out + head * L;

    threadgroup float scratch[32];
    threadgroup float max_s_shared = -INFINITY;
    threadgroup float sum_e_shared = 0.0f;
    threadgroup float alpha_shared = 0.0f;
    threadgroup float w_shared = 0.0f;

    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint n_sg = (tcount + 31u) / 32u;

    for (uint l = tid; l < L; l += tcount) {
        oh_l[l] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint t = 0u; t < seq_len; ++t) {
        device const char* row = kv_q + t * stride;
        float local_dot = 0.0f;
        for (uint l = tid; l < L; l += tcount) {
            local_dot = fma(qh_l[l], float(row[l]), local_dot);
        }
        for (uint r = tid; r < R; r += tcount) {
            local_dot = fma(qh_r[r], float(row[L + r]), local_dot);
        }
        float sg_dot = simd_sum(local_dot);
        if (lane == 0u) scratch[sg] = sg_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < n_sg; ++s) total += scratch[s];
            float sc = kv_scale[t];
            float s_val = total * sc;
            if (s_val > max_s_shared) {
                float alpha = (t == 0u) ? 0.0f : exp(max_s_shared - s_val);
                max_s_shared = s_val;
                sum_e_shared = sum_e_shared * alpha + 1.0f;
                alpha_shared = alpha;
                w_shared = sc;
            } else {
                float w = exp(s_val - max_s_shared);
                sum_e_shared += w;
                alpha_shared = 1.0f;
                w_shared = w * sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float a = alpha_shared;
        float ws = w_shared;
        for (uint l = tid; l < L; l += tcount) {
            oh_l[l] = fma(ws, float(row[l]), oh_l[l] * a);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    float inv_sum = (sum_e_shared > 0.0f) ? (1.0f / sum_e_shared) : 0.0f;
    for (uint l = tid; l < L; l += tcount) {
        oh_l[l] *= inv_sum;
    }
}

/*
 * Fused zero-exp Hard-SwiGLU Forward + Backward (single unified-memory pass).
 *   h(g)  = clamp((g + 3.0) * (1.0/6.0), 0.0, 1.0)
 *   h'(g) = (g > -3.0 && g < 3.0) ? (1.0/6.0) : 0.0
 *   y[i]     = (g * h) * u
 *   dgate[i] = dy * u * (h + g * h')
 *   dup[i]   = dy * (g * h)
 * Zero exp(), zero branch divergence (select/clamp), 100% deterministic.
 */
kernel void phase_fused_hswiglu_fwd_bwd(
    device const float* gate  [[buffer(0)]],
    device const float* up    [[buffer(1)]],
    device const float* dy    [[buffer(2)]],
    device float*       y     [[buffer(3)]],
    device float*       dgate [[buffer(4)]],
    device float*       dup   [[buffer(5)]],
    constant uint&      n     [[buffer(6)]],
    uint                gid   [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    constexpr float inv6 = 1.0f / 6.0f;
    float g = gate[gid];
    float u = up[gid];
    float d = dy[gid];
    float h = clamp((g + 3.0f) * inv6, 0.0f, 1.0f);
    float dh = ((g > -3.0f) && (g < 3.0f)) ? inv6 : 0.0f;
    float gh = g * h;
    y[gid]     = gh * u;
    dup[gid]   = d * gh;
    dgate[gid] = d * u * (h + g * dh);
}
