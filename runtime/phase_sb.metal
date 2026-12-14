#include <metal_stdlib>
using namespace metal;

struct PhaseSbParams {
    uint N;
    uint W;
    uint P; /* bit-planes for dSB, or K4 for bSB-INT8 */
    uint n_steps;
    uint n_replicas;
    uint seed_lo;
    uint seed_hi;
    float a0;
    float c0;
    float dt;
    float j_scale;
    float damp;
    float x_bias;
    float x_amp;
};

static inline float phase_sb_det_init_u(uint seed_mix, uint replica, uint spin, uint salt) {
    uint x = seed_mix ^ (replica * 0x9E3779B9u) ^ (spin * 0x85EBCA6Bu) ^ salt;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return float(x & 0x00FFFFFFu) * (2.0f / 16777216.0f) - 1.0f;
}

static inline float phase_sb_safe_f32(float v) {
    return isfinite(v) ? v : 0.0f;
}

static inline void phase_sb_clamp_xy(thread float &x, thread float &y) {
    if (!isfinite(x) || !isfinite(y)) {
        x = 0.0f;
        y = 0.0f;
    } else if (x > 1.0f) {
        x = 1.0f;
        y = 0.0f;
    } else if (x < -1.0f) {
        x = -1.0f;
        y = 0.0f;
    }
}

static inline char phase_sb_quant_x_i8(float x) {
    float sx = isfinite(x) ? clamp(x, -1.0f, 1.0f) : 0.0f;
    return char(clamp(int(rint(sx * 127.0f)), -127, 127));
}

kernel void phase_msl_dsb_qubo(
    device const uint *j_planes [[buffer(0)]],
    device const float *h_pad [[buffer(1)]],
    device uint *out_spins [[buffer(2)]],
    constant PhaseSbParams &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (p.N == 0u || p.N > 512u || p.W == 0u || p.W > 16u || p.P < 2u || p.P > 8u) return;
    const uint r_base = tgid * 4u;
    if (r_base >= p.n_replicas) return;
    threadgroup uint s_bits[4][16];

    const uint seed_mix = p.seed_lo ^ p.seed_hi;
    const uint i0 = tid;
    const uint i1 = tid + 256u;
    const bool a0_valid = (i0 < p.N);
    const bool a1_valid = (i1 < p.N);
    const float h0 = a0_valid ? phase_sb_safe_f32(h_pad[i0]) : 0.0f;
    const float h1 = a1_valid ? phase_sb_safe_f32(h_pad[i1]) : 0.0f;

    float x0[4], y0[4], x1[4], y1[4];
    for (uint r = 0u; r < 4u; ++r) {
        uint rep = r_base + r;
        bool rv = (rep < p.n_replicas);
        x0[r] = (rv && a0_valid) ? clamp(p.x_bias + phase_sb_det_init_u(seed_mix, rep, i0, 0x12345678u) * p.x_amp, -1.0f, 1.0f) : 0.0f;
        y0[r] = (rv && a0_valid) ? (phase_sb_det_init_u(seed_mix, rep, i0, 0x9ABCDEF0u) * 0.1f) : 0.0f;
        x1[r] = (rv && a1_valid) ? clamp(p.x_bias + phase_sb_det_init_u(seed_mix, rep, i1, 0x12345678u) * p.x_amp, -1.0f, 1.0f) : 0.0f;
        y1[r] = (rv && a1_valid) ? (phase_sb_det_init_u(seed_mix, rep, i1, 0x9ABCDEF0u) * 0.1f) : 0.0f;
        uint w0 = uint(simd_vote::vote_t(simd_ballot(rv && a0_valid && (x0[r] >= 0.0f))));
        uint w1 = uint(simd_vote::vote_t(simd_ballot(rv && a1_valid && (x1[r] >= 0.0f))));
        if (simd_lane == 0u) {
            if (simd_gid < p.W) s_bits[r][simd_gid] = w0;
            if (8u + simd_gid < p.W) s_bits[r][8u + simd_gid] = w1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint W = p.W;
    const uint P = p.P;
    const int N_pad = int(W * 32u);
    const float c0_dt = p.c0 * p.dt;
    const float a0_dt = p.a0 * p.dt;
    const float damp = p.damp;
    const float inv_steps = (p.n_steps > 1u) ? (1.0f / float(p.n_steps - 1u)) : 1.0f;
    const uint rb0 = simd_gid;
    const uint rb1 = 8u + simd_gid;

    for (uint step = 0u; step < p.n_steps; ++step) {
        const float a_t = (p.n_steps > 1u) ? (p.a0 * (float(step) * inv_steps)) : p.a0;
        const float neg_da_dt = -(p.a0 - a_t) * p.dt;

        int base_acc0 = N_pad - int(simd_sum((simd_lane < W) ? popcount(s_bits[0][simd_lane]) : 0u));
        int base_acc1 = N_pad - int(simd_sum((simd_lane < W) ? popcount(s_bits[1][simd_lane]) : 0u));
        int base_acc2 = N_pad - int(simd_sum((simd_lane < W) ? popcount(s_bits[2][simd_lane]) : 0u));
        int base_acc3 = N_pad - int(simd_sum((simd_lane < W) ? popcount(s_bits[3][simd_lane]) : 0u));

        if (a0_valid) {
            int acc0 = base_acc0, acc1 = base_acc1, acc2 = base_acc2, acc3 = base_acc3;
            for (uint pl = 0u; pl < P; ++pl) {
                const uint base_off = (rb0 * P + pl) * W * 32u + simd_lane;
                uint xs0 = 0u, xs1 = 0u, xs2 = 0u, xs3 = 0u;
                for (uint w = 0u; w < W; ++w) {
                    uint jw = j_planes[base_off + w * 32u];
                    xs0 += popcount(~(jw ^ s_bits[0][w]));
                    xs1 += popcount(~(jw ^ s_bits[1][w]));
                    xs2 += popcount(~(jw ^ s_bits[2][w]));
                    xs3 += popcount(~(jw ^ s_bits[3][w]));
                }
                int t0 = int(xs0 << pl), t1 = int(xs1 << pl), t2 = int(xs2 << pl), t3 = int(xs3 << pl);
                if (pl + 1u == P) {
                    acc0 -= t0; acc1 -= t1; acc2 -= t2; acc3 -= t3;
                } else {
                    acc0 += t0; acc1 += t1; acc2 += t2; acc3 += t3;
                }
            }
            int accs[4] = { acc0, acc1, acc2, acc3 };
            for (uint r = 0u; r < 4u; ++r) {
                float f = fma(float(accs[r]), p.j_scale, h0);
                y0[r] = fma(f, c0_dt, fma(x0[r], neg_da_dt, y0[r] * damp));
                x0[r] = fma(y0[r], a0_dt, x0[r]);
                phase_sb_clamp_xy(x0[r], y0[r]);
            }
        }

        if (a1_valid) {
            int acc0 = base_acc0, acc1 = base_acc1, acc2 = base_acc2, acc3 = base_acc3;
            for (uint pl = 0u; pl < P; ++pl) {
                const uint base_off = (rb1 * P + pl) * W * 32u + simd_lane;
                uint xs0 = 0u, xs1 = 0u, xs2 = 0u, xs3 = 0u;
                for (uint w = 0u; w < W; ++w) {
                    uint jw = j_planes[base_off + w * 32u];
                    xs0 += popcount(~(jw ^ s_bits[0][w]));
                    xs1 += popcount(~(jw ^ s_bits[1][w]));
                    xs2 += popcount(~(jw ^ s_bits[2][w]));
                    xs3 += popcount(~(jw ^ s_bits[3][w]));
                }
                int t0 = int(xs0 << pl), t1 = int(xs1 << pl), t2 = int(xs2 << pl), t3 = int(xs3 << pl);
                if (pl + 1u == P) {
                    acc0 -= t0; acc1 -= t1; acc2 -= t2; acc3 -= t3;
                } else {
                    acc0 += t0; acc1 += t1; acc2 += t2; acc3 += t3;
                }
            }
            int accs[4] = { acc0, acc1, acc2, acc3 };
            for (uint r = 0u; r < 4u; ++r) {
                float f = fma(float(accs[r]), p.j_scale, h1);
                y1[r] = fma(f, c0_dt, fma(x1[r], neg_da_dt, y1[r] * damp));
                x1[r] = fma(y1[r], a0_dt, x1[r]);
                phase_sb_clamp_xy(x1[r], y1[r]);
            }
        }

        uint nw0[4], nw1[4];
        for (uint r = 0u; r < 4u; ++r) {
            bool rv = (r_base + r < p.n_replicas);
            nw0[r] = uint(simd_vote::vote_t(simd_ballot(rv && a0_valid && (x0[r] >= 0.0f))));
            nw1[r] = uint(simd_vote::vote_t(simd_ballot(rv && a1_valid && (x1[r] >= 0.0f))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane == 0u) {
            for (uint r = 0u; r < 4u; ++r) {
                if (simd_gid < W) s_bits[r][simd_gid] = nw0[r];
                if (8u + simd_gid < W) s_bits[r][8u + simd_gid] = nw1[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < W) {
        for (uint r = 0u; r < 4u; ++r) {
            uint rep = r_base + r;
            if (rep < p.n_replicas) {
                out_spins[rep * W + tid] = s_bits[r][tid];
            }
        }
    }
}

kernel void phase_msl_dsb_qubo_2r(
    device const uint *j_planes [[buffer(0)]],
    device const float *h_pad [[buffer(1)]],
    device uint *out_spins [[buffer(2)]],
    constant PhaseSbParams &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (p.N == 0u || p.N > 512u || p.W == 0u || p.W > 16u || p.P < 2u || p.P > 8u) return;
    const uint r_base = tgid * 2u;
    if (r_base >= p.n_replicas) return;
    threadgroup uint s_bits[2][16];

    const uint seed_mix = p.seed_lo ^ p.seed_hi;
    const uint i0 = tid;
    const uint i1 = tid + 256u;
    const bool a0_valid = (i0 < p.N);
    const bool a1_valid = (i1 < p.N);
    const float h0 = a0_valid ? phase_sb_safe_f32(h_pad[i0]) : 0.0f;
    const float h1 = a1_valid ? phase_sb_safe_f32(h_pad[i1]) : 0.0f;

    float x0[2], y0[2], x1[2], y1[2];
    for (uint r = 0u; r < 2u; ++r) {
        uint rep = r_base + r;
        bool rv = (rep < p.n_replicas);
        x0[r] = (rv && a0_valid) ? clamp(p.x_bias + phase_sb_det_init_u(seed_mix, rep, i0, 0x12345678u) * p.x_amp, -1.0f, 1.0f) : 0.0f;
        y0[r] = (rv && a0_valid) ? (phase_sb_det_init_u(seed_mix, rep, i0, 0x9ABCDEF0u) * 0.1f) : 0.0f;
        x1[r] = (rv && a1_valid) ? clamp(p.x_bias + phase_sb_det_init_u(seed_mix, rep, i1, 0x12345678u) * p.x_amp, -1.0f, 1.0f) : 0.0f;
        y1[r] = (rv && a1_valid) ? (phase_sb_det_init_u(seed_mix, rep, i1, 0x9ABCDEF0u) * 0.1f) : 0.0f;
        uint w0 = uint(simd_vote::vote_t(simd_ballot(rv && a0_valid && (x0[r] >= 0.0f))));
        uint w1 = uint(simd_vote::vote_t(simd_ballot(rv && a1_valid && (x1[r] >= 0.0f))));
        if (simd_lane == 0u) {
            if (simd_gid < p.W) s_bits[r][simd_gid] = w0;
            if (8u + simd_gid < p.W) s_bits[r][8u + simd_gid] = w1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint W = p.W;
    const uint P = p.P;
    const int N_pad = int(W * 32u);
    const float c0_dt = p.c0 * p.dt;
    const float a0_dt = p.a0 * p.dt;
    const float damp = p.damp;
    const float inv_steps = (p.n_steps > 1u) ? (1.0f / float(p.n_steps - 1u)) : 1.0f;
    const uint rb0 = simd_gid;
    const uint rb1 = 8u + simd_gid;

    for (uint step = 0u; step < p.n_steps; ++step) {
        const float a_t = (p.n_steps > 1u) ? (p.a0 * (float(step) * inv_steps)) : p.a0;
        const float neg_da_dt = -(p.a0 - a_t) * p.dt;

        int base_acc0 = N_pad - int(simd_sum((simd_lane < W) ? popcount(s_bits[0][simd_lane]) : 0u));
        int base_acc1 = N_pad - int(simd_sum((simd_lane < W) ? popcount(s_bits[1][simd_lane]) : 0u));

        if (a0_valid) {
            int acc0 = base_acc0, acc1 = base_acc1;
            for (uint pl = 0u; pl < P; ++pl) {
                const uint base_off = (rb0 * P + pl) * W * 32u + simd_lane;
                uint xs0 = 0u, xs1 = 0u;
                for (uint w = 0u; w < W; ++w) {
                    uint jw = j_planes[base_off + w * 32u];
                    xs0 += popcount(~(jw ^ s_bits[0][w]));
                    xs1 += popcount(~(jw ^ s_bits[1][w]));
                }
                int t0 = int(xs0 << pl), t1 = int(xs1 << pl);
                if (pl + 1u == P) { acc0 -= t0; acc1 -= t1; } else { acc0 += t0; acc1 += t1; }
            }
            int accs[2] = { acc0, acc1 };
            for (uint r = 0u; r < 2u; ++r) {
                float f = fma(float(accs[r]), p.j_scale, h0);
                y0[r] = fma(f, c0_dt, fma(x0[r], neg_da_dt, y0[r] * damp));
                x0[r] = fma(y0[r], a0_dt, x0[r]);
                phase_sb_clamp_xy(x0[r], y0[r]);
            }
        }

        if (a1_valid) {
            int acc0 = base_acc0, acc1 = base_acc1;
            for (uint pl = 0u; pl < P; ++pl) {
                const uint base_off = (rb1 * P + pl) * W * 32u + simd_lane;
                uint xs0 = 0u, xs1 = 0u;
                for (uint w = 0u; w < W; ++w) {
                    uint jw = j_planes[base_off + w * 32u];
                    xs0 += popcount(~(jw ^ s_bits[0][w]));
                    xs1 += popcount(~(jw ^ s_bits[1][w]));
                }
                int t0 = int(xs0 << pl), t1 = int(xs1 << pl);
                if (pl + 1u == P) { acc0 -= t0; acc1 -= t1; } else { acc0 += t0; acc1 += t1; }
            }
            int accs[2] = { acc0, acc1 };
            for (uint r = 0u; r < 2u; ++r) {
                float f = fma(float(accs[r]), p.j_scale, h1);
                y1[r] = fma(f, c0_dt, fma(x1[r], neg_da_dt, y1[r] * damp));
                x1[r] = fma(y1[r], a0_dt, x1[r]);
                phase_sb_clamp_xy(x1[r], y1[r]);
            }
        }

        uint nw0[2], nw1[2];
        for (uint r = 0u; r < 2u; ++r) {
            bool rv = (r_base + r < p.n_replicas);
            nw0[r] = uint(simd_vote::vote_t(simd_ballot(rv && a0_valid && (x0[r] >= 0.0f))));
            nw1[r] = uint(simd_vote::vote_t(simd_ballot(rv && a1_valid && (x1[r] >= 0.0f))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane == 0u) {
            for (uint r = 0u; r < 2u; ++r) {
                if (simd_gid < W) s_bits[r][simd_gid] = nw0[r];
                if (8u + simd_gid < W) s_bits[r][8u + simd_gid] = nw1[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < W) {
        for (uint r = 0u; r < 2u; ++r) {
            uint rep = r_base + r;
            if (rep < p.n_replicas) out_spins[rep * W + tid] = s_bits[r][tid];
        }
    }
}

kernel void phase_msl_bsb_i8_qubo(
    device const char4 *j_i8_4 [[buffer(0)]],
    device const float *h_pad [[buffer(1)]],
    device uint *out_spins [[buffer(2)]],
    constant PhaseSbParams &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (p.N == 0u || p.N > 512u || p.W == 0u || p.W > 16u || p.P == 0u || p.P > 128u) return;
    const uint r_base = tgid * 2u;
    if (r_base >= p.n_replicas) return;
    threadgroup char x_q[2][512];

    const uint seed_mix = p.seed_lo ^ p.seed_hi;
    const uint i0 = tid;
    const uint i1 = tid + 256u;
    const bool a0_valid = (i0 < p.N);
    const bool a1_valid = (i1 < p.N);
    const float h0 = a0_valid ? phase_sb_safe_f32(h_pad[i0]) : 0.0f;
    const float h1 = a1_valid ? phase_sb_safe_f32(h_pad[i1]) : 0.0f;

    float x0[2], y0[2], x1[2], y1[2];
    for (uint r = 0u; r < 2u; ++r) {
        uint rep = r_base + r;
        bool rv = (rep < p.n_replicas);
        x0[r] = (rv && a0_valid) ? clamp(p.x_bias + phase_sb_det_init_u(seed_mix, rep, i0, 0x12345678u) * p.x_amp, -1.0f, 1.0f) : 0.0f;
        y0[r] = (rv && a0_valid) ? (phase_sb_det_init_u(seed_mix, rep, i0, 0x9ABCDEF0u) * 0.1f) : 0.0f;
        x1[r] = (rv && a1_valid) ? clamp(p.x_bias + phase_sb_det_init_u(seed_mix, rep, i1, 0x12345678u) * p.x_amp, -1.0f, 1.0f) : 0.0f;
        y1[r] = (rv && a1_valid) ? (phase_sb_det_init_u(seed_mix, rep, i1, 0x9ABCDEF0u) * 0.1f) : 0.0f;
        x_q[r][i0] = a0_valid ? phase_sb_quant_x_i8(x0[r]) : char(0);
        x_q[r][i1] = a1_valid ? phase_sb_quant_x_i8(x1[r]) : char(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint W = p.W;
    const uint K4 = p.P;
    const float c0_dt = p.c0 * p.dt;
    const float a0_dt = p.a0 * p.dt;
    const float f_scale = p.j_scale * (1.0f / 127.0f);
    const float damp = p.damp;
    const float inv_steps = (p.n_steps > 1u) ? (1.0f / float(p.n_steps - 1u)) : 1.0f;
    const uint j_base0 = simd_gid * K4 * 32u + simd_lane;
    const uint j_base1 = (8u + simd_gid) * K4 * 32u + simd_lane;

    for (uint step = 0u; step < p.n_steps; ++step) {
        const float a_t = (p.n_steps > 1u) ? (p.a0 * (float(step) * inv_steps)) : p.a0;
        const float neg_da_dt = -(p.a0 - a_t) * p.dt;

        if (a0_valid) {
            int acc0 = 0, acc1 = 0;
            for (uint k4 = 0u; k4 < K4; ++k4) {
                char4 jv = j_i8_4[j_base0 + k4 * 32u];
                uint b = k4 * 4u;
                acc0 += int(jv.x) * int(x_q[0][b]) + int(jv.y) * int(x_q[0][b + 1u])
                      + int(jv.z) * int(x_q[0][b + 2u]) + int(jv.w) * int(x_q[0][b + 3u]);
                acc1 += int(jv.x) * int(x_q[1][b]) + int(jv.y) * int(x_q[1][b + 1u])
                      + int(jv.z) * int(x_q[1][b + 2u]) + int(jv.w) * int(x_q[1][b + 3u]);
            }
            int accs[2] = { acc0, acc1 };
            for (uint r = 0u; r < 2u; ++r) {
                float f = fma(float(accs[r]), f_scale, h0);
                y0[r] = fma(f, c0_dt, fma(x0[r], neg_da_dt, y0[r] * damp));
                x0[r] = fma(y0[r], a0_dt, x0[r]);
                phase_sb_clamp_xy(x0[r], y0[r]);
            }
        }
        if (a1_valid) {
            int acc0 = 0, acc1 = 0;
            for (uint k4 = 0u; k4 < K4; ++k4) {
                char4 jv = j_i8_4[j_base1 + k4 * 32u];
                uint b = k4 * 4u;
                acc0 += int(jv.x) * int(x_q[0][b]) + int(jv.y) * int(x_q[0][b + 1u])
                      + int(jv.z) * int(x_q[0][b + 2u]) + int(jv.w) * int(x_q[0][b + 3u]);
                acc1 += int(jv.x) * int(x_q[1][b]) + int(jv.y) * int(x_q[1][b + 1u])
                      + int(jv.z) * int(x_q[1][b + 2u]) + int(jv.w) * int(x_q[1][b + 3u]);
            }
            int accs[2] = { acc0, acc1 };
            for (uint r = 0u; r < 2u; ++r) {
                float f = fma(float(accs[r]), f_scale, h1);
                y1[r] = fma(f, c0_dt, fma(x1[r], neg_da_dt, y1[r] * damp));
                x1[r] = fma(y1[r], a0_dt, x1[r]);
                phase_sb_clamp_xy(x1[r], y1[r]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 2u; ++r) {
            if (a0_valid) x_q[r][i0] = phase_sb_quant_x_i8(x0[r]);
            if (a1_valid) x_q[r][i1] = phase_sb_quant_x_i8(x1[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 2u; ++r) {
        uint rep = r_base + r;
        bool rv = (rep < p.n_replicas);
        uint w0 = uint(simd_vote::vote_t(simd_ballot(rv && a0_valid && (x0[r] >= 0.0f))));
        uint w1 = uint(simd_vote::vote_t(simd_ballot(rv && a1_valid && (x1[r] >= 0.0f))));
        if (simd_lane == 0u && rv) {
            if (simd_gid < W) out_spins[rep * W + simd_gid] = w0;
            if (8u + simd_gid < W) out_spins[rep * W + 8u + simd_gid] = w1;
        }
    }
}
