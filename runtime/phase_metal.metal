#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct PhaseGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
    uint32_t apply_relu;
};

struct PhaseReduceParams {
    uint32_t count;
};

struct PhaseEcsParams {
    uint32_t count;
    float dt;
    float damping;
    float gravity;
};

constant uint AS_BUF_STRIDE = 32u * 20u; /* 640 floats per half-buffer; 2x = 1280 floats */

/*
 * 32x32 Double-Buffered simdgroup_matrix SGEMM (2x2 accumulators per simdgroup,
 * 4 simdgroups = 128 threads/TG, 9.5 KiB threadgroup memory <= 10 KiB -> 0 register spills).
 * Supports arbitrary M, N, K (including K == 0, near-UINT32_MAX dims, and edge tiles)
 * and optional fused Bias + ReLU epilogue.
 */
static inline void db32_load_a(
    device const float *A,
    threadgroup float *dst,
    ulong M,
    ulong K,
    ulong row0,
    ulong k0,
    uint tid,
    bool fast_tile
) {
    const uint a_r = tid >> 2;
    const uint a_c = (tid & 3u) * 4u;
    if (fast_tile) {
        *(threadgroup float4 *)(dst + a_r * 20u + a_c) =
            *(device const float4 *)(A + (row0 + (ulong)a_r) * K + k0 + (ulong)a_c);
    } else {
        const ulong gr = row0 + (ulong)a_r;
        const ulong gc = k0 + (ulong)a_c;
        threadgroup float *out = dst + a_r * 20u + a_c;
        if (gr < M) {
            device const float *src = A + gr * K + gc;
            out[0] = (gc + 0ul < K) ? src[0] : 0.0f;
            out[1] = (gc + 1ul < K) ? src[1] : 0.0f;
            out[2] = (gc + 2ul < K) ? src[2] : 0.0f;
            out[3] = (gc + 3ul < K) ? src[3] : 0.0f;
        } else {
            out[0] = 0.0f;
            out[1] = 0.0f;
            out[2] = 0.0f;
            out[3] = 0.0f;
        }
    }
}

static inline void db32_load_b(
    device const float *B,
    threadgroup float *dst,
    ulong K,
    ulong N,
    ulong k0,
    ulong col0,
    uint tid,
    bool fast_tile
) {
    const uint b_r = tid >> 3;
    const uint b_c = (tid & 7u) * 4u;
    if (fast_tile) {
        *(threadgroup float4 *)(dst + b_r * 36u + b_c) =
            *(device const float4 *)(B + (k0 + (ulong)b_r) * N + col0 + (ulong)b_c);
    } else {
        const ulong gr = k0 + (ulong)b_r;
        const ulong gc = col0 + (ulong)b_c;
        threadgroup float *out = dst + b_r * 36u + b_c;
        if (gr < K) {
            device const float *src = B + gr * N + gc;
            out[0] = (gc + 0ul < N) ? src[0] : 0.0f;
            out[1] = (gc + 1ul < N) ? src[1] : 0.0f;
            out[2] = (gc + 2ul < N) ? src[2] : 0.0f;
            out[3] = (gc + 3ul < N) ? src[3] : 0.0f;
        } else {
            out[0] = 0.0f;
            out[1] = 0.0f;
            out[2] = 0.0f;
            out[3] = 0.0f;
        }
    }
}

static inline void db32_gemm_core(
    device const float *A,
    device const float *B,
    device float *C,
    device const float *bias,
    constant PhaseGemmParams &p,
    threadgroup float *As_flat,
    threadgroup float (*Bs)[16 * 36],
    uint2 tgid,
    uint tid,
    uint sgid,
    bool use_epilogue
) {
    const ulong M = (ulong)p.M;
    const ulong N = (ulong)p.N;
    const ulong K = (ulong)p.K;
    const ulong row0 = (ulong)tgid.y * 32ul;
    const ulong col0 = (ulong)tgid.x * 32ul;
    if (row0 >= M || col0 >= N) {
        return;
    }

    const uint sg_r = (sgid >> 1) * 16u;
    const uint sg_c = (sgid & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool full_row = (row0 + 32ul <= M);
    const bool full_col = (col0 + 32ul <= N);
    const bool fast_k16 = full_row && full_col && ((K & 15ul) == 0ul) && ((N & 3ul) == 0ul);

    if (fast_k16 && K > 0ul) {
        const uint a_r = tid >> 2;
        const uint a_c = (tid & 3u) * 4u;
        const uint b_r = tid >> 3;
        const uint b_c = (tid & 7u) * 4u;
        *(threadgroup float4 *)(As_flat + a_r * 20u + a_c) =
            *(device const float4 *)(A + (row0 + (ulong)a_r) * K + (ulong)a_c);
        *(threadgroup float4 *)&Bs[0][b_r * 36u + b_c] =
            *(device const float4 *)(B + (ulong)b_r * N + col0 + (ulong)b_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint buf = 0u;
        for (ulong k0 = 0ul; k0 < K; k0 += 16ul) {
            ulong nk = k0 + 16ul;
            uint nb = buf ^ 1u;
            threadgroup float *as_cur = As_flat + buf * AS_BUF_STRIDE;
            threadgroup float *as_nxt = As_flat + nb * AS_BUF_STRIDE;
            if (nk < K) {
                *(threadgroup float4 *)(as_nxt + a_r * 20u + a_c) =
                    *(device const float4 *)(A + (row0 + (ulong)a_r) * K + nk + (ulong)a_c);
                *(threadgroup float4 *)&Bs[nb][b_r * 36u + b_c] =
                    *(device const float4 *)(B + (nk + (ulong)b_r) * N + col0 + (ulong)b_c);
            }
            for (uint ks = 0u; ks < 16u; ks += 8u) {
                simdgroup_float8x8 ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, as_cur + (sg_r + 0u) * 20u + ks, 20);
                simdgroup_load(ma1, as_cur + (sg_r + 8u) * 20u + ks, 20);
                simdgroup_load(mb0, &Bs[buf][ks * 36u + sg_c + 0u], 36);
                simdgroup_load(mb1, &Bs[buf][ks * 36u + sg_c + 8u], 36);
                simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nb;
        }
    } else if (K > 0ul) {
        const bool aligned_a = full_row && ((K & 3ul) == 0ul);
        const bool aligned_b = full_col && ((N & 3ul) == 0ul);
        db32_load_a(A, As_flat, M, K, row0, 0ul, tid, aligned_a && (16ul <= K));
        db32_load_b(B, &Bs[0][0], K, N, 0ul, col0, tid, aligned_b && (16ul <= K));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint buf = 0u;
        for (ulong k0 = 0ul; k0 < K; k0 += 16ul) {
            ulong nk = k0 + 16ul;
            uint nb = buf ^ 1u;
            threadgroup float *as_cur = As_flat + buf * AS_BUF_STRIDE;
            threadgroup float *as_nxt = As_flat + nb * AS_BUF_STRIDE;
            if (nk < K) {
                bool full_k = (nk + 16ul <= K);
                db32_load_a(A, as_nxt, M, K, row0, nk, tid, aligned_a && full_k);
                db32_load_b(B, &Bs[nb][0], K, N, nk, col0, tid, aligned_b && full_k);
            }
            for (uint ks = 0u; ks < 16u; ks += 8u) {
                simdgroup_float8x8 ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, as_cur + (sg_r + 0u) * 20u + ks, 20);
                simdgroup_load(ma1, as_cur + (sg_r + 8u) * 20u + ks, 20);
                simdgroup_load(mb0, &Bs[buf][ks * 36u + sg_c + 0u], 36);
                simdgroup_load(mb1, &Bs[buf][ks * 36u + sg_c + 8u], 36);
                simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nb;
        }
    }

    if (full_row && full_col && !use_epilogue) {
        simdgroup_store(acc[0][0], C + (row0 + (ulong)sg_r + 0ul) * N + col0 + (ulong)sg_c + 0ul, N);
        simdgroup_store(acc[0][1], C + (row0 + (ulong)sg_r + 0ul) * N + col0 + (ulong)sg_c + 8ul, N);
        simdgroup_store(acc[1][0], C + (row0 + (ulong)sg_r + 8ul) * N + col0 + (ulong)sg_c + 0ul, N);
        simdgroup_store(acc[1][1], C + (row0 + (ulong)sg_r + 8ul) * N + col0 + (ulong)sg_c + 8ul, N);
    } else {
        /* Safe flat staging inside As_flat[0..1024) within 1280-float allocation */
        threadgroup float *C_tg = As_flat;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc[0][0], C_tg + (sg_r + 0u) * 32u + sg_c + 0u, 32);
        simdgroup_store(acc[0][1], C_tg + (sg_r + 0u) * 32u + sg_c + 8u, 32);
        simdgroup_store(acc[1][0], C_tg + (sg_r + 8u) * 32u + sg_c + 0u, 32);
        simdgroup_store(acc[1][1], C_tg + (sg_r + 8u) * 32u + sg_c + 8u, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            ulong gr = row0 + (ulong)r;
            ulong gc = col0 + (ulong)c;
            if (gr < M && gc < N) {
                float v = C_tg[idx];
                if (use_epilogue) {
                    if (p.has_bias != 0u) {
                        v += bias[gc];
                    }
                    if (p.apply_relu != 0u && v < 0.0f) {
                        v = 0.0f;
                    }
                }
                C[gr * N + gc] = v;
            }
        }
    }
}

kernel void sgemm_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant PhaseGemmParams &params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As_flat[2u * AS_BUF_STRIDE];
    threadgroup float Bs[2][16 * 36];
    db32_gemm_core(A, B, C, nullptr, params, As_flat, Bs, tgid, tid, sgid, false);
}

kernel void sgemm_bias_relu_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    constant PhaseGemmParams &params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As_flat[2u * AS_BUF_STRIDE];
    threadgroup float Bs[2][16 * 36];
    const bool use_epi = (params.has_bias != 0u) || (params.apply_relu != 0u);
    db32_gemm_core(A, B, C, bias, params, As_flat, Bs, tgid, tid, sgid, use_epi);
}

kernel void reduce_sum_f32(
    device const float *input [[buffer(0)]],
    device float *partial_sums [[buffer(1)]],
    constant PhaseReduceParams &params [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    threadgroup float sdata[256];

    const ulong total = (ulong)params.count;
    const ulong step = (ulong)grid_size;
    float local_sum = 0.0f;
    for (ulong idx = (ulong)gid; idx < total; idx += step) {
        local_sum += input[idx];
    }
    sdata[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        partial_sums[tgid] = sdata[0];
    }
}

kernel void ecs_step_f32(
    device float *px [[buffer(0)]],
    device float *py [[buffer(1)]],
    device float *pz [[buffer(2)]],
    device float *vx [[buffer(3)]],
    device float *vy [[buffer(4)]],
    device float *vz [[buffer(5)]],
    device const float *mass [[buffer(6)]],
    device float *energy [[buffer(7)]],
    constant PhaseEcsParams &params [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong g = (ulong)gid;
    if (g >= (ulong)params.count) {
        return;
    }
    float nvx = vx[g] * params.damping;
    float nvy = (vy[g] + params.gravity * params.dt) * params.damping;
    float nvz = vz[g] * params.damping;

    vx[g] = nvx;
    vy[g] = nvy;
    vz[g] = nvz;

    px[g] = fma(nvx, params.dt, px[g]);
    py[g] = fma(nvy, params.dt, py[g]);
    pz[g] = fma(nvz, params.dt, pz[g]);

    float v2 = fma(nvx, nvx, fma(nvy, nvy, nvz * nvz));
    energy[g] = 0.5f * mass[g] * v2;
}
