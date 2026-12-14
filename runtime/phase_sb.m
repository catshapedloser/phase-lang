#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "phase_sb.h"

#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Embedded byte-exact copy of `runtime/phase_sb.metal` (verified with `xcrun metal -Wall -Werror`) */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
static const char kPhaseSbMetalSource[] = {
#embed "phase_sb.metal"
    , 0
};
#pragma clang diagnostic pop

typedef struct {
    uint32_t N;
    uint32_t W;
    uint32_t P;
    uint32_t n_steps;
    uint32_t n_replicas;
    uint32_t seed_lo;
    uint32_t seed_hi;
    float a0;
    float c0;
    float dt;
    float j_scale;
    float damp;
    float x_bias;
    float x_amp;
} phase_sb_metal_params_t;

@interface PhaseSbMetalCtx : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLComputePipelineState> dsbPso;
@property (nonatomic, strong) id<MTLComputePipelineState> dsb2rPso;
@property (nonatomic, strong) id<MTLComputePipelineState> bsbI8Pso;
@end

@implementation PhaseSbMetalCtx
@end

static pthread_mutex_t g_sb_mtl_mu = PTHREAD_MUTEX_INITIALIZER;
static void *g_sb_mtl_ctx_cf = NULL;

static PhaseSbMetalCtx *sb_mtl_get_ctx_locked(void) {
    if (g_sb_mtl_ctx_cf != NULL) {
        return (__bridge PhaseSbMetalCtx *)g_sb_mtl_ctx_cf;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nil;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return nil;

        NSString *src = [[NSString alloc] initWithBytes:kPhaseSbMetalSource
                                                 length:(sizeof(kPhaseSbMetalSource) - 1u)
                                               encoding:NSUTF8StringEncoding];
        if (!src) return nil;
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) return nil;

        id<MTLFunction> f_dsb = [lib newFunctionWithName:@"phase_msl_dsb_qubo"];
        id<MTLFunction> f_dsb2 = [lib newFunctionWithName:@"phase_msl_dsb_qubo_2r"];
        id<MTLFunction> f_bsb8 = [lib newFunctionWithName:@"phase_msl_bsb_i8_qubo"];
        if (!f_dsb || !f_dsb2 || !f_bsb8) return nil;

        id<MTLComputePipelineState> p_dsb = [dev newComputePipelineStateWithFunction:f_dsb error:&err];
        id<MTLComputePipelineState> p_dsb2 = [dev newComputePipelineStateWithFunction:f_dsb2 error:&err];
        id<MTLComputePipelineState> p_bsb8 = [dev newComputePipelineStateWithFunction:f_bsb8 error:&err];
        if (!p_dsb || !p_dsb2 || !p_bsb8) return nil;

        PhaseSbMetalCtx *ctx = [[PhaseSbMetalCtx alloc] init];
        ctx.device = dev;
        ctx.queue = queue;
        ctx.dsbPso = p_dsb;
        ctx.dsb2rPso = p_dsb2;
        ctx.bsbI8Pso = p_bsb8;
        g_sb_mtl_ctx_cf = (void *)CFBridgingRetain(ctx);
        return ctx;
    }
}

int phase_sb_gpu_available(void) {
    pthread_mutex_lock(&g_sb_mtl_mu);
    PhaseSbMetalCtx *ctx = sb_mtl_get_ctx_locked();
    int ok = (ctx != nil) ? 1 : 0;
    pthread_mutex_unlock(&g_sb_mtl_mu);
    return ok;
}

void phase_sb_gpu_shutdown(void) {
    pthread_mutex_lock(&g_sb_mtl_mu);
    if (g_sb_mtl_ctx_cf != NULL) {
        @autoreleasepool {
            PhaseSbMetalCtx *ctx = (__bridge_transfer PhaseSbMetalCtx *)g_sb_mtl_ctx_cf;
            ctx.bsbI8Pso = nil;
            ctx.dsb2rPso = nil;
            ctx.dsbPso = nil;
            ctx.queue = nil;
            ctx.device = nil;
            g_sb_mtl_ctx_cf = NULL;
        }
    }
    pthread_mutex_unlock(&g_sb_mtl_mu);
}

static int sb_gpu_validate_floats(
    const float *h_pad,
    size_t N,
    float a0,
    float c0,
    float dt,
    float j_scale,
    float damp,
    float x_bias,
    float x_amp
) {
    if (!isfinite(a0) || !isfinite(c0) || !isfinite(dt) || !isfinite(j_scale) ||
        !isfinite(damp) || !isfinite(x_bias) || !isfinite(x_amp)) {
        return -4;
    }
    if (a0 < 0.0f || c0 < 0.0f || dt <= 0.0f || j_scale < 0.0f || damp < 0.0f || x_amp < 0.0f) {
        return -2;
    }
    for (size_t i = 0; i < N; ++i) {
        if (!isfinite(h_pad[i])) return -4;
    }
    return 0;
}

int phase_sb_gpu_run_dsb(
    const uint32_t *j_planes,
    const float *h_pad,
    uint32_t *out_spins_rep_major,
    size_t N,
    size_t P,
    size_t n_replicas,
    size_t n_steps,
    uint64_t seed,
    float a0,
    float c0,
    float dt,
    float j_scale,
    float damp,
    float x_bias,
    float x_amp,
    double *gpu_ms_out
) {
    if (gpu_ms_out) *gpu_ms_out = 0.0;
    if (!j_planes || !h_pad || !out_spins_rep_major) return -1;
    if (N == 0u || N > PHASE_SB_GPU_MAX_N || P < PHASE_SB_MIN_PLANES || P > PHASE_SB_MAX_PLANES ||
        n_replicas == 0u || n_replicas > PHASE_SB_MAX_REPLICAS ||
        n_steps == 0u || n_steps > PHASE_SB_MAX_STEPS) {
        return -2;
    }
    int fchk = sb_gpu_validate_floats(h_pad, N, a0, c0, dt, j_scale, damp, x_bias, x_amp);
    if (fchk != 0) return fchk;

    const size_t W = (N + 31u) / 32u;
    size_t j_bytes = W * P * W * 32u * sizeof(uint32_t);
    size_t h_bytes = W * 32u * sizeof(float);
    size_t out_bytes = n_replicas * W * sizeof(uint32_t);

    pthread_mutex_lock(&g_sb_mtl_mu);
    PhaseSbMetalCtx *ctx = sb_mtl_get_ctx_locked();
    if (!ctx) {
        pthread_mutex_unlock(&g_sb_mtl_mu);
        return -5;
    }
    id<MTLDevice> dev = ctx.device;
    id<MTLCommandQueue> q = ctx.queue;
    id<MTLComputePipelineState> pso = (n_replicas <= 32u) ? ctx.dsb2rPso : ctx.dsbPso;
    pthread_mutex_unlock(&g_sb_mtl_mu);

    @autoreleasepool {
        id<MTLBuffer> bJ = [dev newBufferWithBytes:j_planes length:j_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH = [dev newBufferWithBytes:h_pad length:h_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
        if (!bJ || !bH || !bOut) return -3;

        phase_sb_metal_params_t params = {
            (uint32_t)N, (uint32_t)W, (uint32_t)P, (uint32_t)n_steps, (uint32_t)n_replicas,
            (uint32_t)(seed & 0xFFFFFFFFu), (uint32_t)(seed >> 32),
            a0, c0, dt, j_scale, damp, x_bias, x_amp
        };

        id<MTLCommandBuffer> cmd = [q commandBuffer];
        if (!cmd) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -3;
        [enc setComputePipelineState:pso];
        [enc setBuffer:bJ offset:0 atIndex:0];
        [enc setBuffer:bH offset:0 atIndex:1];
        [enc setBuffer:bOut offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];

        size_t n_tgs = (n_replicas <= 32u) ? ((n_replicas + 1u) / 2u) : ((n_replicas + 3u) / 4u);
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(out_spins_rep_major, bOut.contents, out_bytes);
        if (gpu_ms_out) {
            CFTimeInterval t0 = cmd.GPUStartTime;
            CFTimeInterval t1 = cmd.GPUEndTime;
            *gpu_ms_out = (t1 > t0) ? ((double)(t1 - t0) * 1e3) : 0.0;
        }
        return 0;
    }
}

int phase_sb_gpu_run_bsb_i8(
    const int8_t *j_i8_packed,
    const float *h_pad,
    uint32_t *out_spins_rep_major,
    size_t N,
    size_t n_replicas,
    size_t n_steps,
    uint64_t seed,
    float a0,
    float c0,
    float dt,
    float j_i8_scale,
    float damp,
    float x_bias,
    float x_amp,
    double *gpu_ms_out
) {
    if (gpu_ms_out) *gpu_ms_out = 0.0;
    if (!j_i8_packed || !h_pad || !out_spins_rep_major) return -1;
    if (N == 0u || N > PHASE_SB_GPU_MAX_N ||
        n_replicas == 0u || n_replicas > PHASE_SB_MAX_REPLICAS ||
        n_steps == 0u || n_steps > PHASE_SB_MAX_STEPS) {
        return -2;
    }
    int fchk = sb_gpu_validate_floats(h_pad, N, a0, c0, dt, j_i8_scale, damp, x_bias, x_amp);
    if (fchk != 0) return fchk;

    const size_t W = (N + 31u) / 32u;
    const size_t K4 = (N + 3u) / 4u;
    size_t j_bytes = W * K4 * 128u;
    size_t h_bytes = W * 32u * sizeof(float);
    size_t out_bytes = n_replicas * W * sizeof(uint32_t);

    pthread_mutex_lock(&g_sb_mtl_mu);
    PhaseSbMetalCtx *ctx = sb_mtl_get_ctx_locked();
    if (!ctx) {
        pthread_mutex_unlock(&g_sb_mtl_mu);
        return -5;
    }
    id<MTLDevice> dev = ctx.device;
    id<MTLCommandQueue> q = ctx.queue;
    id<MTLComputePipelineState> pso = ctx.bsbI8Pso;
    pthread_mutex_unlock(&g_sb_mtl_mu);

    @autoreleasepool {
        id<MTLBuffer> bJ = [dev newBufferWithBytes:j_i8_packed length:j_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH = [dev newBufferWithBytes:h_pad length:h_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
        if (!bJ || !bH || !bOut) return -3;

        phase_sb_metal_params_t params = {
            (uint32_t)N, (uint32_t)W, (uint32_t)K4, (uint32_t)n_steps, (uint32_t)n_replicas,
            (uint32_t)(seed & 0xFFFFFFFFu), (uint32_t)(seed >> 32),
            a0, c0, dt, j_i8_scale, damp, x_bias, x_amp
        };

        id<MTLCommandBuffer> cmd = [q commandBuffer];
        if (!cmd) return -3;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -3;
        [enc setComputePipelineState:pso];
        [enc setBuffer:bJ offset:0 atIndex:0];
        [enc setBuffer:bH offset:0 atIndex:1];
        [enc setBuffer:bOut offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];

        [enc dispatchThreadgroups:MTLSizeMake((n_replicas + 1u) / 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(out_spins_rep_major, bOut.contents, out_bytes);
        if (gpu_ms_out) {
            CFTimeInterval t0 = cmd.GPUStartTime;
            CFTimeInterval t1 = cmd.GPUEndTime;
            *gpu_ms_out = (t1 > t0) ? ((double)(t1 - t0) * 1e3) : 0.0;
        }
        return 0;
    }
}

static double sb_gpu_qubo_energy_rep(const float *q_mat, const uint32_t *rw, size_t N) {
    double e = 0.0;
    for (size_t i = 0; i < N; ++i) {
        if (((rw[i >> 5] >> (uint32_t)(i & 31u)) & 1u) == 0u) continue;
        e += (double)q_mat[i * N + i];
        const float *row_i = q_mat + i * N;
        for (size_t j = i + 1u; j < N; ++j) {
            if (((rw[j >> 5] >> (uint32_t)(j & 31u)) & 1u) == 0u) continue;
            e += 0.5 * ((double)row_i[j] + (double)q_mat[j * N + i]);
        }
    }
    return e;
}

double phase_sb_gpu_solve_qubo_ex(
    const float *q_mat,
    int32_t *out_bits,
    size_t N,
    size_t n_steps,
    size_t n_replicas,
    size_t p_planes,
    int32_t mode,
    uint64_t seed
) {
    phase_sb_cpu_set_last_backend(PHASE_SB_BACKEND_NONE);
    if (!q_mat || !out_bits) return NAN;
    if (N < 2u || N > PHASE_SB_CPU_MAX_N || n_steps == 0u ||
        n_replicas == 0u || n_replicas > PHASE_SB_MAX_REPLICAS) return NAN;
    if (p_planes < PHASE_SB_MIN_PLANES || p_planes > PHASE_SB_MAX_PLANES) return NAN;
    if (mode < -1 || mode > 1) return NAN;

    if (N > PHASE_SB_GPU_MAX_N || n_steps > (size_t)UINT32_MAX ||
        n_steps > PHASE_SB_MAX_STEPS || !phase_sb_gpu_available()) {
        return phase_sb_cpu_solve_qubo_ex(q_mat, out_bits, N, n_steps, n_replicas, p_planes, mode, seed);
    }

    const size_t W = (N + 31u) / 32u;
    const size_t N_pad = W * 32u;
    const size_t K4 = (N + 3u) / 4u;
    size_t j_bytes = N * N * sizeof(float);
    size_t h_bytes = N_pad * sizeof(float);
    size_t out_bytes = n_replicas * W * sizeof(uint32_t);

    float *j_sym = (float *)phase_sb_cpu_alloc128(j_bytes);
    float *h_pad = (float *)phase_sb_cpu_alloc128(h_bytes);
    uint32_t *out_rep = (uint32_t *)phase_sb_cpu_alloc128(out_bytes);
    if (!j_sym || !h_pad || !out_rep) {
        phase_sb_cpu_free(out_rep, out_bytes);
        phase_sb_cpu_free(h_pad, h_bytes);
        phase_sb_cpu_free(j_sym, j_bytes);
        return NAN;
    }

    phase_sb_invariants_t inv;
    int rc = phase_sb_cpu_analyze_qubo(q_mat, N, j_sym, h_pad, &inv);
    if (rc != 0) {
        phase_sb_cpu_free(out_rep, out_bytes);
        phase_sb_cpu_free(h_pad, h_bytes);
        phase_sb_cpu_free(j_sym, j_bytes);
        return NAN;
    }

    int sel_mode = (mode < 0) ? inv.selected_mode : mode;
    if (sel_mode == 0) {
        size_t jp_bytes = W * p_planes * W * 32u * sizeof(uint32_t);
        uint32_t *j_planes = (uint32_t *)phase_sb_cpu_alloc128(jp_bytes);
        if (!j_planes) {
            rc = -3;
        } else {
            float j_scale = 1.0f;
            rc = phase_sb_cpu_pack_j_planes(j_sym, N, p_planes, j_planes, &j_scale);
            if (rc == 0) {
                rc = phase_sb_gpu_run_dsb(
                    j_planes, h_pad, out_rep, N, p_planes, n_replicas, n_steps, seed,
                    inv.a0, inv.c0, inv.dt, j_scale, inv.damp, inv.x_bias, inv.x_amp, NULL
                );
            }
            phase_sb_cpu_free(j_planes, jp_bytes);
        }
        phase_sb_cpu_set_last_backend(rc == 0 ? PHASE_SB_BACKEND_GPU_DSB : PHASE_SB_BACKEND_NONE);
    } else {
        size_t ji8_bytes = W * K4 * 128u;
        int8_t *j_i8 = (int8_t *)phase_sb_cpu_alloc128(ji8_bytes);
        if (!j_i8) {
            rc = -3;
        } else {
            float j_i8_scale = 1.0f;
            rc = phase_sb_cpu_pack_j_i8(j_sym, N, j_i8, &j_i8_scale);
            if (rc == 0) {
                rc = phase_sb_gpu_run_bsb_i8(
                    j_i8, h_pad, out_rep, N, n_replicas, n_steps, seed,
                    inv.a0, inv.c0, inv.dt, j_i8_scale, inv.damp, inv.x_bias, inv.x_amp, NULL
                );
            }
            phase_sb_cpu_free(j_i8, ji8_bytes);
        }
        phase_sb_cpu_set_last_backend(rc == 0 ? PHASE_SB_BACKEND_GPU_BSB_I8 : PHASE_SB_BACKEND_NONE);
    }

    double best_e = INFINITY;
    if (rc == 0) {
        size_t best_rep = 0u;
        int has_best = 0;
        for (size_t r = 0; r < n_replicas; ++r) {
            double e = sb_gpu_qubo_energy_rep(q_mat, out_rep + r * W, N);
            if (!has_best || e < best_e) {
                best_e = e;
                best_rep = r;
                has_best = 1;
            }
        }
        const uint32_t *bw = out_rep + best_rep * W;
        for (size_t i = 0; i < N; ++i) {
            out_bits[i] = (int32_t)((bw[i >> 5] >> (uint32_t)(i & 31u)) & 1u);
        }
    } else {
        best_e = NAN;
    }

    phase_sb_cpu_free(out_rep, out_bytes);
    phase_sb_cpu_free(h_pad, h_bytes);
    phase_sb_cpu_free(j_sym, j_bytes);
    return best_e;
}

double phase_sb_gpu_solve_qubo(
    const float *q_mat,
    int32_t *out_bits,
    size_t N,
    size_t n_steps,
    size_t n_replicas,
    uint64_t seed
) {
    return phase_sb_gpu_solve_qubo_ex(q_mat, out_bits, N, n_steps, n_replicas, 6u, -1, seed);
}

double phase_sb_gpu_replan_tactical(
    const float *gi_squad,
    int32_t *out_stances,
    size_t num_squads,
    size_t n_steps,
    uint64_t frame_id,
    uint64_t seed
) {
    /* On M5 Pro, SME2 SMOPA runs tactical replan on 1 Super core in ~0.25-0.6 ms without GPU queue latency;
     * delegate directly so `#gpu` callers get identical zero-violation <1ms tactical replans. */
    return phase_sb_cpu_replan_tactical(gi_squad, out_stances, num_squads, n_steps, frame_id, seed);
}
