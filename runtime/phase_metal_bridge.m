#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "phase_metal_bridge.h"

#include <dispatch/dispatch.h>
#include <malloc/malloc.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if !__has_feature(objc_arc)
#error "phase_metal_bridge.m must be compiled with -fobjc-arc"
#endif

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
    uint32_t apply_relu;
} PhaseGemmParamsCPU;

typedef struct {
    uint32_t count;
} PhaseReduceParamsCPU;

typedef struct {
    uint32_t count;
    float dt;
    float damping;
    float gravity;
} PhaseEcsParamsCPU;

static NSString *const kPhaseEmbeddedMetalSource = @
"#include <metal_stdlib>\n"
"#include <metal_simdgroup_matrix>\n"
"using namespace metal;\n"
"\n"
"struct PhaseGemmParams {\n"
"    uint32_t M;\n"
"    uint32_t N;\n"
"    uint32_t K;\n"
"    uint32_t has_bias;\n"
"    uint32_t apply_relu;\n"
"};\n"
"\n"
"struct PhaseReduceParams {\n"
"    uint32_t count;\n"
"};\n"
"\n"
"struct PhaseEcsParams {\n"
"    uint32_t count;\n"
"    float dt;\n"
"    float damping;\n"
"    float gravity;\n"
"};\n"
"\n"
"constant uint AS_BUF_STRIDE = 32u * 20u;\n"
"\n"
"static inline void db32_load_a(\n"
"    device const float *A,\n"
"    threadgroup float *dst,\n"
"    ulong M,\n"
"    ulong K,\n"
"    ulong row0,\n"
"    ulong k0,\n"
"    uint tid,\n"
"    bool fast_tile\n"
") {\n"
"    const uint a_r = tid >> 2;\n"
"    const uint a_c = (tid & 3u) * 4u;\n"
"    if (fast_tile) {\n"
"        *(threadgroup float4 *)(dst + a_r * 20u + a_c) =\n"
"            *(device const float4 *)(A + (row0 + (ulong)a_r) * K + k0 + (ulong)a_c);\n"
"    } else {\n"
"        const ulong gr = row0 + (ulong)a_r;\n"
"        const ulong gc = k0 + (ulong)a_c;\n"
"        threadgroup float *out = dst + a_r * 20u + a_c;\n"
"        if (gr < M) {\n"
"            device const float *src = A + gr * K + gc;\n"
"            out[0] = (gc + 0ul < K) ? src[0] : 0.0f;\n"
"            out[1] = (gc + 1ul < K) ? src[1] : 0.0f;\n"
"            out[2] = (gc + 2ul < K) ? src[2] : 0.0f;\n"
"            out[3] = (gc + 3ul < K) ? src[3] : 0.0f;\n"
"        } else {\n"
"            out[0] = 0.0f;\n"
"            out[1] = 0.0f;\n"
"            out[2] = 0.0f;\n"
"            out[3] = 0.0f;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"static inline void db32_load_b(\n"
"    device const float *B,\n"
"    threadgroup float *dst,\n"
"    ulong K,\n"
"    ulong N,\n"
"    ulong k0,\n"
"    ulong col0,\n"
"    uint tid,\n"
"    bool fast_tile\n"
") {\n"
"    const uint b_r = tid >> 3;\n"
"    const uint b_c = (tid & 7u) * 4u;\n"
"    if (fast_tile) {\n"
"        *(threadgroup float4 *)(dst + b_r * 36u + b_c) =\n"
"            *(device const float4 *)(B + (k0 + (ulong)b_r) * N + col0 + (ulong)b_c);\n"
"    } else {\n"
"        const ulong gr = k0 + (ulong)b_r;\n"
"        const ulong gc = col0 + (ulong)b_c;\n"
"        threadgroup float *out = dst + b_r * 36u + b_c;\n"
"        if (gr < K) {\n"
"            device const float *src = B + gr * N + gc;\n"
"            out[0] = (gc + 0ul < N) ? src[0] : 0.0f;\n"
"            out[1] = (gc + 1ul < N) ? src[1] : 0.0f;\n"
"            out[2] = (gc + 2ul < N) ? src[2] : 0.0f;\n"
"            out[3] = (gc + 3ul < N) ? src[3] : 0.0f;\n"
"        } else {\n"
"            out[0] = 0.0f;\n"
"            out[1] = 0.0f;\n"
"            out[2] = 0.0f;\n"
"            out[3] = 0.0f;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"static inline void db32_gemm_core(\n"
"    device const float *A,\n"
"    device const float *B,\n"
"    device float *C,\n"
"    device const float *bias,\n"
"    constant PhaseGemmParams &p,\n"
"    threadgroup float *As_flat,\n"
"    threadgroup float (*Bs)[16 * 36],\n"
"    uint2 tgid,\n"
"    uint tid,\n"
"    uint sgid,\n"
"    bool use_epilogue\n"
") {\n"
"    const ulong M = (ulong)p.M;\n"
"    const ulong N = (ulong)p.N;\n"
"    const ulong K = (ulong)p.K;\n"
"    const ulong row0 = (ulong)tgid.y * 32ul;\n"
"    const ulong col0 = (ulong)tgid.x * 32ul;\n"
"    if (row0 >= M || col0 >= N) {\n"
"        return;\n"
"    }\n"
"    const uint sg_r = (sgid >> 1) * 16u;\n"
"    const uint sg_c = (sgid & 1u) * 16u;\n"
"    simdgroup_float8x8 acc[2][2];\n"
"    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    const bool full_row = (row0 + 32ul <= M);\n"
"    const bool full_col = (col0 + 32ul <= N);\n"
"    const bool fast_k16 = full_row && full_col && ((K & 15ul) == 0ul) && ((N & 3ul) == 0ul);\n"
"    if (fast_k16 && K > 0ul) {\n"
"        const uint a_r = tid >> 2;\n"
"        const uint a_c = (tid & 3u) * 4u;\n"
"        const uint b_r = tid >> 3;\n"
"        const uint b_c = (tid & 7u) * 4u;\n"
"        *(threadgroup float4 *)(As_flat + a_r * 20u + a_c) =\n"
"            *(device const float4 *)(A + (row0 + (ulong)a_r) * K + (ulong)a_c);\n"
"        *(threadgroup float4 *)&Bs[0][b_r * 36u + b_c] =\n"
"            *(device const float4 *)(B + (ulong)b_r * N + col0 + (ulong)b_c);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        uint buf = 0u;\n"
"        for (ulong k0 = 0ul; k0 < K; k0 += 16ul) {\n"
"            ulong nk = k0 + 16ul;\n"
"            uint nb = buf ^ 1u;\n"
"            threadgroup float *as_cur = As_flat + buf * AS_BUF_STRIDE;\n"
"            threadgroup float *as_nxt = As_flat + nb * AS_BUF_STRIDE;\n"
"            if (nk < K) {\n"
"                *(threadgroup float4 *)(as_nxt + a_r * 20u + a_c) =\n"
"                    *(device const float4 *)(A + (row0 + (ulong)a_r) * K + nk + (ulong)a_c);\n"
"                *(threadgroup float4 *)&Bs[nb][b_r * 36u + b_c] =\n"
"                    *(device const float4 *)(B + (nk + (ulong)b_r) * N + col0 + (ulong)b_c);\n"
"            }\n"
"            for (uint ks = 0u; ks < 16u; ks += 8u) {\n"
"                simdgroup_float8x8 ma0, ma1, mb0, mb1;\n"
"                simdgroup_load(ma0, as_cur + (sg_r + 0u) * 20u + ks, 20);\n"
"                simdgroup_load(ma1, as_cur + (sg_r + 8u) * 20u + ks, 20);\n"
"                simdgroup_load(mb0, &Bs[buf][ks * 36u + sg_c + 0u], 36);\n"
"                simdgroup_load(mb1, &Bs[buf][ks * 36u + sg_c + 8u], 36);\n"
"                simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);\n"
"                simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
"                simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);\n"
"                simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            buf = nb;\n"
"        }\n"
"    } else if (K > 0ul) {\n"
"        const bool aligned_a = full_row && ((K & 3ul) == 0ul);\n"
"        const bool aligned_b = full_col && ((N & 3ul) == 0ul);\n"
"        db32_load_a(A, As_flat, M, K, row0, 0ul, tid, aligned_a && (16ul <= K));\n"
"        db32_load_b(B, &Bs[0][0], K, N, 0ul, col0, tid, aligned_b && (16ul <= K));\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        uint buf = 0u;\n"
"        for (ulong k0 = 0ul; k0 < K; k0 += 16ul) {\n"
"            ulong nk = k0 + 16ul;\n"
"            uint nb = buf ^ 1u;\n"
"            threadgroup float *as_cur = As_flat + buf * AS_BUF_STRIDE;\n"
"            threadgroup float *as_nxt = As_flat + nb * AS_BUF_STRIDE;\n"
"            if (nk < K) {\n"
"                bool full_k = (nk + 16ul <= K);\n"
"                db32_load_a(A, as_nxt, M, K, row0, nk, tid, aligned_a && full_k);\n"
"                db32_load_b(B, &Bs[nb][0], K, N, nk, col0, tid, aligned_b && full_k);\n"
"            }\n"
"            for (uint ks = 0u; ks < 16u; ks += 8u) {\n"
"                simdgroup_float8x8 ma0, ma1, mb0, mb1;\n"
"                simdgroup_load(ma0, as_cur + (sg_r + 0u) * 20u + ks, 20);\n"
"                simdgroup_load(ma1, as_cur + (sg_r + 8u) * 20u + ks, 20);\n"
"                simdgroup_load(mb0, &Bs[buf][ks * 36u + sg_c + 0u], 36);\n"
"                simdgroup_load(mb1, &Bs[buf][ks * 36u + sg_c + 8u], 36);\n"
"                simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);\n"
"                simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
"                simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);\n"
"                simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            buf = nb;\n"
"        }\n"
"    }\n"
"    if (full_row && full_col && !use_epilogue) {\n"
"        simdgroup_store(acc[0][0], C + (row0 + (ulong)sg_r + 0ul) * N + col0 + (ulong)sg_c + 0ul, N);\n"
"        simdgroup_store(acc[0][1], C + (row0 + (ulong)sg_r + 0ul) * N + col0 + (ulong)sg_c + 8ul, N);\n"
"        simdgroup_store(acc[1][0], C + (row0 + (ulong)sg_r + 8ul) * N + col0 + (ulong)sg_c + 0ul, N);\n"
"        simdgroup_store(acc[1][1], C + (row0 + (ulong)sg_r + 8ul) * N + col0 + (ulong)sg_c + 8ul, N);\n"
"    } else {\n"
"        threadgroup float *C_tg = As_flat;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        simdgroup_store(acc[0][0], C_tg + (sg_r + 0u) * 32u + sg_c + 0u, 32);\n"
"        simdgroup_store(acc[0][1], C_tg + (sg_r + 0u) * 32u + sg_c + 8u, 32);\n"
"        simdgroup_store(acc[1][0], C_tg + (sg_r + 8u) * 32u + sg_c + 0u, 32);\n"
"        simdgroup_store(acc[1][1], C_tg + (sg_r + 8u) * 32u + sg_c + 8u, 32);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
"            uint r = idx >> 5;\n"
"            uint c = idx & 31u;\n"
"            ulong gr = row0 + (ulong)r;\n"
"            ulong gc = col0 + (ulong)c;\n"
"            if (gr < M && gc < N) {\n"
"                float v = C_tg[idx];\n"
"                if (use_epilogue) {\n"
"                    if (p.has_bias != 0u) {\n"
"                        v += bias[gc];\n"
"                    }\n"
"                    if (p.apply_relu != 0u && v < 0.0f) {\n"
"                        v = 0.0f;\n"
"                    }\n"
"                }\n"
"                C[gr * N + gc] = v;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void sgemm_f32(\n"
"    device const float *A [[buffer(0)]],\n"
"    device const float *B [[buffer(1)]],\n"
"    device float *C [[buffer(2)]],\n"
"    constant PhaseGemmParams &params [[buffer(3)]],\n"
"    uint2 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint sgid [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    threadgroup float As_flat[2u * AS_BUF_STRIDE];\n"
"    threadgroup float Bs[2][16 * 36];\n"
"    db32_gemm_core(A, B, C, nullptr, params, As_flat, Bs, tgid, tid, sgid, false);\n"
"}\n"
"\n"
"kernel void sgemm_bias_relu_f32(\n"
"    device const float *A [[buffer(0)]],\n"
"    device const float *B [[buffer(1)]],\n"
"    device float *C [[buffer(2)]],\n"
"    device const float *bias [[buffer(3)]],\n"
"    constant PhaseGemmParams &params [[buffer(4)]],\n"
"    uint2 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint sgid [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    threadgroup float As_flat[2u * AS_BUF_STRIDE];\n"
"    threadgroup float Bs[2][16 * 36];\n"
"    const bool use_epi = (params.has_bias != 0u) || (params.apply_relu != 0u);\n"
"    db32_gemm_core(A, B, C, bias, params, As_flat, Bs, tgid, tid, sgid, use_epi);\n"
"}\n"
"\n"
"kernel void reduce_sum_f32(\n"
"    device const float *input [[buffer(0)]],\n"
"    device float *partial_sums [[buffer(1)]],\n"
"    constant PhaseReduceParams &params [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]],\n"
"    uint tid [[thread_position_in_threadgroup]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint grid_size [[threads_per_grid]]\n"
") {\n"
"    threadgroup float sdata[256];\n"
"    const ulong total = (ulong)params.count;\n"
"    const ulong step = (ulong)grid_size;\n"
"    float local_sum = 0.0f;\n"
"    for (ulong idx = (ulong)gid; idx < total; idx += step) {\n"
"        local_sum += input[idx];\n"
"    }\n"
"    sdata[tid] = local_sum;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint stride = 128u; stride > 0u; stride >>= 1u) {\n"
"        if (tid < stride) {\n"
"            sdata[tid] += sdata[tid + stride];\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (tid == 0u) {\n"
"        partial_sums[tgid] = sdata[0];\n"
"    }\n"
"}\n"
"\n"
"kernel void ecs_step_f32(\n"
"    device float *px [[buffer(0)]],\n"
"    device float *py [[buffer(1)]],\n"
"    device float *pz [[buffer(2)]],\n"
"    device float *vx [[buffer(3)]],\n"
"    device float *vy [[buffer(4)]],\n"
"    device float *vz [[buffer(5)]],\n"
"    device const float *mass [[buffer(6)]],\n"
"    device float *energy [[buffer(7)]],\n"
"    constant PhaseEcsParams &params [[buffer(8)]],\n"
"    uint gid [[thread_position_in_grid]]\n"
") {\n"
"    const ulong g = (ulong)gid;\n"
"    if (g >= (ulong)params.count) {\n"
"        return;\n"
"    }\n"
"    float nvx = vx[g] * params.damping;\n"
"    float nvy = (vy[g] + params.gravity * params.dt) * params.damping;\n"
"    float nvz = vz[g] * params.damping;\n"
"    vx[g] = nvx;\n"
"    vy[g] = nvy;\n"
"    vz[g] = nvz;\n"
"    px[g] = fma(nvx, params.dt, px[g]);\n"
"    py[g] = fma(nvy, params.dt, py[g]);\n"
"    pz[g] = fma(nvz, params.dt, pz[g]);\n"
"    float v2 = fma(nvx, nvx, fma(nvy, nvy, nvz * nvz));\n"
"    energy[g] = 0.5f * mass[g] * v2;\n"
"}\n";

@interface PhaseMetalState : NSObject {
@public
    _Atomic uint64_t lastZeroCopyCount;
    _Atomic uint64_t lastCopyFallbackCount;
}
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, strong) id<MTLComputePipelineState> psoSgemm;
@property (nonatomic, strong) id<MTLComputePipelineState> psoSgemmBiasRelu;
@property (nonatomic, strong) id<MTLComputePipelineState> psoReduceSum;
@property (nonatomic, strong) id<MTLComputePipelineState> psoEcsStep;
@property (nonatomic, strong) id<MTLBuffer> dummyBuffer;
@property (nonatomic, assign) int sourceKind;
@property (nonatomic, assign) size_t pageSize;
@end

@implementation PhaseMetalState
@end

struct phase_metal_ctx {
    void *state; /* retained PhaseMetalState* via CFBridgingRetain */
};

static pthread_mutex_t g_default_ctx_mu = PTHREAD_MUTEX_INITIALIZER;
static phase_metal_ctx_t *g_default_ctx = NULL;
static _Atomic uint64_t g_zero_copy_count = 0u;
static _Atomic uint64_t g_copy_fallback_count = 0u;

static PhaseMetalState *retain_state(phase_metal_ctx_t *ctx) {
    if (ctx != NULL) {
        if (ctx->state == NULL) {
            return nil;
        }
        return (__bridge PhaseMetalState *)ctx->state;
    }
    pthread_mutex_lock(&g_default_ctx_mu);
    if (g_default_ctx == NULL) {
        g_default_ctx = phase_metal_create(NULL);
    }
    PhaseMetalState *st = (g_default_ctx != NULL && g_default_ctx->state != NULL)
        ? (__bridge PhaseMetalState *)g_default_ctx->state
        : nil;
    pthread_mutex_unlock(&g_default_ctx_mu);
    return st;
}

static PhaseMetalState *retain_existing_state(const phase_metal_ctx_t *ctx) {
    if (ctx != NULL) {
        if (ctx->state == NULL) {
            return nil;
        }
        return (__bridge PhaseMetalState *)ctx->state;
    }
    pthread_mutex_lock(&g_default_ctx_mu);
    PhaseMetalState *st = (g_default_ctx != NULL && g_default_ctx->state != NULL)
        ? (__bridge PhaseMetalState *)g_default_ctx->state
        : nil;
    pthread_mutex_unlock(&g_default_ctx_mu);
    return st;
}

static id<MTLComputePipelineState> build_pso(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    NSString *name
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        return nil;
    }
    return pso;
}

phase_metal_ctx_t *phase_metal_create(const char *metallib_path) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return NULL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            return NULL;
        }

        id<MTLLibrary> lib = nil;
        int sourceKind = 0;

        /* 1. Try explicit path, PHASE_METALLIB_PATH, or runtime/phase_metal.metallib */
        const char *candidatePath = metallib_path;
        if (candidatePath == NULL || candidatePath[0] == '\0') {
            const char *envPath = getenv("PHASE_METALLIB_PATH");
            if (envPath != NULL && envPath[0] != '\0') {
                candidatePath = envPath;
            }
        }
        if (candidatePath != NULL && candidatePath[0] != '\0') {
            NSString *nsPath = [NSString stringWithUTF8String:candidatePath];
            if (nsPath != nil && [[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
                NSURL *url = [NSURL fileURLWithPath:nsPath];
                NSError *err = nil;
                lib = [device newLibraryWithURL:url error:&err];
                if (lib != nil) {
                    sourceKind = 1;
                }
            }
        }
        if (lib == nil && metallib_path == NULL) {
            NSString *defaultPath = @"runtime/phase_metal.metallib";
            if ([[NSFileManager defaultManager] fileExistsAtPath:defaultPath]) {
                NSURL *url = [NSURL fileURLWithPath:defaultPath];
                NSError *err = nil;
                lib = [device newLibraryWithURL:url error:&err];
                if (lib != nil) {
                    sourceKind = 1;
                }
            }
        }

        /* 2. Self-contained embedded MSL source fallback */
        if (lib == nil) {
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            NSError *err = nil;
            lib = [device newLibraryWithSource:kPhaseEmbeddedMetalSource options:opts error:&err];
            if (lib == nil) {
                return NULL;
            }
            sourceKind = 2;
        }

        id<MTLComputePipelineState> psoSgemm = build_pso(device, lib, @"sgemm_f32");
        id<MTLComputePipelineState> psoSgemmBiasRelu = build_pso(device, lib, @"sgemm_bias_relu_f32");
        id<MTLComputePipelineState> psoReduceSum = build_pso(device, lib, @"reduce_sum_f32");
        id<MTLComputePipelineState> psoEcsStep = build_pso(device, lib, @"ecs_step_f32");
        if (psoSgemm == nil || psoSgemmBiasRelu == nil || psoReduceSum == nil || psoEcsStep == nil) {
            return NULL;
        }

        id<MTLBuffer> dummy = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (dummy == nil) {
            return NULL;
        }

        PhaseMetalState *st = [[PhaseMetalState alloc] init];
        st.device = device;
        st.queue = queue;
        st.library = lib;
        st.psoSgemm = psoSgemm;
        st.psoSgemmBiasRelu = psoSgemmBiasRelu;
        st.psoReduceSum = psoReduceSum;
        st.psoEcsStep = psoEcsStep;
        st.dummyBuffer = dummy;
        st.sourceKind = sourceKind;

        long ps = sysconf(_SC_PAGESIZE);
        st.pageSize = (ps > 0L) ? (size_t)ps : (size_t)16384u;
        atomic_init(&st->lastZeroCopyCount, 0u);
        atomic_init(&st->lastCopyFallbackCount, 0u);

        phase_metal_ctx_t *ctx = (phase_metal_ctx_t *)calloc(1u, sizeof(phase_metal_ctx_t));
        if (ctx == NULL) {
            return NULL;
        }
        ctx->state = (void *)CFBridgingRetain(st);
        return ctx;
    }
}

void phase_metal_destroy(phase_metal_ctx_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        if (ctx->state != NULL) {
            PhaseMetalState *st = (__bridge_transfer PhaseMetalState *)ctx->state;
            (void)st;
            ctx->state = NULL;
        }
        free(ctx);
    }
}

int phase_metal_init(const char *metallib_path) {
    @autoreleasepool {
        phase_metal_ctx_t *next = phase_metal_create(metallib_path);
        pthread_mutex_lock(&g_default_ctx_mu);
        phase_metal_ctx_t *old = g_default_ctx;
        g_default_ctx = next;
        int ok = (g_default_ctx != NULL) ? 0 : -1;
        pthread_mutex_unlock(&g_default_ctx_mu);
        if (old != NULL) {
            phase_metal_destroy(old);
        }
        return ok;
    }
}

void phase_metal_shutdown(void) {
    @autoreleasepool {
        pthread_mutex_lock(&g_default_ctx_mu);
        phase_metal_ctx_t *old = g_default_ctx;
        g_default_ctx = NULL;
        pthread_mutex_unlock(&g_default_ctx_mu);
        if (old != NULL) {
            phase_metal_destroy(old);
        }
    }
}

int phase_metal_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

int phase_metal_library_source_kind(const phase_metal_ctx_t *ctx) {
    @autoreleasepool {
        PhaseMetalState *st = retain_existing_state(ctx);
        return st != nil ? st.sourceKind : 0;
    }
}

void *phase_metal_alloc(size_t size) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page_size = (ps > 0L) ? (size_t)ps : (size_t)16384u;
    size_t eff_size = (size == 0u) ? page_size : size;
    if (eff_size > SIZE_MAX - (page_size - 1u)) {
        return NULL;
    }
    size_t rounded = (eff_size + (page_size - 1u)) & ~(page_size - 1u);
    void *ptr = NULL;
    if (posix_memalign(&ptr, page_size, rounded) != 0) {
        return NULL;
    }
    return ptr;
}

void phase_metal_free(void *ptr) {
    free(ptr);
}

uint64_t phase_metal_last_zero_copy_count(const phase_metal_ctx_t *ctx) {
    @autoreleasepool {
        PhaseMetalState *st = retain_existing_state(ctx);
        return st != nil ? atomic_load_explicit(&st->lastZeroCopyCount, memory_order_acquire) : 0u;
    }
}

uint64_t phase_metal_last_copy_fallback_count(const phase_metal_ctx_t *ctx) {
    @autoreleasepool {
        PhaseMetalState *st = retain_existing_state(ctx);
        return st != nil ? atomic_load_explicit(&st->lastCopyFallbackCount, memory_order_acquire) : 0u;
    }
}

typedef struct {
    void *hostPtr;
    size_t byteLen;
    BOOL isWriteBack;
    BOOL isZeroCopy;
} PhaseMetalWriteback;

static id<MTLBuffer> wrap_buffer(
    PhaseMetalState *st,
    void *ptr,
    size_t byte_len,
    BOOL writable,
    PhaseMetalWriteback *wb,
    uint64_t *zc_count,
    uint64_t *fb_count
) {
    wb->hostPtr = ptr;
    wb->byteLen = byte_len;
    wb->isWriteBack = NO;
    wb->isZeroCopy = NO;

    if (ptr == NULL || byte_len == 0u) {
        return st.dummyBuffer;
    }

    size_t ps = st.pageSize;
    if ((((uintptr_t)ptr) & (ps - 1u)) == 0u) {
        size_t nocopy_len = 0u;
        if ((byte_len % ps) == 0u) {
            nocopy_len = byte_len;
        } else {
            size_t aligned_len = (byte_len + ps - 1u) & ~(ps - 1u);
            if (malloc_size(ptr) >= aligned_len) {
                nocopy_len = aligned_len;
            }
        }
        if (nocopy_len > 0u) {
            id<MTLBuffer> zc = [st.device newBufferWithBytesNoCopy:ptr
                                                            length:(NSUInteger)nocopy_len
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
            if (zc != nil) {
                wb->isZeroCopy = YES;
                (*zc_count)++;
                return zc;
            }
        }
    }

    /* Clean fallback to shared copy when pointer or byte length is not page-aligned */
    id<MTLBuffer> buf = [st.device newBufferWithBytes:ptr
                                               length:(NSUInteger)byte_len
                                              options:MTLResourceStorageModeShared];
    if (buf != nil) {
        wb->isWriteBack = writable;
        (*fb_count)++;
    }
    return buf;
}

static void sync_writeback(id<MTLBuffer> buf, const PhaseMetalWriteback *wb) {
    if (wb->isWriteBack && !wb->isZeroCopy && wb->hostPtr != NULL && wb->byteLen > 0u) {
        memcpy(wb->hostPtr, [buf contents], wb->byteLen);
    }
}

int phase_metal_sgemm_bias_relu(
    phase_metal_ctx_t *ctx,
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K
) {
    if (M == 0u || N == 0u) {
        return 0;
    }
    if (C == NULL || (K > 0u && (A == NULL || B == NULL))) {
        return -1;
    }
    if (M > UINT32_MAX || N > UINT32_MAX || K > UINT32_MAX) {
        return -1;
    }

    @autoreleasepool {
        PhaseMetalState *st = retain_state(ctx);
        if (st == nil) {
            return -1;
        }

        uint64_t zc = 0u, fb = 0u;
        PhaseMetalWriteback wbA, wbB, wbC, wbBias;
        size_t bytesA = K > 0u ? (M * K * sizeof(float)) : 0u;
        size_t bytesB = K > 0u ? (K * N * sizeof(float)) : 0u;
        size_t bytesC = M * N * sizeof(float);
        size_t bytesBias = (bias != NULL) ? (N * sizeof(float)) : 0u;

        id<MTLBuffer> bufA = wrap_buffer(st, (void *)(uintptr_t)A, bytesA, NO, &wbA, &zc, &fb);
        id<MTLBuffer> bufB = wrap_buffer(st, (void *)(uintptr_t)B, bytesB, NO, &wbB, &zc, &fb);
        id<MTLBuffer> bufC = wrap_buffer(st, (void *)C, bytesC, YES, &wbC, &zc, &fb);
        id<MTLBuffer> bufBias = wrap_buffer(st, (void *)(uintptr_t)bias, bytesBias, NO, &wbBias, &zc, &fb);
        if (bufA == nil || bufB == nil || bufC == nil || bufBias == nil) {
            return -1;
        }

        PhaseGemmParamsCPU params;
        params.M = (uint32_t)M;
        params.N = (uint32_t)N;
        params.K = (uint32_t)K;
        params.has_bias = (bias != NULL) ? 1u : 0u;
        params.apply_relu = apply_relu ? 1u : 0u;

        id<MTLCommandBuffer> cmd = [st.queue commandBuffer];
        if (cmd == nil) {
            return -1;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            return -1;
        }

        if (bias == NULL && !apply_relu) {
            [enc setComputePipelineState:st.psoSgemm];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufB offset:0 atIndex:1];
            [enc setBuffer:bufC offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
        } else {
            [enc setComputePipelineState:st.psoSgemmBiasRelu];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufB offset:0 atIndex:1];
            [enc setBuffer:bufC offset:0 atIndex:2];
            [enc setBuffer:bufBias offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
        }

        MTLSize tpg = MTLSizeMake(128u, 1u, 1u);
        MTLSize grid = MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1u);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            return -1;
        }

        sync_writeback(bufC, &wbC);
        atomic_store_explicit(&st->lastZeroCopyCount, zc, memory_order_release);
        atomic_store_explicit(&st->lastCopyFallbackCount, fb, memory_order_release);
        atomic_fetch_add_explicit(&g_zero_copy_count, zc, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_copy_fallback_count, fb, memory_order_relaxed);
        return 0;
    }
}

int phase_metal_sgemm(
    phase_metal_ctx_t *ctx,
    const float *A,
    const float *B,
    float *C,
    size_t M,
    size_t N,
    size_t K
) {
    return phase_metal_sgemm_bias_relu(ctx, A, B, C, NULL, 0, M, N, K);
}

int phase_metal_reduce_sum_f32(
    phase_metal_ctx_t *ctx,
    const float *input,
    size_t count,
    float *out_sum
) {
    if (out_sum == NULL) {
        return -1;
    }
    if (count == 0u) {
        *out_sum = 0.0f;
        return 0;
    }
    if (input == NULL || count > UINT32_MAX) {
        return -1;
    }

    @autoreleasepool {
        PhaseMetalState *st = retain_state(ctx);
        if (st == nil) {
            return -1;
        }

        uint64_t zc = 0u, fb = 0u;
        PhaseMetalWriteback wbIn;
        id<MTLBuffer> bufIn = wrap_buffer(
            st, (void *)(uintptr_t)input, count * sizeof(float), NO, &wbIn, &zc, &fb
        );
        if (bufIn == nil) {
            return -1;
        }

        const uint32_t tgThreads = 256u;
        size_t groups = (count + tgThreads - 1u) / tgThreads;
        if (groups > 256u) {
            groups = 256u;
        }
        if (groups < 1u) {
            groups = 1u;
        }

        id<MTLBuffer> bufPartial = [st.device newBufferWithLength:(NSUInteger)(groups * sizeof(float))
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOut = [st.device newBufferWithLength:sizeof(float)
                                                     options:MTLResourceStorageModeShared];
        if (bufPartial == nil || bufOut == nil) {
            return -1;
        }

        id<MTLCommandBuffer> cmd = [st.queue commandBuffer];
        if (cmd == nil) {
            return -1;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            return -1;
        }

        PhaseReduceParamsCPU p1;
        p1.count = (uint32_t)count;
        [enc setComputePipelineState:st.psoReduceSum];
        [enc setBuffer:bufIn offset:0 atIndex:0];
        [enc setBuffer:bufPartial offset:0 atIndex:1];
        [enc setBytes:&p1 length:sizeof(p1) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tgThreads, 1u, 1u)];

        if (groups > 1u) {
            PhaseReduceParamsCPU p2;
            p2.count = (uint32_t)groups;
            [enc setComputePipelineState:st.psoReduceSum];
            [enc setBuffer:bufPartial offset:0 atIndex:0];
            [enc setBuffer:bufOut offset:0 atIndex:1];
            [enc setBytes:&p2 length:sizeof(p2) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tgThreads, 1u, 1u)];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            return -1;
        }

        if (groups == 1u) {
            *out_sum = ((const float *)[bufPartial contents])[0];
        } else {
            *out_sum = ((const float *)[bufOut contents])[0];
        }
        atomic_store_explicit(&st->lastZeroCopyCount, zc, memory_order_release);
        atomic_store_explicit(&st->lastCopyFallbackCount, fb, memory_order_release);
        atomic_fetch_add_explicit(&g_zero_copy_count, zc, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_copy_fallback_count, fb, memory_order_relaxed);
        return 0;
    }
}

int phase_metal_ecs_step_f32(
    phase_metal_ctx_t *ctx,
    float *px,
    float *py,
    float *pz,
    float *vx,
    float *vy,
    float *vz,
    const float *mass,
    float *energy,
    size_t count,
    float dt,
    float damping,
    float gravity
) {
    if (count == 0u) {
        return 0;
    }
    if (!px || !py || !pz || !vx || !vy || !vz || !mass || !energy || count > UINT32_MAX) {
        return -1;
    }

    @autoreleasepool {
        PhaseMetalState *st = retain_state(ctx);
        if (st == nil) {
            return -1;
        }

        uint64_t zc = 0u, fb = 0u;
        size_t bytes = count * sizeof(float);
        PhaseMetalWriteback wb[8];
        id<MTLBuffer> bufs[8];
        bufs[0] = wrap_buffer(st, px, bytes, YES, &wb[0], &zc, &fb);
        bufs[1] = wrap_buffer(st, py, bytes, YES, &wb[1], &zc, &fb);
        bufs[2] = wrap_buffer(st, pz, bytes, YES, &wb[2], &zc, &fb);
        bufs[3] = wrap_buffer(st, vx, bytes, YES, &wb[3], &zc, &fb);
        bufs[4] = wrap_buffer(st, vy, bytes, YES, &wb[4], &zc, &fb);
        bufs[5] = wrap_buffer(st, vz, bytes, YES, &wb[5], &zc, &fb);
        bufs[6] = wrap_buffer(st, (void *)(uintptr_t)mass, bytes, NO, &wb[6], &zc, &fb);
        bufs[7] = wrap_buffer(st, energy, bytes, YES, &wb[7], &zc, &fb);
        for (int i = 0; i < 8; ++i) {
            if (bufs[i] == nil) {
                return -1;
            }
        }

        PhaseEcsParamsCPU params;
        params.count = (uint32_t)count;
        params.dt = dt;
        params.damping = damping;
        params.gravity = gravity;

        id<MTLCommandBuffer> cmd = [st.queue commandBuffer];
        if (cmd == nil) {
            return -1;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            return -1;
        }

        [enc setComputePipelineState:st.psoEcsStep];
        for (NSUInteger i = 0u; i < 8u; ++i) {
            [enc setBuffer:bufs[i] offset:0 atIndex:i];
        }
        [enc setBytes:&params length:sizeof(params) atIndex:8];

        NSUInteger tgSize = 256u;
        NSUInteger numGroups = (count + tgSize - 1u) / tgSize;
        [enc dispatchThreadgroups:MTLSizeMake(numGroups, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tgSize, 1u, 1u)];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            return -1;
        }

        for (int i = 0; i < 8; ++i) {
            sync_writeback(bufs[i], &wb[i]);
        }
        atomic_store_explicit(&st->lastZeroCopyCount, zc, memory_order_release);
        atomic_store_explicit(&st->lastCopyFallbackCount, fb, memory_order_release);
        atomic_fetch_add_explicit(&g_zero_copy_count, zc, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_copy_fallback_count, fb, memory_order_relaxed);
        return 0;
    }
}
