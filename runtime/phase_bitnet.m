#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "phase_bitnet.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * 1:1 Compile-Time Embedded Metal Source (`runtime/phase_bitnet.metal`)
 * Guarantees zero drift and 100% self-contained relocatable Phase binaries!
 * ============================================================================ */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
static const char kPhaseBitnetMetalSource[] = {
#embed "phase_bitnet.metal"
, 0
};
#pragma clang diagnostic pop

/* Exported for runtime self-test verifying 1:1 byte identity with phase_bitnet.metal */
const char *phase_bitnet_gpu_embedded_metal_source(size_t *out_len) {
    if (out_len != NULL) {
        *out_len = sizeof(kPhaseBitnetMetalSource) - 1u;
    }
    return kPhaseBitnetMetalSource;
}

/* ============================================================================
 * Host-Side Mirrors of Metal Parameter Structs (1:1 ABI with phase_bitnet.metal)
 * ============================================================================ */
typedef struct { uint32_t D4, V; } EmbedParams;
typedef struct { uint32_t M, K; float w_scale; uint32_t add_residual; } Tern160M5LinearParams;
typedef struct { uint32_t M_q, M_kv, K; float w_scale; } FusedQkv160M5Params;
typedef struct { uint32_t M_ff, K; float w_scale; } FusedGateUp160M5Params;
typedef struct { uint32_t M, K32; float w_scale; uint32_t add_residual; } Tern200LinearParams;
typedef struct { uint32_t M_q, M_kv, K32; float w_scale; } FusedQkv200Params;
typedef struct { uint32_t M_ff, K32; float w_scale; } FusedGateUp200Params;
typedef struct { uint32_t M, K32; float w_scale; uint32_t add_residual; } Bin100LinearParams;
typedef struct {
    uint32_t n_heads, n_kv_heads, head_dim, seq_len, kv_stride, num_splits;
    float pos_f;
    uint32_t pad0;
} GqaGenParams;
typedef struct { uint32_t V, D, D_vec, v_offset; } LmHeadParams;
typedef struct { uint32_t V, pad0, pad1, pad2; } ArgmaxParams;

typedef struct {
    __fp16 w[8]; /* [0..3] = w03, [4] = w4, [5..7] = 0 */
} Lut5Half16Host;

/* ============================================================================
 * Singleton Metal 4 Pipeline Context
 * ============================================================================ */
@interface PhaseBitnetMetalCtx : NSObject
@property (nonatomic, strong) id<MTLDevice> dev;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLBuffer> bLut5;
@property (nonatomic, strong) id<MTLComputePipelineState> pEmbed;
@property (nonatomic, strong) id<MTLComputePipelineState> pQuantH16;
@property (nonatomic, strong) id<MTLComputePipelineState> pQuantBp;
@property (nonatomic, strong) id<MTLComputePipelineState> pRmsBp;
@property (nonatomic, strong) id<MTLComputePipelineState> pSwigluBp;
@property (nonatomic, strong) id<MTLComputePipelineState> pRmsH16;
@property (nonatomic, strong) id<MTLComputePipelineState> pSwigluH16;
@property (nonatomic, strong) id<MTLComputePipelineState> pFinalRms;
@property (nonatomic, strong) id<MTLComputePipelineState> pLin160_10r;
@property (nonatomic, strong) id<MTLComputePipelineState> pLin160_5r;
@property (nonatomic, strong) id<MTLComputePipelineState> pQkv160;
@property (nonatomic, strong) id<MTLComputePipelineState> pGu160;
@property (nonatomic, strong) id<MTLComputePipelineState> pLin200;
@property (nonatomic, strong) id<MTLComputePipelineState> pQkv200;
@property (nonatomic, strong) id<MTLComputePipelineState> pGu200;
@property (nonatomic, strong) id<MTLComputePipelineState> pLin100B1;
@property (nonatomic, strong) id<MTLComputePipelineState> pRopeKv;
@property (nonatomic, strong) id<MTLComputePipelineState> pRopeKvQ8Fwht;
@property (nonatomic, strong) id<MTLComputePipelineState> pFlashGen;
@property (nonatomic, strong) id<MTLComputePipelineState> pFlashQ8Fwht;
@property (nonatomic, strong) id<MTLComputePipelineState> pFlashF32;
@property (nonatomic, strong) id<MTLComputePipelineState> pFlashRed;
@property (nonatomic, strong) id<MTLComputePipelineState> pLmFp16;
@property (nonatomic, strong) id<MTLComputePipelineState> pLmT200;
@property (nonatomic, strong) id<MTLComputePipelineState> pLmT160;
@property (nonatomic, strong) id<MTLComputePipelineState> pArgmax1;
@property (nonatomic, strong) id<MTLComputePipelineState> pArgmax2;
@end

@implementation PhaseBitnetMetalCtx
@end

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        fprintf(stderr, "phase_bitnet: missing Metal function %s\n", [name UTF8String]);
        abort();
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        fprintf(stderr, "phase_bitnet: PSO build failed for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
        abort();
    }
    return pso;
}

static PhaseBitnetMetalCtx *bitnet_metal_ctx(void) {
    static PhaseBitnetMetalCtx *s_ctx = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "phase_bitnet: no Metal GPU device available\n");
                abort();
            }
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            if (queue == nil) {
                fprintf(stderr, "phase_bitnet: failed to create MTLCommandQueue\n");
                abort();
            }
            NSString *src = [[NSString alloc] initWithBytes:kPhaseBitnetMetalSource
                                                     length:sizeof(kPhaseBitnetMetalSource) - 1u
                                                   encoding:NSUTF8StringEncoding];
            NSError *err = nil;
            id<MTLLibrary> libFast = [dev newLibraryWithSource:src options:nil error:&err];
            if (libFast == nil) {
                fprintf(stderr, "phase_bitnet: Metal fast compile failed: %s\n",
                        [[err localizedDescription] UTF8String]);
                abort();
            }
            MTLCompileOptions *safeOpts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                safeOpts.mathMode = MTLMathModeSafe;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                safeOpts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            id<MTLLibrary> libSafe = [dev newLibraryWithSource:src options:safeOpts error:&err];
            if (libSafe == nil) {
                fprintf(stderr, "phase_bitnet: Metal safe compile failed: %s\n",
                        [[err localizedDescription] UTF8String]);
                abort();
            }

            PhaseBitnetMetalCtx *ctx = [[PhaseBitnetMetalCtx alloc] init];
            ctx.dev = dev;
            ctx.queue = queue;

            /* Build clamped 256-entry Lut5Half16 table (243..255 safely clamp to {0,0,0,0,0}) */
            id<MTLBuffer> bLut = [dev newBufferWithLength:256u * sizeof(Lut5Half16Host)
                                                  options:MTLResourceStorageModeShared];
            Lut5Half16Host *lut = (Lut5Half16Host *)bLut.contents;
            memset(lut, 0, 256u * sizeof(Lut5Half16Host));
            for (int b = 0; b < 256; b++) {
                int v = (b < 243) ? b : 121;
                for (int j = 0; j < 5; j++) {
                    lut[b].w[j] = (__fp16)((v % 3) - 1);
                    v /= 3;
                }
            }
            ctx.bLut5 = bLut;

            /* Safe-math pipelines for Neumaier-compensated norms/quantizers & RoPE/FlashDecoding */
            ctx.pEmbed      = make_pso(dev, libFast, @"gpu_embed_lookup_f16_to_f32");
            ctx.pQuantH16   = make_pso(dev, libSafe, @"gpu_quant_f32_to_h16");
            ctx.pQuantBp    = make_pso(dev, libSafe, @"gpu_quant_f32_to_bp");
            ctx.pRmsBp      = make_pso(dev, libSafe, @"gpu_rmsnorm_quant_bp");
            ctx.pSwigluBp   = make_pso(dev, libSafe, @"gpu_swiglu_subln_quant_bp");
            ctx.pRmsH16     = make_pso(dev, libSafe, @"gpu_rmsnorm_quant_h16");
            ctx.pSwigluH16  = make_pso(dev, libSafe, @"gpu_swiglu_subln_quant_h16");
            ctx.pFinalRms   = make_pso(dev, libSafe, @"gpu_final_rmsnorm");
            /* Full-speed pipelines for exact integer/FP16-FMA matmul & argmax kernels */
            ctx.pLin160_10r = make_pso(dev, libFast, @"gpu_bitnet_160_m5_linear_10r");
            ctx.pLin160_5r  = make_pso(dev, libFast, @"gpu_bitnet_160_m5_linear_5r");
            ctx.pQkv160     = make_pso(dev, libFast, @"gpu_bitnet_160_m5_qkv");
            ctx.pGu160      = make_pso(dev, libFast, @"gpu_bitnet_160_m5_gate_up");
            ctx.pLin200     = make_pso(dev, libFast, @"gpu_bitnet_200_popcnt_linear");
            ctx.pQkv200     = make_pso(dev, libFast, @"gpu_bitnet_200_qkv");
            ctx.pGu200      = make_pso(dev, libFast, @"gpu_bitnet_200_gate_up");
            ctx.pLin100B1   = make_pso(dev, libFast, @"gpu_bitnet_100_b1_linear");
            ctx.pRopeKv       = make_pso(dev, libSafe, @"gpu_rope_update_kv");
            ctx.pRopeKvQ8Fwht = make_pso(dev, libSafe, @"gpu_rope_update_kv_q8_fwht_v11");
            ctx.pFlashGen     = make_pso(dev, libSafe, @"gpu_flashdecoding_splitk_gen");
            ctx.pFlashQ8Fwht  = make_pso(dev, libSafe, @"gpu_flashdecoding_splitk_gen_v11_q8_fwht_blk4");
            ctx.pFlashF32     = make_pso(dev, libSafe, @"gpu_flashdecoding_splitk_f32");
            ctx.pFlashRed     = make_pso(dev, libSafe, @"gpu_flashdecoding_splitk_reduce_gen");
            ctx.pLmFp16       = make_pso(dev, libFast, @"metal_fp16_lm_head");
            ctx.pLmT200       = make_pso(dev, libFast, @"metal_tern200_lm_head");
            ctx.pLmT160       = make_pso(dev, libFast, @"metal_tern160_m5_lm_head");
            /* Compile argmax under libSafe so isnan() guards are never elided by fast-math */
            ctx.pArgmax1      = make_pso(dev, libSafe, @"gpu_argmax_stage1");
            ctx.pArgmax2      = make_pso(dev, libSafe, @"gpu_argmax_stage2");

            s_ctx = ctx;
        }
    });
    return s_ctx;
}

static inline uint64_t m5_splitmix64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float m5_prng_f32(uint64_t *s, float lo, float hi) {
    double u = (double)(m5_splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (double)(hi - lo));
}

static inline uint32_t choose_num_splits(uint32_t seq_len) {
    if (seq_len >= 4096u) return 32u;
    if (seq_len >= 1024u) return 16u;
    if (seq_len >= 256u) return 8u;
    if (seq_len >= 64u) return 4u;
    return 1u;
}

/* Exact CPU mirror of Wave 5 `bitnet_v11` In-Register Near-Bent Signed FWHT (`R = H_128 * D_bent`) */
static inline float cpu_bent_sign_128(uint32_t d) {
    uint32_t p = ((d & 1u) & ((d >> 3u) & 1u))
               ^ (((d >> 1u) & 1u) & ((d >> 4u) & 1u))
               ^ (((d >> 2u) & 1u) & ((d >> 5u) & 1u))
               ^ (((d >> 6u) & 1u) & (d & 1u));
    return (p != 0u) ? -1.0f : 1.0f;
}

static void cpu_bent_fwht128_quant_i8(const float *src128, int8_t *dst128, float *scale_out) {
    float buf[128];
    for (uint32_t d = 0u; d < 128u; d++) {
        float v = isfinite(src128[d]) ? src128[d] : 0.0f;
        buf[d] = v * cpu_bent_sign_128(d);
    }
    for (uint32_t h = 1u; h < 128u; h <<= 1) {
        for (uint32_t i = 0u; i < 128u; i += (h << 1)) {
            for (uint32_t j = 0u; j < h; j++) {
                float a = buf[i + j];
                float b = buf[i + j + h];
                float s = a + b;
                float d = a - b;
                buf[i + j]     = isfinite(s) ? s : 0.0f;
                buf[i + j + h] = isfinite(d) ? d : 0.0f;
            }
        }
    }
    const float inv_sqrt128 = 0.08838834764831844f;
    float mx = 1e-35f;
    for (uint32_t d = 0u; d < 128u; d++) {
        float v = buf[d] * inv_sqrt128;
        buf[d] = isfinite(v) ? v : 0.0f;
        float av = fabsf(buf[d]);
        if (av > mx) mx = av;
    }
    float sc = mx / 127.0f;
    float inv = 127.0f / mx;
    if (!isfinite(inv)) inv = 0.0f;
    *scale_out = sc;
    for (uint32_t d = 0u; d < 128u; d++) {
        float qf = buf[d] * inv;
        if (!isfinite(qf)) qf = 0.0f;
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        dst128[d] = (int8_t)(int)rintf(qf);
    }
}

static inline bool bitnet_mul_overflow_sz(size_t a, size_t b, size_t *out) {
    return __builtin_mul_overflow(a, b, out);
}

static inline bool bitnet_mul3_overflow_sz(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab = 0u;
    if (__builtin_mul_overflow(a, b, &ab)) return true;
    return __builtin_mul_overflow(ab, c, out);
}

static inline id<MTLBuffer> bitnet_new_buf_checked(id<MTLDevice> dev, size_t bytes) {
    if (dev == nil || bytes == 0u) return nil;
    uint64_t max_len = (uint64_t)dev.maxBufferLength;
    if (max_len > 0ULL && (uint64_t)bytes > max_len) return nil;
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

/* ============================================================================
 * 1. Direct `tensor<t2>` and `tensor<b1>` Metal 4 GPU GEMV & MatMul
 * ============================================================================ */
void phase_bitnet_gpu_gemv_t2(
    const phase_bitnet_t2_t *w,
    const float *x,
    float *y,
    float w_scale
) {
    if (w == NULL || x == NULL || y == NULL) return;
    size_t M = phase_bitnet_cpu_t2_rows(w);
    size_t K = phase_bitnet_cpu_t2_cols(w);
    const uint8_t *w160 = phase_bitnet_cpu_t2_data_160m5(w);
    if (M == 0u || K == 0u || w160 == NULL) return;
    if (!isfinite(w_scale)) {
        memset(y, 0, M * sizeof(float));
        return;
    }
    if (M > (size_t)UINT32_MAX || K > (size_t)UINT32_MAX - 15u) return;

    @autoreleasepool {
        PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
        if (ctx == nil || ctx.dev == nil || ctx.queue == nil) return;
        size_t K_pad16 = (K + 15u) & ~(size_t)15u;
        size_t bytes_w = phase_bitnet_cpu_t2_bytes_160bpw(w);
        size_t x_bytes = 0u, xqh_bytes = 0u, y_bytes = 0u;
        if (bytes_w == 0u
            || bitnet_mul_overflow_sz(K, sizeof(float), &x_bytes)
            || bitnet_mul_overflow_sz(K_pad16, sizeof(__fp16), &xqh_bytes)
            || bitnet_mul_overflow_sz(M, sizeof(float), &y_bytes)) {
            return;
        }

        id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:w160
                                                length:bytes_w
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x
                                                length:x_bytes
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXqh = [ctx.dev newBufferWithLength:xqh_bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAsc = [ctx.dev newBufferWithLength:sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:y_bytes
                                               options:MTLResourceStorageModeShared];
        if (!bW || !bX || !bXqh || !bAsc || !bY) return;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return;

        uint32_t Ku = (uint32_t)K;
        [enc setComputePipelineState:ctx.pQuantH16];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bXqh offset:0 atIndex:1];
        [enc setBuffer:bAsc offset:0 atIndex:2];
        [enc setBytes:&Ku length:sizeof(Ku) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        Tern160M5LinearParams lp = { (uint32_t)M, (uint32_t)K_pad16, w_scale, 0u };
        size_t n_grps = (M + 4u) / 5u;
        if (M <= 6144u) {
            size_t n_tgs = (n_grps + 7u) / 8u;
            [enc setComputePipelineState:ctx.pLin160_5r];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bXqh offset:0 atIndex:1];
            [enc setBuffer:bAsc offset:0 atIndex:2];
            [enc setBuffer:bY offset:0 atIndex:3];
            [enc setBuffer:ctx.bLut5 offset:0 atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            size_t n_sgs = (n_grps + 1u) / 2u;
            size_t n_tgs = (n_sgs + 7u) / 8u;
            [enc setComputePipelineState:ctx.pLin160_10r];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bXqh offset:0 atIndex:1];
            [enc setBuffer:bAsc offset:0 atIndex:2];
            [enc setBuffer:bY offset:0 atIndex:3];
            [enc setBuffer:ctx.bLut5 offset:0 atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(y, bY.contents, M * sizeof(float));
    }
}

void phase_bitnet_gpu_matmul_t2(
    const phase_bitnet_t2_t *w,
    const float *X,
    float *Y,
    size_t N,
    float w_scale
) {
    if (w == NULL || X == NULL || Y == NULL || N == 0u) return;
    size_t M = phase_bitnet_cpu_t2_rows(w);
    size_t K = phase_bitnet_cpu_t2_cols(w);
    const uint8_t *w160 = phase_bitnet_cpu_t2_data_160m5(w);
    if (M == 0u || K == 0u || w160 == NULL) return;
    if (!isfinite(w_scale)) {
        size_t total = 0u;
        if (!bitnet_mul3_overflow_sz(M, N, sizeof(float), &total)) memset(Y, 0, total);
        return;
    }
    if (M > (size_t)UINT32_MAX || K > (size_t)UINT32_MAX - 15u || N > (size_t)UINT32_MAX) return;
    if (N == 1u) {
        phase_bitnet_gpu_gemv_t2(w, X, Y, w_scale);
        return;
    }

    @autoreleasepool {
        PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
        if (ctx == nil || ctx.dev == nil || ctx.queue == nil) return;
        size_t K_pad16 = (K + 15u) & ~(size_t)15u;
        size_t bytes_w = phase_bitnet_cpu_t2_bytes_160bpw(w);
        size_t x_raw = 0u, xq_raw = 0u, y_raw = 0u;
        if (bytes_w == 0u
            || bitnet_mul_overflow_sz(K, sizeof(float), &x_raw)
            || bitnet_mul_overflow_sz(K_pad16, sizeof(__fp16), &xq_raw)
            || bitnet_mul_overflow_sz(M, sizeof(float), &y_raw)
            || x_raw > SIZE_MAX - 255u || xq_raw > SIZE_MAX - 255u || y_raw > SIZE_MAX - 255u) {
            return;
        }
        size_t x_stride = ((x_raw + 255u) & ~(size_t)255u);
        size_t xq_stride = ((xq_raw + 255u) & ~(size_t)255u);
        size_t y_stride = ((y_raw + 255u) & ~(size_t)255u);
        size_t sc_stride = 256u;
        size_t bx_len = 0u, bxq_len = 0u, bsc_len = 0u, by_len = 0u;
        if (bitnet_mul_overflow_sz(N, x_stride, &bx_len)
            || bitnet_mul_overflow_sz(N, xq_stride, &bxq_len)
            || bitnet_mul_overflow_sz(N, sc_stride, &bsc_len)
            || bitnet_mul_overflow_sz(N, y_stride, &by_len)) {
            return;
        }

        id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:w160
                                                length:bytes_w
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [ctx.dev newBufferWithLength:bx_len options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXqh = [ctx.dev newBufferWithLength:bxq_len options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAsc = [ctx.dev newBufferWithLength:bsc_len options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:by_len options:MTLResourceStorageModeShared];
        if (!bW || !bX || !bXqh || !bAsc || !bY) return;

        uint8_t *x_base = (uint8_t *)bX.contents;
        for (size_t n = 0; n < N; n++) {
            float *dst = (float *)(x_base + n * x_stride);
            for (size_t k = 0; k < K; k++) dst[k] = X[k * N + n];
        }

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return;
        uint32_t Ku = (uint32_t)K;
        Tern160M5LinearParams lp = { (uint32_t)M, (uint32_t)K_pad16, w_scale, 0u };
        size_t n_grps = (M + 4u) / 5u;
        bool use_5r = (M <= 6144u);
        size_t n_tgs = use_5r ? ((n_grps + 7u) / 8u) : ((((n_grps + 1u) / 2u) + 7u) / 8u);

        for (size_t n = 0; n < N; n++) {
            [enc setComputePipelineState:ctx.pQuantH16];
            [enc setBuffer:bX offset:n * x_stride atIndex:0];
            [enc setBuffer:bXqh offset:n * xq_stride atIndex:1];
            [enc setBuffer:bAsc offset:n * sc_stride atIndex:2];
            [enc setBytes:&Ku length:sizeof(Ku) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:(use_5r ? ctx.pLin160_5r : ctx.pLin160_10r)];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bXqh offset:n * xq_stride atIndex:1];
            [enc setBuffer:bAsc offset:n * sc_stride atIndex:2];
            [enc setBuffer:bY offset:n * y_stride atIndex:3];
            [enc setBuffer:ctx.bLut5 offset:0 atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const uint8_t *y_base = (const uint8_t *)bY.contents;
        for (size_t n = 0; n < N; n++) {
            const float *src = (const float *)(y_base + n * y_stride);
            for (size_t m = 0; m < M; m++) Y[m * N + n] = src[m];
        }
    }
}

void phase_bitnet_gpu_gemv_b1(
    const phase_bitnet_b1_t *w,
    const float *x,
    float *y,
    float w_scale
) {
    if (w == NULL || x == NULL || y == NULL) return;
    size_t M = phase_bitnet_cpu_b1_rows(w);
    size_t K = phase_bitnet_cpu_b1_cols(w);
    const uint32_t *w100 = phase_bitnet_cpu_b1_data_100rm(w);
    if (M == 0u || K == 0u || w100 == NULL) return;
    if (!isfinite(w_scale)) {
        memset(y, 0, M * sizeof(float));
        return;
    }
    if (M > (size_t)UINT32_MAX || K > (size_t)UINT32_MAX - 31u) return;

    @autoreleasepool {
        PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
        if (ctx == nil || ctx.dev == nil || ctx.queue == nil) return;
        size_t K32 = (K + 31u) >> 5;
        size_t bytes_w = phase_bitnet_cpu_b1_bytes_100bpw(w);
        size_t x_bytes = 0u, xbp_bytes = 0u, y_bytes = 0u;
        if (bytes_w == 0u
            || bitnet_mul_overflow_sz(K, sizeof(float), &x_bytes)
            || bitnet_mul3_overflow_sz(K32, 8u, sizeof(uint32_t), &xbp_bytes)
            || bitnet_mul_overflow_sz(M, sizeof(float), &y_bytes)) {
            return;
        }

        id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:w100
                                                length:bytes_w
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x
                                                length:x_bytes
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXbp = [ctx.dev newBufferWithLength:xbp_bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAsc = [ctx.dev newBufferWithLength:sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:y_bytes
                                               options:MTLResourceStorageModeShared];
        if (!bW || !bX || !bXbp || !bAsc || !bY) return;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return;

        uint32_t Ku = (uint32_t)K;
        [enc setComputePipelineState:ctx.pQuantBp];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bXbp offset:0 atIndex:1];
        [enc setBuffer:bAsc offset:0 atIndex:2];
        [enc setBytes:&Ku length:sizeof(Ku) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        Bin100LinearParams bp = { (uint32_t)M, (uint32_t)K32, w_scale, 0u };
        size_t n_sgs = (M + 3u) / 4u;
        size_t n_tgs = (n_sgs + 7u) / 8u;
        [enc setComputePipelineState:ctx.pLin100B1];
        [enc setBuffer:bW offset:0 atIndex:0];
        [enc setBuffer:bXbp offset:0 atIndex:1];
        [enc setBuffer:bAsc offset:0 atIndex:2];
        [enc setBuffer:bY offset:0 atIndex:3];
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(y, bY.contents, M * sizeof(float));
    }
}

void phase_bitnet_gpu_matmul_b1(
    const phase_bitnet_b1_t *w,
    const float *X,
    float *Y,
    size_t N,
    float w_scale
) {
    if (w == NULL || X == NULL || Y == NULL || N == 0u) return;
    size_t M = phase_bitnet_cpu_b1_rows(w);
    size_t K = phase_bitnet_cpu_b1_cols(w);
    const uint32_t *w100 = phase_bitnet_cpu_b1_data_100rm(w);
    if (M == 0u || K == 0u || w100 == NULL) return;
    if (!isfinite(w_scale)) {
        size_t total = 0u;
        if (!bitnet_mul3_overflow_sz(M, N, sizeof(float), &total)) memset(Y, 0, total);
        return;
    }
    if (M > (size_t)UINT32_MAX || K > (size_t)UINT32_MAX - 31u || N > (size_t)UINT32_MAX) return;
    if (N == 1u) {
        phase_bitnet_gpu_gemv_b1(w, X, Y, w_scale);
        return;
    }

    @autoreleasepool {
        PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
        if (ctx == nil || ctx.dev == nil || ctx.queue == nil) return;
        size_t K32 = (K + 31u) >> 5;
        size_t bytes_w = phase_bitnet_cpu_b1_bytes_100bpw(w);
        size_t x_raw = 0u, xbp_raw = 0u, y_raw = 0u;
        if (bytes_w == 0u
            || bitnet_mul_overflow_sz(K, sizeof(float), &x_raw)
            || bitnet_mul3_overflow_sz(K32, 8u, sizeof(uint32_t), &xbp_raw)
            || bitnet_mul_overflow_sz(M, sizeof(float), &y_raw)
            || x_raw > SIZE_MAX - 255u || xbp_raw > SIZE_MAX - 255u || y_raw > SIZE_MAX - 255u) {
            return;
        }
        size_t x_stride = ((x_raw + 255u) & ~(size_t)255u);
        size_t xbp_stride = ((xbp_raw + 255u) & ~(size_t)255u);
        size_t y_stride = ((y_raw + 255u) & ~(size_t)255u);
        size_t sc_stride = 256u;
        size_t bx_len = 0u, bxbp_len = 0u, bsc_len = 0u, by_len = 0u;
        if (bitnet_mul_overflow_sz(N, x_stride, &bx_len)
            || bitnet_mul_overflow_sz(N, xbp_stride, &bxbp_len)
            || bitnet_mul_overflow_sz(N, sc_stride, &bsc_len)
            || bitnet_mul_overflow_sz(N, y_stride, &by_len)) {
            return;
        }

        id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:w100
                                                length:bytes_w
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [ctx.dev newBufferWithLength:bx_len options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXbp = [ctx.dev newBufferWithLength:bxbp_len options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAsc = [ctx.dev newBufferWithLength:bsc_len options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:by_len options:MTLResourceStorageModeShared];
        if (!bW || !bX || !bXbp || !bAsc || !bY) return;

        uint8_t *x_base = (uint8_t *)bX.contents;
        for (size_t n = 0; n < N; n++) {
            float *dst = (float *)(x_base + n * x_stride);
            for (size_t k = 0; k < K; k++) dst[k] = X[k * N + n];
        }

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return;
        uint32_t Ku = (uint32_t)K;
        Bin100LinearParams bp = { (uint32_t)M, (uint32_t)K32, w_scale, 0u };
        size_t n_sgs = (M + 3u) / 4u;
        size_t n_tgs = (n_sgs + 7u) / 8u;

        for (size_t n = 0; n < N; n++) {
            [enc setComputePipelineState:ctx.pQuantBp];
            [enc setBuffer:bX offset:n * x_stride atIndex:0];
            [enc setBuffer:bXbp offset:n * xbp_stride atIndex:1];
            [enc setBuffer:bAsc offset:n * sc_stride atIndex:2];
            [enc setBytes:&Ku length:sizeof(Ku) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pLin100B1];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bXbp offset:n * xbp_stride atIndex:1];
            [enc setBuffer:bAsc offset:n * sc_stride atIndex:2];
            [enc setBuffer:bY offset:n * y_stride atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const uint8_t *y_base = (const uint8_t *)bY.contents;
        for (size_t n = 0; n < N; n++) {
            const float *src = (const float *)(y_base + n * y_stride);
            for (size_t m = 0; m < M; m++) Y[m * N + n] = src[m];
        }
    }
}

/* ============================================================================
 * 2. Standalone Race-Free Generalized FlashDecoding Split-K on Metal 4 GPU
 * ============================================================================ */
int64_t phase_bitnet_gpu_flash_gqa_decode(
    const float *q,
    const float *k_cache,
    const float *v_cache,
    float *out,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t seq_len,
    size_t kv_stride,
    size_t pos
) {
    if (q == NULL || k_cache == NULL || v_cache == NULL || out == NULL) return -1;
    if (n_heads == 0u || n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u) return -2;
    if (head_dim == 0u || head_dim > 256u || (head_dim & 3u) != 0u) return -3;
    if (seq_len == 0u || kv_stride < seq_len || seq_len > (size_t)UINT32_MAX || kv_stride > (size_t)UINT32_MAX
        || n_heads > (size_t)UINT32_MAX || n_kv_heads > (size_t)UINT32_MAX) return -4;

    @autoreleasepool {
        PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
        if (ctx == nil || ctx.dev == nil || ctx.queue == nil) return -5;
        uint32_t ns = choose_num_splits((uint32_t)seq_len);
        size_t q_bytes = 0u, kv_slots = 0u, kv_bytes = 0u, pm_bytes = 0u, po_bytes = 0u;
        if (bitnet_mul3_overflow_sz(n_heads, head_dim, sizeof(float), &q_bytes)
            || bitnet_mul_overflow_sz(n_kv_heads, kv_stride, &kv_slots)
            || bitnet_mul3_overflow_sz(kv_slots, head_dim, sizeof(float), &kv_bytes)
            || bitnet_mul3_overflow_sz(n_heads, (size_t)ns, sizeof(float), &pm_bytes)
            || bitnet_mul_overflow_sz(pm_bytes, head_dim, &po_bytes)) {
            return -5;
        }

        id<MTLBuffer> bQ = [ctx.dev newBufferWithBytes:q length:q_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bK = [ctx.dev newBufferWithBytes:k_cache length:kv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV = [ctx.dev newBufferWithBytes:v_cache length:kv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPm = [ctx.dev newBufferWithLength:pm_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPl = [ctx.dev newBufferWithLength:pm_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPo = [ctx.dev newBufferWithLength:po_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        if (!bQ || !bK || !bV || !bPm || !bPl || !bPo || !bOut) return -5;

        GqaGenParams gp = {
            (uint32_t)n_heads, (uint32_t)n_kv_heads, (uint32_t)head_dim,
            (uint32_t)seq_len, (uint32_t)kv_stride, ns, (float)pos, 0u
        };

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return -5;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -5;

        uint32_t sgs_tg = (ns < 4u) ? ns : 4u;
        uint32_t tg_x = (ns + sgs_tg - 1u) / sgs_tg;
        [enc setComputePipelineState:ctx.pFlashF32];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bPm offset:0 atIndex:3];
        [enc setBuffer:bPl offset:0 atIndex:4];
        [enc setBuffer:bPo offset:0 atIndex:5];
        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, n_kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(sgs_tg * 32u, 1, 1)];

        /* Strict `tg_size == 32u` enforced by gpu_flashdecoding_splitk_reduce_gen! */
        [enc setComputePipelineState:ctx.pFlashRed];
        [enc setBuffer:bPm offset:0 atIndex:0];
        [enc setBuffer:bPl offset:0 atIndex:1];
        [enc setBuffer:bPo offset:0 atIndex:2];
        [enc setBuffer:bOut offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -6;
        memcpy(out, bOut.contents, q_bytes);
    }
    return 0;
}

int64_t phase_bitnet_gpu_flash_gqa_q8_fwht_decode(
    const float *q,
    const float *k_cache,
    const float *v_cache,
    float *out,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t seq_len,
    size_t kv_stride
) {
    if (q == NULL || k_cache == NULL || v_cache == NULL || out == NULL) return -1;
    if (n_heads == 0u || n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u) return -2;
    /* Explicit Wave 5 Near-Bent FWHT guard: requires head_dim == 128 exactly! */
    if (head_dim != 128u) return -3;
    if (seq_len == 0u || kv_stride < seq_len || seq_len > (size_t)UINT32_MAX || kv_stride > (size_t)UINT32_MAX
        || n_heads > (size_t)UINT32_MAX || n_kv_heads > (size_t)UINT32_MAX) return -4;

    @autoreleasepool {
        PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
        if (ctx == nil || ctx.dev == nil || ctx.queue == nil) return -5;
        uint32_t ns = choose_num_splits((uint32_t)seq_len);
        size_t q_bytes = 0u, kv_slots = 0u, kv_q8_bytes = 0u, kv_sc_bytes = 0u, pm_bytes = 0u, po_bytes = 0u;
        if (bitnet_mul3_overflow_sz(n_heads, 128u, sizeof(float), &q_bytes)
            || bitnet_mul_overflow_sz(n_kv_heads, kv_stride, &kv_slots)
            || bitnet_mul3_overflow_sz(kv_slots, 128u, sizeof(int8_t), &kv_q8_bytes)
            || bitnet_mul_overflow_sz(kv_slots, sizeof(float), &kv_sc_bytes)
            || bitnet_mul3_overflow_sz(n_heads, (size_t)ns, sizeof(float), &pm_bytes)
            || bitnet_mul_overflow_sz(pm_bytes, 128u, &po_bytes)) {
            return -5;
        }

        id<MTLBuffer> bQ = [ctx.dev newBufferWithBytes:q length:q_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bKq = [ctx.dev newBufferWithLength:kv_q8_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bVq = [ctx.dev newBufferWithLength:kv_q8_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bKsc = [ctx.dev newBufferWithLength:kv_sc_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bVsc = [ctx.dev newBufferWithLength:kv_sc_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPm = [ctx.dev newBufferWithLength:pm_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPl = [ctx.dev newBufferWithLength:pm_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPo = [ctx.dev newBufferWithLength:po_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        if (!bQ || !bKq || !bVq || !bKsc || !bVsc || !bPm || !bPl || !bPo || !bOut) return -5;

        int8_t *kq = (int8_t *)bKq.contents;
        int8_t *vq = (int8_t *)bVq.contents;
        float *ksc = (float *)bKsc.contents;
        float *vsc = (float *)bVsc.contents;
        memset(kq, 0, kv_q8_bytes);
        memset(vq, 0, kv_q8_bytes);
        memset(ksc, 0, kv_sc_bytes);
        memset(vsc, 0, kv_sc_bytes);
        for (size_t kvh = 0u; kvh < n_kv_heads; kvh++) {
            for (size_t s = 0u; s < seq_len; s++) {
                size_t pos_idx = kvh * kv_stride + s;
                cpu_bent_fwht128_quant_i8(k_cache + pos_idx * 128u, kq + pos_idx * 128u, ksc + pos_idx);
                cpu_bent_fwht128_quant_i8(v_cache + pos_idx * 128u, vq + pos_idx * 128u, vsc + pos_idx);
            }
        }

        GqaGenParams gp = {
            (uint32_t)n_heads, (uint32_t)n_kv_heads, 128u,
            (uint32_t)seq_len, (uint32_t)kv_stride, ns, 0.0f, 0u
        };

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return -5;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -5;

        uint32_t sgs_tg = (ns < 4u) ? ns : 4u;
        uint32_t tg_x = (ns + sgs_tg - 1u) / sgs_tg;
        [enc setComputePipelineState:ctx.pFlashQ8Fwht];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bKq offset:0 atIndex:1];
        [enc setBuffer:bVq offset:0 atIndex:2];
        [enc setBuffer:bKsc offset:0 atIndex:3];
        [enc setBuffer:bVsc offset:0 atIndex:4];
        [enc setBuffer:bPm offset:0 atIndex:5];
        [enc setBuffer:bPl offset:0 atIndex:6];
        [enc setBuffer:bPo offset:0 atIndex:7];
        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, n_kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(sgs_tg * 32u, 1, 1)];

        [enc setComputePipelineState:ctx.pFlashRed];
        [enc setBuffer:bPm offset:0 atIndex:0];
        [enc setBuffer:bPl offset:0 atIndex:1];
        [enc setBuffer:bPo offset:0 atIndex:2];
        [enc setBuffer:bOut offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -6;
        memcpy(out, bOut.contents, q_bytes);
    }
    return 0;
}

/* ============================================================================
 * 3. Unbiased Disjoint Dual-Format Weight Generation Helpers (`1.60b` + `2.00b`)
 * ============================================================================ */
static void gen_unbiased_dual_matrix(
    id<MTLDevice> dev,
    size_t M,
    size_t K,
    uint64_t seed,
    id<MTLBuffer> __strong *out160,
    id<MTLBuffer> __strong *out200
) {
    *out160 = nil;
    *out200 = nil;
    if (dev == nil || M == 0u || K == 0u || M > SIZE_MAX - 4u || K > SIZE_MAX - 31u) return;
    size_t n_grps = (M + 4u) / 5u;
    size_t K_pad16 = (K + 15u) & ~(size_t)15u;
    size_t K32 = (K + 31u) >> 5;
    size_t bytes160 = 0u, bytes200 = 0u;
    if (bitnet_mul_overflow_sz(n_grps, K_pad16, &bytes160)
        || bitnet_mul3_overflow_sz(M, K32, 8u, &bytes200)) {
        return;
    }
    id<MTLBuffer> b160 = bitnet_new_buf_checked(dev, bytes160);
    id<MTLBuffer> b200 = bitnet_new_buf_checked(dev, bytes200);
    if (!b160 || !b200) {
        return;
    }
    uint8_t *w160 = (uint8_t *)b160.contents;
    uint32_t *w200 = (uint32_t *)b200.contents;
    memset(w160, 121, bytes160);
    memset(w200, 0, bytes200);

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    size_t chunks = (n_grps >= 64u) ? 8u : 1u;
    dispatch_apply(chunks, q, ^(size_t c) {
        size_t g0 = c * n_grps / chunks;
        size_t g1 = (c + 1u) * n_grps / chunks;
        uint64_t rng = seed ^ ((uint64_t)(c + 1u) * 0x9e3779b97f4a7c15ULL);
        for (size_t g = g0; g < g1; g++) {
            uint8_t *dst160 = w160 + g * K_pad16;
            size_t rbase = g * 5u;
            size_t rcnt = (rbase + 5u <= M) ? 5u : (M - rbase);
            for (size_t k = 0; k < K; k++) {
                uint8_t code = phase_bitnet_cpu_draw_trit5_unbiased(&rng);
                int t[5];
                int v = (int)code;
                for (int j = 0; j < 5; j++) {
                    t[j] = (v % 3) - 1;
                    v /= 3;
                }
                /* Zero out inactive rows beyond M so both representations match 1:1 */
                if (rcnt < 5u) {
                    for (size_t j = rcnt; j < 5u; j++) t[j] = 0;
                    int clean = 0, p3 = 1;
                    for (int j = 0; j < 5; j++) {
                        clean += (t[j] + 1) * p3;
                        p3 *= 3;
                    }
                    code = (uint8_t)clean;
                }
                dst160[k] = code;
                size_t k32 = k >> 5;
                uint32_t bit = 1u << (k & 31u);
                for (size_t j = 0; j < rcnt; j++) {
                    uint32_t *dst200 = w200 + ((rbase + j) * K32 + k32) * 2u;
                    if (t[j] > 0) dst200[0] |= bit;
                    else if (t[j] < 0) dst200[1] |= bit;
                }
            }
        }
    });

    *out160 = b160;
    *out200 = b200;
}

static id<MTLBuffer> gen_unbiased_160_only(id<MTLDevice> dev, size_t M, size_t K, uint64_t seed) {
    if (dev == nil || M == 0u || K == 0u || M > SIZE_MAX - 4u || K > SIZE_MAX - 15u) return nil;
    size_t n_grps = (M + 4u) / 5u;
    size_t K_pad16 = (K + 15u) & ~(size_t)15u;
    size_t bytes160 = 0u;
    if (bitnet_mul_overflow_sz(n_grps, K_pad16, &bytes160)) return nil;
    id<MTLBuffer> b160 = bitnet_new_buf_checked(dev, bytes160);
    if (!b160) return nil;
    uint8_t *w160 = (uint8_t *)b160.contents;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    size_t chunks = (n_grps >= 64u) ? 8u : 1u;
    dispatch_apply(chunks, q, ^(size_t c) {
        size_t g0 = c * n_grps / chunks;
        size_t g1 = (c + 1u) * n_grps / chunks;
        uint64_t rng = seed ^ ((uint64_t)(c + 1u) * 0x9e3779b97f4a7c15ULL);
        for (size_t g = g0; g < g1; g++) {
            uint8_t *dst = w160 + g * K_pad16;
            for (size_t k = 0; k < K; k++) {
                dst[k] = phase_bitnet_cpu_draw_trit5_unbiased(&rng);
            }
            for (size_t k = K; k < K_pad16; k++) dst[k] = 121u;
        }
    });
    return b160;
}

static id<MTLBuffer> gen_unbiased_200_only(id<MTLDevice> dev, size_t M, size_t K, uint64_t seed) {
    if (dev == nil || M == 0u || K == 0u || K > SIZE_MAX - 31u) return nil;
    size_t K32 = (K + 31u) >> 5;
    size_t bytes200 = 0u;
    if (bitnet_mul3_overflow_sz(M, K32, 8u, &bytes200)) return nil;
    id<MTLBuffer> b200 = bitnet_new_buf_checked(dev, bytes200);
    if (!b200) return nil;
    uint32_t *w200 = (uint32_t *)b200.contents;
    memset(w200, 0, bytes200);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    size_t chunks = (M >= 64u) ? 8u : 1u;
    dispatch_apply(chunks, q, ^(size_t c) {
        size_t r0 = c * M / chunks;
        size_t r1 = (c + 1u) * M / chunks;
        uint64_t rng = seed ^ ((uint64_t)(c + 1u) * 0x9e3779b97f4a7c15ULL);
        for (size_t r = r0; r < r1; r++) {
            uint32_t *row = w200 + r * K32 * 2u;
            for (size_t k = 0; k < K; k += 5u) {
                uint8_t code = phase_bitnet_cpu_draw_trit5_unbiased(&rng);
                int v = (int)code;
                for (size_t j = 0; j < 5u && (k + j) < K; j++) {
                    int t = (v % 3) - 1;
                    v /= 3;
                    size_t kk = k + j;
                    size_t k32 = kk >> 5;
                    uint32_t bit = 1u << (kk & 31u);
                    if (t > 0) row[k32 * 2u + 0u] |= bit;
                    else if (t < 0) row[k32 * 2u + 1u] |= bit;
                }
            }
        }
    });
    return b200;
}

/* ============================================================================
 * 4. Full Multi-Layer BitNet-b1.58 Autoregressive LLM Engine
 * ============================================================================ */
@interface PhaseBitnetLayer : NSObject
@property (nonatomic, strong) id<MTLBuffer> wq160, wk160, wv160, wo160, wg160, wu160, wd160;
@property (nonatomic, strong) id<MTLBuffer> wq200, wk200, wv200, wo200, wg200, wu200, wd200;
@property (nonatomic, strong) id<MTLBuffer> g1, g2, gAttn, gFfn;
@property (nonatomic, strong) id<MTLBuffer> kCache, vCache;
@property (nonatomic, strong) id<MTLBuffer> kInit, vInit;
/* Wave 5 Near-Bent FWHT + Per-Head float-INT8 KV (populated when head_dim == 128) */
@property (nonatomic, strong) id<MTLBuffer> kCacheQ8, vCacheQ8, kScaleQ8, vScaleQ8;
@property (nonatomic, strong) id<MTLBuffer> kInitQ8, vInitQ8, kScaleInitQ8, vScaleInitQ8;
@property (nonatomic, assign) float wScale;
@end

@implementation PhaseBitnetLayer
@end

@interface PhaseBitnetLlm : NSObject {
@public
    pthread_mutex_t _opMu;
}
@property (nonatomic, assign) size_t nLayers, D, nHeads, nKvHeads, headDim, Dff, V, seq0, kvStride;
@property (nonatomic, assign) void *trackToken;
@property (nonatomic, strong) NSMutableArray<PhaseBitnetLayer *> *layers;
@property (nonatomic, strong) id<MTLBuffer> bEmbed;     /* [V, D] fp16 (also used as FP16 lm_head) */
@property (nonatomic, strong) id<MTLBuffer> bGammaFinal;/* [D] f32 */
@property (nonatomic, strong) id<MTLBuffer> bLm160;     /* [ceil(V/5), D] u8 */
@property (nonatomic, strong) id<MTLBuffer> bLm200;     /* [V, D/32, 2] u32 */
@property (nonatomic, strong) id<MTLBuffer> bLmScale;   /* [V] f32 */
/* Scratch buffers */
@property (nonatomic, strong) id<MTLBuffer> bTokIn, bTokOut, bMaxLogit;
@property (nonatomic, strong) id<MTLBuffer> bX, bX16, bXf32, bXqh, bXbp, bAsc;
@property (nonatomic, strong) id<MTLBuffer> bQ, bKcur, bVcur, bAttnO, bGate, bUp;
@property (nonatomic, strong) id<MTLBuffer> bPartM, bPartL, bPartO;
@property (nonatomic, strong) id<MTLBuffer> bLogits, bArgVal, bArgIdx;
/* CPU working KV cache for mode == 3 exact CPU autoregressive ref */
@property (nonatomic, strong) NSMutableArray<NSData *> *cpuK;
@property (nonatomic, strong) NSMutableArray<NSData *> *cpuV;
@end

@implementation PhaseBitnetLlm
- (instancetype)init {
    self = [super init];
    if (self) {
        pthread_mutex_init(&_opMu, NULL);
    }
    return self;
}
- (void)dealloc {
    if (_trackToken != NULL) {
        phase_bitnet_cpu_free(_trackToken, 128u);
        _trackToken = NULL;
    }
    pthread_mutex_destroy(&_opMu);
}
@end

/* ============================================================================
 * 55-Bit Generational Handle Table + Mutex (Eliminates Raw Pointer Cast SEGV,
 * Use-After-Free, Double-Free, and Concurrent `par for` TSan Races!)
 * ============================================================================ */
#define PHASE_BITNET_MAX_LLM_HANDLES 64u

typedef struct {
    int in_use;
    uint64_t generation;
} PhaseBitnetLlmSlot;

static pthread_mutex_t g_llm_table_mu = PTHREAD_MUTEX_INITIALIZER;
static PhaseBitnetLlmSlot g_llm_slots[PHASE_BITNET_MAX_LLM_HANDLES];
static PhaseBitnetLlm *g_llm_slot_objs[PHASE_BITNET_MAX_LLM_HANDLES];

static inline uint64_t bitnet_llm_encode_handle(size_t idx, uint64_t gen) {
    uint64_t g = gen & 0x007FFFFFFFFFFFFFULL;
    if (g == 0ULL) g = 1ULL;
    return (g << 8) | (uint64_t)(idx + 1u);
}

static uint64_t bitnet_llm_register(PhaseBitnetLlm *llm) {
    if (llm == nil) return 0u;
    pthread_mutex_lock(&g_llm_table_mu);
    uint64_t out = 0u;
    for (size_t i = 0u; i < PHASE_BITNET_MAX_LLM_HANDLES; i++) {
        if (!g_llm_slots[i].in_use) {
            uint64_t gen = g_llm_slots[i].generation;
            if (gen == 0ULL) gen = 1ULL;
            g_llm_slots[i].in_use = 1;
            g_llm_slots[i].generation = gen;
            g_llm_slot_objs[i] = llm;
            out = bitnet_llm_encode_handle(i, gen);
            break;
        }
    }
    pthread_mutex_unlock(&g_llm_table_mu);
    return out;
}

static PhaseBitnetLlm *bitnet_llm_acquire(uint64_t handle) {
    if (handle == 0u) return nil;
    uint64_t slot_id = handle & 0xFFULL;
    uint64_t gen = handle >> 8;
    if (slot_id < 1ULL || slot_id > (uint64_t)PHASE_BITNET_MAX_LLM_HANDLES || gen == 0ULL) {
        return nil;
    }
    size_t idx = (size_t)(slot_id - 1ULL);
    pthread_mutex_lock(&g_llm_table_mu);
    PhaseBitnetLlm *res = nil;
    if (g_llm_slots[idx].in_use && g_llm_slots[idx].generation == gen) {
        res = g_llm_slot_objs[idx];
    }
    pthread_mutex_unlock(&g_llm_table_mu);
    return res;
}

/* Exact CPU helpers matching GPU RMSNorm / SwiGLU / Ternary / RoPE / FlashGQA / Argmax */
static inline float cpu_safe_finite_f32(float v) {
    return isfinite(v) ? v : 0.0f;
}

static void cpu_rmsnorm_quant_i8(
    const float *x, const float *gamma, size_t D, int8_t *q_out, float *act_scale_out
) {
    double ss = 0.0;
    for (size_t i = 0; i < D; i++) {
        double v = (double)cpu_safe_finite_f32(x[i]);
        ss += v * v;
    }
    float total_ss = (float)ss;
    float x_sc = 1.0f;
    float inv_rms = 0.0f;
    if (isfinite(total_ss) && total_ss <= 1e30f) {
        inv_rms = cpu_safe_finite_f32(1.0f / sqrtf((total_ss / (float)D) + 1e-5f));
    } else {
        float x_mx = 0.0f;
        for (size_t i = 0; i < D; i++) {
            float a = fabsf(cpu_safe_finite_f32(x[i]));
            if (a > x_mx) x_mx = a;
        }
        x_sc = (x_mx > 1.0f) ? x_mx : 1.0f;
        double uss = 0.0;
        for (size_t i = 0; i < D; i++) {
            float u = cpu_safe_finite_f32(x[i]) / x_sc;
            uss += (double)u * (double)u;
        }
        float tot_u = cpu_safe_finite_f32((float)uss);
        float eps_s = (1e-5f / x_sc) / x_sc;
        inv_rms = cpu_safe_finite_f32(1.0f / sqrtf((tot_u / (float)D) + eps_s));
    }
    float mx = 1e-8f;
    for (size_t i = 0; i < D; i++) {
        float xv = cpu_safe_finite_f32(x[i]);
        if (x_sc != 1.0f) xv /= x_sc;
        float y = fabsf(cpu_safe_finite_f32(xv * inv_rms * cpu_safe_finite_f32(gamma[i])));
        if (y > mx) mx = y;
    }
    float inv_q = cpu_safe_finite_f32(127.0f / mx);
    *act_scale_out = mx / 127.0f;
    for (size_t i = 0; i < D; i++) {
        float xv = cpu_safe_finite_f32(x[i]);
        if (x_sc != 1.0f) xv /= x_sc;
        float v = cpu_safe_finite_f32(xv * inv_rms * cpu_safe_finite_f32(gamma[i]) * inv_q);
        if (v < -127.0f) v = -127.0f;
        if (v > 127.0f) v = 127.0f;
        q_out[i] = (int8_t)(int)rintf(v);
    }
}

static void cpu_swiglu_subln_quant_i8(
    const float *gate, const float *up, const float *gamma, size_t Dff, int8_t *q_out, float *act_scale_out
) {
    double ss = 0.0;
    for (size_t i = 0; i < Dff; i++) {
        float g = cpu_safe_finite_f32(gate[i]);
        float s = cpu_safe_finite_f32(g / (1.0f + expf(-g)));
        float v = cpu_safe_finite_f32(s * cpu_safe_finite_f32(up[i]));
        ss += (double)v * (double)v;
    }
    float total_ss = (float)ss;
    float x_sc = 1.0f;
    float inv_rms = 0.0f;
    if (isfinite(total_ss) && total_ss <= 1e30f) {
        inv_rms = cpu_safe_finite_f32(1.0f / sqrtf((total_ss / (float)Dff) + 1e-5f));
    } else {
        float x_mx = 0.0f;
        for (size_t i = 0; i < Dff; i++) {
            float g = cpu_safe_finite_f32(gate[i]);
            float s = cpu_safe_finite_f32(g / (1.0f + expf(-g)));
            float v = cpu_safe_finite_f32(s * cpu_safe_finite_f32(up[i]));
            float a = fabsf(v);
            if (a > x_mx) x_mx = a;
        }
        x_sc = (x_mx > 1.0f) ? x_mx : 1.0f;
        double uss = 0.0;
        for (size_t i = 0; i < Dff; i++) {
            float g = cpu_safe_finite_f32(gate[i]);
            float s = cpu_safe_finite_f32(g / (1.0f + expf(-g)));
            float v = cpu_safe_finite_f32(s * cpu_safe_finite_f32(up[i]));
            float u = v / x_sc;
            uss += (double)u * (double)u;
        }
        float tot_u = cpu_safe_finite_f32((float)uss);
        float eps_s = (1e-5f / x_sc) / x_sc;
        inv_rms = cpu_safe_finite_f32(1.0f / sqrtf((tot_u / (float)Dff) + eps_s));
    }
    float mx = 1e-8f;
    for (size_t i = 0; i < Dff; i++) {
        float g = cpu_safe_finite_f32(gate[i]);
        float s = cpu_safe_finite_f32(g / (1.0f + expf(-g)));
        float v = cpu_safe_finite_f32(s * cpu_safe_finite_f32(up[i]));
        if (x_sc != 1.0f) v /= x_sc;
        float y = fabsf(cpu_safe_finite_f32(v * inv_rms * cpu_safe_finite_f32(gamma[i])));
        if (y > mx) mx = y;
    }
    float inv_q = cpu_safe_finite_f32(127.0f / mx);
    *act_scale_out = mx / 127.0f;
    for (size_t i = 0; i < Dff; i++) {
        float g = cpu_safe_finite_f32(gate[i]);
        float s = cpu_safe_finite_f32(g / (1.0f + expf(-g)));
        float v = cpu_safe_finite_f32(s * cpu_safe_finite_f32(up[i]));
        if (x_sc != 1.0f) v /= x_sc;
        float y = cpu_safe_finite_f32(v * inv_rms * cpu_safe_finite_f32(gamma[i]) * inv_q);
        if (y < -127.0f) y = -127.0f;
        if (y > 127.0f) y = 127.0f;
        q_out[i] = (int8_t)(int)rintf(y);
    }
}

static void cpu_tern200_linear(
    const uint32_t *w200, const int8_t *xq, size_t M, size_t K,
    float scale, bool add_residual, float *y
) {
    size_t K32 = K >> 5;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    size_t chunks = (M >= 128u) ? 8u : 1u;
    dispatch_apply(chunks, q, ^(size_t c) {
        size_t r0 = c * M / chunks;
        size_t r1 = (c + 1u) * M / chunks;
        for (size_t r = r0; r < r1; r++) {
            const uint32_t *row = w200 + r * K32 * 2u;
            int32_t acc = 0;
            for (size_t k32 = 0; k32 < K32; k32++) {
                uint32_t wp = row[k32 * 2u + 0u];
                uint32_t wn = row[k32 * 2u + 1u];
                const int8_t *xk = xq + (k32 << 5);
                for (uint32_t b = 0; b < 32u; b++) {
                    int32_t xv = (int32_t)xk[b];
                    if ((wp >> b) & 1u) acc += xv;
                    else if ((wn >> b) & 1u) acc -= xv;
                }
            }
            float val = cpu_safe_finite_f32((float)acc * scale);
            y[r] = add_residual ? cpu_safe_finite_f32(cpu_safe_finite_f32(y[r]) + val) : val;
        }
    });
}

static uint32_t cpu_llm_decode_step_impl(
    PhaseBitnetLlm *llm,
    uint32_t token_id,
    size_t cur_seq,
    float *opt_post_attn_out,
    float *opt_final_x_out,
    __fp16 *opt_final_x16_out,
    float *opt_logits_out,
    bool update_cpu_kv
) {
    const size_t D = llm.D;
    const size_t H = llm.nHeads;
    const size_t Hkv = llm.nKvHeads;
    const size_t HD = llm.headDim;
    const size_t Mkv = Hkv * HD;
    const size_t Dff = llm.Dff;
    const size_t V = llm.V;
    const size_t kv_stride = llm.kvStride;
    const size_t K32_D = D >> 5;

    float *X = (float *)phase_bitnet_cpu_alloc128(D * sizeof(float));
    float *Q = (float *)phase_bitnet_cpu_alloc128(D * sizeof(float));
    float *Kcur = (float *)phase_bitnet_cpu_alloc128(Mkv * sizeof(float));
    float *Vcur = (float *)phase_bitnet_cpu_alloc128(Mkv * sizeof(float));
    float *AttnO = (float *)phase_bitnet_cpu_alloc128(D * sizeof(float));
    float *Gate = (float *)phase_bitnet_cpu_alloc128(Dff * sizeof(float));
    float *Up = (float *)phase_bitnet_cpu_alloc128(Dff * sizeof(float));
    size_t max_q = (D > Dff) ? D : Dff;
    int8_t *Xq = (int8_t *)phase_bitnet_cpu_alloc128(max_q);

    const __fp16 *E = (const __fp16 *)llm.bEmbed.contents;
    if (token_id >= V) {
        phase_bitnet_cpu_free(Xq, max_q);
        phase_bitnet_cpu_free(Up, Dff * sizeof(float));
        phase_bitnet_cpu_free(Gate, Dff * sizeof(float));
        phase_bitnet_cpu_free(AttnO, D * sizeof(float));
        phase_bitnet_cpu_free(Vcur, Mkv * sizeof(float));
        phase_bitnet_cpu_free(Kcur, Mkv * sizeof(float));
        phase_bitnet_cpu_free(Q, D * sizeof(float));
        phase_bitnet_cpu_free(X, D * sizeof(float));
        return UINT32_MAX;
    }
    uint32_t tid = token_id;
    for (size_t i = 0; i < D; i++) X[i] = (float)E[tid * D + i];

    float pos_f = (float)(cur_seq - 1u);
    float attn_scale = 1.0f / sqrtf((float)HD);
    size_t kv_ratio = H / Hkv;

    for (size_t l = 0; l < llm.nLayers; l++) {
        PhaseBitnetLayer *ly = llm.layers[l];
        float asc = 0.0f;
        cpu_rmsnorm_quant_i8(X, (const float *)ly.g1.contents, D, Xq, &asc);
        cpu_tern200_linear((const uint32_t *)ly.wq200.contents, Xq, D, D, asc * ly.wScale, false, Q);
        cpu_tern200_linear((const uint32_t *)ly.wk200.contents, Xq, Mkv, D, asc * ly.wScale, false, Kcur);
        cpu_tern200_linear((const uint32_t *)ly.wv200.contents, Xq, Mkv, D, asc * ly.wScale, false, Vcur);

        /* RoPE + KV write into CPU working copy (or layer's current kCache if !update_cpu_kv) */
        __fp16 *kc_buf = update_cpu_kv ? (__fp16 *)((NSMutableData *)llm.cpuK[l]).mutableBytes
                                       : (__fp16 *)ly.kCache.contents;
        __fp16 *vc_buf = update_cpu_kv ? (__fp16 *)((NSMutableData *)llm.cpuV[l]).mutableBytes
                                       : (__fp16 *)ly.vCache.contents;
        /* If !update_cpu_kv, copy Kcur/Vcur into local slot without mutating ly.kCache */
        __fp16 *local_k_new = NULL;
        __fp16 *local_v_new = NULL;
        if (!update_cpu_kv) {
            local_k_new = (__fp16 *)phase_bitnet_cpu_alloc128(Hkv * HD * sizeof(__fp16));
            local_v_new = (__fp16 *)phase_bitnet_cpu_alloc128(Hkv * HD * sizeof(__fp16));
        }

        {
            #pragma clang fp contract(off)
            for (size_t h = 0; h < H; h++) {
                for (size_t i = 0; i < (HD >> 1); i++) {
                    float freq = pos_f * powf(10000.0f, -2.0f * (float)i / (float)HD);
                    float c = cosf(freq), s = sinf(freq);
                    size_t qoff = h * HD + 2u * i;
                    float q0 = cpu_safe_finite_f32(Q[qoff]), q1 = cpu_safe_finite_f32(Q[qoff + 1u]);
                    float q0c = q0 * c, q1s = q1 * s, q0s = q0 * s, q1c = q1 * c;
                    Q[qoff] = cpu_safe_finite_f32(q0c - q1s);
                    Q[qoff + 1u] = cpu_safe_finite_f32(q0s + q1c);
                    if (h < Hkv) {
                        size_t koff = h * HD + 2u * i;
                        float k0 = cpu_safe_finite_f32(Kcur[koff]), k1 = cpu_safe_finite_f32(Kcur[koff + 1u]);
                        float k0c = k0 * c, k1s = k1 * s, k0s = k0 * s, k1c = k1 * c;
                        __fp16 rk0 = (__fp16)fmaxf(-65504.0f, fminf(65504.0f, cpu_safe_finite_f32(k0c - k1s)));
                        __fp16 rk1 = (__fp16)fmaxf(-65504.0f, fminf(65504.0f, cpu_safe_finite_f32(k0s + k1c)));
                        __fp16 rv0 = (__fp16)fmaxf(-65504.0f, fminf(65504.0f, cpu_safe_finite_f32(Vcur[koff])));
                        __fp16 rv1 = (__fp16)fmaxf(-65504.0f, fminf(65504.0f, cpu_safe_finite_f32(Vcur[koff + 1u])));
                        if (update_cpu_kv) {
                            size_t slot = (h * kv_stride + (cur_seq - 1u)) * HD + 2u * i;
                            kc_buf[slot] = rk0;
                            kc_buf[slot + 1u] = rk1;
                            vc_buf[slot] = rv0;
                            vc_buf[slot + 1u] = rv1;
                        } else {
                            local_k_new[koff] = rk0;
                            local_k_new[koff + 1u] = rk1;
                            local_v_new[koff] = rv0;
                            local_v_new[koff + 1u] = rv1;
                        }
                    }
                }
            }
        }

        /* Exact CPU GQA Attention (double-precision accumulation for ground-truth reference) */
        for (size_t h = 0; h < H; h++) {
            size_t kvh = h / kv_ratio;
            const float *qh = Q + h * HD;
            const __fp16 *kh_base = kc_buf + kvh * kv_stride * HD;
            const __fp16 *vh_base = vc_buf + kvh * kv_stride * HD;
            double m_cur = -1e30;
            double l_cur = 0.0;
            double acc[256];
            for (size_t d = 0; d < HD; d++) acc[d] = 0.0;
            for (size_t s = 0; s < cur_seq; s++) {
                const __fp16 *ks = (!update_cpu_kv && s == cur_seq - 1u) ? (local_k_new + kvh * HD) : (kh_base + s * HD);
                const __fp16 *vs = (!update_cpu_kv && s == cur_seq - 1u) ? (local_v_new + kvh * HD) : (vh_base + s * HD);
                double dp = 0.0;
                for (size_t d = 0; d < HD; d++) dp += (double)qh[d] * (double)(float)ks[d];
                double sc = dp * (double)attn_scale;
                double nm = (sc > m_cur) ? sc : m_cur;
                double eo = exp(m_cur - nm);
                double ec = exp(sc - nm);
                l_cur = l_cur * eo + ec;
                for (size_t d = 0; d < HD; d++) acc[d] = acc[d] * eo + (double)(float)vs[d] * ec;
                m_cur = nm;
            }
            double inv_l = (l_cur > 0.0) ? (1.0 / l_cur) : 0.0;
            for (size_t d = 0; d < HD; d++) AttnO[h * HD + d] = (float)(acc[d] * inv_l);
        }
        if (!update_cpu_kv) {
            phase_bitnet_cpu_free(local_k_new, Hkv * HD * sizeof(__fp16));
            phase_bitnet_cpu_free(local_v_new, Hkv * HD * sizeof(__fp16));
        }

        cpu_rmsnorm_quant_i8(AttnO, (const float *)ly.gAttn.contents, D, Xq, &asc);
        cpu_tern200_linear((const uint32_t *)ly.wo200.contents, Xq, D, D, asc * ly.wScale, true, X);
        if (l == 0u && opt_post_attn_out != NULL) {
            memcpy(opt_post_attn_out, X, D * sizeof(float));
        }

        cpu_rmsnorm_quant_i8(X, (const float *)ly.g2.contents, D, Xq, &asc);
        cpu_tern200_linear((const uint32_t *)ly.wg200.contents, Xq, Dff, D, asc * ly.wScale, false, Gate);
        cpu_tern200_linear((const uint32_t *)ly.wu200.contents, Xq, Dff, D, asc * ly.wScale, false, Up);

        cpu_swiglu_subln_quant_i8(Gate, Up, (const float *)ly.gFfn.contents, Dff, Xq, &asc);
        cpu_tern200_linear((const uint32_t *)ly.wd200.contents, Xq, D, Dff, asc * ly.wScale, true, X);
    }

    /* Final RMSNorm + quantize (with scale-invariant x_sc overflow guard matching GPU) */
    double ss = 0.0;
    for (size_t i = 0; i < D; i++) {
        double v = (double)cpu_safe_finite_f32(X[i]);
        ss += v * v;
    }
    float total_ss_f = (float)ss;
    float x_sc_f = 1.0f;
    float inv_rms = 0.0f;
    if (isfinite(total_ss_f) && total_ss_f <= 1e30f) {
        inv_rms = cpu_safe_finite_f32(1.0f / sqrtf((total_ss_f / (float)D) + 1e-5f));
    } else {
        float x_mx = 0.0f;
        for (size_t i = 0; i < D; i++) {
            float a = fabsf(cpu_safe_finite_f32(X[i]));
            if (a > x_mx) x_mx = a;
        }
        x_sc_f = (x_mx > 1.0f) ? x_mx : 1.0f;
        double uss = 0.0;
        for (size_t i = 0; i < D; i++) {
            float u = cpu_safe_finite_f32(X[i]) / x_sc_f;
            uss += (double)u * (double)u;
        }
        float tot_u = cpu_safe_finite_f32((float)uss);
        float eps_s = (1e-5f / x_sc_f) / x_sc_f;
        inv_rms = cpu_safe_finite_f32(1.0f / sqrtf((tot_u / (float)D) + eps_s));
    }
    const float *gf = (const float *)llm.bGammaFinal.contents;
    float mx = 1e-8f;
    for (size_t i = 0; i < D; i++) {
        float xv = cpu_safe_finite_f32(X[i]);
        if (x_sc_f != 1.0f) xv /= x_sc_f;
        float y = cpu_safe_finite_f32(xv * inv_rms * cpu_safe_finite_f32(gf[i]));
        X[i] = y;
        if (opt_final_x_out != NULL) opt_final_x_out[i] = y;
        if (opt_final_x16_out != NULL) opt_final_x16_out[i] = (__fp16)fmaxf(-65504.0f, fminf(65504.0f, y));
        float ay = fabsf(y);
        if (ay > mx) mx = ay;
    }
    float inv_q = 127.0f / mx;
    float act_sc = mx / 127.0f;
    for (size_t i = 0; i < D; i++) {
        float v = cpu_safe_finite_f32(X[i] * inv_q);
        float qf = rintf(fmaxf(-127.0f, fminf(127.0f, v)));
        Xq[i] = (int8_t)(int)qf;
    }

    /* Exact CPU ternary lm_head + deterministic argmax */
    const uint32_t *lm200 = (const uint32_t *)llm.bLm200.contents;
    const float *lm_sc = (const float *)llm.bLmScale.contents;
    float *logits = opt_logits_out ? opt_logits_out : (float *)phase_bitnet_cpu_alloc128(V * sizeof(float));

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    size_t chunks = 8u;
    dispatch_apply(chunks, q, ^(size_t c) {
        size_t v0 = c * V / chunks;
        size_t v1 = (c + 1u) * V / chunks;
        for (size_t v = v0; v < v1; v++) {
            const uint32_t *row = lm200 + v * K32_D * 2u;
            int32_t acc = 0;
            for (size_t k32 = 0; k32 < K32_D; k32++) {
                uint32_t wp = row[k32 * 2u + 0u];
                uint32_t wn = row[k32 * 2u + 1u];
                const int8_t *xk = Xq + (k32 << 5);
                for (uint32_t b = 0; b < 32u; b++) {
                    int32_t xv = (int32_t)xk[b];
                    if ((wp >> b) & 1u) acc += xv;
                    else if ((wn >> b) & 1u) acc -= xv;
                }
            }
            logits[v] = (float)acc * act_sc * lm_sc[v];
        }
    });

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (size_t v = 0; v < V; v++) {
        float lv = logits[v];
        if (!isnan(lv) && (best_i == 0xFFFFFFFFu || lv > best_v || (lv == best_v && (uint32_t)v < best_i))) {
            best_v = lv;
            best_i = (uint32_t)v;
        }
    }
    if (best_i == 0xFFFFFFFFu) best_i = 0u;

    if (opt_logits_out == NULL) phase_bitnet_cpu_free(logits, V * sizeof(float));
    phase_bitnet_cpu_free(Xq, max_q);
    phase_bitnet_cpu_free(Up, Dff * sizeof(float));
    phase_bitnet_cpu_free(Gate, Dff * sizeof(float));
    phase_bitnet_cpu_free(AttnO, D * sizeof(float));
    phase_bitnet_cpu_free(Vcur, Mkv * sizeof(float));
    phase_bitnet_cpu_free(Kcur, Mkv * sizeof(float));
    phase_bitnet_cpu_free(Q, D * sizeof(float));
    phase_bitnet_cpu_free(X, D * sizeof(float));
    return best_i;
}

uint64_t phase_bitnet_gpu_llm_init(
    size_t n_layers,
    size_t d_model,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t d_ff,
    size_t vocab,
    size_t seq0,
    size_t kv_stride,
    uint64_t seed
) {
    size_t nh_hd = 0u;
    if (n_layers == 0u || d_model == 0u || (d_model & 31u) != 0u || d_model > (size_t)UINT32_MAX - 31u
        || d_ff == 0u || (d_ff & 31u) != 0u || d_ff > (size_t)UINT32_MAX - 31u
        || head_dim == 0u || head_dim > 256u || (head_dim & 3u) != 0u
        || n_heads == 0u || n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u
        || bitnet_mul_overflow_sz(n_heads, head_dim, &nh_hd) || nh_hd != d_model
        || vocab == 0u || vocab > (size_t)UINT32_MAX - 4u
        || seq0 == 0u || kv_stride < seq0 || kv_stride > (size_t)UINT32_MAX) {
        return 0u;
    }

    @autoreleasepool {
        PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
        if (ctx == nil || ctx.dev == nil || ctx.queue == nil) return 0u;
        uint64_t max_buf = (uint64_t)ctx.dev.maxBufferLength;

        size_t Mkv = 0u, kv_slots = 0u, kv_elems = 0u, kv_bytes = 0u;
        size_t embed_bytes = 0u, d_bytes = 0u, d16_bytes = 0u, dff_bytes = 0u, mkv_bytes = 0u, vocab_f_bytes = 0u;
        size_t max_dim = (d_ff > d_model) ? d_ff : d_model;
        size_t max_dim_pad16 = (max_dim + 15u) & ~(size_t)15u;
        size_t max_k32 = (max_dim + 31u) >> 5;
        size_t xqh_bytes = 0u, xbp_bytes = 0u, part_m_bytes = 0u, part_o_bytes = 0u;
        size_t kv_q8_bytes = 0u, kv_sc_bytes = 0u;
        uint32_t max_ns = 32u;

        if (bitnet_mul_overflow_sz(n_kv_heads, head_dim, &Mkv)
            || bitnet_mul_overflow_sz(n_kv_heads, kv_stride, &kv_slots)
            || bitnet_mul_overflow_sz(kv_slots, head_dim, &kv_elems)
            || bitnet_mul_overflow_sz(kv_elems, sizeof(__fp16), &kv_bytes)
            || bitnet_mul3_overflow_sz(vocab, d_model, sizeof(__fp16), &embed_bytes)
            || bitnet_mul_overflow_sz(d_model, sizeof(float), &d_bytes)
            || bitnet_mul_overflow_sz(d_model, sizeof(__fp16), &d16_bytes)
            || bitnet_mul_overflow_sz(d_ff, sizeof(float), &dff_bytes)
            || bitnet_mul_overflow_sz(Mkv, sizeof(float), &mkv_bytes)
            || bitnet_mul_overflow_sz(vocab, sizeof(float), &vocab_f_bytes)
            || bitnet_mul_overflow_sz(max_dim_pad16, sizeof(__fp16), &xqh_bytes)
            || bitnet_mul3_overflow_sz(max_k32, 8u, sizeof(uint32_t), &xbp_bytes)
            || bitnet_mul3_overflow_sz(n_heads, (size_t)max_ns, sizeof(float), &part_m_bytes)
            || bitnet_mul_overflow_sz(part_m_bytes, head_dim, &part_o_bytes)) {
            return 0u;
        }
        if (head_dim == 128u) {
            if (bitnet_mul3_overflow_sz(kv_slots, 128u, sizeof(int8_t), &kv_q8_bytes)
                || bitnet_mul_overflow_sz(kv_slots, sizeof(float), &kv_sc_bytes)) {
                return 0u;
            }
        }
        if (max_buf > 0ULL) {
            if ((uint64_t)embed_bytes > max_buf || (uint64_t)kv_bytes > max_buf
                || (uint64_t)d_bytes > max_buf || (uint64_t)dff_bytes > max_buf
                || (uint64_t)vocab_f_bytes > max_buf || (uint64_t)part_o_bytes > max_buf
                || (uint64_t)kv_q8_bytes > max_buf || (uint64_t)kv_sc_bytes > max_buf) {
                return 0u;
            }
        }

        PhaseBitnetLlm *llm = [[PhaseBitnetLlm alloc] init];
        llm.nLayers = n_layers;
        llm.D = d_model;
        llm.nHeads = n_heads;
        llm.nKvHeads = n_kv_heads;
        llm.headDim = head_dim;
        llm.Dff = d_ff;
        llm.V = vocab;
        llm.seq0 = seq0;
        llm.kvStride = kv_stride;
        llm.trackToken = phase_bitnet_cpu_alloc128(128u);
        if (llm.trackToken == NULL) return 0u;
        llm.layers = [NSMutableArray arrayWithCapacity:n_layers];
        llm.cpuK = [NSMutableArray arrayWithCapacity:n_layers];
        llm.cpuV = [NSMutableArray arrayWithCapacity:n_layers];

        uint64_t rng = seed ? seed : 0x51a5e2026ULL;

        /* Deterministic embedding table [V, D] fp16 */
        llm.bEmbed = bitnet_new_buf_checked(ctx.dev, embed_bytes);
        if (!llm.bEmbed) return 0u;
        __fp16 *emb = (__fp16 *)llm.bEmbed.contents;
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        size_t e_chunks = 8u;
        uint64_t emb_seed = m5_splitmix64(&rng);
        dispatch_apply(e_chunks, q, ^(size_t c) {
            size_t v0 = c * vocab / e_chunks;
            size_t v1 = (c + 1u) * vocab / e_chunks;
            uint64_t lr = emb_seed ^ ((uint64_t)(c + 1u) * 0x9e3779b97f4a7c15ULL);
            for (size_t v = v0; v < v1; v++) {
                __fp16 *row = emb + v * d_model;
                for (size_t d = 0; d < d_model; d++) {
                    row[d] = (__fp16)m5_prng_f32(&lr, -0.35f, 0.35f);
                }
            }
        });

        /* Final RMSNorm gamma & dual-format ternary lm_head */
        llm.bGammaFinal = bitnet_new_buf_checked(ctx.dev, d_bytes);
        if (!llm.bGammaFinal) return 0u;
        float *gf = (float *)llm.bGammaFinal.contents;
        for (size_t i = 0; i < d_model; i++) gf[i] = m5_prng_f32(&rng, 0.85f, 1.15f);

        id<MTLBuffer> lm160 = nil, lm200 = nil;
        gen_unbiased_dual_matrix(ctx.dev, vocab, d_model, m5_splitmix64(&rng), &lm160, &lm200);
        if (!lm160 || !lm200) return 0u;
        llm.bLm160 = lm160;
        llm.bLm200 = lm200;

        llm.bLmScale = bitnet_new_buf_checked(ctx.dev, vocab_f_bytes);
        if (!llm.bLmScale) return 0u;
        float *lsc = (float *)llm.bLmScale.contents;
        float base_lm_sc = 0.25f / sqrtf((float)d_model);
        for (size_t v = 0; v < vocab; v++) {
            lsc[v] = base_lm_sc * m5_prng_f32(&rng, 0.85f, 1.15f);
        }

        /* Layers */
        float w_sc = 0.22f / sqrtf((float)d_model);
        for (size_t l = 0; l < n_layers; l++) {
            PhaseBitnetLayer *ly = [[PhaseBitnetLayer alloc] init];
            ly.wScale = w_sc;
            id<MTLBuffer> a = nil, b = nil;
            gen_unbiased_dual_matrix(ctx.dev, d_model, d_model, m5_splitmix64(&rng), &a, &b);
            ly.wq160 = a; ly.wq200 = b;
            gen_unbiased_dual_matrix(ctx.dev, Mkv, d_model, m5_splitmix64(&rng), &a, &b);
            ly.wk160 = a; ly.wk200 = b;
            gen_unbiased_dual_matrix(ctx.dev, Mkv, d_model, m5_splitmix64(&rng), &a, &b);
            ly.wv160 = a; ly.wv200 = b;
            gen_unbiased_dual_matrix(ctx.dev, d_model, d_model, m5_splitmix64(&rng), &a, &b);
            ly.wo160 = a; ly.wo200 = b;
            gen_unbiased_dual_matrix(ctx.dev, d_ff, d_model, m5_splitmix64(&rng), &a, &b);
            ly.wg160 = a; ly.wg200 = b;
            gen_unbiased_dual_matrix(ctx.dev, d_ff, d_model, m5_splitmix64(&rng), &a, &b);
            ly.wu160 = a; ly.wu200 = b;
            gen_unbiased_dual_matrix(ctx.dev, d_model, d_ff, m5_splitmix64(&rng), &a, &b);
            ly.wd160 = a; ly.wd200 = b;

            ly.g1    = bitnet_new_buf_checked(ctx.dev, d_bytes);
            ly.g2    = bitnet_new_buf_checked(ctx.dev, d_bytes);
            ly.gAttn = bitnet_new_buf_checked(ctx.dev, d_bytes);
            ly.gFfn  = bitnet_new_buf_checked(ctx.dev, dff_bytes);
            ly.kInit  = bitnet_new_buf_checked(ctx.dev, kv_bytes);
            ly.vInit  = bitnet_new_buf_checked(ctx.dev, kv_bytes);
            ly.kCache = bitnet_new_buf_checked(ctx.dev, kv_bytes);
            ly.vCache = bitnet_new_buf_checked(ctx.dev, kv_bytes);
            if (!ly.wq160 || !ly.wq200 || !ly.wk160 || !ly.wk200 || !ly.wv160 || !ly.wv200
                || !ly.wo160 || !ly.wo200 || !ly.wg160 || !ly.wg200 || !ly.wu160 || !ly.wu200
                || !ly.wd160 || !ly.wd200
                || !ly.g1 || !ly.g2 || !ly.gAttn || !ly.gFfn
                || !ly.kInit || !ly.vInit || !ly.kCache || !ly.vCache) {
                return 0u;
            }
            float *p1 = (float *)ly.g1.contents, *p2 = (float *)ly.g2.contents, *pa = (float *)ly.gAttn.contents;
            for (size_t i = 0; i < d_model; i++) {
                p1[i] = m5_prng_f32(&rng, 0.85f, 1.15f);
                p2[i] = m5_prng_f32(&rng, 0.85f, 1.15f);
                pa[i] = m5_prng_f32(&rng, 0.85f, 1.15f);
            }
            float *pf = (float *)ly.gFfn.contents;
            for (size_t i = 0; i < d_ff; i++) pf[i] = m5_prng_f32(&rng, 0.85f, 1.15f);
            memset(ly.kInit.contents, 0, kv_bytes);
            memset(ly.vInit.contents, 0, kv_bytes);
            __fp16 *ki = (__fp16 *)ly.kInit.contents;
            __fp16 *vi = (__fp16 *)ly.vInit.contents;
            for (size_t kvh = 0; kvh < n_kv_heads; kvh++) {
                for (size_t s = 0; s < seq0; s++) {
                    size_t off = (kvh * kv_stride + s) * head_dim;
                    for (size_t d = 0; d < head_dim; d++) {
                        ki[off + d] = (__fp16)m5_prng_f32(&rng, -0.35f, 0.35f);
                        vi[off + d] = (__fp16)m5_prng_f32(&rng, -0.35f, 0.35f);
                    }
                }
            }
            memcpy(ly.kCache.contents, ly.kInit.contents, kv_bytes);
            memcpy(ly.vCache.contents, ly.vInit.contents, kv_bytes);

            /* Populate Wave 5 Near-Bent FWHT Per-Head float-INT8 KV when head_dim == 128 */
            if (head_dim == 128u) {
                ly.kInitQ8      = bitnet_new_buf_checked(ctx.dev, kv_q8_bytes);
                ly.vInitQ8      = bitnet_new_buf_checked(ctx.dev, kv_q8_bytes);
                ly.kScaleInitQ8 = bitnet_new_buf_checked(ctx.dev, kv_sc_bytes);
                ly.vScaleInitQ8 = bitnet_new_buf_checked(ctx.dev, kv_sc_bytes);
                ly.kCacheQ8     = bitnet_new_buf_checked(ctx.dev, kv_q8_bytes);
                ly.vCacheQ8     = bitnet_new_buf_checked(ctx.dev, kv_q8_bytes);
                ly.kScaleQ8     = bitnet_new_buf_checked(ctx.dev, kv_sc_bytes);
                ly.vScaleQ8     = bitnet_new_buf_checked(ctx.dev, kv_sc_bytes);
                if (!ly.kInitQ8 || !ly.vInitQ8 || !ly.kScaleInitQ8 || !ly.vScaleInitQ8
                    || !ly.kCacheQ8 || !ly.vCacheQ8 || !ly.kScaleQ8 || !ly.vScaleQ8) {
                    return 0u;
                }
                memset(ly.kInitQ8.contents, 0, kv_q8_bytes);
                memset(ly.vInitQ8.contents, 0, kv_q8_bytes);
                memset(ly.kScaleInitQ8.contents, 0, kv_sc_bytes);
                memset(ly.vScaleInitQ8.contents, 0, kv_sc_bytes);
                int8_t *kq = (int8_t *)ly.kInitQ8.contents;
                int8_t *vq = (int8_t *)ly.vInitQ8.contents;
                float *ksc = (float *)ly.kScaleInitQ8.contents;
                float *vsc = (float *)ly.vScaleInitQ8.contents;
                float tmpk[128], tmpv[128];
                for (size_t kvh = 0u; kvh < n_kv_heads; kvh++) {
                    for (size_t s = 0u; s < seq0; s++) {
                        size_t pos_idx = kvh * kv_stride + s;
                        for (size_t d = 0u; d < 128u; d++) {
                            tmpk[d] = (float)ki[pos_idx * 128u + d];
                            tmpv[d] = (float)vi[pos_idx * 128u + d];
                        }
                        cpu_bent_fwht128_quant_i8(tmpk, kq + pos_idx * 128u, ksc + pos_idx);
                        cpu_bent_fwht128_quant_i8(tmpv, vq + pos_idx * 128u, vsc + pos_idx);
                    }
                }
                memcpy(ly.kCacheQ8.contents, ly.kInitQ8.contents, kv_q8_bytes);
                memcpy(ly.vCacheQ8.contents, ly.vInitQ8.contents, kv_q8_bytes);
                memcpy(ly.kScaleQ8.contents, ly.kScaleInitQ8.contents, kv_sc_bytes);
                memcpy(ly.vScaleQ8.contents, ly.vScaleInitQ8.contents, kv_sc_bytes);
            }

            NSMutableData *ck = [NSMutableData dataWithBytes:ly.kInit.contents length:kv_bytes];
            NSMutableData *cv = [NSMutableData dataWithBytes:ly.vInit.contents length:kv_bytes];
            if (!ck || !cv) return 0u;
            [llm.cpuK addObject:ck];
            [llm.cpuV addObject:cv];
            [llm.layers addObject:ly];
        }

        /* Scratch buffers */
        llm.bTokIn    = bitnet_new_buf_checked(ctx.dev, sizeof(uint32_t));
        llm.bTokOut   = bitnet_new_buf_checked(ctx.dev, sizeof(uint32_t));
        llm.bMaxLogit = bitnet_new_buf_checked(ctx.dev, sizeof(float));
        llm.bX        = bitnet_new_buf_checked(ctx.dev, d_bytes);
        llm.bX16      = bitnet_new_buf_checked(ctx.dev, d16_bytes);
        llm.bXf32     = bitnet_new_buf_checked(ctx.dev, d_bytes);
        llm.bXqh      = bitnet_new_buf_checked(ctx.dev, xqh_bytes);
        llm.bXbp      = bitnet_new_buf_checked(ctx.dev, xbp_bytes);
        llm.bAsc      = bitnet_new_buf_checked(ctx.dev, sizeof(float));
        llm.bQ        = bitnet_new_buf_checked(ctx.dev, d_bytes);
        llm.bKcur     = bitnet_new_buf_checked(ctx.dev, mkv_bytes);
        llm.bVcur     = bitnet_new_buf_checked(ctx.dev, mkv_bytes);
        llm.bAttnO    = bitnet_new_buf_checked(ctx.dev, d_bytes);
        llm.bGate     = bitnet_new_buf_checked(ctx.dev, dff_bytes);
        llm.bUp       = bitnet_new_buf_checked(ctx.dev, dff_bytes);
        llm.bPartM    = bitnet_new_buf_checked(ctx.dev, part_m_bytes);
        llm.bPartL    = bitnet_new_buf_checked(ctx.dev, part_m_bytes);
        llm.bPartO    = bitnet_new_buf_checked(ctx.dev, part_o_bytes);
        llm.bLogits   = bitnet_new_buf_checked(ctx.dev, vocab_f_bytes);
        llm.bArgVal   = bitnet_new_buf_checked(ctx.dev, 256u * sizeof(float));
        llm.bArgIdx   = bitnet_new_buf_checked(ctx.dev, 256u * sizeof(uint32_t));
        if (!llm.bTokIn || !llm.bTokOut || !llm.bMaxLogit || !llm.bX || !llm.bX16 || !llm.bXf32
            || !llm.bXqh || !llm.bXbp || !llm.bAsc || !llm.bQ || !llm.bKcur || !llm.bVcur
            || !llm.bAttnO || !llm.bGate || !llm.bUp || !llm.bPartM || !llm.bPartL || !llm.bPartO
            || !llm.bLogits || !llm.bArgVal || !llm.bArgIdx) {
            return 0u;
        }

        uint64_t handle = bitnet_llm_register(llm);
        return handle;
    }
}

void phase_bitnet_gpu_llm_reset_kv(uint64_t handle) {
    @autoreleasepool {
        PhaseBitnetLlm *llm = bitnet_llm_acquire(handle);
        if (llm == nil) return;
        pthread_mutex_lock(&llm->_opMu);
        size_t kv_bytes = llm.nKvHeads * llm.kvStride * llm.headDim * sizeof(__fp16);
        size_t kv_slots = llm.nKvHeads * llm.kvStride;
        size_t kv_q8_bytes = kv_slots * 128u * sizeof(int8_t);
        size_t kv_sc_bytes = kv_slots * sizeof(float);
        for (size_t l = 0; l < llm.nLayers; l++) {
            PhaseBitnetLayer *ly = llm.layers[l];
            memcpy(ly.kCache.contents, ly.kInit.contents, kv_bytes);
            memcpy(ly.vCache.contents, ly.vInit.contents, kv_bytes);
            memcpy(((NSMutableData *)llm.cpuK[l]).mutableBytes, ly.kInit.contents, kv_bytes);
            memcpy(((NSMutableData *)llm.cpuV[l]).mutableBytes, ly.vInit.contents, kv_bytes);
            if (llm.headDim == 128u && ly.kCacheQ8 && ly.kInitQ8) {
                memcpy(ly.kCacheQ8.contents, ly.kInitQ8.contents, kv_q8_bytes);
                memcpy(ly.vCacheQ8.contents, ly.vInitQ8.contents, kv_q8_bytes);
                memcpy(ly.kScaleQ8.contents, ly.kScaleInitQ8.contents, kv_sc_bytes);
                memcpy(ly.vScaleQ8.contents, ly.vScaleInitQ8.contents, kv_sc_bytes);
            }
        }
        pthread_mutex_unlock(&llm->_opMu);
    }
}

static void encode_llm_gpu_step(
    PhaseBitnetMetalCtx *ctx,
    PhaseBitnetLlm *llm,
    id<MTLComputeCommandEncoder> enc,
    size_t cur_seq,
    uint32_t mode, /* 0=1.60b tern, 1=2.00b tern, 2=1.60b FP16 lm_head */
    bool capture_layer0_post_attn,
    id<MTLBuffer> optPostAttnBuf
) {
    const uint32_t D = (uint32_t)llm.D;
    const uint32_t D4 = D >> 2;
    const uint32_t D32 = D >> 5;
    const uint32_t Dff = (uint32_t)llm.Dff;
    const uint32_t Dff32 = Dff >> 5;
    const uint32_t Mkv = (uint32_t)(llm.nKvHeads * llm.headDim);
    const uint32_t V = (uint32_t)llm.V;
    const bool use160 = (mode != 1u);
    const bool use_fwht_q8 = (mode == 5u);

    EmbedParams ep = { D4, V };
    [enc setComputePipelineState:ctx.pEmbed];
    [enc setBuffer:llm.bEmbed offset:0 atIndex:0];
    [enc setBuffer:llm.bTokIn offset:0 atIndex:1];
    [enc setBuffer:llm.bX offset:0 atIndex:2];
    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((D4 + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    uint32_t ns = choose_num_splits((uint32_t)cur_seq);
    uint32_t sgs_att = (ns < 4u) ? ns : 4u;
    uint32_t tg_att_x = (ns + sgs_att - 1u) / sgs_att;
    GqaGenParams gp = {
        (uint32_t)llm.nHeads, (uint32_t)llm.nKvHeads, (uint32_t)llm.headDim,
        (uint32_t)cur_seq, (uint32_t)llm.kvStride, ns, (float)(cur_seq - 1u), 0u
    };

    for (size_t l = 0; l < llm.nLayers; l++) {
        PhaseBitnetLayer *ly = llm.layers[l];
        if (use160) {
            /* 1. Pre-attn RMSNorm -> half4 */
            [enc setComputePipelineState:ctx.pRmsH16];
            [enc setBuffer:llm.bX offset:0 atIndex:0];
            [enc setBuffer:ly.g1 offset:0 atIndex:1];
            [enc setBuffer:llm.bXqh offset:0 atIndex:2];
            [enc setBuffer:llm.bAsc offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            /* 2. Fused QKV (1.60b M5-One16) */
            FusedQkv160M5Params qp = { D, Mkv, D, ly.wScale };
            uint32_t sg_q = (((D + 4u) / 5u) + 1u) >> 1;
            uint32_t sg_kv = (((Mkv + 4u) / 5u) + 1u) >> 1;
            uint32_t tot_sg = sg_q + 2u * sg_kv;
            [enc setComputePipelineState:ctx.pQkv160];
            [enc setBuffer:ly.wq160 offset:0 atIndex:0];
            [enc setBuffer:ly.wk160 offset:0 atIndex:1];
            [enc setBuffer:ly.wv160 offset:0 atIndex:2];
            [enc setBuffer:llm.bXqh offset:0 atIndex:3];
            [enc setBuffer:llm.bAsc offset:0 atIndex:4];
            [enc setBuffer:llm.bQ offset:0 atIndex:5];
            [enc setBuffer:llm.bKcur offset:0 atIndex:6];
            [enc setBuffer:llm.bVcur offset:0 atIndex:7];
            [enc setBuffer:ctx.bLut5 offset:0 atIndex:8];
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((tot_sg + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:ctx.pRmsBp];
            [enc setBuffer:llm.bX offset:0 atIndex:0];
            [enc setBuffer:ly.g1 offset:0 atIndex:1];
            [enc setBuffer:llm.bXbp offset:0 atIndex:2];
            [enc setBuffer:llm.bAsc offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            FusedQkv200Params qp = { D, Mkv, D32, ly.wScale };
            uint32_t tot_sg = ((D + 1u) >> 1) + 2u * ((Mkv + 1u) >> 1);
            [enc setComputePipelineState:ctx.pQkv200];
            [enc setBuffer:ly.wq200 offset:0 atIndex:0];
            [enc setBuffer:ly.wk200 offset:0 atIndex:1];
            [enc setBuffer:ly.wv200 offset:0 atIndex:2];
            [enc setBuffer:llm.bXbp offset:0 atIndex:3];
            [enc setBuffer:llm.bAsc offset:0 atIndex:4];
            [enc setBuffer:llm.bQ offset:0 atIndex:5];
            [enc setBuffer:llm.bKcur offset:0 atIndex:6];
            [enc setBuffer:llm.bVcur offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((tot_sg + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        /* 3. RoPE + KV Cache Update + 4. Race-Free FlashDecoding Split-K */
        if (use_fwht_q8) {
            [enc setComputePipelineState:ctx.pRopeKvQ8Fwht];
            [enc setBuffer:llm.bQ offset:0 atIndex:0];
            [enc setBuffer:llm.bKcur offset:0 atIndex:1];
            [enc setBuffer:llm.bVcur offset:0 atIndex:2];
            [enc setBuffer:ly.kCacheQ8 offset:0 atIndex:3];
            [enc setBuffer:ly.vCacheQ8 offset:0 atIndex:4];
            [enc setBuffer:ly.kScaleQ8 offset:0 atIndex:5];
            [enc setBuffer:ly.vScaleQ8 offset:0 atIndex:6];
            [enc setBytes:&gp length:sizeof(gp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(llm.nHeads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:ctx.pFlashQ8Fwht];
            [enc setBuffer:llm.bQ offset:0 atIndex:0];
            [enc setBuffer:ly.kCacheQ8 offset:0 atIndex:1];
            [enc setBuffer:ly.vCacheQ8 offset:0 atIndex:2];
            [enc setBuffer:ly.kScaleQ8 offset:0 atIndex:3];
            [enc setBuffer:ly.vScaleQ8 offset:0 atIndex:4];
            [enc setBuffer:llm.bPartM offset:0 atIndex:5];
            [enc setBuffer:llm.bPartL offset:0 atIndex:6];
            [enc setBuffer:llm.bPartO offset:0 atIndex:7];
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(tg_att_x, llm.nKvHeads, 1)
                threadsPerThreadgroup:MTLSizeMake(sgs_att * 32u, 1, 1)];
        } else {
            [enc setComputePipelineState:ctx.pRopeKv];
            [enc setBuffer:llm.bQ offset:0 atIndex:0];
            [enc setBuffer:llm.bKcur offset:0 atIndex:1];
            [enc setBuffer:llm.bVcur offset:0 atIndex:2];
            [enc setBuffer:ly.kCache offset:0 atIndex:3];
            [enc setBuffer:ly.vCache offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            uint32_t half_hd = (uint32_t)(llm.headDim >> 1);
            [enc dispatchThreadgroups:MTLSizeMake((half_hd + 31u) / 32u, llm.nHeads, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:ctx.pFlashGen];
            [enc setBuffer:llm.bQ offset:0 atIndex:0];
            [enc setBuffer:ly.kCache offset:0 atIndex:1];
            [enc setBuffer:ly.vCache offset:0 atIndex:2];
            [enc setBuffer:llm.bPartM offset:0 atIndex:3];
            [enc setBuffer:llm.bPartL offset:0 atIndex:4];
            [enc setBuffer:llm.bPartO offset:0 atIndex:5];
            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tg_att_x, llm.nKvHeads, 1)
                threadsPerThreadgroup:MTLSizeMake(sgs_att * 32u, 1, 1)];
        }

        [enc setComputePipelineState:ctx.pFlashRed];
        [enc setBuffer:llm.bPartM offset:0 atIndex:0];
        [enc setBuffer:llm.bPartL offset:0 atIndex:1];
        [enc setBuffer:llm.bPartO offset:0 atIndex:2];
        [enc setBuffer:llm.bAttnO offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(llm.nHeads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        /* 5. SubLN + Wo (+ Residual) */
        if (use160) {
            [enc setComputePipelineState:ctx.pRmsH16];
            [enc setBuffer:llm.bAttnO offset:0 atIndex:0];
            [enc setBuffer:ly.gAttn offset:0 atIndex:1];
            [enc setBuffer:llm.bXqh offset:0 atIndex:2];
            [enc setBuffer:llm.bAsc offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Tern160M5LinearParams lp = { D, D, ly.wScale, 1u };
            uint32_t n_grps = (D + 4u) / 5u;
            bool use_5r = (D <= 6144u);
            uint32_t n_tgs = use_5r ? ((n_grps + 7u) / 8u) : ((((n_grps + 1u) >> 1) + 7u) / 8u);
            [enc setComputePipelineState:(use_5r ? ctx.pLin160_5r : ctx.pLin160_10r)];
            [enc setBuffer:ly.wo160 offset:0 atIndex:0];
            [enc setBuffer:llm.bXqh offset:0 atIndex:1];
            [enc setBuffer:llm.bAsc offset:0 atIndex:2];
            [enc setBuffer:llm.bX offset:0 atIndex:3];
            [enc setBuffer:ctx.bLut5 offset:0 atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:ctx.pRmsBp];
            [enc setBuffer:llm.bAttnO offset:0 atIndex:0];
            [enc setBuffer:ly.gAttn offset:0 atIndex:1];
            [enc setBuffer:llm.bXbp offset:0 atIndex:2];
            [enc setBuffer:llm.bAsc offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Tern200LinearParams lp = { D, D32, ly.wScale, 1u };
            uint32_t n_tgs = (((D + 1u) >> 1) + 7u) / 8u;
            [enc setComputePipelineState:ctx.pLin200];
            [enc setBuffer:ly.wo200 offset:0 atIndex:0];
            [enc setBuffer:llm.bXbp offset:0 atIndex:1];
            [enc setBuffer:llm.bAsc offset:0 atIndex:2];
            [enc setBuffer:llm.bX offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (capture_layer0_post_attn && l == 0u && optPostAttnBuf != nil) {
            /* Capture exact post-attention hidden state before FFN modifies bX */
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc endEncoding];
            /* Done via blit outside — handled cleanly by caller */
            return;
        }

        /* 6. FFN Pre-Norm + Gate/Up + SwiGLU SubLN + Wdown (+ Residual) */
        if (use160) {
            [enc setComputePipelineState:ctx.pRmsH16];
            [enc setBuffer:llm.bX offset:0 atIndex:0];
            [enc setBuffer:ly.g2 offset:0 atIndex:1];
            [enc setBuffer:llm.bXqh offset:0 atIndex:2];
            [enc setBuffer:llm.bAsc offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            FusedGateUp160M5Params gup = { Dff, D, ly.wScale };
            uint32_t tot_sg = 2u * ((((Dff + 4u) / 5u) + 1u) >> 1);
            [enc setComputePipelineState:ctx.pGu160];
            [enc setBuffer:ly.wg160 offset:0 atIndex:0];
            [enc setBuffer:ly.wu160 offset:0 atIndex:1];
            [enc setBuffer:llm.bXqh offset:0 atIndex:2];
            [enc setBuffer:llm.bAsc offset:0 atIndex:3];
            [enc setBuffer:llm.bGate offset:0 atIndex:4];
            [enc setBuffer:llm.bUp offset:0 atIndex:5];
            [enc setBuffer:ctx.bLut5 offset:0 atIndex:6];
            [enc setBytes:&gup length:sizeof(gup) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((tot_sg + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pSwigluH16];
            [enc setBuffer:llm.bGate offset:0 atIndex:0];
            [enc setBuffer:llm.bUp offset:0 atIndex:1];
            [enc setBuffer:ly.gFfn offset:0 atIndex:2];
            [enc setBuffer:llm.bXqh offset:0 atIndex:3];
            [enc setBuffer:llm.bAsc offset:0 atIndex:4];
            [enc setBytes:&Dff length:sizeof(Dff) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Tern160M5LinearParams dp = { D, Dff, ly.wScale, 1u };
            uint32_t n_grps = (D + 4u) / 5u;
            bool use_5r = (D <= 6144u);
            uint32_t n_tgs = use_5r ? ((n_grps + 7u) / 8u) : ((((n_grps + 1u) >> 1) + 7u) / 8u);
            [enc setComputePipelineState:(use_5r ? ctx.pLin160_5r : ctx.pLin160_10r)];
            [enc setBuffer:ly.wd160 offset:0 atIndex:0];
            [enc setBuffer:llm.bXqh offset:0 atIndex:1];
            [enc setBuffer:llm.bAsc offset:0 atIndex:2];
            [enc setBuffer:llm.bX offset:0 atIndex:3];
            [enc setBuffer:ctx.bLut5 offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:ctx.pRmsBp];
            [enc setBuffer:llm.bX offset:0 atIndex:0];
            [enc setBuffer:ly.g2 offset:0 atIndex:1];
            [enc setBuffer:llm.bXbp offset:0 atIndex:2];
            [enc setBuffer:llm.bAsc offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            FusedGateUp200Params gup = { Dff, D32, ly.wScale };
            uint32_t tot_sg = 2u * ((Dff + 1u) >> 1);
            [enc setComputePipelineState:ctx.pGu200];
            [enc setBuffer:ly.wg200 offset:0 atIndex:0];
            [enc setBuffer:ly.wu200 offset:0 atIndex:1];
            [enc setBuffer:llm.bXbp offset:0 atIndex:2];
            [enc setBuffer:llm.bAsc offset:0 atIndex:3];
            [enc setBuffer:llm.bGate offset:0 atIndex:4];
            [enc setBuffer:llm.bUp offset:0 atIndex:5];
            [enc setBytes:&gup length:sizeof(gup) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((tot_sg + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pSwigluBp];
            [enc setBuffer:llm.bGate offset:0 atIndex:0];
            [enc setBuffer:llm.bUp offset:0 atIndex:1];
            [enc setBuffer:ly.gFfn offset:0 atIndex:2];
            [enc setBuffer:llm.bXbp offset:0 atIndex:3];
            [enc setBuffer:llm.bAsc offset:0 atIndex:4];
            [enc setBytes:&Dff length:sizeof(Dff) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Tern200LinearParams dp = { D, Dff32, ly.wScale, 1u };
            uint32_t n_tgs = (((D + 1u) >> 1) + 7u) / 8u;
            [enc setComputePipelineState:ctx.pLin200];
            [enc setBuffer:ly.wd200 offset:0 atIndex:0];
            [enc setBuffer:llm.bXbp offset:0 atIndex:1];
            [enc setBuffer:llm.bAsc offset:0 atIndex:2];
            [enc setBuffer:llm.bX offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    /* Final RMSNorm (mem_device | mem_threadgroup barrier) */
    [enc setComputePipelineState:ctx.pFinalRms];
    [enc setBuffer:llm.bX offset:0 atIndex:0];
    [enc setBuffer:llm.bGammaFinal offset:0 atIndex:1];
    [enc setBuffer:llm.bX16 offset:0 atIndex:2];
    [enc setBuffer:llm.bXf32 offset:0 atIndex:3];
    [enc setBuffer:llm.bXbp offset:0 atIndex:4];
    [enc setBuffer:llm.bXqh offset:0 atIndex:5];
    [enc setBuffer:llm.bAsc offset:0 atIndex:6];
    [enc setBytes:&D length:sizeof(D) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    /* LM Head */
    LmHeadParams lmp = { V, D, D >> 2, 0u };
    if (mode == 0u || mode == 5u) {
        uint32_t n_sgs = (((V + 4u) / 5u) + 1u) >> 1;
        [enc setComputePipelineState:ctx.pLmT160];
        [enc setBuffer:llm.bLm160 offset:0 atIndex:0];
        [enc setBuffer:llm.bLmScale offset:0 atIndex:1];
        [enc setBuffer:llm.bXqh offset:0 atIndex:2];
        [enc setBuffer:llm.bAsc offset:0 atIndex:3];
        [enc setBuffer:llm.bLogits offset:0 atIndex:4];
        [enc setBuffer:ctx.bLut5 offset:0 atIndex:5];
        [enc setBytes:&lmp length:sizeof(lmp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((n_sgs + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (mode == 1u) {
        uint32_t n_sgs = (V + 1u) >> 1;
        [enc setComputePipelineState:ctx.pLmT200];
        [enc setBuffer:llm.bLm200 offset:0 atIndex:0];
        [enc setBuffer:llm.bLmScale offset:0 atIndex:1];
        [enc setBuffer:llm.bXbp offset:0 atIndex:2];
        [enc setBuffer:llm.bAsc offset:0 atIndex:3];
        [enc setBuffer:llm.bLogits offset:0 atIndex:4];
        [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n_sgs + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t n_sgs = (V + 1u) >> 1;
        [enc setComputePipelineState:ctx.pLmFp16];
        [enc setBuffer:llm.bEmbed offset:0 atIndex:0];
        [enc setBuffer:llm.bX16 offset:0 atIndex:1];
        [enc setBuffer:llm.bLogits offset:0 atIndex:2];
        [enc setBytes:&lmp length:sizeof(lmp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_sgs + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* Deterministic 2-stage Argmax (`tg_size == 256 <= 256`) */
    ArgmaxParams ap = { V, 0u, 0u, 0u };
    uint32_t n_parts = 128u;
    [enc setComputePipelineState:ctx.pArgmax1];
    [enc setBuffer:llm.bLogits offset:0 atIndex:0];
    [enc setBuffer:llm.bArgVal offset:0 atIndex:1];
    [enc setBuffer:llm.bArgIdx offset:0 atIndex:2];
    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ctx.pArgmax2];
    [enc setBuffer:llm.bArgVal offset:0 atIndex:0];
    [enc setBuffer:llm.bArgIdx offset:0 atIndex:1];
    [enc setBuffer:llm.bTokOut offset:0 atIndex:2];
    [enc setBuffer:llm.bMaxLogit offset:0 atIndex:3];
    [enc setBytes:&n_parts length:sizeof(n_parts) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

uint32_t phase_bitnet_gpu_decode_step(
    uint64_t handle,
    uint32_t token_id,
    size_t cur_seq,
    uint32_t mode
) {
    if (handle == 0u || cur_seq == 0u || mode > 5u) return UINT32_MAX;
    @autoreleasepool {
        PhaseBitnetLlm *llm = bitnet_llm_acquire(handle);
        if (llm == nil) return UINT32_MAX;
        pthread_mutex_lock(&llm->_opMu);
        uint32_t result = UINT32_MAX;
        if (cur_seq <= llm.kvStride && token_id < llm.V && !(mode == 5u && llm.headDim != 128u)) {
            if (mode == 3u) {
                result = cpu_llm_decode_step_impl(llm, token_id, cur_seq, NULL, NULL, NULL, NULL, true);
            } else if (mode == 4u) {
                /* Matched-KV exact CPU FP64 reference step against GPU's live KV cache (read-only) */
                result = cpu_llm_decode_step_impl(llm, token_id, cur_seq, NULL, NULL, NULL, NULL, false);
            } else {
                PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
                if (ctx != nil && ctx.queue != nil) {
                    *(uint32_t *)llm.bTokIn.contents = token_id;

                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                    if (cb && enc) {
                        encode_llm_gpu_step(ctx, llm, enc, cur_seq, mode, false, nil);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.status == MTLCommandBufferStatusCompleted) {
                            result = *(const uint32_t *)llm.bTokOut.contents;
                        }
                    }
                }
            }
        }
        pthread_mutex_unlock(&llm->_opMu);
        return result;
    }
}

int64_t phase_bitnet_gpu_llm_verify_numerics(
    uint64_t handle,
    uint32_t token_id,
    size_t cur_seq,
    double *out_metrics,
    size_t metrics_len
) {
    if (handle == 0u || cur_seq == 0u) return -1;
    @autoreleasepool {
        PhaseBitnetLlm *llm = bitnet_llm_acquire(handle);
        if (llm == nil) return -1;
        pthread_mutex_lock(&llm->_opMu);
        if (cur_seq > llm.kvStride || token_id >= llm.V) {
            pthread_mutex_unlock(&llm->_opMu);
            return -2;
        }
        PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
        if (ctx == nil || ctx.dev == nil || ctx.queue == nil) {
            pthread_mutex_unlock(&llm->_opMu);
            return -3;
        }
        const size_t D = llm.D;
        const size_t V = llm.V;
        const size_t kv_bytes = llm.nKvHeads * llm.kvStride * llm.headDim * sizeof(__fp16);

        /* Save current KV cache so verify_numerics is 100% side-effect free! */
        NSMutableArray<NSData *> *savedK = [NSMutableArray arrayWithCapacity:llm.nLayers];
        NSMutableArray<NSData *> *savedV = [NSMutableArray arrayWithCapacity:llm.nLayers];
        for (size_t l = 0; l < llm.nLayers; l++) {
            NSData *sk = [NSData dataWithBytes:llm.layers[l].kCache.contents length:kv_bytes];
            NSData *sv = [NSData dataWithBytes:llm.layers[l].vCache.contents length:kv_bytes];
            if (!sk || !sv) {
                pthread_mutex_unlock(&llm->_opMu);
                return -4;
            }
            [savedK addObject:sk];
            [savedV addObject:sv];
        }

        /* 1. CPU exact reference (without mutating KV cache) */
        float *cpu_post_attn = (float *)phase_bitnet_cpu_alloc128(D * sizeof(float));
        float *cpu_x = (float *)phase_bitnet_cpu_alloc128(D * sizeof(float));
        __fp16 *cpu_x16 = (__fp16 *)phase_bitnet_cpu_alloc128(D * sizeof(__fp16));
        float *cpu_logits = (float *)phase_bitnet_cpu_alloc128(V * sizeof(float));
        float *logits160 = (float *)phase_bitnet_cpu_alloc128(V * sizeof(float));
        if (!cpu_post_attn || !cpu_x || !cpu_x16 || !cpu_logits || !logits160) {
            if (logits160) phase_bitnet_cpu_free(logits160, V * sizeof(float));
            if (cpu_logits) phase_bitnet_cpu_free(cpu_logits, V * sizeof(float));
            if (cpu_x16) phase_bitnet_cpu_free(cpu_x16, D * sizeof(__fp16));
            if (cpu_x) phase_bitnet_cpu_free(cpu_x, D * sizeof(float));
            if (cpu_post_attn) phase_bitnet_cpu_free(cpu_post_attn, D * sizeof(float));
            pthread_mutex_unlock(&llm->_opMu);
            return -4;
        }
        uint32_t cpu_tok = cpu_llm_decode_step_impl(
            llm, token_id, cur_seq, cpu_post_attn, cpu_x, cpu_x16, cpu_logits, false
        );

        /* 2. Capture GPU layer-0 post-attention state (proving Race-Free FlashDecoding Split-K) */
        *(uint32_t *)llm.bTokIn.contents = token_id;
        id<MTLCommandBuffer> cb_attn = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc_attn = cb_attn ? [cb_attn computeCommandEncoder] : nil;
        if (!cb_attn || !enc_attn) {
            phase_bitnet_cpu_free(logits160, V * sizeof(float));
            phase_bitnet_cpu_free(cpu_logits, V * sizeof(float));
            phase_bitnet_cpu_free(cpu_x16, D * sizeof(__fp16));
            phase_bitnet_cpu_free(cpu_x, D * sizeof(float));
            phase_bitnet_cpu_free(cpu_post_attn, D * sizeof(float));
            pthread_mutex_unlock(&llm->_opMu);
            return -4;
        }
        encode_llm_gpu_step(ctx, llm, enc_attn, cur_seq, 0u, true, llm.bX);
        [cb_attn commit];
        [cb_attn waitUntilCompleted];
        double max_attn_diff = 0.0;
        const float *gpu_post_attn = (const float *)llm.bX.contents;
        for (size_t i = 0; i < D; i++) {
            double d = fabs((double)gpu_post_attn[i] - (double)cpu_post_attn[i]);
            if (d > max_attn_diff || isnan(d)) max_attn_diff = isnan(d) ? 1e9 : d;
        }

        /* Restore KV before full GPU 1.60b run */
        for (size_t l = 0; l < llm.nLayers; l++) {
            memcpy(llm.layers[l].kCache.contents, savedK[l].bytes, kv_bytes);
            memcpy(llm.layers[l].vCache.contents, savedV[l].bytes, kv_bytes);
        }

        /* 3. Poison bX16 with NaN BEFORE GPU 1.60b step to prove gpu_final_rmsnorm genuinely writes bX16! */
        uint16_t *x16_raw = (uint16_t *)llm.bX16.contents;
        for (size_t i = 0; i < D; i++) x16_raw[i] = 0x7E00u; /* FP16 quiet NaN */

        id<MTLCommandBuffer> cb160 = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc160 = cb160 ? [cb160 computeCommandEncoder] : nil;
        if (!cb160 || !enc160) {
            phase_bitnet_cpu_free(logits160, V * sizeof(float));
            phase_bitnet_cpu_free(cpu_logits, V * sizeof(float));
            phase_bitnet_cpu_free(cpu_x16, D * sizeof(__fp16));
            phase_bitnet_cpu_free(cpu_x, D * sizeof(float));
            phase_bitnet_cpu_free(cpu_post_attn, D * sizeof(float));
            pthread_mutex_unlock(&llm->_opMu);
            return -4;
        }
        encode_llm_gpu_step(ctx, llm, enc160, cur_seq, 0u, false, nil);
        [enc160 endEncoding];
        [cb160 commit];
        [cb160 waitUntilCompleted];

        uint32_t tok160 = *(const uint32_t *)llm.bTokOut.contents;
        memcpy(logits160, llm.bLogits.contents, V * sizeof(float));

        double max_x_raw = 0.0;
        const float *gpu_xf32 = (const float *)llm.bXf32.contents;
        for (size_t i = 0; i < D; i++) {
            double d = fabs((double)gpu_xf32[i] - (double)cpu_x[i]);
            if (d > max_x_raw || isnan(d)) max_x_raw = isnan(d) ? 1e9 : d;
        }

        double max_x16_diff = 0.0;
        const __fp16 *gpu_x16 = (const __fp16 *)llm.bX16.contents;
        for (size_t i = 0; i < D; i++) {
            float gv = (float)gpu_x16[i];
            if (isnan(gv) || isinf(gv)) {
                max_x16_diff = 1e9;
                break;
            }
            double d = fabs((double)gv - (double)(float)cpu_x16[i]);
            if (d > max_x16_diff) max_x16_diff = d;
        }

        /* 4. Explicitly test non-multiple-of-5 `p.v_offset` chunked `metal_tern160_m5_lm_head` (Wave 1 Audit Fix #1!) */
        uint32_t test_voff = (V > 64u) ? 37u : (uint32_t)(V / 3u);
        uint32_t test_vlen = (V > test_voff + 113u) ? 113u : (uint32_t)(V - test_voff);
        id<MTLBuffer> bChunkLogits = [ctx.dev newBufferWithLength:V * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cbChunk = bChunkLogits ? [ctx.queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> encChunk = cbChunk ? [cbChunk computeCommandEncoder] : nil;
        if (!bChunkLogits || !cbChunk || !encChunk) {
            for (size_t l = 0; l < llm.nLayers; l++) {
                memcpy(llm.layers[l].kCache.contents, savedK[l].bytes, kv_bytes);
                memcpy(llm.layers[l].vCache.contents, savedV[l].bytes, kv_bytes);
            }
            phase_bitnet_cpu_free(logits160, V * sizeof(float));
            phase_bitnet_cpu_free(cpu_logits, V * sizeof(float));
            phase_bitnet_cpu_free(cpu_x16, D * sizeof(__fp16));
            phase_bitnet_cpu_free(cpu_x, D * sizeof(float));
            phase_bitnet_cpu_free(cpu_post_attn, D * sizeof(float));
            pthread_mutex_unlock(&llm->_opMu);
            return -4;
        }
        float *cl = (float *)bChunkLogits.contents;
        for (size_t i = 0; i < V; i++) cl[i] = -777.0f; /* Sentinel outside [test_voff, test_voff + test_vlen) */
        LmHeadParams chunk_lmp = { test_vlen, (uint32_t)D, (uint32_t)(D >> 2), test_voff };
        uint32_t g_start = test_voff / 5u;
        uint32_t g_end = (test_voff + test_vlen + 4u) / 5u;
        uint32_t n_sgs_chunk = ((g_end - g_start) + 1u) >> 1;
        [encChunk setComputePipelineState:ctx.pLmT160];
        [encChunk setBuffer:llm.bLm160 offset:0 atIndex:0];
        [encChunk setBuffer:llm.bLmScale offset:0 atIndex:1];
        [encChunk setBuffer:llm.bXqh offset:0 atIndex:2];
        [encChunk setBuffer:llm.bAsc offset:0 atIndex:3];
        [encChunk setBuffer:bChunkLogits offset:0 atIndex:4];
        [encChunk setBuffer:ctx.bLut5 offset:0 atIndex:5];
        [encChunk setBytes:&chunk_lmp length:sizeof(chunk_lmp) atIndex:6];
        [encChunk dispatchThreadgroups:MTLSizeMake((n_sgs_chunk + 7u) / 8u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encChunk endEncoding];
        [cbChunk commit];
        [cbChunk waitUntilCompleted];

        double max_voffset_diff = 0.0;
        for (size_t v = 0; v < V; v++) {
            if (v >= test_voff && v < (size_t)(test_voff + test_vlen)) {
                double d = fabs((double)cl[v] - (double)logits160[v]);
                if (d > max_voffset_diff) max_voffset_diff = d;
            } else if (cl[v] != -777.0f) {
                /* Out-of-chunk write! */
                max_voffset_diff = 999.0;
            }
        }

        /* 5. Restore KV and run GPU 2.00b step to compare logits 1:1 */
        for (size_t l = 0; l < llm.nLayers; l++) {
            memcpy(llm.layers[l].kCache.contents, savedK[l].bytes, kv_bytes);
            memcpy(llm.layers[l].vCache.contents, savedV[l].bytes, kv_bytes);
        }
        id<MTLCommandBuffer> cb200 = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc200 = cb200 ? [cb200 computeCommandEncoder] : nil;
        if (!cb200 || !enc200) {
            phase_bitnet_cpu_free(logits160, V * sizeof(float));
            phase_bitnet_cpu_free(cpu_logits, V * sizeof(float));
            phase_bitnet_cpu_free(cpu_x16, D * sizeof(__fp16));
            phase_bitnet_cpu_free(cpu_x, D * sizeof(float));
            phase_bitnet_cpu_free(cpu_post_attn, D * sizeof(float));
            pthread_mutex_unlock(&llm->_opMu);
            return -4;
        }
        encode_llm_gpu_step(ctx, llm, enc200, cur_seq, 1u, false, nil);
        [enc200 endEncoding];
        [cb200 commit];
        [cb200 waitUntilCompleted];

        uint32_t tok200 = *(const uint32_t *)llm.bTokOut.contents;
        const float *logits200 = (const float *)llm.bLogits.contents;
        double max_160_vs_200 = 0.0;
        double max_160_vs_cpu = 0.0;
        for (size_t v = 0; v < V; v++) {
            double d12 = fabs((double)logits160[v] - (double)logits200[v]);
            if (d12 > max_160_vs_200) max_160_vs_200 = d12;
            double d1c = fabs((double)logits160[v] - (double)cpu_logits[v]);
            if (d1c > max_160_vs_cpu) max_160_vs_cpu = d1c;
        }

        /* 6. Verify ALL 4 Wave 1 Kernel Guards! */
        int guards_ok = 0;
        {
            /* Guard A: gpu_embed_lookup with out-of-range tok_id >= V leaves output untouched */
            id<MTLBuffer> bBadTok = [ctx.dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSent = [ctx.dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cbG = (bBadTok && bSent) ? [ctx.queue commandBuffer] : nil;
            id<MTLComputeCommandEncoder> encG = cbG ? [cbG computeCommandEncoder] : nil;
            if (bBadTok && bSent && cbG && encG) {
                *(uint32_t *)bBadTok.contents = (uint32_t)(V + 7u);
                float *sf = (float *)bSent.contents;
                for (size_t i = 0; i < D; i++) sf[i] = 123.5f;
                EmbedParams ep = { (uint32_t)(D >> 2), (uint32_t)V };
                [encG setComputePipelineState:ctx.pEmbed];
                [encG setBuffer:llm.bEmbed offset:0 atIndex:0];
                [encG setBuffer:bBadTok offset:0 atIndex:1];
                [encG setBuffer:bSent offset:0 atIndex:2];
                [encG setBytes:&ep length:sizeof(ep) atIndex:3];
                [encG dispatchThreadgroups:MTLSizeMake(((D >> 2) + 255u) / 256u, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [encG endEncoding];
                [cbG commit];
                [cbG waitUntilCompleted];
                bool ok = true;
                for (size_t i = 0; i < D; i++) if (sf[i] != 123.5f) { ok = false; break; }
                if (ok) guards_ok++;
            }
        }
        {
            /* Guard B: gpu_flashdecoding_splitk_reduce_gen rejects tg_size == 64 != 32 */
            id<MTLBuffer> bSent = [ctx.dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cbG = bSent ? [ctx.queue commandBuffer] : nil;
            id<MTLComputeCommandEncoder> encG = cbG ? [cbG computeCommandEncoder] : nil;
            if (bSent && cbG && encG) {
                float *sf = (float *)bSent.contents;
                for (size_t i = 0; i < D; i++) sf[i] = -42.25f;
                GqaGenParams gp = { (uint32_t)llm.nHeads, (uint32_t)llm.nKvHeads, (uint32_t)llm.headDim,
                                    (uint32_t)cur_seq, (uint32_t)llm.kvStride, 4u, 0.0f, 0u };
                [encG setComputePipelineState:ctx.pFlashRed];
                [encG setBuffer:llm.bPartM offset:0 atIndex:0];
                [encG setBuffer:llm.bPartL offset:0 atIndex:1];
                [encG setBuffer:llm.bPartO offset:0 atIndex:2];
                [encG setBuffer:bSent offset:0 atIndex:3];
                [encG setBytes:&gp length:sizeof(gp) atIndex:4];
                [encG dispatchThreadgroups:MTLSizeMake(llm.nHeads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [encG endEncoding];
                [cbG commit];
                [cbG waitUntilCompleted];
                bool ok = true;
                for (size_t i = 0; i < D; i++) if (sf[i] != -42.25f) { ok = false; break; }
                if (ok) guards_ok++;
            }
        }
        {
            /* Guard C: gpu_flashdecoding_splitk_gen rejects head_dim == 512 > 256 */
            id<MTLBuffer> bSentM = [ctx.dev newBufferWithLength:64u * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cbG = bSentM ? [ctx.queue commandBuffer] : nil;
            id<MTLComputeCommandEncoder> encG = cbG ? [cbG computeCommandEncoder] : nil;
            if (bSentM && cbG && encG) {
                float *sf = (float *)bSentM.contents;
                for (size_t i = 0; i < 64u; i++) sf[i] = 77.75f;
                GqaGenParams gp = { 4u, 1u, 512u, 16u, 16u, 4u, 0.0f, 0u };
                [encG setComputePipelineState:ctx.pFlashGen];
                [encG setBuffer:llm.bQ offset:0 atIndex:0];
                [encG setBuffer:llm.layers[0].kCache offset:0 atIndex:1];
                [encG setBuffer:llm.layers[0].vCache offset:0 atIndex:2];
                [encG setBuffer:bSentM offset:0 atIndex:3];
                [encG setBuffer:llm.bPartL offset:0 atIndex:4];
                [encG setBuffer:llm.bPartO offset:0 atIndex:5];
                [encG setBytes:&gp length:sizeof(gp) atIndex:6];
                [encG dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [encG endEncoding];
                [cbG commit];
                [cbG waitUntilCompleted];
                bool ok = true;
                for (size_t i = 0; i < 64u; i++) if (sf[i] != 77.75f) { ok = false; break; }
                if (ok) guards_ok++;
            }
        }
        {
            /* Guard D: gpu_argmax_stage1 rejects tg_size == 512 > 256 */
            id<MTLBuffer> bSentIdx = [ctx.dev newBufferWithLength:16u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cbG = bSentIdx ? [ctx.queue commandBuffer] : nil;
            id<MTLComputeCommandEncoder> encG = cbG ? [cbG computeCommandEncoder] : nil;
            if (bSentIdx && cbG && encG) {
                uint32_t *si = (uint32_t *)bSentIdx.contents;
                for (size_t i = 0; i < 16u; i++) si[i] = 0xDEADBEEFu;
                ArgmaxParams ap = { (uint32_t)V, 0u, 0u, 0u };
                [encG setComputePipelineState:ctx.pArgmax1];
                [encG setBuffer:llm.bLogits offset:0 atIndex:0];
                [encG setBuffer:llm.bArgVal offset:0 atIndex:1];
                [encG setBuffer:bSentIdx offset:0 atIndex:2];
                [encG setBytes:&ap length:sizeof(ap) atIndex:3];
                [encG dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                [encG endEncoding];
                [cbG commit];
                [cbG waitUntilCompleted];
                bool ok = true;
                for (size_t i = 0; i < 16u; i++) if (si[i] != 0xDEADBEEFu) { ok = false; break; }
                if (ok) guards_ok++;
            }
        }

        /* Restore caller's exact KV cache */
        for (size_t l = 0; l < llm.nLayers; l++) {
            memcpy(llm.layers[l].kCache.contents, savedK[l].bytes, kv_bytes);
            memcpy(llm.layers[l].vCache.contents, savedV[l].bytes, kv_bytes);
        }

        phase_bitnet_cpu_free(logits160, V * sizeof(float));
        phase_bitnet_cpu_free(cpu_logits, V * sizeof(float));
        phase_bitnet_cpu_free(cpu_x16, D * sizeof(__fp16));
        phase_bitnet_cpu_free(cpu_x, D * sizeof(float));
        phase_bitnet_cpu_free(cpu_post_attn, D * sizeof(float));

        if (out_metrics != NULL) {
            if (metrics_len > 0u) out_metrics[0] = max_x_raw;
            if (metrics_len > 1u) out_metrics[1] = max_x16_diff;
            if (metrics_len > 2u) out_metrics[2] = max_attn_diff;
            if (metrics_len > 3u) out_metrics[3] = max_160_vs_200;
            if (metrics_len > 4u) out_metrics[4] = max_160_vs_cpu;
            if (metrics_len > 5u) out_metrics[5] = max_voffset_diff;
            if (metrics_len > 6u) out_metrics[6] = (double)guards_ok;
            if (metrics_len > 7u) out_metrics[7] = (tok160 == tok200 && tok160 == cpu_tok) ? 1.0 : 0.0;
        }

        int64_t err_mask = 0;
        if (max_x_raw >= 1e-4) err_mask |= 1;
        if (max_x16_diff >= 1e-3) err_mask |= 2;
        if (max_attn_diff >= 1e-4) err_mask |= 4;
        if (max_160_vs_200 >= 1e-4) err_mask |= 8;
        if (max_160_vs_cpu >= 2e-3) err_mask |= 16;
        if (max_voffset_diff != 0.0) err_mask |= 32;
        if (guards_ok != 4) err_mask |= 64;
        if (!(tok160 == tok200 && tok160 == cpu_tok)) err_mask |= 128;
        pthread_mutex_unlock(&llm->_opMu);
        return err_mask;
    }
}

void phase_bitnet_gpu_llm_free(uint64_t handle) {
    if (handle == 0u) return;
    uint64_t slot_id = handle & 0xFFULL;
    uint64_t gen = handle >> 8;
    if (slot_id < 1ULL || slot_id > (uint64_t)PHASE_BITNET_MAX_LLM_HANDLES || gen == 0ULL) {
        return;
    }
    size_t idx = (size_t)(slot_id - 1ULL);
    @autoreleasepool {
        PhaseBitnetLlm *llm = nil;
        pthread_mutex_lock(&g_llm_table_mu);
        if (g_llm_slots[idx].in_use && g_llm_slots[idx].generation == gen) {
            llm = g_llm_slot_objs[idx];
            g_llm_slot_objs[idx] = nil;
            g_llm_slots[idx].in_use = 0;
            uint64_t next_gen = (gen + 1ULL) & 0x007FFFFFFFFFFFFFULL;
            if (next_gen == 0ULL) next_gen = 1ULL;
            g_llm_slots[idx].generation = next_gen;
        }
        pthread_mutex_unlock(&g_llm_table_mu);
        if (llm != nil) {
            /* Drain any in-flight decode_step / reset_kv / verify_numerics before releasing */
            pthread_mutex_lock(&llm->_opMu);
            if (llm.trackToken != NULL) {
                phase_bitnet_cpu_free(llm.trackToken, 128u);
                llm.trackToken = NULL;
            }
            pthread_mutex_unlock(&llm->_opMu);
            llm = nil;
        }
    }
}

/* ============================================================================
 * 5. Cold-DRAM Apple M5 Pro Full-Scale Benchmarks (`2B-4T` & `7B`, `seq=512` & `4096`)
 * ============================================================================ */
static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static inline double now_ms_monotonic(void) {
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

@interface PhaseBenchLayer : NSObject
@property (nonatomic, strong) id<MTLBuffer> wq, wk, wv, wo, wg, wu, wd;
@property (nonatomic, strong) id<MTLBuffer> g1, g2, gAttn, gFfn;
@property (nonatomic, strong) id<MTLBuffer> kCache, vCache;
@property (nonatomic, strong) id<MTLBuffer> kScale, vScale;
@end

@implementation PhaseBenchLayer
@end

int64_t phase_bitnet_gpu_bench_m5(
    uint32_t config_id,
    size_t seq_len,
    uint32_t lm_mode, /* 0=1.60b tern, 1=2.00b tern, 2=1.60b FP16 lm_head, 3=2.00b FP16 lm_head, 4=1.60b tern + Wave 5 Near-Bent FWHT INT8 KV */
    double *out_metrics,
    size_t metrics_len
) {
    if (config_id > 1u || lm_mode > 4u || seq_len == 0u || seq_len > 8192u) return -1;

    @autoreleasepool {
        PhaseBitnetMetalCtx *ctx = bitnet_metal_ctx();
        if (ctx == nil || ctx.dev == nil || ctx.queue == nil) return -2;
        const size_t L     = (config_id == 0u) ? 30u : 32u;
        const size_t D     = (config_id == 0u) ? 2560u : 4096u;
        const size_t H     = (config_id == 0u) ? 20u : 32u;
        const size_t Hkv   = (config_id == 0u) ? 5u : 8u;
        const size_t HD    = 128u;
        const size_t Mkv   = Hkv * HD;
        const size_t Dff   = (config_id == 0u) ? 6912u : 11008u;
        const size_t V     = 128256u;
        const size_t kv_st = seq_len + 32u;

        const bool use160 = (lm_mode == 0u || lm_mode == 2u || lm_mode == 4u);
        const bool fp16_lm = (lm_mode == 2u || lm_mode == 3u);
        const bool use_q8_fwht = (lm_mode == 4u);
        const float w_sc = 0.22f / sqrtf((float)D);
        uint64_t rng = 0xB17E2026ULL + (uint64_t)config_id * 997ULL + (uint64_t)seq_len * 31ULL;

        /* Embedding table (small active row lookup: allocate 256-row table for cold bench embed lookup
         * so lm_fp16 is 100% separate non-overlapping cold DRAM!) */
        const size_t embed_V = 256u;
        id<MTLBuffer> bEmbed = [ctx.dev newBufferWithLength:embed_V * D * sizeof(__fp16)
                                                    options:MTLResourceStorageModeShared];
        if (bEmbed == nil) return -3;
        __fp16 *ep_buf = (__fp16 *)bEmbed.contents;
        for (size_t i = 0; i < embed_V * D; i++) ep_buf[i] = (__fp16)m5_prng_f32(&rng, -0.35f, 0.35f);

        id<MTLBuffer> bGammaFinal = [ctx.dev newBufferWithLength:D * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
        if (bGammaFinal == nil) return -3;
        float *gf = (float *)bGammaFinal.contents;
        for (size_t i = 0; i < D; i++) gf[i] = m5_prng_f32(&rng, 0.85f, 1.15f);

        id<MTLBuffer> bLmW = nil;
        id<MTLBuffer> bLmSc = nil;
        if (fp16_lm) {
            bLmW = [ctx.dev newBufferWithLength:V * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
            if (bLmW == nil) return -3;
            __fp16 *lw = (__fp16 *)bLmW.contents;
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            uint64_t s0 = m5_splitmix64(&rng);
            dispatch_apply(8u, q, ^(size_t c) {
                size_t r0 = c * V / 8u, r1 = (c + 1u) * V / 8u;
                uint64_t lr = s0 ^ ((uint64_t)(c + 1u) * 0x9e3779b97f4a7c15ULL);
                for (size_t r = r0; r < r1; r++) {
                    __fp16 *row = lw + r * D;
                    for (size_t d = 0; d < D; d++) row[d] = (__fp16)m5_prng_f32(&lr, -0.05f, 0.05f);
                }
            });
        } else {
            bLmW = use160 ? gen_unbiased_160_only(ctx.dev, V, D, m5_splitmix64(&rng))
                          : gen_unbiased_200_only(ctx.dev, V, D, m5_splitmix64(&rng));
            bLmSc = [ctx.dev newBufferWithLength:V * sizeof(float) options:MTLResourceStorageModeShared];
            if (bLmW == nil || bLmSc == nil) return -3;
            float *lsc = (float *)bLmSc.contents;
            float base_sc = 0.25f / sqrtf((float)D);
            for (size_t v = 0; v < V; v++) lsc[v] = base_sc * m5_prng_f32(&rng, 0.85f, 1.15f);
        }

        /* Allocate ALL L layers in distinct cold DRAM buffers! */
        NSMutableArray<PhaseBenchLayer *> *layers = [NSMutableArray arrayWithCapacity:L];
        size_t kv_bytes = use_q8_fwht ? (Hkv * kv_st * HD * sizeof(int8_t))
                                      : (Hkv * kv_st * HD * sizeof(__fp16));
        size_t kv_scale_bytes = Hkv * kv_st * sizeof(float);
        /* Precompute 8 deterministic rotated-INT8 patterns when benchmarking mode 4 */
        int8_t pat_q8[8][128];
        float  pat_sc[8];
        if (use_q8_fwht) {
            for (size_t p = 0; p < 8u; p++) {
                float tmp[128];
                float val = 0.05f * (float)p - 0.175f;
                for (size_t d = 0; d < 128u; d++) tmp[d] = val;
                cpu_bent_fwht128_quant_i8(tmp, pat_q8[p], &pat_sc[p]);
            }
        }
        for (size_t l = 0; l < L; l++) {
            PhaseBenchLayer *ly = [[PhaseBenchLayer alloc] init];
            if (use160) {
                ly.wq = gen_unbiased_160_only(ctx.dev, D, D, m5_splitmix64(&rng));
                ly.wk = gen_unbiased_160_only(ctx.dev, Mkv, D, m5_splitmix64(&rng));
                ly.wv = gen_unbiased_160_only(ctx.dev, Mkv, D, m5_splitmix64(&rng));
                ly.wo = gen_unbiased_160_only(ctx.dev, D, D, m5_splitmix64(&rng));
                ly.wg = gen_unbiased_160_only(ctx.dev, Dff, D, m5_splitmix64(&rng));
                ly.wu = gen_unbiased_160_only(ctx.dev, Dff, D, m5_splitmix64(&rng));
                ly.wd = gen_unbiased_160_only(ctx.dev, D, Dff, m5_splitmix64(&rng));
            } else {
                ly.wq = gen_unbiased_200_only(ctx.dev, D, D, m5_splitmix64(&rng));
                ly.wk = gen_unbiased_200_only(ctx.dev, Mkv, D, m5_splitmix64(&rng));
                ly.wv = gen_unbiased_200_only(ctx.dev, Mkv, D, m5_splitmix64(&rng));
                ly.wo = gen_unbiased_200_only(ctx.dev, D, D, m5_splitmix64(&rng));
                ly.wg = gen_unbiased_200_only(ctx.dev, Dff, D, m5_splitmix64(&rng));
                ly.wu = gen_unbiased_200_only(ctx.dev, Dff, D, m5_splitmix64(&rng));
                ly.wd = gen_unbiased_200_only(ctx.dev, D, Dff, m5_splitmix64(&rng));
            }
            ly.g1    = [ctx.dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
            ly.g2    = [ctx.dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
            ly.gAttn = [ctx.dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
            ly.gFfn  = [ctx.dev newBufferWithLength:Dff * sizeof(float) options:MTLResourceStorageModeShared];
            ly.kCache = [ctx.dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
            ly.vCache = [ctx.dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
            if (use_q8_fwht) {
                ly.kScale = [ctx.dev newBufferWithLength:kv_scale_bytes options:MTLResourceStorageModeShared];
                ly.vScale = [ctx.dev newBufferWithLength:kv_scale_bytes options:MTLResourceStorageModeShared];
            }
            if (ly.wq == nil || ly.wk == nil || ly.wv == nil || ly.wo == nil
                || ly.wg == nil || ly.wu == nil || ly.wd == nil
                || ly.g1 == nil || ly.g2 == nil || ly.gAttn == nil || ly.gFfn == nil
                || ly.kCache == nil || ly.vCache == nil
                || (use_q8_fwht && (ly.kScale == nil || ly.vScale == nil))) {
                return -3;
            }
            float *p1 = (float *)ly.g1.contents, *p2 = (float *)ly.g2.contents, *pa = (float *)ly.gAttn.contents;
            for (size_t i = 0; i < D; i++) { p1[i] = 1.0f; p2[i] = 1.0f; pa[i] = 1.0f; }
            float *pf = (float *)ly.gFfn.contents;
            for (size_t i = 0; i < Dff; i++) pf[i] = 1.0f;

            memset(ly.kCache.contents, 0, kv_bytes);
            memset(ly.vCache.contents, 0, kv_bytes);
            if (use_q8_fwht) {
                memset(ly.kScale.contents, 0, kv_scale_bytes);
                memset(ly.vScale.contents, 0, kv_scale_bytes);
                int8_t *kc8 = (int8_t *)ly.kCache.contents;
                int8_t *vc8 = (int8_t *)ly.vCache.contents;
                float *ks = (float *)ly.kScale.contents;
                float *vs = (float *)ly.vScale.contents;
                for (size_t kvh = 0; kvh < Hkv; kvh++) {
                    size_t sbase = kvh * kv_st;
                    for (size_t s = 0; s < seq_len; s++) {
                        size_t pat = (s + kvh + l) & 7u;
                        memcpy(kc8 + (sbase + s) * HD, pat_q8[pat], HD);
                        memcpy(vc8 + (sbase + s) * HD, pat_q8[pat], HD);
                        ks[sbase + s] = pat_sc[pat];
                        vs[sbase + s] = pat_sc[pat];
                    }
                }
            } else {
                __fp16 *kc = (__fp16 *)ly.kCache.contents;
                __fp16 *vc = (__fp16 *)ly.vCache.contents;
                for (size_t kvh = 0; kvh < Hkv; kvh++) {
                    size_t base = kvh * kv_st * HD;
                    for (size_t s = 0; s < seq_len; s++) {
                        __fp16 val = (__fp16)(0.05f * (float)((s + kvh + l) & 7u) - 0.175f);
                        for (size_t d = 0; d < HD; d++) {
                            kc[base + s * HD + d] = val;
                            vc[base + s * HD + d] = val;
                        }
                    }
                }
            }
            [layers addObject:ly];
        }

        /* Scratch */
        size_t max_k32 = (Dff + 31u) >> 5;
        uint32_t ns = choose_num_splits((uint32_t)seq_len);
        uint32_t sgs_att = (ns < 4u) ? ns : 4u;
        uint32_t tg_att_x = (ns + sgs_att - 1u) / sgs_att;

        id<MTLBuffer> bTokIn    = [ctx.dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTokOut   = [ctx.dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMaxLogit = [ctx.dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX        = [ctx.dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX16      = [ctx.dev newBufferWithLength:D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXf32     = [ctx.dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXqh      = [ctx.dev newBufferWithLength:Dff * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXbp      = [ctx.dev newBufferWithLength:max_k32 * 8u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAsc      = [ctx.dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ        = [ctx.dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bKcur     = [ctx.dev newBufferWithLength:Mkv * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bVcur     = [ctx.dev newBufferWithLength:Mkv * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAttnO    = [ctx.dev newBufferWithLength:D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGate     = [ctx.dev newBufferWithLength:Dff * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bUp       = [ctx.dev newBufferWithLength:Dff * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPartM    = [ctx.dev newBufferWithLength:H * ns * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPartL    = [ctx.dev newBufferWithLength:H * ns * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPartO    = [ctx.dev newBufferWithLength:H * ns * HD * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bLogits   = [ctx.dev newBufferWithLength:V * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bArgVal   = [ctx.dev newBufferWithLength:256u * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bArgIdx   = [ctx.dev newBufferWithLength:256u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (bTokIn == nil || bTokOut == nil || bMaxLogit == nil || bX == nil || bX16 == nil
            || bXf32 == nil || bXqh == nil || bXbp == nil || bAsc == nil || bQ == nil
            || bKcur == nil || bVcur == nil || bAttnO == nil || bGate == nil || bUp == nil
            || bPartM == nil || bPartL == nil || bPartO == nil || bLogits == nil
            || bArgVal == nil || bArgIdx == nil) {
            return -3;
        }

        const uint32_t Du = (uint32_t)D, D4 = Du >> 2, D32 = Du >> 5;
        const uint32_t Dffu = (uint32_t)Dff, Dff32 = Dffu >> 5;
        const uint32_t Mkvu = (uint32_t)Mkv, Vu = (uint32_t)V;
        const bool use_5r_D = (D <= 6144u);
        const uint32_t tgs_D_160 = use_5r_D ? ((((Du + 4u) / 5u) + 7u) / 8u)
                                            : (((((Du + 4u) / 5u) + 1u) >> 1) + 7u) / 8u;
        const uint32_t tgs_D_200 = (((Du + 1u) >> 1) + 7u) / 8u;
        const uint32_t tgs_qkv_160 = (((((Du + 4u) / 5u) + 1u) >> 1) + 2u * ((((Mkvu + 4u) / 5u) + 1u) >> 1) + 7u) / 8u;
        const uint32_t tgs_qkv_200 = (((Du + 1u) >> 1) + 2u * ((Mkvu + 1u) >> 1) + 7u) / 8u;
        const uint32_t tgs_gu_160 = (2u * ((((Dffu + 4u) / 5u) + 1u) >> 1) + 7u) / 8u;
        const uint32_t tgs_gu_200 = (2u * ((Dffu + 1u) >> 1) + 7u) / 8u;

        const int kWarmup = 3;
        const int kRuns = 11;
        double wall_ms[11];
        double gpu_ms[11];
        uint32_t last_tok = 0u;

        for (int it = 0; it < kWarmup + kRuns; it++) {
            uint32_t cur_tok = (uint32_t)((it * 13 + 7) % embed_V);
            *(uint32_t *)bTokIn.contents = cur_tok;
            size_t cur_seq = seq_len + (size_t)(it % 16);

            GqaGenParams gp = {
                (uint32_t)H, (uint32_t)Hkv, (uint32_t)HD,
                (uint32_t)cur_seq, (uint32_t)kv_st, ns, (float)(cur_seq - 1u), 0u
            };

            double t0 = now_ms_monotonic();
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
            if (cb == nil || enc == nil) return -4;

            EmbedParams ep = { D4, (uint32_t)embed_V };
            [enc setComputePipelineState:ctx.pEmbed];
            [enc setBuffer:bEmbed offset:0 atIndex:0];
            [enc setBuffer:bTokIn offset:0 atIndex:1];
            [enc setBuffer:bX offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (size_t l = 0; l < L; l++) {
                PhaseBenchLayer *ly = layers[l];
                if (use160) {
                    [enc setComputePipelineState:ctx.pRmsH16];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:ly.g1 offset:0 atIndex:1];
                    [enc setBuffer:bXqh offset:0 atIndex:2];
                    [enc setBuffer:bAsc offset:0 atIndex:3];
                    [enc setBytes:&Du length:sizeof(Du) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    FusedQkv160M5Params qp = { Du, Mkvu, Du, w_sc };
                    [enc setComputePipelineState:ctx.pQkv160];
                    [enc setBuffer:ly.wq offset:0 atIndex:0];
                    [enc setBuffer:ly.wk offset:0 atIndex:1];
                    [enc setBuffer:ly.wv offset:0 atIndex:2];
                    [enc setBuffer:bXqh offset:0 atIndex:3];
                    [enc setBuffer:bAsc offset:0 atIndex:4];
                    [enc setBuffer:bQ offset:0 atIndex:5];
                    [enc setBuffer:bKcur offset:0 atIndex:6];
                    [enc setBuffer:bVcur offset:0 atIndex:7];
                    [enc setBuffer:ctx.bLut5 offset:0 atIndex:8];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_qkv_160, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pRmsBp];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:ly.g1 offset:0 atIndex:1];
                    [enc setBuffer:bXbp offset:0 atIndex:2];
                    [enc setBuffer:bAsc offset:0 atIndex:3];
                    [enc setBytes:&Du length:sizeof(Du) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    FusedQkv200Params qp = { Du, Mkvu, D32, w_sc };
                    [enc setComputePipelineState:ctx.pQkv200];
                    [enc setBuffer:ly.wq offset:0 atIndex:0];
                    [enc setBuffer:ly.wk offset:0 atIndex:1];
                    [enc setBuffer:ly.wv offset:0 atIndex:2];
                    [enc setBuffer:bXbp offset:0 atIndex:3];
                    [enc setBuffer:bAsc offset:0 atIndex:4];
                    [enc setBuffer:bQ offset:0 atIndex:5];
                    [enc setBuffer:bKcur offset:0 atIndex:6];
                    [enc setBuffer:bVcur offset:0 atIndex:7];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_qkv_200, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                if (use_q8_fwht) {
                    [enc setComputePipelineState:ctx.pRopeKvQ8Fwht];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:bKcur offset:0 atIndex:1];
                    [enc setBuffer:bVcur offset:0 atIndex:2];
                    [enc setBuffer:ly.kCache offset:0 atIndex:3];
                    [enc setBuffer:ly.vCache offset:0 atIndex:4];
                    [enc setBuffer:ly.kScale offset:0 atIndex:5];
                    [enc setBuffer:ly.vScale offset:0 atIndex:6];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:ctx.pFlashQ8Fwht];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:ly.kCache offset:0 atIndex:1];
                    [enc setBuffer:ly.vCache offset:0 atIndex:2];
                    [enc setBuffer:ly.kScale offset:0 atIndex:3];
                    [enc setBuffer:ly.vScale offset:0 atIndex:4];
                    [enc setBuffer:bPartM offset:0 atIndex:5];
                    [enc setBuffer:bPartL offset:0 atIndex:6];
                    [enc setBuffer:bPartO offset:0 atIndex:7];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(tg_att_x, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(sgs_att * 32u, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pRopeKv];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:bKcur offset:0 atIndex:1];
                    [enc setBuffer:bVcur offset:0 atIndex:2];
                    [enc setBuffer:ly.kCache offset:0 atIndex:3];
                    [enc setBuffer:ly.vCache offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(2, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:ctx.pFlashGen];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:ly.kCache offset:0 atIndex:1];
                    [enc setBuffer:ly.vCache offset:0 atIndex:2];
                    [enc setBuffer:bPartM offset:0 atIndex:3];
                    [enc setBuffer:bPartL offset:0 atIndex:4];
                    [enc setBuffer:bPartO offset:0 atIndex:5];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(tg_att_x, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(sgs_att * 32u, 1, 1)];
                }

                [enc setComputePipelineState:ctx.pFlashRed];
                [enc setBuffer:bPartM offset:0 atIndex:0];
                [enc setBuffer:bPartL offset:0 atIndex:1];
                [enc setBuffer:bPartO offset:0 atIndex:2];
                [enc setBuffer:bAttnO offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (use160) {
                    [enc setComputePipelineState:ctx.pRmsH16];
                    [enc setBuffer:bAttnO offset:0 atIndex:0];
                    [enc setBuffer:ly.gAttn offset:0 atIndex:1];
                    [enc setBuffer:bXqh offset:0 atIndex:2];
                    [enc setBuffer:bAsc offset:0 atIndex:3];
                    [enc setBytes:&Du length:sizeof(Du) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    Tern160M5LinearParams wop = { Du, Du, w_sc, 1u };
                    [enc setComputePipelineState:(use_5r_D ? ctx.pLin160_5r : ctx.pLin160_10r)];
                    [enc setBuffer:ly.wo offset:0 atIndex:0];
                    [enc setBuffer:bXqh offset:0 atIndex:1];
                    [enc setBuffer:bAsc offset:0 atIndex:2];
                    [enc setBuffer:bX offset:0 atIndex:3];
                    [enc setBuffer:ctx.bLut5 offset:0 atIndex:4];
                    [enc setBytes:&wop length:sizeof(wop) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_D_160, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:ctx.pRmsH16];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:ly.g2 offset:0 atIndex:1];
                    [enc setBuffer:bXqh offset:0 atIndex:2];
                    [enc setBuffer:bAsc offset:0 atIndex:3];
                    [enc setBytes:&Du length:sizeof(Du) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    FusedGateUp160M5Params gup = { Dffu, Du, w_sc };
                    [enc setComputePipelineState:ctx.pGu160];
                    [enc setBuffer:ly.wg offset:0 atIndex:0];
                    [enc setBuffer:ly.wu offset:0 atIndex:1];
                    [enc setBuffer:bXqh offset:0 atIndex:2];
                    [enc setBuffer:bAsc offset:0 atIndex:3];
                    [enc setBuffer:bGate offset:0 atIndex:4];
                    [enc setBuffer:bUp offset:0 atIndex:5];
                    [enc setBuffer:ctx.bLut5 offset:0 atIndex:6];
                    [enc setBytes:&gup length:sizeof(gup) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_gu_160, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:ctx.pSwigluH16];
                    [enc setBuffer:bGate offset:0 atIndex:0];
                    [enc setBuffer:bUp offset:0 atIndex:1];
                    [enc setBuffer:ly.gFfn offset:0 atIndex:2];
                    [enc setBuffer:bXqh offset:0 atIndex:3];
                    [enc setBuffer:bAsc offset:0 atIndex:4];
                    [enc setBytes:&Dffu length:sizeof(Dffu) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    Tern160M5LinearParams wdp = { Du, Dffu, w_sc, 1u };
                    [enc setComputePipelineState:(use_5r_D ? ctx.pLin160_5r : ctx.pLin160_10r)];
                    [enc setBuffer:ly.wd offset:0 atIndex:0];
                    [enc setBuffer:bXqh offset:0 atIndex:1];
                    [enc setBuffer:bAsc offset:0 atIndex:2];
                    [enc setBuffer:bX offset:0 atIndex:3];
                    [enc setBuffer:ctx.bLut5 offset:0 atIndex:4];
                    [enc setBytes:&wdp length:sizeof(wdp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_D_160, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pRmsBp];
                    [enc setBuffer:bAttnO offset:0 atIndex:0];
                    [enc setBuffer:ly.gAttn offset:0 atIndex:1];
                    [enc setBuffer:bXbp offset:0 atIndex:2];
                    [enc setBuffer:bAsc offset:0 atIndex:3];
                    [enc setBytes:&Du length:sizeof(Du) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    Tern200LinearParams wop = { Du, D32, w_sc, 1u };
                    [enc setComputePipelineState:ctx.pLin200];
                    [enc setBuffer:ly.wo offset:0 atIndex:0];
                    [enc setBuffer:bXbp offset:0 atIndex:1];
                    [enc setBuffer:bAsc offset:0 atIndex:2];
                    [enc setBuffer:bX offset:0 atIndex:3];
                    [enc setBytes:&wop length:sizeof(wop) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_D_200, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:ctx.pRmsBp];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:ly.g2 offset:0 atIndex:1];
                    [enc setBuffer:bXbp offset:0 atIndex:2];
                    [enc setBuffer:bAsc offset:0 atIndex:3];
                    [enc setBytes:&Du length:sizeof(Du) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    FusedGateUp200Params gup = { Dffu, D32, w_sc };
                    [enc setComputePipelineState:ctx.pGu200];
                    [enc setBuffer:ly.wg offset:0 atIndex:0];
                    [enc setBuffer:ly.wu offset:0 atIndex:1];
                    [enc setBuffer:bXbp offset:0 atIndex:2];
                    [enc setBuffer:bAsc offset:0 atIndex:3];
                    [enc setBuffer:bGate offset:0 atIndex:4];
                    [enc setBuffer:bUp offset:0 atIndex:5];
                    [enc setBytes:&gup length:sizeof(gup) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_gu_200, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:ctx.pSwigluBp];
                    [enc setBuffer:bGate offset:0 atIndex:0];
                    [enc setBuffer:bUp offset:0 atIndex:1];
                    [enc setBuffer:ly.gFfn offset:0 atIndex:2];
                    [enc setBuffer:bXbp offset:0 atIndex:3];
                    [enc setBuffer:bAsc offset:0 atIndex:4];
                    [enc setBytes:&Dffu length:sizeof(Dffu) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    Tern200LinearParams wdp = { Du, Dff32, w_sc, 1u };
                    [enc setComputePipelineState:ctx.pLin200];
                    [enc setBuffer:ly.wd offset:0 atIndex:0];
                    [enc setBuffer:bXbp offset:0 atIndex:1];
                    [enc setBuffer:bAsc offset:0 atIndex:2];
                    [enc setBuffer:bX offset:0 atIndex:3];
                    [enc setBytes:&wdp length:sizeof(wdp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(tgs_D_200, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            [enc setComputePipelineState:ctx.pFinalRms];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bGammaFinal offset:0 atIndex:1];
            [enc setBuffer:bX16 offset:0 atIndex:2];
            [enc setBuffer:bXf32 offset:0 atIndex:3];
            [enc setBuffer:bXbp offset:0 atIndex:4];
            [enc setBuffer:bXqh offset:0 atIndex:5];
            [enc setBuffer:bAsc offset:0 atIndex:6];
            [enc setBytes:&Du length:sizeof(Du) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            LmHeadParams lmp = { Vu, Du, Du >> 2, 0u };
            if (fp16_lm) {
                uint32_t n_sgs = (Vu + 1u) >> 1;
                [enc setComputePipelineState:ctx.pLmFp16];
                [enc setBuffer:bLmW offset:0 atIndex:0];
                [enc setBuffer:bX16 offset:0 atIndex:1];
                [enc setBuffer:bLogits offset:0 atIndex:2];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_sgs + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (use160) {
                uint32_t n_sgs = (((Vu + 4u) / 5u) + 1u) >> 1;
                [enc setComputePipelineState:ctx.pLmT160];
                [enc setBuffer:bLmW offset:0 atIndex:0];
                [enc setBuffer:bLmSc offset:0 atIndex:1];
                [enc setBuffer:bXqh offset:0 atIndex:2];
                [enc setBuffer:bAsc offset:0 atIndex:3];
                [enc setBuffer:bLogits offset:0 atIndex:4];
                [enc setBuffer:ctx.bLut5 offset:0 atIndex:5];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((n_sgs + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t n_sgs = (Vu + 1u) >> 1;
                [enc setComputePipelineState:ctx.pLmT200];
                [enc setBuffer:bLmW offset:0 atIndex:0];
                [enc setBuffer:bLmSc offset:0 atIndex:1];
                [enc setBuffer:bXbp offset:0 atIndex:2];
                [enc setBuffer:bAsc offset:0 atIndex:3];
                [enc setBuffer:bLogits offset:0 atIndex:4];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((n_sgs + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            ArgmaxParams ap = { Vu, 0u, 0u, 0u };
            uint32_t n_parts = 128u;
            [enc setComputePipelineState:ctx.pArgmax1];
            [enc setBuffer:bLogits offset:0 atIndex:0];
            [enc setBuffer:bArgVal offset:0 atIndex:1];
            [enc setBuffer:bArgIdx offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pArgmax2];
            [enc setBuffer:bArgVal offset:0 atIndex:0];
            [enc setBuffer:bArgIdx offset:0 atIndex:1];
            [enc setBuffer:bTokOut offset:0 atIndex:2];
            [enc setBuffer:bMaxLogit offset:0 atIndex:3];
            [enc setBytes:&n_parts length:sizeof(n_parts) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) return -5;
            double t1 = now_ms_monotonic();
            last_tok = *(const uint32_t *)bTokOut.contents;

            if (it >= kWarmup) {
                int idx = it - kWarmup;
                wall_ms[idx] = t1 - t0;
                double gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                gpu_ms[idx] = (ge > gs) ? ((ge - gs) * 1000.0) : (t1 - t0);
            }
        }

        qsort(wall_ms, (size_t)kRuns, sizeof(double), cmp_double_asc);
        qsort(gpu_ms, (size_t)kRuns, sizeof(double), cmp_double_asc);
        double p50_wall = wall_ms[kRuns / 2];
        double p50_gpu  = gpu_ms[kRuns / 2];

        /* Exact per-token DRAM bytes touched */
        double body_weights = (double)L * (2.0 * (double)D * (double)D + 2.0 * (double)Mkv * (double)D + 3.0 * (double)Dff * (double)D);
        double kv_active_bytes = use_q8_fwht
            ? ((double)L * 2.0 * (double)Hkv * (double)seq_len * ((double)HD * 1.0 + 4.0))
            : ((double)L * 2.0 * (double)Hkv * (double)seq_len * (double)HD * 2.0);
        double lm_weights = (double)V * (double)D;

        double body_160_bytes = body_weights * 0.20;
        double body_200_bytes = body_weights * 0.25;
        double body_fp16_bytes = body_weights * 2.00;
        double lm_active_bytes = fp16_lm ? (lm_weights * 2.00) : (use160 ? (lm_weights * 0.20) : (lm_weights * 0.25));
        double lm_200_bytes    = fp16_lm ? (lm_weights * 2.00) : (lm_weights * 0.25);
        double lm_fp16_bytes   = lm_weights * 2.00;

        double active_dram_bytes = (use160 ? body_160_bytes : body_200_bytes) + lm_active_bytes + kv_active_bytes;
        double equiv_200_bytes   = body_200_bytes + lm_200_bytes + kv_active_bytes;
        double equiv_fp16_bytes  = body_fp16_bytes + lm_fp16_bytes + kv_active_bytes;

        double tok_s_wall = 1000.0 / p50_wall;
        double tok_s_gpu  = 1000.0 / p50_gpu;
        double gb_s       = active_dram_bytes / (p50_gpu * 1e6);

        if (out_metrics != NULL) {
            if (metrics_len > 0u) out_metrics[0] = p50_wall;
            if (metrics_len > 1u) out_metrics[1] = p50_gpu;
            if (metrics_len > 2u) out_metrics[2] = tok_s_wall;
            if (metrics_len > 3u) out_metrics[3] = tok_s_gpu;
            if (metrics_len > 4u) out_metrics[4] = gb_s;
            if (metrics_len > 5u) out_metrics[5] = active_dram_bytes / (1024.0 * 1024.0);
            if (metrics_len > 6u) out_metrics[6] = equiv_200_bytes / (1024.0 * 1024.0);
            if (metrics_len > 7u) out_metrics[7] = equiv_fp16_bytes / (1024.0 * 1024.0);
            if (metrics_len > 8u) out_metrics[8] = (double)last_tok;
        }
    }
    return 0;
}
