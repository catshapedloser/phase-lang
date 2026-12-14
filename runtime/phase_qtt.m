#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "phase_qtt.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
static const unsigned char kPhaseQttMetalSrc[] = {
#embed "phase_qtt.metal"
    , 0
};
#pragma clang diagnostic pop

typedef struct {
    uint32_t n_queries;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} PhaseQttSample3DParams;

typedef struct {
    int64_t owner_handle;
    size_t side;
    uint64_t uploaded_version;
    int initialized;
} PhaseQttGpuSlotMeta;

static pthread_mutex_t g_qtt_gpu_mu = PTHREAD_MUTEX_INITIALIZER;
static id<MTLDevice> g_qtt_dev = nil;
static id<MTLCommandQueue> g_qtt_queue = nil;
static id<MTLComputePipelineState> g_qtt_pso_nearest = nil;
static id<MTLComputePipelineState> g_qtt_pso_trilin_hw = nil;
static id<MTLComputePipelineState> g_qtt_pso_trilin_sw = nil;
static id<MTLTexture> g_qtt_slot_tex[PHASE_QTT_MAX_HANDLES];
static PhaseQttGpuSlotMeta g_qtt_slot_meta[PHASE_QTT_MAX_HANDLES];
static int g_qtt_hw_f32_filter = 0;
static int g_qtt_gpu_init_state = 0; /* 0 = uninit, 1 = ready, -1 = unavailable */

static id<MTLBuffer> g_qtt_stage_buf = nil;
static size_t g_qtt_stage_cap = 0;
static id<MTLBuffer> g_qtt_coords_buf = nil;
static size_t g_qtt_coords_cap = 0;
static id<MTLBuffer> g_qtt_out_buf = nil;
static size_t g_qtt_out_cap = 0;

static void phase_qtt_gpu_on_cpu_free(int64_t handle, size_t slot_idx) {
    if (slot_idx >= PHASE_QTT_MAX_HANDLES) return;
    pthread_mutex_lock(&g_qtt_gpu_mu);
    if (g_qtt_slot_meta[slot_idx].owner_handle == handle) {
        @autoreleasepool {
            g_qtt_slot_tex[slot_idx] = nil;
            memset(&g_qtt_slot_meta[slot_idx], 0, sizeof(PhaseQttGpuSlotMeta));
        }
    }
    pthread_mutex_unlock(&g_qtt_gpu_mu);
}

static int phase_qtt_gpu_ensure_init_locked(void) {
    if (g_qtt_gpu_init_state == 1) return 1;
    if (g_qtt_gpu_init_state == -1) return 0;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            g_qtt_gpu_init_state = -1;
            return 0;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            g_qtt_gpu_init_state = -1;
            return 0;
        }

        NSString *src = [NSString stringWithUTF8String:(const char *)kPhaseQttMetalSrc];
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
        if (!lib) {
            g_qtt_gpu_init_state = -1;
            return 0;
        }

        id<MTLFunction> fn_near = [lib newFunctionWithName:@"phase_msl_qtt_sample_nearest"];
        id<MTLFunction> fn_hw   = [lib newFunctionWithName:@"phase_msl_qtt_sample_trilinear_hw"];
        id<MTLFunction> fn_sw   = [lib newFunctionWithName:@"phase_msl_qtt_sample_trilinear_sw"];
        if (!fn_near || !fn_hw || !fn_sw) {
            g_qtt_gpu_init_state = -1;
            return 0;
        }

        id<MTLComputePipelineState> p_near = [dev newComputePipelineStateWithFunction:fn_near error:&err];
        id<MTLComputePipelineState> p_hw   = [dev newComputePipelineStateWithFunction:fn_hw error:&err];
        id<MTLComputePipelineState> p_sw   = [dev newComputePipelineStateWithFunction:fn_sw error:&err];
        if (!p_near || !p_hw || !p_sw) {
            g_qtt_gpu_init_state = -1;
            return 0;
        }

        int hw_filter = 0;
        if ([dev respondsToSelector:@selector(supports32BitFloatFiltering)]) {
            hw_filter = [dev supports32BitFloatFiltering] ? 1 : 0;
        }

        g_qtt_dev = dev;
        g_qtt_queue = queue;
        g_qtt_pso_nearest = p_near;
        g_qtt_pso_trilin_hw = p_hw;
        g_qtt_pso_trilin_sw = p_sw;
        g_qtt_hw_f32_filter = hw_filter;
        g_qtt_gpu_init_state = 1;
        phase_qtt_cpu_set_gpu_free_hook(phase_qtt_gpu_on_cpu_free);
        return 1;
    }
}

static int phase_qtt_gpu_ensure_slot_tex3d_locked(size_t slot_idx, int64_t handle, size_t side) {
    if (slot_idx >= PHASE_QTT_MAX_HANDLES) return 0;
    PhaseQttGpuSlotMeta *meta = &g_qtt_slot_meta[slot_idx];
    if (g_qtt_slot_tex[slot_idx] != nil &&
        meta->owner_handle == handle &&
        meta->side == side) {
        return 1;
    }
    @autoreleasepool {
        /* Release any prior handle/generation's texture before creating a fresh isolated 3D texture */
        g_qtt_slot_tex[slot_idx] = nil;
        memset(meta, 0, sizeof(*meta));

        MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
        desc.textureType = MTLTextureType3D;
        desc.pixelFormat = MTLPixelFormatRGBA32Float;
        desc.width = (NSUInteger)side;
        desc.height = (NSUInteger)side;
        desc.depth = (NSUInteger)side;
        desc.mipmapLevelCount = 1;
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;

        id<MTLTexture> tex = [g_qtt_dev newTextureWithDescriptor:desc];
        if (!tex) return 0;
        g_qtt_slot_tex[slot_idx] = tex;
        meta->owner_handle = handle;
        meta->side = side;
        meta->uploaded_version = 0ULL;
        meta->initialized = 0;
        return 1;
    }
}

static int phase_qtt_gpu_ensure_buf_locked(id<MTLBuffer> __strong *buf, size_t *cap, size_t need) {
    if (need == 0) need = 256u;
    if (*buf && *cap >= need) return 1;
    size_t alloc_sz = (need + 4095u) & ~(size_t)4095u;
    if (alloc_sz < need) return 0;
    id<MTLBuffer> nb = [g_qtt_dev newBufferWithLength:(NSUInteger)alloc_sz
                                              options:MTLResourceStorageModeShared];
    if (!nb) return 0;
    *buf = nb;
    *cap = alloc_sz;
    return 1;
}

int phase_qtt_gpu_available(void) {
    pthread_mutex_lock(&g_qtt_gpu_mu);
    int ok = phase_qtt_gpu_ensure_init_locked();
    pthread_mutex_unlock(&g_qtt_gpu_mu);
    return ok;
}

void phase_qtt_gpu_shutdown(void) {
    pthread_mutex_lock(&g_qtt_gpu_mu);
    @autoreleasepool {
        for (size_t i = 0; i < PHASE_QTT_MAX_HANDLES; ++i) {
            g_qtt_slot_tex[i] = nil;
            memset(&g_qtt_slot_meta[i], 0, sizeof(PhaseQttGpuSlotMeta));
        }
        g_qtt_stage_buf = nil;  g_qtt_stage_cap = 0;
        g_qtt_coords_buf = nil; g_qtt_coords_cap = 0;
        g_qtt_out_buf = nil;    g_qtt_out_cap = 0;
        g_qtt_pso_nearest = nil;
        g_qtt_pso_trilin_hw = nil;
        g_qtt_pso_trilin_sw = nil;
        g_qtt_queue = nil;
        g_qtt_dev = nil;
        g_qtt_hw_f32_filter = 0;
        g_qtt_gpu_init_state = 0;
        /* Clear hook INSIDE g_qtt_gpu_mu so concurrent ensure_init_locked()
         * and shutdown() are strictly totally ordered (closes 9C-NEW-3). */
        phase_qtt_cpu_set_gpu_free_hook(NULL);
    }
    pthread_mutex_unlock(&g_qtt_gpu_mu);
}

int32_t phase_qtt_gpu_upload_sample(
    int64_t handle,
    const int32_t *brick_coords_xyz,
    size_t n_bricks,
    const float *coords_xyzw,
    float *out_rgba,
    size_t n_queries,
    float dyn_gain,
    int32_t filter_mode
) {
    if (filter_mode < 0 || filter_mode > 2) return -1;
    if (!isfinite(dyn_gain)) return -5;
    if (n_queries > 0 && (!coords_xyzw || !out_rgba)) return -1;
    if (n_queries > (size_t)UINT32_MAX) return -6;
    if (n_bricks > 0 && !brick_coords_xyz) return -1;

    size_t side = 0, channels = 0, slot_idx = 0;
    uint64_t meta_ver = 0ULL;
    if (phase_qtt_cpu_query_meta(handle, &side, &channels, &meta_ver, &slot_idx) != 0) {
        return -1;
    }
    if (side == 0 || (channels != 1u && channels != 4u) || slot_idx >= PHASE_QTT_MAX_HANDLES) {
        return -1;
    }
    size_t bricks_per_side = side >> 3;
    size_t total_vol_bricks = bricks_per_side * bricks_per_side * bricks_per_side;

    /* Pre-validate explicit brick indices */
    if (n_bricks > 0) {
        for (size_t b = 0; b < n_bricks; ++b) {
            int32_t bx = brick_coords_xyz[b * 3u + 0u];
            int32_t by = brick_coords_xyz[b * 3u + 1u];
            int32_t bz = brick_coords_xyz[b * 3u + 2u];
            if (bx < 0 || by < 0 || bz < 0 ||
                (size_t)bx >= bricks_per_side ||
                (size_t)by >= bricks_per_side ||
                (size_t)bz >= bricks_per_side) {
                return -3;
            }
        }
    }

    pthread_mutex_lock(&g_qtt_gpu_mu);
    if (!phase_qtt_gpu_ensure_init_locked()) {
        pthread_mutex_unlock(&g_qtt_gpu_mu);
        return -10;
    }

    /* Re-verify handle liveness INSIDE g_qtt_gpu_mu BEFORE growing staging buffers or
     * touching g_qtt_slot_tex[slot_idx] (eliminates both orphaned textures AND dead-handle
     * g_qtt_stage_buf bloat under concurrent free + upload TOCTOU — closes 9C-QTT1). */
    size_t live_side = 0, live_channels = 0, live_slot_idx = 0;
    uint64_t live_ver = 0ULL;
    if (phase_qtt_cpu_query_meta(handle, &live_side, &live_channels, &live_ver, &live_slot_idx) != 0 ||
        live_side != side || live_channels != channels || live_slot_idx != slot_idx) {
        pthread_mutex_unlock(&g_qtt_gpu_mu);
        return -1;
    }
    meta_ver = live_ver;

    const size_t bytes_per_row   = 8u * 4u * sizeof(float);
    const size_t bytes_per_img   = 64u * 4u * sizeof(float);
    const size_t bytes_per_brick = 512u * 4u * sizeof(float);
    size_t query_bytes = 0;
    if (__builtin_mul_overflow(n_queries, 4u * sizeof(float), &query_bytes)) {
        pthread_mutex_unlock(&g_qtt_gpu_mu);
        return -6;
    }

    /* Inspect existing slot metadata WITHOUT mutating or allocating g_qtt_slot_tex[slot_idx]
     * until phase_qtt_cpu_snapshot_bricks_rgba proves `handle` is still live (closes 9C-QTT1). */
    PhaseQttGpuSlotMeta *meta = &g_qtt_slot_meta[slot_idx];
    int slot_matches = (g_qtt_slot_tex[slot_idx] != nil &&
                        meta->owner_handle == handle &&
                        meta->side == side &&
                        meta->initialized) ? 1 : 0;
    uint64_t expected_ver = slot_matches ? meta->uploaded_version : 0ULL;
    int do_full_upload = (n_bricks == 0 || !slot_matches || expected_ver != meta_ver) ? 1 : 0;

    /* Atomically snapshot bricks under ONE rdlock in phase_qtt.c (immune to torn concurrent AD
     * and immune to free-before-upload TOCTOU!). */
    uint64_t snap_version = meta_ver;
    size_t upload_bricks = 0;
    for (;;) {
        upload_bricks = do_full_upload ? total_vol_bricks : n_bricks;
        size_t stage_bytes = 0;
        if (__builtin_mul_overflow(upload_bricks, bytes_per_brick, &stage_bytes)) {
            pthread_mutex_unlock(&g_qtt_gpu_mu);
            return -6;
        }
        if (!phase_qtt_gpu_ensure_buf_locked(&g_qtt_stage_buf, &g_qtt_stage_cap, stage_bytes)) {
            pthread_mutex_unlock(&g_qtt_gpu_mu);
            return -2;
        }
        float *stage_ptr = (float *)[g_qtt_stage_buf contents];
        int32_t snap_rc = phase_qtt_cpu_snapshot_bricks_rgba(
            handle,
            do_full_upload,
            expected_ver,
            brick_coords_xyz,
            n_bricks,
            dyn_gain,
            stage_ptr,
            upload_bricks * 512u * 4u,
            &snap_version
        );
        if (snap_rc == 1 && !do_full_upload) {
            /* Concurrent AD mutated cores since last upload -> upgrade to full refresh */
            do_full_upload = 1;
            continue;
        }
        if (snap_rc != 0) {
            pthread_mutex_unlock(&g_qtt_gpu_mu);
            return snap_rc;
        }
        break;
    }

    if (!phase_qtt_gpu_ensure_slot_tex3d_locked(slot_idx, handle, side)) {
        pthread_mutex_unlock(&g_qtt_gpu_mu);
        return -11;
    }
    id<MTLTexture> tex3d = g_qtt_slot_tex[slot_idx];
    if (!phase_qtt_gpu_ensure_buf_locked(&g_qtt_coords_buf, &g_qtt_coords_cap, query_bytes) ||
        !phase_qtt_gpu_ensure_buf_locked(&g_qtt_out_buf, &g_qtt_out_cap, query_bytes)) {
        pthread_mutex_unlock(&g_qtt_gpu_mu);
        return -2;
    }

    if (n_queries > 0) {
        memcpy([g_qtt_coords_buf contents], coords_xyzw, query_bytes);
    }

    int32_t status = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_qtt_queue commandBuffer];
        if (!cmd) {
            pthread_mutex_unlock(&g_qtt_gpu_mu);
            return -12;
        }

        /* 1. Zero-copy UMA Blit into this handle's dedicated MTLTextureType3D */
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) {
            pthread_mutex_unlock(&g_qtt_gpu_mu);
            return -12;
        }
        MTLSize bsize = MTLSizeMake(8, 8, 8);
        if (do_full_upload) {
            size_t b_idx = 0;
            for (size_t bx = 0; bx < bricks_per_side; ++bx) {
                for (size_t by = 0; by < bricks_per_side; ++by) {
                    for (size_t bz = 0; bz < bricks_per_side; ++bz) {
                        MTLOrigin orig = MTLOriginMake((NSUInteger)(bx * 8u), (NSUInteger)(by * 8u), (NSUInteger)(bz * 8u));
                        [blit copyFromBuffer:g_qtt_stage_buf
                                sourceOffset:(NSUInteger)(b_idx * bytes_per_brick)
                           sourceBytesPerRow:(NSUInteger)bytes_per_row
                         sourceBytesPerImage:(NSUInteger)bytes_per_img
                                  sourceSize:bsize
                                   toTexture:tex3d
                            destinationSlice:0
                            destinationLevel:0
                           destinationOrigin:orig];
                        b_idx++;
                    }
                }
            }
        } else {
            for (size_t b = 0; b < n_bricks; ++b) {
                MTLOrigin orig = MTLOriginMake(
                    (NSUInteger)((size_t)brick_coords_xyz[b * 3u + 0u] * 8u),
                    (NSUInteger)((size_t)brick_coords_xyz[b * 3u + 1u] * 8u),
                    (NSUInteger)((size_t)brick_coords_xyz[b * 3u + 2u] * 8u)
                );
                [blit copyFromBuffer:g_qtt_stage_buf
                        sourceOffset:(NSUInteger)(b * bytes_per_brick)
                   sourceBytesPerRow:(NSUInteger)bytes_per_row
                 sourceBytesPerImage:(NSUInteger)bytes_per_img
                          sourceSize:bsize
                           toTexture:tex3d
                    destinationSlice:0
                    destinationLevel:0
                   destinationOrigin:orig];
            }
        }
        [blit endEncoding];

        /* 2. Compute 3D texture sampling (Metal auto-synchronizes Blit -> Compute) */
        if (n_queries > 0) {
            id<MTLComputePipelineState> pso = nil;
            if (filter_mode == 0) {
                pso = g_qtt_pso_nearest;
            } else if (filter_mode == 2) {
                pso = g_qtt_pso_trilin_sw;
            } else if (g_qtt_hw_f32_filter) {
                pso = g_qtt_pso_trilin_hw;
            } else {
                pso = g_qtt_pso_trilin_sw;
            }

            PhaseQttSample3DParams params = {
                (uint32_t)n_queries,
                (uint32_t)side,
                (uint32_t)side,
                (uint32_t)side
            };

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) {
                pthread_mutex_unlock(&g_qtt_gpu_mu);
                return -12;
            }
            [enc setComputePipelineState:pso];
            [enc setTexture:tex3d atIndex:0];
            [enc setBuffer:g_qtt_coords_buf offset:0 atIndex:0];
            [enc setBuffer:g_qtt_out_buf offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];

            NSUInteger tg_w = pso.threadExecutionWidth;
            if (tg_w == 0) tg_w = 32;
            if (tg_w > 256) tg_w = 256;
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_queries, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
            [enc endEncoding];
        }

        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            status = -13;
        }
    }

    if (status == 0) {
        meta->initialized = 1;
        meta->uploaded_version = snap_version;
        if (n_queries > 0) {
            memcpy(out_rgba, [g_qtt_out_buf contents], query_bytes);
        }
    }
    pthread_mutex_unlock(&g_qtt_gpu_mu);
    return status;
}
