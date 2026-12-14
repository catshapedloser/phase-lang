#import "phase_gfx_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define PHASE_GFX_MAX_SLOTS 64u
#define PHASE_GFX_GEN_MASK ((uint64_t)0x007FFFFFFFFFFFFFULL)

typedef struct {
    bool in_use;
    uint64_t gen;
    __strong id<MTLComputePipelineState> pso;
    __strong id<MTLBuffer> cached_rgb_buf;
    size_t cached_rgb_cap;
    __strong id<MTLBuffer> cached_uni_buf;
    size_t cached_uni_cap;
} phase_gfx_slot_t;

static pthread_mutex_t g_gfx_mu = PTHREAD_MUTEX_INITIALIZER;
static __strong id<MTLDevice> g_gfx_dev = nil;
static __strong id<MTLCommandQueue> g_gfx_queue = nil;
static phase_gfx_slot_t g_gfx_slots[PHASE_GFX_MAX_SLOTS];
static uint64_t g_gfx_next_gen = 1u;
static _Atomic int64_t g_gfx_live_allocs = 0;

static inline bool gfx_mul_ovf(size_t a, size_t b, size_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return false;
    }
    if (a > SIZE_MAX / b) {
        return true;
    }
    *out = a * b;
    return false;
}

static inline int64_t gfx_make_handle(size_t idx, uint64_t gen) {
    return (int64_t)((gen << 8u) | ((uint64_t)(idx + 1u) & 0xFFu));
}

static inline bool gfx_decode_handle(int64_t handle, size_t *out_idx, uint64_t *out_gen) {
    if (handle <= 0) {
        return false;
    }
    uint64_t uh = (uint64_t)handle;
    size_t slot1 = (size_t)(uh & 0xFFu);
    uint64_t gen = uh >> 8u;
    if (slot1 == 0u || slot1 > PHASE_GFX_MAX_SLOTS || gen == 0u) {
        return false;
    }
    *out_idx = slot1 - 1u;
    *out_gen = gen;
    return true;
}

static bool gfx_ensure_device_locked(void) {
    if (g_gfx_dev != nil && g_gfx_queue != nil) {
        return true;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        return false;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (q == nil) {
        return false;
    }
    g_gfx_dev = dev;
    g_gfx_queue = q;
    return true;
}

int64_t phase_gfx_metal_shader_load(
    const char *metal_src,
    size_t src_len,
    const char *kernel_name,
    size_t name_len
) {
    if (metal_src == NULL || src_len == 0u || kernel_name == NULL || name_len == 0u) {
        return -1;
    }
    if (src_len > (size_t)(16u * 1024u * 1024u) || name_len > 256u) {
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> dev = nil;
        pthread_mutex_lock(&g_gfx_mu);
        if (gfx_ensure_device_locked()) {
            dev = g_gfx_dev;
        }
        pthread_mutex_unlock(&g_gfx_mu);
        if (dev == nil) {
            return -2;
        }

        NSString *srcStr = [[NSString alloc] initWithBytes:metal_src
                                                    length:src_len
                                                  encoding:NSUTF8StringEncoding];
        NSString *fnName = [[NSString alloc] initWithBytes:kernel_name
                                                    length:name_len
                                                  encoding:NSUTF8StringEncoding];
        if (srcStr == nil || fnName == nil) {
            return -1;
        }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:srcStr options:opts error:&err];
        if (lib == nil) {
            if (err != nil) {
                fprintf(stderr, "phase_gfx_metal_shader_load: MSL compile error: %s\n",
                        [[err localizedDescription] UTF8String]);
            }
            return -3;
        }

        id<MTLFunction> fn = [lib newFunctionWithName:fnName];
        if (fn == nil) {
            fprintf(stderr, "phase_gfx_metal_shader_load: kernel `%.*s` not found\n",
                    (int)name_len, kernel_name);
            return -4;
        }

        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            if (err != nil) {
                fprintf(stderr, "phase_gfx_metal_shader_load: pipeline error: %s\n",
                        [[err localizedDescription] UTF8String]);
            }
            return -5;
        }

        pthread_mutex_lock(&g_gfx_mu);
        size_t chosen = PHASE_GFX_MAX_SLOTS;
        for (size_t i = 0u; i < PHASE_GFX_MAX_SLOTS; ++i) {
            if (!g_gfx_slots[i].in_use) {
                chosen = i;
                break;
            }
        }
        if (chosen == PHASE_GFX_MAX_SLOTS) {
            pthread_mutex_unlock(&g_gfx_mu);
            return -6;
        }
        uint64_t gen = (g_gfx_next_gen++) & PHASE_GFX_GEN_MASK;
        if (gen == 0u) {
            gen = (g_gfx_next_gen++) & PHASE_GFX_GEN_MASK;
        }
        phase_gfx_slot_t *s = &g_gfx_slots[chosen];
        s->in_use = true;
        s->gen = gen;
        s->pso = pso;
        s->cached_rgb_buf = nil;
        s->cached_rgb_cap = 0u;
        s->cached_uni_buf = nil;
        s->cached_uni_cap = 0u;
        atomic_fetch_add_explicit(&g_gfx_live_allocs, 1, memory_order_acq_rel);
        pthread_mutex_unlock(&g_gfx_mu);
        return gfx_make_handle(chosen, gen);
    }
}

int32_t phase_gfx_metal_dispatch_rgb(
    int64_t shader,
    const float *uniforms_f32,
    size_t uniforms_len,
    uint8_t *out_rgb,
    size_t out_rgb_len,
    size_t w,
    size_t h
) {
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!gfx_decode_handle(shader, &idx, &gen)) {
        return -1;
    }
    if (w == 0u || h == 0u || w > 16384u || h > 16384u || out_rgb == NULL) {
        return -2;
    }
    if (uniforms_len > 0u && uniforms_f32 == NULL) {
        return -2;
    }
    size_t pixels = 0u, rgb_bytes = 0u, uni_bytes = 0u;
    if (gfx_mul_ovf(w, h, &pixels) || gfx_mul_ovf(pixels, 3u, &rgb_bytes) ||
        rgb_bytes > out_rgb_len) {
        return -2;
    }
    size_t uni_eff = uniforms_len > 0u ? uniforms_len : 1u;
    if (gfx_mul_ovf(uni_eff, sizeof(float), &uni_bytes)) {
        return -2;
    }

    @autoreleasepool {
        pthread_mutex_lock(&g_gfx_mu);
        phase_gfx_slot_t *s = &g_gfx_slots[idx];
        if (!s->in_use || s->gen != gen || s->pso == nil || g_gfx_dev == nil || g_gfx_queue == nil) {
            pthread_mutex_unlock(&g_gfx_mu);
            return -3;
        }
        id<MTLDevice> dev = g_gfx_dev;
        id<MTLCommandQueue> queue = g_gfx_queue;
        id<MTLComputePipelineState> pso = s->pso;
        size_t max_buf = (size_t)[dev maxBufferLength];
        if (rgb_bytes > max_buf || uni_bytes > max_buf) {
            pthread_mutex_unlock(&g_gfx_mu);
            return -4;
        }

        /* UMA zero-copy path when caller slice is page-aligned; otherwise reusable StorageModeShared buffer */
        long pg_raw = sysconf(_SC_PAGESIZE);
        size_t pg = (pg_raw > 0) ? (size_t)pg_raw : 16384u;
        bool use_nocopy = ((((uintptr_t)out_rgb) & (pg - 1u)) == 0u) &&
                          ((out_rgb_len & (pg - 1u)) == 0u);
        id<MTLBuffer> rgb_buf = nil;
        if (use_nocopy) {
            rgb_buf = [dev newBufferWithBytesNoCopy:out_rgb
                                             length:out_rgb_len
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
            if (rgb_buf == nil) {
                use_nocopy = false;
            }
        }
        if (!use_nocopy) {
            if (s->cached_rgb_buf == nil || s->cached_rgb_cap < rgb_bytes) {
                id<MTLBuffer> nb = [dev newBufferWithLength:rgb_bytes
                                                    options:MTLResourceStorageModeShared];
                if (nb == nil) {
                    pthread_mutex_unlock(&g_gfx_mu);
                    return -5;
                }
                s->cached_rgb_buf = nb;
                s->cached_rgb_cap = rgb_bytes;
            }
            rgb_buf = s->cached_rgb_buf;
        }

        if (s->cached_uni_buf == nil || s->cached_uni_cap < uni_bytes) {
            id<MTLBuffer> nu = [dev newBufferWithLength:uni_bytes
                                                options:MTLResourceStorageModeShared];
            if (nu == nil) {
                pthread_mutex_unlock(&g_gfx_mu);
                return -5;
            }
            s->cached_uni_buf = nu;
            s->cached_uni_cap = uni_bytes;
        }
        id<MTLBuffer> uni_buf = s->cached_uni_buf;
        if (uniforms_len > 0u) {
            memcpy([uni_buf contents], uniforms_f32, uniforms_len * sizeof(float));
        } else {
            float z = 0.0f;
            memcpy([uni_buf contents], &z, sizeof(float));
        }

        uint32_t dims[2] = { (uint32_t)w, (uint32_t)h };
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&g_gfx_mu);
            return -6;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&g_gfx_mu);
            return -6;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:rgb_buf offset:0 atIndex:0];
        [enc setBuffer:uni_buf offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];

        NSUInteger max_tg = [pso maxTotalThreadsPerThreadgroup];
        NSUInteger tw = 16u;
        NSUInteger th = 16u;
        while (tw * th > max_tg && th > 1u) {
            th >>= 1u;
        }
        while (tw * th > max_tg && tw > 1u) {
            tw >>= 1u;
        }
        if (tw > w) tw = (NSUInteger)w;
        if (th > h) th = (NSUInteger)h;
        MTLSize grid = MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1u);
        MTLSize tgsz = MTLSizeMake(tw, th, 1u);
        [enc dispatchThreads:grid threadsPerThreadgroup:tgsz];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        int32_t rc = ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -6;
        if (rc == 0 && !use_nocopy) {
            memcpy(out_rgb, [rgb_buf contents], rgb_bytes);
        }
        pthread_mutex_unlock(&g_gfx_mu);
        return rc;
    }
}

void phase_gfx_metal_shader_free(int64_t shader) {
    size_t idx = 0u;
    uint64_t gen = 0u;
    if (!gfx_decode_handle(shader, &idx, &gen)) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_lock(&g_gfx_mu);
        phase_gfx_slot_t *s = &g_gfx_slots[idx];
        if (s->in_use && s->gen == gen) {
            s->in_use = false;
            s->gen = 0u;
            s->pso = nil;
            s->cached_rgb_buf = nil;
            s->cached_rgb_cap = 0u;
            s->cached_uni_buf = nil;
            s->cached_uni_cap = 0u;
            atomic_fetch_sub_explicit(&g_gfx_live_allocs, 1, memory_order_acq_rel);
        }
        pthread_mutex_unlock(&g_gfx_mu);
    }
}

int64_t phase_gfx_metal_live_allocs(void) {
    return atomic_load_explicit(&g_gfx_live_allocs, memory_order_acquire);
}
