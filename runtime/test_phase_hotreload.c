#include "phase_hotreload.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t count;
    float *px;
    float *vx;
    uint32_t *mode;
} TestSoaWorld;

static const PhaseAbiFieldDesc kHostFields[] = {
    { "TestSoaWorld.count", (uint32_t)offsetof(TestSoaWorld, count), 8u, 8u, 0x0401u },
    { "TestSoaWorld.px",    (uint32_t)offsetof(TestSoaWorld, px),    4u, 128u, 0x1101u },
    { "TestSoaWorld.vx",    (uint32_t)offsetof(TestSoaWorld, vx),    4u, 128u, 0x1101u },
    { "TestSoaWorld.mode",  (uint32_t)offsetof(TestSoaWorld, mode),  4u, 128u, 0x1201u },
};

static uint64_t host_sig_hash(void) {
    static const char sig[] = "fn(ref_mut(soa:TestSoaWorld),f32,u64)->void";
    return phase_hotreload_fnv1a64(sig, sizeof(sig) - 1u);
}

typedef struct {
    int64_t handle;
    uint64_t sig;
    _Atomic int *stop;
    int tid;
    int steps_done;
} ReaderArgs;

static void *reader_thread(void *arg) {
    ReaderArgs *r = (ReaderArgs *)arg;
    float px_buf[16];
    float vx_buf[16];
    uint32_t mode_buf[16];
    for (int i = 0; i < 16; ++i) {
        px_buf[i] = (float)i;
        vx_buf[i] = 1.0f;
        mode_buf[i] = 0u;
    }
    TestSoaWorld local = { 16u, px_buf, vx_buf, mode_buf };
    int n = 0;
    while (!atomic_load_explicit(r->stop, memory_order_acquire)) {
        int32_t rc = phase_hotreload_step(r->handle, &local, r->sig, 0.016f, (uint64_t)n);
        assert(rc == PHASE_HR_OK);
        assert(mode_buf[0] == 1u || mode_buf[0] == 2u);
        n++;
    }
    r->steps_done = n;
    return NULL;
}

int main(int argc, char **argv) {
    assert(argc == 9);
    const char *p_v1      = argv[1];
    const char *p_v2      = argv[2];
    const char *p_forged  = argv[3];
    const char *p_badoff  = argv[4];
    const char *p_badaln  = argv[5];
    const char *p_badsig  = argv[6];
    const char *p_nosym   = argv[7];
    const char *p_corrupt = argv[8];

    assert(phase_hotreload_live_allocs() == 0);
    assert(phase_hotreload_live_bytes() == 0);

    /* 1. Verify FIPS 180-4 SHA-256 ("abc") and Castagnoli CRC-32C ("123456789") */
    uint8_t dig[32];
    phase_hotreload_sha256((const uint8_t *)"abc", 3, dig);
    static const uint8_t exp_abc[32] = {
        0xba,0x78,0x16,0xbf, 0x8f,0x01,0xcf,0xea, 0x41,0x41,0x40,0xde, 0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3, 0x96,0x17,0x7a,0x9c, 0xb4,0x10,0xff,0x61, 0xf2,0x00,0x15,0xad,
    };
    assert(memcmp(dig, exp_abc, 32) == 0);
    uint32_t crc = ~phase_hotreload_crc32c(0xFFFFFFFFu, (const uint8_t *)"123456789", 9);
    assert(crc == 0xE3069283u);

    uint64_t sig = host_sig_hash();
    uint32_t fc = (uint32_t)(sizeof(kHostFields) / sizeof(kHostFields[0]));

    /* 1b. Transient invalid TMPDIR before first open() must fail cleanly AND recover! */
    {
        const char *orig_tmp = getenv("TMPDIR");
        char saved_tmp[512];
        if (orig_tmp && orig_tmp[0] != '\0') {
            snprintf(saved_tmp, sizeof(saved_tmp), "%s", orig_tmp);
        } else {
            snprintf(saved_tmp, sizeof(saved_tmp), "/tmp");
        }
        assert(setenv("TMPDIR", "/nonexistent_phase_hr_dir_xyz_999", 1) == 0);
        int64_t bad_h = phase_hotreload_open(
            p_v1, strlen(p_v1),
            kHostFields, fc,
            (uint32_t)sizeof(TestSoaWorld),
            (uint32_t)_Alignof(TestSoaWorld),
            PHASE_HOTRELOAD_REGION_ALIGN,
            sig
        );
        assert(bad_h == PHASE_HR_ERR_DLOPEN);
        assert(setenv("TMPDIR", saved_tmp, 1) == 0);
    }

    /* 2. Open valid V1 dylib (must succeed after transient bad TMPDIR!) */
    int64_t h = phase_hotreload_open(
        p_v1, strlen(p_v1),
        kHostFields, fc,
        (uint32_t)sizeof(TestSoaWorld),
        (uint32_t)_Alignof(TestSoaWorld),
        PHASE_HOTRELOAD_REGION_ALIGN,
        sig
    );
    assert(h >= 1);
    assert(phase_hotreload_epoch(h) == 1ULL);
    assert(phase_hotreload_plugin_version(h) == 1u);

    /* Allocate 128B-aligned live SoA arena */
    void *arena = NULL;
    assert(posix_memalign(&arena, 128u, 4096u) == 0 && arena != NULL);
    memset(arena, 0, 4096u);
    float *px = (float *)arena;
    float *vx = (float *)((uint8_t *)arena + 512u);
    uint32_t *mode = (uint32_t *)((uint8_t *)arena + 1024u);
    for (size_t i = 0; i < 64; ++i) {
        px[i] = 10.0f + (float)i;
        vx[i] = 2.0f;
        mode[i] = 0u;
    }
    TestSoaWorld world = { 64u, px, vx, mode };

    /* Step V1: px[i] += vx[i] * dt, mode[i] = 1 */
    assert(phase_hotreload_step(h, &world, sig, 0.5f, 1ULL) == PHASE_HR_OK);
    assert(fabsf(px[0] - 11.0f) < 1e-6f);
    assert(mode[0] == 1u);

    /* Wrong type sig hash on step MUST fail */
    assert(phase_hotreload_step(h, &world, sig ^ 1ULL, 0.5f, 2ULL) == PHASE_HR_ERR_TYPE_MISMATCH);

    /* 3. Adversarial rejection suite (MUST reject BEFORE calling aborting step_fn & keep V1 active!) */
    assert(phase_hotreload_swap(h, p_forged,  strlen(p_forged))  == PHASE_HR_ERR_FORGED_HASH);
    assert(phase_hotreload_swap(h, p_badoff,  strlen(p_badoff))  < 0);
    assert(phase_hotreload_swap(h, p_badaln,  strlen(p_badaln))  == PHASE_HR_ERR_ALIGN_DRIFT);
    assert(phase_hotreload_swap(h, p_badsig,  strlen(p_badsig))  == PHASE_HR_ERR_SIG_MISMATCH);
    assert(phase_hotreload_swap(h, p_nosym,   strlen(p_nosym))   == PHASE_HR_ERR_NO_SYMBOL);
    assert(phase_hotreload_swap(h, p_corrupt, strlen(p_corrupt)) == PHASE_HR_ERR_DLOPEN);
    /* Active V1 still untouched! */
    assert(phase_hotreload_epoch(h) == 1ULL);
    assert(phase_hotreload_plugin_version(h) == 1u);

    /* 4. Live V1 -> V2 hot-swap (< 1 ms) preserving 100% of live SoA state in 128B arena! */
    assert(phase_hotreload_swap(h, p_v2, strlen(p_v2)) == PHASE_HR_OK);
    double swap_us = phase_hotreload_last_swap_us(h);
    printf("Hot-reload V1 -> V2 swap: %.1f us (%.3f ms)\n", swap_us, swap_us / 1000.0);
    assert(phase_hotreload_epoch(h) == 2ULL);
    assert(phase_hotreload_plugin_version(h) == 2u);
    /* px[0] MUST still be 11.0f before V2 step! */
    assert(fabsf(px[0] - 11.0f) < 1e-6f);
    /* Step V2: px[i] += 10.0f * vx[i] * dt, mode[i] = 2 */
    assert(phase_hotreload_step(h, &world, sig, 0.5f, 2ULL) == PHASE_HR_OK);
    assert(fabsf(px[0] - 21.0f) < 1e-6f);
    assert(mode[0] == 2u);

    /* Same-path reload test */
    assert(phase_hotreload_swap(h, p_v2, strlen(p_v2)) == PHASE_HR_OK);
    assert(phase_hotreload_epoch(h) == 3ULL);
    assert(phase_hotreload_step(h, &world, sig, 0.5f, 3ULL) == PHASE_HR_OK);
    assert(fabsf(px[0] - 31.0f) < 1e-6f);

    /* 5. Concurrent rwlock stress test (3 reader threads stepping + writer swapping V1 <-> V2 + adversarial!) */
    _Atomic int stop = 0;
    pthread_t th[3];
    ReaderArgs rargs[3];
    for (int t = 0; t < 3; ++t) {
        rargs[t].handle = h;
        rargs[t].sig = sig;
        rargs[t].stop = &stop;
        rargs[t].tid = t;
        rargs[t].steps_done = 0;
        assert(pthread_create(&th[t], NULL, reader_thread, &rargs[t]) == 0);
    }
    double max_swap_us = 0.0;
    for (int k = 0; k < 12; ++k) {
        const char *p = (k & 1) ? p_v2 : p_v1;
        assert(phase_hotreload_swap(h, p, strlen(p)) == PHASE_HR_OK);
        double u = phase_hotreload_last_swap_us(h);
        if (u > max_swap_us) max_swap_us = u;
        /* Interleave rejected forged swap during live traffic */
        assert(phase_hotreload_swap(h, p_forged, strlen(p_forged)) == PHASE_HR_ERR_FORGED_HASH);
    }
    atomic_store_explicit(&stop, 1, memory_order_release);
    int total_steps = 0;
    for (int t = 0; t < 3; ++t) {
        assert(pthread_join(th[t], NULL) == 0);
        total_steps += rargs[t].steps_done;
    }
    printf("Concurrent rwlock stress: 12 live swaps + 12 forged rejections + %d concurrent steps (max_swap=%.1f us)\n",
           total_steps, max_swap_us);

    /* 6. Close, generational ABA guard, input hardening & deterministic zero leaks */
    assert(phase_hotreload_close(h) == PHASE_HR_OK);
    assert(phase_hotreload_close(h) == PHASE_HR_ERR_BAD_HANDLE);
    /* Embedded NUL in path and non-power-of-two alignments MUST be rejected */
    assert(phase_hotreload_open("a.dylib\0x", 9u, kHostFields, fc,
                                (uint32_t)sizeof(TestSoaWorld), (uint32_t)_Alignof(TestSoaWorld),
                                PHASE_HOTRELOAD_REGION_ALIGN, sig) == PHASE_HR_ERR_INVALID_ARG);
    assert(phase_hotreload_open(p_v1, strlen(p_v1), kHostFields, fc,
                                (uint32_t)sizeof(TestSoaWorld), 3u,
                                PHASE_HOTRELOAD_REGION_ALIGN, sig) == PHASE_HR_ERR_INVALID_ARG);
    /* Re-opening reuses slot 0 with a NEW generation: stale handle `h` MUST be rejected! */
    int64_t h2 = phase_hotreload_open(
        p_v1, strlen(p_v1),
        kHostFields, fc,
        (uint32_t)sizeof(TestSoaWorld),
        (uint32_t)_Alignof(TestSoaWorld),
        PHASE_HOTRELOAD_REGION_ALIGN,
        sig
    );
    assert(h2 >= 1 && h2 != h);
    assert(phase_hotreload_swap(h, p_v2, strlen(p_v2)) == PHASE_HR_ERR_BAD_HANDLE);
    assert(phase_hotreload_step(h, &world, sig, 0.5f, 99ULL) == PHASE_HR_ERR_BAD_HANDLE);
    assert(phase_hotreload_close(h) == PHASE_HR_ERR_BAD_HANDLE);
    assert(phase_hotreload_close(h2) == PHASE_HR_OK);
    free(arena);

    printf("Hot-reload leak check: live_allocs=%lld live_bytes=%lld\n",
           (long long)phase_hotreload_live_allocs(), (long long)phase_hotreload_live_bytes());
    assert(phase_hotreload_live_allocs() == 0);
    assert(phase_hotreload_live_bytes() == 0);
    printf("ALL phase_hotreload TESTS PASSED!\n");
    return 0;
}
