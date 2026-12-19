#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_audio_ui.h"

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t pct_u64(uint64_t *sorted, size_t n, double p) {
    if (n == 0u) return 0u;
    return sorted[(size_t)(p * (double)(n - 1u))];
}

static uint64_t fnv1a_f32(const float *arr, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < n; ++i) {
        uint32_t u = 0u;
        memcpy(&u, &arr[i], 4u);
        h ^= (uint64_t)u;
        h *= 1099511628211ULL;
    }
    return h;
}

static void test_spsc(void) {
    float backing[1024];
    phase_audio_spsc_t q;
    assert(phase_audio_spsc_init(&q, backing, 1024u));
    float in[300], out[300];
    for (int i = 0; i < 300; ++i) in[i] = (float)i * 0.25f;
    for (int iter = 0; iter < 50; ++iter) {
        assert(phase_audio_spsc_push(&q, in, 300u) == 300u);
        assert(phase_audio_spsc_available(&q) == 300u);
        assert(phase_audio_spsc_pop(&q, out, 300u) == 300u);
        assert(memcmp(in, out, sizeof(in)) == 0);
    }
    printf("[PASS] audio_spsc: 50 wraparound rounds exact (zero lock)\n");
}

static void test_dsp_parity_and_bench(void) {
    enum { FRAMES = 64, VOICES = 32, BLOCKS = 2000 };
    phase_dsp_graph_t g_sc, g_va;
    phase_dsp_init(&g_sc, 48000.0f, VOICES);
    phase_dsp_init(&g_va, 48000.0f, VOICES);

    float l_sc[FRAMES], r_sc[FRAMES], l_va[FRAMES], r_va[FRAMES];
    phase_dsp_process_scalar(&g_sc, l_sc, r_sc, FRAMES);
    phase_dsp_process_simd(&g_va, l_va, r_va, FRAMES);

    float max_diff = 0.0f;
    for (size_t i = 0u; i < FRAMES; ++i) {
        float dl = fabsf(l_sc[i] - l_va[i]);
        float dr = fabsf(r_sc[i] - r_va[i]);
        if (dl > max_diff) max_diff = dl;
        if (dr > max_diff) max_diff = dr;
        assert(isfinite(l_va[i]) && isfinite(r_va[i]));
    }
    assert(max_diff < 1e-5f);
    printf("[PASS] dsp_parity: %d voices x 4 biquads, max_diff=%.2e, peak=%.4f\n",
           VOICES, max_diff, g_va.last_peak);

    if (getenv("PHASE_SKIP_BENCH") != NULL) return;

    /* Warmup */
    for (int b = 0; b < 50; ++b) {
        phase_dsp_process_scalar(&g_sc, l_sc, r_sc, FRAMES);
        phase_dsp_process_simd(&g_va, l_va, r_va, FRAMES);
    }

    uint64_t lat_sc[BLOCKS], lat_va[BLOCKS];
    phase_dsp_init(&g_sc, 48000.0f, VOICES);
    uint64_t t0 = now_ns();
    for (int b = 0; b < BLOCKS; ++b) {
        uint64_t b0 = now_ns();
        phase_dsp_process_scalar(&g_sc, l_sc, r_sc, FRAMES);
        lat_sc[b] = now_ns() - b0;
    }
    uint64_t dt_sc = now_ns() - t0;

    phase_dsp_init(&g_va, 48000.0f, VOICES);
    t0 = now_ns();
    for (int b = 0; b < BLOCKS; ++b) {
        uint64_t b0 = now_ns();
        phase_dsp_process_simd(&g_va, l_va, r_va, FRAMES);
        lat_va[b] = now_ns() - b0;
    }
    uint64_t dt_va = now_ns() - t0;

    qsort(lat_sc, BLOCKS, sizeof(uint64_t), cmp_u64);
    qsort(lat_va, BLOCKS, sizeof(uint64_t), cmp_u64);
    double budget_us = (double)FRAMES / 48000.0 * 1e6; /* 1333.33 us */
    printf("Audio DSP 48kHz / 64-sample buffer (%.2f us deadline, %d voices, 4 biquads, %d blocks):\n",
           budget_us, VOICES, BLOCKS);
    printf("  scalar: total=%.2f ms  p50=%.2f us  p99=%.2f us  p99.9=%.2f us  csum=0x%016" PRIx64 "\n",
           (double)dt_sc / 1e6,
           (double)pct_u64(lat_sc, BLOCKS, 0.50) / 1e3,
           (double)pct_u64(lat_sc, BLOCKS, 0.99) / 1e3,
           (double)pct_u64(lat_sc, BLOCKS, 0.999) / 1e3,
           fnv1a_f32(l_sc, FRAMES));
    printf("  NEON  : total=%.2f ms  p50=%.2f us  p99=%.2f us  p99.9=%.2f us  [%.2fx speedup, %.2f%% of deadline]\n",
           (double)dt_va / 1e6,
           (double)pct_u64(lat_va, BLOCKS, 0.50) / 1e3,
           (double)pct_u64(lat_va, BLOCKS, 0.99) / 1e3,
           (double)pct_u64(lat_va, BLOCKS, 0.999) / 1e3,
           (double)dt_sc / (double)dt_va,
           ((double)pct_u64(lat_va, BLOCKS, 0.99) / 1e3) / budget_us * 100.0);
}

static void test_ui_120hz(void) {
    enum { NNODES = 10000, FRAMES = 240 };
    phase_ui_node_t *nodes = (phase_ui_node_t *)malloc(NNODES * sizeof(phase_ui_node_t));
    phase_ui_patch_t *patches = (phase_ui_patch_t *)malloc(NNODES * sizeof(phase_ui_patch_t));
    assert(nodes != NULL && patches != NULL);

    phase_ui_tree_t t;
    phase_ui_tree_init(&t, nodes, NNODES);
    int32_t root = phase_ui_add_node(&t, -1, PHASE_UI_COL, 1920.0f, 1080.0f, 0.0f, 8u, 4.0f, 0x101014FFu);
    int32_t rows[100];
    for (int r = 0; r < 100; ++r) {
        rows[r] = phase_ui_add_node(&t, root, PHASE_UI_ROW, 0.0f, 10.0f, 1.0f, 2u, 2.0f, 0x181820FFu);
    }
    int r_idx = 0;
    while (t.count < NNODES) {
        phase_ui_add_node(&t, rows[r_idx % 100], PHASE_UI_ROW, 0.0f, 0.0f, 1.0f, 0u, 0.0f, 0x222230FFu);
        r_idx++;
    }

    phase_ui_layout(&t, 1920.0f, 1080.0f);
    size_t first_emit = phase_ui_diff(&t, patches, NNODES);
    assert(first_emit == NNODES);

    /* Mutate 10 nodes and verify minimal diff emits exactly 10 patches */
    for (int i = 0; i < 10; ++i) {
        t.nodes[150 + i].color_rgba = 0xFF8800FFu;
    }
    size_t delta_emit = phase_ui_diff(&t, patches, NNODES);
    assert(delta_emit == 10u);
    printf("[PASS] ui_120hz: %d nodes, initial=%zu patches, incremental=%zu patches\n",
           NNODES, first_emit, delta_emit);

    if (getenv("PHASE_SKIP_BENCH") == NULL) {
        uint64_t lat[FRAMES];
        uint64_t t0 = now_ns();
        for (int f = 0; f < FRAMES; ++f) {
            t.nodes[150 + (f % 100)].color_rgba ^= 0x00112200u;
            uint64_t f0 = now_ns();
            phase_ui_layout(&t, 1920.0f, 1080.0f);
            size_t emitted = phase_ui_diff(&t, patches, NNODES);
            assert(emitted == 1u);
            lat[f] = now_ns() - f0;
        }
        uint64_t dt = now_ns() - t0;
        qsort(lat, FRAMES, sizeof(uint64_t), cmp_u64);
        double budget_us = 1000000.0 / 120.0; /* 8333.33 us */
        printf("Native UI 120Hz layout+diff (10,000 nodes, %.2f us deadline, %d frames):\n",
               budget_us, FRAMES);
        printf("  total=%.2f ms  p50=%.2f us  p99=%.2f us  p99.9=%.2f us  [%.2f%% of 120Hz budget]\n",
               (double)dt / 1e6,
               (double)pct_u64(lat, FRAMES, 0.50) / 1e3,
               (double)pct_u64(lat, FRAMES, 0.99) / 1e3,
               (double)pct_u64(lat, FRAMES, 0.999) / 1e3,
               ((double)pct_u64(lat, FRAMES, 0.99) / 1e3) / budget_us * 100.0);
    }

    free(nodes);
    free(patches);
}

int main(void) {
    test_spsc();
    test_dsp_parity_and_bench();
    test_ui_120hz();
    return 0;
}
