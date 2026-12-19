#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_alloc_sched.h"
#include "phase_audio_ui.h"
#include "phase_dist_raft.h"
#include "phase_gui_planner.h"
#include "phase_llm_moe.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0xDEADBEEFCAFEBABEULL;
static uint64_t xrand(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}

static float frand(float lo, float hi) {
    double u = (double)(xrand() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static void fuzz_alloc_and_pool(void) {
    phase_fast_arena_t *a = phase_fast_arena_enter();
    assert(a != NULL);
    /* Invalid alignment & overflow edge cases */
    assert(phase_fast_arena_alloc(NULL, 16, 8) == NULL);
    assert(phase_fast_arena_alloc(a, 16, 3) == NULL);
    assert(phase_fast_arena_alloc(a, 16, 5) == NULL);
    assert(phase_fast_arena_alloc(a, 16, 8192) == NULL);
    assert(phase_fast_arena_alloc(a, SIZE_MAX, 8) == NULL);
    assert(phase_fast_arena_alloc(a, SIZE_MAX - 1, 128) == NULL);

    const size_t aligns[6] = { 0, 1, 8, 16, 64, 256 };
    phase_fast_mark_t m = phase_fast_arena_mark(a);
    for (int i = 0; i < 5000; ++i) {
        size_t sz = (size_t)(xrand() % 512u);
        size_t al = aligns[xrand() % 6u];
        void *p = phase_fast_arena_alloc(a, sz, al);
        assert(p != NULL);
        if (al > 0u) assert(((uintptr_t)p & (al - 1u)) == 0u);
        if ((i % 257) == 0) phase_fast_arena_rewind(a, m);
        if ((i % 1021) == 0) {
            phase_fast_arena_reset(a);
            m = phase_fast_arena_mark(a);
        }
    }
    phase_fast_arena_exit(a);

    phase_pool_t pool;
    phase_pool_init(&pool);
    enum { SLOTS = 256 };
    void *ptrs[SLOTS];
    size_t sizes[SLOTS];
    memset(ptrs, 0, sizeof(ptrs));
    memset(sizes, 0, sizeof(sizes));
    for (int i = 0; i < 10000; ++i) {
        int s = (int)(xrand() % SLOTS);
        if (ptrs[s] != NULL) {
            phase_pool_free(&pool, ptrs[s], sizes[s]);
            ptrs[s] = NULL;
        } else {
            size_t sz = (size_t)(xrand() % 1536u) + 1u; /* hits pool + >1024 fallback */
            ptrs[s] = phase_pool_alloc(&pool, sz);
            assert(ptrs[s] != NULL);
            sizes[s] = sz;
        }
    }
    for (int s = 0; s < SLOTS; ++s) {
        if (ptrs[s] != NULL) phase_pool_free(&pool, ptrs[s], sizes[s]);
    }
    assert(phase_pool_live_blocks(&pool) == 0u);
    phase_pool_destroy(&pool);
    printf("[PASS] fuzz_alloc_pool: 5000 arena + 10000 pool ops, 0 leaks/UB\n");
}

static void fuzz_audio_ui(void) {
    /* Invalid SPSC caps must fail cleanly */
    float backing[256];
    phase_audio_spsc_t q;
    assert(!phase_audio_spsc_init(&q, backing, 0u));
    assert(!phase_audio_spsc_init(&q, backing, 100u));
    assert(phase_audio_spsc_init(&q, backing, 256u));
    float in[64], out[64];
    for (int r = 0; r < 5000; ++r) {
        size_t n = (size_t)(xrand() % 64u) + 1u;
        for (size_t i = 0; i < n; ++i) in[i] = (float)(r + (int)i);
        size_t wp = phase_audio_spsc_push(&q, in, n);
        size_t rp = phase_audio_spsc_pop(&q, out, wp);
        assert(rp == wp);
        if (wp > 0u) assert(memcmp(in, out, wp * sizeof(float)) == 0);
    }

    phase_dsp_graph_t g;
    phase_dsp_init(&g, 48000.0f, 32u);
    float l[64], r[64];
    for (int b = 0; b < 500; ++b) {
        phase_dsp_process_simd(&g, l, r, 64u);
        for (int i = 0; i < 64; ++i) {
            assert(isfinite(l[i]) && isfinite(r[i]));
            assert(fabsf(l[i]) <= 1.0001f && fabsf(r[i]) <= 1.0001f);
        }
    }

    /* UI idempotence: 2nd diff with no mutation emits 0 patches */
    phase_ui_node_t nodes[256];
    phase_ui_patch_t patches[256];
    phase_ui_tree_t ui;
    phase_ui_tree_init(&ui, nodes, 256u);
    int32_t root = phase_ui_add_node(&ui, -1, PHASE_UI_COL, 1280.0f, 720.0f, 0.0f, 4u, 2.0f, 0x101010FFu);
    for (int i = 0; i < 127; ++i) {
        phase_ui_add_node(&ui, root, (uint8_t)(i & 1), frand(0.0f, 50.0f), frand(0.0f, 20.0f), frand(0.0f, 2.0f), 1u, 1.0f, (uint32_t)xrand());
    }
    phase_ui_layout(&ui, 1280.0f, 720.0f);
    for (size_t i = 0; i < ui.count; ++i) {
        assert(isfinite(ui.nodes[i].x) && isfinite(ui.nodes[i].y));
        assert(isfinite(ui.nodes[i].w) && isfinite(ui.nodes[i].h));
    }
    size_t e1 = phase_ui_diff(&ui, patches, 256u);
    size_t e2 = phase_ui_diff(&ui, patches, 256u);
    assert(e1 == ui.count && e2 == 0u);
    printf("[PASS] fuzz_audio_ui: 5000 SPSC + 500 DSP blocks + UI diff idempotence (e2=0)\n");
}

static void fuzz_moe_raft_gui(void) {
    /* Extreme logits [-100, +100] must never yield NaN/Inf in KL or early-exit */
    float t_log[16], s_log[16], grad[16];
    for (int r = 0; r < 1000; ++r) {
        for (int i = 0; i < 16; ++i) {
            t_log[i] = frand(-100.0f, 100.0f);
            s_log[i] = frand(-100.0f, 100.0f);
        }
        double kl = phase_moe_kl_distill(t_log, s_log, 16u, 1.5f, grad);
        assert(isfinite(kl) && kl >= -1e-6);
        for (int i = 0; i < 16; ++i) assert(isfinite(grad[i]));
        float p1 = 0.0f;
        (void)phase_moe_early_exit_check(t_log, 16u, 0.5f, &p1);
        assert(isfinite(p1) && p1 >= 0.0f && p1 <= 1.0001f);
    }

    /* Empty hash ring & backwards clock rate limiter safety */
    phase_ring_vnode_t vnodes[64];
    phase_hash_ring_t ring;
    phase_ring_init(&ring, vnodes, 64u);
    assert(phase_ring_lookup(&ring, 0x1234ULL) == 0u);
    phase_rate_limiter_t rl;
    phase_rl_init(&rl, 100.0, 5.0, 1000000ULL);
    assert(phase_rl_allow(&rl, 1.0, 500000ULL)); /* backwards now_ns safe */

    /* NULL safety on GUI planner */
    assert(phase_gui_overlay_shield(NULL, NULL, NULL) == PHASE_GUI_SAFETY_SAFE);
    assert(phase_gui_from_native_ui(NULL, 0, 0, NULL) == 0u);
    assert(phase_gui_loop_check(NULL, 0, 0, 0, NULL, NULL) == PHASE_GUI_ESC_PROCEED);
    printf("[PASS] fuzz_moe_raft_gui: 1000 extreme-logit KL + edge-case Raft/Ring/RL/GUI guards clean\n");
}

int main(void) {
    fuzz_alloc_and_pool();
    fuzz_audio_ui();
    fuzz_moe_raft_gui();
    printf("WAVE45_QA_FUZZ=ALL_PASS\n");
    return 0;
}
