#define _POSIX_C_SOURCE 200809L
#include "phase_gui_agent.h"
#include "phase_cloud_rpc_simd.h"
#include "phase_portable_kernel.h"
#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t rng_state = 0xdeadbeefcafebabeULL;
static uint64_t next_u64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

int main(void) {
    /* 1. Fuzz phase_cloud_rpc_simd decode (10,000 random malformed buffers) */
    int decode_ok = 0, decode_rej = 0;
    uint8_t buf[256];
    for (int i = 0; i < 10000; ++i) {
        size_t len = (size_t)(next_u64() % 256u);
        for (size_t j = 0; j < len; ++j) buf[j] = (uint8_t)(next_u64() & 0xFFu);
        PhaseRpcFrameView view;
        size_t consumed = 0;
        PhaseRpcStatus st = phase_rpc_decode_zerocopy(buf, len, &view, &consumed);
        if (st == PHASE_RPC_OK) ++decode_ok; else ++decode_rej;
    }
    assert(decode_rej == 10000 && decode_ok == 0);

    uint64_t backing[16];
    PhaseRpcRing ring;
    assert(phase_rpc_ring_init(&ring, backing, 0) == PHASE_RPC_ERR_BOUNDS);
    assert(phase_rpc_ring_init(&ring, backing, 1) == PHASE_RPC_ERR_BOUNDS);
    assert(phase_rpc_ring_init(&ring, backing, 3) == PHASE_RPC_ERR_BOUNDS);
    assert(phase_rpc_ring_init(&ring, backing, 16) == PHASE_RPC_OK);

    uint8_t out[128];
    assert(phase_rpc_encode_frame(out, sizeof(out), 1, 0, 1, buf, PHASE_RPC_MAX_PAYLOAD + 1, NULL) == PHASE_RPC_ERR_BOUNDS);
    PhaseHashRing empty_ring;
    memset(&empty_ring, 0, sizeof(empty_ring));
    assert(phase_hash_ring_route(&empty_ring, 0x1234) == 0);

    uint8_t wire[128];
    const uint8_t payload[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    size_t wlen = 0;
    assert(phase_rpc_encode_frame(wire, sizeof(wire), 7, 1, 9, payload, 16, &wlen) == PHASE_RPC_OK);
    int caught = 0;
    for (int i = 0; i < 2000; ++i) {
        uint8_t mut[128];
        memcpy(mut, wire, wlen);
        size_t pos = (size_t)(next_u64() % wlen);
        uint8_t mask = (uint8_t)(1u << (next_u64() % 8u));
        mut[pos] ^= mask;
        PhaseRpcFrameView v;
        size_t c = 0;
        if (phase_rpc_decode_zerocopy(mut, wlen, &v, &c) != PHASE_RPC_OK) ++caught;
    }
    assert(caught == 2000);
    printf("[PASS] cloud_rpc fuzz: random_rej=%d ok=%d | bitflip_caught=%d/2000\n", decode_rej, decode_ok, caught);

    /* 2. Fuzz phase_gui_agent edge cases */
    PhaseGuiTree t;
    phase_gui_tree_init(&t, 0, 0, 0.0f);
    for (int i = 0; i < PHASE_GUI_MAX_NODES + 20; ++i) {
        int rc = phase_gui_tree_add_node(&t, (uint32_t)i, 0, PHASE_GUI_ROLE_BUTTON, 1,
                                         PHASE_GUI_FLAG_VISIBLE | PHASE_GUI_FLAG_ENABLED,
                                         (PhaseGuiRect){-50, 9999, 100, 30}, "Edge", "");
        if (i < PHASE_GUI_MAX_NODES) assert(rc == 0); else assert(rc == -1);
    }
    phase_gui_tree_compute_hash(&t);
    char tiny[8];
    assert(phase_gui_serialize_compact(&t, tiny, sizeof(tiny), NULL) == -1);
    assert(phase_gui_serialize_verbose(&t, tiny, sizeof(tiny), NULL) == -1);
    PhaseGuiIntent empty_i;
    memset(&empty_i, 0, sizeof(empty_i));
    PhaseGuiDecision d;
    assert(phase_gui_plan_action(&t, NULL, &empty_i, NULL, &d) == 0);
    assert(d.action == PHASE_GUI_ACTION_NONE);
    printf("[PASS] gui_agent edge/fuzz: overflow_clamped, tiny_buf_rejected, empty_intent_safe\n");

    /* 3. Fuzz phase_portable_kernel edge cases */
    uint64_t c0 = phase_portable_smoke_checksum(0, NULL);
    uint64_t c1 = phase_portable_smoke_checksum(1, NULL);
    uint64_t c1024 = phase_portable_smoke_checksum(1024, NULL);
    uint64_t c2048 = phase_portable_smoke_checksum(2048, NULL);
    assert(c1024 == c2048);
    printf("[PASS] portable_kernel edge: c0=0x%016" PRIx64 " c1=0x%016" PRIx64 " c1024==c2048 (0x%016" PRIx64 ")\n",
           c0, c1, c1024);

    printf("ALL QA FUZZ CHECKS PASSED\n");
    return 0;
}
