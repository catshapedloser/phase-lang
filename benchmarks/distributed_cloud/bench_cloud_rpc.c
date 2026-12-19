#define _POSIX_C_SOURCE 200809L
#include "../../runtime/phase_cloud_rpc_simd.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(void) {
    const uint32_t N = 500000u;
    const uint32_t PAYLOAD_LEN = 32u;
    uint8_t wire[64];
    uint8_t payload[32];
    PhaseHashRing hring;
    phase_hash_ring_build(&hring, 64u, 8u);

    uint64_t ring_buf[1024];
    PhaseRpcRing ring;
    phase_rpc_ring_init(&ring, ring_buf, 1024u);

    uint64_t batch[64];
    uint64_t fold = 0;

    uint64_t t0 = now_ns();
    uint32_t bcount = 0;
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t b = 0; b < PAYLOAD_LEN; ++b) {
            payload[b] = (uint8_t)((i + b * 17u) & 0xFFu);
        }
        size_t written = 0;
        if (phase_rpc_encode_frame(wire, sizeof(wire), (uint16_t)(i & 0xFFFFu), 1u, i,
                                   payload, PAYLOAD_LEN, &written) != PHASE_RPC_OK) {
            return 2;
        }
        PhaseRpcFrameView view;
        size_t consumed = 0;
        if (phase_rpc_decode_zerocopy(wire, written, &view, &consumed) != PHASE_RPC_OK) {
            return 3;
        }
        uint32_t shard = phase_hash_ring_route(&hring, view.header.payload_hash64);
        uint64_t msg = view.header.payload_hash64 ^ (uint64_t)shard;
        phase_rpc_ring_push(&ring, msg);
        uint64_t out = 0;
        phase_rpc_ring_pop(&ring, &out);
        batch[bcount++] = out;
        if (bcount == 64u) {
            fold ^= phase_rpc_batch_hash_fold(batch, 64u);
            bcount = 0;
        }
    }
    if (bcount > 0) fold ^= phase_rpc_batch_hash_fold(batch, bcount);
    uint64_t elapsed_ns = now_ns() - t0;

    printf("lang=Phase-C11-%s-LTO ms=%.3f checksum=0x%016" PRIx64 " frames=%u\n",
           phase_cloud_isa_name(), (double)elapsed_ns / 1e6, fold, N);
    return 0;
}
