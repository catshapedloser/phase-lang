#define _POSIX_C_SOURCE 200809L
#include "phase_cloud_rpc_simd.h"

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    printf("=== Phase Distributed Cloud Runtime Unit Tests (%s) ===\n", phase_cloud_isa_name());

    /* 1. Zero-copy encode & decode + tamper detection */
    uint8_t wire[128];
    const char *msg = "rpc:shard=17;op=put;k=alpha";
    size_t written = 0;
    assert(phase_rpc_encode_frame(wire, sizeof(wire), 42, 0x05, 1001,
                                  (const uint8_t *)msg, (uint32_t)strlen(msg), &written) == PHASE_RPC_OK);
    assert(written == PHASE_RPC_HEADER_SIZE + strlen(msg));

    PhaseRpcFrameView view;
    size_t consumed = 0;
    assert(phase_rpc_decode_zerocopy(wire, written, &view, &consumed) == PHASE_RPC_OK);
    assert(consumed == written);
    assert(view.header.opcode == 42 && view.header.stream_id == 1001);
    assert(view.payload == wire + PHASE_RPC_HEADER_SIZE); /* true zero-copy pointer */
    assert(memcmp(view.payload, msg, strlen(msg)) == 0);

    /* Tamper payload byte -> must fail checksum */
    wire[PHASE_RPC_HEADER_SIZE + 2] ^= 0xFF;
    assert(phase_rpc_decode_zerocopy(wire, written, &view, &consumed) == PHASE_RPC_ERR_CHECKSUM);
    wire[PHASE_RPC_HEADER_SIZE + 2] ^= 0xFF;

    /* Truncated buffer -> must fail bounds */
    assert(phase_rpc_decode_zerocopy(wire, written - 1, &view, &consumed) == PHASE_RPC_ERR_BOUNDS);
    /* Bad magic -> must fail magic */
    wire[0] ^= 0x01;
    assert(phase_rpc_decode_zerocopy(wire, written, &view, &consumed) == PHASE_RPC_ERR_MAGIC);
    printf("  [OK] PHRPC v1 zero-copy codec + tamper/bounds rejection\n");

    /* 2. NEON batch hash fold parity vs scalar */
    uint64_t hashes[17];
    uint64_t scalar_fold = 0;
    for (size_t i = 0; i < 17; ++i) {
        hashes[i] = 0x9e3779b97f4a7c15ULL * (i + 1);
        scalar_fold ^= hashes[i];
    }
    assert(phase_rpc_batch_hash_fold(hashes, 17) == scalar_fold);
    printf("  [OK] Batch hash fold SIMD parity (0x%016" PRIx64 ")\n", scalar_fold);

    /* 3. Lock-free SPSC ring channel */
    uint64_t backing[8];
    PhaseRpcRing ring;
    assert(phase_rpc_ring_init(&ring, backing, 8) == PHASE_RPC_OK);
    for (uint64_t i = 1; i <= 8; ++i) {
        assert(phase_rpc_ring_push(&ring, i * 10) == PHASE_RPC_OK);
    }
    assert(phase_rpc_ring_push(&ring, 999) == PHASE_RPC_ERR_FULL);
    for (uint64_t i = 1; i <= 8; ++i) {
        uint64_t out = 0;
        assert(phase_rpc_ring_pop(&ring, &out) == PHASE_RPC_OK);
        assert(out == i * 10);
    }
    uint64_t dummy = 0;
    assert(phase_rpc_ring_pop(&ring, &dummy) == PHASE_RPC_ERR_EMPTY);
    printf("  [OK] Lock-free SPSC structured-concurrency ring channel\n");

    /* 4. Raft quorum commit & stale-term split-brain fencing */
    PhaseRaftState raft;
    phase_raft_init(&raft, 0, 5); /* majority = 3 */
    uint64_t idx1 = 0, idx2 = 0;
    assert(phase_raft_append(&raft, 2, 0xAAA1, &idx1) == PHASE_RPC_OK && idx1 == 1);
    assert(phase_raft_append(&raft, 1, 0xBAD0, &idx2) == PHASE_RPC_ERR_STALE_TERM);
    assert(phase_raft_record_ack(&raft, 1, 2, 1) == 0); /* 2/5 acked: not yet quorum */
    assert(phase_raft_record_ack(&raft, 2, 2, 1) == 1); /* 3/5 acked: quorum reached! */
    printf("  [OK] Raft quorum commit (3/5) + stale-term fencing\n");

    /* 5. Consistent hash ring routing determinism */
    PhaseHashRing hring;
    phase_hash_ring_build(&hring, 64, 8);
    assert(hring.count == 512);
    uint32_t s_a = phase_hash_ring_route(&hring, 0x123456789abcdef0ULL);
    uint32_t s_b = phase_hash_ring_route(&hring, 0x123456789abcdef0ULL);
    assert(s_a == s_b && s_a < 64);
    printf("  [OK] Consistent hash ring (64 shards x 8 vnodes = %u entries)\n", hring.count);

    printf("ALL DISTRIBUTED CLOUD UNIT TESTS PASSED\n");
    return 0;
}
