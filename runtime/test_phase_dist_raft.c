#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_dist_raft.h"

#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void test_raft_cluster(void) {
    enum { N = 5, CMDS = 100 };
    phase_raft_node_t nodes[N];
    for (uint32_t i = 0u; i < N; ++i) phase_raft_init(&nodes[i], i, N);

    /* Election: node 0 becomes leader in term 1 */
    phase_raft_vote_req_t vreq;
    phase_raft_start_election(&nodes[0], &vreq);
    for (uint32_t i = 1u; i < N; ++i) {
        phase_raft_vote_resp_t vresp;
        phase_raft_handle_vote_req(&nodes[i], &vreq, &vresp);
        phase_raft_handle_vote_resp(&nodes[0], &vresp);
    }
    assert(nodes[0].role == PHASE_RAFT_LEADER);

    /* Stale term AppendEntries must be rejected */
    phase_raft_append_req_t stale = { 0u, 2u, 0u, 0u, NULL, 0u, 0u };
    phase_raft_append_resp_t sresp;
    phase_raft_handle_append_req(&nodes[1], &stale, &sresp);
    assert(!sresp.success);

    /* Replicate CMDS entries while node 4 is partitioned */
    for (int c = 1; c <= CMDS; ++c) {
        uint64_t idx = 0u;
        assert(phase_raft_leader_append(&nodes[0], (uint64_t)c * 0x9E3779B9ULL, &idx));
        for (uint32_t p = 1u; p < 4u; ++p) {
            uint64_t prev = nodes[0].next_index[p] - 1u;
            phase_raft_append_req_t areq = {
                nodes[0].current_term, 0u, prev, (prev == 0u) ? 0u : nodes[0].log[prev].term,
                &nodes[0].log[idx], 1u, nodes[0].commit_index
            };
            phase_raft_append_resp_t aresp;
            phase_raft_handle_append_req(&nodes[p], &areq, &aresp);
            phase_raft_handle_append_resp(&nodes[0], p, &aresp);
        }
    }
    assert(nodes[0].commit_index == CMDS);

    /* Heal partition: catch up node 4 in one batch */
    phase_raft_append_req_t catchup = {
        nodes[0].current_term, 0u, 0u, 0u, &nodes[0].log[1], CMDS, nodes[0].commit_index
    };
    phase_raft_append_resp_t cresp;
    phase_raft_handle_append_req(&nodes[4], &catchup, &cresp);
    phase_raft_handle_append_resp(&nodes[0], 4u, &cresp);
    assert(cresp.success && nodes[4].commit_index == CMDS);

    uint64_t ref_csum = phase_raft_log_checksum(&nodes[0], CMDS);
    for (uint32_t i = 1u; i < N; ++i) {
        assert(phase_raft_log_checksum(&nodes[i], CMDS) == ref_csum);
    }
    printf("[PASS] raft_5node: election + %d cmds + partition heal + exact checksum 0x%016" PRIx64 "\n",
           CMDS, ref_csum);
}

static void test_consistent_hash_and_rl(void) {
    enum { VN = 128, KEYS = 100000 };
    phase_ring_vnode_t backing[1024];
    phase_hash_ring_t ring;
    phase_ring_init(&ring, backing, 1024u);
    for (uint32_t n = 1u; n <= 4u; ++n) assert(phase_ring_add_node(&ring, n, VN));
    phase_ring_finalize(&ring);

    uint32_t before[KEYS];
    for (uint64_t k = 0u; k < KEYS; ++k) {
        before[k] = phase_ring_lookup(&ring, k * 11400714819323198485ULL);
    }
    assert(phase_ring_add_node(&ring, 5u, VN));
    phase_ring_finalize(&ring);

    uint32_t moved = 0u;
    uint64_t t0 = now_ns();
    for (uint64_t k = 0u; k < KEYS; ++k) {
        uint32_t after = phase_ring_lookup(&ring, k * 11400714819323198485ULL);
        if (after != before[k]) moved += 1u;
    }
    uint64_t dt = now_ns() - t0;
    double remap_pct = (double)moved / (double)KEYS * 100.0;
    /* Ideal remap adding 5th node is ~20% */
    assert(remap_pct > 15.0 && remap_pct < 26.0);
    printf("[PASS] hash_ring (4->5 nodes, %d vnodes): remap=%.2f%% (ideal 20%%), lookup=%.2f ns/op\n",
           VN, remap_pct, (double)dt / (double)KEYS);

    phase_rate_limiter_t rl;
    phase_rl_init(&rl, 1000.0, 10.0, 0u);
    for (int i = 0; i < 10; ++i) assert(phase_rl_allow(&rl, 1.0, 0u));
    assert(!phase_rl_allow(&rl, 1.0, 0u));
    assert(phase_rl_allow(&rl, 1.0, 1000000ULL)); /* +1 ms refills 1 token */
    printf("[PASS] rate_limiter: exact burst=10, reject=11th, +1ms refill=OK\n");
}

int main(void) {
    test_raft_cluster();
    test_consistent_hash_and_rl();
    return 0;
}
