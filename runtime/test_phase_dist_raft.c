#include <string.h>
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


static void test_circuit_breaker_and_backoff(void) {
    phase_cb_t cb;
    const uint64_t cooldown = 50000000ULL; /* 50 ms */
    phase_cb_init(&cb, 3u, cooldown);

    assert(phase_cb_allow(&cb, 1000ULL) == true);
    phase_cb_record_failure(&cb, 1000ULL);
    phase_cb_record_failure(&cb, 2000ULL);
    assert(cb.state == PHASE_CB_CLOSED);

    /* 3rd consecutive failure trips breaker OPEN */
    phase_cb_record_failure(&cb, 3000ULL);
    assert(cb.state == PHASE_CB_OPEN && cb.trips == 1u);
    assert(phase_cb_allow(&cb, 3000ULL + cooldown - 1ULL) == false);

    /* After cooldown -> HALF_OPEN probe allowed */
    assert(phase_cb_allow(&cb, 3000ULL + cooldown) == true);
    assert(cb.state == PHASE_CB_HALF_OPEN);

    /* Failed probe re-opens immediately */
    phase_cb_record_failure(&cb, 4000ULL + cooldown);
    assert(cb.state == PHASE_CB_OPEN && cb.trips == 2u);

    /* Wait cooldown again, probe succeeds -> CLOSED */
    assert(phase_cb_allow(&cb, 4000ULL + 2ULL * cooldown) == true);
    phase_cb_record_success(&cb);
    assert(cb.state == PHASE_CB_CLOSED && cb.consecutive_fails == 0u);

    /* Deterministic exponential backoff bounded in [50%, 100%] of cap */
    uint64_t d0 = phase_cb_backoff_ns(0u, 1000ULL, 10000ULL, 42ULL);
    uint64_t d5 = phase_cb_backoff_ns(5u, 1000ULL, 10000ULL, 42ULL);
    uint64_t d5b = phase_cb_backoff_ns(5u, 1000ULL, 10000ULL, 42ULL);
    assert(d0 >= 500ULL && d0 <= 1000ULL);
    assert(d5 >= 5000ULL && d5 <= 10000ULL && d5 == d5b);

    /* Hot-path throughput benchmark: 10M allow checks */
    struct timespec t0, t1;
    volatile uint64_t ok_count = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint64_t i = 0; i < 10000000ULL; ++i) {
        if (phase_cb_allow(&cb, i)) ok_count++;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns = (double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec);
    assert(ok_count == 10000000ULL);
    printf("[PASS] circuit_breaker: CLOSED->OPEN->HALF_OPEN->OPEN->CLOSED=OK, backoff_jitter=OK, allow=%.2f ns/op\n",
           ns / 10000000.0);
}

int main(void) {
    test_raft_cluster();
    test_consistent_hash_and_rl();
    test_circuit_breaker_and_backoff();
    {
        phase_hlc_t a, b;
        phase_hlc_init(&a, 1000ULL);
        phase_hlc_init(&b, 900ULL);
        /* Backward NTP jump on local tick must remain strictly monotonic */
        phase_hlc_t t1 = phase_hlc_tick(&a, 950ULL);
        assert(t1.pt == 1000ULL && t1.logical == 1u);
        phase_hlc_t t2 = phase_hlc_tick(&a, 1000ULL);
        assert(phase_hlc_cmp(t1, t2) < 0 && t2.logical == 2u);
        /* Causal receive from future remote clock advances lagging node */
        phase_hlc_t r1 = phase_hlc_recv(&b, t2, 910ULL);
        assert(phase_hlc_cmp(t2, r1) < 0 && r1.pt == 1000ULL && r1.logical == 3u);
        /* Wall clock jump resets logical to 0 */
        phase_hlc_t t3 = phase_hlc_tick(&b, 2000ULL);
        assert(t3.pt == 2000ULL && t3.logical == 0u && phase_hlc_cmp(r1, t3) < 0);
        /* Equal-pt merge picks max logical + 1 */
        phase_hlc_t c1 = { 2000ULL, 5u };
        phase_hlc_t r2 = phase_hlc_recv(&b, c1, 1500ULL);
        assert(r2.pt == 2000ULL && r2.logical == 6u);
        /* 1M-op tick throughput benchmark */
        struct timespec ht0, ht1;
        clock_gettime(CLOCK_MONOTONIC, &ht0);
        volatile uint64_t sink = 0ULL;
        for (int k = 0; k < 1000000; ++k) {
            phase_hlc_t tk = phase_hlc_tick(&a, 1000ULL);
            sink += tk.logical;
        }
        clock_gettime(CLOCK_MONOTONIC, &ht1);
        double hns = ((double)(ht1.tv_sec - ht0.tv_sec) * 1e9 + (double)(ht1.tv_nsec - ht0.tv_nsec)) / 1e6;
        (void)sink;
        printf("[PASS] hlc: causal merge + backward-NTP monotonic + tick=%.2f ns/op\n", hns);
    }
    {
        /* LWW-Element-Register CRDT: ACI laws + tie-break + 10M-op merge bench */
        phase_hlc_t ca, cb, cc;
        phase_hlc_init(&ca, 1000u);
        phase_hlc_init(&cb, 1000u);
        phase_hlc_init(&cc, 1000u);
        phase_lww_reg_t a, b, c;
        phase_lww_init(&a, 1u, 111u, 1000u);
        phase_lww_init(&b, 2u, 222u, 1000u);
        phase_lww_init(&c, 3u, 333u, 1000u);
        /* Equal HLC -> higher node_id wins deterministically */
        phase_lww_write(&a, &ca, 11u, 1005u);
        phase_lww_write(&b, &cb, 22u, 1005u);
        phase_lww_write(&c, &cc, 33u, 1010u);

        phase_lww_reg_t ab = a, ba = b;
        assert(phase_lww_merge(&ab, &b) == true);
        assert(phase_lww_merge(&ba, &a) == false);
        /* Commutativity */
        assert(ab.value == ba.value && ab.node_id == ba.node_id && phase_hlc_cmp(ab.ts, ba.ts) == 0);
        assert(ab.value == 22u && ab.node_id == 2u);
        /* Idempotency */
        assert(phase_lww_merge(&ab, &ab) == false);
        /* Associativity: ((a U b) U c) == (a U (b U c)) */
        phase_lww_reg_t lhs = a, bc = b, rhs = a;
        (void)phase_lww_merge(&lhs, &b);
        (void)phase_lww_merge(&lhs, &c);
        (void)phase_lww_merge(&bc, &c);
        (void)phase_lww_merge(&rhs, &bc);
        assert(lhs.value == rhs.value && lhs.node_id == rhs.node_id && phase_hlc_cmp(lhs.ts, rhs.ts) == 0);
        assert(lhs.value == 33u && lhs.node_id == 3u);

        struct timespec lt0, lt1;
        volatile uint64_t sink = 0u;
        phase_lww_reg_t dst = a;
        clock_gettime(CLOCK_MONOTONIC, &lt0);
        for (uint64_t i = 0; i < 10000000ULL; ++i) {
            sink += (uint64_t)phase_lww_merge(&dst, &c);
        }
        clock_gettime(CLOCK_MONOTONIC, &lt1);
        double ns_op = ((double)(lt1.tv_sec - lt0.tv_sec) * 1e9 + (double)(lt1.tv_nsec - lt0.tv_nsec)) / 10000000.0;
        (void)sink;
        printf("[PASS] lww_crdt: ACI=OK tie_break=OK merge=%.2f ns/op\n", ns_op);
    }
    {
        /* 7. PN-Counter CRDT: ACI laws, negative values, bounds/NULL guards */
        phase_pn_counter_t a, b, c, ab, ba, abc1, abc2;
        phase_pn_init(&a); phase_pn_init(&b); phase_pn_init(&c);
        assert(!phase_pn_inc(&a, PHASE_PN_MAX_NODES, 1u));
        assert(!phase_pn_dec(&a, PHASE_PN_MAX_NODES, 1u));
        assert(!phase_pn_inc(NULL, 0u, 1u));
        assert(phase_pn_value(NULL) == 0);
        assert(!phase_pn_merge(&a, NULL));
        assert(phase_pn_inc(&a, 0u, 10u) && phase_pn_dec(&a, 0u, 3u));
        assert(phase_pn_inc(&b, 1u, 5u)  && phase_pn_dec(&b, 1u, 20u));
        assert(phase_pn_inc(&c, 2u, 7u)  && phase_pn_dec(&c, 0u, 1u));
        assert(phase_pn_value(&a) == 7);
        assert(phase_pn_value(&b) == -15);
        /* Commutativity: merge(a, b) == merge(b, a) */
        ab = a; ba = b;
        assert(phase_pn_merge(&ab, &b));
        assert(phase_pn_merge(&ba, &a));
        assert(memcmp(&ab, &ba, sizeof(ab)) == 0);
        assert(phase_pn_value(&ab) == -8);
        /* Idempotency: merge(ab, b) is no-op */
        assert(!phase_pn_merge(&ab, &b));
        /* Associativity: merge(merge(a, b), c) == merge(a, merge(b, c)) */
        abc1 = ab; phase_pn_merge(&abc1, &c);
        phase_pn_counter_t bc = b; phase_pn_merge(&bc, &c);
        abc2 = a; phase_pn_merge(&abc2, &bc);
        assert(memcmp(&abc1, &abc2, sizeof(abc1)) == 0);
        assert(phase_pn_value(&abc1) == -1);
        printf("[PASS] pn_counter_crdt: val=%lld ACI=OK guards=5/5\n", (long long)phase_pn_value(&abc1));
    }
    return 0;
}
