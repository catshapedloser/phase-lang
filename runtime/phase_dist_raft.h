#ifndef PHASE_DIST_RAFT_H
#define PHASE_DIST_RAFT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Distributed Systems & Cloud Runtime Primitives (pure C11, zero-GC):
 *   1. Deterministic Raft consensus state machine (election + log replication + split-brain guard)
 *   2. Consistent hash ring with virtual nodes (O(log(N*V)) shard routing)
 *   3. Exact-nanosecond token-bucket rate limiter (O(1) admit/reject)
 */

#define PHASE_RAFT_MAX_NODES 15u
#define PHASE_RAFT_MAX_LOG   1024u

typedef enum phase_raft_role {
    PHASE_RAFT_FOLLOWER  = 0,
    PHASE_RAFT_CANDIDATE = 1,
    PHASE_RAFT_LEADER    = 2
} phase_raft_role_t;

typedef struct phase_raft_entry {
    uint64_t term;
    uint64_t cmd_hash;
} phase_raft_entry_t;

typedef struct phase_raft_vote_req {
    uint64_t term;
    uint32_t candidate_id;
    uint64_t last_log_index;
    uint64_t last_log_term;
} phase_raft_vote_req_t;

typedef struct phase_raft_vote_resp {
    uint64_t term;
    bool vote_granted;
} phase_raft_vote_resp_t;

typedef struct phase_raft_append_req {
    uint64_t term;
    uint32_t leader_id;
    uint64_t prev_log_index;
    uint64_t prev_log_term;
    const phase_raft_entry_t *entries;
    size_t entry_count;
    uint64_t leader_commit;
} phase_raft_append_req_t;

typedef struct phase_raft_append_resp {
    uint64_t term;
    bool success;
    uint64_t match_index;
} phase_raft_append_resp_t;

typedef struct phase_raft_node {
    uint32_t id;
    uint32_t cluster_size;
    phase_raft_role_t role;
    uint64_t current_term;
    int32_t voted_for; /* -1 if none */
    uint64_t log_len;  /* 1-based external indices; slot 0 is sentinel */
    phase_raft_entry_t log[PHASE_RAFT_MAX_LOG];
    uint64_t commit_index;
    uint64_t last_applied;
    uint64_t next_index[PHASE_RAFT_MAX_NODES];
    uint64_t match_index[PHASE_RAFT_MAX_NODES];
    uint32_t votes_received;
} phase_raft_node_t;

void phase_raft_init(phase_raft_node_t *n, uint32_t id, uint32_t cluster_size);
void phase_raft_start_election(phase_raft_node_t *n, phase_raft_vote_req_t *out_req);
void phase_raft_handle_vote_req(
    phase_raft_node_t *n,
    const phase_raft_vote_req_t *req,
    phase_raft_vote_resp_t *out_resp
);
bool phase_raft_handle_vote_resp(phase_raft_node_t *n, const phase_raft_vote_resp_t *resp);
bool phase_raft_leader_append(phase_raft_node_t *n, uint64_t cmd_hash, uint64_t *out_index);
void phase_raft_handle_append_req(
    phase_raft_node_t *n,
    const phase_raft_append_req_t *req,
    phase_raft_append_resp_t *out_resp
);
void phase_raft_handle_append_resp(
    phase_raft_node_t *n,
    uint32_t peer_id,
    const phase_raft_append_resp_t *resp
);
uint64_t phase_raft_log_checksum(const phase_raft_node_t *n, uint64_t up_to_index);

/* -------------------------------------------------------------------------
 * 2. Consistent Hash Ring (Virtual Nodes + Binary Search)
 * ------------------------------------------------------------------------- */
typedef struct phase_ring_vnode {
    uint64_t hash;
    uint32_t node_id;
} phase_ring_vnode_t;

typedef struct phase_hash_ring {
    phase_ring_vnode_t *vnodes;
    size_t count;
    size_t cap;
} phase_hash_ring_t;

void phase_ring_init(phase_hash_ring_t *r, phase_ring_vnode_t *backing, size_t cap);
bool phase_ring_add_node(phase_hash_ring_t *r, uint32_t node_id, uint32_t vnode_replicas);
bool phase_ring_remove_node(phase_hash_ring_t *r, uint32_t node_id);
void phase_ring_finalize(phase_hash_ring_t *r);
uint32_t phase_ring_lookup(const phase_hash_ring_t *r, uint64_t key_hash);

/* -------------------------------------------------------------------------
 * 3. Token-Bucket Rate Limiter (O(1), exact nanosecond refill)
 * ------------------------------------------------------------------------- */
typedef struct phase_rate_limiter {
    double tokens;
    double burst;
    double rate_per_ns;
    uint64_t last_ns;
} phase_rate_limiter_t;

void phase_rl_init(phase_rate_limiter_t *rl, double rate_per_sec, double burst, uint64_t now_ns);
bool phase_rl_allow(phase_rate_limiter_t *rl, double cost, uint64_t now_ns);


/* -------------------------------------------------------------------------
 * 4. Circuit Breaker + Deterministic Exponential Backoff (O(1), zero-alloc)
 * ------------------------------------------------------------------------- */
typedef enum phase_cb_state {
    PHASE_CB_CLOSED    = 0,
    PHASE_CB_OPEN      = 1,
    PHASE_CB_HALF_OPEN = 2
} phase_cb_state_t;

typedef struct phase_cb {
    phase_cb_state_t state;
    uint32_t fail_threshold;
    uint32_t consecutive_fails;
    uint64_t cooldown_ns;
    uint64_t opened_at_ns;
    uint64_t trips;
} phase_cb_t;

void phase_cb_init(phase_cb_t *cb, uint32_t fail_threshold, uint64_t cooldown_ns);
bool phase_cb_allow(phase_cb_t *cb, uint64_t now_ns);
void phase_cb_record_success(phase_cb_t *cb);
void phase_cb_record_failure(phase_cb_t *cb, uint64_t now_ns);
uint64_t phase_cb_backoff_ns(uint32_t attempt, uint64_t base_ns, uint64_t cap_ns, uint64_t seed);


/* -------------------------------------------------------------------------
 * 5. Hybrid Logical Clock (HLC, Kulkarni et al. 2014; O(1), zero-alloc)
 * ------------------------------------------------------------------------- */
typedef struct phase_hlc {
    uint64_t pt;       /* physical time component (monotonic non-decreasing) */
    uint32_t logical;  /* logical counter breaking ties at equal pt */
} phase_hlc_t;

void phase_hlc_init(phase_hlc_t *c, uint64_t wall_pt);
phase_hlc_t phase_hlc_tick(phase_hlc_t *c, uint64_t wall_pt);
phase_hlc_t phase_hlc_recv(phase_hlc_t *c, phase_hlc_t remote, uint64_t wall_pt);
int  phase_hlc_cmp(phase_hlc_t a, phase_hlc_t b);


/* -------------------------------------------------------------------------
 * 6. LWW-Element-Register CRDT keyed by HLC + node_id tie-break (O(1), zero-alloc)
 *    Satisfies commutativity, associativity, and idempotency (ACI).
 * ------------------------------------------------------------------------- */
typedef struct phase_lww_reg {
    uint64_t    value;
    phase_hlc_t ts;
    uint32_t    node_id;
} phase_lww_reg_t;

void phase_lww_init(phase_lww_reg_t *reg, uint32_t node_id, uint64_t init_val, uint64_t wall_pt);
void phase_lww_write(phase_lww_reg_t *reg, phase_hlc_t *clk, uint64_t value, uint64_t wall_pt);
bool phase_lww_merge(phase_lww_reg_t *dst, const phase_lww_reg_t *remote);


/* -------------------------------------------------------------------------
 * 7. Fixed-replica PN-Counter CRDT (zero-alloc, O(R) merge, satisfies ACI)
 * ------------------------------------------------------------------------- */
#define PHASE_PN_MAX_NODES 8u

typedef struct phase_pn_counter {
    uint64_t inc[PHASE_PN_MAX_NODES];
    uint64_t dec[PHASE_PN_MAX_NODES];
} phase_pn_counter_t;

void    phase_pn_init(phase_pn_counter_t *c);
bool    phase_pn_inc(phase_pn_counter_t *c, uint32_t node_id, uint64_t delta);
bool    phase_pn_dec(phase_pn_counter_t *c, uint32_t node_id, uint64_t delta);
int64_t phase_pn_value(const phase_pn_counter_t *c);
bool    phase_pn_merge(phase_pn_counter_t *dst, const phase_pn_counter_t *remote);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_DIST_RAFT_H */
