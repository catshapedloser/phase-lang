#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_dist_raft.h"

#include <stdlib.h>
#include <string.h>

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

/* =========================================================================
 * 1. Raft Consensus State Machine
 * ========================================================================= */
void phase_raft_init(phase_raft_node_t *n, uint32_t id, uint32_t cluster_size) {
    if (n == NULL) return;
    memset(n, 0, sizeof(*n));
    n->id = id;
    n->cluster_size = (cluster_size > PHASE_RAFT_MAX_NODES) ? PHASE_RAFT_MAX_NODES : cluster_size;
    n->role = PHASE_RAFT_FOLLOWER;
    n->voted_for = -1;
    n->log_len = 0u; /* 0 entries; 1-based indexing */
}

static uint64_t last_log_term(const phase_raft_node_t *n) {
    return (n->log_len == 0u) ? 0u : n->log[n->log_len].term;
}

void phase_raft_start_election(phase_raft_node_t *n, phase_raft_vote_req_t *out_req) {
    if (n == NULL || out_req == NULL) return;
    n->current_term += 1u;
    n->role = PHASE_RAFT_CANDIDATE;
    n->voted_for = (int32_t)n->id;
    n->votes_received = 1u;

    out_req->term = n->current_term;
    out_req->candidate_id = n->id;
    out_req->last_log_index = n->log_len;
    out_req->last_log_term = last_log_term(n);
}

static bool log_up_to_date(
    uint64_t cand_last_term,
    uint64_t cand_last_idx,
    uint64_t my_last_term,
    uint64_t my_last_idx
) {
    if (cand_last_term != my_last_term) {
        return cand_last_term > my_last_term;
    }
    return cand_last_idx >= my_last_idx;
}

void phase_raft_handle_vote_req(
    phase_raft_node_t *n,
    const phase_raft_vote_req_t *req,
    phase_raft_vote_resp_t *out_resp
) {
    if (n == NULL || req == NULL || out_resp == NULL) return;
    if (req->term < n->current_term) {
        out_resp->term = n->current_term;
        out_resp->vote_granted = false;
        return;
    }
    if (req->term > n->current_term) {
        n->current_term = req->term;
        n->role = PHASE_RAFT_FOLLOWER;
        n->voted_for = -1;
    }
    bool can_vote = (n->voted_for == -1 || n->voted_for == (int32_t)req->candidate_id);
    bool fresh = log_up_to_date(req->last_log_term, req->last_log_index, last_log_term(n), n->log_len);
    if (can_vote && fresh) {
        n->voted_for = (int32_t)req->candidate_id;
        out_resp->vote_granted = true;
    } else {
        out_resp->vote_granted = false;
    }
    out_resp->term = n->current_term;
}

bool phase_raft_handle_vote_resp(phase_raft_node_t *n, const phase_raft_vote_resp_t *resp) {
    if (n == NULL || resp == NULL) return false;
    if (resp->term > n->current_term) {
        n->current_term = resp->term;
        n->role = PHASE_RAFT_FOLLOWER;
        n->voted_for = -1;
        return false;
    }
    if (n->role != PHASE_RAFT_CANDIDATE || resp->term != n->current_term || !resp->vote_granted) {
        return false;
    }
    n->votes_received += 1u;
    if (n->votes_received > (n->cluster_size / 2u)) {
        n->role = PHASE_RAFT_LEADER;
        for (uint32_t i = 0u; i < n->cluster_size; ++i) {
            n->next_index[i] = n->log_len + 1u;
            n->match_index[i] = 0u;
        }
        n->match_index[n->id] = n->log_len;
        return true;
    }
    return false;
}

bool phase_raft_leader_append(phase_raft_node_t *n, uint64_t cmd_hash, uint64_t *out_index) {
    if (n == NULL || n->role != PHASE_RAFT_LEADER) return false;
    if (n->log_len + 1u >= PHASE_RAFT_MAX_LOG) return false;
    n->log_len += 1u;
    n->log[n->log_len].term = n->current_term;
    n->log[n->log_len].cmd_hash = cmd_hash;
    n->match_index[n->id] = n->log_len;
    if (out_index != NULL) {
        *out_index = n->log_len;
    }
    return true;
}

void phase_raft_handle_append_req(
    phase_raft_node_t *n,
    const phase_raft_append_req_t *req,
    phase_raft_append_resp_t *out_resp
) {
    if (n == NULL || req == NULL || out_resp == NULL) return;
    if (req->term < n->current_term) {
        out_resp->term = n->current_term;
        out_resp->success = false;
        out_resp->match_index = 0u;
        return;
    }
    if (req->term > n->current_term || n->role != PHASE_RAFT_FOLLOWER) {
        n->current_term = req->term;
        n->role = PHASE_RAFT_FOLLOWER;
        n->voted_for = -1;
    }

    if (req->prev_log_index > n->log_len) {
        out_resp->term = n->current_term;
        out_resp->success = false;
        out_resp->match_index = n->log_len;
        return;
    }
    if (req->prev_log_index > 0u && n->log[req->prev_log_index].term != req->prev_log_term) {
        out_resp->term = n->current_term;
        out_resp->success = false;
        out_resp->match_index = req->prev_log_index - 1u;
        return;
    }

    uint64_t idx = req->prev_log_index;
    for (size_t i = 0u; i < req->entry_count; ++i) {
        idx += 1u;
        if (idx >= PHASE_RAFT_MAX_LOG) break;
        if (idx <= n->log_len && n->log[idx].term != req->entries[i].term) {
            n->log_len = idx - 1u; /* truncate conflicting suffix */
        }
        n->log[idx] = req->entries[i];
        if (idx > n->log_len) {
            n->log_len = idx;
        }
    }

    if (req->leader_commit > n->commit_index) {
        uint64_t c = (req->leader_commit < n->log_len) ? req->leader_commit : n->log_len;
        n->commit_index = c;
        n->last_applied = c;
    }

    out_resp->term = n->current_term;
    out_resp->success = true;
    out_resp->match_index = idx;
}

void phase_raft_handle_append_resp(
    phase_raft_node_t *n,
    uint32_t peer_id,
    const phase_raft_append_resp_t *resp
) {
    if (n == NULL || resp == NULL || peer_id >= n->cluster_size) return;
    if (resp->term > n->current_term) {
        n->current_term = resp->term;
        n->role = PHASE_RAFT_FOLLOWER;
        n->voted_for = -1;
        return;
    }
    if (n->role != PHASE_RAFT_LEADER || resp->term != n->current_term) return;
    if (!resp->success) {
        if (n->next_index[peer_id] > 1u) {
            n->next_index[peer_id] -= 1u;
        }
        return;
    }
    if (resp->match_index > n->match_index[peer_id]) {
        n->match_index[peer_id] = resp->match_index;
    }
    n->next_index[peer_id] = resp->match_index + 1u;

    /* Raft 5.4.2: only advance commit_index for current-term entries with quorum. */
    for (uint64_t N = n->log_len; N > n->commit_index; --N) {
        if (n->log[N].term != n->current_term) continue;
        uint32_t count = 0u;
        for (uint32_t p = 0u; p < n->cluster_size; ++p) {
            if (n->match_index[p] >= N) count += 1u;
        }
        if (count > (n->cluster_size / 2u)) {
            n->commit_index = N;
            n->last_applied = N;
            break;
        }
    }
}

uint64_t phase_raft_log_checksum(const phase_raft_node_t *n, uint64_t up_to_index) {
    uint64_t h = 14695981039346656037ULL;
    if (n == NULL) return h;
    uint64_t lim = (up_to_index < n->log_len) ? up_to_index : n->log_len;
    for (uint64_t i = 1u; i <= lim; ++i) {
        h ^= n->log[i].term;
        h *= 1099511628211ULL;
        h ^= n->log[i].cmd_hash;
        h *= 1099511628211ULL;
    }
    return h;
}

/* =========================================================================
 * 2. Consistent Hash Ring
 * ========================================================================= */
static int cmp_vnode(const void *a, const void *b) {
    uint64_t ha = ((const phase_ring_vnode_t *)a)->hash;
    uint64_t hb = ((const phase_ring_vnode_t *)b)->hash;
    return (ha > hb) - (ha < hb);
}

void phase_ring_init(phase_hash_ring_t *r, phase_ring_vnode_t *backing, size_t cap) {
    if (r == NULL) return;
    r->vnodes = backing;
    r->count = 0u;
    r->cap = cap;
}

bool phase_ring_add_node(phase_hash_ring_t *r, uint32_t node_id, uint32_t vnode_replicas) {
    if (r == NULL || r->vnodes == NULL) return false;
    if (r->count + vnode_replicas > r->cap) return false;
    for (uint32_t v = 0u; v < vnode_replicas; ++v) {
        uint64_t key = ((uint64_t)node_id << 32u) | (uint64_t)v;
        r->vnodes[r->count].hash = splitmix64(key);
        r->vnodes[r->count].node_id = node_id;
        r->count += 1u;
    }
    return true;
}

bool phase_ring_remove_node(phase_hash_ring_t *r, uint32_t node_id) {
    if (r == NULL || r->vnodes == NULL) return false;
    size_t write = 0u;
    for (size_t i = 0u; i < r->count; ++i) {
        if (r->vnodes[i].node_id != node_id) {
            r->vnodes[write++] = r->vnodes[i];
        }
    }
    bool removed = (write < r->count);
    r->count = write;
    return removed;
}

void phase_ring_finalize(phase_hash_ring_t *r) {
    if (r == NULL || r->vnodes == NULL || r->count < 2u) return;
    qsort(r->vnodes, r->count, sizeof(phase_ring_vnode_t), cmp_vnode);
}

uint32_t phase_ring_lookup(const phase_hash_ring_t *r, uint64_t key_hash) {
    if (r == NULL || r->vnodes == NULL || r->count == 0u) return 0u;
    size_t lo = 0u;
    size_t hi = r->count;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1u);
        if (r->vnodes[mid].hash < key_hash) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo == r->count) lo = 0u;
    return r->vnodes[lo].node_id;
}

/* =========================================================================
 * 3. Token-Bucket Rate Limiter
 * ========================================================================= */
void phase_rl_init(phase_rate_limiter_t *rl, double rate_per_sec, double burst, uint64_t now_ns) {
    if (rl == NULL) return;
    rl->burst = burst;
    rl->tokens = burst;
    rl->rate_per_ns = rate_per_sec / 1e9;
    rl->last_ns = now_ns;
}

bool phase_rl_allow(phase_rate_limiter_t *rl, double cost, uint64_t now_ns) {
    if (rl == NULL) return false;
    if (now_ns > rl->last_ns) {
        double dt = (double)(now_ns - rl->last_ns);
        rl->tokens += dt * rl->rate_per_ns;
        if (rl->tokens > rl->burst) {
            rl->tokens = rl->burst;
        }
        rl->last_ns = now_ns;
    }
    if (rl->tokens >= cost) {
        rl->tokens -= cost;
        return true;
    }
    return false;
}

void phase_cb_init(phase_cb_t *cb, uint32_t fail_threshold, uint64_t cooldown_ns) {
    if (cb == NULL) return;
    memset(cb, 0, sizeof(*cb));
    cb->state = PHASE_CB_CLOSED;
    cb->fail_threshold = (fail_threshold > 0u) ? fail_threshold : 1u;
    cb->cooldown_ns = cooldown_ns;
}

bool phase_cb_allow(phase_cb_t *cb, uint64_t now_ns) {
    if (cb == NULL) return false;
    if (cb->state == PHASE_CB_CLOSED) return true;
    if (cb->state == PHASE_CB_OPEN) {
        if (now_ns >= cb->opened_at_ns && (now_ns - cb->opened_at_ns) >= cb->cooldown_ns) {
            cb->state = PHASE_CB_HALF_OPEN;
            return true;
        }
        return false;
    }
    /* PHASE_CB_HALF_OPEN: allow single probe */
    return true;
}

void phase_cb_record_success(phase_cb_t *cb) {
    if (cb == NULL) return;
    cb->consecutive_fails = 0u;
    cb->state = PHASE_CB_CLOSED;
}

void phase_cb_record_failure(phase_cb_t *cb, uint64_t now_ns) {
    if (cb == NULL) return;
    cb->consecutive_fails += 1u;
    if (cb->state == PHASE_CB_HALF_OPEN || cb->consecutive_fails >= cb->fail_threshold) {
        cb->state = PHASE_CB_OPEN;
        cb->opened_at_ns = now_ns;
        cb->trips += 1u;
    }
}

uint64_t phase_cb_backoff_ns(uint32_t attempt, uint64_t base_ns, uint64_t cap_ns, uint64_t seed) {
    uint32_t shift = (attempt < 30u) ? attempt : 30u;
    uint64_t exp_delay = base_ns;
    if (shift > 0u && base_ns <= (UINT64_MAX >> shift)) {
        exp_delay = base_ns << shift;
    } else if (shift > 0u) {
        exp_delay = cap_ns;
    }
    if (exp_delay > cap_ns) exp_delay = cap_ns;
    /* Deterministic splitmix64 jitter in [50%, 100%] of exp_delay */
    uint64_t z = seed ^ ((uint64_t)attempt * 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    uint64_t half = exp_delay / 2u;
    uint64_t jitter = (half > 0u) ? (z % (half + 1u)) : 0u;
    return half + jitter;
}

/* -------------------------------------------------------------------------
 * 5. Hybrid Logical Clock (HLC)
 * ------------------------------------------------------------------------- */
void phase_hlc_init(phase_hlc_t *c, uint64_t wall_pt) {
    if (!c) return;
    c->pt = wall_pt;
    c->logical = 0u;
}

phase_hlc_t phase_hlc_tick(phase_hlc_t *c, uint64_t wall_pt) {
    if (!c) { phase_hlc_t z = {0u, 0u}; return z; }
    uint64_t prev_pt = c->pt;
    if (wall_pt > prev_pt) {
        c->pt = wall_pt;
        c->logical = 0u;
    } else {
        c->logical += 1u;
    }
    return *c;
}

phase_hlc_t phase_hlc_recv(phase_hlc_t *c, phase_hlc_t remote, uint64_t wall_pt) {
    if (!c) { phase_hlc_t z = {0u, 0u}; return z; }
    uint64_t prev_pt = c->pt;
    uint64_t max_pt = prev_pt;
    if (remote.pt > max_pt) max_pt = remote.pt;
    if (wall_pt > max_pt)   max_pt = wall_pt;

    if (max_pt == prev_pt && max_pt == remote.pt) {
        c->logical = (c->logical > remote.logical ? c->logical : remote.logical) + 1u;
    } else if (max_pt == prev_pt) {
        c->logical += 1u;
    } else if (max_pt == remote.pt) {
        c->logical = remote.logical + 1u;
    } else {
        c->logical = 0u;
    }
    c->pt = max_pt;
    return *c;
}

int phase_hlc_cmp(phase_hlc_t a, phase_hlc_t b) {
    if (a.pt < b.pt) return -1;
    if (a.pt > b.pt) return 1;
    if (a.logical < b.logical) return -1;
    if (a.logical > b.logical) return 1;
    return 0;
}

/* -------------------------------------------------------------------------
 * 6. LWW-Element-Register CRDT (HLC causal order + node_id tie-breaker)
 * ------------------------------------------------------------------------- */
void phase_lww_init(phase_lww_reg_t *reg, uint32_t node_id, uint64_t init_val, uint64_t wall_pt) {
    if (!reg) return;
    reg->value = init_val;
    phase_hlc_init(&reg->ts, wall_pt);
    reg->node_id = node_id;
}

void phase_lww_write(phase_lww_reg_t *reg, phase_hlc_t *clk, uint64_t value, uint64_t wall_pt) {
    if (!reg || !clk) return;
    reg->ts = phase_hlc_tick(clk, wall_pt);
    reg->value = value;
}

bool phase_lww_merge(phase_lww_reg_t *dst, const phase_lww_reg_t *remote) {
    if (!dst || !remote) return false;
    int cmp = phase_hlc_cmp(remote->ts, dst->ts);
    if (cmp > 0 || (cmp == 0 && remote->node_id > dst->node_id)) {
        dst->value = remote->value;
        dst->ts = remote->ts;
        dst->node_id = remote->node_id;
        return true;
    }
    return false;
}

void phase_pn_init(phase_pn_counter_t *c) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
}

bool phase_pn_inc(phase_pn_counter_t *c, uint32_t node_id, uint64_t delta) {
    if (!c || node_id >= PHASE_PN_MAX_NODES) return false;
    c->inc[node_id] += delta;
    return true;
}

bool phase_pn_dec(phase_pn_counter_t *c, uint32_t node_id, uint64_t delta) {
    if (!c || node_id >= PHASE_PN_MAX_NODES) return false;
    c->dec[node_id] += delta;
    return true;
}

int64_t phase_pn_value(const phase_pn_counter_t *c) {
    if (!c) return 0;
    uint64_t p = 0ULL;
    uint64_t n = 0ULL;
    for (uint32_t i = 0u; i < PHASE_PN_MAX_NODES; ++i) {
        p += c->inc[i];
        n += c->dec[i];
    }
    return (int64_t)(p - n);
}

bool phase_pn_merge(phase_pn_counter_t *dst, const phase_pn_counter_t *remote) {
    if (!dst || !remote) return false;
    bool changed = false;
    for (uint32_t i = 0u; i < PHASE_PN_MAX_NODES; ++i) {
        if (remote->inc[i] > dst->inc[i]) {
            dst->inc[i] = remote->inc[i];
            changed = true;
        }
        if (remote->dec[i] > dst->dec[i]) {
            dst->dec[i] = remote->dec[i];
            changed = true;
        }
    }
    return changed;
}
