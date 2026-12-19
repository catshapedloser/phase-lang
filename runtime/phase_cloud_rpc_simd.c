#define _POSIX_C_SOURCE 200809L
#include "phase_cloud_rpc_simd.h"

#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PHASE_CLOUD_HAS_NEON 1
#else
#define PHASE_CLOUD_HAS_NEON 0
#endif

_Static_assert(sizeof(PhaseRpcHeader) == PHASE_RPC_HEADER_SIZE, "PhaseRpcHeader must be 32 bytes");

const char *phase_cloud_isa_name(void) {
#if PHASE_CLOUD_HAS_NEON
    return "ARM64-NEON";
#else
    return "SCALAR";
#endif
}

uint64_t phase_rpc_fnv1a64(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = (seed == 0) ? 14695981039346656037ULL : seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* Fast deterministic 32-bit CRC-style header mix (covers first 20 bytes) */
uint32_t phase_rpc_header_crc32(const PhaseRpcHeader *h) {
    uint32_t x = 0x811c9dc5u;
    const uint8_t *p = (const uint8_t *)h;
    for (size_t i = 0; i < 20u; ++i) {
        x ^= (uint32_t)p[i];
        x *= 0x01000193u;
    }
    return x;
}

PhaseRpcStatus phase_rpc_encode_frame(
    uint8_t *dst,
    size_t dst_cap,
    uint16_t opcode,
    uint32_t flags,
    uint32_t stream_id,
    const uint8_t *payload,
    uint32_t payload_len,
    size_t *out_bytes
) {
    if (!dst || payload_len > PHASE_RPC_MAX_PAYLOAD) return PHASE_RPC_ERR_BOUNDS;
    size_t total = (size_t)PHASE_RPC_HEADER_SIZE + (size_t)payload_len;
    if (total > dst_cap) return PHASE_RPC_ERR_BOUNDS;

    PhaseRpcHeader hdr;
    hdr.magic = PHASE_RPC_MAGIC;
    hdr.version = PHASE_RPC_VERSION;
    hdr.opcode = opcode;
    hdr.flags = flags;
    hdr.stream_id = stream_id;
    hdr.payload_len = payload_len;
    hdr.header_crc = 0;
    hdr.payload_hash64 = (payload_len > 0 && payload)
        ? phase_rpc_fnv1a64(payload, payload_len, 0)
        : 14695981039346656037ULL;
    hdr.header_crc = phase_rpc_header_crc32(&hdr);

    memcpy(dst, &hdr, PHASE_RPC_HEADER_SIZE);
    if (payload_len > 0 && payload) {
        memcpy(dst + PHASE_RPC_HEADER_SIZE, payload, payload_len);
    }
    if (out_bytes) *out_bytes = total;
    return PHASE_RPC_OK;
}

PhaseRpcStatus phase_rpc_decode_zerocopy(
    const uint8_t *src,
    size_t src_len,
    PhaseRpcFrameView *out_view,
    size_t *out_consumed
) {
    if (!src || !out_view || src_len < PHASE_RPC_HEADER_SIZE) {
        return PHASE_RPC_ERR_BOUNDS;
    }

    PhaseRpcHeader hdr;
    memcpy(&hdr, src, PHASE_RPC_HEADER_SIZE);
    if (hdr.magic != PHASE_RPC_MAGIC) return PHASE_RPC_ERR_MAGIC;
    if (hdr.version != PHASE_RPC_VERSION) return PHASE_RPC_ERR_VERSION;
    if (hdr.payload_len > PHASE_RPC_MAX_PAYLOAD) return PHASE_RPC_ERR_BOUNDS;
    if (hdr.header_crc != phase_rpc_header_crc32(&hdr)) return PHASE_RPC_ERR_CHECKSUM;

    size_t total = (size_t)PHASE_RPC_HEADER_SIZE + (size_t)hdr.payload_len;
    if (total > src_len) return PHASE_RPC_ERR_BOUNDS;

    const uint8_t *payload_ptr = (hdr.payload_len > 0) ? (src + PHASE_RPC_HEADER_SIZE) : NULL;
    uint64_t calc_hash = (hdr.payload_len > 0)
        ? phase_rpc_fnv1a64(payload_ptr, hdr.payload_len, 0)
        : 14695981039346656037ULL;
    if (calc_hash != hdr.payload_hash64) return PHASE_RPC_ERR_CHECKSUM;

    out_view->header = hdr;
    out_view->payload = payload_ptr;
    if (out_consumed) *out_consumed = total;
    return PHASE_RPC_OK;
}

uint64_t phase_rpc_batch_hash_fold(const uint64_t *hashes, size_t count) {
    if (!hashes || count == 0) return 0;
    size_t i = 0;
    uint64_t acc_s = 0;
#if PHASE_CLOUD_HAS_NEON
    uint64x2_t acc_v = vdupq_n_u64(0);
    for (; i + 1 < count; i += 2) {
        uint64x2_t v = vld1q_u64(&hashes[i]);
        acc_v = veorq_u64(acc_v, v);
    }
    acc_s = vgetq_lane_u64(acc_v, 0) ^ vgetq_lane_u64(acc_v, 1);
#endif
    for (; i < count; ++i) {
        acc_s ^= hashes[i];
    }
    return acc_s;
}

PhaseRpcStatus phase_rpc_ring_init(PhaseRpcRing *r, uint64_t *backing, size_t capacity_pow2) {
    if (!r || !backing || capacity_pow2 < 2 || (capacity_pow2 & (capacity_pow2 - 1)) != 0) {
        return PHASE_RPC_ERR_BOUNDS;
    }
    memset(r, 0, sizeof(*r));
    atomic_init(&r->head, 0);
    atomic_init(&r->tail, 0);
    r->mask = capacity_pow2 - 1;
    r->capacity = capacity_pow2;
    r->slots = backing;
    return PHASE_RPC_OK;
}

PhaseRpcStatus phase_rpc_ring_push(PhaseRpcRing *r, uint64_t value) {
    size_t head = atomic_load_explicit(&r->head, memory_order_relaxed);
    size_t tail = atomic_load_explicit(&r->tail, memory_order_acquire);
    if ((head - tail) >= r->capacity) return PHASE_RPC_ERR_FULL;
    r->slots[head & r->mask] = value;
    atomic_store_explicit(&r->head, head + 1, memory_order_release);
    return PHASE_RPC_OK;
}

PhaseRpcStatus phase_rpc_ring_pop(PhaseRpcRing *r, uint64_t *out_value) {
    size_t tail = atomic_load_explicit(&r->tail, memory_order_relaxed);
    size_t head = atomic_load_explicit(&r->head, memory_order_acquire);
    if (tail == head) return PHASE_RPC_ERR_EMPTY;
    if (out_value) *out_value = r->slots[tail & r->mask];
    atomic_store_explicit(&r->tail, tail + 1, memory_order_release);
    return PHASE_RPC_OK;
}

void phase_raft_init(PhaseRaftState *st, uint32_t node_id, uint32_t cluster_size) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->node_id = node_id;
    if (cluster_size < 1) cluster_size = 1;
    if (cluster_size > PHASE_RPC_MAX_PEERS) cluster_size = PHASE_RPC_MAX_PEERS;
    st->cluster_size = cluster_size;
    st->current_term = 1;
}

PhaseRpcStatus phase_raft_append(PhaseRaftState *st, uint64_t term, uint64_t cmd_hash, uint64_t *out_index) {
    if (!st) return PHASE_RPC_ERR_BOUNDS;
    if (term < st->current_term) return PHASE_RPC_ERR_STALE_TERM;
    if (term > st->current_term) st->current_term = term;

    uint64_t idx = st->log_len + 1;
    PhaseRaftEntry *slot = &st->log[st->log_len % PHASE_RPC_MAX_LOG];
    slot->term = term;
    slot->index = idx;
    slot->cmd_hash = cmd_hash;
    st->log_len = idx;
    if (st->node_id < st->cluster_size) {
        st->match_index[st->node_id] = idx;
    }
    if (out_index) *out_index = idx;
    return PHASE_RPC_OK;
}

uint64_t phase_raft_record_ack(PhaseRaftState *st, uint32_t peer_id, uint64_t term, uint64_t match_idx) {
    if (!st || peer_id >= st->cluster_size) return st ? st->commit_index : 0;
    if (term < st->current_term) return st->commit_index;
    if (term > st->current_term) st->current_term = term;
    if (match_idx > st->log_len) match_idx = st->log_len;
    if (match_idx > st->match_index[peer_id]) {
        st->match_index[peer_id] = match_idx;
    }

    /* Advance commit_index to highest index replicated on strict majority */
    uint32_t needed = (st->cluster_size / 2u) + 1u;
    for (uint64_t cand = st->commit_index + 1; cand <= st->log_len; ++cand) {
        uint32_t votes = 0;
        for (uint32_t p = 0; p < st->cluster_size; ++p) {
            if (st->match_index[p] >= cand) ++votes;
        }
        if (votes >= needed) {
            const PhaseRaftEntry *e = &st->log[(cand - 1) % PHASE_RPC_MAX_LOG];
            if (e->term == st->current_term) {
                st->commit_index = cand;
            }
        } else {
            break;
        }
    }
    return st->commit_index;
}

static int cmp_vnode(const void *a, const void *b) {
    const PhaseHashVnode *x = (const PhaseHashVnode *)a;
    const PhaseHashVnode *y = (const PhaseHashVnode *)b;
    return (x->key_hash > y->key_hash) - (x->key_hash < y->key_hash);
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void phase_hash_ring_build(PhaseHashRing *ring, uint32_t shard_count, uint32_t vnodes_per_shard) {
    if (!ring || shard_count == 0) return;
    memset(ring, 0, sizeof(*ring));
    ring->shard_count = shard_count;
    uint32_t n = 0;
    for (uint32_t s = 0; s < shard_count; ++s) {
        for (uint32_t v = 0; v < vnodes_per_shard && n < PHASE_RPC_MAX_VNODES; ++v) {
            uint64_t key = ((uint64_t)s << 32) | (uint64_t)v;
            ring->vnodes[n].key_hash = splitmix64(key);
            ring->vnodes[n].shard_id = s;
            ring->vnodes[n].reserved = 0;
            ++n;
        }
    }
    ring->count = n;
    qsort(ring->vnodes, n, sizeof(PhaseHashVnode), cmp_vnode);
}

uint32_t phase_hash_ring_route(const PhaseHashRing *ring, uint64_t key_hash) {
    if (!ring || ring->count == 0) return 0;
    uint32_t lo = 0, hi = ring->count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (ring->vnodes[mid].key_hash < key_hash) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == ring->count) lo = 0;
    return ring->vnodes[lo].shard_id;
}
