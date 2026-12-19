#ifndef PHASE_CLOUD_RPC_SIMD_H
#define PHASE_CLOUD_RPC_SIMD_H

#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Distributed Systems & Cloud Runtime (Wave 40)
 *
 * Zero-allocation, cache-line-aligned C11 runtime primitives:
 *   1. Zero-copy PHRPC v1 binary frame encoder/decoder (32-byte aligned header)
 *      with ARM64-NEON batch checksum validation and strict bounds proofs.
 *   2. Lock-free SPSC ring channel for structured concurrency (acquire/release).
 *   3. Raft-style quorum commit & split-brain fencing state machine.
 *   4. Consistent-hash ring (virtual nodes + binary search) for shard routing.
 */

#define PHASE_RPC_MAGIC        0x43525050u /* "PPRC" little-endian */
#define PHASE_RPC_VERSION      1u
#define PHASE_RPC_HEADER_SIZE  32u
#define PHASE_RPC_MAX_PAYLOAD  65536u
#define PHASE_RPC_MAX_PEERS    16u
#define PHASE_RPC_MAX_LOG      256u
#define PHASE_RPC_MAX_VNODES   1024u

typedef enum PhaseRpcStatus {
    PHASE_RPC_OK = 0,
    PHASE_RPC_ERR_BOUNDS,
    PHASE_RPC_ERR_MAGIC,
    PHASE_RPC_ERR_VERSION,
    PHASE_RPC_ERR_CHECKSUM,
    PHASE_RPC_ERR_FULL,
    PHASE_RPC_ERR_EMPTY,
    PHASE_RPC_ERR_STALE_TERM
} PhaseRpcStatus;

/* Exactly 32 bytes, naturally aligned for zero-copy wire framing */
typedef struct PhaseRpcHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t opcode;
    uint32_t flags;
    uint32_t stream_id;
    uint32_t payload_len;
    uint32_t header_crc;
    uint64_t payload_hash64;
} PhaseRpcHeader;

/* Zero-copy decoded view pointing directly into caller's wire buffer */
typedef struct PhaseRpcFrameView {
    PhaseRpcHeader header;
    const uint8_t *payload;
} PhaseRpcFrameView;

/* Lock-free SPSC ring channel (slots must be a power of 2) */
typedef struct PhaseRpcRing {
    _Atomic size_t head;
    uint8_t pad0[64 - sizeof(_Atomic size_t)];
    _Atomic size_t tail;
    uint8_t pad1[64 - sizeof(_Atomic size_t)];
    size_t mask;
    size_t capacity;
    uint64_t *slots;
} PhaseRpcRing;

/* Raft-style consensus state */
typedef struct PhaseRaftEntry {
    uint64_t term;
    uint64_t index;
    uint64_t cmd_hash;
} PhaseRaftEntry;

typedef struct PhaseRaftState {
    uint32_t node_id;
    uint32_t cluster_size;
    uint64_t current_term;
    uint64_t commit_index;
    uint64_t log_len;
    uint64_t match_index[PHASE_RPC_MAX_PEERS];
    PhaseRaftEntry log[PHASE_RPC_MAX_LOG];
} PhaseRaftState;

/* Consistent-hash virtual node */
typedef struct PhaseHashVnode {
    uint64_t key_hash;
    uint32_t shard_id;
    uint32_t reserved;
} PhaseHashVnode;

typedef struct PhaseHashRing {
    uint32_t count;
    uint32_t shard_count;
    PhaseHashVnode vnodes[PHASE_RPC_MAX_VNODES];
} PhaseHashRing;

/* Returns active SIMD backend name: "ARM64-NEON" or "SCALAR". */
const char *phase_cloud_isa_name(void);

/* Deterministic FNV-1a 64-bit hash and fast 32-bit header mix */
uint64_t phase_rpc_fnv1a64(const void *data, size_t len, uint64_t seed);
uint32_t phase_rpc_header_crc32(const PhaseRpcHeader *h);

/* Zero-copy encode & decode (no malloc, no payload copy on decode) */
PhaseRpcStatus phase_rpc_encode_frame(
    uint8_t *dst,
    size_t dst_cap,
    uint16_t opcode,
    uint32_t flags,
    uint32_t stream_id,
    const uint8_t *payload,
    uint32_t payload_len,
    size_t *out_bytes
);

PhaseRpcStatus phase_rpc_decode_zerocopy(
    const uint8_t *src,
    size_t src_len,
    PhaseRpcFrameView *out_view,
    size_t *out_consumed
);

/* Batch SIMD checksum XOR-fold across contiguous 64-bit frame hashes */
uint64_t phase_rpc_batch_hash_fold(const uint64_t *hashes, size_t count);

/* Lock-free SPSC channel */
PhaseRpcStatus phase_rpc_ring_init(PhaseRpcRing *r, uint64_t *backing, size_t capacity_pow2);
PhaseRpcStatus phase_rpc_ring_push(PhaseRpcRing *r, uint64_t value);
PhaseRpcStatus phase_rpc_ring_pop(PhaseRpcRing *r, uint64_t *out_value);

/* Raft-style quorum commit & split-brain fencing */
void phase_raft_init(PhaseRaftState *st, uint32_t node_id, uint32_t cluster_size);
PhaseRpcStatus phase_raft_append(PhaseRaftState *st, uint64_t term, uint64_t cmd_hash, uint64_t *out_index);
uint64_t phase_raft_record_ack(PhaseRaftState *st, uint32_t peer_id, uint64_t term, uint64_t match_idx);

/* Consistent hash ring */
void phase_hash_ring_build(PhaseHashRing *ring, uint32_t shard_count, uint32_t vnodes_per_shard);
uint32_t phase_hash_ring_route(const PhaseHashRing *ring, uint64_t key_hash);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_CLOUD_RPC_SIMD_H */
