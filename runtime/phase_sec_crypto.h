#ifndef PHASE_SEC_CRYPTO_H
#define PHASE_SEC_CRYPTO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Security, Constant-Time Crypto & Capability Sandbox Runtime
 *
 * Pure C11, zero external dependencies, zero dynamic allocation.
 *   1. Constant-time byte compare, conditional select, and secure zeroize
 *   2. RFC 8439 ChaCha20 stream cipher (branchless ARX)
 *   3. Checked overflow / finite-float proof-boundary helpers
 *   4. Monotonically attenuating capability-token sandbox
 */

enum {
    PHASE_CAP_READ     = 1u << 0,
    PHASE_CAP_WRITE    = 1u << 1,
    PHASE_CAP_EXEC     = 1u << 2,
    PHASE_CAP_FS_READ  = 1u << 3,
    PHASE_CAP_FS_WRITE = 1u << 4,
    PHASE_CAP_NET      = 1u << 5
};

typedef struct phase_cap_token {
    uint32_t rights;
    uint32_t generation;
    uint64_t scope_hash;
} phase_cap_token_t;

/* 1. Constant-time helpers */
bool     phase_ct_eq(const uint8_t *a, const uint8_t *b, size_t n);
uint64_t phase_ct_select_u64(uint64_t cond_nonzero, uint64_t a, uint64_t b);
void     phase_ct_zero(void *buf, size_t n);

/* 2. RFC 8439 ChaCha20 (32-byte key, 12-byte nonce, 32-bit block counter) */
void phase_chacha20_xor(
    const uint8_t key[32],
    const uint8_t nonce[12],
    uint32_t counter,
    const uint8_t *in,
    uint8_t *out,
    size_t len
);

/* 3. Checked arithmetic & finite-float helpers */
bool phase_add_u64_checked(uint64_t a, uint64_t b, uint64_t *out);
bool phase_mul_u64_checked(uint64_t a, uint64_t b, uint64_t *out);
bool phase_f32_finite_checked(float v);

/* 4. Monotonically attenuating capability sandbox */
phase_cap_token_t phase_cap_mint(uint32_t rights, uint64_t scope_hash);
bool phase_cap_attenuate(phase_cap_token_t *cap, uint32_t drop_or_mask, uint32_t requested_rights);
bool phase_cap_check(const phase_cap_token_t *cap, uint32_t required_rights, uint64_t scope_hash);


/* 5. RFC 8439 Poly1305 one-time MAC (32-byte key, branchless 26-bit limb radix, zero alloc) */
void phase_poly1305_mac(
    const uint8_t key[32],
    const uint8_t *msg,
    size_t len,
    uint8_t tag[16]
);


/* 6. RFC 8439 AEAD ChaCha20-Poly1305 (zero alloc, CT tag verify, zeroize on fail) */
void phase_aead_chacha20_poly1305_seal(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t *aad, size_t aad_len,
    const uint8_t *pt, size_t pt_len,
    uint8_t *ct,
    uint8_t tag[16]
);
bool phase_aead_chacha20_poly1305_open(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t *aad, size_t aad_len,
    const uint8_t *ct, size_t ct_len,
    const uint8_t tag[16],
    uint8_t *pt_out
);


/* 7. Checked u64 subtraction & constant-time all-zero check (zero alloc, branchless). */
bool phase_sub_u64_checked(uint64_t a, uint64_t b, uint64_t *out);
bool phase_ct_is_zero_bytes(const uint8_t *buf, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_SEC_CRYPTO_H */
