#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "phase_sec_crypto.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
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
    /* 1. Constant-time compare, select, and zeroize */
    const uint8_t a[8] = {1,2,3,4,5,6,7,8};
    const uint8_t b[8] = {1,2,3,4,5,6,7,9};
    assert(phase_ct_eq(a, a, 8));
    assert(!phase_ct_eq(a, b, 8));
    assert(phase_ct_select_u64(1, 42, 99) == 42);
    assert(phase_ct_select_u64(0, 42, 99) == 99);
    uint8_t secret[16];
    memset(secret, 0xAA, sizeof(secret));
    phase_ct_zero(secret, sizeof(secret));
    for (size_t i = 0; i < sizeof(secret); ++i) assert(secret[i] == 0);

    /* 2. RFC 8439 Section 2.4.2 ChaCha20 test vector */
    uint8_t key[32];
    for (uint8_t i = 0; i < 32; ++i) key[i] = i;
    const uint8_t nonce[12] = {0,0,0,0,0,0,0,0x4a,0,0,0,0};
    const char *pt =
        "Ladies and Gentlemen of the class of '99: If I could offer you "
        "only one tip for the future, sunscreen would be it.";
    const uint8_t exp_first16[16] = {
        0x6e,0x2e,0x35,0x9a,0x25,0x68,0xf9,0x80,
        0x41,0xba,0x07,0x28,0xdd,0x0d,0x69,0x81
    };
    uint8_t ct[128], rt[128];
    size_t plen = strlen(pt);
    phase_chacha20_xor(key, nonce, 1u, (const uint8_t *)pt, ct, plen);
    assert(phase_ct_eq(ct, exp_first16, 16));
    phase_chacha20_xor(key, nonce, 1u, ct, rt, plen);
    assert(phase_ct_eq(rt, (const uint8_t *)pt, plen));

    /* ChaCha20 16 MiB throughput benchmark */
    const size_t BLEN = 16u * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)calloc(1u, BLEN);
    assert(buf != NULL);
    uint64_t t0 = now_ns();
    phase_chacha20_xor(key, nonce, 1u, buf, buf, BLEN);
    uint64_t dt = now_ns() - t0;
    double mb_s = ((double)BLEN / (1024.0 * 1024.0)) / ((double)dt / 1e9);
    uint8_t sink = buf[0] ^ buf[BLEN - 1u];
    free(buf);

    /* 3. Checked overflow & finite-float helpers */
    uint64_t out = 0;
    assert(phase_add_u64_checked(10, 20, &out) && out == 30);
    assert(!phase_add_u64_checked(UINT64_MAX, 1, &out));
    assert(phase_mul_u64_checked(10, 20, &out) && out == 200);
    assert(!phase_mul_u64_checked(UINT64_MAX, 2, &out));
    assert(phase_f32_finite_checked(3.14f));
    assert(!phase_f32_finite_checked(NAN));
    assert(!phase_f32_finite_checked(INFINITY));

    /* 4. Monotonically attenuating capability sandbox */
    const uint64_t scope = 0xCAFEBABE12345678ULL;
    phase_cap_token_t cap = phase_cap_mint(PHASE_CAP_READ | PHASE_CAP_FS_READ, scope);
    assert(phase_cap_check(&cap, PHASE_CAP_READ, scope));
    assert(!phase_cap_check(&cap, PHASE_CAP_WRITE, scope));
    assert(!phase_cap_check(&cap, PHASE_CAP_READ, scope + 1u));
    /* Attempt privilege escalation: must fail */
    assert(!phase_cap_attenuate(&cap, 0xFFu, PHASE_CAP_READ | PHASE_CAP_NET));
    /* Valid attenuation: drop FS_READ */
    assert(phase_cap_attenuate(&cap, PHASE_CAP_READ, PHASE_CAP_READ));
    assert(phase_cap_check(&cap, PHASE_CAP_READ, scope));
    assert(!phase_cap_check(&cap, PHASE_CAP_FS_READ, scope));

    printf("[PASS] ct_primitives: eq/select/zero=OK\n");
    printf("[PASS] chacha20_rfc8439: vector=EXACT rt=EXACT 16MiB=%.2f ms (%.1f MiB/s, sink=0x%02x)\n",
           (double)dt / 1e6, mb_s, (unsigned)sink);
    printf("[PASS] checked_proof_ops: add/mul_overflow=CAUGHT nan/inf=CAUGHT\n");
    printf("[PASS] cap_sandbox: 3/3 escalation/scope traps blocked, monotonic_attenuate=OK\n");
    return 0;
}
