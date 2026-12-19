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
    {
        /* RFC 8439 Section 2.5.2 Poly1305 test vector + 16 MiB throughput bench */
        static const uint8_t key[32] = {
            0x85, 0xd6, 0xbe, 0x78, 0x57, 0x55, 0x6d, 0x33,
            0x7f, 0x44, 0x52, 0xfe, 0x42, 0xd5, 0x06, 0xa8,
            0x01, 0x03, 0x80, 0x8a, 0xfb, 0x0d, 0xb2, 0xfd,
            0x4a, 0xbf, 0xf6, 0xaf, 0x41, 0x49, 0xf5, 0x1b
        };
        static const char msg[] = "Cryptographic Forum Research Group";
        static const uint8_t expected[16] = {
            0xa8, 0x06, 0x1d, 0xc1, 0x30, 0x51, 0x36, 0xc6,
            0xc2, 0x2b, 0x8b, 0xaf, 0x0c, 0x01, 0x27, 0xa9
        };
        uint8_t tag[16];
        phase_poly1305_mac(key, (const uint8_t *)msg, sizeof(msg) - 1u, tag);
        assert(phase_ct_eq(tag, expected, 16u));

        /* 1-bit tamper must fail constant-time compare */
        uint8_t tampered[16];
        memcpy(tampered, tag, 16u);
        tampered[7] ^= 0x01u;
        assert(!phase_ct_eq(tampered, expected, 16u));

        /* 16 MiB throughput benchmark */
        static uint8_t big_buf[16u * 1024u * 1024u];
        big_buf[0] = 0x5a;
        struct timespec pt0, pt1;
        clock_gettime(CLOCK_MONOTONIC, &pt0);
        phase_poly1305_mac(key, big_buf, sizeof(big_buf), tag);
        clock_gettime(CLOCK_MONOTONIC, &pt1);
        double pms = (double)(pt1.tv_sec - pt0.tv_sec) * 1e3 + (double)(pt1.tv_nsec - pt0.tv_nsec) * 1e-6;
        double mibs = (16.0) / (pms * 1e-3);
        printf("[PASS] poly1305_rfc8439: vector=EXACT tamper=REJECTED 16MiB=%.2f ms (%.1f MiB/s, tag0=0x%02x)\n",
               pms, mibs, tag[0]);
    }
    {
        /* RFC 8439 Section 2.8.2 AEAD ChaCha20-Poly1305 test vector + tamper rejection */
        const uint8_t key[32] = {
            0x80,0x81,0x82,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8a,0x8b,0x8c,0x8d,0x8e,0x8f,
            0x90,0x91,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0x9b,0x9c,0x9d,0x9e,0x9f
        };
        const uint8_t nonce[12] = {
            0x07,0x00,0x00,0x00,0x40,0x41,0x42,0x43,0x44,0x45,0x46,0x47
        };
        const uint8_t aad[12] = {
            0x50,0x51,0x52,0x53,0xc0,0xc1,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7
        };
        const char *msg =
            "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        const size_t mlen = strlen(msg);
        const uint8_t exp_tag[16] = {
            0x1a,0xe1,0x0b,0x59,0x4f,0x09,0xe2,0x6a,0x7e,0x90,0x2e,0xcb,0xd0,0x60,0x06,0x91
        };
        uint8_t ct[128], dec[128], tag[16];
        phase_aead_chacha20_poly1305_seal(key, nonce, aad, sizeof(aad), (const uint8_t *)msg, mlen, ct, tag);
        assert(memcmp(tag, exp_tag, 16u) == 0);
        assert(phase_aead_chacha20_poly1305_open(key, nonce, aad, sizeof(aad), ct, mlen, tag, dec));
        assert(memcmp(dec, msg, mlen) == 0);
        /* 1-bit tamper on AAD, CT, and TAG must ALL fail and zeroize dec */
        uint8_t bad_aad[12]; memcpy(bad_aad, aad, 12u); bad_aad[0] ^= 1u;
        assert(!phase_aead_chacha20_poly1305_open(key, nonce, bad_aad, sizeof(bad_aad), ct, mlen, tag, dec));
        uint8_t bad_ct[128]; memcpy(bad_ct, ct, mlen); bad_ct[0] ^= 1u;
        assert(!phase_aead_chacha20_poly1305_open(key, nonce, aad, sizeof(aad), bad_ct, mlen, tag, dec));
        uint8_t bad_tag[16]; memcpy(bad_tag, tag, 16u); bad_tag[15] ^= 1u;
        assert(!phase_aead_chacha20_poly1305_open(key, nonce, aad, sizeof(aad), ct, mlen, bad_tag, dec));
        uint8_t z = 0u;
        for (size_t i = 0u; i < mlen; ++i) z |= dec[i];
        assert(z == 0u);
        printf("[PASS] aead_chacha20_poly1305_rfc8439: vector=EXACT rt=EXACT tamper=3/3_REJECTED zeroize_on_fail=OK\n");
    }
    {
        /* 7. phase_sub_u64_checked & phase_ct_is_zero_bytes */
        uint64_t res = 0ULL;
        assert(phase_sub_u64_checked(100ULL, 42ULL, &res) && res == 58ULL);
        assert(phase_sub_u64_checked(UINT64_MAX, UINT64_MAX, &res) && res == 0ULL);
        assert(!phase_sub_u64_checked(41ULL, 42ULL, &res));
        assert(!phase_sub_u64_checked(0ULL, 1ULL, &res));
        assert(!phase_sub_u64_checked(10ULL, 5ULL, NULL));
        uint8_t secret[32];
        memset(secret, 0xA5, sizeof(secret));
        assert(!phase_ct_is_zero_bytes(secret, sizeof(secret)));
        phase_ct_zero(secret, sizeof(secret));
        assert(phase_ct_is_zero_bytes(secret, sizeof(secret)));
        secret[31] = 0x01u;
        assert(!phase_ct_is_zero_bytes(secret, sizeof(secret)));
        assert(phase_ct_is_zero_bytes(NULL, 0u));
        assert(!phase_ct_is_zero_bytes(NULL, 1u));
        printf("[PASS] sec_sub_checked_and_ct_zero_check: 10/10 OK\n");
    }
    return 0;
}
