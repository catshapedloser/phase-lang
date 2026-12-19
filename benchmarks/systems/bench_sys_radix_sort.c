#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define N 2000000u
#define BUCKETS 256u

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void fill_xorshift32(uint32_t * __restrict arr, uint32_t seed) {
    uint32_t x = seed;
    for (size_t i = 0; i < N; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        arr[i] = x;
    }
}

static void radix_pass(
    const uint32_t * __restrict src,
    uint32_t * __restrict dst,
    uint32_t * __restrict counts,
    uint32_t shift
) {
    for (size_t b = 0; b < BUCKETS; b++) {
        counts[b] = 0u;
    }
    for (size_t i = 0; i < N; i++) {
        counts[(src[i] >> shift) & 0xffu]++;
    }
    uint32_t total = 0u;
    for (size_t b = 0; b < BUCKETS; b++) {
        uint32_t c = counts[b];
        counts[b] = total;
        total += c;
    }
    for (size_t i = 0; i < N; i++) {
        uint32_t v = src[i];
        uint32_t bucket = (v >> shift) & 0xffu;
        uint32_t pos = counts[bucket];
        counts[bucket] = pos + 1u;
        dst[pos] = v;
    }
}

static int verify_sorted(const uint32_t * __restrict arr) {
    int ok = 1;
    uint32_t prev = arr[0];
    for (size_t i = 1; i < N; i++) {
        uint32_t cur = arr[i];
        if (cur < prev) {
            ok = 0;
        }
        prev = cur;
    }
    return ok;
}

static int64_t compute_checksum(const uint32_t * __restrict arr) {
    int64_t chk = 0;
    for (size_t i = 0; i < N; i += 1000) {
        chk = (chk * 31 + (int64_t)arr[i]) & 0x7fffffff;
    }
    chk = (chk * 31 + (int64_t)arr[0]) & 0x7fffffff;
    chk = (chk * 31 + (int64_t)arr[N - 1]) & 0x7fffffff;
    return chk;
}

int main(void) {
    uint32_t *src = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *dst = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t counts[BUCKETS];
    if (!src || !dst) {
        free(src);
        free(dst);
        return 1;
    }

    fill_xorshift32(src, 0x12345678u);

    double t0 = now_ms();
    radix_pass(src, dst, counts, 0u);
    radix_pass(dst, src, counts, 8u);
    radix_pass(src, dst, counts, 16u);
    radix_pass(dst, src, counts, 24u);
    double ms = now_ms() - t0;

    int sorted = verify_sorted(src);
    int64_t chk = compute_checksum(src);
    printf("checksum=%lld sorted=%d ms=%.3f\n", (long long)chk, sorted, ms);

    free(src);
    free(dst);
    return 0;
}
