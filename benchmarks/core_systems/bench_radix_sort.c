#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_KEYS 2000000u
#define SEED_U32 2654435769u

static void fill_xorshift32(uint32_t *restrict arr, size_t n, uint32_t seed) {
    uint32_t state = seed;
    for (size_t i = 0; i < n; i++) {
        state ^= state << 13u;
        state ^= state >> 17u;
        state ^= state << 5u;
        arr[i] = state;
    }
}

static void radix_pass(
    const uint32_t *restrict src,
    uint32_t *restrict dst,
    uint32_t *restrict counts,
    size_t n,
    uint32_t shift
) {
    memset(counts, 0, 256u * sizeof(uint32_t));
    for (size_t i = 0; i < n; i++) {
        uint32_t bucket = (src[i] >> shift) & 255u;
        counts[bucket] += 1u;
    }
    uint32_t total = 0u;
    for (size_t b = 0; b < 256u; b++) {
        uint32_t c = counts[b];
        counts[b] = total;
        total += c;
    }
    for (size_t i = 0; i < n; i++) {
        uint32_t v = src[i];
        uint32_t bucket = (v >> shift) & 255u;
        uint32_t pos = counts[bucket];
        counts[bucket] = pos + 1u;
        dst[pos] = v;
    }
}

static int64_t verify_sorted(const uint32_t *restrict arr, size_t n) {
    int64_t ok = 1;
    uint32_t prev = 0u;
    for (size_t i = 0; i < n; i++) {
        uint32_t cur = arr[i];
        if (i > 0 && cur < prev) {
            ok = 0;
        }
        prev = cur;
    }
    return ok;
}

static int64_t weighted_checksum(const uint32_t *restrict arr, size_t n) {
    uint64_t acc = 0u;
    for (size_t i = 0; i < n; i++) {
        acc += (uint64_t)(i + 1u) * (uint64_t)arr[i];
    }
    return (int64_t)acc;
}

int main(void) {
    uint32_t *src = (uint32_t *)malloc((size_t)N_KEYS * sizeof(uint32_t));
    uint32_t *dst = (uint32_t *)malloc((size_t)N_KEYS * sizeof(uint32_t));
    uint32_t counts[256];
    if (!src || !dst) {
        free(src);
        free(dst);
        return 1;
    }

    fill_xorshift32(src, N_KEYS, SEED_U32);

    radix_pass(src, dst, counts, N_KEYS, 0u);
    radix_pass(dst, src, counts, N_KEYS, 8u);
    radix_pass(src, dst, counts, N_KEYS, 16u);
    radix_pass(dst, src, counts, N_KEYS, 24u);

    int64_t sorted = verify_sorted(src, N_KEYS);
    int64_t checksum = weighted_checksum(src, N_KEYS);

    printf("sorted=%lld\n%lld\n", (long long)sorted, (long long)checksum);

    free(src);
    free(dst);
    return 0;
}
