// Phase v2.5B Flagship Demo 6C — Original Legacy C Binary Batch Benchmark Driver
// Links directly against `legacy_crypto.o` compiled with `clang -O2 -mcpu=native -c legacy_crypto.c`.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern uint32_t legacy_chacha_digest(uint32_t a, uint32_t b, uint32_t c, uint32_t d);
extern uint32_t legacy_dsp_crc_filter(uint32_t sample, uint32_t state, uint32_t coeff);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_f64(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(void) {
    const size_t N = 4000000u;
    const int warmup = 3;
    const int reps = 7;
    uint32_t *out = (uint32_t *)malloc(N * sizeof(uint32_t));
    if (!out) return 1;
    double times[7];
    uint64_t chk = 0;

    for (int r = -warmup; r < reps; ++r) {
        double t0 = now_ms();
        for (size_t i = 0; i < N; ++i) {
            uint32_t iu = (uint32_t)i;
            uint32_t h = legacy_chacha_digest(
                iu * 0x9e3779b1u + 1u,
                iu * 0x85ebca77u + 3u,
                iu * 0xc2b2ae3du + 5u,
                iu * 0x27d4eb2fu + 7u
            );
            uint32_t s = legacy_dsp_crc_filter(h, iu ^ 0xa5a55a5au, 0x04c11db7u + (iu & 255u));
            out[i] = h ^ s;
        }
        double t1 = now_ms();
        if (r >= 0) times[r] = t1 - t0;
        if (r == reps - 1) {
            uint64_t fnv = 0xcbf29ce484222325ULL;
            for (size_t i = 0; i < N; ++i) {
                fnv = (fnv ^ (uint64_t)out[i]) * 0x00000100000001b3ULL;
            }
            chk = fnv;
        }
    }
    qsort(times, (size_t)reps, sizeof(double), cmp_f64);
    printf("LEGACY_O2_MS %.4f\n", times[reps / 2]);
    printf("LEGACY_O2_MIN_MS %.4f\n", times[0]);
    printf("LEGACY_O2_CHECKSUM 0x%016llx\n", (unsigned long long)chk);
    free(out);
    return 0;
}
