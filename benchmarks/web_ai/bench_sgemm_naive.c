#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void naive_c_sgemm(const float *A, const float *B, float *C, size_t N) {
    memset(C, 0, N * N * sizeof(float));
    for (size_t i = 0; i < N; ++i) {
        float *ci = C + i * N;
        const float *ai = A + i * N;
        for (size_t k = 0; k < N; ++k) {
            float aik = ai[k];
            const float *bk = B + k * N;
            for (size_t j = 0; j < N; ++j) {
                ci[j] += aik * bk[j];
            }
        }
    }
}

int main(int argc, char **argv) {
    const size_t N = 512u;
    const size_t NN = N * N;
    int iters = 10;
    for (int a = 1; a < argc; ++a) {
        if (strcmp(argv[a], "--iters") == 0 && a + 1 < argc) iters = atoi(argv[++a]);
    }

    float *A = (float *)aligned_alloc(64u, NN * sizeof(float));
    float *B = (float *)aligned_alloc(64u, NN * sizeof(float));
    float *C = (float *)aligned_alloc(64u, NN * sizeof(float));
    if (!A || !B || !C) return 1;
    for (size_t i = 0; i < N; ++i) {
        for (size_t k = 0; k < N; ++k) {
            A[i * N + k] = (float)((int)((i * 17u + k * 31u) % 7u) - 3);
            B[i * N + k] = (float)((int)((i * 23u + k * 13u) % 7u) - 3);
        }
    }

    naive_c_sgemm(A, B, C, N);
    double t0 = now_ms();
    for (int r = 0; r < iters; ++r) {
        naive_c_sgemm(A, B, C, N);
    }
    double t1 = now_ms();

    int64_t acc = 0;
    for (size_t i = 0; i < NN; ++i) {
        acc += (int64_t)C[i] * (int64_t)((i % 13u) + 1u);
    }
    printf("%.4f %lld\n", (t1 - t0) / (double)iters, (long long)acc);
    free(A);
    free(B);
    free(C);
    return 0;
}
