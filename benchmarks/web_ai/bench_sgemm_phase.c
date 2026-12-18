#define _POSIX_C_SOURCE 200809L
#include "phase_rt.h"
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

static int64_t checksum_f32(const float *C, size_t n) {
    int64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        acc += (int64_t)C[i] * (int64_t)((i % 13u) + 1u);
    }
    return acc;
}

static int64_t checksum_f64(const double *C, size_t n) {
    int64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        acc += (int64_t)C[i] * (int64_t)((i % 13u) + 1u);
    }
    return acc;
}

int main(int argc, char **argv) {
    const size_t N = 512u;
    const size_t NN = N * N;
    int mode = 0; /* 0 = sgemm (default), 1 = sgemm 1-thread, 2 = dgemm, 3 = dgemm 1-thread */
    int iters = 10;
    for (int a = 1; a < argc; ++a) {
        if (strcmp(argv[a], "--single-thread") == 0) mode = 1;
        else if (strcmp(argv[a], "--dgemm") == 0) mode = 2;
        else if (strcmp(argv[a], "--dgemm-1t") == 0) mode = 3;
        else if (strcmp(argv[a], "--iters") == 0 && a + 1 < argc) iters = atoi(argv[++a]);
    }

    if (mode == 2 || mode == 3) {
        double *A = (double *)aligned_alloc(64u, NN * sizeof(double));
        double *B = (double *)aligned_alloc(64u, NN * sizeof(double));
        double *C = (double *)aligned_alloc(64u, NN * sizeof(double));
        if (!A || !B || !C) return 1;
        for (size_t i = 0; i < N; ++i) {
            for (size_t k = 0; k < N; ++k) {
                A[i * N + k] = (double)((int)((i * 17u + k * 31u) % 7u) - 3);
                B[i * N + k] = (double)((int)((i * 23u + k * 13u) % 7u) - 3);
            }
        }
        if (mode == 3) phase_sme2_dgemm_range(A, B, C, N, N, N, 0u, N, NULL);
        else phase_sme2_dgemm(A, B, C, N, N, N);
        double t0 = now_ms();
        for (int r = 0; r < iters; ++r) {
            if (mode == 3) phase_sme2_dgemm_range(A, B, C, N, N, N, 0u, N, NULL);
            else phase_sme2_dgemm(A, B, C, N, N, N);
        }
        double t1 = now_ms();
        printf("%.4f %lld\n", (t1 - t0) / (double)iters, (long long)checksum_f64(C, NN));
        free(A);
        free(B);
        free(C);
        return 0;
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

    if (mode == 1) phase_sme2_sgemm_range(A, B, C, NULL, 0, N, N, N, 0u, N, NULL);
    else phase_sme2_sgemm(A, B, C, N, N, N);

    double t0 = now_ms();
    for (int r = 0; r < iters; ++r) {
        if (mode == 1) phase_sme2_sgemm_range(A, B, C, NULL, 0, N, N, N, 0u, N, NULL);
        else phase_sme2_sgemm(A, B, C, N, N, N);
    }
    double t1 = now_ms();
    printf("%.4f %lld\n", (t1 - t0) / (double)iters, (long long)checksum_f32(C, NN));
    free(A);
    free(B);
    free(C);
    return 0;
}
