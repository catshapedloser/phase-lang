#define _POSIX_C_SOURCE 200809L
/* Exact pre-optimization portable Linux x86_64 baseline from runtime/phase_sme2.c
 * (naive i-p-j loop without cache blocking or restrict pointers). */
#include <stddef.h>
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

static void before_sgemm_range(
    const float *A,
    const float *B,
    float *C,
    const float *bias,
    int apply_relu,
    size_t M,
    size_t N,
    size_t K,
    size_t m_start,
    size_t m_end
) {
    if (m_start >= m_end || m_end > M || N == 0u) return;
    for (size_t i = m_start; i < m_end; ++i) {
        float *ci = C + i * N;
        if (bias != NULL) {
            memcpy(ci, bias, N * sizeof(float));
        } else {
            memset(ci, 0, N * sizeof(float));
        }
        const float *ai = A + i * K;
        for (size_t p = 0u; p < K; ++p) {
            float aip = ai[p];
            const float *bp = B + p * N;
            for (size_t j = 0u; j < N; ++j) {
                ci[j] += aip * bp[j];
            }
        }
        if (apply_relu) {
            for (size_t j = 0u; j < N; ++j) {
                if (ci[j] < 0.0f) ci[j] = 0.0f;
            }
        }
    }
}

static void before_dgemm_range(
    const double *A,
    const double *B,
    double *C,
    size_t M,
    size_t N,
    size_t K,
    size_t m_start,
    size_t m_end
) {
    if (m_start >= m_end || m_end > M || N == 0u) return;
    for (size_t i = m_start; i < m_end; ++i) {
        double *ci = C + i * N;
        memset(ci, 0, N * sizeof(double));
        const double *ai = A + i * K;
        for (size_t p = 0u; p < K; ++p) {
            double aip = ai[p];
            const double *bp = B + p * N;
            for (size_t j = 0u; j < N; ++j) {
                ci[j] += aip * bp[j];
            }
        }
    }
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
    int is_dgemm = 0;
    int iters = 10;
    for (int a = 1; a < argc; ++a) {
        if (strcmp(argv[a], "--dgemm") == 0) is_dgemm = 1;
        else if (strcmp(argv[a], "--iters") == 0 && a + 1 < argc) iters = atoi(argv[++a]);
    }

    if (is_dgemm) {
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
        before_dgemm_range(A, B, C, N, N, N, 0u, N);
        double t0 = now_ms();
        for (int r = 0; r < iters; ++r) {
            before_dgemm_range(A, B, C, N, N, N, 0u, N);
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
    before_sgemm_range(A, B, C, NULL, 0, N, N, N, 0u, N);
    double t0 = now_ms();
    for (int r = 0; r < iters; ++r) {
        before_sgemm_range(A, B, C, NULL, 0, N, N, N, 0u, N);
    }
    double t1 = now_ms();
    printf("%.4f %lld\n", (t1 - t0) / (double)iters, (long long)checksum_f32(C, NN));
    free(A);
    free(B);
    free(C);
    return 0;
}
