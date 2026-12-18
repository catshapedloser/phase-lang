#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static void matmul(const float *restrict a, const float *restrict b, float *restrict c, size_t m, size_t n, size_t k) {
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            float acc = 0.0f;
            for (size_t p = 0; p < k; p++) {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
}

int main(void) {
    size_t n = 384;
    float *a = malloc(n * n * sizeof(float));
    float *b = malloc(n * n * sizeof(float));
    float *c = malloc(n * n * sizeof(float));
    for (size_t i = 0; i < n * n; i++) {
        a[i] = (float)(i % 17) * 0.0625f;
        b[i] = (float)(i % 13) * 0.0625f;
        c[i] = 0.0f;
    }
    matmul(a, b, c, n, n, n);
    double sum = 0.0;
    for (size_t i = 0; i < n * n; i++) sum += (double)c[i];
    printf("%lld\n", (long long)sum);
    free(a); free(b); free(c);
    return 0;
}
