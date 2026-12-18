#include <stdio.h>
#include <stdlib.h>

static double dot(const double *restrict a, const double *restrict b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

int main(void) {
    size_t n = 16000000;
    double *a = malloc(n * sizeof(double));
    double *b = malloc(n * sizeof(double));
    for (size_t i = 0; i < n; i++) {
        a[i] = (double)(i % 97) * 0.01;
        b[i] = (double)(i % 89) * 0.01;
    }
    printf("%lld\n", (long long)dot(a, b, n));
    free(a); free(b);
    return 0;
}
