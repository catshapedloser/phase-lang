#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t n = 16000000;
    double * restrict x = (double *)malloc(n * sizeof(double));
    double * restrict y = (double *)malloc(n * sizeof(double));
    if (!x || !y) return 1;

    for (size_t i = 0; i < n; ++i) {
        int64_t phase = (int64_t)i % 256;
        double v = 0.05;
        if (phase == 40) v = 0.25;
        else if (phase == 100) v = -0.35;
        else if (phase == 102) v = 1.85;
        else if (phase == 104) v = -0.55;
        else if (phase == 150) v = 0.40;
        else v = 0.02 * ((double)(phase % 17) - 8.0);
        x[i] = v;
    }

    const size_t n_end = n - 8;
    for (size_t i = 8; i < n_end; ++i) {
        double s0 = 0.015 * (x[i - 8] + x[i + 8]) + 0.025 * (x[i - 7] + x[i + 7]);
        double s1 = 0.040 * (x[i - 6] + x[i + 6]) + 0.055 * (x[i - 5] + x[i + 5]);
        double s2 = 0.070 * (x[i - 4] + x[i + 4]) + 0.085 * (x[i - 3] + x[i + 3]);
        double s3 = 0.095 * (x[i - 2] + x[i + 2]) + 0.105 * (x[i - 1] + x[i + 1]);
        y[i] = (s0 + s1) + (s2 + s3) + 0.120 * x[i];
    }

    int64_t chk = 0;
    for (size_t k = 8; k < n_end; k += 1000) {
        chk += (int64_t)(y[k] * 1000.0);
    }
    printf("%lld\n", (long long)chk);
    free(x);
    free(y);
    return 0;
}
