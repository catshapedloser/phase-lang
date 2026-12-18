#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline double fast_sin(double x) {
    double x2 = x * x;
    return x * (1.0 - x2 * (0.16666666666666666 - x2 * 0.008333333333333333));
}

static inline double fast_cos(double x) {
    double x2 = x * x;
    return 1.0 - x2 * (0.5 - x2 * 0.041666666666666664);
}

int main(void) {
    const size_t n = 2000000;
    double * restrict out_x = (double *)malloc(n * sizeof(double));
    double * restrict out_y = (double *)malloc(n * sizeof(double));
    double * restrict out_z = (double *)malloc(n * sizeof(double));
    if (!out_x || !out_y || !out_z) return 1;

    for (size_t i = 0; i < n; ++i) {
        double base = ((double)(i % 1000) * 0.001) - 0.5;
        double q1 = base;
        double q2 = base * 0.8 + 0.1;
        double q3 = base * 0.6 - 0.2;
        double q4 = base * 0.5 + 0.15;
        double q5 = base * 0.4 - 0.1;
        double q6 = base * 0.3 + 0.05;

        double c1 = fast_cos(q1), s1 = fast_sin(q1);
        double c2 = fast_cos(q2), s2 = fast_sin(q2);
        double c23 = fast_cos(q2 + q3), s23 = fast_sin(q2 + q3);
        double c4 = fast_cos(q4), s4 = fast_sin(q4);
        double c5 = fast_cos(q5), s5 = fast_sin(q5);
        double c6 = fast_cos(q6);

        double r_arm = 0.425 * c2 + 0.392 * c23 + 0.094 * (c23 * c5 - s23 * s5 * c4);
        double z_arm = 0.089 + 0.425 * s2 + 0.392 * s23 + 0.094 * (s23 * c5 + c23 * s5 * c4);
        double wrist_lat = 0.109 + 0.082 * s4 * s5 + 0.015 * c6;

        out_x[i] = c1 * r_arm - s1 * wrist_lat;
        out_y[i] = s1 * r_arm + c1 * wrist_lat;
        out_z[i] = z_arm;
    }

    int64_t chk = 0;
    for (size_t k = 0; k < n; k += 500) {
        chk += (int64_t)((out_x[k] + out_y[k] + out_z[k]) * 10000.0);
    }
    printf("%lld\n", (long long)chk);
    free(out_x);
    free(out_y);
    free(out_z);
    return 0;
}
