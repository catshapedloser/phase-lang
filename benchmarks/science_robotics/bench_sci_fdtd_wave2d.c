#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define W 256
#define H 256
#define N (W * H)
#define STEPS 80

static void init_medium(double *c2) {
    for (size_t y = 0; y < H; y++) {
        size_t row = y * W;
        int64_t dy = (int64_t)y - 128;
        int64_t dy2 = dy * dy;
        double base = (y < 88) ? 0.15 : ((y < 176) ? 0.19 : 0.13);
        for (size_t x = 0; x < W; x++) {
            int64_t dx = (int64_t)x - 128;
            int64_t r2 = dx * dx + dy2;
            c2[row + x] = (r2 <= 676) ? 0.22 : base;
        }
    }
}

static void fdtd_step(const double *u_prev, const double *u_curr, double *u_next, const double *c2) {
    for (size_t idx = 0; idx < N; idx++) {
        size_t y = idx >> 8;
        size_t x = idx & 255;
        if (y >= 1 && y < 255 && x >= 1 && x < 255) {
            double center = u_curr[idx];
            double lap = u_curr[idx - 1] + u_curr[idx + 1] + u_curr[idx - 256] + u_curr[idx + 256] - 4.0 * center;
            double damp = (y < 8 || y >= 248 || x < 8 || x >= 248) ? 0.996 : 1.0;
            u_next[idx] = damp * (2.0 * center - u_prev[idx] + c2[idx] * lap);
        } else {
            u_next[idx] = 0.0;
        }
    }
}

static int64_t checksum_field(const double *u) {
    int64_t sum = 0;
    for (size_t idx = 0; idx < N; idx++) {
        int64_t q = (int64_t)(u[idx] * 1000000.0);
        int64_t w = (int64_t)((idx % 131) + 1);
        sum += q * w;
    }
    return sum;
}

int main(void) {
    double *u0 = (double *)calloc(N, sizeof(double));
    double *u1 = (double *)calloc(N, sizeof(double));
    double *u2 = (double *)calloc(N, sizeof(double));
    double *c2 = (double *)malloc(N * sizeof(double));
    if (!u0 || !u1 || !u2 || !c2) {
        free(u0);
        free(u1);
        free(u2);
        free(c2);
        return 1;
    }

    init_medium(c2);

    const size_t src1 = 100 * W + 100;
    const size_t src2 = 100 * W + 156;

    for (size_t t = 0; t < STEPS; t++) {
        double d = ((double)t - 12.0) * 0.22;
        double a = d * d;
        double amp = (1.0 - 2.0 * a) / (1.0 + a * a * 2.5);
        size_t phase = t % 3;
        if (phase == 0) {
            u1[src1] += amp;
            u1[src2] += amp;
            fdtd_step(u0, u1, u2, c2);
        } else if (phase == 1) {
            u2[src1] += amp;
            u2[src2] += amp;
            fdtd_step(u1, u2, u0, c2);
        } else {
            u0[src1] += amp;
            u0[src2] += amp;
            fdtd_step(u2, u0, u1, c2);
        }
    }

    size_t last = (STEPS - 1) % 3;
    const double *final_u = (last == 0) ? u2 : ((last == 1) ? u0 : u1);
    int64_t ck = checksum_field(final_u);
    printf("%lld\n", (long long)ck);

    free(u0);
    free(u1);
    free(u2);
    free(c2);
    return 0;
}
