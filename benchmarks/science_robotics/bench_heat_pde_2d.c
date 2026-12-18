#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t w = 1024, h = 1024, total = w * h, steps = 40;
    const double alpha = 0.2;
    double * restrict u0 = (double *)malloc(total * sizeof(double));
    double * restrict u1 = (double *)malloc(total * sizeof(double));
    if (!u0 || !u1) return 1;

    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            double v = 0.0;
            if (y == 0 || x == 0) v = 100.0;
            else if (y > 400 && y < 624 && x > 400 && x < 624) v = 500.0;
            else v = (double)((x + y) % 64);
            u0[y * w + x] = v;
            u1[y * w + x] = v;
        }
    }

    for (size_t s = 0; s < steps; ++s) {
        double * restrict src = ((s & 1) == 0) ? u0 : u1;
        double * restrict dst = ((s & 1) == 0) ? u1 : u0;
        for (size_t y = 1; y + 1 < h; ++y) {
            for (size_t x = 1; x + 1 < w; ++x) {
                double c = src[y * w + x];
                double lap = src[y * w + (x - 1)]
                    + src[y * w + (x + 1)]
                    + src[(y - 1) * w + x]
                    + src[(y + 1) * w + x]
                    - 4.0 * c;
                dst[y * w + x] = c + alpha * lap;
            }
        }
    }

    int64_t chk = 0;
    for (size_t i = 0; i < total; i += 997) {
        chk += (int64_t)(u0[i] * 1000.0);
    }
    printf("%lld\n", (long long)chk);
    free(u1);
    free(u0);
    return 0;
}
