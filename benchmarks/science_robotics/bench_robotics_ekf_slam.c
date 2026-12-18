#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t n = 2048;
    const size_t steps = 64;
    const double dt = 0.05;
    const double q_pos = 0.0025;
    const double q_th = 0.001;
    const double r_noise = 0.04;
    const double b_noise = 0.02;
    const double lm_gain = 0.06;

    double *out_x = (double *)malloc(n * sizeof(double));
    double *out_y = (double *)malloc(n * sizeof(double));
    double *out_th = (double *)malloc(n * sizeof(double));
    double *out_score = (double *)malloc(n * sizeof(double));
    if (!out_x || !out_y || !out_th || !out_score) return 1;

    for (size_t k = 0; k < n; ++k) {
        double kf = (double)k * 0.00048828125;
        double x = (kf - 0.5) * 0.8;
        double y = (double)((k * 29) & 63) * 0.0125 - 0.4;
        double th = (kf - 0.5) * 0.5;

        double p00 = 0.15, p01 = 0.01, p02 = 0.005;
        double p11 = 0.15, p12 = -0.005, p22 = 0.08;

        double lx0 = 2.4 + kf * 0.2, ly0 = 1.6 - kf * 0.1;
        double lx1 = 5.2 - kf * 0.15, ly1 = -1.4 + kf * 0.2;
        double lx2 = 4.1 + kf * 0.1, ly2 = 3.8 - kf * 0.15;
        double lx3 = 7.6 - kf * 0.2, ly3 = 2.1 + kf * 0.1;

        for (size_t s = 0; s < steps; ++s) {
            double sf = (double)s * 0.015625;
            double v = 1.1 + 0.35 * kf - 0.2 * sf;
            double w = (kf - 0.5) * 0.65 + ((double)((k * 17 + s * 31) & 31) - 15.5) * 0.012;

            double th2 = th * th;
            double sth = th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333));
            double cth = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664);

            x += v * cth * dt;
            y += v * sth * dt;
            th += w * dt;
            if (th > 1.4) th = 1.4;
            else if (th < -1.4) th = -1.4;

            double f02 = -v * sth * dt;
            double f12 = v * cth * dt;
            double np00 = p00 + 2.0 * f02 * p02 + f02 * f02 * p22 + q_pos;
            double np01 = p01 + f12 * p02 + f02 * p12 + f02 * f12 * p22;
            double np02 = p02 + f02 * p22;
            double np11 = p11 + 2.0 * f12 * p12 + f12 * f12 * p22 + q_pos;
            double np12 = p12 + f12 * p22;
            double np22 = p22 + q_th;
            p00 = np00; p01 = np01; p02 = np02;
            p11 = np11; p12 = np12; p22 = np22;

            double pth2 = th * th;
            double psth = th * (1.0 - pth2 * (0.16666666666666666 - pth2 * 0.008333333333333333));
            double pcth = 1.0 - pth2 * (0.5 - pth2 * 0.041666666666666664);

            for (size_t j = 0; j < 4; ++j) {
                double lx = lx0, ly = ly0;
                if (j == 1) { lx = lx1; ly = ly1; }
                else if (j == 2) { lx = lx2; ly = ly2; }
                else if (j == 3) { lx = lx3; ly = ly3; }

                double dx = lx - x;
                double dy = ly - y;
                double q = dx * dx + dy * dy + 0.01;
                double r_pred = sqrt(q);
                double inv_r = 1.0 / r_pred;
                double inv_q = 1.0 / q;
                double b_pred = (dy * pcth - dx * psth) * inv_r;

                double noise_r = ((double)((k * 13 + s * 7 + j * 19) & 31) - 15.5) * 0.004;
                double noise_b = ((double)((k * 23 + s * 11 + j * 29) & 31) - 15.5) * 0.002;
                double nu_r = noise_r + 0.015 * (1.0 - sf) - 0.002 * r_pred;
                double nu_b = noise_b - 0.008 * (kf - 0.5) - 0.01 * b_pred;

                double hr0 = -dx * inv_r;
                double hr1 = -dy * inv_r;
                double hp0 = hr0 * p00 + hr1 * p01;
                double hp1 = hr0 * p01 + hr1 * p11;
                double hp2 = hr0 * p02 + hr1 * p12;
                double inv_sr = 1.0 / (hr0 * hp0 + hr1 * hp1 + r_noise);
                double kr0 = hp0 * inv_sr;
                double kr1 = hp1 * inv_sr;
                double kr2 = hp2 * inv_sr;

                x += kr0 * nu_r;
                y += kr1 * nu_r;
                th += kr2 * nu_r;
                p00 -= kr0 * hp0;
                p01 -= kr0 * hp1;
                p02 -= kr0 * hp2;
                p11 -= kr1 * hp1;
                p12 -= kr1 * hp2;
                p22 -= kr2 * hp2;

                double hb0 = dy * inv_q;
                double hb1 = -dx * inv_q;
                double bp0 = hb0 * p00 + hb1 * p01 - p02;
                double bp1 = hb0 * p01 + hb1 * p11 - p12;
                double bp2 = hb0 * p02 + hb1 * p12 - p22;
                double inv_sb = 1.0 / (hb0 * bp0 + hb1 * bp1 - bp2 + b_noise);
                double kb0 = bp0 * inv_sb;
                double kb1 = bp1 * inv_sb;
                double kb2 = bp2 * inv_sb;

                x += kb0 * nu_b;
                y += kb1 * nu_b;
                th += kb2 * nu_b;
                p00 -= kb0 * bp0;
                p01 -= kb0 * bp1;
                p02 -= kb0 * bp2;
                p11 -= kb1 * bp1;
                p12 -= kb1 * bp2;
                p22 -= kb2 * bp2;

                if (th > 1.4) th = 1.4;
                else if (th < -1.4) th = -1.4;
                if (p00 < 0.0001) p00 = 0.0001;
                if (p11 < 0.0001) p11 = 0.0001;
                if (p22 < 0.0001) p22 = 0.0001;

                lx += lm_gain * (nu_r * dx * inv_r - nu_b * dy * inv_r);
                ly += lm_gain * (nu_r * dy * inv_r + nu_b * dx * inv_r);
                if (j == 0) { lx0 = lx; ly0 = ly; }
                else if (j == 1) { lx1 = lx; ly1 = ly; }
                else if (j == 2) { lx2 = lx; ly2 = ly; }
                else { lx3 = lx; ly3 = ly; }
            }
        }

        out_x[k] = x;
        out_y[k] = y;
        out_th[k] = th;
        out_score[k] = p00 + p11 + p22 + (lx0 + ly0 + lx1 + ly1 + lx2 + ly2 + lx3 + ly3) * 0.05;
    }

    int64_t chk = 0;
    for (size_t k = 0; k < n; ++k) {
        chk += (int64_t)((out_x[k] + out_y[k] + out_th[k] + out_score[k]) * 100.0);
    }
    printf("%lld\n", (long long)chk);
    free(out_x);
    free(out_y);
    free(out_th);
    free(out_score);
    return 0;
}
