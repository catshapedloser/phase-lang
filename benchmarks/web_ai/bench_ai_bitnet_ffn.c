#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define T_COUNT 512
#define D_MODEL 128
#define D_FF 256
#define N_LAYERS 2

static void bitnet_ffn_layer(
    double *restrict x,
    double *restrict x_norm,
    double *restrict hidden,
    const double *restrict gamma,
    const int8_t *restrict w_gate,
    const int8_t *restrict w_up,
    const int8_t *restrict w_down,
    double scale_up,
    double scale_down
) {
    const double inv_d_model = 1.0 / (double)D_MODEL;
    for (size_t t = 0; t < T_COUNT; t++) {
        double ss = 0.0;
        for (size_t j = 0; j < D_MODEL; j++) {
            double v = x[t * D_MODEL + j];
            ss += v * v;
        }
        double inv_rms = 1.0 / sqrt(ss * inv_d_model + 0.00001);
        for (size_t j = 0; j < D_MODEL; j++) {
            x_norm[t * D_MODEL + j] = x[t * D_MODEL + j] * inv_rms * gamma[j];
        }
        for (size_t o = 0; o < D_FF; o++) {
            double acc_g = 0.0;
            double acc_u = 0.0;
            for (size_t k = 0; k < D_MODEL; k++) {
                double xk = x_norm[t * D_MODEL + k];
                acc_g += xk * (double)w_gate[o * D_MODEL + k];
                acc_u += xk * (double)w_up[o * D_MODEL + k];
            }
            double g = acc_g * scale_up;
            double u = acc_u * scale_up;
            double silu_g = g / (1.0 + exp(-g));
            hidden[t * D_FF + o] = silu_g * u;
        }
        for (size_t j = 0; j < D_MODEL; j++) {
            double acc_d = 0.0;
            for (size_t o = 0; o < D_FF; o++) {
                acc_d += hidden[t * D_FF + o] * (double)w_down[j * D_FF + o];
            }
            x[t * D_MODEL + j] += acc_d * scale_down;
        }
    }
}

int main(void) {
    double *x = (double *)malloc((size_t)T_COUNT * D_MODEL * sizeof(double));
    double *x_norm = (double *)malloc((size_t)T_COUNT * D_MODEL * sizeof(double));
    double *hidden = (double *)malloc((size_t)T_COUNT * D_FF * sizeof(double));
    double *gamma = (double *)malloc((size_t)D_MODEL * sizeof(double));
    int8_t *w_gate = (int8_t *)malloc((size_t)D_FF * D_MODEL * sizeof(int8_t));
    int8_t *w_up = (int8_t *)malloc((size_t)D_FF * D_MODEL * sizeof(int8_t));
    int8_t *w_down = (int8_t *)malloc((size_t)D_MODEL * D_FF * sizeof(int8_t));

    for (size_t i = 0; i < (size_t)T_COUNT * D_MODEL; i++) {
        x[i] = ((double)((i * 17 + 13) % 251) - 125.0) * 0.008;
        x_norm[i] = 0.0;
    }
    for (size_t i = 0; i < (size_t)T_COUNT * D_FF; i++) {
        hidden[i] = 0.0;
    }
    for (size_t j = 0; j < D_MODEL; j++) {
        gamma[j] = 0.85 + (double)(j % 31) * 0.01;
    }
    for (size_t o = 0; o < D_FF; o++) {
        for (size_t k = 0; k < D_MODEL; k++) {
            size_t vg = (o * 31 + k * 17 + (o % 7) * (k % 5) + 1) % 3;
            size_t vu = (o * 23 + k * 29 + (o % 11) * (k % 7) + 2) % 3;
            w_gate[o * D_MODEL + k] = (int8_t)vg - 1;
            w_up[o * D_MODEL + k] = (int8_t)vu - 1;
        }
    }
    for (size_t j = 0; j < D_MODEL; j++) {
        for (size_t o = 0; o < D_FF; o++) {
            size_t vd = (j * 19 + o * 37 + (j % 13) * (o % 5)) % 3;
            w_down[j * D_FF + o] = (int8_t)vd - 1;
        }
    }

    double scale_up = 1.0 / sqrt((double)D_MODEL);
    double scale_down = 1.0 / sqrt((double)D_FF);

    for (int layer = 0; layer < N_LAYERS; layer++) {
        bitnet_ffn_layer(x, x_norm, hidden, gamma, w_gate, w_up, w_down, scale_up, scale_down);
    }

    double sum = 0.0;
    for (size_t i = 0; i < (size_t)T_COUNT * D_MODEL; i++) {
        sum += x[i] * (1.0 + (double)(i % 7) * 0.125);
    }
    printf("%lld\n", (long long)(sum * 1000.0));

    free(x);
    free(x_norm);
    free(hidden);
    free(gamma);
    free(w_gate);
    free(w_up);
    free(w_down);
    return 0;
}
