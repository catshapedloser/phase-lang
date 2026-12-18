#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void run_transformer_fused(
    const float *restrict x,
    const float *restrict gate,
    const float *restrict up,
    const float *restrict gamma,
    float *restrict out,
    size_t seq_len,
    size_t d_model,
    size_t layers
) {
    const float inv_d = 1.0f / (float)d_model;
    for (size_t layer = 0; layer < layers; ++layer) {
        const float lscale = 1.0f + ((float)layer * 0.01f);
        for (size_t row = 0; row < seq_len; ++row) {
            const size_t base = row * d_model;
            float ss = 0.0f;
            for (size_t c = 0; c < d_model; ++c) {
                float v = x[base + c];
                ss += v * v;
            }
            float inv_rms = 1.0f / sqrtf(ss * inv_d + 0.00001f);
            for (size_t c = 0; c < d_model; ++c) {
                float xv = x[base + c];
                float xn = xv * inv_rms * gamma[c] * lscale;
                float g = gate[base + c] + xn * 0.25f;
                float ag = g >= 0.0f ? g : -g;
                float silu_g = g / (1.0f + ag);
                out[base + c] = xv + silu_g * up[base + c];
            }
        }
    }
}

int main(void) {
    const size_t seq_len = 2048;
    const size_t d_model = 1024;
    const size_t total = seq_len * d_model;
    float *x = (float *)malloc(total * sizeof(float));
    float *gate = (float *)malloc(total * sizeof(float));
    float *up = (float *)malloc(total * sizeof(float));
    float *gamma = (float *)malloc(d_model * sizeof(float));
    float *out = (float *)malloc(total * sizeof(float));
    if (!x || !gate || !up || !gamma || !out) return 1;

    for (size_t c = 0; c < d_model; ++c) {
        gamma[c] = 0.8f + (float)(c & 31u) * 0.0125f;
    }
    for (size_t i = 0; i < total; ++i) {
        float k = (float)(i & 255u);
        x[i] = (k - 128.0f) * 0.015625f;
        gate[i] = ((float)(i & 127u) - 64.0f) * 0.015625f;
        up[i] = ((float)(i & 63u) - 32.0f) * 0.03125f;
        out[i] = 0.0f;
    }

    run_transformer_fused(x, gate, up, gamma, out, seq_len, d_model, 16);

    double acc = 0.0;
    for (size_t i = 0; i < total; ++i) {
        if ((i & 63u) == 0u) {
            acc += (double)out[i];
        }
    }
    printf("%lld\n", (long long)(acc * 1000.0));
    free(x); free(gate); free(up); free(gamma); free(out);
    return 0;
}
