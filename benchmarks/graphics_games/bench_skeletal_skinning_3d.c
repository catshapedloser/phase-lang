#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

int main(void) {
    const size_t nverts = 262144;
    const size_t nbones = 64;
    const size_t frames = 24;

    float *px = malloc(nverts * sizeof(float));
    float *py = malloc(nverts * sizeof(float));
    float *pz = malloc(nverts * sizeof(float));
    size_t *b0 = malloc(nverts * sizeof(size_t));
    size_t *b1 = malloc(nverts * sizeof(size_t));
    float *w0 = malloc(nverts * sizeof(float));
    float *w1 = malloc(nverts * sizeof(float));
    float *ox = malloc(nverts * sizeof(float));
    float *oy = malloc(nverts * sizeof(float));
    float *oz = malloc(nverts * sizeof(float));

    float m00[64], m01[64], m02[64], m03[64];
    float m10[64], m11[64], m12[64], m13[64];
    float m20[64], m21[64], m22[64], m23[64];

    for (size_t i = 0; i < nverts; ++i) {
        float fi = (float)(i & 1023) * 0.01f - 5.0f;
        px[i] = fi;
        py[i] = fi * 0.5f + 1.0f;
        pz[i] = fi * -0.25f + 2.0f;
        b0[i] = i & 63;
        b1[i] = (i + 7) & 63;
        float wt = 0.25f + (float)(i & 31) * 0.02f;
        w0[i] = wt;
        w1[i] = 1.0f - wt;
    }

    for (size_t f = 0; f < frames; ++f) {
        float ff = (float)f * 0.05f;
        for (size_t b = 0; b < nbones; ++b) {
            float fb = (float)b * 0.01f + ff;
            m00[b] = 1.0f - fb * 0.02f;
            m01[b] = fb * 0.03f;
            m02[b] = -fb * 0.01f;
            m03[b] = fb * 0.5f;
            m10[b] = -fb * 0.03f;
            m11[b] = 1.0f - fb * 0.01f;
            m12[b] = fb * 0.02f;
            m13[b] = fb * 0.25f;
            m20[b] = fb * 0.01f;
            m21[b] = -fb * 0.02f;
            m22[b] = 1.0f - fb * 0.015f;
            m23[b] = fb * -0.1f;
        }
        for (size_t i = 0; i < nverts; ++i) {
            float x = px[i], y = py[i], z = pz[i];
            size_t k0 = b0[i] & 63;
            size_t k1 = b1[i] & 63;
            float a0 = w0[i], a1 = w1[i];

            float x0 = m00[k0] * x + m01[k0] * y + m02[k0] * z + m03[k0];
            float y0 = m10[k0] * x + m11[k0] * y + m12[k0] * z + m13[k0];
            float z0 = m20[k0] * x + m21[k0] * y + m22[k0] * z + m23[k0];

            float x1 = m00[k1] * x + m01[k1] * y + m02[k1] * z + m03[k1];
            float y1 = m10[k1] * x + m11[k1] * y + m12[k1] * z + m13[k1];
            float z1 = m20[k1] * x + m21[k1] * y + m22[k1] * z + m23[k1];

            ox[i] = x0 * a0 + x1 * a1;
            oy[i] = y0 * a0 + y1 * a1;
            oz[i] = z0 * a0 + z1 * a1;
        }
    }

    int64_t chk = 0;
    for (size_t i = 0; i < nverts; ++i) {
        float s = ox[i] + oy[i] + oz[i];
        chk += (int64_t)(s * 10.0f);
    }
    printf("%lld\n", (long long)chk);
    free(px); free(py); free(pz); free(b0); free(b1); free(w0); free(w1); free(ox); free(oy); free(oz);
    return 0;
}
