#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static inline float clamp01(float x) {
    float a = x < 0.0f ? 0.0f : x;
    return a > 1.0f ? 1.0f : a;
}

int main(void) {
    const size_t width = 1280;
    const size_t height = 720;
    const size_t total_px = width * height;
    const size_t lut_len = 64;
    const size_t frames = 20;

    float *nx = (float *)malloc(total_px * sizeof(float));
    float *ny = (float *)malloc(total_px * sizeof(float));
    float *nz = (float *)malloc(total_px * sizeof(float));
    float *rough = (float *)malloc(total_px * sizeof(float));
    float *metal = (float *)malloc(total_px * sizeof(float));
    float *shadow = (float *)malloc(total_px * sizeof(float));
    size_t *mat_id = (size_t *)malloc(total_px * sizeof(size_t));
    float *out_rgb = (float *)malloc(total_px * sizeof(float));
    float ambient_lut[64], diffuse_lut[64], spec_lut[64];

    for (size_t m = 0; m < lut_len; m++) {
        float mf = (float)m * 0.015625f;
        ambient_lut[m] = 0.04f + mf * 0.08f;
        diffuse_lut[m] = 0.25f + mf * 0.65f;
        spec_lut[m] = 0.50f + mf * 0.48f;
    }

    for (size_t i = 0; i < total_px; i++) {
        size_t x = i % width;
        size_t y = i / width;
        float fx = ((float)x / (float)width) * 2.0f - 1.0f;
        float fy = ((float)y / (float)height) * 2.0f - 1.0f;
        float z2 = 1.0f - fx * fx * 0.35f - fy * fy * 0.35f;
        float fz = z2 > 0.05f ? z2 : 0.05f;
        float inv_len = 1.0f / (fx * fx + fy * fy + fz * fz + 0.0001f);
        nx[i] = fx * inv_len;
        ny[i] = fy * inv_len;
        nz[i] = fz * inv_len;
        rough[i] = 0.12f + (float)((x + y) & 31) * 0.025f;
        metal[i] = (((x ^ y) & 3) == 0) ? 0.85f : 0.10f;
        shadow[i] = (((x * 7 + y * 13) & 15) < 4) ? 0.0f : 1.0f;
        mat_id[i] = (x * 3 + y * 5) & 63;
        out_rgb[i] = 0.0f;
    }

    int64_t total_chk = 0;
    for (size_t f = 0; f < frames; f++) {
        float ff = (float)f * 0.04f;
        float lx = 0.577f - ff * 0.2f;
        float ly = 0.577f + ff * 0.1f;
        float lz = 0.577f;
        float hx = lx * 0.5f;
        float hy = ly * 0.5f;
        float hz = (lz + 1.0f) * 0.5f;

        for (size_t i = 0; i < total_px; i++) {
            float nxi = nx[i], nyi = ny[i], nzi = nz[i];
            float ndotl = clamp01(nxi * lx + nyi * ly + nzi * lz);
            float ndoth = clamp01(nxi * hx + nyi * hy + nzi * hz);
            float rgh = rough[i];
            float met = metal[i];
            float shd = shadow[i];
            size_t mid = mat_id[i];

            float a2 = rgh * rgh;
            float denom = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
            float spec_term = a2 / (denom * denom * 3.14159265f + 0.001f);

            float mat_gain;
            if (shd < 0.5f) {
                mat_gain = ambient_lut[mid & 63];
            } else if (met > 0.5f) {
                mat_gain = spec_lut[mid & 63];
            } else {
                mat_gain = diffuse_lut[mid & 63];
            }
            out_rgb[i] = mat_gain * (ndotl + spec_term * 0.35f) + 0.02f;
        }
        for (size_t p = 0; p < total_px; p += 997) {
            total_chk += (int64_t)(out_rgb[p] * 1000.0f);
        }
    }
    printf("%lld\n", (long long)total_chk);
    free(nx); free(ny); free(nz); free(rough); free(metal); free(shadow); free(mat_id); free(out_rgb);
    return 0;
}
