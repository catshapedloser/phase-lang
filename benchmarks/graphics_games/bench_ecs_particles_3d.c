#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t n = 1048576u;
    const size_t frames = 16u;
    const float dt = 0.016666668f;
    const float grav = -9.81f;
    const float drag = 0.995f;

    float *px = (float *)malloc(n * sizeof(float));
    float *py = (float *)malloc(n * sizeof(float));
    float *pz = (float *)malloc(n * sizeof(float));
    float *vx = (float *)malloc(n * sizeof(float));
    float *vy = (float *)malloc(n * sizeof(float));
    float *vz = (float *)malloc(n * sizeof(float));
    int32_t *vis = (int32_t *)malloc(n * sizeof(int32_t));
    if (!px || !py || !pz || !vx || !vy || !vz || !vis) return 1;

    for (size_t i = 0; i < n; ++i) {
        float fi = (float)(i & 1023u);
        float fj = (float)((i >> 10u) & 1023u);
        px[i] = (fi - 512.0f) * 0.25f;
        py[i] = (fj * 0.125f) + 5.0f;
        pz[i] = ((fi + fj) * 0.1f) - 50.0f;
        vx[i] = ((float)(i & 31u) - 15.5f) * 0.4f;
        vy[i] = ((float)(i & 63u)) * 0.15f;
        vz[i] = ((float)((i >> 5u) & 31u) - 15.5f) * 0.4f;
        vis[i] = 0;
    }

    for (size_t f = 0; f < frames; ++f) {
        for (size_t i = 0; i < n; ++i) {
            float x = px[i];
            float y = py[i];
            float z = pz[i];
            float ux = vx[i] * drag;
            float uy = (vy[i] + grav * dt) * drag;
            float uz = vz[i] * drag;

            x = x + ux * dt;
            y = y + uy * dt;
            z = z + uz * dt;

            if (y < 0.0f) {
                y = -y;
                uy = -uy * 0.75f;
            }
            if (x < -150.0f) {
                x = -150.0f;
                ux = -ux;
            } else if (x > 150.0f) {
                x = 150.0f;
                ux = -ux;
            }
            if (z < -150.0f) {
                z = -150.0f;
                uz = -uz;
            } else if (z > 150.0f) {
                z = 150.0f;
                uz = -uz;
            }

            px[i] = x;
            py[i] = y;
            pz[i] = z;
            vx[i] = ux;
            vy[i] = uy;
            vz[i] = uz;

            int in_z = (z > -120.0f && z < 80.0f);
            int in_x = ((x + 0.75f * z + 90.0f) > 0.0f && (-x + 0.75f * z + 90.0f) > 0.0f);
            int in_y = (y > 0.5f && y < 110.0f);
            vis[i] = (in_z && in_x && in_y) ? 1 : 0;
        }
    }

    int64_t chk = 0;
    int64_t vis_total = 0;
    for (size_t i = 0; i < n; ++i) {
        vis_total += (int64_t)vis[i];
        if ((i & 1023u) == 0u) {
            chk += (int64_t)((px[i] + py[i] + pz[i]) * 100.0f);
        }
    }
    printf("%lld\n", (long long)(chk + vis_total));

    free(px); free(py); free(pz); free(vx); free(vy); free(vz); free(vis);
    return 0;
}
