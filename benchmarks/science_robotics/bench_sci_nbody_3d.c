#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 2048
#define STEPS 40

static void init_bodies(
    double *px, double *py, double *pz,
    double *vx, double *vy, double *vz,
    double *mass
) {
    int64_t s = 123456789;
    const double inv = 1.0 / 2147483648.0;
    for (int i = 0; i < N; i++) {
        s = (s * 1664525 + 1013904223) & 2147483647;
        px[i] = (double)s * inv * 10.0 - 5.0;
        s = (s * 1664525 + 1013904223) & 2147483647;
        py[i] = (double)s * inv * 10.0 - 5.0;
        s = (s * 1664525 + 1013904223) & 2147483647;
        pz[i] = (double)s * inv * 10.0 - 5.0;
        s = (s * 1664525 + 1013904223) & 2147483647;
        vx[i] = (double)s * inv * 0.2 - 0.1;
        s = (s * 1664525 + 1013904223) & 2147483647;
        vy[i] = (double)s * inv * 0.2 - 0.1;
        s = (s * 1664525 + 1013904223) & 2147483647;
        vz[i] = (double)s * inv * 0.2 - 0.1;
        s = (s * 1664525 + 1013904223) & 2147483647;
        mass[i] = 0.5 + (double)s * inv * 1.5;
    }
}

static void compute_accelerations(
    const double *restrict px, const double *restrict py, const double *restrict pz,
    const double *restrict mass,
    double *restrict ax, double *restrict ay, double *restrict az
) {
    for (int i = 0; i < N; i++) {
        double xi = px[i];
        double yi = py[i];
        double zi = pz[i];
        double fx = 0.0;
        double fy = 0.0;
        double fz = 0.0;
        for (int j = 0; j < N; j++) {
            double dx = px[j] - xi;
            double dy = py[j] - yi;
            double dz = pz[j] - zi;
            double r2 = dx * dx + dy * dy + dz * dz + 0.01;
            double inv_r = 1.0 / sqrt(r2);
            double inv_r3 = inv_r * inv_r * inv_r;
            double f = mass[j] * inv_r3;
            fx += dx * f;
            fy += dy * f;
            fz += dz * f;
        }
        ax[i] = fx;
        ay[i] = fy;
        az[i] = fz;
    }
}

static void integrate_bodies(
    double *restrict px, double *restrict py, double *restrict pz,
    double *restrict vx, double *restrict vy, double *restrict vz,
    const double *restrict ax, const double *restrict ay, const double *restrict az
) {
    for (int i = 0; i < N; i++) {
        double vxi = vx[i] + ax[i] * 0.005;
        double vyi = vy[i] + ay[i] * 0.005;
        double vzi = vz[i] + az[i] * 0.005;
        vx[i] = vxi;
        vy[i] = vyi;
        vz[i] = vzi;
        px[i] += vxi * 0.005;
        py[i] += vyi * 0.005;
        pz[i] += vzi * 0.005;
    }
}

static int64_t checksum_bodies(const double *px, const double *py, const double *pz) {
    int64_t sum = 0;
    for (int i = 0; i < N; i++) {
        int64_t qx = (int64_t)floor(px[i] * 1000.0);
        int64_t qy = (int64_t)floor(py[i] * 1000.0);
        int64_t qz = (int64_t)floor(pz[i] * 1000.0);
        sum += qx + qy + qz;
    }
    return sum;
}

int main(void) {
    double *px = (double *)malloc((size_t)N * sizeof(double));
    double *py = (double *)malloc((size_t)N * sizeof(double));
    double *pz = (double *)malloc((size_t)N * sizeof(double));
    double *vx = (double *)malloc((size_t)N * sizeof(double));
    double *vy = (double *)malloc((size_t)N * sizeof(double));
    double *vz = (double *)malloc((size_t)N * sizeof(double));
    double *ax = (double *)malloc((size_t)N * sizeof(double));
    double *ay = (double *)malloc((size_t)N * sizeof(double));
    double *az = (double *)malloc((size_t)N * sizeof(double));
    double *mass = (double *)malloc((size_t)N * sizeof(double));

    if (!px || !py || !pz || !vx || !vy || !vz || !ax || !ay || !az || !mass) {
        return 1;
    }

    init_bodies(px, py, pz, vx, vy, vz, mass);

    for (int step = 0; step < STEPS; step++) {
        compute_accelerations(px, py, pz, mass, ax, ay, az);
        integrate_bodies(px, py, pz, vx, vy, vz, ax, ay, az);
    }

    printf("%lld\n", (long long)checksum_bodies(px, py, pz));

    free(px); free(py); free(pz);
    free(vx); free(vy); free(vz);
    free(ax); free(ay); free(az);
    free(mass);
    return 0;
}
