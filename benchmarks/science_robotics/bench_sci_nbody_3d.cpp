#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

constexpr int N = 2048;
constexpr int STEPS = 40;

static void init_bodies(
    std::vector<double>& px, std::vector<double>& py, std::vector<double>& pz,
    std::vector<double>& vx, std::vector<double>& vy, std::vector<double>& vz,
    std::vector<double>& mass
) {
    int64_t s = 123456789;
    constexpr double inv = 1.0 / 2147483648.0;
    for (int i = 0; i < N; i++) {
        s = (s * 1664525 + 1013904223) & 2147483647;
        px[i] = static_cast<double>(s) * inv * 10.0 - 5.0;
        s = (s * 1664525 + 1013904223) & 2147483647;
        py[i] = static_cast<double>(s) * inv * 10.0 - 5.0;
        s = (s * 1664525 + 1013904223) & 2147483647;
        pz[i] = static_cast<double>(s) * inv * 10.0 - 5.0;
        s = (s * 1664525 + 1013904223) & 2147483647;
        vx[i] = static_cast<double>(s) * inv * 0.2 - 0.1;
        s = (s * 1664525 + 1013904223) & 2147483647;
        vy[i] = static_cast<double>(s) * inv * 0.2 - 0.1;
        s = (s * 1664525 + 1013904223) & 2147483647;
        vz[i] = static_cast<double>(s) * inv * 0.2 - 0.1;
        s = (s * 1664525 + 1013904223) & 2147483647;
        mass[i] = 0.5 + static_cast<double>(s) * inv * 1.5;
    }
}

static void compute_accelerations(
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const double* __restrict__ mass,
    double* __restrict__ ax, double* __restrict__ ay, double* __restrict__ az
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
            double inv_r = 1.0 / std::sqrt(r2);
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
    double* __restrict__ px, double* __restrict__ py, double* __restrict__ pz,
    double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
    const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az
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

static int64_t checksum_bodies(const std::vector<double>& px, const std::vector<double>& py, const std::vector<double>& pz) {
    int64_t sum = 0;
    for (int i = 0; i < N; i++) {
        int64_t qx = static_cast<int64_t>(std::floor(px[i] * 1000.0));
        int64_t qy = static_cast<int64_t>(std::floor(py[i] * 1000.0));
        int64_t qz = static_cast<int64_t>(std::floor(pz[i] * 1000.0));
        sum += qx + qy + qz;
    }
    return sum;
}

int main() {
    std::vector<double> px(N), py(N), pz(N);
    std::vector<double> vx(N), vy(N), vz(N);
    std::vector<double> ax(N), ay(N), az(N);
    std::vector<double> mass(N);

    init_bodies(px, py, pz, vx, vy, vz, mass);

    for (int step = 0; step < STEPS; step++) {
        compute_accelerations(px.data(), py.data(), pz.data(), mass.data(), ax.data(), ay.data(), az.data());
        integrate_bodies(px.data(), py.data(), pz.data(), vx.data(), vy.data(), vz.data(), ax.data(), ay.data(), az.data());
    }

    std::cout << checksum_bodies(px, py, pz) << '\n';
    return 0;
}
