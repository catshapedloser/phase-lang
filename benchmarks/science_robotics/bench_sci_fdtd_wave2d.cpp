#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr std::size_t kW = 256;
constexpr std::size_t kH = 256;
constexpr std::size_t kN = kW * kH;
constexpr std::size_t kSteps = 80;

void init_medium(double* c2) {
    for (std::size_t y = 0; y < kH; ++y) {
        const std::size_t row = y * kW;
        const std::int64_t dy = static_cast<std::int64_t>(y) - 128;
        const std::int64_t dy2 = dy * dy;
        const double base = (y < 88) ? 0.15 : ((y < 176) ? 0.19 : 0.13);
        for (std::size_t x = 0; x < kW; ++x) {
            const std::int64_t dx = static_cast<std::int64_t>(x) - 128;
            const std::int64_t r2 = dx * dx + dy2;
            c2[row + x] = (r2 <= 676) ? 0.22 : base;
        }
    }
}

void fdtd_step(const double* u_prev, const double* u_curr, double* u_next, const double* c2) {
    for (std::size_t idx = 0; idx < kN; ++idx) {
        const std::size_t y = idx >> 8;
        const std::size_t x = idx & 255;
        if (y >= 1 && y < 255 && x >= 1 && x < 255) {
            const double center = u_curr[idx];
            const double lap = u_curr[idx - 1] + u_curr[idx + 1] + u_curr[idx - 256] + u_curr[idx + 256] - 4.0 * center;
            const double damp = (y < 8 || y >= 248 || x < 8 || x >= 248) ? 0.996 : 1.0;
            u_next[idx] = damp * (2.0 * center - u_prev[idx] + c2[idx] * lap);
        } else {
            u_next[idx] = 0.0;
        }
    }
}

std::int64_t checksum_field(const double* u) {
    std::int64_t sum = 0;
    for (std::size_t idx = 0; idx < kN; ++idx) {
        const std::int64_t q = static_cast<std::int64_t>(u[idx] * 1000000.0);
        const std::int64_t w = static_cast<std::int64_t>((idx % 131) + 1);
        sum += q * w;
    }
    return sum;
}

}  // namespace

int main() {
    std::vector<double> u0(kN, 0.0);
    std::vector<double> u1(kN, 0.0);
    std::vector<double> u2(kN, 0.0);
    std::vector<double> c2(kN, 0.0);

    init_medium(c2.data());

    constexpr std::size_t src1 = 100 * kW + 100;
    constexpr std::size_t src2 = 100 * kW + 156;

    for (std::size_t t = 0; t < kSteps; ++t) {
        const double d = (static_cast<double>(t) - 12.0) * 0.22;
        const double a = d * d;
        const double amp = (1.0 - 2.0 * a) / (1.0 + a * a * 2.5);
        const std::size_t phase = t % 3;
        if (phase == 0) {
            u1[src1] += amp;
            u1[src2] += amp;
            fdtd_step(u0.data(), u1.data(), u2.data(), c2.data());
        } else if (phase == 1) {
            u2[src1] += amp;
            u2[src2] += amp;
            fdtd_step(u1.data(), u2.data(), u0.data(), c2.data());
        } else {
            u0[src1] += amp;
            u0[src2] += amp;
            fdtd_step(u2.data(), u0.data(), u1.data(), c2.data());
        }
    }

    const std::size_t last = (kSteps - 1) % 3;
    const double* final_u = (last == 0) ? u2.data() : ((last == 1) ? u0.data() : u1.data());
    const std::int64_t ck = checksum_field(final_u);
    std::printf("%lld\n", static_cast<long long>(ck));
    return 0;
}
