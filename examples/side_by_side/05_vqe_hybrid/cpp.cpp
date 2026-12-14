#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

std::string vqe_ansatz_qasm(double theta) {
    std::ostringstream os;
    os << "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\n"
       << "h q[0];\nrz(" << theta << ") q[0];\ncx q[0], q[1];\nh q[0];\nh q[1];\nc = measure q;\n";
    return os.str();
}

static void apply_h(std::array<std::complex<double>, 4>& psi, std::size_t q) {
    constexpr double inv_s2 = std::numbers::sqrt2 / 2.0;
    const std::size_t bit = std::size_t{1} << (1 - q);
    for (std::size_t i = 0; i < 4; ++i) {
        if ((i & bit) == 0) {
            const std::size_t j = i | bit;
            const auto a = psi[i], b = psi[j];
            psi[i] = (a + b) * inv_s2;
            psi[j] = (a - b) * inv_s2;
        }
    }
}

static void apply_rz(std::array<std::complex<double>, 4>& psi, std::size_t q, double theta) {
    const std::size_t bit = std::size_t{1} << (1 - q);
    const std::complex<double> p0(std::cos(0.5 * theta), -std::sin(0.5 * theta));
    const std::complex<double> p1(std::cos(0.5 * theta), std::sin(0.5 * theta));
    for (std::size_t i = 0; i < 4; ++i) {
        psi[i] *= ((i & bit) == 0) ? p0 : p1;
    }
}

static std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static std::array<double, 4> simulate_probs(double theta) {
    std::array<std::complex<double>, 4> psi = {{{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}}};
    apply_h(psi, 0);
    apply_rz(psi, 0, theta);
    std::swap(psi[2], psi[3]);
    apply_h(psi, 0);
    apply_h(psi, 1);
    return {std::norm(psi[0]), std::norm(psi[1]), std::norm(psi[2]), std::norm(psi[3])};
}

static std::array<bool, 2> sample_state(const std::array<double, 4>& probs, std::uint64_t seed) {
    const double u = static_cast<double>(splitmix64(seed) >> 11) / static_cast<double>(1ULL << 53);
    double cdf = 0.0;
    std::size_t outcome = 3;
    for (std::size_t idx = 0; idx < 4; ++idx) {
        cdf += probs[idx];
        if (u < cdf) { outcome = idx; break; }
    }
    return {(outcome & 2) != 0, (outcome & 1) != 0};
}

double estimate_zz(double theta, std::size_t shots) {
    assert(shots > 0);
    const auto probs = simulate_probs(theta);
    const std::size_t hw = std::min(shots, std::max<std::size_t>(1, std::thread::hardware_concurrency()));
    const std::size_t chunk = (shots + hw - 1) / hw;
    std::vector<double> partials(hw, 0.0);
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < hw; ++t) {
        const std::size_t lo = t * chunk;
        const std::size_t hi = std::min(shots, lo + chunk);
        if (lo >= hi) break;
        pool.emplace_back([&, lo, hi, t]() {
            double acc = 0.0;
            for (std::size_t idx = lo; idx < hi; ++idx) {
                auto bits = sample_state(probs, static_cast<std::uint64_t>(idx) + 1ULL);
                acc += (bits[0] == bits[1]) ? 1.0 : -1.0;
            }
            partials[t] = acc;
        });
    }
    for (auto& th : pool) th.join();
    double sum = 0.0;
    for (double p : partials) sum += p;
    return sum / static_cast<double>(shots);
}

double vqe_step(double theta, double lr, std::size_t shots) {
    assert(shots > 0);
    constexpr double shift = std::numbers::pi / 2.0;
    const double g = 0.5 * (estimate_zz(theta + shift, shots) - estimate_zz(theta - shift, shots));
    return theta - lr * g;
}
