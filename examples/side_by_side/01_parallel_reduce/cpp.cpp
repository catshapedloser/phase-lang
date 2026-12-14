#include <algorithm>
#include <cassert>
#include <cstddef>
#include <span>
#include <thread>
#include <vector>

double dot(std::span<const double> a, std::span<const double> b) {
    assert(a.size() == b.size());
    const std::size_t n = a.size();
    if (n < 4096) {
        double acc = 0.0;
        for (std::size_t i = 0; i < n; ++i) acc += a[i] * b[i];
        return acc;
    }
    const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const std::size_t chunk = (n + hw - 1) / hw;
    std::vector<double> partials(hw, 0.0);
    std::vector<std::thread> pool;
    pool.reserve(hw);
    for (std::size_t t = 0; t < hw; ++t) {
        const std::size_t lo = t * chunk;
        const std::size_t hi = std::min(n, lo + chunk);
        pool.emplace_back([&, lo, hi, t]() {
            double s = 0.0;
            for (std::size_t i = lo; i < hi; ++i) s += a[i] * b[i];
            partials[t] = s;
        });
    }
    for (auto& th : pool) th.join();
    double total = 0.0;
    for (double p : partials) total += p;
    return total;
}

double norm2(std::span<const double> a) {
    return dot(a, a);
}
