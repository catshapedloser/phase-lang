#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>
#include <thread>
#include <vector>

double pagerank_step(std::span<const std::size_t> row_ptr,
                     std::span<const std::size_t> col_idx,
                     std::span<const double> out_deg,
                     std::span<double> rank,
                     double damping) {
    const std::size_t n = rank.size();
    assert(row_ptr.size() == n + 1 && out_deg.size() == n);
    std::vector<double> next(n, 0.0);
    const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const std::size_t chunk = std::max<std::size_t>(1, (n + hw - 1) / hw);
    const double base = (1.0 - damping) / static_cast<double>(n);

    {
        std::vector<std::thread> pool;
        for (std::size_t t = 0; t < hw; ++t) {
            const std::size_t lo = t * chunk;
            const std::size_t hi = std::min(n, lo + chunk);
            if (lo >= hi) break;
            pool.emplace_back([&, lo, hi]() {
                for (std::size_t u = lo; u < hi; ++u) {
                    double sum = 0.0;
                    for (std::size_t e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
                        const std::size_t v = col_idx[e];
                        sum += rank[v] / out_deg[v];
                    }
                    next[u] = base + damping * sum;
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    std::vector<double> diffs(hw, 0.0);
    {
        std::vector<std::thread> pool;
        for (std::size_t t = 0; t < hw; ++t) {
            const std::size_t lo = t * chunk;
            const std::size_t hi = std::min(n, lo + chunk);
            if (lo >= hi) break;
            pool.emplace_back([&, lo, hi, t]() {
                double d = 0.0;
                for (std::size_t u = lo; u < hi; ++u) {
                    d += std::abs(next[u] - rank[u]);
                    rank[u] = next[u];
                }
                diffs[t] = d;
            });
        }
        for (auto& th : pool) th.join();
    }
    double total = 0.0;
    for (double d : diffs) total += d;
    return total;
}
