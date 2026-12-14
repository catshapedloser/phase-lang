#include <algorithm>
#include <cassert>
#include <cstddef>
#include <span>
#include <thread>
#include <vector>

void matmul(std::span<const float> a, std::span<const float> b, std::span<float> c,
            std::size_t m, std::size_t n, std::size_t k) {
    assert(a.size() == m * k && b.size() == k * n && c.size() == m * n);
    if (m == 0 || n == 0 || k == 0) return;
    constexpr std::size_t TILE = 64;
    const std::size_t hw = std::min(m, std::max<std::size_t>(1, std::thread::hardware_concurrency()));
    const std::size_t rows_per_t = (m + hw - 1) / hw;
    std::vector<std::thread> pool;
    pool.reserve(hw);
    for (std::size_t t = 0; t < hw; ++t) {
        const std::size_t row0 = t * rows_per_t;
        const std::size_t row1 = std::min(m, row0 + rows_per_t);
        if (row0 >= row1) break;
        pool.emplace_back([=]() {
            std::fill(c.begin() + row0 * n, c.begin() + row1 * n, 0.0f);
            for (std::size_t i0 = row0; i0 < row1; i0 += TILE) {
                const std::size_t im = std::min(row1, i0 + TILE);
                for (std::size_t p0 = 0; p0 < k; p0 += TILE) {
                    const std::size_t pm = std::min(k, p0 + TILE);
                    for (std::size_t j0 = 0; j0 < n; j0 += TILE) {
                        const std::size_t jm = std::min(n, j0 + TILE);
                        for (std::size_t i = i0; i < im; ++i) {
                            float* c_row = c.data() + i * n;
                            for (std::size_t p = p0; p < pm; ++p) {
                                const float a_ip = a[i * k + p];
                                const float* b_row = b.data() + p * n;
                                for (std::size_t j = j0; j < jm; ++j) {
                                    c_row[j] += a_ip * b_row[j];
                                }
                            }
                        }
                    }
                }
            }
        });
    }
    for (auto& th : pool) th.join();
}
