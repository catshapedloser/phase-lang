#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

constexpr std::size_t V = 65536;
constexpr std::size_t D = 12;
constexpr std::size_t E = V * D;
constexpr std::size_t ITERS = 30;

static void build_csr(std::vector<std::size_t>& row_ptr, std::vector<std::size_t>& col_idx) {
    for (std::size_t v = 0; v < V; ++v) {
        std::size_t base = v * D;
        row_ptr[v] = base;
        for (std::size_t k = 0; k < D; ++k) {
            col_idx[base + k] = static_cast<std::size_t>(
                (static_cast<std::uint64_t>(v) * 2654435761ULL +
                 static_cast<std::uint64_t>(k) * 40503ULL) & 65535ULL
            );
        }
    }
    row_ptr[V] = E;
}

static void pagerank_step(
    const double* __restrict rank,
    double* __restrict next_rank,
    const std::size_t* __restrict row_ptr,
    const std::size_t* __restrict col_idx
) {
    constexpr double damp = 0.85;
    constexpr double base = 0.15 / 65536.0;
    constexpr double inv_deg = 1.0 / 12.0;

    for (std::size_t v = 0; v < V; ++v) {
        std::size_t start = row_ptr[v];
        std::size_t end = row_ptr[v + 1];
        double sum = 0.0;
        for (std::size_t e = start; e < end; ++e) {
            std::size_t u = col_idx[e];
            sum = sum + rank[u] * inv_deg;
        }
        next_rank[v] = base + damp * sum;
    }
}

int main() {
    std::vector<std::size_t> row_ptr(V + 1);
    std::vector<std::size_t> col_idx(E);
    std::vector<double> rank(V);
    std::vector<double> next_rank(V);

    build_csr(row_ptr, col_idx);

    for (std::size_t v = 0; v < V; ++v) {
        double r0 = (1.0 + static_cast<double>(v % 31) * 0.125) / 65536.0;
        rank[v] = r0;
        next_rank[v] = r0;
    }

    for (std::size_t iter = 0; iter < ITERS; ++iter) {
        if ((iter % 2) == 0) {
            pagerank_step(rank.data(), next_rank.data(), row_ptr.data(), col_idx.data());
        } else {
            pagerank_step(next_rank.data(), rank.data(), row_ptr.data(), col_idx.data());
        }
    }

    double checksum = 0.0;
    for (std::size_t v = 0; v < V; ++v) {
        double w = static_cast<double>((v % 97) + 1);
        checksum = checksum + rank[v] * w * 1000000.0;
    }
    std::printf("%lld\n", static_cast<long long>(checksum));
    return 0;
}
