#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <span>
#include <vector>

struct ContribCtx {
    const double * __restrict rank;
    const double * __restrict out_deg;
    double * __restrict contrib;
    std::size_t n;
    std::size_t chunks;
};

static void contrib_worker(void *raw, std::size_t cid) {
    const auto *ctx = static_cast<const ContribCtx *>(raw);
    const std::size_t base = ctx->n / ctx->chunks;
    const std::size_t rem = ctx->n % ctx->chunks;
    const std::size_t s = cid * base + (cid < rem ? cid : rem);
    const std::size_t e = s + base + (cid < rem ? 1 : 0);
    for (std::size_t v = s; v < e; ++v) {
        ctx->contrib[v] = ctx->rank[v] / ctx->out_deg[v];
    }
}

struct alignas(128) SlotF64 {
    double val;
    char pad[128 - sizeof(double)];
};

struct PullCtx {
    const std::size_t * __restrict row_ptr;
    const std::size_t * __restrict col_idx;
    const double * __restrict contrib;
    const double * __restrict rank_in;
    double * __restrict rank_out;
    double damping;
    double base;
    std::size_t n;
    std::size_t chunks;
    SlotF64 *partials;
};

static void pull_worker(void *raw, std::size_t cid) {
    const auto *ctx = static_cast<const PullCtx *>(raw);
    const std::size_t base_sz = ctx->n / ctx->chunks;
    const std::size_t rem = ctx->n % ctx->chunks;
    const std::size_t s = cid * base_sz + (cid < rem ? cid : rem);
    const std::size_t e = s + base_sz + (cid < rem ? 1 : 0);
    double diff = 0.0;
    for (std::size_t u = s; u < e; ++u) {
        double sum = 0.0;
        const std::size_t e0 = ctx->row_ptr[u];
        const std::size_t e1 = ctx->row_ptr[u + 1];
        for (std::size_t idx = e0; idx < e1; ++idx) {
            sum += ctx->contrib[ctx->col_idx[idx]];
        }
        const double nx = ctx->base + ctx->damping * sum;
        diff += std::abs(nx - ctx->rank_in[u]);
        ctx->rank_out[u] = nx;
    }
    ctx->partials[cid].val = diff;
}

int main() {
    constexpr std::size_t N = 3000000;
    constexpr std::size_t M = 31000000;
    constexpr std::size_t CHUNKS = 15;

    std::vector<std::size_t> row_ptr(N + 1);
    std::vector<std::size_t> col_idx(M);
    std::vector<double> out_deg(N, 0.0);
    std::vector<double> rank_a(N, 1.0 / static_cast<double>(N));
    std::vector<double> rank_b(N, 0.0);
    std::vector<double> contrib(N, 0.0);

    std::size_t acc_e = 0;
    for (std::size_t u = 0; u < N; ++u) {
        row_ptr[u] = acc_e;
        const std::size_t deg = (u % 3 == 0) ? 11 : 10;
        for (std::size_t k = 0; k < deg; ++k) {
            col_idx[acc_e + k] = (u * 2654435761ULL + k * 40503ULL + 17ULL) % N;
        }
        acc_e += deg;
    }
    row_ptr[N] = acc_e;
    for (std::size_t e = 0; e < M; ++e) {
        out_deg[col_idx[e]] += 1.0;
    }
    for (std::size_t v = 0; v < N; ++v) {
        if (out_deg[v] < 1.0) out_deg[v] = 1.0;
    }

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    SlotF64 partials[CHUNKS];
    const double damping = 0.85;
    const double base = (1.0 - damping) / static_cast<double>(N);

    auto step = [&](const double *r_in, double *r_out) -> double {
        ContribCtx cctx{r_in, out_deg.data(), contrib.data(), N, CHUNKS};
        dispatch_apply_f(CHUNKS, q, &cctx, contrib_worker);
        PullCtx pctx{row_ptr.data(), col_idx.data(), contrib.data(), r_in, r_out, damping, base, N, CHUNKS, partials};
        dispatch_apply_f(CHUNKS, q, &pctx, pull_worker);
        double d = 0.0;
        for (std::size_t c = 0; c < CHUNKS; ++c) d += partials[c].val;
        return d;
    };

    step(rank_a.data(), rank_b.data());
    step(rank_b.data(), rank_a.data());

    double last_diff = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 3; ++it) {
        step(rank_a.data(), rank_b.data());
        last_diff = step(rank_b.data(), rank_a.data());
    }
    auto t1 = std::chrono::steady_clock::now();
    double per_iter_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 6.0;

    double chk = 0.0;
    for (std::size_t u = 0; u < N; u += 1021) chk += rank_a[u];
    std::printf("%.6f\n%.12f\n%.12f\n", per_iter_ms, last_diff, chk);
    return 0;
}
