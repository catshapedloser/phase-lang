#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>

struct GemmCtx {
    const float *A;
    const float *B;
    const float *bias;
    float *C;
    std::size_t M, N, K, workers;
};

static void gemm_worker(void *raw, std::size_t tid) {
    const auto *ctx = static_cast<const GemmCtx *>(raw);
    const std::size_t m_start = (ctx->M * tid) / ctx->workers;
    const std::size_t m_end = (ctx->M * (tid + 1)) / ctx->workers;
    const std::size_t N = ctx->N;
    const std::size_t K = ctx->K;
    const float * __restrict A = ctx->A;
    const float * __restrict B = ctx->B;
    const float * __restrict bias = ctx->bias;
    float * __restrict C = ctx->C;

    std::memset(C + m_start * N, 0, (m_end - m_start) * N * sizeof(float));
    constexpr std::size_t TILE = 64;
    for (std::size_t i0 = m_start; i0 < m_end; i0 += TILE) {
        const std::size_t i_max = std::min(i0 + TILE, m_end);
        for (std::size_t p0 = 0; p0 < K; p0 += TILE) {
            const std::size_t p_max = std::min(p0 + TILE, K);
            for (std::size_t j0 = 0; j0 < N; j0 += TILE) {
                const std::size_t j_max = std::min(j0 + TILE, N);
                for (std::size_t i = i0; i < i_max; ++i) {
                    float * __restrict crow = C + i * N;
                    for (std::size_t p = p0; p < p_max; ++p) {
                        const float a_ip = A[i * K + p];
                        const float * __restrict brow = B + p * N;
                        for (std::size_t j = j0; j < j_max; ++j) {
                            crow[j] += a_ip * brow[j];
                        }
                    }
                }
            }
        }
    }
    for (std::size_t i = m_start; i < m_end; ++i) {
        float * __restrict crow = C + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            float v = crow[j] + bias[j];
            crow[j] = v > 0.0f ? v : 0.0f;
        }
    }
}

int main(int argc, char **argv) {
    constexpr std::size_t M = 1024, N = 1024, K = 1024;
    const std::size_t workers = (argc > 1 && std::strtoul(argv[1], nullptr, 10) > 0)
        ? std::strtoul(argv[1], nullptr, 10)
        : 10;
    constexpr std::size_t WARMUP = 3, ITERS = 25;

    float *A = static_cast<float *>(std::aligned_alloc(128, M * K * sizeof(float)));
    float *B = static_cast<float *>(std::aligned_alloc(128, K * N * sizeof(float)));
    float *bias = static_cast<float *>(std::aligned_alloc(128, N * sizeof(float)));
    float *C = static_cast<float *>(std::aligned_alloc(128, M * N * sizeof(float)));

    for (std::size_t i = 0; i < M * K; ++i) A[i] = static_cast<float>(i % 17) * 0.03125f - 0.25f;
    for (std::size_t i = 0; i < K * N; ++i) B[i] = static_cast<float>(i % 13) * 0.03125f - 0.1875f;
    for (std::size_t j = 0; j < N; ++j) bias[j] = static_cast<float>(j % 9) * 0.125f - 0.5f;

    GemmCtx ctx{A, B, bias, C, M, N, K, workers};
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (std::size_t w = 0; w < WARMUP; ++w) {
        dispatch_apply_f(workers, q, &ctx, gemm_worker);
    }
    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t it = 0; it < ITERS; ++it) {
        dispatch_apply_f(workers, q, &ctx, gemm_worker);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(ITERS);

    double chk = 0.0;
    for (std::size_t idx = 0; idx < M * N; idx += 997) chk += static_cast<double>(C[idx]);
    std::printf("%.6f\n%.6f\n", ms, chk);

    std::free(A);
    std::free(B);
    std::free(bias);
    std::free(C);
    return 0;
}
