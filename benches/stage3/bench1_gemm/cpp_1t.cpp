#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void gemm_bias_relu_1t(
    const float * __restrict A,
    const float * __restrict B,
    const float * __restrict bias,
    float * __restrict C,
    std::size_t M, std::size_t N, std::size_t K
) {
    std::memset(C, 0, M * N * sizeof(float));
    constexpr std::size_t TILE = 64;
    for (std::size_t i0 = 0; i0 < M; i0 += TILE) {
        const std::size_t i_max = std::min(i0 + TILE, M);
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
    for (std::size_t i = 0; i < M; ++i) {
        float * __restrict crow = C + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            float v = crow[j] + bias[j];
            crow[j] = v > 0.0f ? v : 0.0f;
        }
    }
}

int main() {
    constexpr std::size_t M = 1024, N = 1024, K = 1024;
    constexpr std::size_t WARMUP = 2, ITERS = 5;

    float *A = static_cast<float *>(std::aligned_alloc(128, M * K * sizeof(float)));
    float *B = static_cast<float *>(std::aligned_alloc(128, K * N * sizeof(float)));
    float *bias = static_cast<float *>(std::aligned_alloc(128, N * sizeof(float)));
    float *C = static_cast<float *>(std::aligned_alloc(128, M * N * sizeof(float)));

    for (std::size_t i = 0; i < M * K; ++i) A[i] = static_cast<float>(i % 17) * 0.03125f - 0.25f;
    for (std::size_t i = 0; i < K * N; ++i) B[i] = static_cast<float>(i % 13) * 0.03125f - 0.1875f;
    for (std::size_t j = 0; j < N; ++j) bias[j] = static_cast<float>(j % 9) * 0.125f - 0.5f;

    for (std::size_t w = 0; w < WARMUP; ++w) {
        gemm_bias_relu_1t(A, B, bias, C, M, N, K);
    }
    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t it = 0; it < ITERS; ++it) {
        gemm_bias_relu_1t(A, B, bias, C, M, N, K);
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
