#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

static void accelerate_gemm_bias_relu(
    const float *A, const float *B, const float *bias, float *C,
    std::size_t M, std::size_t N, std::size_t K
) {
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        1.0f, A, static_cast<int>(K), B, static_cast<int>(N),
        0.0f, C, static_cast<int>(N)
    );
    float32x4_t vz = vdupq_n_f32(0.0f);
    for (std::size_t i = 0; i < M; ++i) {
        float *crow = C + i * N;
        for (std::size_t j = 0; j + 4 <= N; j += 4) {
            float32x4_t v = vaddq_f32(vld1q_f32(crow + j), vld1q_f32(bias + j));
            vst1q_f32(crow + j, vmaxq_f32(v, vz));
        }
    }
}

int main() {
    constexpr std::size_t M = 1024, N = 1024, K = 1024;
    constexpr std::size_t WARMUP = 3, ITERS = 25;

    float *A = static_cast<float *>(std::aligned_alloc(128, M * K * sizeof(float)));
    float *B = static_cast<float *>(std::aligned_alloc(128, K * N * sizeof(float)));
    float *bias = static_cast<float *>(std::aligned_alloc(128, N * sizeof(float)));
    float *C = static_cast<float *>(std::aligned_alloc(128, M * N * sizeof(float)));

    for (std::size_t i = 0; i < M * K; ++i) A[i] = static_cast<float>(i % 17) * 0.03125f - 0.25f;
    for (std::size_t i = 0; i < K * N; ++i) B[i] = static_cast<float>(i % 13) * 0.03125f - 0.1875f;
    for (std::size_t j = 0; j < N; ++j) bias[j] = static_cast<float>(j % 9) * 0.125f - 0.5f;

    for (std::size_t w = 0; w < WARMUP; ++w) accelerate_gemm_bias_relu(A, B, bias, C, M, N, K);
    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t it = 0; it < ITERS; ++it) accelerate_gemm_bias_relu(A, B, bias, C, M, N, K);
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
