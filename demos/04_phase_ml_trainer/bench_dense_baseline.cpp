// Fair C++20 + Apple Accelerate (cblas_sgemm) Dense 2-Layer Residual SwiGLU Baseline
// Matches Flagship Demo 4 Part 2 identically: D = 4096, B = 16, 6 linear projections
// (Layer 1: Wg1, Wu1, Wd1; Layer 2: Wg2, Wu2, Wd2), SiLU/SwiGLU + decoupled AdamW.
// Compiled with: clang++ -std=c++20 -O3 -mcpu=native -framework Accelerate
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <dispatch/dispatch.h>
#include <vector>

struct DenseLinearAdamW {
    size_t D;
    std::vector<float> W, m, v;
    uint64_t step = 0;

    DenseLinearAdamW(size_t dim, uint64_t seed)
        : D(dim), W(dim * dim), m(dim * dim, 0.0f), v(dim * dim, 0.0f) {
        uint64_t s = seed ^ 0x9E3779B97F4A7C15ULL;
        const float scale = std::sqrt(2.0f / static_cast<float>(dim)) * 0.25f;
        for (size_t i = 0; i < dim * dim; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = static_cast<float>((s >> 40) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
            W[i] = (u * 2.0f - 1.0f) * scale;
        }
    }

    // Y[B, D] = X[B, D] @ W[D, D]
    void forward(const float* X, float* Y, size_t B) const {
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            static_cast<int>(B), static_cast<int>(D), static_cast<int>(D),
            1.0f, X, static_cast<int>(D),
            W.data(), static_cast<int>(D),
            0.0f, Y, static_cast<int>(D));
    }

    // dX = dY @ W^T, dW = X^T @ dY (using shared scratch dW_buf), decoupled AdamW update
    void backward_adamw(const float* X, const float* dY, float* dX, float* dW_buf, size_t B, float lr, float wd) {
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            static_cast<int>(B), static_cast<int>(D), static_cast<int>(D),
            1.0f, dY, static_cast<int>(D),
            W.data(), static_cast<int>(D),
            0.0f, dX, static_cast<int>(D));
        cblas_sgemm(
            CblasRowMajor, CblasTrans, CblasNoTrans,
            static_cast<int>(D), static_cast<int>(D), static_cast<int>(B),
            1.0f, X, static_cast<int>(D),
            dY, static_cast<int>(D),
            0.0f, dW_buf, static_cast<int>(D));

        step += 1;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(step));
        const float decay = 1.0f - lr * wd;
        const size_t N = D * D;
        const size_t chunks = 16;
        const size_t per = (N + chunks - 1) / chunks;
        float* w_ptr = W.data();
        const float* g_ptr = dW_buf;
        float* m_ptr = m.data();
        float* v_ptr = v.data();
        dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            size_t lo = c * per;
            size_t hi = std::min(N, lo + per);
            for (size_t i = lo; i < hi; ++i) {
                float g = g_ptr[i];
                float mi = b1 * m_ptr[i] + (1.0f - b1) * g;
                float vi = b2 * v_ptr[i] + (1.0f - b2) * g * g;
                m_ptr[i] = mi;
                v_ptr[i] = vi;
                float mhat = mi / bc1;
                float vhat = vi / bc2;
                w_ptr[i] = w_ptr[i] * decay - lr * mhat / (std::sqrt(vhat) + eps);
            }
        });
    }
};

static inline float silu(float z) {
    float cz = std::clamp(z, -15.0f, 15.0f);
    return z / (1.0f + std::exp(-cz));
}

static inline void swiglu_bwd(float g, float u, float ds, float& dg, float& du) {
    bool is_clamped = (g > 15.0f || g < -15.0f);
    float cz = std::clamp(g, -15.0f, 15.0f);
    float sig = 1.0f / (1.0f + std::exp(-cz));
    float silu_g = g * sig;
    float dsilu = is_clamped ? sig : (sig * (1.0f + g * (1.0f - sig)));
    dg = ds * u * dsilu;
    du = ds * silu_g;
}

static inline void par_swiglu_fwd(const float* g, const float* u, float* s, size_t n) {
    constexpr size_t chunks = 16;
    const size_t per = (n + chunks - 1) / chunks;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        size_t lo = c * per, hi = std::min(n, lo + per);
        for (size_t i = lo; i < hi; ++i) s[i] = silu(g[i]) * u[i];
    });
}

static inline void par_swiglu_bwd(const float* g, const float* u, const float* ds, float* dg, float* du, size_t n) {
    constexpr size_t chunks = 16;
    const size_t per = (n + chunks - 1) / chunks;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        size_t lo = c * per, hi = std::min(n, lo + per);
        for (size_t i = lo; i < hi; ++i) swiglu_bwd(g[i], u[i], ds[i], dg[i], du[i]);
    });
}

int main() {
    constexpr size_t B = 16;
    constexpr size_t D = 4096;
    constexpr size_t BD = B * D;
    constexpr size_t N_STEPS = 80;

    DenseLinearAdamW wg1(D, 101), wu1(D, 202), wd1(D, 303);
    DenseLinearAdamW wg2(D, 404), wu2(D, 505), wd2(D, 606);

    std::vector<float> x_in(BD), y_tgt(BD);
    for (size_t b = 0; b < B; ++b) {
        double fb = static_cast<double>(b) + 1.0;
        double phase_b = fb * 0.23;
        for (size_t j = 0; j < D; ++j) {
            double fj = static_cast<double>(j) * 0.015625;
            double xv = 0.60 * std::sin(fj + phase_b) + 0.35 * std::cos(fj * 0.5 - phase_b * 0.7);
            double delta = 0.45 * std::sin(fj * 0.5 + phase_b * 1.1) + 0.25 * std::cos(fj * 0.25 + phase_b);
            x_in[b * D + j] = static_cast<float>(xv);
            y_tgt[b * D + j] = static_cast<float>(xv + delta);
        }
    }

    std::vector<float> g1(BD), u1(BD), s1(BD), d1(BD), h1(BD);
    std::vector<float> g2(BD), u2(BD), s2(BD), d2(BD), y_out(BD);
    std::vector<float> dy(BD), ds2(BD), dg2(BD), du2(BD), dh1_g(BD), dh1_u(BD), dh1(BD);
    std::vector<float> ds1(BD), dg1(BD), du1(BD), dx_tmp(BD);
    std::vector<float> shared_dW(D * D, 0.0f);

    std::vector<double> step_ms;
    step_ms.reserve(48);
    double loss_start = 0.0, loss_end = 0.0;
    const float inv_bd = 2.0f / static_cast<float>(BD);

    for (size_t step = 0; step < N_STEPS; ++step) {
        auto t0 = std::chrono::steady_clock::now();
        const float lr = (step < 40) ? 0.0004f : 0.00012f;
        const float wd = 0.0001f;

        wg1.forward(x_in.data(), g1.data(), B);
        wu1.forward(x_in.data(), u1.data(), B);
        par_swiglu_fwd(g1.data(), u1.data(), s1.data(), BD);
        wd1.forward(s1.data(), d1.data(), B);
        for (size_t i = 0; i < BD; ++i) h1[i] = x_in[i] + d1[i];

        wg2.forward(h1.data(), g2.data(), B);
        wu2.forward(h1.data(), u2.data(), B);
        par_swiglu_fwd(g2.data(), u2.data(), s2.data(), BD);
        wd2.forward(s2.data(), d2.data(), B);
        double sum_sq = 0.0;
        for (size_t i = 0; i < BD; ++i) {
            y_out[i] = h1[i] + d2[i];
            double diff = static_cast<double>(y_out[i] - y_tgt[i]);
            sum_sq += diff * diff;
            dy[i] = static_cast<float>(diff) * inv_bd;
        }
        double mse = sum_sq / static_cast<double>(BD);
        if (step == 0) loss_start = mse;
        loss_end = mse;

        wd2.backward_adamw(s2.data(), dy.data(), ds2.data(), shared_dW.data(), B, lr, wd);
        par_swiglu_bwd(g2.data(), u2.data(), ds2.data(), dg2.data(), du2.data(), BD);
        wg2.backward_adamw(h1.data(), dg2.data(), dh1_g.data(), shared_dW.data(), B, lr, wd);
        wu2.backward_adamw(h1.data(), du2.data(), dh1_u.data(), shared_dW.data(), B, lr, wd);
        for (size_t i = 0; i < BD; ++i) dh1[i] = dy[i] + dh1_g[i] + dh1_u[i];

        wd1.backward_adamw(s1.data(), dh1.data(), ds1.data(), shared_dW.data(), B, lr, wd);
        par_swiglu_bwd(g1.data(), u1.data(), ds1.data(), dg1.data(), du1.data(), BD);
        wg1.backward_adamw(x_in.data(), dg1.data(), dx_tmp.data(), shared_dW.data(), B, lr, wd);
        wu1.backward_adamw(x_in.data(), du1.data(), dx_tmp.data(), shared_dW.data(), B, lr, wd);

        auto t1 = std::chrono::steady_clock::now();
        if (step >= 32) {
            step_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }

    std::sort(step_ms.begin(), step_ms.end());
    std::printf("=== Fair C++20/Accelerate Dense 2-Layer SwiGLU Baseline (D=4096, B=16) ===\n");
    std::printf("dense_params=%zu\n", 6 * D * D);
    std::printf("loss_start=%.8f\n", loss_start);
    std::printf("loss_end=%.8f\n", loss_end);
    std::printf("mse_drop_x=%.2f\n", loss_start / (loss_end + 1e-18));
    std::printf("step_p50_ms=%.4f\n", step_ms[23]);
    std::printf("step_p95_ms=%.4f\n", step_ms[45]);
    return 0;
}
