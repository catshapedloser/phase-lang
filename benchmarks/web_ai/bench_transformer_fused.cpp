#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

static void run_transformer_fused(
    const float* __restrict x,
    const float* __restrict gate,
    const float* __restrict up,
    const float* __restrict gamma,
    float* __restrict out,
    std::size_t seq_len,
    std::size_t d_model,
    std::size_t layers
) {
    const float inv_d = 1.0f / static_cast<float>(d_model);
    for (std::size_t layer = 0; layer < layers; ++layer) {
        const float lscale = 1.0f + (static_cast<float>(layer) * 0.01f);
        for (std::size_t row = 0; row < seq_len; ++row) {
            const std::size_t base = row * d_model;
            float ss = 0.0f;
            for (std::size_t c = 0; c < d_model; ++c) {
                float v = x[base + c];
                ss += v * v;
            }
            float inv_rms = 1.0f / std::sqrt(ss * inv_d + 0.00001f);
            for (std::size_t c = 0; c < d_model; ++c) {
                float xv = x[base + c];
                float xn = xv * inv_rms * gamma[c] * lscale;
                float g = gate[base + c] + xn * 0.25f;
                float ag = g >= 0.0f ? g : -g;
                float silu_g = g / (1.0f + ag);
                out[base + c] = xv + silu_g * up[base + c];
            }
        }
    }
}

int main() {
    constexpr std::size_t seq_len = 2048;
    constexpr std::size_t d_model = 1024;
    constexpr std::size_t total = seq_len * d_model;
    std::vector<float> x(total);
    std::vector<float> gate(total);
    std::vector<float> up(total);
    std::vector<float> gamma(d_model);
    std::vector<float> out(total, 0.0f);

    for (std::size_t c = 0; c < d_model; ++c) {
        gamma[c] = 0.8f + static_cast<float>(c & 31u) * 0.0125f;
    }
    for (std::size_t i = 0; i < total; ++i) {
        float k = static_cast<float>(i & 255u);
        x[i] = (k - 128.0f) * 0.015625f;
        gate[i] = (static_cast<float>(i & 127u) - 64.0f) * 0.015625f;
        up[i] = (static_cast<float>(i & 63u) - 32.0f) * 0.03125f;
    }

    run_transformer_fused(x.data(), gate.data(), up.data(), gamma.data(), out.data(), seq_len, d_model, 16);

    double acc = 0.0;
    for (std::size_t i = 0; i < total; ++i) {
        if ((i & 63u) == 0u) {
            acc += static_cast<double>(out[i]);
        }
    }
    std::cout << static_cast<long long>(acc * 1000.0) << '\n';
    return 0;
}
