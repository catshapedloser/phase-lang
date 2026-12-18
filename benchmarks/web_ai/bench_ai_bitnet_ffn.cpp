#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

constexpr std::size_t T_COUNT = 512;
constexpr std::size_t D_MODEL = 128;
constexpr std::size_t D_FF = 256;
constexpr int N_LAYERS = 2;

void bitnet_ffn_layer(
    double* __restrict x,
    double* __restrict x_norm,
    double* __restrict hidden,
    const double* __restrict gamma,
    const std::int8_t* __restrict w_gate,
    const std::int8_t* __restrict w_up,
    const std::int8_t* __restrict w_down,
    double scale_up,
    double scale_down
) {
    constexpr double inv_d_model = 1.0 / static_cast<double>(D_MODEL);
    for (std::size_t t = 0; t < T_COUNT; ++t) {
        double ss = 0.0;
        for (std::size_t j = 0; j < D_MODEL; ++j) {
            const double v = x[t * D_MODEL + j];
            ss += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(ss * inv_d_model + 0.00001);
        for (std::size_t j = 0; j < D_MODEL; ++j) {
            x_norm[t * D_MODEL + j] = x[t * D_MODEL + j] * inv_rms * gamma[j];
        }
        for (std::size_t o = 0; o < D_FF; ++o) {
            double acc_g = 0.0;
            double acc_u = 0.0;
            for (std::size_t k = 0; k < D_MODEL; ++k) {
                const double xk = x_norm[t * D_MODEL + k];
                acc_g += xk * static_cast<double>(w_gate[o * D_MODEL + k]);
                acc_u += xk * static_cast<double>(w_up[o * D_MODEL + k]);
            }
            const double g = acc_g * scale_up;
            const double u = acc_u * scale_up;
            const double silu_g = g / (1.0 + std::exp(-g));
            hidden[t * D_FF + o] = silu_g * u;
        }
        for (std::size_t j = 0; j < D_MODEL; ++j) {
            double acc_d = 0.0;
            for (std::size_t o = 0; o < D_FF; ++o) {
                acc_d += hidden[t * D_FF + o] * static_cast<double>(w_down[j * D_FF + o]);
            }
            x[t * D_MODEL + j] += acc_d * scale_down;
        }
    }
}

}  // namespace

int main() {
    std::vector<double> x(T_COUNT * D_MODEL, 0.0);
    std::vector<double> x_norm(T_COUNT * D_MODEL, 0.0);
    std::vector<double> hidden(T_COUNT * D_FF, 0.0);
    std::vector<double> gamma(D_MODEL, 0.0);
    std::vector<std::int8_t> w_gate(D_FF * D_MODEL, 0);
    std::vector<std::int8_t> w_up(D_FF * D_MODEL, 0);
    std::vector<std::int8_t> w_down(D_MODEL * D_FF, 0);

    for (std::size_t i = 0; i < T_COUNT * D_MODEL; ++i) {
        x[i] = (static_cast<double>((i * 17 + 13) % 251) - 125.0) * 0.008;
    }
    for (std::size_t j = 0; j < D_MODEL; ++j) {
        gamma[j] = 0.85 + static_cast<double>(j % 31) * 0.01;
    }
    for (std::size_t o = 0; o < D_FF; ++o) {
        for (std::size_t k = 0; k < D_MODEL; ++k) {
            const std::size_t vg = (o * 31 + k * 17 + (o % 7) * (k % 5) + 1) % 3;
            const std::size_t vu = (o * 23 + k * 29 + (o % 11) * (k % 7) + 2) % 3;
            w_gate[o * D_MODEL + k] = static_cast<std::int8_t>(vg) - 1;
            w_up[o * D_MODEL + k] = static_cast<std::int8_t>(vu) - 1;
        }
    }
    for (std::size_t j = 0; j < D_MODEL; ++j) {
        for (std::size_t o = 0; o < D_FF; ++o) {
            const std::size_t vd = (j * 19 + o * 37 + (j % 13) * (o % 5)) % 3;
            w_down[j * D_FF + o] = static_cast<std::int8_t>(vd) - 1;
        }
    }

    const double scale_up = 1.0 / std::sqrt(static_cast<double>(D_MODEL));
    const double scale_down = 1.0 / std::sqrt(static_cast<double>(D_FF));

    for (int layer = 0; layer < N_LAYERS; ++layer) {
        bitnet_ffn_layer(
            x.data(), x_norm.data(), hidden.data(), gamma.data(),
            w_gate.data(), w_up.data(), w_down.data(),
            scale_up, scale_down
        );
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < T_COUNT * D_MODEL; ++i) {
        sum += x[i] * (1.0 + static_cast<double>(i % 7) * 0.125);
    }
    std::cout << static_cast<std::int64_t>(sum * 1000.0) << '\n';
    return 0;
}
