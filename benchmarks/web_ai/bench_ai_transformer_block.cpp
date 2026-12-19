#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

constexpr std::size_t SEQ = 128;
constexpr std::size_t D_MODEL = 256;
constexpr std::size_t N_HEADS = 8;
constexpr std::size_t HEAD_DIM = 32;
constexpr std::size_t HALF_DIM = 16;
constexpr std::size_t D_FF = 512;
constexpr std::size_t N_LAYERS = 2;
constexpr double LN_10000 = 9.210340371976184;

void qkv_proj_phase(
    const double* __restrict__ x,
    double* __restrict__ x_norm,
    double* __restrict__ q,
    double* __restrict__ k,
    double* __restrict__ v,
    const double* __restrict__ w_norm_attn,
    const double* __restrict__ wq,
    const double* __restrict__ wk,
    const double* __restrict__ wv
) {
    constexpr double inv_d_model = 1.0 / 256.0;
    for (std::size_t t = 0; t < SEQ; ++t) {
        const std::size_t t_off = t * D_MODEL;
        double ss = 0.0;
        for (std::size_t j = 0; j < D_MODEL; ++j) {
            const double xv = x[t_off + j];
            ss += xv * xv;
        }
        const double inv_rms = 1.0 / std::sqrt(ss * inv_d_model + 0.00001);
        for (std::size_t j = 0; j < D_MODEL; ++j) {
            x_norm[t_off + j] = x[t_off + j] * inv_rms * w_norm_attn[j];
        }
        for (std::size_t o = 0; o < D_MODEL; ++o) {
            const std::size_t w_off = o * D_MODEL;
            double acc_q = 0.0;
            double acc_k = 0.0;
            double acc_v = 0.0;
            for (std::size_t j = 0; j < D_MODEL; ++j) {
                const double xj = x_norm[t_off + j];
                acc_q += xj * wq[w_off + j];
                acc_k += xj * wk[w_off + j];
                acc_v += xj * wv[w_off + j];
            }
            q[t_off + o] = acc_q;
            k[t_off + o] = acc_k;
            v[t_off + o] = acc_v;
        }
    }
}

void rope_phase(
    double* __restrict__ q,
    double* __restrict__ k,
    const double* __restrict__ rope_cos,
    const double* __restrict__ rope_sin
) {
    for (std::size_t t = 0; t < SEQ; ++t) {
        const std::size_t t_off = t * D_MODEL;
        const std::size_t r_off = t * HALF_DIM;
        for (std::size_t h = 0; h < N_HEADS; ++h) {
            const std::size_t base = t_off + h * HEAD_DIM;
            for (std::size_t p = 0; p < HALF_DIM; ++p) {
                const double c = rope_cos[r_off + p];
                const double s = rope_sin[r_off + p];
                const std::size_t idx0 = base + p * 2;
                const std::size_t idx1 = idx0 + 1;
                const double q0 = q[idx0];
                const double q1 = q[idx1];
                q[idx0] = q0 * c - q1 * s;
                q[idx1] = q0 * s + q1 * c;
                const double k0 = k[idx0];
                const double k1 = k[idx1];
                k[idx0] = k0 * c - k1 * s;
                k[idx1] = k0 * s + k1 * c;
            }
        }
    }
}

void attention_phase(
    const double* __restrict__ q,
    const double* __restrict__ k,
    const double* __restrict__ v,
    double* __restrict__ attn_out,
    double scale_attn
) {
    for (std::size_t th = 0; th < SEQ * N_HEADS; ++th) {
        const std::size_t t = th / N_HEADS;
        const std::size_t h = th % N_HEADS;
        const std::size_t h_off = h * HEAD_DIM;
        const std::size_t out_base = th * HEAD_DIM;
        const std::size_t q_base = t * D_MODEL + h_off;
        for (std::size_t d = 0; d < HEAD_DIM; ++d) {
            attn_out[out_base + d] = 0.0;
        }
        double m = -1.0e30;
        double l = 0.0;
        const std::size_t s_end = t + 1;
        for (std::size_t s = 0; s < s_end; ++s) {
            const std::size_t k_base = s * D_MODEL + h_off;
            double dot = 0.0;
            for (std::size_t d = 0; d < HEAD_DIM; ++d) {
                dot += q[q_base + d] * k[k_base + d];
            }
            const double score = dot * scale_attn;
            if (score > m) {
                const double alpha = std::exp(m - score);
                l = l * alpha + 1.0;
                for (std::size_t d = 0; d < HEAD_DIM; ++d) {
                    attn_out[out_base + d] = attn_out[out_base + d] * alpha + v[k_base + d];
                }
                m = score;
            } else {
                const double w = std::exp(score - m);
                l = l + w;
                for (std::size_t d = 0; d < HEAD_DIM; ++d) {
                    attn_out[out_base + d] = attn_out[out_base + d] + w * v[k_base + d];
                }
            }
        }
        const double inv_l = 1.0 / l;
        for (std::size_t d = 0; d < HEAD_DIM; ++d) {
            attn_out[out_base + d] = attn_out[out_base + d] * inv_l;
        }
    }
}

void out_proj_ffn_phase(
    double* __restrict__ x,
    double* __restrict__ x_norm,
    const double* __restrict__ attn_out,
    double* __restrict__ hidden,
    const double* __restrict__ wo,
    const double* __restrict__ w_norm_ffn,
    const double* __restrict__ w_gate,
    const double* __restrict__ w_up,
    const double* __restrict__ w_down
) {
    constexpr double inv_d_model = 1.0 / 256.0;
    for (std::size_t t = 0; t < SEQ; ++t) {
        const std::size_t t_off = t * D_MODEL;
        const std::size_t h_off = t * D_FF;
        for (std::size_t o = 0; o < D_MODEL; ++o) {
            const std::size_t w_off = o * D_MODEL;
            double acc_o = 0.0;
            for (std::size_t j = 0; j < D_MODEL; ++j) {
                acc_o += attn_out[t_off + j] * wo[w_off + j];
            }
            x[t_off + o] = x[t_off + o] + acc_o;
        }
        double ss = 0.0;
        for (std::size_t j = 0; j < D_MODEL; ++j) {
            const double xv = x[t_off + j];
            ss += xv * xv;
        }
        const double inv_rms = 1.0 / std::sqrt(ss * inv_d_model + 0.00001);
        for (std::size_t j = 0; j < D_MODEL; ++j) {
            x_norm[t_off + j] = x[t_off + j] * inv_rms * w_norm_ffn[j];
        }
        for (std::size_t o = 0; o < D_FF; ++o) {
            const std::size_t w_off = o * D_MODEL;
            double acc_g = 0.0;
            double acc_u = 0.0;
            for (std::size_t j = 0; j < D_MODEL; ++j) {
                const double xj = x_norm[t_off + j];
                acc_g += xj * w_gate[w_off + j];
                acc_u += xj * w_up[w_off + j];
            }
            const double silu_g = acc_g / (1.0 + std::exp(-acc_g));
            hidden[h_off + o] = silu_g * acc_u;
        }
        for (std::size_t o = 0; o < D_MODEL; ++o) {
            const std::size_t w_off = o * D_FF;
            double acc_d = 0.0;
            for (std::size_t j = 0; j < D_FF; ++j) {
                acc_d += hidden[h_off + j] * w_down[w_off + j];
            }
            x[t_off + o] = x[t_off + o] + acc_d;
        }
    }
}

}  // namespace

int main() {
    std::vector<double> x(SEQ * D_MODEL, 0.0);
    std::vector<double> x_norm(SEQ * D_MODEL, 0.0);
    std::vector<double> q(SEQ * D_MODEL, 0.0);
    std::vector<double> k(SEQ * D_MODEL, 0.0);
    std::vector<double> v(SEQ * D_MODEL, 0.0);
    std::vector<double> attn_out(SEQ * D_MODEL, 0.0);
    std::vector<double> hidden(SEQ * D_FF, 0.0);

    std::vector<double> w_norm_attn(D_MODEL, 0.0);
    std::vector<double> w_norm_ffn(D_MODEL, 0.0);
    std::vector<double> wq(D_MODEL * D_MODEL, 0.0);
    std::vector<double> wk(D_MODEL * D_MODEL, 0.0);
    std::vector<double> wv(D_MODEL * D_MODEL, 0.0);
    std::vector<double> wo(D_MODEL * D_MODEL, 0.0);
    std::vector<double> w_gate(D_FF * D_MODEL, 0.0);
    std::vector<double> w_up(D_FF * D_MODEL, 0.0);
    std::vector<double> w_down(D_MODEL * D_FF, 0.0);
    std::vector<double> rope_cos(SEQ * HALF_DIM, 0.0);
    std::vector<double> rope_sin(SEQ * HALF_DIM, 0.0);

    for (std::size_t i = 0; i < SEQ * D_MODEL; ++i) {
        x[i] = (static_cast<double>((i * 17 + 13) % 251) - 125.0) * 0.008;
    }
    for (std::size_t d = 0; d < D_MODEL; ++d) {
        w_norm_attn[d] = 0.9 + static_cast<double>(d % 23) * 0.01;
        w_norm_ffn[d] = 0.85 + static_cast<double>(d % 29) * 0.01;
    }
    for (std::size_t o = 0; o < D_MODEL; ++o) {
        for (std::size_t j = 0; j < D_MODEL; ++j) {
            const std::size_t idx = o * D_MODEL + j;
            wq[idx] = (static_cast<double>((o * 13 + j * 7 + 3) % 31) - 15.0) * 0.004;
            wk[idx] = (static_cast<double>((o * 11 + j * 19 + 5) % 31) - 15.0) * 0.004;
            wv[idx] = (static_cast<double>((o * 23 + j * 5 + 7) % 31) - 15.0) * 0.004;
            wo[idx] = (static_cast<double>((o * 29 + j * 17 + 11) % 31) - 15.0) * 0.004;
        }
    }
    for (std::size_t o = 0; o < D_FF; ++o) {
        for (std::size_t j = 0; j < D_MODEL; ++j) {
            const std::size_t idx = o * D_MODEL + j;
            w_gate[idx] = (static_cast<double>((o * 31 + j * 13 + 1) % 31) - 15.0) * 0.004;
            w_up[idx] = (static_cast<double>((o * 17 + j * 29 + 2) % 31) - 15.0) * 0.004;
        }
    }
    for (std::size_t o = 0; o < D_MODEL; ++o) {
        for (std::size_t j = 0; j < D_FF; ++j) {
            const std::size_t idx = o * D_FF + j;
            w_down[idx] = (static_cast<double>((o * 19 + j * 37 + 4) % 31) - 15.0) * 0.0028;
        }
    }
    for (std::size_t t = 0; t < SEQ; ++t) {
        for (std::size_t p = 0; p < HALF_DIM; ++p) {
            const double freq = std::exp(-((2.0 * static_cast<double>(p)) / 32.0) * LN_10000);
            const double angle = static_cast<double>(t) * freq;
            rope_cos[t * HALF_DIM + p] = std::cos(angle);
            rope_sin[t * HALF_DIM + p] = std::sin(angle);
        }
    }

    const double scale_attn = 1.0 / std::sqrt(32.0);
    for (std::size_t layer = 0; layer < N_LAYERS; ++layer) {
        qkv_proj_phase(x.data(), x_norm.data(), q.data(), k.data(), v.data(), w_norm_attn.data(), wq.data(), wk.data(), wv.data());
        rope_phase(q.data(), k.data(), rope_cos.data(), rope_sin.data());
        attention_phase(q.data(), k.data(), v.data(), attn_out.data(), scale_attn);
        out_proj_ffn_phase(x.data(), x_norm.data(), attn_out.data(), hidden.data(), wo.data(), w_norm_ffn.data(), w_gate.data(), w_up.data(), w_down.data());
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < SEQ * D_MODEL; ++i) {
        sum += x[i] * (1.0 + static_cast<double>(i % 7) * 0.125);
    }
    std::cout << static_cast<std::int64_t>(sum * 1000.0) << "\n";
    return 0;
}
