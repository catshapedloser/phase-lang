#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

static void run_flash_attention(
    const float* __restrict q,
    const float* __restrict k,
    const float* __restrict v,
    float* __restrict out,
    float* __restrict tile_scores,
    std::size_t n_heads,
    std::size_t seq_len,
    std::size_t head_dim,
    std::size_t bc
) {
    const float inv_sqrt_d = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(head_dim)));
    constexpr float neg_inf = -1000000000.0f;

    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t head_row_base = h * seq_len;
        for (std::size_t qi = 0; qi < seq_len; ++qi) {
            const std::size_t q_row = head_row_base + qi;
            const std::size_t q_base = q_row * head_dim;
            const std::size_t ts_base = q_row * bc;
            for (std::size_t d = 0; d < head_dim; ++d) {
                out[q_base + d] = 0.0f;
            }
            float m_i = neg_inf;
            float l_i = 0.0f;
            const std::size_t causal_len = qi + 1;
            for (std::size_t k_start = 0; k_start < causal_len; k_start += bc) {
                float m_tile = neg_inf;
                for (std::size_t t = 0; t < bc; ++t) {
                    const std::size_t kj = k_start + t;
                    if (kj < causal_len) {
                        const std::size_t k_base = (head_row_base + kj) * head_dim;
                        float dot = 0.0f;
                        for (std::size_t d = 0; d < head_dim; ++d) {
                            dot += q[q_base + d] * k[k_base + d];
                        }
                        const float s = dot * inv_sqrt_d;
                        tile_scores[ts_base + t] = s;
                        if (s > m_tile) {
                            m_tile = s;
                        }
                    }
                }
                const float m_new = m_tile > m_i ? m_tile : m_i;
                if (k_start > 0) {
                    const float alpha = static_cast<float>(std::exp(static_cast<double>(m_i - m_new)));
                    for (std::size_t d = 0; d < head_dim; ++d) {
                        out[q_base + d] *= alpha;
                    }
                    l_i *= alpha;
                }
                for (std::size_t t = 0; t < bc; ++t) {
                    const std::size_t kj = k_start + t;
                    if (kj < causal_len) {
                        const float p = static_cast<float>(std::exp(static_cast<double>(tile_scores[ts_base + t] - m_new)));
                        l_i += p;
                        const std::size_t v_base = (head_row_base + kj) * head_dim;
                        for (std::size_t d = 0; d < head_dim; ++d) {
                            out[q_base + d] += p * v[v_base + d];
                        }
                    }
                }
                m_i = m_new;
            }
            const float inv_l = 1.0f / l_i;
            for (std::size_t d = 0; d < head_dim; ++d) {
                out[q_base + d] *= inv_l;
            }
        }
    }
}

int main() {
    constexpr std::size_t n_heads = 8;
    constexpr std::size_t seq_len = 512;
    constexpr std::size_t head_dim = 64;
    constexpr std::size_t bc = 32;
    constexpr std::size_t total_rows = n_heads * seq_len;
    constexpr std::size_t total = total_rows * head_dim;

    std::vector<float> q(total);
    std::vector<float> k(total);
    std::vector<float> v(total);
    std::vector<float> out(total, 0.0f);
    std::vector<float> tile_scores(total_rows * bc, 0.0f);

    for (std::size_t i = 0; i < total; ++i) {
        float mix1 = static_cast<float>((i * 37u + (i >> 5) * 17u + 13u) & 255u);
        float mix2 = static_cast<float>((i * 53u + (i >> 6) * 29u + 7u) & 255u);
        float mix3 = static_cast<float>((i * 19u + (i >> 4) * 11u + 23u) & 127u);
        q[i] = (mix1 - 128.0f) * 0.015625f;
        k[i] = (mix2 - 128.0f) * 0.015625f;
        v[i] = (mix3 - 64.0f) * 0.03125f;
    }

    run_flash_attention(q.data(), k.data(), v.data(), out.data(), tile_scores.data(),
                        n_heads, seq_len, head_dim, bc);

    double acc = 0.0;
    for (std::size_t i = 0; i < total; ++i) {
        if ((i & 31u) == 0u) {
            acc += static_cast<double>(out[i]);
        }
    }
    std::cout << static_cast<long long>(acc * 1000.0) << '\n';
    return 0;
}
