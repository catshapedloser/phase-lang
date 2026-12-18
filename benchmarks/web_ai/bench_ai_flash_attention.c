#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void run_flash_attention(
    const float *restrict q,
    const float *restrict k,
    const float *restrict v,
    float *restrict out,
    float *restrict tile_scores,
    size_t n_heads,
    size_t seq_len,
    size_t head_dim,
    size_t bc
) {
    const float inv_sqrt_d = 1.0f / (float)sqrt((double)head_dim);
    const float neg_inf = -1000000000.0f;

    for (size_t h = 0; h < n_heads; ++h) {
        const size_t head_row_base = h * seq_len;
        for (size_t qi = 0; qi < seq_len; ++qi) {
            const size_t q_row = head_row_base + qi;
            const size_t q_base = q_row * head_dim;
            const size_t ts_base = q_row * bc;
            for (size_t d = 0; d < head_dim; ++d) {
                out[q_base + d] = 0.0f;
            }
            float m_i = neg_inf;
            float l_i = 0.0f;
            const size_t causal_len = qi + 1;
            for (size_t k_start = 0; k_start < causal_len; k_start += bc) {
                float m_tile = neg_inf;
                for (size_t t = 0; t < bc; ++t) {
                    const size_t kj = k_start + t;
                    if (kj < causal_len) {
                        const size_t k_base = (head_row_base + kj) * head_dim;
                        float dot = 0.0f;
                        for (size_t d = 0; d < head_dim; ++d) {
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
                    const float alpha = (float)exp((double)(m_i - m_new));
                    for (size_t d = 0; d < head_dim; ++d) {
                        out[q_base + d] *= alpha;
                    }
                    l_i *= alpha;
                }
                for (size_t t = 0; t < bc; ++t) {
                    const size_t kj = k_start + t;
                    if (kj < causal_len) {
                        const float p = (float)exp((double)(tile_scores[ts_base + t] - m_new));
                        l_i += p;
                        const size_t v_base = (head_row_base + kj) * head_dim;
                        for (size_t d = 0; d < head_dim; ++d) {
                            out[q_base + d] += p * v[v_base + d];
                        }
                    }
                }
                m_i = m_new;
            }
            const float inv_l = 1.0f / l_i;
            for (size_t d = 0; d < head_dim; ++d) {
                out[q_base + d] *= inv_l;
            }
        }
    }
}

int main(void) {
    const size_t n_heads = 8;
    const size_t seq_len = 512;
    const size_t head_dim = 64;
    const size_t bc = 32;
    const size_t total_rows = n_heads * seq_len;
    const size_t total = total_rows * head_dim;

    float *q = (float *)malloc(total * sizeof(float));
    float *k = (float *)malloc(total * sizeof(float));
    float *v = (float *)malloc(total * sizeof(float));
    float *out = (float *)malloc(total * sizeof(float));
    float *tile_scores = (float *)malloc(total_rows * bc * sizeof(float));
    if (!q || !k || !v || !out || !tile_scores) return 1;

    for (size_t i = 0; i < total; ++i) {
        float mix1 = (float)((i * 37u + (i >> 5) * 17u + 13u) & 255u);
        float mix2 = (float)((i * 53u + (i >> 6) * 29u + 7u) & 255u);
        float mix3 = (float)((i * 19u + (i >> 4) * 11u + 23u) & 127u);
        q[i] = (mix1 - 128.0f) * 0.015625f;
        k[i] = (mix2 - 128.0f) * 0.015625f;
        v[i] = (mix3 - 64.0f) * 0.03125f;
        out[i] = 0.0f;
    }
    for (size_t i = 0; i < total_rows * bc; ++i) {
        tile_scores[i] = 0.0f;
    }

    run_flash_attention(q, k, v, out, tile_scores, n_heads, seq_len, head_dim, bc);

    double acc = 0.0;
    for (size_t i = 0; i < total; ++i) {
        if ((i & 31u) == 0u) {
            acc += (double)out[i];
        }
    }
    printf("%lld\n", (long long)(acc * 1000.0));

    free(q); free(k); free(v); free(out); free(tile_scores);
    return 0;
}
