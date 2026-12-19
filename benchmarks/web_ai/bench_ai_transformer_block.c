#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define SEQ 128
#define D_MODEL 256
#define N_HEADS 8
#define HEAD_DIM 32
#define HALF_DIM 16
#define D_FF 512
#define N_LAYERS 2
#define LN_10000 9.210340371976184

static void qkv_proj_phase(
    const double *restrict x,
    double *restrict x_norm,
    double *restrict q,
    double *restrict k,
    double *restrict v,
    const double *restrict w_norm_attn,
    const double *restrict wq,
    const double *restrict wk,
    const double *restrict wv
) {
    const double inv_d_model = 1.0 / 256.0;
    for (size_t t = 0; t < SEQ; t++) {
        const size_t t_off = t * D_MODEL;
        double ss = 0.0;
        for (size_t j = 0; j < D_MODEL; j++) {
            double xv = x[t_off + j];
            ss += xv * xv;
        }
        double inv_rms = 1.0 / sqrt(ss * inv_d_model + 0.00001);
        for (size_t j = 0; j < D_MODEL; j++) {
            x_norm[t_off + j] = x[t_off + j] * inv_rms * w_norm_attn[j];
        }
        for (size_t o = 0; o < D_MODEL; o++) {
            const size_t w_off = o * D_MODEL;
            double acc_q = 0.0;
            double acc_k = 0.0;
            double acc_v = 0.0;
            for (size_t j = 0; j < D_MODEL; j++) {
                double xj = x_norm[t_off + j];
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

static void rope_phase(
    double *restrict q,
    double *restrict k,
    const double *restrict rope_cos,
    const double *restrict rope_sin
) {
    for (size_t t = 0; t < SEQ; t++) {
        const size_t t_off = t * D_MODEL;
        const size_t r_off = t * HALF_DIM;
        for (size_t h = 0; h < N_HEADS; h++) {
            const size_t base = t_off + h * HEAD_DIM;
            for (size_t p = 0; p < HALF_DIM; p++) {
                double c = rope_cos[r_off + p];
                double s = rope_sin[r_off + p];
                size_t idx0 = base + p * 2;
                size_t idx1 = idx0 + 1;
                double q0 = q[idx0];
                double q1 = q[idx1];
                q[idx0] = q0 * c - q1 * s;
                q[idx1] = q0 * s + q1 * c;
                double k0 = k[idx0];
                double k1 = k[idx1];
                k[idx0] = k0 * c - k1 * s;
                k[idx1] = k0 * s + k1 * c;
            }
        }
    }
}

static void attention_phase(
    const double *restrict q,
    const double *restrict k,
    const double *restrict v,
    double *restrict attn_out,
    double scale_attn
) {
    for (size_t th = 0; th < (size_t)(SEQ * N_HEADS); th++) {
        const size_t t = th / N_HEADS;
        const size_t h = th % N_HEADS;
        const size_t h_off = h * HEAD_DIM;
        const size_t out_base = th * HEAD_DIM;
        const size_t q_base = t * D_MODEL + h_off;
        for (size_t d = 0; d < HEAD_DIM; d++) {
            attn_out[out_base + d] = 0.0;
        }
        double m = -1.0e30;
        double l = 0.0;
        const size_t s_end = t + 1;
        for (size_t s = 0; s < s_end; s++) {
            const size_t k_base = s * D_MODEL + h_off;
            double dot = 0.0;
            for (size_t d = 0; d < HEAD_DIM; d++) {
                dot += q[q_base + d] * k[k_base + d];
            }
            double score = dot * scale_attn;
            if (score > m) {
                double alpha = exp(m - score);
                l = l * alpha + 1.0;
                for (size_t d = 0; d < HEAD_DIM; d++) {
                    attn_out[out_base + d] = attn_out[out_base + d] * alpha + v[k_base + d];
                }
                m = score;
            } else {
                double w = exp(score - m);
                l = l + w;
                for (size_t d = 0; d < HEAD_DIM; d++) {
                    attn_out[out_base + d] = attn_out[out_base + d] + w * v[k_base + d];
                }
            }
        }
        double inv_l = 1.0 / l;
        for (size_t d = 0; d < HEAD_DIM; d++) {
            attn_out[out_base + d] = attn_out[out_base + d] * inv_l;
        }
    }
}

static void out_proj_ffn_phase(
    double *restrict x,
    double *restrict x_norm,
    const double *restrict attn_out,
    double *restrict hidden,
    const double *restrict wo,
    const double *restrict w_norm_ffn,
    const double *restrict w_gate,
    const double *restrict w_up,
    const double *restrict w_down
) {
    const double inv_d_model = 1.0 / 256.0;
    for (size_t t = 0; t < SEQ; t++) {
        const size_t t_off = t * D_MODEL;
        const size_t h_off = t * D_FF;
        for (size_t o = 0; o < D_MODEL; o++) {
            const size_t w_off = o * D_MODEL;
            double acc_o = 0.0;
            for (size_t j = 0; j < D_MODEL; j++) {
                acc_o += attn_out[t_off + j] * wo[w_off + j];
            }
            x[t_off + o] = x[t_off + o] + acc_o;
        }
        double ss = 0.0;
        for (size_t j = 0; j < D_MODEL; j++) {
            double xv = x[t_off + j];
            ss += xv * xv;
        }
        double inv_rms = 1.0 / sqrt(ss * inv_d_model + 0.00001);
        for (size_t j = 0; j < D_MODEL; j++) {
            x_norm[t_off + j] = x[t_off + j] * inv_rms * w_norm_ffn[j];
        }
        for (size_t o = 0; o < D_FF; o++) {
            const size_t w_off = o * D_MODEL;
            double acc_g = 0.0;
            double acc_u = 0.0;
            for (size_t j = 0; j < D_MODEL; j++) {
                double xj = x_norm[t_off + j];
                acc_g += xj * w_gate[w_off + j];
                acc_u += xj * w_up[w_off + j];
            }
            double silu_g = acc_g / (1.0 + exp(-acc_g));
            hidden[h_off + o] = silu_g * acc_u;
        }
        for (size_t o = 0; o < D_MODEL; o++) {
            const size_t w_off = o * D_FF;
            double acc_d = 0.0;
            for (size_t j = 0; j < D_FF; j++) {
                acc_d += hidden[h_off + j] * w_down[w_off + j];
            }
            x[t_off + o] = x[t_off + o] + acc_d;
        }
    }
}

int main(void) {
    double *x = (double *)malloc((size_t)(SEQ * D_MODEL) * sizeof(double));
    double *x_norm = (double *)malloc((size_t)(SEQ * D_MODEL) * sizeof(double));
    double *q = (double *)malloc((size_t)(SEQ * D_MODEL) * sizeof(double));
    double *k = (double *)malloc((size_t)(SEQ * D_MODEL) * sizeof(double));
    double *v = (double *)malloc((size_t)(SEQ * D_MODEL) * sizeof(double));
    double *attn_out = (double *)malloc((size_t)(SEQ * D_MODEL) * sizeof(double));
    double *hidden = (double *)malloc((size_t)(SEQ * D_FF) * sizeof(double));

    double *w_norm_attn = (double *)malloc((size_t)D_MODEL * sizeof(double));
    double *w_norm_ffn = (double *)malloc((size_t)D_MODEL * sizeof(double));
    double *wq = (double *)malloc((size_t)(D_MODEL * D_MODEL) * sizeof(double));
    double *wk = (double *)malloc((size_t)(D_MODEL * D_MODEL) * sizeof(double));
    double *wv = (double *)malloc((size_t)(D_MODEL * D_MODEL) * sizeof(double));
    double *wo = (double *)malloc((size_t)(D_MODEL * D_MODEL) * sizeof(double));
    double *w_gate = (double *)malloc((size_t)(D_FF * D_MODEL) * sizeof(double));
    double *w_up = (double *)malloc((size_t)(D_FF * D_MODEL) * sizeof(double));
    double *w_down = (double *)malloc((size_t)(D_MODEL * D_FF) * sizeof(double));
    double *rope_cos = (double *)malloc((size_t)(SEQ * HALF_DIM) * sizeof(double));
    double *rope_sin = (double *)malloc((size_t)(SEQ * HALF_DIM) * sizeof(double));

    for (size_t i = 0; i < (size_t)(SEQ * D_MODEL); i++) {
        x[i] = ((double)((i * 17 + 13) % 251) - 125.0) * 0.008;
        x_norm[i] = 0.0;
        q[i] = 0.0;
        k[i] = 0.0;
        v[i] = 0.0;
        attn_out[i] = 0.0;
    }
    for (size_t i = 0; i < (size_t)(SEQ * D_FF); i++) {
        hidden[i] = 0.0;
    }
    for (size_t d = 0; d < D_MODEL; d++) {
        w_norm_attn[d] = 0.9 + (double)(d % 23) * 0.01;
        w_norm_ffn[d] = 0.85 + (double)(d % 29) * 0.01;
    }
    for (size_t o = 0; o < D_MODEL; o++) {
        for (size_t j = 0; j < D_MODEL; j++) {
            size_t idx = o * D_MODEL + j;
            wq[idx] = ((double)((o * 13 + j * 7 + 3) % 31) - 15.0) * 0.004;
            wk[idx] = ((double)((o * 11 + j * 19 + 5) % 31) - 15.0) * 0.004;
            wv[idx] = ((double)((o * 23 + j * 5 + 7) % 31) - 15.0) * 0.004;
            wo[idx] = ((double)((o * 29 + j * 17 + 11) % 31) - 15.0) * 0.004;
        }
    }
    for (size_t o = 0; o < D_FF; o++) {
        for (size_t j = 0; j < D_MODEL; j++) {
            size_t idx = o * D_MODEL + j;
            w_gate[idx] = ((double)((o * 31 + j * 13 + 1) % 31) - 15.0) * 0.004;
            w_up[idx] = ((double)((o * 17 + j * 29 + 2) % 31) - 15.0) * 0.004;
        }
    }
    for (size_t o = 0; o < D_MODEL; o++) {
        for (size_t j = 0; j < D_FF; j++) {
            size_t idx = o * D_FF + j;
            w_down[idx] = ((double)((o * 19 + j * 37 + 4) % 31) - 15.0) * 0.0028;
        }
    }
    for (size_t t = 0; t < SEQ; t++) {
        for (size_t p = 0; p < HALF_DIM; p++) {
            double freq = exp(-((2.0 * (double)p) / 32.0) * LN_10000);
            double angle = (double)t * freq;
            rope_cos[t * HALF_DIM + p] = cos(angle);
            rope_sin[t * HALF_DIM + p] = sin(angle);
        }
    }

    const double scale_attn = 1.0 / sqrt(32.0);
    for (size_t layer = 0; layer < N_LAYERS; layer++) {
        qkv_proj_phase(x, x_norm, q, k, v, w_norm_attn, wq, wk, wv);
        rope_phase(q, k, rope_cos, rope_sin);
        attention_phase(q, k, v, attn_out, scale_attn);
        out_proj_ffn_phase(x, x_norm, attn_out, hidden, wo, w_norm_ffn, w_gate, w_up, w_down);
    }

    double sum = 0.0;
    for (size_t i = 0; i < (size_t)(SEQ * D_MODEL); i++) {
        sum += x[i] * (1.0 + (double)(i % 7) * 0.125);
    }
    printf("%lld\n", (long long)(sum * 1000.0));

    free(x);
    free(x_norm);
    free(q);
    free(k);
    free(v);
    free(attn_out);
    free(hidden);
    free(w_norm_attn);
    free(w_norm_ffn);
    free(wq);
    free(wk);
    free(wv);
    free(wo);
    free(w_gate);
    free(w_up);
    free(w_down);
    free(rope_cos);
    free(rope_sin);
    return 0;
}
