import math
import numpy as np

SEQ = 128
D_MODEL = 256
N_HEADS = 8
HEAD_DIM = 32
HALF_DIM = 16
D_FF = 512
N_LAYERS = 2
LN_10000 = 9.210340371976184


def run_numpy() -> int:
    idx = np.arange(SEQ * D_MODEL, dtype=np.int64)
    x = (((idx * 17 + 13) % 251).astype(np.float64) - 125.0) * 0.008
    x = x.reshape(SEQ, D_MODEL)

    d = np.arange(D_MODEL, dtype=np.int64)
    w_norm_attn = 0.9 + (d % 23).astype(np.float64) * 0.01
    w_norm_ffn = 0.85 + (d % 29).astype(np.float64) * 0.01

    o_m = np.arange(D_MODEL, dtype=np.int64)[:, None]
    j_m = np.arange(D_MODEL, dtype=np.int64)[None, :]
    wq = (((o_m * 13 + j_m * 7 + 3) % 31).astype(np.float64) - 15.0) * 0.004
    wk = (((o_m * 11 + j_m * 19 + 5) % 31).astype(np.float64) - 15.0) * 0.004
    wv = (((o_m * 23 + j_m * 5 + 7) % 31).astype(np.float64) - 15.0) * 0.004
    wo = (((o_m * 29 + j_m * 17 + 11) % 31).astype(np.float64) - 15.0) * 0.004

    o_ff = np.arange(D_FF, dtype=np.int64)[:, None]
    w_gate = (((o_ff * 31 + j_m * 13 + 1) % 31).astype(np.float64) - 15.0) * 0.004
    w_up = (((o_ff * 17 + j_m * 29 + 2) % 31).astype(np.float64) - 15.0) * 0.004

    j_ff = np.arange(D_FF, dtype=np.int64)[None, :]
    w_down = (((o_m * 19 + j_ff * 37 + 4) % 31).astype(np.float64) - 15.0) * 0.0028

    t_idx = np.arange(SEQ, dtype=np.float64)[:, None]
    p_idx = np.arange(HALF_DIM, dtype=np.float64)[None, :]
    freqs = np.exp(-((2.0 * p_idx) / 32.0) * LN_10000)
    angles = t_idx * freqs
    rope_cos = np.cos(angles)[:, None, :]
    rope_sin = np.sin(angles)[:, None, :]

    inv_d_model = 1.0 / 256.0
    scale_attn = 1.0 / math.sqrt(32.0)
    causal_mask = np.triu(np.ones((SEQ, SEQ), dtype=bool), k=1)

    for _ in range(N_LAYERS):
        # 1. Pre-Attention RMSNorm
        ss = np.sum(x * x, axis=1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ss * inv_d_model + 0.00001)
        x_norm = x * inv_rms * w_norm_attn

        # 2. Q, K, V projections + RoPE
        q = (x_norm @ wq.T).reshape(SEQ, N_HEADS, HEAD_DIM)
        k = (x_norm @ wk.T).reshape(SEQ, N_HEADS, HEAD_DIM)
        v = (x_norm @ wv.T).reshape(SEQ, N_HEADS, HEAD_DIM)

        q0 = q[:, :, 0::2].copy()
        q1 = q[:, :, 1::2].copy()
        q[:, :, 0::2] = q0 * rope_cos - q1 * rope_sin
        q[:, :, 1::2] = q0 * rope_sin + q1 * rope_cos

        k0 = k[:, :, 0::2].copy()
        k1 = k[:, :, 1::2].copy()
        k[:, :, 0::2] = k0 * rope_cos - k1 * rope_sin
        k[:, :, 1::2] = k0 * rope_sin + k1 * rope_cos

        # 3. Causal Multi-Head Scaled Dot-Product Attention (stable softmax)
        qh = np.transpose(q, (1, 0, 2))  # (H, S, D)
        kh = np.transpose(k, (1, 0, 2))
        vh = np.transpose(v, (1, 0, 2))
        scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) * scale_attn
        scores[:, causal_mask] = -1.0e30
        m = np.max(scores, axis=-1, keepdims=True)
        exps = np.exp(scores - m)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        attn_h = np.matmul(probs, vh)
        attn_out = np.transpose(attn_h, (1, 0, 2)).reshape(SEQ, D_MODEL)

        # Output projection + residual
        x = x + (attn_out @ wo.T)

        # 4. Pre-FFN RMSNorm + SwiGLU FFN + residual
        ss = np.sum(x * x, axis=1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ss * inv_d_model + 0.00001)
        x_norm = x * inv_rms * w_norm_ffn
        g = x_norm @ w_gate.T
        u = x_norm @ w_up.T
        hidden = (g / (1.0 + np.exp(-g))) * u
        x = x + (hidden @ w_down.T)

    weights = 1.0 + (idx % 7).astype(np.float64) * 0.125
    total = float(np.sum(x.ravel() * weights))
    return int(total * 1000.0)


if __name__ == "__main__":
    print(run_numpy())
