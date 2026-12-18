#!/usr/bin/env python3
import numpy as np


def run_transformer_fused(
    x: np.ndarray,
    gate: np.ndarray,
    up: np.ndarray,
    gamma: np.ndarray,
    layers: int,
) -> np.ndarray:
    inv_d = np.float32(1.0 / x.shape[1])
    eps = np.float32(0.00001)
    quarter = np.float32(0.25)
    one = np.float32(1.0)
    out = np.empty_like(x)

    for layer in range(layers):
        lscale = np.float32(1.0 + np.float32(layer) * np.float32(0.01))
        ss = np.sum(x * x, axis=1, keepdims=True, dtype=np.float32)
        inv_rms = (one / np.sqrt((ss * inv_d + eps).astype(np.float64))).astype(np.float32)
        xn = x * inv_rms * gamma[None, :] * lscale
        g = gate + xn * quarter
        silu_g = g / (one + np.abs(g))
        out = x + silu_g * up

    return out


def main() -> None:
    seq_len = 2048
    d_model = 1024
    total = seq_len * d_model

    c = np.arange(d_model, dtype=np.uint64)
    gamma = (np.float32(0.8) + (c & np.uint64(31)).astype(np.float32) * np.float32(0.0125)).astype(np.float32)

    idx = np.arange(total, dtype=np.uint64)
    x = (((idx & np.uint64(255)).astype(np.float32) - np.float32(128.0)) * np.float32(0.015625)).reshape(seq_len, d_model)
    gate = (((idx & np.uint64(127)).astype(np.float32) - np.float32(64.0)) * np.float32(0.015625)).reshape(seq_len, d_model)
    up = (((idx & np.uint64(63)).astype(np.float32) - np.float32(32.0)) * np.float32(0.03125)).reshape(seq_len, d_model)

    out = run_transformer_fused(x, gate, up, gamma, 16).reshape(-1)
    acc = float(np.sum(out[::64].astype(np.float64)))
    print(int(acc * 1000.0))


if __name__ == "__main__":
    main()
