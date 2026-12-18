#!/usr/bin/env python3
import numpy as np


def run_flash_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, bc: int = 32) -> np.ndarray:
    n_heads, seq_len, head_dim = q.shape
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(head_dim)))
    out = np.zeros_like(q, dtype=np.float32)
    m_i = np.full((n_heads, seq_len, 1), -1e9, dtype=np.float32)
    l_i = np.zeros((n_heads, seq_len, 1), dtype=np.float32)

    q_idx = np.arange(seq_len)[:, None]
    for k_start in range(0, seq_len, bc):
        k_end = min(k_start + bc, seq_len)
        k_tile = k[:, k_start:k_end, :]  # (H, Bc, D)
        v_tile = v[:, k_start:k_end, :]  # (H, Bc, D)

        # Scaled dot-product for this K/V tile: (H, S, D) @ (H, D, Bc) -> (H, S, Bc)
        scores = np.matmul(q, np.swapaxes(k_tile, -1, -2)) * inv_sqrt_d
        k_idx = np.arange(k_start, k_end)[None, :]
        causal_mask = k_idx <= q_idx  # (S, Bc)
        scores = np.where(causal_mask[None, :, :], scores, np.float32(-1e9))

        m_tile = np.max(scores, axis=-1, keepdims=True)
        m_new = np.maximum(m_i, m_tile)
        if k_start > 0:
            alpha = np.exp((m_i - m_new).astype(np.float64)).astype(np.float32)
            out *= alpha
            l_i *= alpha

        p = np.where(
            causal_mask[None, :, :],
            np.exp((scores - m_new).astype(np.float64)).astype(np.float32),
            np.float32(0.0),
        )
        l_i += np.sum(p, axis=-1, keepdims=True)
        out += np.matmul(p, v_tile)
        m_i = m_new

    out /= l_i
    return out


def main() -> None:
    n_heads = 8
    seq_len = 512
    head_dim = 64
    bc = 32
    total = n_heads * seq_len * head_dim

    idx = np.arange(total, dtype=np.uint64)
    mix1 = ((idx * np.uint64(37) + (idx >> np.uint64(5)) * np.uint64(17) + np.uint64(13)) & np.uint64(255)).astype(np.float32)
    mix2 = ((idx * np.uint64(53) + (idx >> np.uint64(6)) * np.uint64(29) + np.uint64(7)) & np.uint64(255)).astype(np.float32)
    mix3 = ((idx * np.uint64(19) + (idx >> np.uint64(4)) * np.uint64(11) + np.uint64(23)) & np.uint64(127)).astype(np.float32)

    q = ((mix1 - np.float32(128.0)) * np.float32(0.015625)).reshape(n_heads, seq_len, head_dim)
    k = ((mix2 - np.float32(128.0)) * np.float32(0.015625)).reshape(n_heads, seq_len, head_dim)
    v = ((mix3 - np.float32(64.0)) * np.float32(0.03125)).reshape(n_heads, seq_len, head_dim)

    out = run_flash_attention(q, k, v, bc=bc).reshape(-1)
    acc = float(np.sum(out[::32].astype(np.float64)))
    print(int(acc * 1000.0))


if __name__ == "__main__":
    main()
