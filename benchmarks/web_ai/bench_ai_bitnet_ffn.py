import math

T_COUNT = 512
D_MODEL = 128
D_FF = 256
N_LAYERS = 2

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def run_numpy() -> int:
    idx = np.arange(T_COUNT * D_MODEL, dtype=np.int64)
    x = (((idx * 17 + 13) % 251).astype(np.float64) - 125.0) * 0.008
    x = x.reshape(T_COUNT, D_MODEL)

    j_idx = np.arange(D_MODEL, dtype=np.int64)
    gamma = 0.85 + (j_idx % 31).astype(np.float64) * 0.01

    o_col = np.arange(D_FF, dtype=np.int64)[:, None]
    k_row = np.arange(D_MODEL, dtype=np.int64)[None, :]
    w_gate = (((o_col * 31 + k_row * 17 + (o_col % 7) * (k_row % 5) + 1) % 3) - 1).astype(np.int8)
    w_up = (((o_col * 23 + k_row * 29 + (o_col % 11) * (k_row % 7) + 2) % 3) - 1).astype(np.int8)

    j_col = np.arange(D_MODEL, dtype=np.int64)[:, None]
    o_row = np.arange(D_FF, dtype=np.int64)[None, :]
    w_down = (((j_col * 19 + o_row * 37 + (j_col % 13) * (o_row % 5)) % 3) - 1).astype(np.int8)

    scale_up = 1.0 / math.sqrt(float(D_MODEL))
    scale_down = 1.0 / math.sqrt(float(D_FF))
    inv_d_model = 1.0 / float(D_MODEL)

    for _ in range(N_LAYERS):
        ss = np.sum(x * x, axis=1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ss * inv_d_model + 0.00001)
        x_norm = x * inv_rms * gamma
        g = (x_norm @ w_gate.astype(np.float64).T) * scale_up
        u = (x_norm @ w_up.astype(np.float64).T) * scale_up
        hidden = (g / (1.0 + np.exp(-g))) * u
        x = x + (hidden @ w_down.astype(np.float64).T) * scale_down

    weights = 1.0 + (idx % 7).astype(np.float64) * 0.125
    total = float(np.sum(x.ravel() * weights))
    return int(total * 1000.0)


def run_pure_python() -> int:
    x = [(((i * 17 + 13) % 251) - 125.0) * 0.008 for i in range(T_COUNT * D_MODEL)]
    x_norm = [0.0] * (T_COUNT * D_MODEL)
    hidden = [0.0] * (T_COUNT * D_FF)
    gamma = [0.85 + (j % 31) * 0.01 for j in range(D_MODEL)]
    w_gate = [
        ((o * 31 + k * 17 + (o % 7) * (k % 5) + 1) % 3) - 1
        for o in range(D_FF)
        for k in range(D_MODEL)
    ]
    w_up = [
        ((o * 23 + k * 29 + (o % 11) * (k % 7) + 2) % 3) - 1
        for o in range(D_FF)
        for k in range(D_MODEL)
    ]
    w_down = [
        ((j * 19 + o * 37 + (j % 13) * (o % 5)) % 3) - 1
        for j in range(D_MODEL)
        for o in range(D_FF)
    ]

    scale_up = 1.0 / math.sqrt(float(D_MODEL))
    scale_down = 1.0 / math.sqrt(float(D_FF))
    inv_d_model = 1.0 / float(D_MODEL)

    for _ in range(N_LAYERS):
        for t in range(T_COUNT):
            t_off = t * D_MODEL
            h_off = t * D_FF
            ss = 0.0
            for j in range(D_MODEL):
                v = x[t_off + j]
                ss += v * v
            inv_rms = 1.0 / math.sqrt(ss * inv_d_model + 0.00001)
            for j in range(D_MODEL):
                x_norm[t_off + j] = x[t_off + j] * inv_rms * gamma[j]
            for o in range(D_FF):
                w_off = o * D_MODEL
                acc_g = 0.0
                acc_u = 0.0
                for k in range(D_MODEL):
                    xk = x_norm[t_off + k]
                    acc_g += xk * w_gate[w_off + k]
                    acc_u += xk * w_up[w_off + k]
                g = acc_g * scale_up
                u = acc_u * scale_up
                hidden[h_off + o] = (g / (1.0 + math.exp(-g))) * u
            for j in range(D_MODEL):
                wd_off = j * D_FF
                acc_d = 0.0
                for o in range(D_FF):
                    acc_d += hidden[h_off + o] * w_down[wd_off + o]
                x[t_off + j] += acc_d * scale_down

    total = 0.0
    for i in range(T_COUNT * D_MODEL):
        total += x[i] * (1.0 + (i % 7) * 0.125)
    return int(total * 1000.0)


def main() -> None:
    if HAS_NUMPY:
        print(run_numpy())
    else:
        print(run_pure_python())


if __name__ == "__main__":
    main()
