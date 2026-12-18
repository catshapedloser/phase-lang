#!/usr/bin/env python3
"""Real-Time Robotics EKF-SLAM Pose & Landmark Filter Benchmark (NumPy Vectorized)."""
import numpy as np


def main() -> None:
    n = 2048
    steps = 64
    dt = 0.05
    q_pos = 0.0025
    q_th = 0.001
    r_noise = 0.04
    b_noise = 0.02
    lm_gain = 0.06

    k = np.arange(n, dtype=np.int64)
    kf = k.astype(np.float64) * 0.00048828125
    x = (kf - 0.5) * 0.8
    y = ((k * 29) & 63).astype(np.float64) * 0.0125 - 0.4
    th = (kf - 0.5) * 0.5

    p00 = np.full(n, 0.15, dtype=np.float64)
    p01 = np.full(n, 0.01, dtype=np.float64)
    p02 = np.full(n, 0.005, dtype=np.float64)
    p11 = np.full(n, 0.15, dtype=np.float64)
    p12 = np.full(n, -0.005, dtype=np.float64)
    p22 = np.full(n, 0.08, dtype=np.float64)

    lx = [
        2.4 + kf * 0.2,
        5.2 - kf * 0.15,
        4.1 + kf * 0.1,
        7.6 - kf * 0.2,
    ]
    ly = [
        1.6 - kf * 0.1,
        -1.4 + kf * 0.2,
        3.8 - kf * 0.15,
        2.1 + kf * 0.1,
    ]

    k17 = k * 17
    k13 = k * 13
    k23 = k * 23

    for s in range(steps):
        sf = float(s) * 0.015625
        v = 1.1 + 0.35 * kf - 0.2 * sf
        w = (kf - 0.5) * 0.65 + (((k17 + s * 31) & 31).astype(np.float64) - 15.5) * 0.012

        th2 = th * th
        sth = th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333))
        cth = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664)

        x = x + v * cth * dt
        y = y + v * sth * dt
        th = np.clip(th + w * dt, -1.4, 1.4)

        f02 = -v * sth * dt
        f12 = v * cth * dt
        np00 = p00 + 2.0 * f02 * p02 + f02 * f02 * p22 + q_pos
        np01 = p01 + f12 * p02 + f02 * p12 + f02 * f12 * p22
        np02 = p02 + f02 * p22
        np11 = p11 + 2.0 * f12 * p12 + f12 * f12 * p22 + q_pos
        np12 = p12 + f12 * p22
        np22 = p22 + q_th
        p00, p01, p02, p11, p12, p22 = np00, np01, np02, np11, np12, np22

        pth2 = th * th
        psth = th * (1.0 - pth2 * (0.16666666666666666 - pth2 * 0.008333333333333333))
        pcth = 1.0 - pth2 * (0.5 - pth2 * 0.041666666666666664)

        s7 = s * 7
        s11 = s * 11
        for j in range(4):
            lxj = lx[j]
            lyj = ly[j]
            dx = lxj - x
            dy = lyj - y
            q = dx * dx + dy * dy + 0.01
            r_pred = np.sqrt(q)
            inv_r = 1.0 / r_pred
            inv_q = 1.0 / q
            b_pred = (dy * pcth - dx * psth) * inv_r

            noise_r = (((k13 + s7 + j * 19) & 31).astype(np.float64) - 15.5) * 0.004
            noise_b = (((k23 + s11 + j * 29) & 31).astype(np.float64) - 15.5) * 0.002
            nu_r = noise_r + 0.015 * (1.0 - sf) - 0.002 * r_pred
            nu_b = noise_b - 0.008 * (kf - 0.5) - 0.01 * b_pred

            hr0 = -dx * inv_r
            hr1 = -dy * inv_r
            hp0 = hr0 * p00 + hr1 * p01
            hp1 = hr0 * p01 + hr1 * p11
            hp2 = hr0 * p02 + hr1 * p12
            inv_sr = 1.0 / (hr0 * hp0 + hr1 * hp1 + r_noise)
            kr0 = hp0 * inv_sr
            kr1 = hp1 * inv_sr
            kr2 = hp2 * inv_sr

            x = x + kr0 * nu_r
            y = y + kr1 * nu_r
            th = th + kr2 * nu_r
            p00 = p00 - kr0 * hp0
            p01 = p01 - kr0 * hp1
            p02 = p02 - kr0 * hp2
            p11 = p11 - kr1 * hp1
            p12 = p12 - kr1 * hp2
            p22 = p22 - kr2 * hp2

            hb0 = dy * inv_q
            hb1 = -dx * inv_q
            bp0 = hb0 * p00 + hb1 * p01 - p02
            bp1 = hb0 * p01 + hb1 * p11 - p12
            bp2 = hb0 * p02 + hb1 * p12 - p22
            inv_sb = 1.0 / (hb0 * bp0 + hb1 * bp1 - bp2 + b_noise)
            kb0 = bp0 * inv_sb
            kb1 = bp1 * inv_sb
            kb2 = bp2 * inv_sb

            x = x + kb0 * nu_b
            y = y + kb1 * nu_b
            th = np.clip(th + kb2 * nu_b, -1.4, 1.4)
            p00 = np.maximum(p00 - kb0 * bp0, 0.0001)
            p01 = p01 - kb0 * bp1
            p02 = p02 - kb0 * bp2
            p11 = np.maximum(p11 - kb1 * bp1, 0.0001)
            p12 = p12 - kb1 * bp2
            p22 = np.maximum(p22 - kb2 * bp2, 0.0001)

            lx[j] = lxj + lm_gain * (nu_r * dx * inv_r - nu_b * dy * inv_r)
            ly[j] = lyj + lm_gain * (nu_r * dy * inv_r + nu_b * dx * inv_r)

    out_score = p00 + p11 + p22 + (
        lx[0] + ly[0] + lx[1] + ly[1] + lx[2] + ly[2] + lx[3] + ly[3]
    ) * 0.05
    chk = int(np.sum(((x + y + th + out_score) * 100.0).astype(np.int64)))
    print(chk)


if __name__ == "__main__":
    main()
