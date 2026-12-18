#!/usr/bin/env python3
"""Real-Time Robotics & Scientific Control Benchmark: Batched Discrete-Time LQR / Riccati Optimal Control (NumPy Vectorized)."""
import numpy as np


def main() -> None:
    n = 4096
    horizon = 64
    passes = 4
    dt = 0.05

    q0, q1, q2, q3, q4, q5 = 4.0, 4.0, 2.5, 0.6, 0.6, 0.35
    r0, r1 = 0.45, 0.30

    k = np.arange(n, dtype=np.int64)
    kf = k.astype(np.float64) * 0.000244140625
    km1 = ((k * 17) & 63).astype(np.float64) * 0.015625
    km2 = ((k * 31 + 7) & 63).astype(np.float64) * 0.015625

    dv = 0.96 - 0.04 * kf
    dw = 0.92 - 0.05 * km1
    gx = 0.35 + 0.10 * kf
    gy = 0.08 * (km2 - 0.5)
    kth = -0.06 - 0.03 * kf

    b30 = 0.04 + 0.015 * km1
    b31 = 0.012 * (kf - 0.5)
    b40 = 0.18 + 0.04 * kf
    b41 = 0.015 * (km2 - 0.5)
    b50 = 0.01 * (km1 - 0.5)
    b51 = 0.22 + 0.05 * km2

    x0 = (kf - 0.5) * 2.4
    x1 = (km1 - 0.5) * 2.0
    x2 = (km2 - 0.5) * 0.4
    x3 = (km2 - 0.5) * 0.8
    x4 = (kf - 0.5) * 0.6
    x5 = (km1 - 0.5) * 0.3

    total_cost = np.zeros(n, dtype=np.float64)
    final_trace = np.zeros(n, dtype=np.float64)

    k13 = k * 13
    k19 = k * 19

    for p_idx in range(passes):
        pf = float(p_idx) * 0.25
        a32 = gx + 0.02 * pf
        a42 = gy - 0.01 * pf
        a52 = kth - 0.005 * pf

        p00 = np.full(n, q0 * 1.5, dtype=np.float64)
        p01 = np.zeros(n, dtype=np.float64)
        p02 = np.zeros(n, dtype=np.float64)
        p03 = np.zeros(n, dtype=np.float64)
        p04 = np.zeros(n, dtype=np.float64)
        p05 = np.zeros(n, dtype=np.float64)
        p11 = np.full(n, q1 * 1.5, dtype=np.float64)
        p12 = np.zeros(n, dtype=np.float64)
        p13 = np.zeros(n, dtype=np.float64)
        p14 = np.zeros(n, dtype=np.float64)
        p15 = np.zeros(n, dtype=np.float64)
        p22 = np.full(n, q2 * 1.5, dtype=np.float64)
        p23 = np.zeros(n, dtype=np.float64)
        p24 = np.zeros(n, dtype=np.float64)
        p25 = np.zeros(n, dtype=np.float64)
        p33 = np.full(n, q3 * 1.5, dtype=np.float64)
        p34 = np.zeros(n, dtype=np.float64)
        p35 = np.zeros(n, dtype=np.float64)
        p44 = np.full(n, q4 * 1.5, dtype=np.float64)
        p45 = np.zeros(n, dtype=np.float64)
        p55 = np.full(n, q5 * 1.5, dtype=np.float64)

        k00 = k01 = k02 = k03 = k04 = k05 = np.zeros(n, dtype=np.float64)
        k10 = k11 = k12 = k13_g = k14 = k15 = np.zeros(n, dtype=np.float64)

        for _ in range(horizon):
            m02 = p02 + a32 * p03 + a42 * p04 + a52 * p05
            m12 = p12 + a32 * p13 + a42 * p14 + a52 * p15
            m22 = p22 + a32 * p23 + a42 * p24 + a52 * p25
            m32 = p23 + a32 * p33 + a42 * p34 + a52 * p35
            m42 = p24 + a32 * p34 + a42 * p44 + a52 * p45
            m52 = p25 + a32 * p35 + a42 * p45 + a52 * p55

            m03 = dt * p00 + dv * p03
            m13 = dt * p01 + dv * p13
            m23 = dt * p02 + dv * p23
            m33 = dt * p03 + dv * p33
            m43 = dt * p04 + dv * p34
            m53 = dt * p05 + dv * p35

            m04 = dt * p01 + dv * p04
            m14 = dt * p11 + dv * p14
            m24 = dt * p12 + dv * p24
            m34 = dt * p13 + dv * p34
            m44 = dt * p14 + dv * p44
            m54 = dt * p15 + dv * p45

            m05 = dt * p02 + dw * p05
            m15 = dt * p12 + dw * p15
            m25 = dt * p22 + dw * p25
            m35 = dt * p23 + dw * p35
            m45 = dt * p24 + dw * p45
            m55 = dt * p25 + dw * p55

            apa00, apa01, apa02, apa03, apa04, apa05 = p00, p01, m02, m03, m04, m05
            apa11, apa12, apa13, apa14, apa15 = p11, m12, m13, m14, m15
            apa22 = m22 + a32 * m32 + a42 * m42 + a52 * m52
            apa23 = m23 + a32 * m33 + a42 * m43 + a52 * m53
            apa24 = m24 + a32 * m34 + a42 * m44 + a52 * m54
            apa25 = m25 + a32 * m35 + a42 * m45 + a52 * m55
            apa33 = dt * m03 + dv * m33
            apa34 = dt * m04 + dv * m34
            apa35 = dt * m05 + dv * m35
            apa44 = dt * m14 + dv * m44
            apa45 = dt * m15 + dv * m45
            apa55 = dt * m25 + dw * m55

            g00 = b30 * p03 + b40 * p04 + b50 * p05
            g01 = b30 * p13 + b40 * p14 + b50 * p15
            g02 = b30 * m32 + b40 * m42 + b50 * m52
            g03 = b30 * m33 + b40 * m43 + b50 * m53
            g04 = b30 * m34 + b40 * m44 + b50 * m54
            g05 = b30 * m35 + b40 * m45 + b50 * m55

            g10 = b31 * p03 + b41 * p04 + b51 * p05
            g11 = b31 * p13 + b41 * p14 + b51 * p15
            g12 = b31 * m32 + b41 * m42 + b51 * m52
            g13 = b31 * m33 + b41 * m43 + b51 * m53
            g14 = b31 * m34 + b41 * m44 + b51 * m54
            g15 = b31 * m35 + b41 * m45 + b51 * m55

            pb30 = p33 * b30 + p34 * b40 + p35 * b50
            pb40 = p34 * b30 + p44 * b40 + p45 * b50
            pb50 = p35 * b30 + p45 * b40 + p55 * b50

            pb31 = p33 * b31 + p34 * b41 + p35 * b51
            pb41 = p34 * b31 + p44 * b41 + p45 * b51
            pb51 = p35 * b31 + p45 * b41 + p55 * b51

            s00 = r0 + b30 * pb30 + b40 * pb40 + b50 * pb50
            s01 = b30 * pb31 + b40 * pb41 + b50 * pb51
            s11 = r1 + b31 * pb31 + b41 * pb41 + b51 * pb51

            inv_det = 1.0 / (s00 * s11 - s01 * s01)
            si00 = s11 * inv_det
            si01 = -s01 * inv_det
            si11 = s00 * inv_det

            k00 = si00 * g00 + si01 * g10
            k01 = si00 * g01 + si01 * g11
            k02 = si00 * g02 + si01 * g12
            k03 = si00 * g03 + si01 * g13
            k04 = si00 * g04 + si01 * g14
            k05 = si00 * g05 + si01 * g15

            k10 = si01 * g00 + si11 * g10
            k11 = si01 * g01 + si11 * g11
            k12 = si01 * g02 + si11 * g12
            k13_g = si01 * g03 + si11 * g13
            k14 = si01 * g04 + si11 * g14
            k15 = si01 * g05 + si11 * g15

            p00 = q0 + apa00 - (g00 * k00 + g10 * k10)
            p01 = apa01 - (g00 * k01 + g10 * k11)
            p02 = apa02 - (g00 * k02 + g10 * k12)
            p03 = apa03 - (g00 * k03 + g10 * k13_g)
            p04 = apa04 - (g00 * k04 + g10 * k14)
            p05 = apa05 - (g00 * k05 + g10 * k15)

            p11 = q1 + apa11 - (g01 * k01 + g11 * k11)
            p12 = apa12 - (g01 * k02 + g11 * k12)
            p13 = apa13 - (g01 * k03 + g11 * k13_g)
            p14 = apa14 - (g01 * k04 + g11 * k14)
            p15 = apa15 - (g01 * k05 + g11 * k15)

            p22 = q2 + apa22 - (g02 * k02 + g12 * k12)
            p23 = apa23 - (g02 * k03 + g12 * k13_g)
            p24 = apa24 - (g02 * k04 + g12 * k14)
            p25 = apa25 - (g02 * k05 + g12 * k15)

            p33 = q3 + apa33 - (g03 * k03 + g13 * k13_g)
            p34 = apa34 - (g03 * k04 + g13 * k14)
            p35 = apa35 - (g03 * k05 + g13 * k15)

            p44 = q4 + apa44 - (g04 * k04 + g14 * k14)
            p45 = apa45 - (g04 * k05 + g14 * k15)

            p55 = q5 + apa55 - (g05 * k05 + g15 * k15)

        p11_off = p_idx * 11
        p23_off = p_idx * 23
        for s in range(horizon):
            sf = float(s) * 0.015625
            ref_x = 0.5 * (1.0 - sf) + 0.15 * pf
            ref_y = -0.3 * sf + 0.1 * (kf - 0.5)

            e0 = x0 - ref_x
            e1 = x1 - ref_y
            e2 = x2
            e3 = x3
            e4 = x4
            e5 = x5

            u0 = np.clip(-(k00 * e0 + k01 * e1 + k02 * e2 + k03 * e3 + k04 * e4 + k05 * e5), -4.0, 4.0)
            u1 = np.clip(-(k10 * e0 + k11 * e1 + k12 * e2 + k13_g * e3 + k14 * e4 + k15 * e5), -3.0, 3.0)

            stage_cost = (
                q0 * e0 * e0 + q1 * e1 * e1 + q2 * e2 * e2 + q3 * e3 * e3 + q4 * e4 * e4 + q5 * e5 * e5
                + r0 * u0 * u0 + r1 * u1 * u1
            )
            total_cost = total_cost + stage_cost * dt

            dist_vx = (((k13 + s * 29 + p11_off) & 31).astype(np.float64) - 15.5) * 0.0008
            dist_om = (((k19 + s * 17 + p23_off) & 31).astype(np.float64) - 15.5) * 0.0006

            nx0 = x0 + dt * x3
            nx1 = x1 + dt * x4
            nx2 = x2 + dt * x5
            nx3 = a32 * x2 + dv * x3 + b30 * u0 + b31 * u1 + dist_vx
            nx4 = a42 * x2 + dv * x4 + b40 * u0 + b41 * u1
            nx5 = a52 * x2 + dw * x5 + b50 * u0 + b51 * u1 + dist_om

            x0, x1, x2, x3, x4, x5 = nx0, nx1, nx2, nx3, nx4, nx5

        final_trace = p00 + p11 + p22 + p33 + p44 + p55

    vals = (total_cost + final_trace * 0.05 + x0 + x1) * 100.0
    chk = int(np.sum(vals.astype(np.int64)))
    print(chk)


if __name__ == "__main__":
    main()
