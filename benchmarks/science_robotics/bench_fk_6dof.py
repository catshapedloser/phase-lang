#!/usr/bin/env python3
"""Robotics 2M-Pose Batch 6-DOF Forward Kinematics Benchmark (NumPy Vectorized)."""
import numpy as np


def fast_sin(x: np.ndarray) -> np.ndarray:
    x2 = x * x
    return x * (1.0 - x2 * (0.16666666666666666 - x2 * 0.008333333333333333))


def fast_cos(x: np.ndarray) -> np.ndarray:
    x2 = x * x
    return 1.0 - x2 * (0.5 - x2 * 0.041666666666666664)


def main() -> None:
    n = 2_000_000
    i = np.arange(n, dtype=np.int64)
    base = (i % 1000).astype(np.float64) * 0.001 - 0.5
    q1 = base
    q2 = base * 0.8 + 0.1
    q3 = base * 0.6 - 0.2
    q4 = base * 0.5 + 0.15
    q5 = base * 0.4 - 0.1
    q6 = base * 0.3 + 0.05

    c1, s1 = fast_cos(q1), fast_sin(q1)
    c2, s2 = fast_cos(q2), fast_sin(q2)
    c23, s23 = fast_cos(q2 + q3), fast_sin(q2 + q3)
    c4, s4 = fast_cos(q4), fast_sin(q4)
    c5, s5 = fast_cos(q5), fast_sin(q5)
    c6 = fast_cos(q6)

    r_arm = 0.425 * c2 + 0.392 * c23 + 0.094 * (c23 * c5 - s23 * s5 * c4)
    z_arm = 0.089 + 0.425 * s2 + 0.392 * s23 + 0.094 * (s23 * c5 + c23 * s5 * c4)
    wrist_lat = 0.109 + 0.082 * s4 * s5 + 0.015 * c6

    out_x = c1 * r_arm - s1 * wrist_lat
    out_y = s1 * r_arm + c1 * wrist_lat
    out_z = z_arm

    chk = int(np.sum(((out_x[::500] + out_y[::500] + out_z[::500]) * 10000.0).astype(np.int64)))
    print(chk)


if __name__ == "__main__":
    main()
