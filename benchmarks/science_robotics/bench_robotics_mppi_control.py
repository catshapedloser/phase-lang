#!/usr/bin/env python3
"""Real-Time Robotics MPPI Trajectory Controller Benchmark (NumPy Vectorized)."""
import numpy as np


def main() -> None:
    rollouts = 4096
    horizon = 64
    ticks = 20
    dt = 0.05
    goal_x = 8.0
    goal_y = 6.0
    obs_x = 4.0
    obs_y = 3.2
    obs_r = 1.4

    k = np.arange(rollouts, dtype=np.int64)
    kf = k.astype(np.float64) * 0.000244140625
    k37 = k * 37

    total_chk = 0
    rob_x = 0.0
    rob_y = 0.0
    rob_v = 1.0
    rob_th = 0.35

    for t in range(ticks):
        t_off = float(t) * 0.017
        steer_base = (kf - 0.5) * 1.4 + t_off * 0.1
        accel_base = ((k37 + t * 13) & 63).astype(np.float64) * 0.03125 - 1.0

        x = np.full(rollouts, rob_x, dtype=np.float64)
        y = np.full(rollouts, rob_y, dtype=np.float64)
        v = np.full(rollouts, rob_v, dtype=np.float64)
        th = np.full(rollouts, rob_th, dtype=np.float64)
        cost = np.zeros(rollouts, dtype=np.float64)

        for h in range(horizon):
            hf = float(h) * 0.015625
            w = steer_base * (1.0 - 0.3 * hf)
            a = accel_base * (1.0 - 0.2 * hf)

            th2 = th * th
            sth = th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333))
            cth = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664)

            x = x + v * cth * dt
            y = y + v * sth * dt
            v = np.clip(v + a * dt, 0.2, 4.5)
            th = np.clip(th + w * dt, -1.5, 1.5)

            gx = goal_x - x
            gy = goal_y - y
            gdist = np.sqrt(gx * gx + gy * gy + 0.0001)

            ox = x - obs_x
            oy = y - obs_y
            odist = np.sqrt(ox * ox + oy * oy + 0.0001)
            pen = np.where(odist < obs_r, (obs_r - odist) * 25.0, 0.0)

            cost = cost + gdist * 0.4 + pen + w * w * 0.15 + a * a * 0.08

        best_k = int(np.argmin(cost))
        best_c = float(cost[best_k])
        bw = float(steer_base[best_k])
        ba = float(accel_base[best_k])

        th2 = rob_th * rob_th
        sth = rob_th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333))
        cth = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664)
        rob_x += rob_v * cth * dt
        rob_y += rob_v * sth * dt
        rob_v = min(4.5, max(0.2, rob_v + ba * dt))
        rob_th = min(1.5, max(-1.5, rob_th + bw * dt))

        total_chk += int(best_c * 100.0) + best_k

    print(total_chk)


if __name__ == "__main__":
    main()
