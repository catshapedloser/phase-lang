#!/usr/bin/env python3
import numpy as np


def main():
    width = 1280
    height = 720
    total_px = width * height
    lut_len = 64
    frames = 20

    m = np.arange(lut_len, dtype=np.float32)
    mf = m * np.float32(0.015625)
    ambient_lut = np.float32(0.04) + mf * np.float32(0.08)
    diffuse_lut = np.float32(0.25) + mf * np.float32(0.65)
    spec_lut = np.float32(0.50) + mf * np.float32(0.48)

    idx = np.arange(total_px, dtype=np.int64)
    x = idx % width
    y = idx // width
    fx = (x.astype(np.float32) / np.float32(width)) * np.float32(2.0) - np.float32(1.0)
    fy = (y.astype(np.float32) / np.float32(height)) * np.float32(2.0) - np.float32(1.0)
    z2 = np.float32(1.0) - fx * fx * np.float32(0.35) - fy * fy * np.float32(0.35)
    fz = np.maximum(z2, np.float32(0.05))
    inv_len = np.float32(1.0) / (fx * fx + fy * fy + fz * fz + np.float32(0.0001))
    nx = fx * inv_len
    ny = fy * inv_len
    nz = fz * inv_len
    rough = np.float32(0.12) + ((x + y) & 31).astype(np.float32) * np.float32(0.025)
    metal = np.where(((x ^ y) & 3) == 0, np.float32(0.85), np.float32(0.10))
    shadow = np.where(((x * 7 + y * 13) & 15) < 4, np.float32(0.0), np.float32(1.0))
    mat_id = (x * 3 + y * 5) & 63

    a2 = rough * rough
    mat_gain = np.where(
        shadow < np.float32(0.5),
        ambient_lut[mat_id],
        np.where(metal > np.float32(0.5), spec_lut[mat_id], diffuse_lut[mat_id]),
    )

    total_chk = 0
    for f in range(frames):
        ff = np.float32(f) * np.float32(0.04)
        lx = np.float32(0.577) - ff * np.float32(0.2)
        ly = np.float32(0.577) + ff * np.float32(0.1)
        lz = np.float32(0.577)
        hx = lx * np.float32(0.5)
        hy = ly * np.float32(0.5)
        hz = (lz + np.float32(1.0)) * np.float32(0.5)

        ndotl = np.clip(nx * lx + ny * ly + nz * lz, np.float32(0.0), np.float32(1.0))
        ndoth = np.clip(nx * hx + ny * hy + nz * hz, np.float32(0.0), np.float32(1.0))
        denom = ndoth * ndoth * (a2 - np.float32(1.0)) + np.float32(1.0)
        spec_term = a2 / (denom * denom * np.float32(3.14159265) + np.float32(0.001))
        out_rgb = mat_gain * (ndotl + spec_term * np.float32(0.35)) + np.float32(0.02)
        total_chk += int(np.sum((out_rgb[::997] * np.float32(1000.0)).astype(np.int64)))

    print(total_chk)


if __name__ == "__main__":
    main()
