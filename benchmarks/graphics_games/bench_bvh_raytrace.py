#!/usr/bin/env python3
import numpy as np


def main():
    w = 512
    h = 512
    nrays = w * h
    nboxes = 128

    b = np.arange(nboxes, dtype=np.int64)
    bx = ((b & 7).astype(np.float32) - np.float32(3.5)) * np.float32(2.2)
    by = (((b >> 3) & 3).astype(np.float32) - np.float32(1.5)) * np.float32(2.2)
    bz = (((b >> 5) & 3).astype(np.float32)) * np.float32(3.0) + np.float32(6.0)
    min_x = bx - np.float32(0.75)
    min_y = by - np.float32(0.75)
    min_z = bz - np.float32(0.75)
    max_x = bx + np.float32(0.75)
    max_y = by + np.float32(0.75)
    max_z = bz + np.float32(0.75)

    px = np.arange(w, dtype=np.float32)
    py = np.arange(h, dtype=np.float32)
    dx_1d = (px / np.float32(512.0)) * np.float32(2.0) - np.float32(1.0)
    dy_1d = (py / np.float32(512.0)) * np.float32(2.0) - np.float32(1.0)
    dx_g, dy_g = np.meshgrid(dx_1d, dy_1d)
    dx = dx_g.ravel()
    dy = dy_g.ravel()

    inv_x = np.where((dx > np.float32(-0.0001)) & (dx < np.float32(0.0001)), np.float32(10000.0), np.float32(1.0) / dx)
    inv_y = np.where((dy > np.float32(-0.0001)) & (dy < np.float32(0.0001)), np.float32(10000.0), np.float32(1.0) / dy)
    inv_z = np.float32(1.0) / np.float32(1.5)

    best_t = np.full(nrays, np.float32(1000.0), dtype=np.float32)
    hits = np.zeros(nrays, dtype=np.int64)

    for i in range(nboxes):
        tx1 = min_x[i] * inv_x
        tx2 = max_x[i] * inv_x
        txmin = np.minimum(tx1, tx2)
        txmax = np.maximum(tx1, tx2)

        ty1 = min_y[i] * inv_y
        ty2 = max_y[i] * inv_y
        tymin = np.minimum(ty1, ty2)
        tymax = np.maximum(ty1, ty2)

        tz1 = min_z[i] * inv_z
        tz2 = max_z[i] * inv_z
        tzmin = tz1 if tz1 < tz2 else tz2
        tzmax = tz1 if tz1 > tz2 else tz2

        t_enter = np.maximum(np.maximum(txmin, tymin), tzmin)
        t_exit = np.minimum(np.minimum(txmax, tymax), tzmax)

        cond = (t_exit >= t_enter) & (t_exit > np.float32(0.0)) & (t_enter < best_t)
        best_t = np.where(cond, np.where(t_enter > np.float32(0.0), t_enter, t_exit), best_t)
        hits += cond.astype(np.int64)

    hit_depth = hits * 1000 + (best_t * np.float32(10.0)).astype(np.int64)
    print(int(np.sum(hit_depth)))


if __name__ == "__main__":
    main()
