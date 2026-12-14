# Phase v2.5B Flagship Demo 6B — Laggy Pure-Python 4K Stencil & Histogram Analytics Pipeline
# Migrated directly to native Phase via:
#   phasec migrate legacy_pipeline.py -o migrated_pipeline.ph --lossless --verify-equiv
import math


def stencil_row_at(img: list[float], stride: int, row: int) -> float:
    n: int = len(img)
    if n < 9:
        acc_small: float = 0.0
        for i in range(n):
            acc_small += img[i] * img[i]
        return acc_small
    w: int = stride
    if w < 3 or w * 3 > n:
        w = n // 3
    rows: int = n // w
    y: int = row
    if y < 1 or y >= rows - 1:
        y = 1
    r0: int = (y - 1) * w
    r1: int = y * w
    r2: int = (y + 1) * w
    edge_energy: float = 0.0
    bright_weighted: float = 0.0
    for x in range(1, w - 1):
        p00: float = img[r0 + x - 1]
        p01: float = img[r0 + x]
        p02: float = img[r0 + x + 1]
        p10: float = img[r1 + x - 1]
        p11: float = img[r1 + x]
        p12: float = img[r1 + x + 1]
        p20: float = img[r2 + x - 1]
        p21: float = img[r2 + x]
        p22: float = img[r2 + x + 1]
        blur: float = (p00 + 2.0 * p01 + p02 + 2.0 * p10 + 4.0 * p11 + 2.0 * p12 + p20 + 2.0 * p21 + p22) * 0.0625
        gx: float = (p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20)
        gy: float = (p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02)
        agx: float = -gx if gx < 0.0 else gx
        agy: float = -gy if gy < 0.0 else gy
        out_px: float = blur + (agx + agy) * 0.125
        edge_energy += out_px
        if out_px > 0.75:
            bright_weighted += out_px * 1.5
    return edge_energy + bright_weighted


def histogram_row_at(img: list[float], stride: int, row: int) -> float:
    n: int = len(img)
    if n < 1:
        return 0.0
    w: int = stride
    if w < 1 or w > n:
        w = n
    rows: int = n // w
    y: int = row
    if y < 0 or y >= rows:
        y = 0
    r1: int = y * w
    b0: float = 0.0
    b1: float = 0.0
    b2: float = 0.0
    b3: float = 0.0
    for x in range(w):
        v: float = img[r1 + x]
        av: float = -v if v < 0.0 else v
        if av < 0.25:
            b0 += 1.0
        elif av < 0.5:
            b1 += 1.0
        elif av < 0.75:
            b2 += 1.0
        else:
            b3 += 1.0
    return b0 * 0.125 + b1 * 0.375 + b2 * 0.625 + b3 * 0.875
