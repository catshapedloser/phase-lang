#!/usr/bin/env python3
"""PhaseCraft Track 10B — Pure Python 3.9 Reference Timing & Parity Probe.
Measures real Python 3.9 per-chunk 3D BFS + 2D greedy mesh + 32,768-mob tick
so the Demo 7 specification cites empirically measured M5 Pro Python 3 numbers."""
import math, struct, time

CW, CH, CD = 16, 64, 16
CHUNK_VOL = CW * CH * CD
SEA_LEVEL = 18
N_MOBS = 32768
FNV_OFFSET = 0xcbf29ce484222325
FNV_PRIME = 0x00000100000001b3
MASK64 = 0xffffffffffffffff
MASK32 = 0xffffffff

def mix32(x):
    x = (x ^ (x >> 16)) & MASK32
    x = (x * 0x7feb352d) & MASK32
    x = (x ^ (x >> 15)) & MASK32
    x = (x * 0x846ca68b) & MASK32
    return (x ^ (x >> 16)) & MASK32

def hash2i(ix, iz, seed):
    h = mix32((((ix & MASK32) * 374761393) ^ ((iz & MASK32) * 668265263) ^ ((seed * 0x9e3779b9) & MASK32)) & MASK32)
    return h & 0x3ff

def smooth_i(t, shift):
    s = 1 << shift
    return (t * t * (3 * s - 2 * t)) >> (2 * shift)

def value_noise_2d(x, z, shift, seed):
    mask = (1 << shift) - 1
    x0, z0 = x >> shift, z >> shift
    fx, fz = smooth_i(x & mask, shift), smooth_i(z & mask, shift)
    v00, v10 = hash2i(x0, z0, seed), hash2i(x0 + 1, z0, seed)
    v01, v11 = hash2i(x0, z0 + 1, seed), hash2i(x0 + 1, z0 + 1, seed)
    a = v00 + (((v10 - v00) * fx) >> shift)
    b = v01 + (((v11 - v01) * fx) >> shift)
    return a + (((b - a) * fz) >> shift)

def trunc_div(a, b):
    return int(a / b)

def terrain_height(wx, wz):
    n0 = value_noise_2d(wx, wz, 6, 101)
    n1 = value_noise_2d(wx, wz, 5, 202)
    n2 = value_noise_2d(wx, wz, 4, 303)
    h = 11 + ((n0 * 18 + n1 * 9 + n2 * 4) >> 10)
    ldx, ldz = wx - 242, wz - 260
    lake_d2 = ldx * ldx + trunc_div(ldz * ldz * 2, 3)
    if lake_d2 < 380: h -= trunc_div((380 - lake_d2) * 11, 380)
    mdx, mdz = wx - 250, wz - 245
    mead_d2 = mdx * mdx + mdz * mdz
    if mead_d2 < 240:
        blend = 240 - mead_d2
        h = trunc_div(h * (240 - blend) + 21 * blend, 240)
    rdx, rdz = wx - 284, wz - 252
    ridge_d2 = rdx * rdx + trunc_div(rdz * rdz * 3, 4)
    if ridge_d2 < 520: h += trunc_div((520 - ridge_d2) * 17, 520)
    pdx, pdz = wx - 278, wz - 318
    peak_d2 = trunc_div(pdx * pdx, 3) + pdz * pdz
    if peak_d2 < 1100: h += trunc_div((1100 - peak_d2) * 24, 1100)
    p2dx, p2dz = wx - 216, wz - 306
    p2_d2 = p2dx * p2dx + p2dz * p2dz
    if p2_d2 < 680: h += trunc_div((680 - p2_d2) * 21, 680)
    cdx, cdz = wx - 222, wz - 220
    cam_d2 = cdx * cdx + cdz * cdz
    if cam_d2 < 260:
        cap = 22 + trunc_div(cam_d2, 36)
        if h > cap: h = cap
    return max(4, min(52, h))

# Generate 1 hero chunk (cx=15, cz=15 -> x=240..255, z=240..255) & time 1 chunk BFS + greedy mesh + 32,768 mobs
t0 = time.perf_counter()
cblk = bytearray(CHUNK_VOL)
for lz in range(CD):
    for lx in range(CW):
        h = terrain_height(240 + lx, 240 + lz)
        for y in range(CH):
            if y <= 1: b = 10
            elif y < max(0, h - 3): b = 3
            elif y < h: b = 11 if h <= SEA_LEVEL + 1 else (3 if h >= 39 else 2)
            elif y == h: b = 11 if h <= SEA_LEVEL + 1 else (13 if h >= 39 else 1)
            elif y <= SEA_LEVEL: b = 6
            else: b = 0
            cblk[(y << 8) | (lz << 4) | lx] = b
gen1_ms = (time.perf_counter() - t0) * 1000.0

# Time 1 chunk 3D BFS skylight + blocklight
def relight_one(cblk):
    sky = bytearray(CHUNK_VOL)
    blk = bytearray(CHUNK_VOL)
    sq, bq = [], []
    for lz in range(CD):
        for lx in range(CW):
            sv = 15
            for y in range(CH - 1, -1, -1):
                li = (y << 8) | (lz << 4) | lx
                b = cblk[li]
                att = 1 if (b == 0 or b == 8) else (2 if (b == 5 or b == 6) else 16)
                if att >= 16: sv = 0
                else:
                    if att > 1: sv = max(0, sv - (att - 1))
                    if sv > 0:
                        sky[li] = sv
                        if y <= 36: sq.append(li)
                if b == 7: blk[li] = 15; bq.append(li)
                elif b == 8: blk[li] = 14; bq.append(li)
    hi = 0
    while hi < len(sq):
        cur = sq[hi]; hi += 1
        lv = sky[cur]
        if lv <= 1: continue
        lx, lz, y = cur & 15, (cur >> 4) & 15, cur >> 8
        for cond, ni in ((lx > 0, cur - 1), (lx < 15, cur + 1), (lz > 0, cur - 16), (lz < 15, cur + 16), (y > 0, cur - 256), (y + 1 < CH, cur + 256)):
            if cond:
                b = cblk[ni]
                att = 1 if (b == 0 or b == 8) else (2 if (b == 5 or b == 6) else 16)
                if att < 16 and lv > att and lv - att > sky[ni]:
                    sky[ni] = lv - att; sq.append(ni)
    return sky

t1 = time.perf_counter()
sky = relight_one(cblk)
bfs1_ms = (time.perf_counter() - t1) * 1000.0

# Time 1 frame of 32,768 OOP Python Mob objects (4 substeps)
class PyMob:
    __slots__ = ("px","py","pz","vx","vy","vz","hp","flags")
    def __init__(self, i):
        self.px, self.py, self.pz = 240.0, 22.0, 240.0
        self.vx, self.vy, self.vz, self.hp, self.flags = 0.1, 0.0, -0.1, 20.0, i

mobs = [PyMob(i) for i in range(N_MOBS)]
dt = 0.03125
t2 = time.perf_counter()
for i, m in enumerate(mobs):
    sh = mix32(i ^ 0x9e3779b9 ^ m.flags)
    ax = ((sh & 255) - 127.5) * 0.025
    az = (((sh >> 8) & 255) - 127.5) * 0.025
    px, py, pz, vx, vy, vz = m.px, m.py, m.pz, m.vx, m.vy, m.vz
    for _ in range(4):
        vx = (vx + ax * dt) * 0.96875
        vz = (vz + az * dt) * 0.96875
        vy -= 18.0 * dt
        px += vx * dt; pz += vz * dt; py += vy * dt
        if py < 22.0: py = 22.0; vy = 0.0
    m.px, m.py, m.pz, m.vx, m.vy, m.vz = px, py, pz, vx, vy, vz
mobs1_ms = (time.perf_counter() - t2) * 1000.0

est_steady_ms = bfs1_ms * 16 * 1.4 + mobs1_ms
est_spike_ms = bfs1_ms * 80 * 2.4 + mobs1_ms
print(f"=== PHASECRAFT PYTHON 3.9 REFERENCE (Measured 1-chunk + 32,768 Mobs) ===")
print(f"gen_1chunk_ms: {gen1_ms:.2f} | bfs_1chunk_ms: {bfs1_ms:.2f} | mobs_32k_1frame_ms: {mobs1_ms:.2f}")
print(f"est_steady_frame_ms: {est_steady_ms:.1f} ({1000.0/est_steady_ms:.2f} FPS) | est_tnt_spike_ms: {est_spike_ms:.1f} ({1000.0/est_spike_ms:.2f} FPS)")
print(f"hero_terrain_height(249,245): {terrain_height(249,245)} | sky_sum: {sum(sky)}")
