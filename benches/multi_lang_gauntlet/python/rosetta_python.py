# Wave 9 Track 9A — Zero-Defect Symmetric 6-Language Rosetta Suite (Pure Python 3.9.6 Reference)
# Location: benches/multi_lang_gauntlet/python/
# Run: python3 rosetta_python.py <bench> [reps] [warmup]  (zero third-party dependencies!)
import operator
import struct
import sys
import time

FNV_OFFSET = 0xcbf29ce484222325
FNV_PRIME = 0x00000100000001b3
MASK64 = 0xFFFFFFFFFFFFFFFF
MASK32 = 0xFFFFFFFF


def fnv1a_u64(h: int, x: int) -> int:
    return ((h ^ x) * FNV_PRIME) & MASK64


def f64_bits_norm(v: float) -> int:
    if v == 0.0:
        return 0
    return struct.unpack("<Q", struct.pack("<d", v))[0]


def f32_bits_norm(v: float) -> int:
    if v == 0.0:
        return 0
    return struct.unpack("<I", struct.pack("<f", v))[0]


def mix32(x: int) -> int:
    x = (x ^ (x >> 16)) & MASK32
    x = (x * 0x7FEB352D) & MASK32
    x = (x ^ (x >> 15)) & MASK32
    x = (x * 0x846CA68B) & MASK32
    return (x ^ (x >> 16)) & MASK32


def emit_result(variant: str, times: list, chk: int) -> None:
    times.sort()
    med = times[len(times) // 2]
    print(f"RESULT {variant} {med:.4f} {times[0]:.4f} {times[-1]:.4f} 0x{chk:016x} {len(times)}")


# ============================================================================
# R1: 100K-Entity Spatial Physics Swarm Tick (10 ticks, idiomatic __slots__ OOP)
# ============================================================================
R1_N = 100_000
R1_TICKS = 10
R1_CELLS = 4096


class Entity:
    __slots__ = ("px", "py", "pz", "vx", "vy", "vz", "mass", "hp", "flags", "cell")

    def __init__(self, px, py, pz, vx, vy, vz, mass, hp, flags):
        self.px = px
        self.py = py
        self.pz = pz
        self.vx = vx
        self.vy = vy
        self.vz = vz
        self.mass = mass
        self.hp = hp
        self.flags = flags
        self.cell = 0


def run_r1_oop(reps: int, warmup: int) -> None:
    DT = 0.015625
    DRAG = 0.9921875
    VORTEX = 0.03125
    REPULSE = 0.0001220703125
    GRAV = -0.125
    RESTORE_Z = 0.015625

    init_data = []
    for i in range(R1_N):
        h0 = mix32(i + 1)
        h1 = mix32(i + 100_001)
        h2 = mix32(i + 200_001)
        h3 = mix32(i + 300_001)
        init_data.append((
            float(h0 & 1023) + float((h0 >> 10) & 15) * 0.0625,
            float((h0 >> 14) & 1023) + float((h0 >> 24) & 15) * 0.0625,
            float(h1 & 255) + float((h1 >> 8) & 15) * 0.0625,
            (float(h2 & 63) - 32.0) * 0.25,
            (float((h2 >> 6) & 63) - 32.0) * 0.25,
            (float((h2 >> 12) & 31) - 16.0) * 0.25,
            1.0 + float(h3 & 7) * 0.25,
            100.0,
            h3 & 255,
        ))

    entities = [Entity(*d) for d in init_data]
    times = []
    chk = 0
    _int = int
    for r in range(-warmup, reps):
        if r > -warmup:
            for ent, d in zip(entities, init_data):
                ent.px, ent.py, ent.pz, ent.vx, ent.vy, ent.vz, ent.mass, ent.hp, ent.flags = d
                ent.cell = 0
        grid = [0] * R1_CELLS
        t0 = time.perf_counter()
        for _ in range(R1_TICKS):
            grid = [0] * R1_CELLS
            for ent in entities:
                cx = _int(ent.px * 0.0625) & 63
                cy = _int(ent.py * 0.0625) & 63
                c = (cy << 6) | cx
                ent.cell = c
                grid[c] += 1
            for ent in entities:
                density = float(grid[ent.cell])
                px = ent.px
                py = ent.py
                pz = ent.pz
                dx = px - 512.0
                dy = py - 512.0
                ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE)
                ay = (dx * VORTEX) + ((dy * density) * REPULSE)
                az = GRAV - (pz * RESTORE_Z)
                nvx = (ent.vx + (ax * DT)) * DRAG
                nvy = (ent.vy + (ay * DT)) * DRAG
                nvz = (ent.vz + (az * DT)) * DRAG
                npx = px + (nvx * DT)
                npy = py + (nvy * DT)
                npz = pz + (nvz * DT)
                if npx < 0.0:
                    npx = -npx
                    nvx = -nvx * 0.5
                elif npx >= 1024.0:
                    npx = 2048.0 - npx
                    nvx = -nvx * 0.5
                if npy < 0.0:
                    npy = -npy
                    nvy = -nvy * 0.5
                elif npy >= 1024.0:
                    npy = 2048.0 - npy
                    nvy = -nvy * 0.5
                if npz < 0.0:
                    npz = -npz
                    nvz = -nvz * 0.5
                elif npz >= 256.0:
                    npz = 512.0 - npz
                    nvz = -nvz * 0.5
                ent.px = npx
                ent.py = npy
                ent.pz = npz
                ent.vx = nvx
                ent.vy = nvy
                ent.vz = nvz
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            h = FNV_OFFSET
            for ent in entities:
                h = fnv1a_u64(h, f64_bits_norm(ent.px))
                h = fnv1a_u64(h, f64_bits_norm(ent.py))
                h = fnv1a_u64(h, f64_bits_norm(ent.pz))
                h = fnv1a_u64(h, f64_bits_norm(ent.vx))
                h = fnv1a_u64(h, f64_bits_norm(ent.vy))
                h = fnv1a_u64(h, f64_bits_norm(ent.vz))
            for g in grid:
                h = fnv1a_u64(h, g)
            chk = h
    emit_result("r1_oop_1t", times, chk)


# ============================================================================
# R2: 4K (4096x4096) 3x3 Stencil Filter + 256-Bin Histogram Analytics
# ============================================================================
R2_W = 4096
R2_H = 4096
R2_N = R2_W * R2_H


def run_r2(reps: int, warmup: int) -> None:
    # Single bytearray buffer (avoids duplicating 16 MiB `img` -> `bytes(img)`!)
    img = bytearray(R2_N)
    for i in range(R2_N):
        x = (i + 0x12345) & MASK32
        x = (x ^ (x >> 16)) & MASK32
        x = (x * 0x7FEB352D) & MASK32
        x = (x ^ (x >> 15)) & MASK32
        x = (x * 0x846CA68B) & MASK32
        img[i] = ((x ^ (x >> 16)) >> 16) & 255
    out = bytearray(R2_N)
    times = []
    chk = 0
    W = R2_W
    H = R2_H
    _abs = abs

    for r in range(-warmup, reps):
        t0 = time.perf_counter()
        hist = [0] * 256
        out[0:W] = img[0:W]
        for px in img[0:W]:
            hist[px] += 1
        last_off = (H - 1) * W
        out[last_off:last_off + W] = img[last_off:last_off + W]
        for px in img[last_off:last_off + W]:
            hist[px] += 1

        for y in range(1, H - 1):
            row = y * W
            b0 = img[row]
            out[row] = b0
            hist[b0] += 1
            r0 = img[row - W:row]
            r1 = img[row:row + W]
            r2 = img[row + W:row + 2 * W]
            dst_row = bytearray(W)
            dst_row[0] = b0
            for x in range(1, W - 1):
                p00 = r0[x - 1]
                p01 = r0[x]
                p02 = r0[x + 1]
                p10 = r1[x - 1]
                p11 = r1[x]
                p12 = r1[x + 1]
                p20 = r2[x - 1]
                p21 = r2[x]
                p22 = r2[x + 1]
                blur = (p00 + (p01 << 1) + p02 + (p10 << 1) + (p11 << 2) + (p12 << 1) + p20 + (p21 << 1) + p22) >> 4
                gx = (p02 + (p12 << 1) + p22) - (p00 + (p10 << 1) + p20)
                gy = (p20 + (p21 << 1) + p22) - (p00 + (p01 << 1) + p02)
                v = blur + ((_abs(gx) + _abs(gy)) >> 3)
                px = 255 if v > 255 else v
                dst_row[x] = px
                hist[px] += 1
            bL = r1[W - 1]
            dst_row[W - 1] = bL
            hist[bL] += 1
            out[row:row + W] = dst_row

        total_sum = 0
        bright = 0
        cum = 0
        median_bin = 255
        found = False
        half = R2_N // 2
        for b in range(256):
            cnt = hist[b]
            total_sum += b * cnt
            if b >= 200:
                bright += cnt
            cum += cnt
            if not found and cum >= half:
                median_bin = b
                found = True
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            h = FNV_OFFSET
            for b in range(256):
                h = fnv1a_u64(h, hist[b])
            h = fnv1a_u64(h, total_sum)
            h = fnv1a_u64(h, bright)
            h = fnv1a_u64(h, median_bin)
            for idx in range(0, R2_N, 1021):
                h = fnv1a_u64(h, out[idx])
            chk = h
    emit_result("r2_1t", times, chk)


# ============================================================================
# R3a: ML Dense f32 GEMV (4096x4096) + R3b: Quantized 2-Bit Ternary GEMV
# ============================================================================
R3_M = 4096
R3_K = 4096
R3_BYTES = R3_K // 4


def run_r3_dense(reps: int, warmup: int) -> None:
    scale_w = [float(k - 3) * 0.25 for k in range(8)]
    W_rows = []
    for row in range(R3_M):
        base = row * R3_K + 7
        rlist = [0.0] * R3_K
        for c in range(R3_K):
            x = (base + c) & MASK32
            x = (x ^ (x >> 16)) & MASK32
            x = (x * 0x7FEB352D) & MASK32
            x = (x ^ (x >> 15)) & MASK32
            x = (x * 0x846CA68B) & MASK32
            rlist[c] = scale_w[((x ^ (x >> 16)) >> 20) & 7]
        W_rows.append(rlist)
    xv = [float(((mix32(c + 99991) >> 20) & 7) - 3) * 0.5 for c in range(R3_K)]

    _mul = operator.mul
    _map = map
    _sum = sum
    times = []
    chk = 0
    y = []
    for r in range(-warmup, reps):
        t0 = time.perf_counter()
        y = [_sum(_map(_mul, row, xv)) for row in W_rows]
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            h = FNV_OFFSET
            for v in y:
                h = fnv1a_u64(h, f32_bits_norm(v))
            chk = h
    emit_result("r3_dense_1t", times, chk)


def run_r3_ternary(reps: int, warmup: int) -> None:
    Wt_rows = []
    for row in range(R3_M):
        base = row * R3_BYTES + 31337
        rb = bytearray(R3_BYTES)
        for b in range(R3_BYTES):
            x = (base + b) & MASK32
            x = (x ^ (x >> 16)) & MASK32
            x = (x * 0x7FEB352D) & MASK32
            x = (x ^ (x >> 15)) & MASK32
            x = (x * 0x846CA68B) & MASK32
            rb[b] = ((x ^ (x >> 16)) >> 16) & 255
        Wt_rows.append(bytes(rb))
    xv = [((mix32(c + 55555) >> 16) & 255) - 128 for c in range(R3_K)]
    dec = (0, 1, -1, 0)
    times = []
    chk = 0
    y = [0] * R3_M

    for r in range(-warmup, reps):
        t0 = time.perf_counter()
        luts = []
        for b in range(R3_BYTES):
            x0, x1, x2, x3 = xv[b * 4], xv[b * 4 + 1], xv[b * 4 + 2], xv[b * 4 + 3]
            luts.append([
                dec[code & 3] * x0 + dec[(code >> 2) & 3] * x1
                + dec[(code >> 4) & 3] * x2 + dec[(code >> 6) & 3] * x3
                for code in range(256)
            ])
        _zip = zip
        _sum = sum
        y = [_sum(lut[byte] for lut, byte in _zip(luts, wr)) for wr in Wt_rows]
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            h = FNV_OFFSET
            for v in y:
                h = fnv1a_u64(h, v & MASK32)
            chk = h
    emit_result("r3_ternary_1t", times, chk)


# ============================================================================
# R4: Bitwise Crypto Batch — ChaCha 2xQR + IEEE 802.3 CRC32 (2M blocks)
# ============================================================================
R4_N = 2_000_000


def run_r4(reps: int, warmup: int) -> None:
    tbl = [0] * 256
    for i in range(256):
        c = i
        for _ in range(8):
            c = (0xEDB88320 ^ (c >> 1)) if (c & 1) else (c >> 1)
        tbl[i] = c
    out = [0] * R4_N
    times = []
    chk = 0
    M = MASK32

    for r in range(-warmup, reps):
        t0 = time.perf_counter()
        for i in range(R4_N):
            a = (i * 0x9E3779B1 + 0x61707865) & M
            b = (i * 0x85EBCA77 + 0x3320646E) & M
            c = (i * 0xC2B2AE3D + 0x79622D32) & M
            d = (i * 0x27D4EB2F + 0x6B206574) & M
            a = (a + b) & M; d ^= a; d = ((d << 16) | (d >> 16)) & M
            c = (c + d) & M; b ^= c; b = ((b << 12) | (b >> 20)) & M
            a = (a + b) & M; d ^= a; d = ((d << 8) | (d >> 24)) & M
            c = (c + d) & M; b ^= c; b = ((b << 7) | (b >> 25)) & M
            a = (a + b) & M; d ^= a; d = ((d << 16) | (d >> 16)) & M
            c = (c + d) & M; b ^= c; b = ((b << 12) | (b >> 20)) & M
            a = (a + b) & M; d ^= a; d = ((d << 8) | (d >> 24)) & M
            c = (c + d) & M; b ^= c; b = ((b << 7) | (b >> 25)) & M
            crc = 0xFFFFFFFF
            crc = (crc >> 8) ^ tbl[(crc ^ (a & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((a >> 8) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((a >> 16) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((a >> 24) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ (b & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((b >> 8) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((b >> 16) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((b >> 24) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ (c & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((c >> 8) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((c >> 16) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((c >> 24) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ (d & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((d >> 8) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((d >> 16) & 0xFF)) & 0xFF]
            crc = (crc >> 8) ^ tbl[(crc ^ ((d >> 24) & 0xFF)) & 0xFF]
            out[i] = crc ^ 0xFFFFFFFF
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            h = FNV_OFFSET
            for v in out:
                h = fnv1a_u64(h, v)
            chk = h
    emit_result("r4_1t_lut", times, chk)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: rosetta_python.py <bench> [reps] [warmup]\n")
        sys.exit(1)
    bench = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) >= 3 else 7
    warmup = int(sys.argv[3]) if len(sys.argv) >= 4 else 3
    if bench == "r1_oop_1t":
        run_r1_oop(reps, warmup)
    elif bench == "r2_1t":
        run_r2(reps, warmup)
    elif bench == "r3_dense_1t":
        run_r3_dense(reps, warmup)
    elif bench == "r3_ternary_1t":
        run_r3_ternary(reps, warmup)
    elif bench == "r4_1t_lut":
        run_r4(reps, warmup)
    else:
        sys.stderr.write(f"Unknown bench: {bench}\n")
        sys.exit(1)
