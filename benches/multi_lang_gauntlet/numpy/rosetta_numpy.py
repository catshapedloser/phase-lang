# Wave 9 Track 9A — Zero-Defect Symmetric 6-Language Rosetta Suite (Python 3.9.6 + NumPy 2.0.2)
# Location: benches/multi_lang_gauntlet/numpy/
# Run: python3 rosetta_numpy.py <bench> [reps] [warmup]
import sys
import time
import numpy as np

FNV_OFFSET = 0xcbf29ce484222325
FNV_PRIME = 0x00000100000001b3
MASK64 = 0xFFFFFFFFFFFFFFFF
INIT_CHUNK = 65536


def fnv1a_seq(vals) -> int:
    h = FNV_OFFSET
    for x in vals:
        h = ((h ^ int(x)) * FNV_PRIME) & MASK64
    return h


def mix32_inplace(x: np.ndarray, tmp: np.ndarray) -> None:
    """In-place streaming mix32 on a small chunk buffer (zero multi-MiB init temporaries)."""
    with np.errstate(over="ignore"):
        np.right_shift(x, np.uint32(16), out=tmp); x ^= tmp
        np.multiply(x, np.uint32(0x7FEB352D), out=x)
        np.right_shift(x, np.uint32(15), out=tmp); x ^= tmp
        np.multiply(x, np.uint32(0x846CA68B), out=x)
        np.right_shift(x, np.uint32(16), out=tmp); x ^= tmp


def emit_result(variant: str, times: list, chk: int) -> None:
    times.sort()
    med = times[len(times) // 2]
    print(f"RESULT {variant} {med:.4f} {times[0]:.4f} {times[-1]:.4f} 0x{chk:016x} {len(times)}")


# ============================================================================
# R1: 100K-Entity Spatial Physics Swarm Tick (10 ticks, Vectorized SoA)
# ============================================================================
R1_N = 100_000
R1_TICKS = 10
R1_CELLS = 4096


def run_r1_soa(reps: int, warmup: int) -> None:
    DT = 0.015625
    DRAG = 0.9921875
    VORTEX = 0.03125
    REPULSE = 0.0001220703125
    GRAV = -0.125
    RESTORE_Z = 0.015625

    ipx = np.empty(R1_N, dtype=np.float64)
    ipy = np.empty(R1_N, dtype=np.float64)
    ipz = np.empty(R1_N, dtype=np.float64)
    ivx = np.empty(R1_N, dtype=np.float64)
    ivy = np.empty(R1_N, dtype=np.float64)
    ivz = np.empty(R1_N, dtype=np.float64)
    buf = np.empty(INIT_CHUNK, dtype=np.uint32)
    tmp = np.empty(INIT_CHUNK, dtype=np.uint32)
    for off in range(0, R1_N, INIT_CHUNK):
        n = min(INIT_CHUNK, R1_N - off)
        b = buf[:n]; t = tmp[:n]
        b[:] = np.arange(off + 1, off + n + 1, dtype=np.uint32)
        mix32_inplace(b, t)
        ipx[off:off + n] = (b & np.uint32(1023)).astype(np.float64) + ((b >> np.uint32(10)) & np.uint32(15)).astype(np.float64) * 0.0625
        ipy[off:off + n] = ((b >> np.uint32(14)) & np.uint32(1023)).astype(np.float64) + ((b >> np.uint32(24)) & np.uint32(15)).astype(np.float64) * 0.0625
        b[:] = np.arange(off + 100_001, off + n + 100_001, dtype=np.uint32)
        mix32_inplace(b, t)
        ipz[off:off + n] = (b & np.uint32(255)).astype(np.float64) + ((b >> np.uint32(8)) & np.uint32(15)).astype(np.float64) * 0.0625
        b[:] = np.arange(off + 200_001, off + n + 200_001, dtype=np.uint32)
        mix32_inplace(b, t)
        ivx[off:off + n] = ((b & np.uint32(63)).astype(np.float64) - 32.0) * 0.25
        ivy[off:off + n] = (((b >> np.uint32(6)) & np.uint32(63)).astype(np.float64) - 32.0) * 0.25
        ivz[off:off + n] = (((b >> np.uint32(12)) & np.uint32(31)).astype(np.float64) - 16.0) * 0.25
    del buf, tmp

    px = np.empty_like(ipx); py = np.empty_like(ipy); pz = np.empty_like(ipz)
    vx = np.empty_like(ivx); vy = np.empty_like(ivy); vz = np.empty_like(ivz)
    times = []
    chk = 0
    for r in range(-warmup, reps):
        np.copyto(px, ipx); np.copyto(py, ipy); np.copyto(pz, ipz)
        np.copyto(vx, ivx); np.copyto(vy, ivy); np.copyto(vz, ivz)
        t0 = time.perf_counter()
        for _ in range(R1_TICKS):
            cx = (px * 0.0625).astype(np.int32) & 63
            cy = (py * 0.0625).astype(np.int32) & 63
            cell = (cy << 6) | cx
            grid = np.bincount(cell, minlength=R1_CELLS)
            density = grid[cell].astype(np.float64)
            dx = px - 512.0
            dy = py - 512.0
            ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE)
            ay = (dx * VORTEX) + ((dy * density) * REPULSE)
            az = GRAV - (pz * RESTORE_Z)
            vx = (vx + (ax * DT)) * DRAG
            vy = (vy + (ay * DT)) * DRAG
            vz = (vz + (az * DT)) * DRAG
            px = px + (vx * DT)
            py = py + (vy * DT)
            pz = pz + (vz * DT)

            m_lo = px < 0.0
            m_hi = px >= 1024.0
            px = np.where(m_lo, -px, np.where(m_hi, 2048.0 - px, px))
            vx = np.where(m_lo | m_hi, -vx * 0.5, vx)

            m_lo = py < 0.0
            m_hi = py >= 1024.0
            py = np.where(m_lo, -py, np.where(m_hi, 2048.0 - py, py))
            vy = np.where(m_lo | m_hi, -vy * 0.5, vy)

            m_lo = pz < 0.0
            m_hi = pz >= 256.0
            pz = np.where(m_lo, -pz, np.where(m_hi, 512.0 - pz, pz))
            vz = np.where(m_lo | m_hi, -vz * 0.5, vz)
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            def bits(a):
                b = a.view(np.uint64).copy()
                b[a == 0.0] = 0
                return b
            bpx, bpy, bpz = bits(px), bits(py), bits(pz)
            bvx, bvy, bvz = bits(vx), bits(vy), bits(vz)
            inter = np.empty(R1_N * 6, dtype=np.uint64)
            inter[0::6] = bpx; inter[1::6] = bpy; inter[2::6] = bpz
            inter[3::6] = bvx; inter[4::6] = bvy; inter[5::6] = bvz
            h = fnv1a_seq(inter.tolist())
            for g in grid.tolist():
                h = ((h ^ int(g)) * FNV_PRIME) & MASK64
            chk = h
    emit_result("r1_soa_vec", times, chk)


# ============================================================================
# R2: 4K (4096x4096) 3x3 Stencil Filter + 256-Bin Histogram Analytics
# ============================================================================
R2_W = 4096
R2_H = 4096
R2_N = R2_W * R2_H
R2_STRIP = 256


def run_r2(reps: int, warmup: int) -> None:
    # Streaming chunked init (1 MiB scratch instead of 300+ MiB init temporaries!)
    img_flat = np.empty(R2_N, dtype=np.uint8)
    buf = np.empty(INIT_CHUNK, dtype=np.uint32)
    tmp = np.empty(INIT_CHUNK, dtype=np.uint32)
    for off in range(0, R2_N, INIT_CHUNK):
        n = min(INIT_CHUNK, R2_N - off)
        b = buf[:n]; t = tmp[:n]
        b[:] = np.arange(off + 0x12345, off + n + 0x12345, dtype=np.uint32)
        mix32_inplace(b, t)
        img_flat[off:off + n] = ((b >> np.uint32(16)) & np.uint32(255)).astype(np.uint8)
    del buf, tmp
    img = img_flat.reshape((R2_H, R2_W))
    out = np.empty_like(img)
    # L2-cache-friendly 256-row strips (~2 MiB per int16 buffer vs 160 MiB whole-frame!)
    p_buf = np.empty((R2_STRIP + 2, R2_W), dtype=np.int16)
    blur_buf = np.empty((R2_STRIP, R2_W - 2), dtype=np.int16)
    gx_buf = np.empty_like(blur_buf)
    gy_buf = np.empty_like(blur_buf)
    tmp_buf = np.empty_like(blur_buf)
    bins = np.arange(256, dtype=np.uint64)
    times = []
    chk = 0

    for r in range(-warmup, reps):
        t0 = time.perf_counter()
        out[0, :] = img[0, :]
        out[-1, :] = img[-1, :]
        out[:, 0] = img[:, 0]
        out[:, -1] = img[:, -1]
        hist = np.bincount(out[0, :], minlength=256)
        hist += np.bincount(out[-1, :], minlength=256)
        for y0 in range(1, R2_H - 1, R2_STRIP):
            y1 = min(R2_H - 1, y0 + R2_STRIP)
            sh = y1 - y0
            p = p_buf[:sh + 2, :]
            blur = blur_buf[:sh, :]
            gx = gx_buf[:sh, :]
            gy = gy_buf[:sh, :]
            tmp = tmp_buf[:sh, :]
            np.copyto(p, img[y0 - 1:y1 + 1, :])
            p00 = p[:-2, :-2]; p01 = p[:-2, 1:-1]; p02 = p[:-2, 2:]
            p10 = p[1:-1, :-2]; p11 = p[1:-1, 1:-1]; p12 = p[1:-1, 2:]
            p20 = p[2:, :-2]; p21 = p[2:, 1:-1]; p22 = p[2:, 2:]
            np.left_shift(p11, 2, out=blur)
            blur += p00; blur += p02; blur += p20; blur += p22
            np.add(p01, p10, out=tmp); tmp += p12; tmp += p21; tmp <<= 1
            blur += tmp; blur >>= 4
            np.left_shift(p12, 1, out=gx); gx += p02; gx += p22
            np.left_shift(p10, 1, out=tmp); tmp += p00; tmp += p20
            gx -= tmp; np.abs(gx, out=gx)
            np.left_shift(p21, 1, out=gy); gy += p20; gy += p22
            np.left_shift(p01, 1, out=tmp); tmp += p00; tmp += p02
            gy -= tmp; np.abs(gy, out=gy)
            gx += gy; gx >>= 3
            blur += gx
            np.minimum(blur, 255, out=blur)
            out[y0:y1, 1:-1] = blur
            hist += np.bincount(out[y0:y1, :].ravel(), minlength=256)
        h_u64 = hist.astype(np.uint64)
        total_sum = int(np.sum(bins * h_u64))
        bright = int(np.sum(h_u64[200:]))
        median_bin = int(np.searchsorted(np.cumsum(h_u64), R2_N // 2, side="left"))
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            h = fnv1a_seq(hist.tolist())
            h = ((h ^ total_sum) * FNV_PRIME) & MASK64
            h = ((h ^ bright) * FNV_PRIME) & MASK64
            h = ((h ^ median_bin) * FNV_PRIME) & MASK64
            flat = out.ravel()[::1021].tolist()
            for px in flat:
                h = ((h ^ int(px)) * FNV_PRIME) & MASK64
            chk = h
    emit_result("r2_vec", times, chk)


# ============================================================================
# R3a: ML Dense f32 GEMV (Accelerate BLAS) + R3b: Quantized 2-Bit Ternary GEMV
# ============================================================================
R3_M = 4096
R3_K = 4096
R3_BYTES = R3_K // 4


def run_r3_dense(reps: int, warmup: int) -> None:
    # Streaming chunked init keeps Peak RSS near the true 64 MiB matrix footprint!
    W_flat = np.empty(R3_M * R3_K, dtype=np.float32)
    buf = np.empty(INIT_CHUNK, dtype=np.uint32)
    tmp = np.empty(INIT_CHUNK, dtype=np.uint32)
    for off in range(0, R3_M * R3_K, INIT_CHUNK):
        n = min(INIT_CHUNK, R3_M * R3_K - off)
        b = buf[:n]; t = tmp[:n]
        b[:] = np.arange(off + 7, off + n + 7, dtype=np.uint32)
        mix32_inplace(b, t)
        W_flat[off:off + n] = (((b >> np.uint32(20)) & np.uint32(7)).astype(np.int32) - 3).astype(np.float32) * np.float32(0.25)
    W = W_flat.reshape((R3_M, R3_K))
    bx = buf[:R3_K]; tx = tmp[:R3_K]
    bx[:] = np.arange(99991, 99991 + R3_K, dtype=np.uint32)
    mix32_inplace(bx, tx)
    x = (((bx >> np.uint32(20)) & np.uint32(7)).astype(np.int32) - 3).astype(np.float32) * np.float32(0.5)
    del buf, tmp
    times = []
    chk = 0

    for r in range(-warmup, reps):
        t0 = time.perf_counter()
        y = W @ x
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            bits = y.view(np.uint32).copy()
            bits[y == 0.0] = 0
            chk = fnv1a_seq(bits.tolist())
    emit_result("r3_dense_blas", times, chk)


def run_r3_ternary(reps: int, warmup: int) -> None:
    Wt_flat = np.empty(R3_M * R3_BYTES, dtype=np.uint8)
    buf = np.empty(INIT_CHUNK, dtype=np.uint32)
    tmp = np.empty(INIT_CHUNK, dtype=np.uint32)
    for off in range(0, R3_M * R3_BYTES, INIT_CHUNK):
        n = min(INIT_CHUNK, R3_M * R3_BYTES - off)
        b = buf[:n]; t = tmp[:n]
        b[:] = np.arange(off + 31337, off + n + 31337, dtype=np.uint32)
        mix32_inplace(b, t)
        Wt_flat[off:off + n] = ((b >> np.uint32(16)) & np.uint32(255)).astype(np.uint8)
    Wt = Wt_flat.reshape((R3_M, R3_BYTES))
    bx = buf[:R3_K]; tx = tmp[:R3_K]
    bx[:] = np.arange(55555, 55555 + R3_K, dtype=np.uint32)
    mix32_inplace(bx, tx)
    x = ((bx >> np.uint32(16)) & np.uint32(255)).astype(np.int32) - 128
    del buf, tmp

    dec = np.array([0, 1, -1, 0], dtype=np.int32)
    codes = np.arange(256, dtype=np.int32)
    d0 = dec[codes & 3]
    d1 = dec[(codes >> 2) & 3]
    d2 = dec[(codes >> 4) & 3]
    d3 = dec[(codes >> 6) & 3]
    col_idx = np.arange(R3_BYTES, dtype=np.intp)[None, :]
    times = []
    chk = 0

    for r in range(-warmup, reps):
        t0 = time.perf_counter()
        xr = x.reshape((R3_BYTES, 4))
        lut = (xr[:, 0:1] * d0[None, :]
               + xr[:, 1:2] * d1[None, :]
               + xr[:, 2:3] * d2[None, :]
               + xr[:, 3:4] * d3[None, :])
        y = lut[col_idx, Wt].sum(axis=1, dtype=np.int32)
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            chk = fnv1a_seq(y.view(np.uint32).tolist())
    emit_result("r3_ternary_vec", times, chk)


# ============================================================================
# R4: Bitwise Crypto Batch — ChaCha 2xQR + IEEE 802.3 CRC32 (2M blocks)
# ============================================================================
R4_N = 2_000_000


def run_r4(reps: int, warmup: int) -> None:
    tbl = np.zeros(256, dtype=np.uint32)
    for i in range(256):
        c = i
        for _ in range(8):
            c = (0xEDB88320 ^ (c >> 1)) if (c & 1) else (c >> 1)
        tbl[i] = c
    idx = np.arange(R4_N, dtype=np.uint32)
    u8 = np.uint32(8); u16 = np.uint32(16); u24 = np.uint32(24); uff = np.uint32(0xFF)
    times = []
    chk = 0

    for r in range(-warmup, reps):
        t0 = time.perf_counter()
        with np.errstate(over="ignore"):
            a = idx * np.uint32(0x9E3779B1) + np.uint32(0x61707865)
            b = idx * np.uint32(0x85EBCA77) + np.uint32(0x3320646E)
            c = idx * np.uint32(0xC2B2AE3D) + np.uint32(0x79622D32)
            d = idx * np.uint32(0x27D4EB2F) + np.uint32(0x6B206574)
            for _ in range(2):
                a += b; d ^= a; d = (d << np.uint32(16)) | (d >> np.uint32(16))
                c += d; b ^= c; b = (b << np.uint32(12)) | (b >> np.uint32(20))
                a += b; d ^= a; d = (d << np.uint32(8)) | (d >> np.uint32(24))
                c += d; b ^= c; b = (b << np.uint32(7)) | (b >> np.uint32(25))
            crc = np.full(R4_N, 0xFFFFFFFF, dtype=np.uint32)
            for w in (a, b, c, d):
                crc = (crc >> u8) ^ tbl[(crc ^ (w & uff)) & uff]
                crc = (crc >> u8) ^ tbl[(crc ^ ((w >> u8) & uff)) & uff]
                crc = (crc >> u8) ^ tbl[(crc ^ ((w >> u16) & uff)) & uff]
                crc = (crc >> u8) ^ tbl[(crc ^ ((w >> u24) & uff)) & uff]
            out = crc ^ np.uint32(0xFFFFFFFF)
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        if r == reps - 1:
            chk = fnv1a_seq(out.tolist())
    emit_result("r4_vec_lut", times, chk)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: rosetta_numpy.py <bench> [reps] [warmup]\n")
        sys.exit(1)
    bench = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) >= 3 else 7
    warmup = int(sys.argv[3]) if len(sys.argv) >= 4 else 3
    if bench == "r1_soa_vec":
        run_r1_soa(reps, warmup)
    elif bench == "r2_vec":
        run_r2(reps, warmup)
    elif bench == "r3_dense_blas":
        run_r3_dense(reps, warmup)
    elif bench == "r3_ternary_vec":
        run_r3_ternary(reps, warmup)
    elif bench == "r4_vec_lut":
        run_r4(reps, warmup)
    else:
        sys.stderr.write(f"Unknown bench: {bench}\n")
        sys.exit(1)
