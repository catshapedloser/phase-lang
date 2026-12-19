import struct
import time

MAGIC = 0x43525050
VER = 1
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1

def fnv1a64(data):
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & MASK64
    return h

def hdr_crc32(data):
    x = 0x811c9dc5
    for i in range(20):
        x ^= data[i]
        x = (x * 0x01000193) & MASK32
    return x

def splitmix64(x):
    x = (x + 0x9e3779b97f4a7c15) & MASK64
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK64
    return (x ^ (x >> 31)) & MASK64

def main():
    N = 100000  # scale check reported explicitly
    vnodes = sorted((splitmix64((s << 32) | v), s) for s in range(64) for v in range(8))
    keys = [k for k, _ in vnodes]
    shards = [s for _, s in vnodes]
    q = [0] * 1024
    head = tail = fold = 0
    payload = bytearray(32)
    wire = bytearray(64)
    t0 = time.perf_counter()
    for i in range(N):
        for b in range(32):
            payload[b] = (i + b * 17) & 0xFF
        ph = fnv1a64(payload)
        struct.pack_into("<IHHIIIIQ", wire, 0, MAGIC, VER, i & 0xFFFF, 1, i, 32, 0, ph)
        struct.pack_into("<I", wire, 20, hdr_crc32(wire))
        wire[32:64] = payload

        rm, rv, rop, rfl, rsid, rplen, rcrc, rph = struct.unpack_from("<IHHIIIIQ", wire, 0)
        if rm != MAGIC or rcrc != hdr_crc32(wire) or fnv1a64(wire[32:32+rplen]) != rph:
            raise RuntimeError("verify failed")
        lo, hi = 0, 512
        while lo < hi:
            mid = (lo + hi) >> 1
            if keys[mid] < rph:
                lo = mid + 1
            else:
                hi = mid
        if lo == 512:
            lo = 0
        q[head & 1023] = rph ^ shards[lo]
        head += 1
        fold ^= q[tail & 1023]
        tail += 1
    ms = (time.perf_counter() - t0) * 1000.0
    est_500k_ms = ms * 5.0
    print(f"lang=Python3_100k_scaled_to_500k ms={est_500k_ms:.3f} raw_100k_ms={ms:.3f} checksum=0x{fold:016x} frames={N}")

if __name__ == "__main__":
    main()
