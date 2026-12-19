import time

N = 2_000_000
BUCKETS = 256
MASK32 = 0xFFFFFFFF


def fill_xorshift32(seed: int) -> list[int]:
    x = seed & MASK32
    arr = [0] * N
    for i in range(N):
        x = (x ^ ((x << 13) & MASK32)) & MASK32
        x = (x ^ (x >> 17)) & MASK32
        x = (x ^ ((x << 5) & MASK32)) & MASK32
        arr[i] = x
    return arr


def radix_pass(src: list[int], dst: list[int], shift: int) -> None:
    counts = [0] * BUCKETS
    for v in src:
        counts[(v >> shift) & 0xFF] += 1
    total = 0
    for b in range(BUCKETS):
        c = counts[b]
        counts[b] = total
        total += c
    for v in src:
        bucket = (v >> shift) & 0xFF
        pos = counts[bucket]
        counts[bucket] = pos + 1
        dst[pos] = v


def verify_sorted(arr: list[int]) -> int:
    ok = 1
    prev = arr[0]
    for i in range(1, N):
        cur = arr[i]
        if cur < prev:
            ok = 0
        prev = cur
    return ok


def compute_checksum(arr: list[int]) -> int:
    chk = 0
    for i in range(0, N, 1000):
        chk = (chk * 31 + arr[i]) & 0x7FFFFFFF
    chk = (chk * 31 + arr[0]) & 0x7FFFFFFF
    chk = (chk * 31 + arr[N - 1]) & 0x7FFFFFFF
    return chk


def main() -> None:
    src = fill_xorshift32(0x12345678)
    dst = [0] * N

    t0 = time.perf_counter()
    radix_pass(src, dst, 0)
    radix_pass(dst, src, 8)
    radix_pass(src, dst, 16)
    radix_pass(dst, src, 24)
    ms = (time.perf_counter() - t0) * 1000.0

    sorted_ok = verify_sorted(src)
    chk = compute_checksum(src)
    print(f"checksum={chk} sorted={sorted_ok} ms={ms:.3f}")


if __name__ == "__main__":
    main()
