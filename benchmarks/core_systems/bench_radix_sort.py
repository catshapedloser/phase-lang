import sys
from array import array

N_KEYS = 2_000_000
SEED_U32 = 2_654_435_769
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
SIGN64 = 1 << 63
MOD64 = 1 << 64


def fill_xorshift32_py(n: int, seed: int) -> array:
    arr = array("I", [0]) * n
    state = seed & MASK32
    for i in range(n):
        state ^= (state << 13) & MASK32
        state ^= state >> 17
        state ^= (state << 5) & MASK32
        arr[i] = state
    return arr


def radix_pass_py(src: array, dst: array, counts: list[int], shift: int) -> None:
    for b in range(256):
        counts[b] = 0
    if shift == 0:
        for v in src:
            counts[v & 255] += 1
    else:
        for v in src:
            counts[(v >> shift) & 255] += 1
    total = 0
    for b in range(256):
        c = counts[b]
        counts[b] = total
        total += c
    if shift == 0:
        for v in src:
            b = v & 255
            pos = counts[b]
            counts[b] = pos + 1
            dst[pos] = v
    else:
        for v in src:
            b = (v >> shift) & 255
            pos = counts[b]
            counts[b] = pos + 1
            dst[pos] = v


def run_pure_python() -> tuple[int, int]:
    src = fill_xorshift32_py(N_KEYS, SEED_U32)
    dst = array("I", [0]) * N_KEYS
    counts = [0] * 256

    radix_pass_py(src, dst, counts, 0)
    radix_pass_py(dst, src, counts, 8)
    radix_pass_py(src, dst, counts, 16)
    radix_pass_py(dst, src, counts, 24)

    ok = 1
    prev = 0
    acc = 0
    for i, cur in enumerate(src):
        if i > 0 and cur < prev:
            ok = 0
        prev = cur
        acc = (acc + (i + 1) * cur) & MASK64

    checksum = acc - MOD64 if acc >= SIGN64 else acc
    return ok, checksum


def run_numpy() -> tuple[int, int]:
    import numpy as np

    src_arr = fill_xorshift32_py(N_KEYS, SEED_U32)
    arr = np.frombuffer(src_arr, dtype=np.uint32).copy()
    arr.sort(kind="stable")
    ok = 1 if bool(np.all(arr[:-1] <= arr[1:])) else 0
    weights = np.arange(1, N_KEYS + 1, dtype=np.uint64)
    acc = int(np.sum(weights * arr.astype(np.uint64), dtype=np.uint64))
    checksum = acc - MOD64 if acc >= SIGN64 else acc
    return ok, checksum


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "pure"
    if mode == "numpy":
        sorted_ok, checksum = run_numpy()
    else:
        sorted_ok, checksum = run_pure_python()
    print(f"sorted={sorted_ok}\n{checksum}")


if __name__ == "__main__":
    main()
