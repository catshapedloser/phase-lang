#!/usr/bin/env python3
"""
Phase v2.5B Flagship Demo 6B — 4K (4096x4096) Stencil & Histogram Analytics Benchmark.
Compares:
  1. Pure Python (`legacy_pipeline.py`: `stencil_row_at` + `histogram_row_at`)
  2. Python + NumPy 2.0.2 (vectorized 2D strip)
  3. Verbatim Auto-Migrated Phase 1T (`phasec migrate` output + 4K driver, `-O3`)
  4. Verbatim Auto-Migrated Phase 15c (`phasec migrate` output + `#simd #tile(15) par for`, `-O3`)
  5. C++20 1T & 15c GCD (`cpp_pipeline_4k.cpp`, `-O3 -mcpu=native`)
Enforces exact numerical parity across all 6 runs AND compiles the live `phasec migrate` output directly!
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent.parent
_DEFAULT_PHASEC = (
    Path(os.environ["CARGO_TARGET_DIR"]) / "release" / "phasec"
    if os.environ.get("CARGO_TARGET_DIR")
    else REPO_ROOT / "target" / "release" / "phasec"
)
PHASEC = Path(os.environ.get("PHASEC_BIN", str(_DEFAULT_PHASEC)))
OUT_DIR = Path(
    os.environ.get("DEMO6_BUILD_DIR", str(Path(tempfile.gettempdir()) / "phase_demo6_build"))
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(DEMO_DIR))
import legacy_pipeline  # noqa: E402

W = 4096
H = 4096

PHASE_4K_DRIVER = """
fn mix32(x0: u32) -> u32 {
  let mut x: u32 = x0 ^ x0 >> 16u32
  x = wrapping_mul(x, 0x7feb352du32)
  x = x ^ x >> 15u32
  x = wrapping_mul(x, 0x846ca68bu32)
  x ^ x >> 16u32
}

fn sort_f64(arr: &mut [f64], n: usize)
  requires n <= arr.len
{
  for i in 1usize..n {
    let key: f64 = arr[i]
    let mut j: usize = i
    while j > 0usize && arr[j - 1usize] > key {
      arr[j] = arr[j - 1usize]
      j = j - 1usize
    }
    arr[j] = key
  }
}

#simd
fn run_4k_1t(img: &[f64], row_scores: &mut [f64])
  requires img.len == 16777216usize
  requires row_scores.len == 4096usize
{
  for y in 0usize..4096usize {
    let hs: f64 = histogram_row_at(img, 4096i64, y as i64)
    let ss: f64 = if y >= 1usize && y < 4095usize {
      stencil_row_at(img, 4096i64, y as i64)
    } else {
      0.0
    }
    row_scores[y] = ss + hs
  }
}

#simd
#tile(15)
fn run_4k_par(img: &[f64], row_scores: &mut [f64])
  requires img.len == 16777216usize
  requires row_scores.len == 4096usize
{
  par for y in 0usize..4096usize {
    let hs: f64 = histogram_row_at(img, 4096i64, y as i64)
    let ss: f64 = if y >= 1usize && y < 4095usize {
      stencil_row_at(img, 4096i64, y as i64)
    } else {
      0.0
    }
    row_scores[y] = ss + hs
  }
}

pub fn main() -> i32 {
  let n: usize = 16777216usize
  let h: usize = 4096usize
  let warmup: usize = 2usize
  let reps: usize = 7usize
  region mem {
    let mut img = alloc<f64>(n) in mem
    let mut row_scores = alloc<f64>(h) in mem
    let mut t1_arr = alloc<f64>(reps) in mem
    let mut tp_arr = alloc<f64>(reps) in mem
    par for i in 0usize..n {
      let m: u32 = mix32(wrapping_add(i as u32, 0x51a7u32))
      img[i] = (m >> 16u32 & 1023u32) as f64 * (1.0 / 1024.0)
    }
    let mut total_1t: f64 = 0.0
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      run_4k_1t(img, row_scores)
      let mut acc: f64 = 0.0
      for y in 0usize..h {
        acc = acc + row_scores[y]
      }
      let t1: u64 = now_ns()
      if r >= warmup {
        t1_arr[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      total_1t = acc
    }
    let mut total_par: f64 = 0.0
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      run_4k_par(img, row_scores)
      let mut acc: f64 = 0.0
      for y in 0usize..h {
        acc = acc + row_scores[y]
      }
      let t1: u64 = now_ns()
      if r >= warmup {
        tp_arr[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      total_par = acc
    }
    sort_f64(t1_arr, reps)
    sort_f64(tp_arr, reps)
    print_str("PHASE_1T_MS")
    print_f64(t1_arr[reps / 2usize])
    print_str("PHASE_1T_TOTAL")
    print_f64(total_1t)
    print_str("PHASE_PAR_MS")
    print_f64(tp_arr[reps / 2usize])
    print_str("PHASE_PAR_TOTAL")
    print_f64(total_par)
  }
  0i32
}
"""


def make_4k_image_np() -> np.ndarray:
    idx = (np.arange(W * H, dtype=np.uint32) + np.uint32(0x51A7))
    x = idx ^ (idx >> np.uint32(16))
    x = x * np.uint32(0x7FEB352D)
    x = x ^ (x >> np.uint32(15))
    x = x * np.uint32(0x846CA68B)
    x = x ^ (x >> np.uint32(16))
    vals = ((x >> np.uint32(16)) & np.uint32(1023)).astype(np.float64) * (1.0 / 1024.0)
    return vals.reshape((H, W))


def run_numpy_4k(img: np.ndarray, warmup: int = 2, reps: int = 7):
    times = []
    total = 0.0
    for r in range(-warmup, reps):
        t0 = time.perf_counter()
        acc = 0.0
        av = np.abs(img)
        b0 = float(np.count_nonzero(av < 0.25))
        b1 = float(np.count_nonzero((av >= 0.25) & (av < 0.5)))
        b2 = float(np.count_nonzero((av >= 0.5) & (av < 0.75)))
        b3 = float(W * H) - (b0 + b1 + b2)
        acc += b0 * 0.125 + b1 * 0.375 + b2 * 0.625 + b3 * 0.875

        strip = 256
        for y0 in range(1, H - 1, strip):
            y1 = min(y0 + strip, H - 1)
            p00 = img[y0 - 1:y1 - 1, 0:W - 2]
            p01 = img[y0 - 1:y1 - 1, 1:W - 1]
            p02 = img[y0 - 1:y1 - 1, 2:W]
            p10 = img[y0:y1, 0:W - 2]
            p11 = img[y0:y1, 1:W - 1]
            p12 = img[y0:y1, 2:W]
            p20 = img[y0 + 1:y1 + 1, 0:W - 2]
            p21 = img[y0 + 1:y1 + 1, 1:W - 1]
            p22 = img[y0 + 1:y1 + 1, 2:W]
            blur = (p00 + 2.0 * p01 + p02 + 2.0 * p10 + 4.0 * p11 + 2.0 * p12 + p20 + 2.0 * p21 + p22) * 0.0625
            gx = (p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20)
            gy = (p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02)
            out_px = blur + (np.abs(gx) + np.abs(gy)) * 0.125
            acc += float(out_px.sum()) + float(out_px[out_px > 0.75].sum()) * 1.5
        t1 = time.perf_counter()
        if r >= 0:
            times.append((t1 - t0) * 1000.0)
        total = acc
    times.sort()
    return times[len(times) // 2], total


def run_python_4k(img: np.ndarray):
    # Convert flat image to native Python list[float] BEFORE timing pure Python execution
    flat = img.reshape(-1).tolist()
    t0 = time.perf_counter()
    total = 0.0
    for y in range(H):
        total += legacy_pipeline.histogram_row_at(flat, W, y)
        if 1 <= y < H - 1:
            total += legacy_pipeline.stencil_row_at(flat, W, y)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0, total


def main():
    # 1. Run REAL `phasec migrate --lossless --verify-equiv` -> `migrated_pipeline.ph`
    mig_ph = DEMO_DIR / "migrated_pipeline.ph"
    m_res = subprocess.run(
        [str(PHASEC), "migrate", str(DEMO_DIR / "legacy_pipeline.py"), "-o", str(mig_ph), "--lossless", "--verify-equiv"],
        capture_output=True, text=True, check=True,
    )
    print(m_res.stdout.strip(), flush=True)

    # 2. Build & run the LIVE verbatim `migrated_pipeline.ph` functions directly (ZERO hand-rewrites!)
    live_src = OUT_DIR / "live_migrated_4k.ph"
    live_src.write_text(mig_ph.read_text(encoding="utf-8") + "\n" + PHASE_4K_DRIVER, encoding="utf-8")
    ph_bin = OUT_DIR / "phase_pipeline_4k"
    subprocess.run([str(PHASEC), "build", "--opt-level", "3", str(live_src), "-o", str(ph_bin)], check=True)
    ph_out = subprocess.run([str(ph_bin)], capture_output=True, text=True, check=True).stdout.splitlines()
    ph_1t_ms = float(ph_out[1])
    ph_1t_tot = float(ph_out[3])
    ph_par_ms = float(ph_out[5])
    ph_par_tot = float(ph_out[7])

    # 3. Build & run C++20 4K binary
    cpp_bin = OUT_DIR / "cpp_pipeline_4k"
    subprocess.run(
        ["clang++", "-std=c++20", "-O3", "-mcpu=native", "-ffp-contract=off", "-fno-fast-math",
         "-Wall", "-Wextra", "-Werror", str(DEMO_DIR / "cpp_pipeline_4k.cpp"), "-o", str(cpp_bin)],
        check=True,
    )
    cpp_lines = dict(l.split() for l in subprocess.run([str(cpp_bin)], capture_output=True, text=True, check=True).stdout.splitlines())
    cpp_1t_ms, cpp_1t_tot = float(cpp_lines["CPP_1T_MS"]), float(cpp_lines["CPP_1T_TOTAL"])
    cpp_par_ms, cpp_par_tot = float(cpp_lines["CPP_PAR_MS"]), float(cpp_lines["CPP_PAR_TOTAL"])

    # 4. Run NumPy 4K & Pure Python 4K
    img = make_4k_image_np()
    np_ms, np_tot = run_numpy_4k(img)
    py_ms, py_tot = run_python_4k(img)

    # 5. Verify exact numerical parity across all 6 implementations
    for label, val in [
        ("NumPy", np_tot), ("C++20 1T", cpp_1t_tot), ("C++20 15c", cpp_par_tot),
        ("Migrated Phase 1T", ph_1t_tot), ("Migrated Phase 15c", ph_par_tot),
    ]:
        rel = abs(val - py_tot) / max(abs(py_tot), 1.0)
        assert rel < 1e-11, f"PARITY FAIL {label}: got={val} vs py={py_tot} rel={rel:.3e}"

    print("\n=== DEMO 6B 4K (4096x4096) STENCIL + HISTOGRAM SCORECARD (VERBATIM MIGRATED) ===", flush=True)
    print(f"  Pure Python (`legacy_pipeline.py`)  : {py_ms:9.2f} ms  (1.0x)    | total={py_tot:.6f}")
    print(f"  Python + NumPy 2.0.2 (Vectorized)   : {np_ms:9.2f} ms  ({py_ms / np_ms:6.1f}x) | total={np_tot:.6f}")
    print(f"  C++20 1T (-O3 -mcpu=native)         : {cpp_1t_ms:9.2f} ms  ({py_ms / cpp_1t_ms:6.1f}x) | total={cpp_1t_tot:.6f}")
    print(f"  Verbatim Migrated Phase 1T (-O3)    : {ph_1t_ms:9.2f} ms  ({py_ms / ph_1t_ms:6.1f}x) | total={ph_1t_tot:.6f}")
    print(f"  C++20 15c GCD (-O3 -mcpu=native)    : {cpp_par_ms:9.2f} ms  ({py_ms / cpp_par_ms:6.1f}x) | total={cpp_par_tot:.6f}")
    print(f"  Verbatim Migrated Phase 15c (par)   : {ph_par_ms:9.2f} ms  ({py_ms / ph_par_ms:6.1f}x) | total={ph_par_tot:.6f}")
    print(f"  Max rel err vs Pure Python          : {max(abs(ph_par_tot - py_tot), abs(ph_1t_tot - py_tot)) / abs(py_tot):.3e} (0 mismatches!)")


if __name__ == "__main__":
    main()
