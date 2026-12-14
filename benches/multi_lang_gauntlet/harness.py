#!/usr/bin/env python3
"""
Phase V2.5B — 7-Language Symmetric Rosetta Benchmark Gauntlet Harness.
Compiles & runs Native Phase (`phasec build --opt-level 3`) alongside C++20, Rust,
Swift, Node.js, Python + NumPy, and pure Python in ONE clean, un-stitched serial pass
(3 untimed warmup reps + 7 timed reps in `full` mode; 0 warmup + 1 rep in `parity` mode),
captures exact macOS Mach kernel Peak RSS MiB via `/usr/bin/time -l`, reports clean LOC
counts, and enforces ZERO checksum drift across all 7 languages (83 variants).

Compiled binaries are placed strictly outside the git tree (`ROSETTA_BUILD_DIR`,
defaulting to `/tmp/phase_rosetta_build`).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
_DEFAULT_PHASEC = (
    Path(os.environ["CARGO_TARGET_DIR"]) / "release" / "phasec"
    if os.environ.get("CARGO_TARGET_DIR")
    else REPO_ROOT / "target" / "release" / "phasec"
)
PHASEC = Path(os.environ.get("PHASEC_BIN", str(_DEFAULT_PHASEC)))
BUILD_DIR = Path(
    os.environ.get("ROSETTA_BUILD_DIR", str(Path(tempfile.gettempdir()) / "phase_rosetta_build"))
)

CPP_BIN = str(BUILD_DIR / "rosetta_cpp")
RUST_TARGET_DIR = BUILD_DIR / "rust_target"
RUST_BIN = str(RUST_TARGET_DIR / "release" / "rosetta_rust")
SWIFT_BIN = str(BUILD_DIR / "rosetta_swift")
PHASE_BIN_DIR = BUILD_DIR / "phase_bins"
NODE_JS = str(ROOT / "node" / "rosetta_node.mjs")
PY_PURE = str(ROOT / "python" / "rosetta_python.py")
PY_NUMPY = str(ROOT / "numpy" / "rosetta_numpy.py")

PHASE_SRCS = [
    "r1_swarm_1t",
    "r1_swarm_par",
    "r2_stencil_1t",
    "r2_stencil_par",
    "r3_dense_1t",
    "r3_dense_par",
    "r3_ternary_lut_1t",
    "r3_ternary_lut_par",
    "r3_ternary_t2_sme2",
    "r3_ternary_t2_metal",
    "r4_crypto_1t",
    "r4_crypto_par",
]


def phase_bin(stem: str) -> str:
    return str(PHASE_BIN_DIR / stem)


SUITE = [
    # (workload_group, lang_label, cmd_prefix, bench_name, desc, is_phase)
    # R1: 100K-entity spatial physics tick (10 ticks)
    ("R1", "Phase",  [phase_bin("r1_swarm_1t")],   "r1_soa_1t",            "SoA Table 1T",      True),
    ("R1", "Phase",  [phase_bin("r1_swarm_par")],  "r1_soa_15c_par",       "SoA Table 15c par", True),
    ("R1", "C++20",  [CPP_BIN],                    "r1_oop_1t",            "AoS OOP 1T",        False),
    ("R1", "C++20",  [CPP_BIN],                    "r1_soa_1t",            "SoA 1T",            False),
    ("R1", "C++20",  [CPP_BIN],                    "r1_soa_15c_gcd",       "SoA 15c GCD",       False),
    ("R1", "C++20",  [CPP_BIN],                    "r1_soa_15c_pool",      "SoA 15c Spin-Pool", False),
    ("R1", "Rust",   [RUST_BIN],                   "r1_oop_1t",            "AoS OOP 1T",        False),
    ("R1", "Rust",   [RUST_BIN],                   "r1_soa_1t",            "SoA 1T",            False),
    ("R1", "Rust",   [RUST_BIN],                   "r1_soa_15c_gcd",       "SoA 15c GCD",       False),
    ("R1", "Rust",   [RUST_BIN],                   "r1_soa_15c_pool",      "SoA 15c Spin-Pool", False),
    ("R1", "Swift",  [SWIFT_BIN],                  "r1_oop_1t",            "AoS OOP 1T",        False),
    ("R1", "Swift",  [SWIFT_BIN],                  "r1_soa_1t",            "SoA 1T",            False),
    ("R1", "Swift",  [SWIFT_BIN],                  "r1_soa_15c_gcd",       "SoA 15c GCD",       False),
    ("R1", "Node",   ["node", NODE_JS],            "r1_oop_1t",            "OOP Class 1T",      False),
    ("R1", "Node",   ["node", NODE_JS],            "r1_soa_1t",            "TypedArray SoA 1T", False),
    ("R1", "NumPy",  ["python3", PY_NUMPY],        "r1_soa_vec",           "Vectorized SoA",    False),
    ("R1", "Python", ["python3", PY_PURE],         "r1_oop_1t",            "__slots__ OOP 1T",  False),

    # R2: 4096x4096 3x3 Stencil + 256-bin Histogram
    ("R2", "Phase",  [phase_bin("r2_stencil_1t")],  "r2_1t",               "#simd 1T",          True),
    ("R2", "Phase",  [phase_bin("r2_stencil_par")], "r2_15c_simd_par",     "#simd 15c par",     True),
    ("R2", "C++20",  [CPP_BIN],                     "r2_1t",               "Scalar 1T",         False),
    ("R2", "C++20",  [CPP_BIN],                     "r2_15c_gcd",          "Scalar 15c GCD",    False),
    ("R2", "C++20",  [CPP_BIN],                     "r2_15c_pool",         "Scalar 15c Pool",   False),
    ("R2", "C++20",  [CPP_BIN],                     "r2_15c_neon_gcd",     "NEON 15c GCD",      False),
    ("R2", "C++20",  [CPP_BIN],                     "r2_15c_neon",         "NEON 15c Pool",     False),
    ("R2", "Rust",   [RUST_BIN],                    "r2_1t",               "Scalar 1T",         False),
    ("R2", "Rust",   [RUST_BIN],                    "r2_15c_gcd",          "Scalar 15c GCD",    False),
    ("R2", "Rust",   [RUST_BIN],                    "r2_15c_pool",         "Scalar 15c Pool",   False),
    ("R2", "Swift",  [SWIFT_BIN],                   "r2_1t",               "Scalar 1T",         False),
    ("R2", "Swift",  [SWIFT_BIN],                   "r2_15c_gcd",          "Scalar 15c GCD",    False),
    ("R2", "Node",   ["node", NODE_JS],             "r2_1t",               "Uint8Array 1T",     False),
    ("R2", "NumPy",  ["python3", PY_NUMPY],         "r2_vec",              "Vectorized 2D Strip", False),
    ("R2", "Python", ["python3", PY_PURE],          "r2_1t",               "Pure bytearray 1T", False),

    # R3a: 4096x4096 ML Dense f32 GEMV (64 MiB)
    ("R3_dense", "Phase",  [phase_bin("r3_dense_1t")],  "r3_dense_1t",            "#simd 1T",          True),
    ("R3_dense", "Phase",  [phase_bin("r3_dense_par")], "r3_dense_15c_par",       "#simd 15c par",     True),
    ("R3_dense", "C++20",  [CPP_BIN],                   "r3_dense_1t",            "NEON 1T",           False),
    ("R3_dense", "C++20",  [CPP_BIN],                   "r3_dense_15c_neon_gcd",  "NEON 15c GCD",      False),
    ("R3_dense", "C++20",  [CPP_BIN],                   "r3_dense_15c_neon_pool", "NEON 15c Pool",     False),
    ("R3_dense", "C++20",  [CPP_BIN],                   "r3_dense_accel",         "Accelerate sgemv",  False),
    ("R3_dense", "Rust",   [RUST_BIN],                  "r3_dense_1t",            "NEON 1T",           False),
    ("R3_dense", "Rust",   [RUST_BIN],                  "r3_dense_15c_neon_gcd",  "NEON 15c GCD",      False),
    ("R3_dense", "Rust",   [RUST_BIN],                  "r3_dense_15c_neon_pool", "NEON 15c Pool",     False),
    ("R3_dense", "Swift",  [SWIFT_BIN],                 "r3_dense_1t",            "SIMD4 1T",          False),
    ("R3_dense", "Swift",  [SWIFT_BIN],                 "r3_dense_15c_neon_gcd",  "SIMD4 15c GCD",     False),
    ("R3_dense", "Swift",  [SWIFT_BIN],                 "r3_dense_accel",         "Accelerate sgemv",  False),
    ("R3_dense", "Node",   ["node", NODE_JS],           "r3_dense_1t",            "Float32Array 1T",   False),
    ("R3_dense", "NumPy",  ["python3", PY_NUMPY],       "r3_dense_blas",          "Accelerate W @ x",  False),
    ("R3_dense", "Python", ["python3", PY_PURE],        "r3_dense_1t",            "sum(map(mul)) 1T",  False),

    # R3b: 4096x4096 ML Quantized Ternary GEMV (2-bit 4 MiB / Native 1.60 bpw tensor<t2> 3.20 MiB)
    ("R3_ternary", "Phase",  [phase_bin("r3_ternary_lut_1t")],   "r3_ternary_1t",            "T-MAC LUT 1T",         True),
    ("R3_ternary", "Phase",  [phase_bin("r3_ternary_lut_par")],  "r3_ternary_15c_lut_par",   "T-MAC LUT 15c par",    True),
    ("R3_ternary", "Phase",  [phase_bin("r3_ternary_t2_sme2")],  "r3_ternary_t2_sme2",       "tensor<t2> 1.6b SME2", True),
    ("R3_ternary", "Phase",  [phase_bin("r3_ternary_t2_metal")], "r3_ternary_t2_metal",      "tensor<t2> 1.6b GPU",  True),
    ("R3_ternary", "C++20",  [CPP_BIN],                          "r3_ternary_1t",            "T-MAC LUT 1T",         False),
    ("R3_ternary", "C++20",  [CPP_BIN],                          "r3_ternary_15c_gcd",       "T-MAC LUT 15c GCD",    False),
    ("R3_ternary", "C++20",  [CPP_BIN],                          "r3_ternary_15c_pool",      "T-MAC LUT 15c Pool",   False),
    ("R3_ternary", "C++20",  [CPP_BIN],                          "r3_ternary_15c_sdot_gcd",  "NEON SDOT 15c GCD",    False),
    ("R3_ternary", "C++20",  [CPP_BIN],                          "r3_ternary_15c_sdot_pool", "NEON SDOT 15c Pool",   False),
    ("R3_ternary", "Rust",   [RUST_BIN],                         "r3_ternary_1t",            "T-MAC LUT 1T",         False),
    ("R3_ternary", "Rust",   [RUST_BIN],                         "r3_ternary_15c_gcd",       "T-MAC LUT 15c GCD",    False),
    ("R3_ternary", "Rust",   [RUST_BIN],                         "r3_ternary_15c_pool",      "T-MAC LUT 15c Pool",   False),
    ("R3_ternary", "Rust",   [RUST_BIN],                         "r3_ternary_15c_sdot_gcd",  "NEON SDOT 15c GCD",    False),
    ("R3_ternary", "Rust",   [RUST_BIN],                         "r3_ternary_15c_sdot_pool", "NEON SDOT 15c Pool",   False),
    ("R3_ternary", "Swift",  [SWIFT_BIN],                        "r3_ternary_1t",            "T-MAC LUT 1T",         False),
    ("R3_ternary", "Swift",  [SWIFT_BIN],                        "r3_ternary_15c_gcd",       "T-MAC LUT 15c GCD",    False),
    ("R3_ternary", "Node",   ["node", NODE_JS],                  "r3_ternary_1t",            "T-MAC LUT 1T",         False),
    ("R3_ternary", "NumPy",  ["python3", PY_NUMPY],              "r3_ternary_vec",           "Vectorized LUT",       False),
    ("R3_ternary", "Python", ["python3", PY_PURE],               "r3_ternary_1t",            "T-MAC LUT 1T",         False),

    # R4: 2M-Block Bitwise Crypto Batch (ChaCha 2xQR + IEEE CRC32)
    ("R4", "Phase",  [phase_bin("r4_crypto_1t")],   "r4_1t_lut",         "RE LUT 1T",         True),
    ("R4", "Phase",  [phase_bin("r4_crypto_par")],  "r4_15c_lut_par",    "RE LUT 15c par",    True),
    ("R4", "C++20",  [CPP_BIN],                     "r4_1t_lut",         "LUT 1T",            False),
    ("R4", "C++20",  [CPP_BIN],                     "r4_15c_lut_gcd",    "LUT 15c GCD",       False),
    ("R4", "C++20",  [CPP_BIN],                     "r4_15c_lut_pool",   "LUT 15c Pool",      False),
    ("R4", "C++20",  [CPP_BIN],                     "r4_15c_hwcrc_gcd",  "NEON+HWCRC 15c GCD", False),
    ("R4", "C++20",  [CPP_BIN],                     "r4_15c_hwcrc_pool", "NEON+HWCRC 15c Pool", False),
    ("R4", "Rust",   [RUST_BIN],                    "r4_1t_lut",         "LUT 1T",            False),
    ("R4", "Rust",   [RUST_BIN],                    "r4_15c_lut_gcd",    "LUT 15c GCD",       False),
    ("R4", "Rust",   [RUST_BIN],                    "r4_15c_lut_pool",   "LUT 15c Pool",      False),
    ("R4", "Rust",   [RUST_BIN],                    "r4_15c_hwcrc_gcd",  "NEON+HWCRC 15c GCD", False),
    ("R4", "Rust",   [RUST_BIN],                    "r4_15c_hwcrc_pool", "NEON+HWCRC 15c Pool", False),
    ("R4", "Swift",  [SWIFT_BIN],                   "r4_1t_lut",         "LUT 1T",            False),
    ("R4", "Swift",  [SWIFT_BIN],                   "r4_15c_lut_gcd",    "LUT 15c GCD",       False),
    ("R4", "Node",   ["node", NODE_JS],             "r4_1t_lut",         "Uint32 LUT 1T",     False),
    ("R4", "NumPy",  ["python3", PY_NUMPY],         "r4_vec_lut",        "Vectorized LUT",    False),
    ("R4", "Python", ["python3", PY_PURE],          "r4_1t_lut",         "Pure LUT 1T",       False),
]

SOURCE_FILES = {
    "C++20":  (ROOT / "cpp" / "rosetta_cpp.cpp", "//"),
    "Rust":   (ROOT / "rust" / "src" / "main.rs", "//"),
    "Swift":  (ROOT / "swift" / "rosetta_swift.swift", "//"),
    "Node":   (ROOT / "node" / "rosetta_node.mjs", "//"),
    "NumPy":  (ROOT / "numpy" / "rosetta_numpy.py", "#"),
    "Python": (ROOT / "python" / "rosetta_python.py", "#"),
}

PHASE_CORE_5 = [
    ROOT / "phase" / "r1_swarm_par.ph",
    ROOT / "phase" / "r2_stencil_par.ph",
    ROOT / "phase" / "r3_dense_par.ph",
    ROOT / "phase" / "r3_ternary_t2_sme2.ph",
    ROOT / "phase" / "r4_crypto_par.ph",
]


def count_clean_loc(path: Path, comment_prefix: str) -> dict:
    total = 0
    clean = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            total += 1
            s = line.strip()
            if not s or s.startswith(comment_prefix):
                continue
            clean += 1
    rel = os.path.relpath(path, REPO_ROOT)
    return {"total_lines": total, "clean_loc": clean, "path": rel}


def count_phase_loc() -> dict:
    all_files = sorted((ROOT / "phase").glob("*.ph"))
    total_all = 0
    clean_all = 0
    for p in all_files:
        d = count_clean_loc(p, "//")
        total_all += d["total_lines"]
        clean_all += d["clean_loc"]
    total_core5 = 0
    clean_core5 = 0
    for p in PHASE_CORE_5:
        d = count_clean_loc(p, "//")
        total_core5 += d["total_lines"]
        clean_core5 += d["clean_loc"]
    return {
        "total_lines": total_all,
        "clean_loc": clean_all,
        "core5_total_lines": total_core5,
        "core5_clean_loc": clean_core5,
        "file_count": len(all_files),
        "path": os.path.relpath(ROOT / "phase", REPO_ROOT),
    }


def build_all():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    PHASE_BIN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"--- Building native binaries into {BUILD_DIR} (zero repo artifacts) ---", flush=True)

    # 1. C++20
    subprocess.run(
        [
            "clang++", "-std=c++20", "-O3", "-mcpu=native",
            "-ffp-contract=off", "-fno-fast-math",
            "-DACCELERATE_NEW_LAPACK", "-Wall", "-Wextra", "-Werror",
            "-framework", "Accelerate",
            str(ROOT / "cpp" / "rosetta_cpp.cpp"), "-o", CPP_BIN,
        ],
        check=True,
    )
    print("  Built C++20 rosetta_cpp", flush=True)

    # 2. Rust (build with --target-dir outside repo)
    subprocess.run(
        [
            "cargo", "build", "--release",
            "--manifest-path", str(ROOT / "rust" / "Cargo.toml"),
            "--target-dir", str(RUST_TARGET_DIR),
        ],
        check=True,
    )
    print("  Built Rust rosetta_rust", flush=True)

    # 3. Swift
    subprocess.run(
        [
            "swiftc", "-O", "-whole-module-optimization",
            "-Xcc", "-DACCELERATE_NEW_LAPACK", "-warnings-as-errors",
            str(ROOT / "swift" / "rosetta_swift.swift"), "-o", SWIFT_BIN,
        ],
        check=True,
    )
    print("  Built Swift rosetta_swift", flush=True)

    # 4. Native Phase (all 12 standalone executables)
    for stem in PHASE_SRCS:
        src = ROOT / "phase" / f"{stem}.ph"
        dst = phase_bin(stem)
        subprocess.run(
            [str(PHASEC), "build", "--opt-level", "3", str(src), "-o", dst],
            check=True,
        )
    print(f"  Built Native Phase ({len(PHASE_SRCS)} binaries via phasec --opt-level 3)", flush=True)


def run_one(cmd_prefix, bench_name, reps, warmup, is_phase):
    if is_phase:
        cmd = ["/usr/bin/time", "-l"] + cmd_prefix
    else:
        cmd = ["/usr/bin/time", "-l"] + cmd_prefix + [bench_name, str(reps), str(warmup)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    rss_bytes = 0
    m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    if m:
        rss_bytes = int(m.group(1))

    if is_phase:
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        idx = None
        for i, ln in enumerate(lines):
            if ln.startswith("PHASE_RESULT "):
                idx = i
                break
        if idx is None or idx + 6 >= len(lines):
            raise RuntimeError(f"No PHASE_RESULT block from {cmd}: stdout={proc.stdout!r}")
        variant = lines[idx].split()[1]
        med = float(lines[idx + 1])
        mn = float(lines[idx + 2])
        mx = float(lines[idx + 3])
        hi = int(lines[idx + 4])
        lo = int(lines[idx + 5])
        ph_reps = int(lines[idx + 6])
        chk = f"0x{((hi << 32) | lo):016x}"
        return {
            "variant": variant,
            "median_ms": med,
            "min_ms": mn,
            "max_ms": mx,
            "checksum": chk,
            "reps": ph_reps,
            "warmup": 3,
            "peak_rss_mib": round(rss_bytes / (1024.0 * 1024.0), 2),
        }

    res_line = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            res_line = line.strip()
            break
    if not res_line:
        raise RuntimeError(f"No RESULT line from {cmd}: stdout={proc.stdout!r} stderr={proc.stderr!r}")
    parts = res_line.split()
    return {
        "variant": parts[1],
        "median_ms": float(parts[2]),
        "min_ms": float(parts[3]),
        "max_ms": float(parts[4]),
        "checksum": parts[5],
        "reps": int(parts[6]),
        "warmup": warmup,
        "peak_rss_mib": round(rss_bytes / (1024.0 * 1024.0), 2),
    }


def main():
    mode = sys.argv[1] if len(sys.argv) >= 2 else "parity"
    if mode not in ("parity", "full", "build"):
        sys.stderr.write("Usage: harness.py [build|parity|full]\n")
        sys.exit(1)

    build_all()
    if mode == "build":
        return

    reps = 1 if mode == "parity" else 7
    warmup = 0 if mode == "parity" else 3
    print(f"\n=== ROSETTA 7-LANGUAGE SYMMETRIC GAUNTLET (mode={mode}, reps={reps}, warmup={warmup}) ===", flush=True)

    loc_info = {"Phase": count_phase_loc()}
    for lang, (p, pref) in SOURCE_FILES.items():
        loc_info[lang] = count_clean_loc(p, pref)

    print("\n--- Clean LOC Counts ---")
    ph_loc = loc_info["Phase"]
    print(
        f"  {'Phase':7s}: core5_clean_loc={ph_loc['core5_clean_loc']:4d} "
        f"(all_12_standalone_clean={ph_loc['clean_loc']:4d}, files={ph_loc['file_count']})"
    )
    for lang in SOURCE_FILES:
        info = loc_info[lang]
        print(f"  {lang:7s}: clean_loc={info['clean_loc']:4d} (total={info['total_lines']:4d})")

    results = []
    ref_checksums = {}
    drift_errors = 0

    print("\n--- Executing Benchmarks Serially (Zero Stitching, Isolated Process per Variant) ---")
    for group, lang, cmd_prefix, bench_name, desc, is_phase in SUITE:
        rec = run_one(cmd_prefix, bench_name, reps, warmup, is_phase)
        rec.update({"group": group, "lang": lang, "desc": desc})
        results.append(rec)
        if group not in ref_checksums:
            ref_checksums[group] = rec["checksum"]
        match = (rec["checksum"] == ref_checksums[group])
        status = "MATCH" if match else f"DRIFT!! (exp {ref_checksums[group]})"
        if not match:
            drift_errors += 1
        print(
            f"  [{group:10s}] {lang:6s} | {bench_name:24s} ({desc:20s}) | "
            f"med={rec['median_ms']:9.3f} ms (min={rec['min_ms']:8.3f}, max={rec['max_ms']:8.3f}) | "
            f"RSS={rec['peak_rss_mib']:6.2f} MiB | {rec['checksum']} [{status}]",
            flush=True,
        )

    print(f"\n=== PARITY SUMMARY: {len(results) - drift_errors}/{len(results)} MATCH | drift_errors={drift_errors} ===", flush=True)
    if drift_errors != 0:
        sys.exit(2)

    if mode == "full":
        out_json = ROOT / "rosetta_results.json"
        payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "full_unstitched_7lang",
            "reps": reps,
            "warmup": warmup,
            "language_count": 7,
            "variant_count": len(results),
            "drift_errors": drift_errors,
            "loc": loc_info,
            "ref_checksums": ref_checksums,
            "results": results,
        }
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote fresh un-stitched {out_json}", flush=True)


if __name__ == "__main__":
    main()
