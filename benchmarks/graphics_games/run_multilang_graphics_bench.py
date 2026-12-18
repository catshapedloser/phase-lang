#!/usr/bin/env python3
import os
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIR = os.path.dirname(os.path.abspath(__file__))
PHASEC = os.path.join(ROOT, "target", "release", "phasec")

BENCHES = [
    "bench_sdf_raymarch_3d",
    "bench_bvh_raytrace",
    "bench_pbr_deferred_3d",
]

RUNS = 5


def setup_clang_shim_env():
    shim_dir = "/tmp/phase_clang_shim"
    os.makedirs(shim_dir, exist_ok=True)
    clang19 = shutil.which("clang-19")
    if clang19:
        shim = os.path.join(shim_dir, "clang")
        if not os.path.exists(shim):
            os.symlink(clang19, shim)
    env = os.environ.copy()
    env["PATH"] = f"{shim_dir}:{env.get('PATH', '')}"
    return env


def run_median(cmd, runs=RUNS):
    times = []
    out = None
    for _ in range(runs):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        val = res.stdout.strip()
        if out is None:
            out = val
        elif val != out:
            raise RuntimeError(f"Non-deterministic output for {cmd}: {out} vs {val}")
        times.append((t1 - t0) * 1000.0)
    return statistics.median(times), times, out


def main():
    env = setup_clang_shim_env()
    print(f"=== Phase Wave 22: 6-Language 3D Graphics Benchmark Suite ({RUNS}-run median) ===\n")

    all_ok = True
    for b in BENCHES:
        ph_bin = f"/tmp/{b}_ph"
        c_bin = f"/tmp/{b}_c"
        cpp_bin = f"/tmp/{b}_cpp"
        rs_bin = f"/tmp/{b}_rs"
        js_src = os.path.join(DIR, f"{b}.js")
        py_src = os.path.join(DIR, f"{b}.py")

        subprocess.run(
            [PHASEC, "build", os.path.join(DIR, f"{b}.ph"), "--opt-level", "3", "-o", ph_bin],
            env=env,
            check=True,
        )
        subprocess.run(
            ["clang-19", "-O3", "-march=native", "-Wno-invalid-feature-combination", os.path.join(DIR, f"{b}.c"), "-lm", "-o", c_bin],
            check=True,
        )
        subprocess.run(
            ["g++", "-std=c++20", "-O3", "-march=native", os.path.join(DIR, f"{b}.cpp"), "-lm", "-o", cpp_bin],
            check=True,
        )
        subprocess.run(
            ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", os.path.join(DIR, f"{b}.rs"), "-o", rs_bin],
            check=True,
        )

        results = {}
        for lang, cmd in [
            ("Phase", [ph_bin]),
            ("C", [c_bin]),
            ("C++20", [cpp_bin]),
            ("Rust", [rs_bin]),
            ("Node.js", ["node", js_src]),
            ("Py+NumPy", [sys.executable, py_src]),
        ]:
            med, raw, chk = run_median(cmd)
            results[lang] = (med, raw, chk)

        chks = {k: v[2] for k, v in results.items()}
        unique_chks = set(chks.values())
        match = len(unique_chks) == 1
        if not match:
            all_ok = False

        t_ph = results["Phase"][0]
        print(f"Benchmark: {b}")
        print(f"  Checksum: {results['Phase'][2]} | 100% Match across all 6 languages: {match}")
        if not match:
            print(f"  MISMATCH DETAILS: {chks}")
        for lang in ["Phase", "C", "C++20", "Rust", "Node.js", "Py+NumPy"]:
            med, _, chk = results[lang]
            speedup = med / t_ph
            print(f"  {lang:9s}: {med:8.2f} ms | Phase speedup: {speedup:6.2f}x | chk={chk}")
        print()

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
