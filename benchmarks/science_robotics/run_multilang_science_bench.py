#!/usr/bin/env python3
"""Multi-Language Science & Robotics Benchmark Harness (Phase vs C vs C++ vs Rust vs Python/NumPy).

Builds and runs 5-run medians with strict 100% deterministic integer checksum verification
across all 5 languages, plus LLVM IR bounds-check/trap verification for Phase hot worker loops.
"""
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIR = os.path.dirname(os.path.abspath(__file__))
PHASEC = os.path.join(ROOT, "target", "release", "phasec")

BENCHES = [
    "bench_robotics_ekf_slam",
    "bench_robotics_mppi_control",
    "bench_fk_6dof",
]


def prepare_clang19_env() -> dict:
    """Ensure `clang` resolves to `clang-19` on PATH for phasec opaque-pointers IR."""
    env = os.environ.copy()
    clang19 = shutil.which("clang-19")
    if clang19:
        shim_dir = "/tmp/phase_clang19_shim"
        os.makedirs(shim_dir, exist_ok=True)
        shim = os.path.join(shim_dir, "clang")
        if os.path.lexists(shim):
            os.remove(shim)
        os.symlink(clang19, shim)
        env["PATH"] = f"{shim_dir}:{env.get('PATH', '')}"
    return env


def run_5(cmd, env=None):
    times = []
    out = None
    for _ in range(5):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        t1 = time.perf_counter()
        val = res.stdout.strip()
        if out is None:
            out = val
        elif val != out:
            raise RuntimeError(f"Non-deterministic output for {cmd}: {out} vs {val}")
        times.append((t1 - t0) * 1000.0)
    return statistics.median(times), times, out


def audit_hot_loop_ir(ph_src: str, env: dict):
    """Emit LLVM IR and count phase_panic_bounds / phase_trap calls inside par-worker hot loops."""
    with tempfile.NamedTemporaryFile(suffix=".ll", delete=False) as tf:
        ir_path = tf.name
    try:
        subprocess.run([PHASEC, "emit-ir", ph_src, "-o", ir_path], check=True, env=env, capture_output=True)
        with open(ir_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    finally:
        if os.path.exists(ir_path):
            os.remove(ir_path)

    total_panic_bounds = sum(1 for ln in lines if "phase_panic_bounds" in ln)
    in_worker = False
    in_hot_loop = False
    hot_loop_traps = 0
    for ln in lines:
        if ln.startswith("define internal void @__phase_par_worker_"):
            in_worker = True
            in_hot_loop = False
        elif in_worker and ln.startswith("}"):
            in_worker = False
            in_hot_loop = False
        elif in_worker:
            if ln.startswith("bb.pf_cond_"):
                in_hot_loop = True
            elif ln.startswith("bb.pf_after_"):
                in_hot_loop = False
            elif in_hot_loop and ("phase_panic_bounds" in ln or "phase_trap" in ln):
                hot_loop_traps += 1
    return total_panic_bounds, hot_loop_traps


def main() -> None:
    env = prepare_clang19_env()
    print(f"Multi-Language Science & Robotics Benchmark Suite (5-run medians)")
    print(f"Compiler: {PHASEC}")
    print("-" * 108)
    header = (
        f"{'Benchmark':<28} | {'Phase':>8} | {'C':>8} | {'C++20':>8} | {'Rust':>8} | {'Py/NumPy':>9} "
        f"| {'vs C':>6} | {'vs C++':>6} | {'vs Rs':>6} | {'vs Py':>6} | {'Chk':>9}"
    )
    print(header)
    print("-" * 108)

    all_ok = True
    for b in BENCHES:
        ph_src = os.path.join(DIR, f"{b}.ph")
        c_src = os.path.join(DIR, f"{b}.c")
        cpp_src = os.path.join(DIR, f"{b}.cpp")
        rs_src = os.path.join(DIR, f"{b}.rs")
        py_src = os.path.join(DIR, f"{b}.py")

        ph_bin = f"/tmp/{b}_ml_ph"
        c_bin = f"/tmp/{b}_ml_c"
        cpp_bin = f"/tmp/{b}_ml_cpp"
        rs_bin = f"/tmp/{b}_ml_rs"

        subprocess.run([PHASEC, "build", ph_src, "--opt-level", "3", "-o", ph_bin], check=True, env=env)
        subprocess.run(
            ["clang-19", "-O3", "-march=native", "-Wno-invalid-feature-combination", c_src, "-lm", "-o", c_bin],
            check=True,
        )
        if os.path.exists(cpp_src):
            subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", cpp_src, "-lm", "-o", cpp_bin], check=True)
        else:
            subprocess.run(
                ["g++", "-x", "c++", "-std=c++20", "-Drestrict=__restrict__", "-O3", "-march=native", c_src, "-lm", "-o", cpp_bin],
                check=True,
            )
        subprocess.run(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", rs_src, "-o", rs_bin], check=True)

        total_pb, hot_traps = audit_hot_loop_ir(ph_src, env)

        t_ph, _, chk_ph = run_5([ph_bin])
        t_c, _, chk_c = run_5([c_bin])
        t_cpp, _, chk_cpp = run_5([cpp_bin])
        t_rs, _, chk_rs = run_5([rs_bin])
        t_py, _, chk_py = run_5([sys.executable, py_src])

        match = (chk_ph == chk_c == chk_cpp == chk_rs == chk_py)
        if not match:
            all_ok = False

        print(
            f"{b:<28} | {t_ph:6.2f}ms | {t_c:6.2f}ms | {t_cpp:6.2f}ms | {t_rs:6.2f}ms | {t_py:7.2f}ms "
            f"| {t_c/t_ph:5.2f}x | {t_cpp/t_ph:5.2f}x | {t_rs/t_ph:5.2f}x | {t_py/t_ph:5.2f}x | {chk_ph:>9}"
        )
        print(
            f"  -> checksums: Phase={chk_ph}, C={chk_c}, C++={chk_cpp}, Rust={chk_rs}, Py/NumPy={chk_py} "
            f"(match={match}) | IR: phase_panic_bounds={total_pb}, hot_worker_loop_traps={hot_traps}"
        )

    print("-" * 108)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
