#!/usr/bin/env python3
import os, statistics, subprocess, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIR = os.path.dirname(os.path.abspath(__file__))
PHASEC = os.path.join(ROOT, "target", "release", "phasec")

BENCHES = ["bench_doom_raycaster", "bench_minecraft_voxels"]

def run_5(cmd):
    times = []
    out = None
    for _ in range(5):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        val = res.stdout.strip()
        if out is None:
            out = val
        elif val != out:
            raise RuntimeError(f"Non-deterministic output: {out} vs {val}")
        times.append((t1 - t0) * 1000.0)
    return statistics.median(times), out

for b in BENCHES:
    ph_bin = f"/tmp/{b}_ph"
    c_bin = f"/tmp/{b}_c"
    rs_bin = f"/tmp/{b}_rs"

    subprocess.run([PHASEC, "build", os.path.join(DIR, f"{b}.ph"), "--opt-level", "3", "-o", ph_bin], check=True)
    subprocess.run(["clang-19", "-O3", "-march=native", "-Wno-invalid-feature-combination", os.path.join(DIR, f"{b}.c"), "-lm", "-o", c_bin], check=True)
    subprocess.run(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", os.path.join(DIR, f"{b}.rs"), "-o", rs_bin], check=True)

    t_ph, chk_ph = run_5([ph_bin])
    t_c, chk_c = run_5([c_bin])
    t_rs, chk_rs = run_5([rs_bin])

    match = (chk_ph == chk_c == chk_rs)
    extra = f" ({60.0 / (t_ph / 1000.0):.1f} FPS)" if "doom" in b else f" ({4194304.0 / (t_ph / 1000.0) / 1e6:.1f}M blocks/s)"
    print(f"{b}: Phase={t_ph:.2f}ms{extra} | C={t_c:.2f}ms ({t_c/t_ph:.2f}x) | Rust={t_rs:.2f}ms ({t_rs/t_ph:.2f}x) | chk=({chk_ph}, {chk_c}, {chk_rs}) match={match}")
    if not match:
        raise SystemExit(1)
