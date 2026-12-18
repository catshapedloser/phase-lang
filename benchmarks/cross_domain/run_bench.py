import os, subprocess, statistics, time

env = os.environ.copy()
env["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:" + env["PATH"]
env["RUSTUP_HOME"] = os.path.expanduser("~/.rustup")
env["CARGO_HOME"] = os.path.expanduser("~/.cargo")

benches = [
    ("bench_3d_matmul", "3D/ML Matmul 384x384 (Phase par_for vs serial C/Rust)"),
    ("bench_robotics_kalman", "Robotics 10M-step Kalman+PID (single-thread)"),
    ("bench_web_scan", "Web 32MB FNV-1a + HTTP Delimiter Scan (single-thread)"),
    ("bench_sci_dot", "Scientific 16M f64 Dot Product (Phase par_reduce vs serial C/Rust)"),
]

def run_timed(cmd, runs=5):
    times = []
    out_val = None
    for _ in range(runs):
        t0 = time.perf_counter()
        res = subprocess.run([cmd], capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        out_val = res.stdout.strip()
        times.append((t1 - t0) * 1000.0)
    return statistics.median(times), out_val

for name, desc in benches:
    ph_bin = f"/tmp/{name}_ph"
    c_bin = f"/tmp/{name}_c"
    rs_bin = f"/tmp/{name}_rs"
    subprocess.run(["./target/release/phasec", "build", "--opt-level", "3", f"benchmarks/cross_domain/{name}.ph", "-o", ph_bin], env=env, check=True)
    subprocess.run(["clang", "-O3", "-march=native", f"benchmarks/cross_domain/{name}.c", "-o", c_bin, "-lm"], env=env, check=True)
    subprocess.run(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", f"benchmarks/cross_domain/{name}.rs", "-o", rs_bin], env=env, check=True)
    t_ph, v_ph = run_timed(ph_bin)
    t_c, v_c = run_timed(c_bin)
    t_rs, v_rs = run_timed(rs_bin)
    match = (v_ph == v_c == v_rs)
    print(f"{name}: {desc}")
    print(f"  checksums: Phase={v_ph} C={v_c} Rust={v_rs} match={match}")
    print(f"  median ms (5 runs): Phase={t_ph:.2f}ms | C(-O3)={t_c:.2f}ms ({t_c/t_ph:.2f}x) | Rust(-O3)={t_rs:.2f}ms ({t_rs/t_ph:.2f}x)")
