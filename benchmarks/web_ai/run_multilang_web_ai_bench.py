#!/usr/bin/env python3
"""
Reproducible 6-Language Web & AI/ML Benchmark Runner (Phase, C, C++20, Rust, Node.js V8, Python/NumPy)
Benchmarks:
  1. bench_ai_flash_attention  (Multi-Head Causal Tiled Online-Softmax FlashAttention: 8x512x64, Bc=32)
  2. bench_transformer_fused   (Fused Transformer RMSNorm + SwiGLU + Residual: 2048x1024, 16 layers)
  3. bench_web_json_csv        (32 MiB JSON/CSV Structural Byte-Scanner + FNV-1a Hash)
"""
import os
import re
import statistics
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = "/tmp/phase_multilang_web_ai_bench"
SHIM_DIR = os.path.join(BUILD_DIR, "bin")

RUNS = 5


def setup_env():
    os.makedirs(SHIM_DIR, exist_ok=True)
    clang_shim = os.path.join(SHIM_DIR, "clang")
    if os.path.islink(clang_shim) or os.path.exists(clang_shim):
        os.unlink(clang_shim)
    os.symlink("/usr/bin/clang-19", clang_shim)

    env = os.environ.copy()
    env["RUSTUP_HOME"] = os.path.expanduser("~/.rustup")
    env["CARGO_HOME"] = os.path.expanduser("~/.cargo")
    env["PATH"] = f"{SHIM_DIR}:{os.path.expanduser('~')}/.cargo/bin:/usr/local/cargo/bin:" + env["PATH"]
    return env


def compile_cmd(cmd, env):
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_wall_5(cmd, env):
    times = []
    chks = set()
    for _ in range(RUNS):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        chks.add(res.stdout.strip())
        times.append((t1 - t0) * 1000.0)
    assert len(chks) == 1, f"Non-deterministic checksums for {cmd}: {chks}"
    return statistics.median(times), next(iter(chks))


def audit_flash_attention_ir(env):
    ir_path = os.path.join(BUILD_DIR, "bench_ai_flash_attention.ll")
    compile_cmd([
        "./target/release/phasec", "emit-ir",
        "benchmarks/web_ai/bench_ai_flash_attention.ph", "-o", ir_path,
    ], env)
    with open(ir_path, "r", encoding="utf-8") as f:
        ir_text = f.read()

    m = re.search(
        r"(define internal void @__phase_par_worker_0\([^)]*\)[^{]*\{.*?\n\})",
        ir_text,
        re.DOTALL,
    )
    assert m is not None, "Could not locate @__phase_par_worker_0 in emitted LLVM IR"
    worker_ir = m.group(1)
    bounds_traps = len(re.findall(r"phase_panic_bounds", worker_ir))
    generic_traps = len(re.findall(r"call void @phase_trap", worker_ir))
    print("=== IR Audit: bench_ai_flash_attention.ph (@__phase_par_worker_0) ===")
    print(f"  phase_panic_bounds calls in hot worker : {bounds_traps}")
    print(f"  phase_trap calls in hot worker         : {generic_traps}")
    assert bounds_traps == 0 and generic_traps == 0, (
        f"Expected 0 traps in hot worker, found bounds={bounds_traps}, trap={generic_traps}"
    )
    print("  STATUS: PASS (0 traps in hot par-for worker)")


def run_benchmark_suite(name, title, base_rel, env, extra_c_libs=None, throughput_mib=None):
    extra_c_libs = extra_c_libs or []
    c_flags = ["-std=c11", "-O3", "-march=native", "-Wno-invalid-feature-combination"]
    cpp_flags = ["-std=c++20", "-O3", "-march=native"]

    ph_bin = os.path.join(BUILD_DIR, f"{name}_ph")
    c_bin = os.path.join(BUILD_DIR, f"{name}_c")
    cpp_bin = os.path.join(BUILD_DIR, f"{name}_cpp")
    rs_bin = os.path.join(BUILD_DIR, f"{name}_rs")

    compile_cmd(["./target/release/phasec", "build", "--opt-level", "3", f"{base_rel}.ph", "-o", ph_bin], env)
    compile_cmd(["clang-19", *c_flags, f"{base_rel}.c", "-o", c_bin, *extra_c_libs], env)
    compile_cmd(["g++", *cpp_flags, f"{base_rel}.cpp", "-o", cpp_bin, *extra_c_libs], env)
    compile_cmd(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", f"{base_rel}.rs", "-o", rs_bin], env)

    targets = [
        ("Phase (-O3)", [ph_bin]),
        ("C (clang-19 -O3)", [c_bin]),
        ("C++20 (g++ -O3)", [cpp_bin]),
        ("Rust (-O3 native)", [rs_bin]),
        ("Node.js V8", ["node", f"{base_rel}.js"]),
        ("Python + NumPy", ["python3", f"{base_rel}.py"]),
    ]

    results = {}
    for label, cmd in targets:
        med_ms, chk = run_wall_5(cmd, env)
        results[label] = (med_ms, chk)

    chks = {chk for _, chk in results.values()}
    match = len(chks) == 1
    phase_ms, phase_chk = results["Phase (-O3)"]

    print(f"\n=== {title} ({RUNS}-run median, wall ms) ===")
    chk_summary = " ".join(f"{k.split()[0]}={v[1]}" for k, v in results.items())
    print(f"  Checksums: {chk_summary} MATCH={match}")
    for label, (med_ms, _) in results.items():
        extra = ""
        if throughput_mib is not None:
            extra += f" ({throughput_mib / (med_ms / 1000.0):7.1f} MiB/s)"
        if label != "Phase (-O3)":
            extra += f" | Phase vs {label.split()[0]}: {med_ms / phase_ms:.2f}x"
        print(f"  {label:18s}: {med_ms:8.2f} ms{extra}")

    return match, results


def main():
    env = setup_env()
    audit_flash_attention_ir(env)

    all_ok = True
    ok1, _ = run_benchmark_suite(
        "bench_ai_flash_attention",
        "AI/ML Multi-Head Causal Tiled FlashAttention (8x512x64, Bc=32)",
        "benchmarks/web_ai/bench_ai_flash_attention",
        env,
        extra_c_libs=["-lm"],
    )
    all_ok = all_ok and ok1

    ok2, _ = run_benchmark_suite(
        "bench_transformer_fused",
        "AI/ML Fused Transformer RMSNorm + SwiGLU + Residual (2048x1024, 16 layers)",
        "benchmarks/web_ai/bench_transformer_fused",
        env,
        extra_c_libs=["-lm"],
    )
    all_ok = all_ok and ok2

    ok3, _ = run_benchmark_suite(
        "bench_web_json_csv",
        "Web 32 MiB JSON/CSV Structural Byte-Scanner + FNV-1a Hash",
        "benchmarks/web_ai/bench_web_json_csv",
        env,
        throughput_mib=32.0,
    )
    all_ok = all_ok and ok3

    if not all_ok:
        print("\nERROR: Checksum mismatch across languages!", file=sys.stderr)
        sys.exit(1)
    print("\nALL 3 BENCHMARKS PASSED 100% 6-LANGUAGE CHECKSUM PARITY.")


if __name__ == "__main__":
    main()
