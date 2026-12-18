#!/usr/bin/env python3
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))

env = os.environ.copy()
env["RUSTUP_HOME"] = os.path.expanduser("~/.rustup")
env["CARGO_HOME"] = os.path.expanduser("~/.cargo")
env["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:" + env["PATH"]

RUNS = 5
SGEMM_ITERS = 15
FLOPS_512 = 2.0 * 512.0 * 512.0 * 512.0  # 268.435456 MFLOPs


def compile_cmd(cmd):
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_gemm_5(cmd):
    times = []
    chks = set()
    for _ in range(RUNS):
        res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        parts = res.stdout.strip().split()
        times.append(float(parts[0]))
        chks.add(parts[1])
    assert len(chks) == 1, f"Non-deterministic checksums: {chks}"
    return statistics.median(times), next(iter(chks))


def run_wall_5(cmd):
    times = []
    chks = set()
    for _ in range(RUNS):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        chks.add(res.stdout.strip())
        times.append((t1 - t0) * 1000.0)
    assert len(chks) == 1, f"Non-deterministic checksums: {chks}"
    return statistics.median(times), next(iter(chks))


def main():
    os.makedirs("/tmp/phase_web_ai_bench", exist_ok=True)
    c_flags = ["-std=c11", "-O3", "-march=native", "-Wno-invalid-feature-combination"]

    # 1. Build SGEMM/DGEMM benchmarks
    phase_gemm_bin = "/tmp/phase_web_ai_bench/bench_sgemm_phase"
    before_gemm_bin = "/tmp/phase_web_ai_bench/bench_sgemm_before"
    naive_c_bin = "/tmp/phase_web_ai_bench/bench_sgemm_naive_c"
    naive_rs_bin = "/tmp/phase_web_ai_bench/bench_sgemm_naive_rs"

    compile_cmd([
        "clang", *c_flags, "-I", "runtime",
        "benchmarks/web_ai/bench_sgemm_phase.c",
        "runtime/phase_sme2.c",
        "runtime/phase_rt.c",
        "-o", phase_gemm_bin, "-lm", "-lpthread",
    ])
    compile_cmd([
        "clang", *c_flags,
        "benchmarks/web_ai/bench_sgemm_before_baseline.c",
        "-o", before_gemm_bin, "-lm",
    ])
    compile_cmd([
        "clang", *c_flags,
        "benchmarks/web_ai/bench_sgemm_naive.c",
        "-o", naive_c_bin, "-lm",
    ])
    compile_cmd([
        "rustc", "-C", "opt-level=3", "-C", "target-cpu=native",
        "benchmarks/web_ai/bench_sgemm_naive.rs",
        "-o", naive_rs_bin,
    ])

    # Run 5-run medians for SGEMM 512x512
    t_before_s, chk_before_s = run_gemm_5([before_gemm_bin, "--iters", str(SGEMM_ITERS)])
    t_phase_s1, chk_phase_s1 = run_gemm_5([phase_gemm_bin, "--single-thread", "--iters", str(SGEMM_ITERS)])
    t_phase_s, chk_phase_s = run_gemm_5([phase_gemm_bin, "--iters", str(SGEMM_ITERS)])
    t_c_s, chk_c_s = run_gemm_5([naive_c_bin, "--iters", str(SGEMM_ITERS)])
    t_rs_s, chk_rs_s = run_gemm_5([naive_rs_bin, "--iters", str(SGEMM_ITERS)])

    sgemm_match = (chk_before_s == chk_phase_s1 == chk_phase_s == chk_c_s == chk_rs_s)

    # Run 5-run medians for DGEMM 512x512
    t_before_d, chk_before_d = run_gemm_5([before_gemm_bin, "--dgemm", "--iters", str(SGEMM_ITERS)])
    t_phase_d1, chk_phase_d1 = run_gemm_5([phase_gemm_bin, "--dgemm-1t", "--iters", str(SGEMM_ITERS)])
    t_phase_d, chk_phase_d = run_gemm_5([phase_gemm_bin, "--dgemm", "--iters", str(SGEMM_ITERS)])
    dgemm_match = (chk_before_d == chk_phase_d1 == chk_phase_d)

    def gflops(ms):
        return (FLOPS_512 / (ms * 1e-3)) / 1e9

    print("=== 512x512 SGEMM (5-run median, 15 iters/run) ===")
    print(f"  Checksums: before={chk_before_s} phase_1t={chk_phase_s1} phase={chk_phase_s} c={chk_c_s} rust={chk_rs_s} MATCH={sgemm_match}")
    print(f"  Phase BEFORE (naive i-p-j)   : {t_before_s:7.3f} ms ({gflops(t_before_s):6.2f} GFLOP/s)")
    print(f"  Phase AFTER  (1-thread)      : {t_phase_s1:7.3f} ms ({gflops(t_phase_s1):6.2f} GFLOP/s) | vs BEFORE: {t_before_s / t_phase_s1:.2f}x")
    print(f"  Phase AFTER  (phase_sme2)    : {t_phase_s:7.3f} ms ({gflops(t_phase_s):6.2f} GFLOP/s) | vs BEFORE: {t_before_s / t_phase_s:.2f}x | vs C: {t_c_s / t_phase_s:.2f}x | vs Rust: {t_rs_s / t_phase_s:.2f}x")
    print(f"  Naive C      (-O3 -march)    : {t_c_s:7.3f} ms ({gflops(t_c_s):6.2f} GFLOP/s)")
    print(f"  Naive Rust   (-O3 native)    : {t_rs_s:7.3f} ms ({gflops(t_rs_s):6.2f} GFLOP/s)")

    print("\n=== 512x512 DGEMM (5-run median, 15 iters/run) ===")
    print(f"  Checksums: before={chk_before_d} phase_1t={chk_phase_d1} phase={chk_phase_d} MATCH={dgemm_match}")
    print(f"  Phase BEFORE (naive i-p-j)   : {t_before_d:7.3f} ms ({gflops(t_before_d):6.2f} GFLOP/s)")
    print(f"  Phase AFTER  (1-thread)      : {t_phase_d1:7.3f} ms ({gflops(t_phase_d1):6.2f} GFLOP/s) | vs BEFORE: {t_before_d / t_phase_d1:.2f}x")
    print(f"  Phase AFTER  (phase_sme2)    : {t_phase_d:7.3f} ms ({gflops(t_phase_d):6.2f} GFLOP/s) | vs BEFORE: {t_before_d / t_phase_d:.2f}x")

    # 2. Build & run Web JSON/CSV structural byte-scanner (32 MiB)
    web_ph_bin = "/tmp/phase_web_ai_bench/bench_web_json_csv_ph"
    web_c_bin = "/tmp/phase_web_ai_bench/bench_web_json_csv_c"
    web_rs_bin = "/tmp/phase_web_ai_bench/bench_web_json_csv_rs"

    compile_cmd([
        "./target/release/phasec", "build", "--opt-level", "3",
        "benchmarks/web_ai/bench_web_json_csv.ph", "-o", web_ph_bin,
    ])
    compile_cmd([
        "clang", *c_flags,
        "benchmarks/web_ai/bench_web_json_csv.c", "-o", web_c_bin,
    ])
    compile_cmd([
        "rustc", "-C", "opt-level=3", "-C", "target-cpu=native",
        "benchmarks/web_ai/bench_web_json_csv.rs", "-o", web_rs_bin,
    ])

    t_w_ph, chk_w_ph = run_wall_5([web_ph_bin])
    t_w_c, chk_w_c = run_wall_5([web_c_bin])
    t_w_rs, chk_w_rs = run_wall_5([web_rs_bin])
    web_match = (chk_w_ph == chk_w_c == chk_w_rs)

    mb_total = 32.0
    print("\n=== Web 32 MiB JSON/CSV Structural Byte-Scanner (5-run median, wall ms) ===")
    print(f"  Checksums: Phase={chk_w_ph} C={chk_w_c} Rust={chk_w_rs} MATCH={web_match}")
    print(f"  Phase (-O3) : {t_w_ph:7.2f} ms ({mb_total / (t_w_ph / 1000.0):7.1f} MiB/s)")
    print(f"  C     (-O3) : {t_w_c:7.2f} ms ({mb_total / (t_w_c / 1000.0):7.1f} MiB/s) | Phase vs C: {t_w_c / t_w_ph:.2f}x")
    print(f"  Rust  (-O3) : {t_w_rs:7.2f} ms ({mb_total / (t_w_rs / 1000.0):7.1f} MiB/s) | Phase vs Rust: {t_w_rs / t_w_ph:.2f}x")

    # 3. Build & run Fused Transformer RMSNorm + SwiGLU + Residual (seq_len=2048, d_model=1024, 16 layers)
    tf_ph_bin = "/tmp/phase_web_ai_bench/bench_transformer_fused_ph"
    tf_c_bin = "/tmp/phase_web_ai_bench/bench_transformer_fused_c"
    tf_rs_bin = "/tmp/phase_web_ai_bench/bench_transformer_fused_rs"

    compile_cmd([
        "./target/release/phasec", "build", "--opt-level", "3",
        "benchmarks/web_ai/bench_transformer_fused.ph", "-o", tf_ph_bin,
    ])
    compile_cmd([
        "clang", *c_flags,
        "benchmarks/web_ai/bench_transformer_fused.c", "-o", tf_c_bin, "-lm",
    ])
    compile_cmd([
        "rustc", "-C", "opt-level=3", "-C", "target-cpu=native",
        "benchmarks/web_ai/bench_transformer_fused.rs", "-o", tf_rs_bin,
    ])

    t_tf_ph, chk_tf_ph = run_wall_5([tf_ph_bin])
    t_tf_c, chk_tf_c = run_wall_5([tf_c_bin])
    t_tf_rs, chk_tf_rs = run_wall_5([tf_rs_bin])
    tf_match = (chk_tf_ph == chk_tf_c == chk_tf_rs)

    print("\n=== AI/ML Fused Transformer RMSNorm + SwiGLU + Residual (5-run median, wall ms) ===")
    print(f"  Checksums: Phase={chk_tf_ph} C={chk_tf_c} Rust={chk_tf_rs} MATCH={tf_match}")
    print(f"  Phase (-O3) : {t_tf_ph:7.2f} ms")
    print(f"  C     (-O3) : {t_tf_c:7.2f} ms | Phase vs C: {t_tf_c / t_tf_ph:.2f}x")
    print(f"  Rust  (-O3) : {t_tf_rs:7.2f} ms | Phase vs Rust: {t_tf_rs / t_tf_ph:.2f}x")

    if not (sgemm_match and dgemm_match and web_match and tf_match):
        print("ERROR: Checksum mismatch!", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
