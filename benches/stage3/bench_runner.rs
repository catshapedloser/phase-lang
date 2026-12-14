use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
struct RunStats {
    inner_ms: f64,
    aux_vals: Vec<f64>,
    _real_s: f64,
    instructions: u64,
    cycles: u64,
    peak_mem_bytes: u64,
}

fn parse_time_l(stderr: &str) -> (f64, u64, u64, u64) {
    let mut real_s = 0.0f64;
    let mut instr = 0u64;
    let mut cycles = 0u64;
    let mut peak = 0u64;
    for line in stderr.lines() {
        let t = line.trim();
        if t.contains(" real ") {
            if let Some(first) = t.split_whitespace().next() {
                real_s = first.parse().unwrap_or(0.0);
            }
        } else if t.ends_with("instructions retired") {
            if let Some(first) = t.split_whitespace().next() {
                instr = first.parse().unwrap_or(0);
            }
        } else if t.ends_with("cycles elapsed") {
            if let Some(first) = t.split_whitespace().next() {
                cycles = first.parse().unwrap_or(0);
            }
        } else if t.ends_with("peak memory footprint") {
            if let Some(first) = t.split_whitespace().next() {
                peak = first.parse().unwrap_or(0);
            }
        }
    }
    (real_s, instr, cycles, peak)
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    vals[vals.len() / 2]
}

fn median_u64(vals: &mut [u64]) -> u64 {
    vals.sort();
    vals[vals.len() / 2]
}

fn measure_binary(bin: &str, args: &[&str], runs: usize) -> RunStats {
    // 1 warmup process run
    let w = Command::new(bin).args(args).output().expect("warmup run");
    assert!(w.status.success(), "warmup failed for {bin}: {}", String::from_utf8_lossy(&w.stderr));

    let mut timed_samples: Vec<(f64, Vec<f64>)> = Vec::with_capacity(runs);
    let mut real_s_list = Vec::with_capacity(runs);
    let mut instr_list = Vec::with_capacity(runs);
    let mut cycles_list = Vec::with_capacity(runs);
    let mut peak_list = Vec::with_capacity(runs);

    for _ in 0..runs {
        let mut cmd = Command::new("/usr/bin/time");
        cmd.arg("-l").arg(bin).args(args);
        let out = cmd.output().expect("time -l run");
        assert!(out.status.success(), "run failed for {bin}: {}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let nums: Vec<f64> = stdout
            .lines()
            .filter_map(|l| l.trim().parse::<f64>().ok())
            .collect();
        assert!(!nums.is_empty(), "missing output numbers from {}: {}", bin, stdout);
        timed_samples.push((nums[0], nums[1..].to_vec()));
        let (rs, ins, cyc, pk) = parse_time_l(&stderr);
        real_s_list.push(rs);
        instr_list.push(ins);
        cycles_list.push(cyc);
        peak_list.push(pk);
    }

    timed_samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (med_ms, med_aux) = timed_samples[timed_samples.len() / 2].clone();

    RunStats {
        inner_ms: med_ms,
        aux_vals: med_aux,
        _real_s: median_f64(&mut real_s_list),
        instructions: median_u64(&mut instr_list),
        cycles: median_u64(&mut cycles_list),
        peak_mem_bytes: median_u64(&mut peak_list),
    }
}

fn run_cmd(prog: &str, args: &[&str]) {
    let out = Command::new(prog).args(args).output().expect("spawn cmd");
    if !out.status.success() {
        panic!(
            "command `{prog} {}` failed:\nstdout:\n{}\nstderr:\n{}",
            args.join(" "),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn resolve_repo_root() -> PathBuf {
    if let Ok(p) = std::env::var("PHASE_REPO_ROOT") {
        let pb = PathBuf::from(p);
        if pb.join("Cargo.toml").exists() {
            return pb;
        }
    }
    let starts = [
        std::env::current_dir().ok(),
        std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)),
    ];
    for start in starts.iter().flatten() {
        let mut cur = start.clone();
        loop {
            if cur.join("Cargo.toml").exists() && cur.join("benches").exists() {
                return cur;
            }
            if !cur.pop() {
                break;
            }
        }
    }
    PathBuf::from(".")
}

fn resolve_phasec(root: &Path) -> (PathBuf, bool) {
    if let Ok(p) = std::env::var("PHASEC_BIN") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return (pb, false);
        }
    }
    if let Ok(td) = std::env::var("CARGO_TARGET_DIR") {
        if !td.is_empty() {
            return (PathBuf::from(td).join("release/phasec"), true);
        }
    }
    (root.join("target/release/phasec"), true)
}

fn main() {
    let root = resolve_repo_root();
    let out_dir = std::env::temp_dir().join("phase_stage3_benches");
    fs::create_dir_all(&out_dir).unwrap();
    let (phasec, need_build) = resolve_phasec(&root);
    let phasec_s = phasec.to_str().unwrap();

    if need_build {
        println!("Building release phasec...");
        run_cmd(
            "cargo",
            &[
                "build",
                "--release",
                "--manifest-path",
                root.join("Cargo.toml").to_str().unwrap(),
                "-p",
                "phase-cli",
            ],
        );
    }

    // =========================================================================
    // BENCH 1: 1024x1024x1024 FP32 GEMM + Bias + ReLU
    // =========================================================================
    let b1 = root.join("benches/stage3/bench1_gemm");
    let b1_phase = out_dir.join("b1_phase");
    let b1_rust_10t = out_dir.join("b1_rust_10t");
    let b1_rust_1t = out_dir.join("b1_rust_1t");
    let b1_cpp_10t = out_dir.join("b1_cpp_10t");
    let b1_cpp_1t = out_dir.join("b1_cpp_1t");
    let b1_accel = out_dir.join("b1_accel");

    run_cmd(phasec_s, &["build", b1.join("phase_gemm.ph").to_str().unwrap(), "--opt-level", "3", "-o", b1_phase.to_str().unwrap()]);
    run_cmd("rustc", &["-C", "opt-level=3", "-C", "target-cpu=native", b1.join("rust_10t.rs").to_str().unwrap(), "-o", b1_rust_10t.to_str().unwrap()]);
    run_cmd("rustc", &["-C", "opt-level=3", "-C", "target-cpu=native", b1.join("rust_1t.rs").to_str().unwrap(), "-o", b1_rust_1t.to_str().unwrap()]);
    run_cmd("clang++", &["-std=c++20", "-O3", "-mcpu=native", b1.join("cpp_10t.cpp").to_str().unwrap(), "-o", b1_cpp_10t.to_str().unwrap()]);
    run_cmd("clang++", &["-std=c++20", "-O3", "-mcpu=native", b1.join("cpp_1t.cpp").to_str().unwrap(), "-o", b1_cpp_1t.to_str().unwrap()]);
    run_cmd("clang++", &["-std=c++20", "-O3", "-mcpu=native", "-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate", b1.join("cpp_accelerate.cpp").to_str().unwrap(), "-o", b1_accel.to_str().unwrap()]);

    let s1_phase = measure_binary(b1_phase.to_str().unwrap(), &[], 5);
    let s1_r10 = measure_binary(b1_rust_10t.to_str().unwrap(), &["10"], 5);
    let s1_r15 = measure_binary(b1_rust_10t.to_str().unwrap(), &["15"], 5);
    let s1_c10 = measure_binary(b1_cpp_10t.to_str().unwrap(), &["10"], 5);
    let s1_c15 = measure_binary(b1_cpp_10t.to_str().unwrap(), &["15"], 5);
    let s1_r1 = measure_binary(b1_rust_1t.to_str().unwrap(), &[], 5);
    let s1_c1 = measure_binary(b1_cpp_1t.to_str().unwrap(), &[], 5);
    let s1_acc = measure_binary(b1_accel.to_str().unwrap(), &[], 5);

    let ref_chk1 = s1_r10.aux_vals[0];
    for (name, st) in [
        ("Phase", &s1_phase),
        ("Rust15T", &s1_r15),
        ("C++10T", &s1_c10),
        ("C++15T", &s1_c15),
        ("Rust1T", &s1_r1),
        ("C++1T", &s1_c1),
        ("Accel", &s1_acc),
    ] {
        let diff = (st.aux_vals[0] - ref_chk1).abs();
        assert!(diff < 1e-1, "Bench 1 parity fail for {name}: {} vs {ref_chk1}", st.aux_vals[0]);
    }

    let flops1 = 2.0 * 1024.0 * 1024.0 * 1024.0 + 2.0 * 1024.0 * 1024.0;
    let bytes1 = (1024.0 * 1024.0 * 3.0 + 1024.0) * 4.0;
    println!("\n### BENCH 1: 1024x1024x1024 FP32 GEMM + Bias + ReLU (median of 5 runs x 25 iters)");
    println!("| Engine | Iter Median (ms) | GFLOP/s | Eff DRAM (GB/s) | PMU Instrs Retired | PMU Cycles | Peak Mem (MiB) | Checksum |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (name, st) in [
        ("Phase SME2 FMOPA + GCD", &s1_phase),
        ("Rust -O3 15T Pool", &s1_r15),
        ("C++20 -O3 15T GCD", &s1_c15),
        ("Rust -O3 10T Pool", &s1_r10),
        ("C++20 -O3 10T GCD", &s1_c10),
        ("Apple Accelerate + NEON (ref)", &s1_acc),
        ("Rust -O3 1T", &s1_r1),
        ("C++20 -O3 1T", &s1_c1),
    ] {
        let s = st.inner_ms / 1000.0;
        let gflops = flops1 / s / 1e9;
        let gbps = bytes1 / s / 1e9;
        println!(
            "| {name} | {:.3} | {:.1} | {:.2} | {} | {} | {:.1} | {:.3} |",
            st.inner_ms, gflops, gbps, st.instructions, st.cycles, st.peak_mem_bytes as f64 / (1024.0 * 1024.0), st.aux_vals[0]
        );
    }

    // =========================================================================
    // BENCH 2: CSR PageRank (V=3,000,000, E=31,000,000, 6 steady-state iters)
    // =========================================================================
    let b2 = root.join("benches/stage3/bench2_pagerank");
    let b2_phase = out_dir.join("b2_phase");
    let b2_rust_pool = out_dir.join("b2_rust_pool");
    let b2_rust_s1 = out_dir.join("b2_rust_s1");
    let b2_cpp_pool = out_dir.join("b2_cpp_pool");

    run_cmd(phasec_s, &["build", b2.join("phase_pr.ph").to_str().unwrap(), "--opt-level", "3", "-o", b2_phase.to_str().unwrap()]);
    run_cmd("rustc", &["-C", "opt-level=3", "-C", "target-cpu=native", b2.join("rust_pool.rs").to_str().unwrap(), "-o", b2_rust_pool.to_str().unwrap()]);
    run_cmd("rustc", &["-C", "opt-level=3", "-C", "target-cpu=native", b2.join("rust_stage1_spawn.rs").to_str().unwrap(), "-o", b2_rust_s1.to_str().unwrap()]);
    run_cmd("clang++", &["-std=c++20", "-O3", "-mcpu=native", b2.join("cpp_pool.cpp").to_str().unwrap(), "-o", b2_cpp_pool.to_str().unwrap()]);

    let s2_phase = measure_binary(b2_phase.to_str().unwrap(), &[], 5);
    let s2_rp = measure_binary(b2_rust_pool.to_str().unwrap(), &[], 5);
    let s2_cp = measure_binary(b2_cpp_pool.to_str().unwrap(), &[], 5);
    let s2_rs1 = measure_binary(b2_rust_s1.to_str().unwrap(), &[], 5);

    let ref_diff2 = s2_cp.aux_vals[0];
    let ref_chk2 = s2_cp.aux_vals[1];
    for (name, st) in [("Phase", &s2_phase), ("RustPool", &s2_rp), ("RustS1", &s2_rs1)] {
        let ed = (st.aux_vals[0] - ref_diff2).abs();
        let ec = (st.aux_vals[1] - ref_chk2).abs();
        assert!(ed < 1e-10 && ec < 1e-10, "Bench 2 parity fail for {}: diff_err={}, chk_err={}", name, ed, ec);
    }

    let bytes2 = (5.0 * 3_000_000.0 + 2.0 * 31_000_000.0) * 8.0;
    println!("\n### BENCH 2: CSR PageRank V=3,000,000 E=31,000,000 (median of 5 runs x 6 iters)");
    println!("| Engine | Iter Median (ms) | Eff DRAM (GB/s) | PMU Instrs Retired | PMU Cycles | Peak Mem (MiB) | L1 Diff | Checksum |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (name, st) in [
        ("Phase GCD Fused Pull", &s2_phase),
        ("Rust -O3 Persistent Pool", &s2_rp),
        ("C++20 -O3 GCD Pool", &s2_cp),
        ("Rust -O3 Stage-1 Spawn", &s2_rs1),
    ] {
        let s = st.inner_ms / 1000.0;
        let gbps = bytes2 / s / 1e9;
        println!(
            "| {name} | {:.3} | {:.2} | {} | {} | {:.1} | {:.9} | {:.9} |",
            st.inner_ms, gbps, st.instructions, st.cycles, st.peak_mem_bytes as f64 / (1024.0 * 1024.0), st.aux_vals[0], st.aux_vals[1]
        );
    }

    // =========================================================================
    // BENCH 3: 1M-Entity Game Dev Hot/Cold SoA Physics + ML Score (60 frames)
    // =========================================================================
    let b3 = root.join("benches/stage3/bench3_ecs");
    let b3_phase = out_dir.join("b3_phase");
    let b3_rust = out_dir.join("b3_rust");
    let b3_cpp = out_dir.join("b3_cpp");

    run_cmd(phasec_s, &["build", b3.join("phase_ecs.ph").to_str().unwrap(), "--opt-level", "3", "-o", b3_phase.to_str().unwrap()]);
    run_cmd("rustc", &["-C", "opt-level=3", "-C", "target-cpu=native", b3.join("rust_ecs.rs").to_str().unwrap(), "-o", b3_rust.to_str().unwrap()]);
    run_cmd("clang++", &["-std=c++20", "-O3", "-mcpu=native", b3.join("cpp_ecs.cpp").to_str().unwrap(), "-o", b3_cpp.to_str().unwrap()]);

    let s3_phase = measure_binary(b3_phase.to_str().unwrap(), &[], 5);
    let s3_rsoa = measure_binary(b3_rust.to_str().unwrap(), &["soa"], 5);
    let s3_csoa = measure_binary(b3_cpp.to_str().unwrap(), &["soa"], 5);
    let s3_raos = measure_binary(b3_rust.to_str().unwrap(), &["aos"], 5);
    let s3_caos = measure_binary(b3_cpp.to_str().unwrap(), &["aos"], 5);

    let bytes3_soa = 1_000_000.0 * 11.0 * 4.0;
    let bytes3_aos = 1_000_000.0 * 256.0;
    println!("\n### BENCH 3: 1M-Entity Hot/Cold Physics + ML Policy (median of 5 runs x 60 frames)");
    println!("| Engine | Frame (ms) | 60-Frame Total (ms) | Eff DRAM (GB/s) | PMU Instrs Retired | PMU Cycles | Checksum |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for (name, st, bpf) in [
        ("Phase Hot-SoA + GCD 128B (`phase_region_reset`)", &s3_phase, bytes3_soa),
        ("Rust -O3 MT SoA", &s3_rsoa, bytes3_soa),
        ("C++20 -O3 GCD SoA", &s3_csoa, bytes3_soa),
        ("Rust -O3 MT 128B AAA AoS", &s3_raos, bytes3_aos),
        ("C++20 -O3 GCD 128B AAA AoS", &s3_caos, bytes3_aos),
    ] {
        let s = st.inner_ms / 1000.0;
        let gbps = bpf / s / 1e9;
        println!(
            "| {name} | {:.3} | {:.3} | {:.2} | {} | {} | {:.1} |",
            st.inner_ms, st.aux_vals[0], gbps, st.instructions, st.cycles, st.aux_vals[1]
        );
    }

    // =========================================================================
    // BENCH 4: SEPARATE GPU-vs-GPU Metal 4 (1024^3 FP32 GEMM + Bias + ReLU)
    // =========================================================================
    let b4 = root.join("benches/stage3/bench4_metal");
    let b4_phase = out_dir.join("b4_phase_gpu");
    let b4_ref = out_dir.join("b4_metal_ref");

    run_cmd(phasec_s, &["build", b4.join("phase_gpu.ph").to_str().unwrap(), "--opt-level", "3", "-o", b4_phase.to_str().unwrap()]);
    run_cmd("clang++", &["-std=c++20", "-O3", "-mcpu=native", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation", b4.join("metal_ref.mm").to_str().unwrap(), "-o", b4_ref.to_str().unwrap()]);

    let s4_phase = measure_binary(b4_phase.to_str().unwrap(), &[], 5);
    let s4_ref = measure_binary(b4_ref.to_str().unwrap(), &[], 5);
    assert!((s4_phase.aux_vals[0] - s4_ref.aux_vals[0]).abs() < 1e-1);

    println!("\n### BENCH 4 (SEPARATE GPU-vs-GPU): Apple M5 Pro Metal GPU 1024x1024x1024 FP32 GEMM + Bias + ReLU");
    println!("| Engine | Iter Median (ms) | GFLOP/s | Eff UMA (GB/s) | PMU Host Instrs | Peak Mem (MiB) | Checksum |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for (name, st) in [
        ("Phase `#gpu` Metal (`phase_metal_sgemm_bias_relu`)", &s4_phase),
        ("Standalone Reference Metal 32x32 simdgroup_matrix", &s4_ref),
    ] {
        let s = st.inner_ms / 1000.0;
        let gflops = flops1 / s / 1e9;
        let gbps = bytes1 / s / 1e9;
        println!(
            "| {name} | {:.3} | {:.1} | {:.2} | {} | {:.1} | {:.3} |",
            st.inner_ms, gflops, gbps, st.instructions, st.peak_mem_bytes as f64 / (1024.0 * 1024.0), st.aux_vals[0]
        );
    }
}
