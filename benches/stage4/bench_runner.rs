use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
struct RunStats {
    inner_ms: f64,
    aux_vals: Vec<f64>,
    instructions: u64,
    cycles: u64,
    peak_mem_bytes: u64,
    rss_bytes: u64,
}

fn parse_time_l(stderr: &str) -> (u64, u64, u64, u64) {
    let mut instr = 0u64;
    let mut cycles = 0u64;
    let mut peak = 0u64;
    let mut rss = 0u64;
    for line in stderr.lines() {
        let t = line.trim();
        if t.ends_with("instructions retired") {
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
        } else if t.ends_with("maximum resident set size") {
            if let Some(first) = t.split_whitespace().next() {
                rss = first.parse().unwrap_or(0);
            }
        }
    }
    (instr, cycles, peak, rss)
}

fn median_u64(vals: &mut [u64]) -> u64 {
    vals.sort();
    vals[vals.len() / 2]
}

fn measure_binary(bin: &str, args: &[&str], runs: usize) -> RunStats {
    let w = Command::new(bin).args(args).output().expect("warmup run");
    assert!(
        w.status.success(),
        "warmup failed for {bin}: {}",
        String::from_utf8_lossy(&w.stderr)
    );

    let mut timed_samples: Vec<(f64, Vec<f64>)> = Vec::with_capacity(runs);
    let mut instr_list = Vec::with_capacity(runs);
    let mut cycles_list = Vec::with_capacity(runs);
    let mut peak_list = Vec::with_capacity(runs);
    let mut rss_list = Vec::with_capacity(runs);

    for _ in 0..runs {
        let out = Command::new("/usr/bin/time")
            .arg("-l")
            .arg(bin)
            .args(args)
            .output()
            .expect("time -l run");
        assert!(
            out.status.success(),
            "run failed for {bin}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let nums: Vec<f64> = stdout
            .lines()
            .filter_map(|l| l.trim().parse::<f64>().ok())
            .collect();
        assert!(!nums.is_empty(), "missing output numbers from {}: {}", bin, stdout);
        timed_samples.push((nums[0], nums[1..].to_vec()));
        let (ins, cyc, pk, rs) = parse_time_l(&stderr);
        instr_list.push(ins);
        cycles_list.push(cyc);
        peak_list.push(pk);
        rss_list.push(rs);
    }

    timed_samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (med_ms, med_aux) = timed_samples[timed_samples.len() / 2].clone();

    RunStats {
        inner_ms: med_ms,
        aux_vals: med_aux,
        instructions: median_u64(&mut instr_list),
        cycles: median_u64(&mut cycles_list),
        peak_mem_bytes: median_u64(&mut peak_list),
        rss_bytes: median_u64(&mut rss_list),
    }
}

fn run_cmd(prog: &str, args: &[&str]) -> String {
    let out = Command::new(prog).args(args).output().expect("spawn cmd");
    if !out.status.success() {
        panic!(
            "command `{prog} {}` failed:\nstdout:\n{}\nstderr:\n{}",
            args.join(" "),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    String::from_utf8_lossy(&out.stdout).to_string()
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
    let out_dir = std::env::temp_dir().join("phase_stage4_benches");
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
    // BENCH 4.1: MPS Compression N=24 / N=26 vs Dense Statevector + N=16 Oracle
    // =========================================================================
    let b1 = root.join("benches/stage4/bench1_mps");
    let b1_oracle = out_dir.join("b1_oracle_n16");
    let b1_p24 = out_dir.join("b1_phase_n24");
    let b1_p26 = out_dir.join("b1_phase_n26");
    let b1_rsv = out_dir.join("b1_rust_sv");
    let b1_csv = out_dir.join("b1_cpp_sv");

    run_cmd(phasec_s, &["build", b1.join("phase_mps_n16_oracle.ph").to_str().unwrap(), "--opt-level", "3", "-o", b1_oracle.to_str().unwrap()]);
    run_cmd(phasec_s, &["build", b1.join("phase_mps_n24.ph").to_str().unwrap(), "--opt-level", "3", "-o", b1_p24.to_str().unwrap()]);
    run_cmd(phasec_s, &["build", b1.join("phase_mps_n26.ph").to_str().unwrap(), "--opt-level", "3", "-o", b1_p26.to_str().unwrap()]);
    run_cmd("rustc", &["-C", "opt-level=3", "-C", "target-cpu=native", b1.join("rust_dense_sv.rs").to_str().unwrap(), "-o", b1_rsv.to_str().unwrap()]);
    run_cmd("clang++", &["-std=c++20", "-O3", "-mcpu=native", b1.join("cpp_dense_sv.cpp").to_str().unwrap(), "-o", b1_csv.to_str().unwrap()]);

    let oracle_out = run_cmd(b1_oracle.to_str().unwrap(), &[]);
    let oracle_nums: Vec<f64> = oracle_out.lines().filter_map(|l| l.trim().parse().ok()).collect();
    assert!(oracle_nums[0] < 1e-12, "N=16 MPS vs dense err too high: {}", oracle_nums[0]);
    println!("Bench 4.1 N=16 Oracle: max_amp_err={:.3e}, zz={:.12}", oracle_nums[0], oracle_nums[1]);

    let s1_p24 = measure_binary(b1_p24.to_str().unwrap(), &[], 5);
    let s1_r24 = measure_binary(b1_rsv.to_str().unwrap(), &["24"], 5);
    let s1_c24 = measure_binary(b1_csv.to_str().unwrap(), &["24"], 5);

    let s1_p26 = measure_binary(b1_p26.to_str().unwrap(), &[], 5);
    let s1_r26 = measure_binary(b1_rsv.to_str().unwrap(), &["26"], 5);
    let s1_c26 = measure_binary(b1_csv.to_str().unwrap(), &["26"], 5);

    // Parity checks: |norm2 - 1.0| < 1e-10, trunc_err < 1e-10, zz match < 1e-10
    assert!((s1_p24.aux_vals[0] - 1.0).abs() < 1e-10);
    assert!(s1_p24.aux_vals[1] < 1e-10);
    assert!((s1_p24.aux_vals[2] - s1_c24.aux_vals[2]).abs() < 1e-10);
    assert!((s1_p26.aux_vals[0] - 1.0).abs() < 1e-10);
    assert!(s1_p26.aux_vals[1] < 1e-10);
    assert!((s1_p26.aux_vals[2] - s1_c26.aux_vals[2]).abs() < 1e-10);

    println!("\n### BENCH 4.1: High-Dimensional Quantum/Spin MPS (chi=16) vs Dense Statevector (median of 5 runs)");
    println!("| Workload & Engine | Iter (ms) | Peak Footprint (MiB) | Max RSS (MiB) | State Bytes | Compression vs C++ Footprint | PMU Instrs Retired | `<Z0 Z_{{N-1}}>` | Trunc Err |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let rows1 = [
        ("N=24 Phase MPS (`chi=16`, 1T)", &s1_p24, s1_c24.peak_mem_bytes),
        ("N=24 Rust -O3 Persistent Pool Dense (15T, `2^24`)", &s1_r24, s1_c24.peak_mem_bytes),
        ("N=24 C++20 -O3 16-Chunk GCD Dense (`2^24`)", &s1_c24, s1_c24.peak_mem_bytes),
        ("N=26 Phase MPS (`chi=16`, 1T)", &s1_p26, s1_c26.peak_mem_bytes),
        ("N=26 Rust -O3 Persistent Pool Dense (15T, `2^26`)", &s1_r26, s1_c26.peak_mem_bytes),
        ("N=26 C++20 -O3 16-Chunk GCD Dense (`2^26`)", &s1_c26, s1_c26.peak_mem_bytes),
    ];
    for (name, st, ref_pk) in rows1 {
        let ratio = (ref_pk as f64) / (st.peak_mem_bytes.max(1) as f64);
        println!(
            "| {name} | {:.3} | {:.2} | {:.2} | {:.0} | {:.1}x | {} | {:.12} | {:.2e} |",
            st.inner_ms,
            st.peak_mem_bytes as f64 / (1024.0 * 1024.0),
            st.rss_bytes as f64 / (1024.0 * 1024.0),
            st.aux_vals[3],
            ratio,
            st.instructions,
            st.aux_vals[2],
            st.aux_vals[1],
        );
    }

    // =========================================================================
    // BENCH 4.2: 4096 -> 4096 MpoLinear + MpoAdRegion vs Dense Rust & C++20
    // =========================================================================
    let b2 = root.join("benches/stage4/bench2_mpo_ad");
    let b2_fd = out_dir.join("b2_fd_oracle");
    let b2_pb1 = out_dir.join("b2_phase_b1");
    let b2_pb64 = out_dir.join("b2_phase_b64");
    let b2_rd = out_dir.join("b2_rust_dense");
    let b2_cd = out_dir.join("b2_cpp_dense");

    run_cmd(phasec_s, &["build", b2.join("phase_mpo_fd_oracle.ph").to_str().unwrap(), "--opt-level", "3", "-o", b2_fd.to_str().unwrap()]);
    run_cmd(phasec_s, &["build", b2.join("phase_mpo_ad_b1.ph").to_str().unwrap(), "--opt-level", "3", "-o", b2_pb1.to_str().unwrap()]);
    run_cmd(phasec_s, &["build", b2.join("phase_mpo_ad_b64.ph").to_str().unwrap(), "--opt-level", "3", "-o", b2_pb64.to_str().unwrap()]);
    run_cmd("rustc", &["-C", "opt-level=3", "-C", "target-cpu=native", b2.join("rust_dense_linear.rs").to_str().unwrap(), "-o", b2_rd.to_str().unwrap()]);
    run_cmd("clang++", &["-std=c++20", "-O3", "-mcpu=native", "-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate", b2.join("cpp_dense_linear.cpp").to_str().unwrap(), "-o", b2_cd.to_str().unwrap()]);

    let fd_out = run_cmd(b2_fd.to_str().unwrap(), &[]);
    let fd_err: f64 = fd_out.trim().parse().unwrap();
    assert!(fd_err < 1e-4, "MPO AD FD error exceeded 1e-4: {}", fd_err);
    println!("\nBench 4.2 FD Oracle: max_fd_err={:.3e} (< 1e-4 PASS)", fd_err);

    let s2_pb1 = measure_binary(b2_pb1.to_str().unwrap(), &[], 5);
    let s2_rb1 = measure_binary(b2_rd.to_str().unwrap(), &["1"], 5);
    let s2_cb1 = measure_binary(b2_cd.to_str().unwrap(), &["1"], 5);
    let s2_ab1 = measure_binary(b2_cd.to_str().unwrap(), &["1", "--accel"], 5);

    let s2_pb64 = measure_binary(b2_pb64.to_str().unwrap(), &[], 5);
    let s2_rb64 = measure_binary(b2_rd.to_str().unwrap(), &["64"], 5);
    let s2_cb64 = measure_binary(b2_cd.to_str().unwrap(), &["64"], 5);
    let s2_ab64 = measure_binary(b2_cd.to_str().unwrap(), &["64", "--accel"], 5);

    println!("\n### BENCH 4.2: 4096 -> 4096 Linear + Reverse-Mode AD (`MpoLinear` + `MpoAdRegion` vs Dense Rust/C++20 Blocked + Accelerate Ref, median of 5 runs)");
    println!("| Batch & Engine | Fwd+Bwd Iter (ms) | Params | Peak Footprint (MiB) | Max RSS (MiB) | PMU Instrs Retired | PMU Cycles |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for (name, st) in [
        ("batch=1 Phase MPO AD (`phase_sme2_sgemm`, GCD)", &s2_pb1),
        ("batch=1 Rust -O3 Persistent Pool Blocked (15T)", &s2_rb1),
        ("batch=1 C++20 -O3 Blocked GCD+NEON Dense", &s2_cb1),
        ("batch=1 Apple Accelerate `cblas_sgemm` (vendor ref)", &s2_ab1),
        ("batch=64 Phase MPO AD (`phase_sme2_sgemm`, GCD)", &s2_pb64),
        ("batch=64 Rust -O3 Persistent Pool Blocked (15T)", &s2_rb64),
        ("batch=64 C++20 -O3 Blocked GCD+NEON Dense", &s2_cb64),
        ("batch=64 Apple Accelerate `cblas_sgemm` (vendor ref)", &s2_ab64),
    ] {
        println!(
            "| {name} | {:.3} | {:.0} | {:.2} | {:.2} | {} | {} |",
            st.inner_ms,
            st.aux_vals[0],
            st.peak_mem_bytes as f64 / (1024.0 * 1024.0),
            st.rss_bytes as f64 / (1024.0 * 1024.0),
            st.instructions,
            st.cycles,
        );
    }

    // =========================================================================
    // BENCH 4.3: N=20 6-Layer VQE (`phase_qreg_v4_fused_perm`) + d=23 1,057Q QEC
    // =========================================================================
    let b3 = root.join("benches/stage4/bench3_quantum");
    let b3_v4 = out_dir.join("b3_phase_v4");
    let b3_rt = out_dir.join("b3_phase_rt");
    let b3_cpp = out_dir.join("b3_cpp_sv");
    let b3_qec = out_dir.join("b3_phase_qec");

    run_cmd(phasec_s, &["build", b3.join("phase_v4_vqe.ph").to_str().unwrap(), "--opt-level", "3", "-o", b3_v4.to_str().unwrap()]);
    run_cmd(phasec_s, &["build", b3.join("phase_rt_vqe.ph").to_str().unwrap(), "--opt-level", "3", "-o", b3_rt.to_str().unwrap()]);
    run_cmd("clang++", &["-std=c++20", "-O3", "-mcpu=native", b3.join("cpp_vqe_sv.cpp").to_str().unwrap(), "-o", b3_cpp.to_str().unwrap()]);
    run_cmd(phasec_s, &["build", b3.join("phase_qec_1057.ph").to_str().unwrap(), "--opt-level", "3", "-o", b3_qec.to_str().unwrap()]);

    let s3_v4 = measure_binary(b3_v4.to_str().unwrap(), &[], 5);
    let s3_rt = measure_binary(b3_rt.to_str().unwrap(), &[], 5);
    let s3_cpp = measure_binary(b3_cpp.to_str().unwrap(), &[], 5);
    let s3_qec = measure_binary(b3_qec.to_str().unwrap(), &[], 5);

    assert!((s3_v4.aux_vals[0] - s3_cpp.aux_vals[0]).abs() < 1e-13);
    assert!((s3_v4.aux_vals[0] - s3_rt.aux_vals[0]).abs() < 1e-13);
    assert!((s3_v4.aux_vals[2] - s3_cpp.aux_vals[2]).abs() < 1e-13);
    assert!((s3_v4.aux_vals[3] - s3_cpp.aux_vals[3]).abs() < 1e-13);
    assert!((s3_v4.aux_vals[4] - s3_cpp.aux_vals[4]).abs() < 1e-13);

    println!("\n### BENCH 4.3A: N=20 6-Layer VQE (`phase_qreg_v4_fused_perm` vs Stage 2 `phase_rt.c` vs C++20 -O3 GCD, median of 5 runs)");
    println!("| Engine | Iter (ms) | Speedup vs Stage 2 | Speedup vs C++20 | `<Z0 Z19>` | Peak Footprint (MiB) | PMU Instrs Retired | PMU Cycles |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (name, st) in [
        ("Phase V4 Fused-Perm + FCMA + GCD", &s3_v4),
        ("Phase Stage 2 `phase_rt.c` (1T)", &s3_rt),
        ("C++20 -O3 16-Chunk GCD Fused-1Q", &s3_cpp),
    ] {
        println!(
            "| {name} | {:.3} | {:.2}x | {:.2}x | {:.12} | {:.2} | {} | {} |",
            st.inner_ms,
            s3_rt.inner_ms / st.inner_ms,
            s3_cpp.inner_ms / st.inner_ms,
            st.aux_vals[0],
            st.peak_mem_bytes as f64 / (1024.0 * 1024.0),
            st.instructions,
            st.cycles,
        );
    }

    println!("\n### BENCH 4.3B: d=23 (1,057 Qubits, 528 Stabilizers) Rotated Surface Code QEC Clifford Tableau (median of 5 runs)");
    println!("| Workload | Round Time (ms) | Tableau Mem (KiB) | Process Peak Footprint (MiB) | Flips Detected | PMU Instrs Retired | PMU Cycles |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    println!(
        "| Phase Clifford Tableau d=23 (`1,057Q`) | {:.3} | {:.1} | {:.2} | {:.0} | {} | {} |",
        s3_qec.inner_ms,
        s3_qec.aux_vals[0],
        s3_qec.peak_mem_bytes as f64 / (1024.0 * 1024.0),
        s3_qec.aux_vals[1],
        s3_qec.instructions,
        s3_qec.cycles,
    );
}
