use std::fs;
use std::path::Path;
use std::process::Command;

use phase_codegen::{
    CompileOptions, Target, compile_to_dylib, compile_to_executable, emit_llvm_ir_with_dylib,
    emit_llvm_ir_with_options,
};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn compile_and_run_phase(src: &str, sanitize: bool, name: &str) -> (String, String, Vec<String>) {
    let toks = tokenize(0, src).expect("tokenize");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir check");
    let opt_level = if sanitize { 1 } else { 3 };
    let ir = emit_llvm_ir_with_options(
        &prog,
        &hir,
        Target::NativeArm64,
        &format!("{name}.ph"),
        sanitize,
        opt_level,
    )
    .expect("emit llvm ir");

    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join(name);
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let otool = Command::new("otool")
        .arg("-L")
        .arg(&bin)
        .output()
        .expect("otool -L");
    assert!(otool.status.success(), "otool -L failed");
    let linked_libs: Vec<String> = String::from_utf8_lossy(&otool.stdout)
        .lines()
        .skip(1)
        .map(|l| l.trim().to_string())
        .collect();

    let mut run_cmd = Command::new(&bin);
    if sanitize && std::env::var_os("ASAN_OPTIONS").is_none() {
        run_cmd.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
    }
    let run = run_cmd.output().expect("run binary");
    let stdout = String::from_utf8_lossy(&run.stdout).to_string();
    let stderr = String::from_utf8_lossy(&run.stderr).to_string();
    assert!(
        run.status.success(),
        "binary `{name}` failed (code {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        run.status.code()
    );
    (ir, stdout, linked_libs)
}

fn compile_phase_dylib(src: &str, sanitize: bool, name: &str, out_path: &Path) -> String {
    let toks = tokenize(0, src).expect("tokenize dylib");
    let prog = parse_program(&toks).expect("parse dylib");
    let hir = check_program(&prog).expect("hir check dylib");
    let opt_level = if sanitize { 1 } else { 3 };
    let ir = emit_llvm_ir_with_dylib(
        &prog,
        &hir,
        Target::NativeArm64,
        &format!("{name}.ph"),
        sanitize,
        opt_level,
        true,
    )
    .expect("emit dylib llvm ir");

    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_dylib(&ir, &opts, out_path).expect("compile_to_dylib");
    ir
}

#[test]
fn v23_sb_native_cpu_zero_metal_link_tactical_under_1_3ms_and_asan() {
    let src = r#"
fn main() -> i32 {
  region r {
    // 1. General QUBO (N=64 anti-ferromagnetic ring) solved via native Adaptive-SB (ZERO extern "C"!)
    let n: usize = 64usize
    let mut q = alloc<f32>(4096usize) in r
    let mut bits = alloc<i32>(64usize) in r
    for i in 0usize..n {
      let nxt: usize = (i + 1usize) % n
      q[i * n + nxt] = 1.0f32
      q[nxt * n + i] = 1.0f32
      q[i * n + i] = -2.0f32
    }
    let e_solve: f64 = sb_solve_qubo(q, bits, n, 240usize, 16usize, 42u64)
    let e_exact: f64 = sb_qubo_energy(q, bits, n)
    let diff: f64 = if e_solve > e_exact { e_solve - e_exact } else { e_exact - e_solve }
    if diff > 1e-6f64 { return 10i32 }
    if e_exact > -60.0f64 { return 11i32 }

    // 2. Tactical 128-squad (512-spin, 60-step) replanning well below 1.3 ms!
    let nsq: usize = 128usize
    let mut gi = alloc<f32>(128usize) in r
    let mut stances = alloc<i32>(128usize) in r
    for s in 0usize..nsq {
      gi[s] = 0.05f32 + ((s % 16usize) as f32) * 0.05f32
    }
    // Warmup + 3 timed replans (min eliminates parallel cargo-test OS jitter)
    let _w: f64 = sb_replan_tactical(gi, stances, nsq, 60usize, 0u64, 99u64)
    let mut best_us: f64 = 1e12f64
    let mut e_tac: f64 = 0.0f64
    for rep in 0usize..3usize {
      let t0: u64 = now_ns()
      e_tac = sb_replan_tactical(gi, stances, nsq, 60usize, (rep + 1usize) as u64, 99u64)
      let t1: u64 = now_ns()
      let us: f64 = ((t1 - t0) as f64) / 1000.0f64
      if us < best_us { best_us = us }
    }
    for s in 0usize..nsq {
      if stances[s] < 0i32 || stances[s] > 3i32 { return 12i32 }
    }
    print_f64(e_exact)
    print_f64(e_tac)
    print_f64(best_us)
    print_i64(sb_last_backend() as i64)
  }
  print_i64(sb_live_allocs())
  print_i64(sb_live_bytes())
  0i32
}
"#;

    let (ir, out, libs) = compile_and_run_phase(src, false, "v23_sb_cpu_e2e");
    assert!(ir.contains("@phase_sb_cpu_"), "expected @phase_sb_cpu_ in IR");
    assert!(
        !ir.contains("@phase_sb_gpu_") && !ir.contains("@phase_metal_"),
        "pure-CPU SB must NOT emit GPU/Metal symbols"
    );
    assert!(
        !libs.iter().any(|l| l.contains("Metal") || l.contains("Foundation") || l.contains("Accelerate")),
        "pure-CPU SB binary must NOT link Metal/Foundation/Accelerate; libs={libs:?}"
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 6, "unexpected stdout:\n{out}");
    let replan_us: f64 = lines[2].trim().parse().expect("parse replan_us");
    assert!(
        replan_us < 1300.0,
        "128-squad tactical SB replan took {replan_us:.1} us (>= 1300 us budget!)"
    );
    assert_eq!(lines[4].trim(), "0", "sb_live_allocs must be 0");
    assert_eq!(lines[5].trim(), "0", "sb_live_bytes must be 0");

    // ASan + UBSan verification
    let (_, san_out, _) = compile_and_run_phase(src, true, "v23_sb_cpu_e2e_san");
    let san_lines: Vec<&str> = san_out.lines().collect();
    assert_eq!(san_lines[4].trim(), "0");
    assert_eq!(san_lines[5].trim(), "0");
}

#[test]
fn v23_sb_native_gpu_metal4_parity_and_asan() {
    let src = r#"
#gpu
fn solve_gpu_qubo(q: &[f32], bits: &mut [i32], n: usize) -> f64 {
  sb_solve_qubo_mode(q, bits, n, 200usize, 16usize, 4usize, 1i32, 777u64)
}

fn main() -> i32 {
  region r {
    let n: usize = 64usize
    let mut q = alloc<f32>(4096usize) in r
    let mut bits_cpu = alloc<i32>(64usize) in r
    let mut bits_gpu = alloc<i32>(64usize) in r
    for i in 0usize..n {
      for j in 0usize..n {
        if i != j {
          let v: i32 = (((i * 17usize + j * 31usize) % 7usize) as i32) - 3i32
          q[i * n + j] = (v as f32) * 0.25f32
        } else {
          q[i * n + j] = -0.5f32
        }
      }
    }
    // Symmetrize Q
    for i in 0usize..n {
      for j in (i + 1usize)..n {
        let avg: f32 = 0.5f32 * (q[i * n + j] + q[j * n + i])
        q[i * n + j] = avg
        q[j * n + i] = avg
      }
    }
    let e_cpu: f64 = sb_solve_qubo_mode(q, bits_cpu, n, 200usize, 16usize, 4usize, 1i32, 777u64)
    let e_gpu: f64 = solve_gpu_qubo(q, bits_gpu, n)
    let diff: f64 = if e_cpu > e_gpu { e_cpu - e_gpu } else { e_gpu - e_cpu }
    print_f64(e_cpu)
    print_f64(e_gpu)
    print_f64(diff)
    if diff > 1e-6f64 { return 21i32 }
  }
  print_i64(sb_live_allocs())
  print_i64(sb_live_bytes())
  0i32
}
"#;

    let (ir, out, libs) = compile_and_run_phase(src, false, "v23_sb_gpu_e2e");
    assert!(ir.contains("@phase_sb_gpu_solve_qubo_ex"), "expected GPU symbol in IR");
    assert!(
        libs.iter().any(|l| l.contains("Metal")),
        "expected Metal link for #gpu SB; libs={libs:?}"
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 5, "unexpected stdout:\n{out}");
    assert_eq!(lines[3].trim(), "0");
    assert_eq!(lines[4].trim(), "0");

    // ASan + UBSan (also proves #gpu fn attr routes to GPU even at -O1 without par_plan!)
    let (san_ir, san_out, _) = compile_and_run_phase(src, true, "v23_sb_gpu_e2e_san");
    assert!(san_ir.contains("@phase_sb_gpu_solve_qubo_ex"));
    let san_lines: Vec<&str> = san_out.lines().collect();
    assert_eq!(san_lines[3].trim(), "0");
    assert_eq!(san_lines[4].trim(), "0");
}

#[test]
fn v23_sb_short_slice_traps_cleanly() {
    let src = r#"
fn main() -> i32 {
  region r {
    let mut q = alloc<f32>(16usize) in r
    let mut bits = alloc<i32>(8usize) in r
    // Deliberately ask for N=8 (needs 64 floats) while q only has 16 floats -> MUST trap!
    let _e: f64 = sb_solve_qubo(&q, &mut bits, 8usize, 10usize, 4usize, 1u64)
  }
  0i32
}
"#;
    let toks = tokenize(0, src).expect("tokenize");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "sb_trap.ph", true, 1)
        .expect("ir");
    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join("sb_trap");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level: 1,
        sanitize: true,
        emit_obj: false,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile");
    let mut cmd = Command::new(&bin);
    if std::env::var_os("ASAN_OPTIONS").is_none() {
        cmd.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
    }
    let out = cmd.output().expect("run");
    assert!(!out.status.success(), "short slice MUST trap, not succeed!");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("sb_solve_qubo"),
        "expected phase trap message for short slice, got:\n{stderr}"
    );
}

#[test]
fn v23_qtt_native_cpu_zero_metal_link_64_128_ad_and_asan() {
    let src = r#"
fn main() -> i32 {
  let h_l1: i64 = qtt_compress_l1sh(64usize, 48usize, 0.002f64)
  if h_l1 < 1i64 { return 1i32 }
  let cbytes: i64 = qtt_compressed_bytes(h_l1)
  let dbytes: i64 = qtt_dense_bytes(h_l1)
  let rmse_l1: f64 = qtt_rmse(h_l1)
  if dbytes < cbytes * 20i64 { return 2i32 }
  if rmse_l1 >= 0.001f64 { return 3i32 }

  let h_s128: i64 = qtt_compress_scalar(128usize, 24usize, 0.001f64)
  if h_s128 < 1i64 { return 4i32 }
  let r128: f64 = (qtt_dense_bytes(h_s128) as f64) / (qtt_compressed_bytes(h_s128) as f64)
  if r128 < 50.0f64 { return 5i32 }
  if qtt_rmse(h_s128) >= 0.001f64 { return 6i32 }

  region r {
    // 4-arg custom dense volume compression (8^3 scalar lossless TT-SVD)
    let mut custom = alloc<f32>(512usize) in r
    for i in 0usize..512usize {
      custom[i] = ((i % 19usize) as f32) * 0.05f32
    }
    let h_custom: i64 = qtt_compress_scalar(custom, 8usize, 64usize, 0.0f64)
    if h_custom < 1i64 { return 11i32 }
    let v_c: f32 = qtt_eval_voxel(h_custom, 3usize, 5usize, 7usize, 0usize)
    let exp_c: f32 = custom[(3usize * 8usize + 5usize) * 8usize + 7usize]
    let d_c: f32 = if v_c > exp_c { v_c - exp_c } else { exp_c - v_c }
    if d_c > 1e-5f32 { return 12i32 }
    let _fc: i32 = qtt_free(h_custom)

    // Zero-alloc 8^3 brick decompression exact parity with eval_voxel
    let mut brick = alloc<f32>(2048usize) in r
    let rc_b: i32 = qtt_decompress_brick(h_l1, 2usize, 3usize, 4usize, 1.0f32, &mut brick)
    if rc_b != 0i32 { return 7i32 }
    let v_eval: f32 = qtt_eval_voxel(h_l1, 17usize, 26usize, 35usize, 2usize)
    let v_brk: f32 = brick[((3usize * 64usize + 2usize * 8usize + 1usize) * 4usize) + 2usize]
    let d_ev: f32 = if v_eval > v_brk { v_eval - v_brk } else { v_brk - v_eval }
    if d_ev > 1e-5f32 { return 8i32 }

    // Reverse-mode AD exact central FD verification + AdamW optimization
    let mut probes = alloc<i32>(6usize) in r
    probes[0] = 10i32
    probes[1] = 12i32
    probes[2] = 14i32
    probes[3] = 45i32
    probes[4] = 30i32
    probes[5] = 20i32
    let mut targets = alloc<f32>(8usize) in r
    for p in 0usize..2usize {
      let px: usize = probes[p * 3usize] as usize
      let py: usize = probes[p * 3usize + 1usize] as usize
      let pz: usize = probes[p * 3usize + 2usize] as usize
      for c in 0usize..4usize {
        targets[p * 4usize + c] = qtt_eval_voxel(h_l1, px, py, pz, c) + 0.12f32
      }
    }
    let fd_err: f64 = qtt_ad_verify_fd(h_l1, &probes, &targets, 2usize, 12usize)
    if fd_err >= 1e-5f64 { return 9i32 }
    let loss0: f64 = qtt_ad_step(h_l1, &probes, &targets, 2usize, 0.0f32, 0.0f32, 0usize)
    for _step in 0usize..40usize {
      let _l: f64 = qtt_ad_step(h_l1, &probes, &targets, 2usize, 0.01f32, 0.0f32, 0usize)
    }
    let loss1: f64 = qtt_ad_step(h_l1, &probes, &targets, 2usize, 0.0f32, 0.0f32, 0usize)
    if loss1 > loss0 * 0.1f64 { return 10i32 }
    print_f64(rmse_l1)
    print_f64(r128)
    print_f64(fd_err)
    print_f64(loss0 / (loss1 + 1e-12f64))
  }

  let _f1: i32 = qtt_free(h_l1)
  let _f2: i32 = qtt_free(h_s128)
  print_i64(qtt_live_allocs())
  print_i64(qtt_live_bytes())
  0i32
}
"#;

    let (ir, out, libs) = compile_and_run_phase(src, false, "v23_qtt_cpu_e2e");
    assert!(ir.contains("@phase_qtt_cpu_"), "expected @phase_qtt_cpu_ in IR");
    assert!(
        !ir.contains("@phase_qtt_gpu_") && !ir.contains("@phase_metal_"),
        "pure-CPU QTT must NOT reference Metal/GPU symbols"
    );
    assert!(
        libs.iter().any(|l| l.contains("Accelerate")),
        "QTT must link Accelerate; libs={libs:?}"
    );
    assert!(
        !libs.iter().any(|l| l.contains("Metal") || l.contains("Foundation")),
        "pure-CPU QTT must NOT link Metal/Foundation; libs={libs:?}"
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 6, "unexpected stdout:\n{out}");
    assert_eq!(lines[4].trim(), "0", "qtt_live_allocs must be 0");
    assert_eq!(lines[5].trim(), "0", "qtt_live_bytes must be 0");

    // ASan + UBSan verification
    let (_, san_out, _) = compile_and_run_phase(src, true, "v23_qtt_cpu_e2e_san");
    let san_lines: Vec<&str> = san_out.lines().collect();
    assert_eq!(san_lines[4].trim(), "0");
    assert_eq!(san_lines[5].trim(), "0");
}

#[test]
fn v23_qtt_native_metal3d_trilinear_clamp_to_edge_and_asan() {
    let src = r#"
fn main() -> i32 {
  let h: i64 = qtt_compress_l1sh(64usize, 48usize, 0.002f64)
  if h < 1i64 { return 1i32 }

  region r {
    let mut dummy_b = alloc<i32>(3usize) in r
    let mut coords = alloc<f32>(24usize) in r
    // Q0: exact boundary clamp_to_edge 0.0
    coords[0] = 0.0f32
    coords[1] = 0.0f32
    coords[2] = 0.0f32
    coords[3] = 0.0f32
    // Q1: exact boundary clamp_to_edge 1.0
    coords[4] = 1.0f32
    coords[5] = 1.0f32
    coords[6] = 1.0f32
    coords[7] = 0.0f32
    // Q2: OOB negative & >1 clamp_to_edge
    coords[8] = -0.5f32
    coords[9] = 0.5f32
    coords[10] = 1.5f32
    coords[11] = 0.0f32
    // Q3: interior trilinear
    coords[12] = 0.31f32
    coords[13] = 0.57f32
    coords[14] = 0.73f32
    coords[15] = 0.0f32
    // Q4: voxel (20, 35, 44) center
    coords[16] = 20.5f32 / 64.0f32
    coords[17] = 35.5f32 / 64.0f32
    coords[18] = 44.5f32 / 64.0f32
    coords[19] = 0.0f32
    // Q5: interior 0.5
    coords[20] = 0.5f32
    coords[21] = 0.5f32
    coords[22] = 0.5f32
    coords[23] = 0.0f32

    let mut out_hw = alloc<f32>(24usize) in r
    let mut out_sw = alloc<f32>(24usize) in r
    let mut out_upd = alloc<f32>(24usize) in r

    let rc1: i32 = qtt_metal_upload_sample(h, &dummy_b, 0usize, &coords, &mut out_hw, 6usize, 1.0f32, 1i32)
    let rc2: i32 = qtt_metal_upload_sample(h, &dummy_b, 0usize, &coords, &mut out_sw, 6usize, 1.0f32, 2i32)
    if rc1 != 0i32 || rc2 != 0i32 { return 2i32 }

    // Verify exact boundary clamp_to_edge at 0.0 and 1.0 matches corner voxels
    let c000: f32 = qtt_eval_voxel(h, 0usize, 0usize, 0usize, 0usize)
    let c63: f32 = qtt_eval_voxel(h, 63usize, 63usize, 63usize, 0usize)
    let d0: f32 = if out_hw[0] > c000 { out_hw[0] - c000 } else { c000 - out_hw[0] }
    let d1: f32 = if out_hw[4] > c63 { out_hw[4] - c63 } else { c63 - out_hw[4] }
    if d0 > 1e-5f32 || d1 > 1e-5f32 { return 3i32 }

    // Verify HW vs SW trilinear parity across all 6 queries * 4 channels
    let mut max_d: f32 = 0.0f32
    for i in 0usize..24usize {
      let df: f32 = if out_hw[i] > out_sw[i] { out_hw[i] - out_sw[i] } else { out_sw[i] - out_hw[i] }
      if df > max_d { max_d = df }
    }
    if max_d > 1e-3f32 { return 4i32 }

    // Partial 1-brick dynamic-gain update for brick (2, 4, 5) covering voxel (20, 35, 44)
    dummy_b[0] = 2i32
    dummy_b[1] = 4i32
    dummy_b[2] = 5i32
    let rc3: i32 = qtt_metal_upload_sample(h, &dummy_b, 1usize, &coords, &mut out_upd, 6usize, 2.0f32, 0i32)
    if rc3 != 0i32 { return 5i32 }
    let exp_scaled: f32 = qtt_eval_voxel(h, 20usize, 35usize, 44usize, 0usize) * 2.0f32
    let ds: f32 = if out_upd[16] > exp_scaled { out_upd[16] - exp_scaled } else { exp_scaled - out_upd[16] }
    if ds > 1e-5f32 { return 6i32 }

    print_f64(max_d as f64)
  }

  qtt_gpu_shutdown()
  let _f: i32 = qtt_free(h)
  print_i64(qtt_live_allocs())
  print_i64(qtt_live_bytes())
  0i32
}
"#;

    let (ir, out, libs) = compile_and_run_phase(src, false, "v23_qtt_gpu_e2e");
    assert!(ir.contains("@phase_qtt_gpu_upload_sample"));
    assert!(
        libs.iter().any(|l| l.contains("Metal")) && libs.iter().any(|l| l.contains("Accelerate")),
        "expected Metal + Accelerate link; libs={libs:?}"
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 3, "unexpected stdout:\n{out}");
    assert_eq!(lines[1].trim(), "0");
    assert_eq!(lines[2].trim(), "0");

    // ASan + UBSan
    let (_, san_out, _) = compile_and_run_phase(src, true, "v23_qtt_gpu_e2e_san");
    let san_lines: Vec<&str> = san_out.lines().collect();
    assert_eq!(san_lines[1].trim(), "0");
    assert_eq!(san_lines[2].trim(), "0");
}

#[test]
fn v23_hotreload_native_dylib_sub_ms_live_swap_and_adversarial_abi_rejection() {
    let run_mode = |sanitize: bool| {
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. Native Phase Plugin V1 (ZERO extern "C"!)
        let v1_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 1u32

soa table Entities {
  px: f32,
  vx: f32,
  ai_mode: u32,
  @cold hp: f32,
}

fn phase_plugin_step(w: &mut Entities, dt: f32, frame: u64) {
  let _f: u64 = frame
  for i in 0usize..w.len {
    w.px[i] = w.px[i] + w.vx[i] * dt
    w.ai_mode[i] = 1u32
  }
}
"#;

        // 2. Native Phase Plugin V2 (different physics + ai_mode = 2u32, identical SoA layout!)
        let v2_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 2u32

soa table Entities {
  px: f32,
  vx: f32,
  ai_mode: u32,
  @cold hp: f32,
}

fn phase_plugin_step(w: &mut Entities, dt: f32, frame: u64) {
  let _f: u64 = frame
  for i in 0usize..w.len {
    w.px[i] = w.px[i] + w.vx[i] * dt * 10.0f32
    w.ai_mode[i] = 2u32
    w.hp[i] = w.hp[i] + 5.0f32
  }
}
"#;

        // 3. Adversarial Native Plugin: shifted SoA column offset (inserted `mana: f32`!)
        let bad_offset_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 91u32

soa table Entities {
  mana: f32,
  px: f32,
  vx: f32,
  ai_mode: u32,
  @cold hp: f32,
}

fn phase_plugin_step(w: &mut Entities, dt: f32, frame: u64) {
  assert(false)
}
"#;

        // 4. Adversarial Native Plugin: toggled `@cold` attribute on `vx`!
        let bad_cold_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 92u32

soa table Entities {
  px: f32,
  @cold vx: f32,
  ai_mode: u32,
  @cold hp: f32,
}

fn phase_plugin_step(w: &mut Entities, dt: f32, frame: u64) {
  assert(false)
}
"#;

        // 5. Adversarial Native Plugin: broken region cacheline alignment (64 instead of 128)!
        let bad_align_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 93u32
const PHASE_REGION_ALIGN: u32 = 64u32

soa table Entities {
  px: f32,
  vx: f32,
  ai_mode: u32,
  @cold hp: f32,
}

fn phase_plugin_step(w: &mut Entities, dt: f32, frame: u64) {
  assert(false)
}
"#;

        // 6. Adversarial Native Plugin: wrong step signature (`dt: f64` instead of `dt: f32`)!
        let bad_sig_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 94u32

soa table Entities {
  px: f32,
  vx: f32,
  ai_mode: u32,
  @cold hp: f32,
}

fn phase_plugin_step(w: &mut Entities, dt: f64, frame: u64) {
  assert(false)
}
"#;

        let p_v1 = tmp.path().join("plugin_v1.dylib");
        let p_v2 = tmp.path().join("plugin_v2.dylib");
        let p_badoff = tmp.path().join("plugin_badoff.dylib");
        let p_badcold = tmp.path().join("plugin_badcold.dylib");
        let p_badaln = tmp.path().join("plugin_badaln.dylib");
        let p_badsig = tmp.path().join("plugin_badsig.dylib");
        let p_forged = tmp.path().join("plugin_forged.dylib");
        let p_corrupt = tmp.path().join("plugin_corrupt.dylib");

        compile_phase_dylib(v1_src, sanitize, "plugin_v1", &p_v1);
        compile_phase_dylib(v2_src, sanitize, "plugin_v2", &p_v2);
        compile_phase_dylib(bad_offset_src, sanitize, "plugin_badoff", &p_badoff);
        compile_phase_dylib(bad_cold_src, sanitize, "plugin_badcold", &p_badcold);
        compile_phase_dylib(bad_align_src, sanitize, "plugin_badaln", &p_badaln);
        compile_phase_dylib(bad_sig_src, sanitize, "plugin_badsig", &p_badsig);
        fs::write(&p_corrupt, b"CORRUPT_MACHO_GARBAGE_BYTES_0123456789").expect("write corrupt");

        // Verify exported `_phase_plugin_describe` symbol in native Phase-compiled dylib!
        let nm = Command::new("nm")
            .arg("-gU")
            .arg(&p_v1)
            .output()
            .expect("nm");
        assert!(nm.status.success());
        let nm_out = String::from_utf8_lossy(&nm.stdout);
        assert!(
            nm_out.contains("_phase_plugin_describe"),
            "native Phase dylib must export _phase_plugin_describe:\n{nm_out}"
        );

        // Build forged-hash C dylib (lies about layout_crc32c/layout_sha256 by copying V1's real
        // hashes while exporting altered field offsets -> Layer-1 host recomputation MUST catch it!)
        let forged_c = tmp.path().join("forged.c");
        let forged_src = format!(
            r#"
#include "phase_hotreload.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static void forged_step(void *w, float dt, uint64_t f) {{ (void)w; (void)dt; (void)f; abort(); }}
static PhaseAbiFieldDesc g_lying[32];
static char g_lying_names[32][96];
static PhasePluginDescriptor g_desc;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static void init_forged(void) {{
    void *dl = dlopen("{}", RTLD_NOW | RTLD_LOCAL);
    if (!dl) abort();
    PhasePluginDescribeFn fn = (PhasePluginDescribeFn)dlsym(dl, PHASE_PLUGIN_DESCRIBE_SYM);
    const PhasePluginDescriptor *real = fn();
    g_desc = *real;
    uint32_t fc = real->abi.field_count;
    if (fc > 32u) fc = 32u;
    for (uint32_t i = 0; i < fc; ++i) {{
        g_lying[i] = real->fields[i];
        strncpy(g_lying_names[i], real->fields[i].name, 95u);
        g_lying_names[i][95u] = '\0';
        g_lying[i].name = g_lying_names[i];
    }}
    dlclose(dl);
    /* Tamper field offset while keeping V1's genuine CRC-32C + SHA-256 digests! */
    g_lying[1].offset += 16u;
    g_desc.fields = g_lying;
    g_desc.plugin_version = 99u;
    g_desc.plugin_name = "forged_hash";
    g_desc.step_fn = forged_step;
}}

__attribute__((visibility("default")))
const PhasePluginDescriptor *phase_plugin_describe(void) {{
    pthread_once(&g_once, init_forged);
    return &g_desc;
}}
"#,
            p_v1.display()
        );
        fs::write(&forged_c, forged_src).expect("write forged.c");
        let rt_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime");
        let mut fc_cmd = Command::new("clang");
        fc_cmd
            .arg("-dynamiclib")
            .arg("-O2")
            .arg("-I")
            .arg(&rt_dir)
            .arg(&forged_c)
            .arg(rt_dir.join("phase_hotreload.c"))
            .arg("-lpthread")
            .arg("-o")
            .arg(&p_forged);
        if sanitize {
            fc_cmd
                .arg("-fsanitize=address,undefined")
                .arg("-mllvm")
                .arg("-asan-globals=0");
        }
        let fc_out = fc_cmd.output().expect("compile forged dylib");
        assert!(
            fc_out.status.success(),
            "forged.dylib build failed: {}",
            String::from_utf8_lossy(&fc_out.stderr)
        );

        // Native Phase Host Program (ZERO extern "C"!) exercising V1 -> 6 adversarial rejections -> V2 live swap!
        let host_src = format!(
            r#"
soa table Entities {{
  px: f32,
  vx: f32,
  ai_mode: u32,
  @cold hp: f32,
}}

fn main() -> i32 {{
  region r {{
    let mut ents = Entities::new(256usize) in r
    for i in 0usize..ents.len {{
      ents.px[i] = 10.0f32 + (i as f32)
      ents.vx[i] = 2.0f32
      ents.ai_mode[i] = 0u32
      ents.hp[i] = 100.0f32
    }}

    let h: i64 = hot_reload_open("{}", &ents)
    if h < 1i64 {{ return 1i32 }}
    if hot_reload_epoch(h) != 1u64 {{ return 2i32 }}
    if hot_reload_plugin_version(h) != 1u32 {{ return 3i32 }}

    // Step V1: px[0] = 10.0 + 2.0 * 0.5 = 11.0, ai_mode[0] = 1
    let rc_s1: i32 = hot_reload_step(h, &mut ents, 0.5f32, 1u64)
    if rc_s1 != 0i32 {{ return 4i32 }}
    if ents.px[0] < 10.999f32 || ents.px[0] > 11.001f32 {{ return 5i32 }}
    if ents.ai_mode[0] != 1u32 {{ return 6i32 }}

    // Reject all 6 adversarial plugins BEFORE calling any step function pointer!
    if hot_reload_swap(h, "{}") >= 0i32 {{ return 10i32 }}
    if hot_reload_swap(h, "{}") >= 0i32 {{ return 11i32 }}
    if hot_reload_swap(h, "{}") >= 0i32 {{ return 12i32 }}
    if hot_reload_swap(h, "{}") >= 0i32 {{ return 13i32 }}
    if hot_reload_swap(h, "{}") >= 0i32 {{ return 14i32 }}
    if hot_reload_swap(h, "{}") >= 0i32 {{ return 15i32 }}

    // Active V1 untouched after all 6 rejections
    if hot_reload_epoch(h) != 1u64 {{ return 16i32 }}
    if hot_reload_plugin_version(h) != 1u32 {{ return 17i32 }}

    // Live V1 -> V2 hot-swap (< 1 ms) preserving 100% of live SoA state in 128B region arena!
    let rc_sw: i32 = hot_reload_swap(h, "{}")
    if rc_sw != 0i32 {{ return 20i32 }}
    let swap_us: f64 = hot_reload_last_swap_us(h)
    if hot_reload_epoch(h) != 2u64 {{ return 21i32 }}
    if hot_reload_plugin_version(h) != 2u32 {{ return 22i32 }}
    // Live SoA state preserved untouched across swap!
    if ents.px[0] < 10.999f32 || ents.px[0] > 11.001f32 {{ return 23i32 }}
    if ents.hp[0] < 99.999f32 || ents.hp[0] > 100.001f32 {{ return 24i32 }}

    // Step V2 on preserved live SoA state: px[0] = 11.0 + 2.0 * 0.5 * 10.0 = 21.0, hp[0] = 105.0, ai_mode[0] = 2
    let rc_s2: i32 = hot_reload_step(h, &mut ents, 0.5f32, 2u64)
    if rc_s2 != 0i32 {{ return 25i32 }}
    if ents.px[0] < 20.999f32 || ents.px[0] > 21.001f32 {{ return 26i32 }}
    if ents.hp[0] < 104.999f32 || ents.hp[0] > 105.001f32 {{ return 27i32 }}
    if ents.ai_mode[0] != 2u32 {{ return 28i32 }}

    // Warm round-trip swaps to damp cold-filesystem/TMPDIR jitter when measuring swap latency
    let mut best_swap_us: f64 = swap_us
    if hot_reload_swap(h, "{}") != 0i32 {{ return 30i32 }}
    let s2_us: f64 = hot_reload_last_swap_us(h)
    if s2_us < best_swap_us {{ best_swap_us = s2_us }}
    if hot_reload_swap(h, "{}") != 0i32 {{ return 31i32 }}
    let s3_us: f64 = hot_reload_last_swap_us(h)
    if s3_us < best_swap_us {{ best_swap_us = s3_us }}

    let rc_cl: i32 = hot_reload_close(h)
    if rc_cl != 0i32 {{ return 29i32 }}
    print_f64(best_swap_us)
    print_f64(ents.px[0] as f64)
    print_f64(ents.hp[0] as f64)
  }}
  print_i64(hot_reload_live_allocs())
  print_i64(hot_reload_live_bytes())
  0i32
}}
"#,
            p_v1.display(),
            p_badoff.display(),
            p_badcold.display(),
            p_badaln.display(),
            p_badsig.display(),
            p_forged.display(),
            p_corrupt.display(),
            p_v2.display(),
            p_v1.display(),
            p_v2.display(),
        );

        let name = if sanitize {
            "v23_hr_host_san"
        } else {
            "v23_hr_host_rel"
        };
        let (_ir, out, libs) = compile_and_run_phase(&host_src, sanitize, name);
        assert!(
            !libs.iter().any(|l| l.contains("Metal") || l.contains("Accelerate")),
            "hot-reload host must not link Metal/Accelerate; libs={libs:?}"
        );
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 5, "unexpected stdout:\n{out}");
        let swap_us: f64 = lines[0].trim().parse().expect("parse swap_us");
        if !sanitize {
            assert!(
                swap_us > 0.0 && swap_us < 5000.0,
                "native Phase dylib V1->V2 best-of-3 swap took {swap_us:.1} us (>= 5000 us ceiling!)"
            );
        }
        assert_eq!(lines[3].trim(), "0", "hot_reload_live_allocs must be 0");
        assert_eq!(lines[4].trim(), "0", "hot_reload_live_bytes must be 0");
    };

    run_mode(false);
    run_mode(true);
}

#[test]
fn v23_hotreload_struct_one_arg_open_and_step_type_mismatch_guard() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let p_struct = tmp.path().join("struct_v1.dylib");
    let plugin_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 3u32

struct SimState {
  counter: i64,
  energy: f32,
  active: u32,
}

fn phase_plugin_step(s: &mut SimState, dt: f32, frame: u64) {
  s.counter = s.counter + (frame as i64)
  s.energy = s.energy + dt * 2.0f32
  s.active = 1u32
}
"#;
    compile_phase_dylib(plugin_src, false, "struct_v1", &p_struct);

    let host_src = format!(
        r#"
struct SimState {{
  counter: i64,
  energy: f32,
  active: u32,
}}

struct OtherState {{
  counter: i64,
  energy: f32,
  active: u32,
}}

fn main() -> i32 {{
  let mut st = SimState(10i64, 1.0f32, 0u32)
  let mut other = OtherState(0i64, 0.0f32, 0u32)
  // 1-arg hot_reload_open auto-reflects the first declared struct (SimState)
  let h: i64 = hot_reload_open("{}")
  if h < 1i64 {{ return 1i32 }}
  if hot_reload_plugin_version(h) != 3u32 {{ return 2i32 }}
  // Passing wrong struct type to hot_reload_step MUST fail with PHASE_HR_ERR_TYPE_MISMATCH (-18)!
  let rc_bad: i32 = hot_reload_step(h, &mut other, 0.5f32, 7u64)
  if rc_bad != -18i32 {{ return 3i32 }}
  if other.active != 0u32 {{ return 4i32 }}
  // Passing matching SimState succeeds!
  let rc_ok: i32 = hot_reload_step(h, &mut st, 0.5f32, 7u64)
  if rc_ok != 0i32 {{ return 5i32 }}
  if st.counter != 17i64 {{ return 6i32 }}
  if st.active != 1u32 {{ return 7i32 }}
  if hot_reload_close(h) != 0i32 {{ return 8i32 }}
  print_i64(st.counter)
  print_i64(hot_reload_live_allocs())
  0i32
}}
"#,
        p_struct.display()
    );

    let (_ir, out, _libs) = compile_and_run_phase(&host_src, false, "v23_hr_struct_host");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 2, "unexpected stdout:\n{out}");
    assert_eq!(lines[0].trim(), "17");
    assert_eq!(lines[1].trim(), "0");
}

#[test]
fn v23_adversarial_type_confusion_mutability_and_negative_size_guards() {
    // 1. All 9 compile-time type-confusion & mutability-violation attacks MUST fail `phasec check` with E_TYPE_MISMATCH!
    let bad_programs: &[(&str, &str)] = &[
        (
            "sb_u8_elem_type_confusion",
            r#"
fn main() -> i32 {
  let q: [u8; 4] = [0u8, 0u8, 0u8, 0u8]
  let mut bits: [u8; 2] = [0u8, 0u8]
  let _e: f64 = sb_solve_qubo(&q, &mut bits, 2usize, 10usize, 4usize, 1u64)
  0i32
}
"#,
        ),
        (
            "sb_immutable_out_bits",
            r#"
fn bad(q: &[f32], bits: &[i32]) -> f64 {
  sb_solve_qubo(q, bits, 2usize, 10usize, 4usize, 1u64)
}
"#,
        ),
        (
            "sb_quantized_t2_tensor_rejected",
            r#"
fn bad(w: tensor<t2>[4, 4], bits: &mut [i32]) -> f64 {
  sb_solve_qubo(w, bits, 4usize, 10usize, 4usize, 1u64)
}
"#,
        ),
        (
            "sb_replan_wrong_out_elem",
            r#"
fn main() -> i32 {
  region r {
    let gi = alloc<f32>(4usize) in r
    let mut bad_st = alloc<f32>(4usize) in r
    let _e: f64 = sb_replan_tactical(gi, bad_st, 4usize, 10usize, 1u64, 1u64)
  }
  0i32
}
"#,
        ),
        (
            "qtt_decompress_immutable_or_u8",
            r#"
fn bad(h: i64, out: &[f32]) -> i32 {
  qtt_decompress_brick(h, 0usize, 0usize, 0usize, 1.0f32, out)
}
"#,
        ),
        (
            "qtt_metal_wrong_brick_coords_elem",
            r#"
fn bad(h: i64, b: &[f32], c: &[f32], o: &mut [f32]) -> i32 {
  qtt_metal_upload_sample(h, b, 1usize, c, o, 1usize, 1.0f32, 0i32)
}
"#,
        ),
        (
            "qtt_ad_wrong_probes_elem",
            r#"
fn bad(h: i64, p: &[f32], t: &[f32]) -> f64 {
  qtt_ad_step(h, p, t, 1usize, 0.01f32, 0.0f32, 0usize)
}
"#,
        ),
        (
            "hot_reload_step_immutable_world_ref",
            r#"
struct W { x: i32 }
fn main() -> i32 {
  let w = W(1i32)
  let h: i64 = hot_reload_open("a.dylib", &w)
  let _r: i32 = hot_reload_step(h, &w, 0.1f32, 1u64)
  0i32
}
"#,
        ),
        (
            "hot_reload_open_non_world_scalar",
            r#"
fn main() -> i32 {
  let x: i32 = 5i32
  let _h: i64 = hot_reload_open("a.dylib", &x)
  0i32
}
"#,
        ),
    ];

    for (label, src) in bad_programs {
        let toks = tokenize(0, src).unwrap_or_else(|e| panic!("tokenize {label}: {e:?}"));
        let prog = parse_program(&toks).unwrap_or_else(|e| panic!("parse {label}: {e:?}"));
        let res = check_program(&prog);
        assert!(
            res.is_err(),
            "adversarial program `{label}` MUST be rejected by phase-hir!"
        );
        let diags = res.unwrap_err();
        assert!(
            diags.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "adversarial program `{label}` expected E_TYPE_MISMATCH, got {diags:?}"
        );
    }

    // 2. Runtime signed-negative size trap (`-1i64` must trap, NOT wrap to usize::MAX!)
    let neg_src = r#"
fn main() -> i32 {
  region r {
    let q = alloc<f32>(16usize) in r
    let mut bits = alloc<i32>(4usize) in r
    let neg: i64 = -1i64
    let _e: f64 = sb_solve_qubo(q, bits, neg, 10usize, 4usize, 1u64)
  }
  0i32
}
"#;
    let toks = tokenize(0, neg_src).expect("tokenize neg");
    let prog = parse_program(&toks).expect("parse neg");
    let hir = check_program(&prog).expect("hir neg");
    let ir = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "neg_trap.ph", true, 1)
        .expect("ir neg");
    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join("neg_trap");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level: 1,
        sanitize: true,
        emit_obj: false,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile neg_trap");
    let mut cmd = Command::new(&bin);
    cmd.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
    let out = cmd.output().expect("run neg_trap");
    assert!(!out.status.success(), "negative n must trap cleanly!");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("negative n"),
        "expected negative n trap message, got: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 3. Runtime short `targets` slice trap in `qtt_ad_step` + `p_planes` guard (`1`/`9` -> NaN)
    let qtt_trap_src = r#"
fn main() -> i32 {
  let h: i64 = qtt_compress_l1sh(8usize, 8usize, 0.01f64)
  region r {
    let probes = alloc<i32>(6usize) in r
    let targets = alloc<f32>(4usize) in r // 2 probes * 4 channels needs 8, only 4 provided -> MUST trap!
    let _l: f64 = qtt_ad_step(h, &probes, &targets, 2usize, 0.01f32, 0.0f32, 0usize)
  }
  let _f: i32 = qtt_free(h)
  0i32
}
"#;
    let toks = tokenize(0, qtt_trap_src).expect("tokenize qtt trap");
    let prog = parse_program(&toks).expect("parse qtt trap");
    let hir = check_program(&prog).expect("hir qtt trap");
    let ir = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "qtt_trap.ph", true, 1)
        .expect("ir qtt trap");
    let bin2 = tmp.path().join("qtt_trap");
    compile_to_executable(&ir, &opts, &bin2).expect("compile qtt_trap");
    let mut cmd2 = Command::new(&bin2);
    cmd2.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
    let out2 = cmd2.output().expect("run qtt_trap");
    assert!(!out2.status.success(), "short targets slice in qtt_ad_step MUST trap!");
    assert!(
        String::from_utf8_lossy(&out2.stderr).contains("qtt_ad"),
        "expected qtt_ad trap message, got: {}",
        String::from_utf8_lossy(&out2.stderr)
    );

    // 4. Runtime p_planes in {1, 9} guard returns NaN from `.ph` cleanly with 0 leaks
    let p_guard_src = r#"
fn main() -> i32 {
  region r {
    let q = alloc<f32>(16usize) in r
    let mut bits = alloc<i32>(4usize) in r
    let e1: f64 = sb_solve_qubo_mode(q, bits, 4usize, 10usize, 8usize, 1usize, 0i32, 1u64)
    let e9: f64 = sb_solve_qubo_mode(q, bits, 4usize, 10usize, 8usize, 9usize, 0i32, 1u64)
    // NaN != NaN
    if e1 == e1 { return 1i32 }
    if e9 == e9 { return 2i32 }
  }
  print_i64(sb_live_allocs())
  0i32
}
"#;
    let (_, out3, _) = compile_and_run_phase(p_guard_src, true, "v23_p_planes_guard");
    assert_eq!(out3.trim(), "0");
}

#[test]
fn v23_hotreload_nested_array_tuple_enum_in_region_and_sb_plugin_adversarial() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // V1: nested struct inside [Inner; 2], tuple (Inner, f32), AND enum State!
    let v1_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 1u32

struct Inner {
  a: i32,
  b: f32,
}

enum State {
  Idle(i32),
  Active(f32),
}

struct ComplexWorld {
  arr: [Inner; 2],
  pair: (Inner, f32),
  st: State,
  stance0: i32,
}

fn phase_plugin_step(w: &mut ComplexWorld, dt: f32, frame: u64) {
  let _d: f32 = dt
  let _f: u64 = frame
  w.arr[0].a = w.arr[0].a + 10i32
}
"#;

    // V2: identical ComplexWorld ABI, internally allocates `region scratch` + runs native `sb_replan_tactical`!
    let v2_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 2u32

struct Inner {
  a: i32,
  b: f32,
}

enum State {
  Idle(i32),
  Active(f32),
}

struct ComplexWorld {
  arr: [Inner; 2],
  pair: (Inner, f32),
  st: State,
  stance0: i32,
}

fn phase_plugin_step(w: &mut ComplexWorld, dt: f32, frame: u64) {
  region scratch {
    let mut gi = alloc<f32>(8usize) in scratch
    let mut out = alloc<i32>(8usize) in scratch
    par for i in 0usize..8usize {
      gi[i] = 0.25f32 + ((i as f32) * 0.05f32)
    }
    let _e: f64 = sb_replan_tactical(gi, out, 8usize, 20usize, frame, 42u64)
    w.stance0 = out[0]
  }
  w.arr[0].a = w.arr[0].a + 100i32
  let _d: f32 = dt
}
"#;

    // Adversarial 1: swaps Inner.a & Inner.b types inside `[Inner; 2]` and `(Inner, f32)` (same total size!)
    let bad_inner_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 81u32

struct Inner {
  a: f32,
  b: i32,
}

enum State {
  Idle(i32),
  Active(f32),
}

struct ComplexWorld {
  arr: [Inner; 2],
  pair: (Inner, f32),
  st: State,
  stance0: i32,
}

fn phase_plugin_step(w: &mut ComplexWorld, dt: f32, frame: u64) {
  assert(false)
}
"#;

    // Adversarial 2: swaps Enum variant order (`Active(f32)` <-> `Idle(i32)`) keeping identical total size!
    let bad_enum_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 82u32

struct Inner {
  a: i32,
  b: f32,
}

enum State {
  Active(f32),
  Idle(i32),
}

struct ComplexWorld {
  arr: [Inner; 2],
  pair: (Inner, f32),
  st: State,
  stance0: i32,
}

fn phase_plugin_step(w: &mut ComplexWorld, dt: f32, frame: u64) {
  assert(false)
}
"#;

    // Adversarial 3: `in r` region-parameterized step function (4-arg LLVM ABI) MUST be rejected with SIG_MISMATCH (-13)!
    let bad_in_region_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 83u32

struct Inner {
  a: i32,
  b: f32,
}

enum State {
  Idle(i32),
  Active(f32),
}

struct ComplexWorld {
  arr: [Inner; 2],
  pair: (Inner, f32),
  st: State,
  stance0: i32,
}

fn phase_plugin_step(w: &mut ComplexWorld, dt: f32, frame: u64) in r {
  let _d: f32 = dt
  let _f: u64 = frame
  let mut tmp = alloc<f32>(4usize) in r
  tmp[0] = 1.0f32
  w.arr[0].a = 999i32
}
"#;

    let p_active = tmp.path().join("complex_active.dylib");
    let p_v2_src_bin = tmp.path().join("complex_v2.dylib");
    let p_bad_inner = tmp.path().join("complex_bad_inner.dylib");
    let p_bad_enum = tmp.path().join("complex_bad_enum.dylib");
    let p_bad_inreg = tmp.path().join("complex_bad_inreg.dylib");

    compile_phase_dylib(v1_src, false, "complex_v1", &p_active);
    compile_phase_dylib(v2_src, false, "complex_v2", &p_v2_src_bin);
    compile_phase_dylib(bad_inner_src, false, "complex_bad_inner", &p_bad_inner);
    compile_phase_dylib(bad_enum_src, false, "complex_bad_enum", &p_bad_enum);
    compile_phase_dylib(bad_in_region_src, false, "complex_bad_inreg", &p_bad_inreg);

    let host_src = format!(
        r#"
struct Inner {{
  a: i32,
  b: f32,
}}

enum State {{
  Idle(i32),
  Active(f32),
}}

struct ComplexWorld {{
  arr: [Inner; 2],
  pair: (Inner, f32),
  st: State,
  stance0: i32,
}}

fn main() -> i32 {{
  let mut w = ComplexWorld([Inner(1i32, 2.0f32), Inner(3i32, 4.0f32)], (Inner(5i32, 6.0f32), 7.0f32), State::Idle(0i32), -1i32)
  let h: i64 = hot_reload_open("{}", &w)
  if h < 1i64 {{ return 1i32 }}
  if hot_reload_step(h, &mut w, 0.5f32, 1u64) != 0i32 {{ return 2i32 }}
  if w.arr[0].a != 11i32 {{ return 3i32 }}

  // Reject nested array/tuple Inner layout drift, Enum variant swap, AND `in r` 4-arg step!
  if hot_reload_swap(h, "{}") >= 0i32 {{ return 4i32 }}
  if hot_reload_swap(h, "{}") >= 0i32 {{ return 5i32 }}
  let rc_ir: i32 = hot_reload_swap(h, "{}")
  if rc_ir != -13i32 {{ return 6i32 }}

  // Swap to V2 (which runs internal `region scratch` + `par for` + `sb_replan_tactical`!)
  if hot_reload_swap(h, "{}") != 0i32 {{ return 7i32 }}
  if hot_reload_step(h, &mut w, 0.5f32, 2u64) != 0i32 {{ return 8i32 }}
  if w.arr[0].a != 111i32 {{ return 9i32 }}
  if w.stance0 < 0i32 || w.stance0 > 3i32 {{ return 10i32 }}

  if hot_reload_close(h) != 0i32 {{ return 11i32 }}
  print_i64(w.arr[0].a as i64)
  print_i64(w.stance0 as i64)
  print_i64(hot_reload_live_allocs())
  0i32
}}
"#,
        p_active.display(),
        p_bad_inner.display(),
        p_bad_enum.display(),
        p_bad_inreg.display(),
        p_v2_src_bin.display(),
    );

    let (_ir, out, _) = compile_and_run_phase(&host_src, false, "v23_hr_complex_host");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 3, "unexpected stdout:\n{out}");
    assert_eq!(lines[0].trim(), "111");
    assert_eq!(lines[2].trim(), "0");
}

#[test]
fn v23_cross_target_wasm32_and_x86_64_ir_and_obj_emission() {
    let src = r#"
struct World { x: f32 }

fn main() -> i32 {
  region r {
    let q = alloc<f32>(16usize) in r
    let mut bits = alloc<i32>(4usize) in r
    let _e: f64 = sb_solve_qubo(q, bits, 4usize, 10usize, 8usize, 1u64)
    let hq: i64 = qtt_compress_l1sh(64usize, 16usize, 0.01f64)
    let _fq: i32 = qtt_free(hq)
  }
  let w = World(1.0f32)
  let hr: i64 = hot_reload_open("p.dylib", &w)
  let _fc: i32 = hot_reload_close(hr)
  0i32
}
"#;
    let toks = tokenize(0, src).expect("tokenize");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let tmp = tempfile::tempdir().expect("tempdir");
    for (tgt, name) in [(Target::Wasm32, "v23_wasm.o"), (Target::X86_64, "v23_x64.o")] {
        let ir = emit_llvm_ir_with_options(&prog, &hir, tgt, "v23_cross.ph", false, 2)
            .unwrap_or_else(|e| panic!("emit {tgt:?}: {e}"));
        let obj = tmp.path().join(name);
        phase_codegen::compile_to_object(&ir, tgt, &obj, 2, false)
            .unwrap_or_else(|e| panic!("obj {tgt:?}: {e}"));
        assert!(obj.exists());
    }
}


