use std::process::Command;

use phase_codegen::{compile_to_executable, emit_llvm_ir_with_options, CompileOptions, Target};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn repo_root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn compile_and_run(
    src: &str,
    opt_level: u8,
    sanitize: bool,
    run_leaks: bool,
) -> (i32, String, String, String) {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "stage3_forensic.ph", sanitize, opt_level)
        .expect("emit_llvm_ir_with_options");

    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join("forensic_bin");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        extra_c_sources: vec![],
        runtime_c_path: Some(repo_root().join("runtime/phase_rt.c")),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let do_leaks = run_leaks
        && !sanitize
        && std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1");
    let out = if do_leaks {
        Command::new("leaks")
            .args(["--atExit", "--"])
            .arg(&bin)
            .output()
            .expect("run leaks")
    } else {
        Command::new(&bin).output().expect("run forensic_bin")
    };
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
        ir,
    )
}

#[test]
fn regression_new_bce1_zero_trip_loops_must_not_leak_assert_bounds() {
    let src_while = r#"
fn bad_zero_while(s: &[f64], n: usize) -> f64 {
  while false {
    assert n <= s.len
  }
  let mut acc: f64 = 0.0
  for i in 0usize..n {
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let tiny: [f64; 1] = [42.0]
  return bad_zero_while(&tiny, 8usize) as i32
}
"#;
    let (cw, _, ew, _) = compile_and_run(src_while, 3, true, false);
    assert!(
        cw != 0 && ew.contains("index out of bounds"),
        "0-trip while leaked assert n <= s.len! exit={cw} stderr={ew}"
    );

    let src_for = r#"
fn bad_zero_for(s: &[f64], n: usize) -> f64 {
  for _k in 0usize..0usize {
    assert n <= s.len
  }
  let mut acc: f64 = 0.0
  for i in 0usize..n {
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let tiny: [f64; 1] = [42.0]
  return bad_zero_for(&tiny, 8usize) as i32
}
"#;
    let (cf, _, ef, _) = compile_and_run(src_for, 3, true, false);
    assert!(
        cf != 0 && ef.contains("index out of bounds"),
        "0-trip for leaked assert n <= s.len! exit={cf} stderr={ef}"
    );
}

#[test]
fn regression_new_egraph3_user_bias_relu_and_no_double_eval_fallback() {
    // 1. User-defined `fn bias_relu` and `fn relu` must NEVER be hijacked by e-graph built-ins.
    // 2. Fallback on non-f32 types (`f64` or side-effecting args) must evaluate side effects once.
    let src = r#"
fn bias_relu(x: f64, b: f64) -> f64 {
  print_i64(777)
  x + b + 100.0
}

fn side_f64(x: f64) -> f64 {
  print_i64(888)
  x
}

fn bad_fma_fallback(a: f64, b: f64, c: i64) -> i64 {
  let _r = (a * b) + 1.0
  c
}

pub fn main() {
  let r = bias_relu(1.0, 2.0)
  assert abs(r - 103.0) < 1e-10
  let s = side_f64(5.0) * 2.0 + 3.0
  assert abs(s - 13.0) < 1e-10
  let k = bad_fma_fallback(2.0, 3.0, 4)
  assert k == 4
}
"#;
    let (cs, outs, errs, _) = compile_and_run(src, 3, true, false);
    assert_eq!(cs, 0, "sanitized failed: {errs}");
    assert_eq!(outs.lines().collect::<Vec<_>>(), vec!["777", "888"]);
}

#[test]
fn regression_new_ecs1_and_ecs2_pre_update_let_and_non_invariant_dt() {
    let src_ecs1 = r#"
#gpu
pub fn step_let_old(
  px: &mut [f32], py: &mut [f32], pz: &mut [f32],
  vx: &mut [f32], vy: &mut [f32], vz: &mut [f32],
  mass: &[f32], energy: &mut [f32],
  count: usize, dt: f32, damp: f32, grav: f32
) {
  par for i in 0..count {
    let old_vx = vx[i]
    let old_vy = vy[i]
    let old_vz = vz[i]
    vx[i] = vx[i] * damp
    vy[i] = (vy[i] + grav * dt) * damp
    vz[i] = vz[i] * damp
    px[i] = px[i] + old_vx * dt
    py[i] = py[i] + old_vy * dt
    pz[i] = pz[i] + old_vz * dt
    energy[i] = 0.5f32 * mass[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i])
  }
}

#gpu
pub fn step_f64_dt(
  px: &mut [f32], py: &mut [f32], pz: &mut [f32],
  vx: &mut [f32], vy: &mut [f32], vz: &mut [f32],
  mass: &[f32], energy: &mut [f32],
  count: usize, dt: f32, damp: f32, grav: f32
) {
  par for i in 0..count {
    let local_dt = dt + ((i as f32) * 0.0f32)
    vx[i] = vx[i] * damp
    vy[i] = (vy[i] + grav * local_dt) * damp
    vz[i] = vz[i] * damp
    px[i] = px[i] + vx[i] * local_dt
    py[i] = py[i] + vy[i] * local_dt
    pz[i] = pz[i] + vz[i] * local_dt
    energy[i] = 0.5f32 * mass[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i])
  }
}

pub fn main() {
  region r {
    let px = alloc<f32>(4) in r; let py = alloc<f32>(4) in r; let pz = alloc<f32>(4) in r
    let vx = alloc<f32>(4) in r; let vy = alloc<f32>(4) in r; let vz = alloc<f32>(4) in r
    let mass = alloc<f32>(4) in r; let energy = alloc<f32>(4) in r
    for i in 0..4 {
      px[i] = 0.0f32; py[i] = 0.0f32; pz[i] = 0.0f32
      vx[i] = 10.0f32; vy[i] = 0.0f32; vz[i] = 0.0f32
      mass[i] = 2.0f32; energy[i] = 0.0f32
    }
    step_let_old(px, py, pz, vx, vy, vz, mass, energy, 4, 1.0f32, 0.5f32, -9.8f32)
    print_f64(px[0] as f64)
    // Explicit Euler via old_vx must keep px[0] == 10.0, NOT 5.0!
    assert abs((px[0] - 10.0f32) as f64) < 1e-4

    step_f64_dt(px, py, pz, vx, vy, vz, mass, energy, 4, 1.0f32, 0.5f32, -9.8f32)
    // Loop-dependent local_dt (`i` used) must stay on GCD CPU path without miscompiling!
    assert abs((px[0] - 12.5f32) as f64) < 1e-4
  }
}
"#;
    let (cs, outs, errs, ir) = compile_and_run(src_ecs1, 3, true, false);
    assert_eq!(cs, 0, "NEW-ECS-1/2 sanitized failed: stdout={outs} stderr={errs}\nhas_metal={}", ir.contains("@phase_metal_ecs_step_f32"));
    assert!(
        !ir.contains("@phase_metal_ecs_step_f32"),
        "pre-update let or loop-var dt must not dispatch to Metal semi-implicit ECS:\n{ir}"
    );
}

#[test]
fn regression_s3_5e_hoisted_region_end_expr_and_s3_5_s3_6_s3_9_no_leaks() {
    let src = r#"
pub fn make_t() -> tensor<f32>[40, 80] {
  tensor<f32>[40, 80](2.0f32)
}

pub fn main() {
  // S3-5e: hoisted region inside `for` whose end_expr allocates inside outer region
  for _k in 0usize..(region outer { let s = alloc<f32>(2) in outer; 3usize }) {
    region frame {
      let x = alloc<f32>(16) in frame
      x[0] = 1.0f32
      assert x[0] == 1.0f32
    }
  }

  // S3-5: hoisted region returning an owned heap Tensor that is discarded
  for _j in 0usize..3usize {
    region r_tmp {
      let _s = alloc<f32>(16) in r_tmp
      make_t()
    };
  }

  // S3-6 & S3-9: discarded matmul result (25.6 KB) + `&t1 @ &t2` + chained `(&a @ &b) @ &b`
  let a = tensor<f32>[80, 80](1.0f32)
  let b = tensor<f32>[80, 80](2.0f32)
  (&a) @ (&b);
  let chained = (&a @ &b) @ &b
  assert abs((chained[0, 0] - 25600.0f32) as f64) < 1.0
}
"#;
    let (cs, _, errs, _) = compile_and_run(src, 3, true, false);
    assert_eq!(cs, 0, "S3-5/5e/6/9 sanitized failed: {errs}");

    let (cl, outl, errl, _) = compile_and_run(src, 3, false, true);
    assert_eq!(cl, 0, "S3-5/5e/6/9 leaks failed: {errl}");
    if std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1") {
        assert!(
            outl.contains("0 leaks for 0 total leaked bytes"),
            "expected 0 leaks on hoisted region tensor & discarded matmul:\n{outl}"
        );
    }
}

#[test]
fn regression_s3_2_s3_2b_s3_3_s3_7_s3_10_s3_11_and_depth_bce() {
    let src = r#"
pub fn dual_bias_gemm(
  a: &[f32], b: &[f32], c: &mut [f32], b1: &[f32], b2: &[f32],
  m: usize, n: usize, k: usize
) {
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0f32
      for p in 0..k { acc += a[i * k + p] * b[p * n + j] }
      let z = acc + b1[j]
      c[i * n + j] = z + b2[j]
    }
  }
}

pub fn zero_k_bias_gemm(
  a: &[f32], b: &[f32], c: &mut [f32], bias: &[f32],
  m: i64, n: i64, k: i64
) {
  par for i in 0i64..m {
    for j in 0i64..n {
      let mut acc = 0.0f32
      for p in 0i64..k { acc += a[i * k + p] * b[p * n + j] }
      let z = acc + bias[j]
      c[i * n + j] = if z > 0.0f32 { z } else { 0.0f32 }
    }
  }
}

#gpu
pub fn metal_neg_untyped(a: &[f32]) -> f32 {
  par reduce(+, 0.0f32) for i in 0..(-1) {
    a[i]
  }
}

pub fn par_reduce_math_builtins(xs: &[f64]) -> f64 {
  par reduce(+, 0.0) for i in 0..xs.len {
    sqrt(abs(xs[i])) + prng_f64(123u64, i as u64) * 0.0
  }
}

pub fn par_reduce_init_once(xs: &[i32]) -> i32 {
  par reduce(+, { print_i64(555); 10i32 }) for i in 0..xs.len {
    xs[i]
  }
}

pub fn main() {
  region r {
    // S3-2: dual bias must NOT silently drop b2
    let a = alloc<f32>(4) in r
    let b = alloc<f32>(4) in r
    let c = alloc<f32>(4) in r
    let b1 = alloc<f32>(2) in r
    let b2 = alloc<f32>(2) in r
    for idx in 0..4 { a[idx] = 1.0f32; b[idx] = 2.0f32 }
    b1[0] = 3.0f32; b1[1] = 3.0f32
    b2[0] = 5.0f32; b2[1] = 5.0f32
    dual_bias_gemm(a, b, c, b1, b2, 2, 2, 2)
    // 2 * (1 * 2) + 3 + 5 = 12.0
    assert abs((c[0] - 12.0f32) as f64) < 1e-4

    // S3-2b: m == 0 with empty bias & k == 0 with bias+relu
    let empty_b = alloc<f32>(0) in r
    zero_k_bias_gemm(a, b, c, empty_b, 0, 2, 2)
    b1[0] = -4.0f32; b1[1] = 6.0f32
    zero_k_bias_gemm(a, b, c, b1, 2, 2, 0)
    assert abs((c[0] - 0.0f32) as f64) < 1e-4
    assert abs((c[1] - 6.0f32) as f64) < 1e-4

    // S3-3: i8 signed wide range (-100..100) must yield 200 (not wrapped i8!)
    let cnt_i8 = par reduce(+, 0i64) for _v in (-100i8)..100i8 {
      1i64
    }
    assert cnt_i8 == 200

    // S3-10: Metal reduce untyped `0..-1` returns 0.0f32 without trapping
    assert metal_neg_untyped(a) == 0.0f32

    // S3-11: math builtins in par reduce still lower to GCD runtime
    let xs = alloc<f64>(4) in r
    xs[0] = -4.0; xs[1] = 9.0; xs[2] = -16.0; xs[3] = 25.0
    let sm = par_reduce_math_builtins(xs)
    assert abs(sm - 14.0) < 1e-10

    // S3-7: falling back to sequential par reduce (i32) evaluates init once
    let xi = alloc<i32>(2) in r
    xi[0] = 1i32; xi[1] = 2i32
    let si = par_reduce_init_once(xi)
    assert si == 13i32
  }
}
"#;
    let (cs, outs, errs, ir) = compile_and_run(src, 3, true, false);
    assert_eq!(cs, 0, "S3-2/2b/3/7/10/11 failed: {errs}");
    assert_eq!(outs.lines().collect::<Vec<_>>(), vec!["555"]);
    assert!(
        ir.contains("@phase_par_reduce_f64"),
        "expected pure math builtins par reduce to lower to GCD @phase_par_reduce_f64:\n{ir}"
    );
}

#[test]
fn regression_phase_par_nested_depth_region_bce_must_still_trap() {
    let src = r#"
pub fn bad_nested_region_bce(n: usize, flag: bool) -> f64 {
  region r {
    let mut s = alloc<f64>(1) in r
    s[0] = 5.0
    if flag {
      let a = alloc<f64>(n) in r
      s = a
    }
    par reduce(+, 0.0) for i in 0..n {
      s[i]
    }
  }
}
pub fn main() -> i32 {
  bad_nested_region_bce(8usize, false) as i32
}
"#;
    let (c, _, e, _) = compile_and_run(src, 3, true, false);
    assert!(
        c != 0 && e.contains("index out of bounds"),
        "nested conditional alloc inside region must still bounds-check! exit={c} stderr={e}"
    );
}

#[test]
fn regression_s3_8b_par_reduce_qreg_tls_prng_tsan_clean() {
    let src = r#"
pub fn qreg_par_reduce() -> i64 {
  par reduce(+, 0i64) for _i in 0usize..64usize {
    let mut q = qreg<1>()
    h(&mut q[0])
    if measure_all(q)[0] { 1i64 } else { 0i64 }
  }
}
pub fn main() {
  let hits = qreg_par_reduce()
  assert hits >= 0 && hits <= 64
  print_i64(hits)
}
"#;
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "stage3_tsan.ph", false, 3)
        .expect("emit_llvm_ir_with_options");
    assert!(
        ir.contains("@phase_prng_tls_u64"),
        "qreg measure must use thread-safe @phase_prng_tls_u64:\n{ir}"
    );
    assert!(
        !ir.contains("call i64 @phase_splitmix64(ptr @__phase_rng_state)"),
        "qreg measure must NOT race on @__phase_rng_state:\n{ir}"
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let ll = tmp.path().join("tsan_qreg.ll");
    let bin = tmp.path().join("tsan_qreg");
    std::fs::write(&ll, &ir).expect("write ir");
    let root = repo_root();
    let clang_out = Command::new("clang")
        .args([
            "-O2",
            "-fsanitize=thread",
            "-x",
            "ir",
            ll.to_str().unwrap(),
            "-x",
            "c",
            root.join("runtime/phase_rt.c").to_str().unwrap(),
            "-I",
            root.join("runtime").to_str().unwrap(),
            "-lm",
            "-o",
            bin.to_str().unwrap(),
        ])
        .output()
        .expect("clang tsan");
    assert!(
        clang_out.status.success(),
        "clang -fsanitize=thread failed: {}",
        String::from_utf8_lossy(&clang_out.stderr)
    );
    let run_out = Command::new(&bin).output().expect("run tsan_qreg");
    let tsan_err = String::from_utf8_lossy(&run_out.stderr);
    assert!(
        run_out.status.success() && !tsan_err.contains("ThreadSanitizer: data race"),
        "TSan failed or reported data race on qreg par reduce! exit={:?} stderr={tsan_err}",
        run_out.status.code()
    );
}
