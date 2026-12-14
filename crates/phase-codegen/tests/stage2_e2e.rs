use std::path::PathBuf;
use std::process::Command;

use phase_codegen::{
    compile_to_executable, compile_to_object, emit_llvm_ir, verify_nvptx64_ir, CompileOptions,
    Target,
};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn compile_and_run_source(
    src: &str,
    sanitize: bool,
    opt_level: u8,
    extra_c: Vec<PathBuf>,
    check_leaks: bool,
) -> (i32, String, String) {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir(&prog, &hir, Target::NativeArm64, "stage2_test.ph").expect("emit_llvm_ir");

    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join("test_bin");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        extra_c_sources: extra_c,
        runtime_c_path: Some(repo_root().join("runtime/phase_rt.c")),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let output = Command::new(&bin).output().expect("run test_bin");
    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    if check_leaks
        && code == 0
        && std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1")
    {
        let leaks_out = Command::new("leaks")
            .arg("--atExit")
            .arg("--")
            .arg(&bin)
            .output()
            .expect("run leaks");
        assert!(
            leaks_out.status.success(),
            "leaks --atExit failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&leaks_out.stdout),
            String::from_utf8_lossy(&leaks_out.stderr)
        );
        let leaks_stdout = String::from_utf8_lossy(&leaks_out.stdout);
        assert!(
            leaks_stdout.contains("0 leaks for 0 total leaked bytes"),
            "expected 0 leaks, got:\n{leaks_stdout}"
        );
    }

    (code, stdout, stderr)
}

#[test]
fn test_stage2_compute_matmul_dot_sanitized_and_leak_free() {
    let src = include_str!("../../../examples/stage2/01_compute_matmul_dot.ph");
    let (code_san, out_san, err_san) = compile_and_run_source(src, true, 1, vec![], false);
    assert_eq!(code_san, 0, "sanitized run failed: {err_san}");
    assert_eq!(out_san.lines().collect::<Vec<_>>(), vec!["612", "41"]);

    let (code_rel, out_rel, err_rel) = compile_and_run_source(src, false, 3, vec![], true);
    assert_eq!(code_rel, 0, "release run failed: {err_rel}");
    assert_eq!(out_rel.lines().collect::<Vec<_>>(), vec!["612", "41"]);
}

#[test]
fn test_stage2_c_ffi_sanitized_and_leak_free() {
    let src = include_str!("../../../examples/stage2/02_c_ffi.ph");
    let helper = repo_root().join("examples/stage2/02_c_ffi_helper.c");

    let (code_san, out_san, err_san) =
        compile_and_run_source(src, true, 1, vec![helper.clone()], false);
    assert_eq!(code_san, 0, "C FFI sanitized run failed: {err_san}");
    assert_eq!(out_san.lines().collect::<Vec<_>>(), vec!["42", "30"]);

    let (code_rel, out_rel, err_rel) = compile_and_run_source(src, false, 3, vec![helper], true);
    assert_eq!(code_rel, 0, "C FFI release run failed: {err_rel}");
    assert_eq!(out_rel.lines().collect::<Vec<_>>(), vec!["42", "30"]);
}

#[test]
fn test_stage2_regions_early_exit_and_qreg_sanitized_and_leak_free() {
    let src = include_str!("../../../examples/stage2/03_regions_early_exit_qreg.ph");

    let (code_san, out_san, err_san) = compile_and_run_source(src, true, 1, vec![], false);
    assert_eq!(code_san, 0, "regions/qreg sanitized run failed: {err_san}");
    let lines: Vec<&str> = out_san.lines().collect();
    assert_eq!(lines[0], "9");
    assert_eq!(lines[1], "13");
    let est: f64 = lines[2].parse().expect("float");
    assert!((est - 1.0f64.cos()).abs() < 0.08, "est={est}");

    let (code_rel, out_rel, err_rel) = compile_and_run_source(src, false, 3, vec![], true);
    assert_eq!(code_rel, 0, "regions/qreg release run failed: {err_rel}");
    assert_eq!(out_rel.lines().take(2).collect::<Vec<_>>(), vec!["9", "13"]);
}

#[test]
fn test_stage2_gamedev_ecs_frame_ml_sanitized_and_leak_free() {
    let src = include_str!("../../../examples/stage2/04_gamedev_ecs_frame_ml.ph");

    let (code_san, out_san, err_san) = compile_and_run_source(src, true, 1, vec![], false);
    assert_eq!(code_san, 0, "gamedev_ecs_frame_ml sanitized run failed: {err_san}");
    assert_eq!(out_san.trim(), "5057.30764770508");

    let (code_rel, out_rel, err_rel) = compile_and_run_source(src, false, 3, vec![], true);
    assert_eq!(code_rel, 0, "gamedev_ecs_frame_ml release run failed: {err_rel}");
    assert_eq!(out_rel.trim(), "5057.30764770508");
}

#[test]
fn test_stage2_wrapping_arithmetic_structs_enums_closures_and_io() {
    let src = r#"
enum ModeTag {
  Zero,
  Pair(i64, i64),
}

copy struct Vec2 {
  x: i64
  y: i64
}

pub fn main() {
  // Wrapping two's complement signed overflow must NOT trigger UBSan!
  let max_i: i64 = 9223372036854775807
  let wrapped = max_i + 1
  assert wrapped < 0

  let v = Vec2(10, 20)
  let mut w = v
  w.x += 5
  assert w.x + w.y == 35

  let tag = ModeTag::Pair(7, 8)
  let decoded = match tag {
    ModeTag::Zero => 0,
    ModeTag::Pair(a, b) => a * b,
  }
  assert decoded == 56

  // Inclusive range, while, par reduce min/max, closure, print_str, now_ns, prng_f64
  let mut sum: i64 = 0
  for k in 1..=5 {
    sum += k
  }
  assert sum == 15

  let mn = par reduce(min, 100) for i in 0..5 {
    (i - 2) * 3
  }
  assert mn == -6

  let mx = par reduce(max, -100) for i in 0..5 {
    i * 4
  }
  assert mx == 16

  let base: i64 = 100
  let add_base = |delta| base + delta
  assert add_base(23) == 123

  let t0 = now_ns()
  let r = prng_f64(12345u64, 7u64)
  assert r >= 0.0 && r < 1.0
  assert t0 > 0u64

  print_str("stage2_ok")
  print_i64(decoded)
}
"#;
    let (code, stdout, stderr) = compile_and_run_source(src, true, 1, vec![], false);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stdout.lines().collect::<Vec<_>>(), vec!["stage2_ok", "56"]);

    let (code_rel, stdout_rel, stderr_rel) = compile_and_run_source(src, false, 3, vec![], true);
    assert_eq!(code_rel, 0, "stderr: {stderr_rel}");
    assert_eq!(stdout_rel.lines().collect::<Vec<_>>(), vec!["stage2_ok", "56"]);
}

#[test]
fn test_stage2_runtime_traps_zero_ub() {
    // 1. `requires` contract violation traps cleanly
    let req_src = r#"
fn need_eq(a: &[i64], b: &[i64]) -> i64
  requires a.len == b.len
{
  a[0] + b[0]
}
pub fn main() {
  let a = [1, 2]
  let b = [3]
  let _r = need_eq(&a, &b)
}
"#;
    let (code, _, stderr) = compile_and_run_source(req_src, true, 1, vec![], false);
    assert_ne!(code, 0);
    assert!(stderr.contains("requires contract failed"), "stderr={stderr}");

    // 2. Bounds check traps before inbounds GEP (so ASan/UBSan sees clean trap, not OOB UB!)
    let oob_src = r#"
pub fn main() {
  let a = [10, 20, 30]
  let i: usize = 5
  let _x = a[i]
}
"#;
    let (code, _, stderr) = compile_and_run_source(oob_src, true, 1, vec![], false);
    assert_ne!(code, 0);
    assert!(stderr.contains("index out of bounds"), "stderr={stderr}");

    // 3. Dynamic cnot(&mut q[i], &mut q[j]) with i == j traps cleanly
    let q_src = r#"
fn bad_cnot(mut q: qreg<4>, i: usize, j: usize) -> [bool; 4] {
  cnot(&mut q[i], &mut q[j])
  measure_all(q)
}
pub fn main() {
  let _b = bad_cnot(qreg<4>(), 1usize, 1usize)
}
"#;
    let (code, _, stderr) = compile_and_run_source(q_src, true, 1, vec![], false);
    assert_ne!(code, 0);
    assert!(stderr.contains("distinct"), "stderr={stderr}");

    // 4. Division by zero traps cleanly (zero LLVM sdiv UB)
    let div_src = r#"
pub fn main() {
  let a: i64 = 10
  let b: i64 = 0
  let _c = a / b
}
"#;
    let (code, _, stderr) = compile_and_run_source(div_src, true, 1, vec![], false);
    assert_ne!(code, 0);
    assert!(stderr.contains("division/remainder by zero"), "stderr={stderr}");
}

#[test]
fn test_stage2_cross_target_objects_and_file_types() {
    let src = include_str!("../../../examples/stage2/01_compute_matmul_dot.ph");
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let tmp = tempfile::tempdir().expect("tempdir");

    // x86_64-apple-macos11 object
    let x64_ir = emit_llvm_ir(&prog, &hir, Target::X86_64, "01.ph").expect("x64 ir");
    let x64_obj = tmp.path().join("x64.o");
    compile_to_object(&x64_ir, Target::X86_64, &x64_obj, 2, false).expect("x64 obj");
    let f_x64 = Command::new("file").arg(&x64_obj).output().expect("file x64");
    let f_x64_s = String::from_utf8_lossy(&f_x64.stdout);
    assert!(f_x64_s.contains("Mach-O 64-bit object x86_64"), "got {f_x64_s}");

    // wasm32-unknown-unknown object
    let wasm_ir = emit_llvm_ir(&prog, &hir, Target::Wasm32, "01.ph").expect("wasm ir");
    let wasm_obj = tmp.path().join("wasm.o");
    compile_to_object(&wasm_ir, Target::Wasm32, &wasm_obj, 2, false).expect("wasm obj");
    let f_wasm = Command::new("file").arg(&wasm_obj).output().expect("file wasm");
    let f_wasm_s = String::from_utf8_lossy(&f_wasm.stdout);
    assert!(f_wasm_s.contains("WebAssembly (wasm)"), "got {f_wasm_s}");

    // nvptx64-nvidia-cuda IR (clean device-only IR, no host Darwin runtime calls)
    let nv_ir = emit_llvm_ir(&prog, &hir, Target::Nvptx64, "01.ph").expect("nv ir");
    verify_nvptx64_ir(&nv_ir).expect("nvptx64 verify");
    assert!(!nv_ir.contains("@phase_region_"));
    assert!(!nv_ir.contains("@phase_trap"));
    assert!(!nv_ir.contains("@calloc"));
    assert!(!nv_ir.contains("@free"));
}

#[test]
fn test_stage2_negative_hir_checks_reject_before_codegen() {
    let cases = [
        ("E_USE_AFTER_MOVE", "fn f(q: qbit) -> bool { let a = measure(q)\n measure(q) }"),
        ("E_LIN_LEAK", "fn f() { let q = qreg<2>() }"),
        ("E_QUANTUM_CLONE", "fn f(q: qbit) { let q2 = dup(q)\n measure(q)\n measure(q2) }"),
        ("E_QUANTUM_SHARED_BORROW", "fn f(q: qbit) { let _r = &q\n measure(q) }"),
        ("E_REGION_ESCAPE", "fn f(n: usize) -> &mut [f64] { region r { alloc<f64>(n) in r } }"),
        ("E_PAR_ALIAS", "fn f(a: &mut [f64], n: usize) { par for i in 0..n { a[0] = 1.0 } }"),
        ("E_LIN_BRANCH_MISMATCH", "fn f(q: qbit, b: bool) { if b { measure(q) } }"),
    ];
    for (expected_code, src) in cases {
        let toks = tokenize(0, src).expect("lex");
        let prog = parse_program(&toks).expect("parse");
        let err = check_program(&prog).expect_err("must reject");
        assert!(
            err.iter().any(|d| d.code == expected_code),
            "expected {expected_code}, got {err:?}"
        );
    }
}

#[test]
fn test_stage2_hardening_contracts_aff_params_generics_match_and_ffi_matrix() {
    // 1. Multiplicative `requires` overflow check traps cleanly (no wrapping false-pass!)
    let ovf_req_src_reg = r#"
fn mul_req(a: &[f64], m: usize, k: usize) -> f64
  requires a.len == m * k
{
  a[0]
}
pub fn main() {
  region r {
    let empty = alloc<f64>(0) in r
    let _r = mul_req(empty, 4294967296usize, 4294967296usize)
  }
}
"#;
    let (code, _, stderr) = compile_and_run_source(ovf_req_src_reg, true, 1, vec![], false);
    assert_ne!(code, 0, "overflowing m * k in requires must trap");
    assert!(
        stderr.contains("mul overflow in contract"),
        "expected overflow trap, got: {stderr}"
    );

    // 2. Tensor dim overflow trap
    let dim_ovf_src = r#"
pub fn main() {
  let _t = tensor<f64>[4294967296usize, 4294967296usize]()
}
"#;
    let (code, _, stderr) = compile_and_run_source(dim_ovf_src, true, 1, vec![], false);
    assert_ne!(code, 0, "overflowing tensor dims must trap");
    assert!(stderr.contains("overflow"), "stderr={stderr}");

    // 3. Tensor rank mismatch rejected before emitting invalid extractvalue IR
    let rank_bad = r#"
pub fn main() {
  let t = tensor<f64>[2, 2](1.0)
  let _x = t[0, 0, 0]
}
"#;
    let toks = tokenize(0, rank_bad).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    assert!(emit_llvm_ir(&prog, &hir, Target::NativeArm64, "rank_bad.ph").is_err());

    // 4. Tail-expr tensor return + by-value Aff param + tuple move + generic Complex<f64> + match PHI coercion
    let mem_gen_src = r#"
copy struct Complex<copy T> {
  re: T
  im: T
}

enum ResTag {
  None,
  Val(i32),
}

fn make_tensor_tail() -> tensor<f64>[512] {
  let t = tensor<f64>[512](3.25)
  t
}

fn consume_by_val(t: tensor<f64>[512]) -> f64 {
  t[0]
}

pub fn main() {
  let c: Complex<f64> = Complex(1.5, -2.5)
  assert c.re + c.im == -1.0

  // Match PHI coercion (unsuffixed 0 vs 42i32)
  let tag = ResTag::Val(42i32)
  let mv: i32 = match tag {
    ResTag::None => 0,
    ResTag::Val(v) => v,
  }
  assert mv == 42i32

  // 100 iterations of tail-returned tensor, tuple move, and by-value aff param drop: 0 leaks!
  let mut acc = 0.0
  for _i in 0..100 {
    let t1 = make_tensor_tail()
    let pair = (t1, 1i64)
    let (t2, _n) = pair
    acc += consume_by_val(t2)
  }
  assert acc == 325.0
  print_f64(acc)
}
"#;
    let (code_san, out_san, err_san) = compile_and_run_source(mem_gen_src, true, 1, vec![], false);
    assert_eq!(code_san, 0, "sanitized failed: {err_san}");
    assert_eq!(out_san.trim(), "325");

    let (code_rel, out_rel, err_rel) = compile_and_run_source(mem_gen_src, false, 3, vec![], true);
    assert_eq!(code_rel, 0, "release/leaks failed: {err_rel}");
    assert_eq!(out_rel.trim(), "325");
}

#[test]
fn test_stage2_c_ffi_full_abi_matrix_arm64() {
    let c_src = r#"
#include <stdint.h>
typedef struct { uint8_t a; } S1;
typedef struct { int32_t a; } Tiny4;
typedef struct { int32_t a; int32_t b; int32_t c; } Mid12;
typedef struct { double x; int64_t y; } Mixed16;
typedef struct { float a; float b; float c; } Hfa3f32;
typedef struct { int64_t x[5]; } Big40;

S1 f_s1(S1 s) { return (S1){ (uint8_t)(s.a + 3) }; }
Tiny4 f_tiny4(Tiny4 s) { return (Tiny4){ s.a * 2 }; }
Mid12 f_mid12(Mid12 s) { return (Mid12){ s.a + 1, s.b + 2, s.c + 3 }; }
Mixed16 f_mixed16(Mixed16 s) { return (Mixed16){ s.x + 1.5, s.y - 4 }; }
Hfa3f32 f_hfa3(Hfa3f32 s) { return (Hfa3f32){ s.a + 1.0f, s.b + 2.0f, s.c + 3.0f }; }
Big40 f_big40(Big40 s) {
    Big40 r = s;
    r.x[0] += 10; r.x[4] += 50;
    return r;
}
"#;
    let ph_src = r#"
#repr(C)
copy struct S1 { a: u8 }
#repr(C)
copy struct Tiny4 { a: i32 }
#repr(C)
copy struct Mid12 { a: i32, b: i32, c: i32 }
#repr(C)
copy struct Mixed16 { x: f64, y: i64 }
#repr(C)
copy struct Hfa3f32 { a: f32, b: f32, c: f32 }
#repr(C)
copy struct Big40 { a: i64, b: i64, c: i64, d: i64, e: i64 }

extern "C" {
  fn f_s1(s: S1) -> S1;
  fn f_tiny4(s: Tiny4) -> Tiny4;
  fn f_mid12(s: Mid12) -> Mid12;
  fn f_mixed16(s: Mixed16) -> Mixed16;
  fn f_hfa3(s: Hfa3f32) -> Hfa3f32;
  fn f_big40(s: Big40) -> Big40;
}

pub fn main() {
  let r1 = f_s1(S1(7u8))
  let r4 = f_tiny4(Tiny4(21i32))
  let r12 = f_mid12(Mid12(1i32, 2i32, 3i32))
  let r16 = f_mixed16(Mixed16(2.5, 14))
  let rh = f_hfa3(Hfa3f32(1.0f32, 2.0f32, 3.0f32))
  let rb = f_big40(Big40(1, 2, 3, 4, 5))

  assert r1.a == 10u8
  assert r4.a == 42i32
  assert r12.a + r12.b + r12.c == 12i32
  assert r16.x == 4.0 && r16.y == 10
  assert rh.a + rh.b + rh.c == 12.0f32
  assert rb.a == 11 && rb.e == 55
  print_i64((r1.a as i64) + (r4.a as i64) + (r12.c as i64) + r16.y + rb.a + rb.e)
}
"#;
    let tmp = tempfile::tempdir().unwrap();
    let cpath = tmp.path().join("ffi_matrix.c");
    std::fs::write(&cpath, c_src).unwrap();

    let (code_san, out_san, err_san) =
        compile_and_run_source(ph_src, true, 1, vec![cpath.clone()], false);
    assert_eq!(code_san, 0, "sanitized failed: {err_san}");
    assert_eq!(out_san.trim(), "134");

    let (code_rel, out_rel, err_rel) =
        compile_and_run_source(ph_src, false, 3, vec![cpath], true);
    assert_eq!(code_rel, 0, "release failed: {err_rel}");
    assert_eq!(out_rel.trim(), "134");
}

#[test]
fn test_stage2_round3_critic_and_generic_fn_fixes() {
    let ph_src = r#"
struct BoxPair {
  a: tensor<f64>[16],
  b: tensor<f64>[16],
}

fn id<T>(x: T) -> T {
  x
}

fn apply_t(f: fn(tensor<f64>[16]) -> f64, a: tensor<f64>[16]) -> f64 {
  f(a)
}

pub fn main() {
  // 1. Block tail with hint == None: non-consuming index & consuming drop
  let v_tail = ({ let t = tensor<f64>[16](42.0); t })[0]
  drop({ let t2 = tensor<f64>[16](1.0); t2 })

  // 2. Partial Aff struct field move (only p.a moved; p.b auto-dropped on scope exit)
  let p = BoxPair(tensor<f64>[16](3.0), tensor<f64>[16](9.0))
  let t1 = p.a
  let v_field = t1[0]
  drop(t1)

  // 3. Passing Aff tensor to closure parameter (both explicit drop and auto-drop on closure exit)
  let c1 = apply_t(|t| { let v = t[0]; drop(t); v }, tensor<f64>[16](7.0))
  let c2 = apply_t(|t| t[0], tensor<f64>[16](8.0))

  // 4. Unhinted closure param & return type inferred by HIR (f64, not i64)
  let f = |x| x + 0.5
  let v_clos = f(1.5)

  // 5. Generic fn monomorphization (scalar, ref, and owned Aff tensor)
  let g_i = id(42)
  let local_v = 10
  let g_r = *id(&local_v)
  let g_t = id(tensor<f64>[8](5.0))
  let v_gt = g_t[0]
  drop(g_t)

  print_f64(v_tail + v_field + c1 + c2 + v_clos + (g_i as f64) + (g_r as f64) + v_gt)
}
"#;
    // Expected sum: 42 + 3 + 7 + 8 + 2 + 42 + 10 + 5 = 119
    let (code_san, out_san, err_san) = compile_and_run_source(ph_src, true, 1, vec![], false);
    assert_eq!(code_san, 0, "sanitized failed: {err_san}");
    assert_eq!(out_san.trim(), "119");

    let (code_rel, out_rel, err_rel) = compile_and_run_source(ph_src, false, 3, vec![], true);
    assert_eq!(code_rel, 0, "release + leaks failed: {err_rel}");
    assert_eq!(out_rel.trim(), "119");
}

#[test]
fn test_stage2_round4_partial_move_closure_and_large_copy_closure() {
    // 1. QPair clone_via_closure must reject with E_USE_AFTER_MOVE
    let qpair_src = r#"
lin struct QPair { a: qbit, b: qbit }
fn bad(p: QPair) -> (bool, bool, bool) {
  let q1 = p.a
  let f = || (measure(p.a), measure(p.b))
  let (r1, r2) = f()
  (measure(q1), r1, r2)
}
"#;
    let err_q = check_program(&parse_program(&tokenize(0, qpair_src).unwrap()).unwrap())
        .expect_err("QPair clone_via_closure must fail");
    assert!(
        err_q.iter().any(|d| d.code == "E_USE_AFTER_MOVE"),
        "expected E_USE_AFTER_MOVE, got {err_q:?}"
    );

    // 2. BoxPair partial-move closure capture must reject with E_USE_AFTER_MOVE
    let boxpair_src = r#"
struct BoxPair { a: tensor<f64>[4], b: i64 }
fn bad(bp: BoxPair) -> i64 {
  let t = bp.a
  let f = || bp.b
  drop(t)
  f()
}
"#;
    let err_b = check_program(&parse_program(&tokenize(0, boxpair_src).unwrap()).unwrap())
        .expect_err("BoxPair partial-move closure capture must fail");
    assert!(
        err_b.iter().any(|d| d.code == "E_USE_AFTER_MOVE"),
        "expected E_USE_AFTER_MOVE, got {err_b:?}"
    );

    // 3. 9-i64 Copy closure outside region must reject with E_HIDDEN_ALLOC
    let copy_outside_src = r#"
fn bad(x1: i64, x2: i64, x3: i64, x4: i64, x5: i64, x6: i64, x7: i64, x8: i64, x9: i64) -> i64 {
  let f = || x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9
  f()
}
"#;
    let err_c = check_program(&parse_program(&tokenize(0, copy_outside_src).unwrap()).unwrap())
        .expect_err("9-i64 Copy closure outside region must fail");
    assert!(
        err_c.iter().any(|d| d.code == "E_HIDDEN_ALLOC"),
        "expected E_HIDDEN_ALLOC, got {err_c:?}"
    );

    // 4. 9-i64 Copy closure inside `region r` MUST allocate via @phase_region_alloc (NEVER @calloc),
    //    and pass --sanitize + leaks --atExit (0 leaks)!
    let copy_in_reg_src = r#"
struct BoxPair { a: tensor<f64>[16], b: tensor<f64>[16] }

fn sum9(x1: i64, x2: i64, x3: i64, x4: i64, x5: i64, x6: i64, x7: i64, x8: i64, x9: i64) -> i64 {
  region r {
    let f = || x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9
    f()
  }
}

pub fn main() {
  let total = sum9(1, 2, 3, 4, 5, 6, 7, 8, 9)
  // Uncalled Aff aggregate closure capture: full DropFlagTree dropped cleanly with 0 leaks
  let bp = BoxPair(tensor<f64>[16](2.0), tensor<f64>[16](3.0))
  let _unused = || { let _x = bp.a[0]; 1i64 }
  print_i64(total)
}
"#;
    let toks = tokenize(0, copy_in_reg_src).unwrap();
    let prog = parse_program(&toks).unwrap();
    let hir = check_program(&prog).unwrap();
    let ir = emit_llvm_ir(&prog, &hir, Target::NativeArm64, "r4_check.ph").unwrap();
    assert!(
        ir.contains("@phase_region_alloc("),
        "expected >64B Copy closure inside region to use @phase_region_alloc:\n{ir}"
    );
    // Only Aff `BoxPair` closure allocates via @calloc (drop helper frees it); Copy sum9 closure uses @phase_region_alloc.
    assert!(ir.contains("@__phase_closure_drop_"), "expected drop helper for BoxPair closure");

    // Also verify pure sum9 without Aff closures contains ZERO @calloc calls in emitted IR!
    let pure_sum9_src = r#"
fn sum9(x1: i64, x2: i64, x3: i64, x4: i64, x5: i64, x6: i64, x7: i64, x8: i64, x9: i64) -> i64 {
  region r {
    let f = || x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9
    f()
  }
}
pub fn main() {
  print_i64(sum9(1, 2, 3, 4, 5, 6, 7, 8, 9))
}
"#;
    let pure_toks = tokenize(0, pure_sum9_src).unwrap();
    let pure_prog = parse_program(&pure_toks).unwrap();
    let pure_hir = check_program(&pure_prog).unwrap();
    let pure_ir = emit_llvm_ir(&pure_prog, &pure_hir, Target::NativeArm64, "pure_sum9.ph").unwrap();
    assert!(
        pure_ir.contains("@phase_region_alloc("),
        "expected pure sum9 inside region to allocate closure env in region"
    );
    assert!(
        !pure_ir.contains("call noalias ptr @calloc(") && !pure_ir.contains("call ptr @calloc("),
        "9-i64 Copy closure inside region must NEVER call @calloc:\n{pure_ir}"
    );

    let (code_san, out_san, err_san) =
        compile_and_run_source(copy_in_reg_src, true, 1, vec![], false);
    assert_eq!(code_san, 0, "sanitized failed: {err_san}");
    assert_eq!(out_san.trim(), "45");

    let (code_rel, out_rel, err_rel) =
        compile_and_run_source(copy_in_reg_src, false, 3, vec![], true);
    assert_eq!(code_rel, 0, "release + leaks failed: {err_rel}");
    assert_eq!(out_rel.trim(), "45");
}
