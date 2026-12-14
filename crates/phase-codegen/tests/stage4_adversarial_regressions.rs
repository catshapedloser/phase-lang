use std::process::Command;

use phase_codegen::{
    compile_to_executable, emit_llvm_ir_with_options, CompileOptions, Target,
};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn repo_root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn compile_and_run_stage4_adv(src: &str) -> (i32, String, String) {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "stage4_adv.ph", true, 1)
        .expect("emit_llvm_ir_with_options");

    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join("stage4_adv_bin");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level: 1,
        sanitize: true,
        emit_obj: false,
        extra_c_sources: vec![],
        runtime_c_path: Some(repo_root().join("runtime/phase_rt.c")),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let output = Command::new(&bin).output().expect("run stage4_adv_bin");
    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    (code, stdout, stderr)
}

#[test]
fn regression_ad_if_else_with_branch_intermediates_and_transcendentals() {
    let src = r#"
extern "C" {
  fn exp(x: f64) -> f64;
  fn tanh(x: f64) -> f64;
}
pub fn main() {
  let (v1, g1) = grad(|x| if x > 0.0 { let y = x * x; y * x } else { 3.0 * x }, 2.0)
  assert abs(v1 - 8.0) < 1e-12
  assert abs(g1 - 12.0) < 1e-12

  let (v2, g2) = grad(|x| if x > 0.0 { exp(x) } else { tanh(x) }, 1.0)
  assert abs(v2 - exp(1.0)) < 1e-12
  assert abs(g2 - exp(1.0)) < 1e-12
}
"#;
    let (code, _, stderr) = compile_and_run_stage4_adv(src);
    assert_eq!(
        code, 0,
        "AD if/else with branch-local intermediates failed: stderr={stderr}"
    );
}

#[test]
fn regression_ad_non_tail_stmt_and_void_if_in_helper() {
    let src = r#"
pub fn helper_seq(x: f64) -> f64 {
  if x > 0.0 { let _z = 1.0 } else { let _z = 2.0 }
  x * x
}
pub fn main() {
  let (v, g) = grad(|x| helper_seq(x), 3.0)
  assert abs(v - 9.0) < 1e-12
  assert abs(g - 6.0) < 1e-12
}
"#;
    let (code, _, stderr) = compile_and_run_stage4_adv(src);
    assert_eq!(
        code, 0,
        "AD helper with non-tail void if statement failed: stderr={stderr}"
    );
}

#[test]
fn regression_ad_for_loop_over_scalar_and_derived_scalar_no_zero_grad_or_panic() {
    let src = r#"
pub fn loop_fn(x: f64) -> f64 {
  let mut acc = 0.0
  for i in 0usize..4usize {
    acc += ((i as f64) + 1.0) * x * x
  }
  acc
}
pub fn loop_two_vars(x: f64) -> f64 {
  let z = x + 1.0
  let mut acc = 0.0
  for i in 0usize..4usize {
    acc += z * x
  }
  acc
}
pub fn main() {
  let (vf, gf) = grad(|x| loop_fn(x), 2.0)
  assert abs(vf - 40.0) < 1e-11
  assert abs(gf - 40.0) < 1e-11

  let (v2, g2) = grad(|x| loop_two_vars(x), 2.0)
  // 4 * (x + 1) * x => at x=2: v=24, g = 4*(2*2 + 1) = 20
  assert abs(v2 - 24.0) < 1e-11
  assert abs(g2 - 20.0) < 1e-11
}
"#;
    let (code, _, stderr) = compile_and_run_stage4_adv(src);
    assert_eq!(
        code, 0,
        "AD for-loop scalar gradient failed (returned 0 or panicked): stderr={stderr}"
    );
}

#[test]
fn regression_ad_self_trace_contract_must_differentiate_to_identity() {
    let src = r#"
pub fn ad_trace(a: &tensor<f64>[2, 2]) -> f64 {
  let tr = contract(a[i, i] -> [])
  let tf = tr.as_flat()
  tf[0]
}
pub fn main() {
  region r {
    let mut mat = tensor<f64>[2, 2](0.0)
    mat[0, 0] = 1.0; mat[0, 1] = 2.0; mat[1, 0] = 3.0; mat[1, 1] = 4.0
    let (vtr, gtr) = grad(|p| ad_trace(p), &mat)
    assert abs(vtr - 5.0) < 1e-12
    assert abs(gtr[0, 0] - 1.0) < 1e-12
    assert abs(gtr[0, 1] - 0.0) < 1e-12
    assert abs(gtr[1, 0] - 0.0) < 1e-12
    assert abs(gtr[1, 1] - 1.0) < 1e-12
  }
}
"#;
    let (code, _, stderr) = compile_and_run_stage4_adv(src);
    assert_eq!(
        code, 0,
        "AD self-trace contract(a[i, i] -> []) failed: stderr={stderr}"
    );
}

#[test]
fn regression_ad_signed_negative_range_runs_zero_trips() {
    let src = r#"
pub fn neg_loop(x: f64, end_i: i64) -> f64 {
  let mut acc = x * 2.0
  for i in 0..end_i {
    let _ = i
    acc += x * x
  }
  acc
}
pub fn main() {
  let (v, g) = grad(|x| neg_loop(x, -5), 3.0)
  assert abs(v - 6.0) < 1e-12
  assert abs(g - 2.0) < 1e-12
}
"#;
    let (code, _, stderr) = compile_and_run_stage4_adv(src);
    assert_eq!(
        code, 0,
        "AD for-loop with negative signed bound must run 0 trips without checkpoint overflow: stderr={stderr}"
    );
}

#[test]
fn regression_unsafe_block_as_fn_tail_and_ad_tail() {
    let src = r#"
pub fn unsafe_tail_helper(x: f64) -> f64 {
  unsafe {
    x * x * x
  }
}
pub fn main() {
  let y = unsafe_tail_helper(2.0)
  assert abs(y - 8.0) < 1e-12
  let (v, g) = grad(|x| unsafe_tail_helper(x), 3.0)
  assert abs(v - 27.0) < 1e-12
  assert abs(g - 27.0) < 1e-12
}
"#;
    let (code, _, stderr) = compile_and_run_stage4_adv(src);
    assert_eq!(
        code, 0,
        "unsafe block as function tail must emit valid return value in both normal and AD codegen: stderr={stderr}"
    );
}
