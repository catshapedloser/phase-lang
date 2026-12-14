use std::process::Command;

use phase_codegen::{compile_to_executable, emit_llvm_ir, CompileOptions, Target};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn repo_root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn compile_and_run_opt3_sanitized(src: &str) -> (i32, String, String) {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir(&prog, &hir, Target::NativeArm64, "stage3_adv.ph")
        .expect("emit_llvm_ir");

    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join("stage3_adv_bin");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level: 3,
        sanitize: true,
        emit_obj: false,
        extra_c_sources: vec![],
        runtime_c_path: Some(repo_root().join("runtime/phase_rt.c")),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let output = Command::new(&bin).output().expect("run stage3_adv_bin");
    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    (code, stdout, stderr)
}

#[test]
fn regression_bounds_elision_must_invalidate_across_if_else_slice_reassignment() {
    let src_if = r#"
fn bad_if(mut s: &mut [f64], small: &mut [f64], n: usize, flag: bool) -> f64
  requires n <= s.len
{
  if flag {
    s = small
  }
  let mut acc: f64 = 0.0
  for i in 0usize..n {
    s[i] = 1.0
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let mut big: [f64; 8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  let mut tiny: [f64; 1] = [0.0]
  return bad_if(&mut big, &mut tiny, 8usize, true) as i32
}
"#;
    let (code, _, stderr) = compile_and_run_opt3_sanitized(src_if);
    assert!(
        code != 0 && stderr.contains("index out of bounds"),
        "conditional `if flag {{ s = small }}` skipped bounds check and wrote OOB! exit={code} stderr={stderr}"
    );

    let src_else = r#"
fn bad_else(mut s: &[f64], small: &[f64], n: usize, flag: bool) -> f64
  requires n <= s.len
{
  if flag {
    let _x = 1.0
  } else {
    s = small
  }
  let mut acc: f64 = 0.0
  for i in 0usize..n {
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let big: [f64; 8] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  let tiny: [f64; 1] = [42.0]
  return bad_else(&big, &tiny, 8usize, false) as i32
}
"#;
    let (code_e, _, stderr_e) = compile_and_run_opt3_sanitized(src_else);
    assert!(
        code_e != 0 && stderr_e.contains("index out of bounds"),
        "conditional `else {{ s = small }}` skipped bounds check and read OOB! exit={code_e} stderr={stderr_e}"
    );
}

#[test]
fn regression_bounds_elision_must_invalidate_across_if_bound_mutation() {
    let src_req = r#"
fn bad_req_hi(s: &mut [f64], mut n: usize, flag: bool)
  requires n <= s.len
{
  if flag {
    n = n + 7usize
  }
  for i in 0usize..n {
    s[i] = 1.0
  }
}
fn main() -> i32 {
  let mut tiny: [f64; 1] = [0.0]
  bad_req_hi(&mut tiny, 1usize, true)
  return 0
}
"#;
    let (code, _, stderr) = compile_and_run_opt3_sanitized(src_req);
    assert!(
        code != 0 && stderr.contains("index out of bounds"),
        "conditional `if flag {{ n = n + 7usize }}` after `requires` skipped bounds check! exit={code} stderr={stderr}"
    );

    let src_assert = r#"
fn bad_assert_hi(s: &[f64], mut hi: usize, flag: bool) -> f64 {
  assert hi <= s.len
  if flag {
    hi = hi + 7usize
  }
  let mut acc: f64 = 0.0
  for i in 0usize..hi {
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let tiny: [f64; 1] = [42.0]
  return bad_assert_hi(&tiny, 1usize, true) as i32
}
"#;
    let (code_a, _, stderr_a) = compile_and_run_opt3_sanitized(src_assert);
    assert!(
        code_a != 0 && stderr_a.contains("index out of bounds"),
        "conditional `if flag {{ hi = hi + 7usize }}` after `assert` skipped bounds check! exit={code_a} stderr={stderr_a}"
    );
}

#[test]
fn regression_bounds_elision_must_invalidate_across_while_for_and_region_blocks() {
    let src_while = r#"
fn bad_while(mut s: &[f64], small: &[f64], n: usize) -> f64
  requires n <= s.len
{
  let mut k: i32 = 0
  while k < 1 {
    s = small
    k = k + 1
  }
  let mut acc: f64 = 0.0
  for i in 0usize..n {
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let big: [f64; 8] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  let tiny: [f64; 1] = [42.0]
  return bad_while(&big, &tiny, 8usize) as i32
}
"#;
    let (cw, _, ew) = compile_and_run_opt3_sanitized(src_while);
    assert!(
        cw != 0 && ew.contains("index out of bounds"),
        "`while` loop reassigning `s = small` skipped bounds check! exit={cw} stderr={ew}"
    );

    let src_for = r#"
fn bad_prior_for(mut s: &[f64], small: &[f64], n: usize) -> f64
  requires n <= s.len
{
  for j in 0usize..1usize {
    s = small
  }
  let mut acc: f64 = 0.0
  for i in 0usize..n {
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let big: [f64; 8] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  let tiny: [f64; 1] = [42.0]
  return bad_prior_for(&big, &tiny, 8usize) as i32
}
"#;
    let (cf, _, ef) = compile_and_run_opt3_sanitized(src_for);
    assert!(
        cf != 0 && ef.contains("index out of bounds"),
        "prior `for` loop reassigning `s = small` skipped bounds check! exit={cf} stderr={ef}"
    );

    let src_region = r#"
fn bad_region(mut s: &[f64], small: &[f64], n: usize) -> f64
  requires n <= s.len
{
  region r {
    s = small
  }
  let mut acc: f64 = 0.0
  for i in 0usize..n {
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let big: [f64; 8] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  let tiny: [f64; 1] = [42.0]
  return bad_region(&big, &tiny, 8usize) as i32
}
"#;
    let (cr, _, er) = compile_and_run_opt3_sanitized(src_region);
    assert!(
        cr != 0 && er.contains("index out of bounds"),
        "`region` block reassigning `s = small` skipped bounds check! exit={cr} stderr={er}"
    );
}

#[test]
fn regression_bounds_elision_must_invalidate_on_mut_ref_aliasing() {
    let src = r#"
fn bump(x: &mut usize) {
  *x = *x + 7usize
}
fn bad_mut_ref(s: &[f64], mut hi: usize) -> f64 {
  assert hi <= s.len
  bump(&mut hi)
  let mut acc: f64 = 0.0
  for i in 0usize..hi {
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let tiny: [f64; 1] = [42.0]
  return bad_mut_ref(&tiny, 1usize) as i32
}
"#;
    let (code, _, stderr) = compile_and_run_opt3_sanitized(src);
    assert!(
        code != 0 && stderr.contains("index out of bounds"),
        "mutating `hi` via `&mut hi` after `assert hi <= s.len` skipped bounds check! exit={code} stderr={stderr}"
    );
}

#[test]
fn regression_egraph_node_rewrites_must_preserve_trapping_ops() {
    let src_oob_int = r#"
fn bad_oob_mul0(a: &[usize], idx: usize) -> usize {
  return a[idx] * 0usize
}
fn main() -> i32 {
  let a: [usize; 1] = [99usize]
  return bad_oob_mul0(&a, 100usize) as i32
}
"#;
    let (c1, _, e1) = compile_and_run_opt3_sanitized(src_oob_int);
    assert!(
        c1 != 0 && e1.contains("index out of bounds"),
        "`a[100] * 0usize` elided OOB bounds-check trap via e-graph node_rewrites! exit={c1} stderr={e1}"
    );

    let src_oob_fast = r#"
#fast_math
fn bad_fast_oob_mul0(a: &[f64], idx: usize) -> f64 {
  return a[idx] * 0.0
}
fn main() -> i32 {
  let a: [f64; 1] = [99.0]
  return bad_fast_oob_mul0(&a, 100usize) as i32
}
"#;
    let (c2, _, e2) = compile_and_run_opt3_sanitized(src_oob_fast);
    assert!(
        c2 != 0 && e2.contains("index out of bounds"),
        "`#fast_math a[100] * 0.0` elided OOB bounds-check trap via e-graph node_rewrites! exit={c2} stderr={e2}"
    );

    let src_div0 = r#"
fn bad_div0_mul0(a: i64, b: i64) -> i64 {
  return (a / b) * 0
}
fn main() -> i32 {
  return bad_div0_mul0(10, 0) as i32
}
"#;
    let (c3, _, e3) = compile_and_run_opt3_sanitized(src_div0);
    assert!(
        c3 != 0 && e3.contains("division by zero"),
        "`(10 / 0) * 0` elided division-by-zero trap via e-graph node_rewrites! exit={c3} stderr={e3}"
    );
}

#[test]
fn regression_metal_ecs_must_not_miscompile_explicit_euler_order() {
    let src = r#"
#gpu
pub fn step_explicit_euler(
  px: &mut [f32], py: &mut [f32], pz: &mut [f32],
  vx: &mut [f32], vy: &mut [f32], vz: &mut [f32],
  mass: &[f32], energy: &mut [f32],
  count: usize, dt: f32, damp: f32, grav: f32
) {
  par for i in 0..count {
    px[i] = px[i] + vx[i] * dt
    py[i] = py[i] + vy[i] * dt
    pz[i] = pz[i] + vz[i] * dt
    vx[i] = vx[i] * damp
    vy[i] = (vy[i] + grav * dt) * damp
    vz[i] = vz[i] * damp
    energy[i] = 0.5f32 * mass[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i])
  }
}

pub fn main() {
  region r {
    let px = alloc<f32>(4) in r
    let py = alloc<f32>(4) in r
    let pz = alloc<f32>(4) in r
    let vx = alloc<f32>(4) in r
    let vy = alloc<f32>(4) in r
    let vz = alloc<f32>(4) in r
    let mass = alloc<f32>(4) in r
    let energy = alloc<f32>(4) in r
    for i in 0..4 {
      px[i] = 0.0f32; py[i] = 0.0f32; pz[i] = 0.0f32
      vx[i] = 10.0f32; vy[i] = 0.0f32; vz[i] = 0.0f32
      mass[i] = 2.0f32; energy[i] = 0.0f32
    }
    step_explicit_euler(px, py, pz, vx, vy, vz, mass, energy, 4, 1.0f32, 0.5f32, -9.8f32)
    assert abs((px[0] - 10.0f32) as f64) < 1e-4
  }
}
"#;
    let (code, _, stderr) = compile_and_run_opt3_sanitized(src);
    assert_eq!(
        code, 0,
        "explicit-Euler particle step must not be miscompiled as semi-implicit Metal ECS! stderr={stderr}"
    );
}

#[test]
fn regression_metal_reduce_negative_i64_count_matches_zero_trip_cpu_reduce() {
    let src = r#"
#gpu
pub fn neg_reduce(a: &[f32], n: i64) -> f32 {
  par reduce(+, 0.0f32) for i in 0..n {
    a[i]
  }
}
pub fn main() {
  region r {
    let a = alloc<f32>(4) in r
    for i in 0..4 { a[i] = 1.0f32 }
    let s = neg_reduce(a, -5)
    assert s == 0.0f32
  }
}
"#;
    let (code, _, stderr) = compile_and_run_opt3_sanitized(src);
    assert_eq!(
        code, 0,
        "negative i64 range bound in #gpu par reduce must execute 0 trips like CPU par reduce! stderr={stderr}"
    );
}
