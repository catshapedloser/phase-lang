use std::path::PathBuf;
use std::process::Command;

use phase_codegen::{
    compile_to_executable, emit_llvm_ir_with_options, CompileOptions, Target,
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

fn compile_and_run_stage4(
    src: &str,
    sanitize: bool,
    opt_level: u8,
    check_leaks: bool,
) -> (i32, String, String, String) {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir_with_options(
        &prog,
        &hir,
        Target::NativeArm64,
        "stage4_test.ph",
        sanitize,
        opt_level,
    )
    .expect("emit_llvm_ir_with_options");

    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join("stage4_bin");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        extra_c_sources: vec![],
        runtime_c_path: Some(repo_root().join("runtime/phase_rt.c")),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let output = Command::new(&bin).output().expect("run stage4_bin");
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

    (code, stdout, stderr, ir)
}

fn assert_f64_lines_close(a: &str, b: &str, tol: f64) {
    let va: Vec<f64> = a.lines().map(|l| l.trim().parse::<f64>().unwrap()).collect();
    let vb: Vec<f64> = b.lines().map(|l| l.trim().parse::<f64>().unwrap()).collect();
    assert_eq!(va.len(), vb.len(), "line count mismatch:\n{a}\nvs\n{b}");
    for (i, (x, y)) in va.iter().zip(vb.iter()).enumerate() {
        assert!(
            (x - y).abs() < tol,
            "line {i} mismatch: {x} vs {y} (diff={})",
            (x - y).abs()
        );
    }
}

#[test]
fn test_stage4_examples_compile_sanitized_and_leak_free() {
    let ex1 = include_str!("../../../examples/stage4/01_mps_ghz_and_brickwall.ph");
    let (c1s, o1s, e1s, ir1) = compile_and_run_stage4(ex1, true, 1, false);
    assert_eq!(c1s, 0, "ex1 san failed: {e1s}");
    assert!(ir1.contains("@phase_mps_zeros") && ir1.contains("@phase_mps_free"));
    let (c1r, o1r, e1r, _) = compile_and_run_stage4(ex1, false, 3, true);
    assert_eq!(c1r, 0, "ex1 rel failed: {e1r}");
    assert_f64_lines_close(&o1s, &o1r, 1e-10);

    let ex2 = include_str!("../../../examples/stage4/02_mps_autodiff_training.ph");
    let (c2s, o2s, e2s, ir2) = compile_and_run_stage4(ex2, true, 1, false);
    assert_eq!(c2s, 0, "ex2 san failed: {e2s}");
    assert!(ir2.contains("@phase_tensor_contract_f64"));
    let (c2r, o2r, e2r, _) = compile_and_run_stage4(ex2, false, 3, true);
    assert_eq!(c2r, 0, "ex2 rel failed: {e2r}");
    assert_f64_lines_close(&o2s, &o2r, 1e-10);

    let ex3 = include_str!("../../../examples/stage4/03_vqe_qasm_and_mps_grad.ph");
    let (c3s, o3s, e3s, ir3) = compile_and_run_stage4(ex3, true, 1, false);
    assert_eq!(c3s, 0, "ex3 san failed: {e3s}");
    assert!(ir3.contains("@phase_mps_vqe_grad") && ir3.contains("@phase_clifford_new"));
    let (c3r, o3r, e3r, _) = compile_and_run_stage4(ex3, false, 3, true);
    assert_eq!(c3r, 0, "ex3 rel failed: {e3r}");
    assert_f64_lines_close(&o3s, &o3r, 1e-10);
}

#[test]
fn test_stage4_mps_aff_drop_reassignment_and_early_exit_zero_leaks() {
    let src = r#"
pub fn helper(flag: bool) -> f64 {
  let mut m = mps<f64>[4usize; 4usize]()
  let s2: f64 = 0.70710678118654752440
  let h_gate: [f64; 8] = [s2, 0.0, s2, 0.0, s2, 0.0, -s2, 0.0]
  m.apply_1q(0usize, &h_gate)
  // Reassign m -> must free old m first
  m = Mps::zeros(6usize, 4usize)
  m.apply_1q(0usize, &h_gate)
  let m2 = m.clone()
  if flag {
    return m2.norm2()
  }
  m2.exp_zz(1usize, 2usize)
}

pub fn main() {
  for i in 0..10 {
    let v = helper(i % 2 == 0)
    assert abs(v - 1.0) < 1e-12
  }
  print_i64(42)
}
"#;
    let (cs, os, es, ir) = compile_and_run_stage4(src, true, 1, false);
    assert_eq!(cs, 0, "san failed: {es}");
    assert_eq!(os.trim(), "42");
    assert!(ir.contains("@phase_mps_free"));
    assert!(ir.contains("@phase_mps_clone"));

    let (cr, or_, er, _) = compile_and_run_stage4(src, false, 3, true);
    assert_eq!(cr, 0, "rel failed: {er}");
    assert_eq!(or_.trim(), "42");
}

#[test]
fn test_stage4_side_by_side_04_mps_autodiff_and_multi_tensor_contract() {
    let sbs04 = include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph");
    let full = format!(
        r#"
{sbs04}

pub fn three_way_contract_check() -> f64 {{
  region r {{
    let mut a = tensor<f64>[2, 3](0.0)
    let mut b = tensor<f64>[3, 4](0.0)
    let mut c = tensor<f64>[4, 2](0.0)
    let af = a.as_flat_mut()
    let bf = b.as_flat_mut()
    let cf = c.as_flat_mut()
    for i in 0usize..af.len {{ af[i] = (i as f64) + 1.0 }}
    for i in 0usize..bf.len {{ bf[i] = ((i % 5usize) as f64) * 0.5 + 0.25 }}
    for i in 0usize..cf.len {{ cf[i] = ((i % 3usize) as f64) - 0.5 }}
    let out = contract(a[i, j] * b[j, k] * c[k, l] -> [l, i])
    // Compare out[l, i] against naive triple sum
    let mut max_err = 0.0
    for l in 0usize..2usize {{
      for i in 0usize..2usize {{
        let mut acc = 0.0
        for j in 0usize..3usize {{
          for k in 0usize..4usize {{
            acc += a[i, j] * b[j, k] * c[k, l]
          }}
        }}
        let err = abs(out[l, i] - acc)
        if err > max_err {{ max_err = err }}
      }}
    }}
    assert max_err < 1e-11
    out[0, 1]
  }}
}}

pub fn main() {{
  region r {{
    let chi: usize = 2
    let mut a = tensor<f64>[chi, 2, chi](0.25)
    let mut b = tensor<f64>[chi, 2, chi](0.15)
    let mut h = tensor<f64>[4, 4](0.0)
    let hf = h.as_flat_mut()
    hf[0] = 1.0; hf[5] = 2.0; hf[10] = 3.0; hf[15] = 4.0
    let e0 = mps_gd_step(&mut a, &b, &h, chi, 0.05)
    let e1 = mps_gd_step(&mut a, &b, &h, chi, 0.05)
    assert e1 < e0
    let tc = three_way_contract_check()
    print_f64(e1)
    print_f64(tc)
  }}
}}
"#
    );
    let (cs, os, es, _) = compile_and_run_stage4(&full, true, 1, false);
    assert_eq!(cs, 0, "04_mps_autodiff san failed: {es}");
    let (cr, or_, er, _) = compile_and_run_stage4(&full, false, 3, true);
    assert_eq!(cr, 0, "04_mps_autodiff rel failed: {er}");
    assert_f64_lines_close(&os, &or_, 1e-10);
}

#[test]
fn test_stage4_selective_linking_no_stage4_bloat_on_stage2() {
    let s2 = include_str!("../../../examples/stage2/01_compute_matmul_dot.ph");
    let (_, _, _, ir) = compile_and_run_stage4(s2, false, 3, true);
    assert!(!ir.contains("@phase_mps_"));
    assert!(!ir.contains("@phase_tensor_"));
    assert!(!ir.contains("@phase_mpo_"));
    assert!(!ir.contains("@phase_qreg_v4_"));
    assert!(!ir.contains("@phase_clifford_"));
    assert!(!ir.contains("@phase_metal_"));
}

#[test]
fn test_stage4_contract_3plus_outside_region_and_self_trace_no_uaf_no_leaks() {
    let src = r#"
pub fn main() {
  // 1. 3-tensor contraction OUTSIDE region: caller inputs must NEVER be freed!
  let mut a = tensor<f64>[2, 3](0.0)
  let mut b = tensor<f64>[3, 4](0.0)
  let mut c = tensor<f64>[4, 2](0.0)
  let af = a.as_flat_mut()
  let bf = b.as_flat_mut()
  let cf = c.as_flat_mut()
  for i in 0usize..af.len { af[i] = (i as f64) + 1.0 }
  for i in 0usize..bf.len { bf[i] = ((i % 5usize) as f64) * 0.5 + 0.25 }
  for i in 0usize..cf.len { cf[i] = ((i % 3usize) as f64) - 0.5 }

  let out = contract(a[i, j] * b[j, k] * c[k, l] -> [l, i])
  let mut max_err = 0.0
  for l in 0usize..2usize {
    for i in 0usize..2usize {
      let mut acc = 0.0
      for j in 0usize..3usize {
        for k in 0usize..4usize {
          acc += a[i, j] * b[j, k] * c[k, l]
        }
      }
      let err = abs(out[l, i] - acc)
      if err > max_err { max_err = err }
    }
  }
  assert max_err < 1e-11
  // Verify caller inputs still intact & valid after contraction
  assert abs(a[1, 2] - 6.0) < 1e-12
  assert abs(c[3, 1] - 0.5) < 1e-12

  // 2. Self-trace: contract(sq[i, i] * vec[j] -> [j]) AND 1-term contract(sq[i, i] -> [])
  let mut sq = tensor<f64>[3, 3](0.0)
  let mut vec = tensor<f64>[4](0.0)
  sq[0, 0] = 2.0
  sq[1, 1] = 3.5
  sq[2, 2] = 4.5
  sq[0, 2] = 99.0
  let vf = vec.as_flat_mut()
  for j in 0usize..4usize { vf[j] = (j as f64) + 1.0 }

  let scaled = contract(sq[i, i] * vec[j] -> [j])
  for j in 0usize..4usize {
    assert abs(scaled[j] - 10.0 * ((j as f64) + 1.0)) < 1e-12
  }
  let tr_only = contract(sq[i, i] -> [])
  assert abs(tr_only[0] - 10.0) < 1e-12

  print_f64(out[0, 1])
  print_f64(tr_only[0])
}
"#;
    let (cs, os, es, _) = compile_and_run_stage4(src, true, 1, false);
    assert_eq!(cs, 0, "3+ contract & self-trace san failed: {es}");
    let (cr, or_, er, _) = compile_and_run_stage4(src, false, 3, true);
    assert_eq!(cr, 0, "3+ contract & self-trace rel/leaks failed: {er}");
    assert_f64_lines_close(&os, &or_, 1e-11);
}

#[test]
fn test_stage4_reverse_mode_ad_exact_large_scale_and_tensor_ops() {
    let src = r#"
extern "C" {
  fn exp(x: f64) -> f64;
  fn log(x: f64) -> f64;
  fn tanh(x: f64) -> f64;
}

pub fn tensor_loss(x: &tensor<f64>[4], w: &tensor<f64>[4, 4]) -> f64 {
  region r {
    let xm = x.reshape([1usize, 4usize])
    let y = xm @ w
    let yf = y.as_flat()
    let xf = x.as_flat()
    par reduce(+, 0.0) for i in 0usize..4usize {
      yf[i] * yf[i] + 0.5 * xf[i]
    }
  }
}

pub fn main() {
  // 1. Exact large-scale scalar reverse-mode AD (finite differences fail completely here!)
  let (v1, g1) = grad(|x| 2.0 * x, 1.0e12)
  assert abs(v1 - 2.0e12) < 1.0
  assert abs(g1 - 2.0) < 1e-12

  let (v2, g2) = grad(|x| x * x, 1.0e10)
  assert abs(v2 - 1.0e20) < 1.0e8
  assert abs(g2 - 2.0e10) < 1.0e-2

  // 2. Transcendentals + if/else branch
  let x0: f64 = 0.7
  let (v3, g3) = grad(|x| sin(x) * exp(x) + cos(x) + log(x + 2.0) + sqrt(x + 4.0) + tanh(x), x0)
  let exact_v3 = sin(x0) * exp(x0) + cos(x0) + log(x0 + 2.0) + sqrt(x0 + 4.0) + tanh(x0)
  let th = tanh(x0)
  let exact_g3 = (cos(x0) + sin(x0)) * exp(x0) - sin(x0) + 1.0 / (x0 + 2.0) + 0.5 / sqrt(x0 + 4.0) + (1.0 - th * th)
  assert abs(v3 - exact_v3) < 1e-12
  assert abs(g3 - exact_g3) < 1e-12

  let (v4, g4) = grad(|x| if x > 0.0 { x * x } else { 3.0 * x }, -2.0)
  assert abs(v4 - (-6.0)) < 1e-12
  assert abs(g4 - 3.0) < 1e-12

  // 3. Tensor reverse-mode AD through reshape + matmul + diamond use of x
  region r {
    let mut x = tensor<f64>[4](0.0)
    let mut w = tensor<f64>[4, 4](0.0)
    let xf = x.as_flat_mut()
    let wf = w.as_flat_mut()
    for i in 0usize..4usize { xf[i] = (i as f64) + 1.0 }
    for r_i in 0usize..4usize {
      for c_i in 0usize..4usize {
        wf[r_i * 4usize + c_i] = if r_i == c_i { 2.0 } else { 0.25 }
      }
    }
    // Manual analytic gradient before/alongside AD:
    // y_k = sum_j x_j W[j,k], L = sum_k y_k^2 + 0.5 * sum_j x_j
    // dL/dx_i = sum_k 2 * y_k * W[i, k] + 0.5
    let mut manual_l: f64 = 0.0
    for k in 0usize..4usize {
      let mut yk: f64 = 0.0
      for j in 0usize..4usize { yk += x[j] * w[j, k] }
      manual_l += yk * yk + 0.5 * x[k]
    }
    let mut expected_g: [f64; 4] = [0.5, 0.5, 0.5, 0.5]
    for i in 0usize..4usize {
      for k in 0usize..4usize {
        let mut yk: f64 = 0.0
        for j in 0usize..4usize { yk += x[j] * w[j, k] }
        expected_g[i] += 2.0 * yk * w[i, k]
      }
    }
    let (lv, gx) = grad(|p| tensor_loss(p, &w), &x)
    assert abs(lv - manual_l) < 1e-11
    for i in 0usize..4usize {
      assert abs(gx[i] - expected_g[i]) < 1e-11
    }
    print_f64(g1)
    print_f64(g3)
    print_f64(gx[2])
  }
}
"#;
    let (cs, os, es, _) = compile_and_run_stage4(src, true, 1, false);
    assert_eq!(cs, 0, "reverse-mode AD san failed: {es}");
    let (cr, or_, er, _) = compile_and_run_stage4(src, false, 3, true);
    assert_eq!(cr, 0, "reverse-mode AD rel/leaks failed: {er}");
    assert_f64_lines_close(&os, &or_, 1e-11);
}

#[test]
fn test_stage4_tensor_reshape_non_aliasing_inside_and_outside_region() {
    let src = r#"
pub fn main() {
  // Outside region
  let mut a = tensor<f64>[4](0.0)
  for i in 0usize..4usize { a[i] = (i as f64) + 1.0 }
  let mut r_out = a.reshape([2usize, 2usize])
  r_out[0, 1] = 999.0
  assert abs(a[1] - 2.0) < 1e-12
  assert abs(r_out[0, 1] - 999.0) < 1e-12

  // Inside region: MUST have identical non-aliasing semantics
  region reg {
    let mut b = tensor<f64>[4](0.0)
    for i in 0usize..4usize { b[i] = (i as f64) + 10.0 }
    let mut r_in = b.reshape([2usize, 2usize])
    r_in[0, 1] = 888.0
    assert abs(b[1] - 11.0) < 1e-12
    assert abs(r_in[0, 1] - 888.0) < 1e-12
  }
  print_f64(a[1])
}
"#;
    let (cs, os, es, _) = compile_and_run_stage4(src, true, 1, false);
    assert_eq!(cs, 0, "reshape consistency san failed: {es}");
    let (cr, or_, er, _) = compile_and_run_stage4(src, false, 3, true);
    assert_eq!(cr, 0, "reshape consistency rel/leaks failed: {er}");
    assert_f64_lines_close(&os, &or_, 1e-12);
}

#[test]
fn test_stage4_qkernel_fast_clifford_64q_and_v4_fused_perm() {
    let src = r#"
pub qkernel ghz_64() -> [bool; 64] {
  let mut q = qreg<64>()
  h(&mut q[0])
  for i in 0..63 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  measure_all(q)
}

pub qkernel vqe_2q_v4(a0: f64, a1: f64, a2: f64, b0: f64, b1: f64, b2: f64) -> [bool; 2] {
  let mut q = qreg<2>()
  h(&mut q[0])
  h(&mut q[1])
  ry(&mut q[0], a0)
  rz(&mut q[0], a1)
  rx(&mut q[0], a2)
  ry(&mut q[1], b0)
  rz(&mut q[1], b1)
  rx(&mut q[1], b2)
  cnot(&mut q[0], &mut q[1])
  measure_all(q)
}

pub fn main() {
  let bits = ghz_64()
  let b0 = bits[0usize]
  for i in 1usize..64usize {
    assert bits[i] == b0
  }
  let vbits = vqe_2q_v4(0.1, 0.2, 0.3, -0.1, 0.4, -0.2)
  let _ = vbits[0usize]
  print_i64(64)
}
"#;
    let (cs, os, es, ir) = compile_and_run_stage4(src, true, 1, false);
    assert_eq!(cs, 0, "fast qkernel san failed: {es}");
    assert_eq!(os.trim(), "64");
    assert!(ir.contains("@phase_clifford_new(i32 64)"));
    assert!(ir.contains("@phase_clifford_free"));
    assert!(ir.contains("@phase_qreg_v4_fused_perm"));
    assert!(!ir.contains("call ptr @phase_qreg_new"));

    let (cr, or_, er, _) = compile_and_run_stage4(src, false, 3, true);
    assert_eq!(cr, 0, "fast qkernel rel/leaks failed: {er}");
    assert_eq!(or_.trim(), "64");
}

#[test]
fn test_stage4_identity_contract_non_aliasing_o0_asan_and_leaks() {
    let src = r#"
pub fn main() {
  // Outside region
  let mut a = tensor<f64>[2, 2](0.0)
  a[0, 0] = 1.0; a[0, 1] = 2.0; a[1, 0] = 3.0; a[1, 1] = 4.0
  let mut b = contract(a[i, j] -> [i, j])
  b[0, 1] = 999.0
  assert abs(a[0, 1] - 2.0) < 1e-12
  assert abs(b[0, 1] - 999.0) < 1e-12

  // Inside region
  region r {
    let mut c = tensor<f64>[2, 2](0.0)
    c[0, 0] = 5.0; c[0, 1] = 6.0; c[1, 0] = 7.0; c[1, 1] = 8.0
    let mut d = contract(c[i, j] -> [i, j])
    d[1, 0] = 777.0
    assert abs(c[1, 0] - 7.0) < 1e-12
    assert abs(d[1, 0] - 777.0) < 1e-12
  }
  print_f64(a[0, 1])
}
"#;
    let (c0_san, o0_san, e0_san, _) = compile_and_run_stage4(src, true, 0, false);
    assert_eq!(c0_san, 0, "identity contract -O0 ASan failed: {e0_san}");
    assert_f64_lines_close(&o0_san, "2\n", 1e-12);

    let (c0_lk, o0_lk, e0_lk, _) = compile_and_run_stage4(src, false, 0, true);
    assert_eq!(c0_lk, 0, "identity contract -O0 leaks failed: {e0_lk}");
    assert_f64_lines_close(&o0_lk, "2\n", 1e-12);
}

#[test]
fn test_stage4_forward_single_term_contract_axis_reduction_and_diagonal() {
    let src = r#"
pub fn main() {
  let mut a = tensor<f64>[2, 3](0.0)
  a[0, 0] = 1.0; a[0, 1] = 2.0; a[0, 2] = 3.0
  a[1, 0] = 4.0; a[1, 1] = 5.0; a[1, 2] = 6.0
  let row_sum = contract(a[i, j] -> [i])
  assert abs(row_sum[0] - 6.0) < 1e-12
  assert abs(row_sum[1] - 15.0) < 1e-12
  let tot_sum = contract(a[i, j] -> [])
  assert abs(tot_sum.as_flat()[0] - 21.0) < 1e-12

  region r {
    let mut sq = tensor<f64>[3, 3](0.0)
    sq[0, 0] = 2.0; sq[1, 1] = 5.0; sq[2, 2] = 9.0
    sq[0, 1] = 100.0; sq[2, 0] = -50.0
    let diag = contract(sq[i, i] -> [i])
    assert abs(diag[0] - 2.0) < 1e-12
    assert abs(diag[1] - 5.0) < 1e-12
    assert abs(diag[2] - 9.0) < 1e-12
    let tr = contract(sq[i, i] -> [])
    assert abs(tr.as_flat()[0] - 16.0) < 1e-12
  }
  print_f64(tot_sum.as_flat()[0])
}
"#;
    let (cs, os, es, _) = compile_and_run_stage4(src, true, 1, false);
    assert_eq!(cs, 0, "1-term contract reduction san failed: {es}");
    let (cr, or_, er, _) = compile_and_run_stage4(src, false, 3, true);
    assert_eq!(cr, 0, "1-term contract reduction leaks failed: {er}");
    assert_f64_lines_close(&os, "21\n", 1e-12);
    assert_f64_lines_close(&or_, "21\n", 1e-12);
}

#[test]
fn test_stage4_dynamic_multi_term_contract_and_non_clifford_n25_diagnostic() {
    let src = r#"
pub fn main() {
  let m: usize = 2usize
  let k1: usize = 5usize
  let k2: usize = 7usize
  let n: usize = 3usize
  let mut a = tensor<f64>[m, k1](0.0)
  let mut b = tensor<f64>[k1, k2](0.0)
  let mut c = tensor<f64>[k2, n](0.0)
  for r in 0usize..m {
    for col in 0usize..k1 { a[r, col] = 1.0 }
  }
  for r in 0usize..k1 {
    for col in 0usize..k2 { b[r, col] = 2.0 }
  }
  for r in 0usize..k2 {
    for col in 0usize..n { c[r, col] = 3.0 }
  }
  let out = contract(a[i, j] * b[j, k] * c[k, l] -> [l, i])
  // Each entry = k1 * k2 * (1 * 2 * 3) = 5 * 7 * 6 = 210
  assert abs(out[0, 0] - 210.0) < 1e-11
  assert abs(out[2, 1] - 210.0) < 1e-11
  print_f64(out[1, 1])
}
"#;
    let (cs, os, es, _) = compile_and_run_stage4(src, true, 1, false);
    assert_eq!(cs, 0, "dynamic 3+ contract san failed: {es}");
    let (cr, or_, er, _) = compile_and_run_stage4(src, false, 3, true);
    assert_eq!(cr, 0, "dynamic 3+ contract leaks failed: {er}");
    assert_f64_lines_close(&os, "210\n", 1e-11);
    assert_f64_lines_close(&or_, "210\n", 1e-11);

    // V2.1: Unannotated non-Clifford N=25 qkernel now auto-lowers natively to Mixed-Canonical MPS,
    // while explicit `#statevector` on N=25 must still emit a clean compile-time diagnostic.
    let n25_auto_src = r#"
pub qkernel big_vqe(theta: f64) -> [bool; 25] {
  let mut q = qreg<25>()
  ry(&mut q[0], theta)
  measure_all(q)
}
pub fn main() {
  let _ = big_vqe(0.5)
}
"#;
    let toks = tokenize(0, n25_auto_src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir_n25 = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "n25.ph", false, 1)
        .expect("V2.1 unannotated N=25 non-Clifford qkernel must auto-lower to MPS");
    assert!(
        ir_n25.contains("@phase_mps_zeros") && ir_n25.contains("@phase_mps_record_last_cert"),
        "expected automatic MPS lowering for N=25:\n{ir_n25}"
    );

    let n25_forced_sv_src = r#"
#statevector
pub qkernel big_vqe_sv(theta: f64) -> [bool; 25] {
  let mut q = qreg<25>()
  ry(&mut q[0], theta)
  measure_all(q)
}
pub fn main() {
  let _ = big_vqe_sv(0.5)
}
"#;
    let toks2 = tokenize(0, n25_forced_sv_src).expect("lex");
    let prog2 = parse_program(&toks2).expect("parse");
    let hir2 = check_program(&prog2).expect("hir");
    let err = emit_llvm_ir_with_options(&prog2, &hir2, Target::NativeArm64, "n25_sv.ph", false, 1)
        .expect_err("expected compile-time error for #statevector N=25 qkernel");
    let msg = err.to_string();
    assert!(
        msg.contains("N=25") && msg.contains("mps<Complex<f64>>"),
        "unexpected N=25 #statevector diagnostic: {msg}"
    );
}

#[test]
fn test_stage4_ad_recurrence_and_unsafe_mut_regression() {
    let src = r#"
pub fn f_for_scalar(x: f64) -> f64 {
  let mut acc = 0.0
  for i in 0..4 {
    acc += x * (i as f64)
  }
  acc
}

pub fn f_for_recurrence(x: f64) -> f64 {
  let mut acc = 1.0
  for i in 0..4 {
    acc += acc * x
  }
  acc
}

pub fn f_unsafe_mut(x: f64) -> f64 {
  let mut y = x
  unsafe {
    y = y * x
  }
  y
}

pub fn main() {
  let (va, ga) = grad(|x| f_for_scalar(x), 2.0)
  assert abs(va - 12.0) < 1e-12
  assert abs(ga - 6.0) < 1e-12

  let (vc, gc) = grad(|x| f_for_recurrence(x), 1.0)
  assert abs(vc - 16.0) < 1e-12
  assert abs(gc - 32.0) < 1e-12

  let (ve, ge) = grad(|x| f_unsafe_mut(x), 3.0)
  assert abs(ve - 9.0) < 1e-12
  assert abs(ge - 6.0) < 1e-12
  print_f64(gc)
}
"#;
    let (cs, os, es, _) = compile_and_run_stage4(src, true, 1, false);
    assert_eq!(cs, 0, "ad recurrence/unsafe san failed: {es}");
    let (cr, or_, er, _) = compile_and_run_stage4(src, false, 3, true);
    assert_eq!(cr, 0, "ad recurrence/unsafe leaks failed: {er}");
    assert_f64_lines_close(&os, "32\n", 1e-12);
    assert_f64_lines_close(&or_, "32\n", 1e-12);
}
