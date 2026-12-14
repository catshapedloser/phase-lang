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

fn emit_stage3_ir(src: &str, opt_level: u8) -> String {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "stage3_test.ph", false, opt_level)
        .expect("emit_llvm_ir_with_options")
}

fn compile_and_run_stage3(
    src: &str,
    sanitize: bool,
    opt_level: u8,
    check_leaks: bool,
) -> (i32, String, String, PathBuf, tempfile::TempDir) {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir_with_options(
        &prog,
        &hir,
        Target::NativeArm64,
        "stage3_test.ph",
        sanitize,
        opt_level,
    )
    .expect("emit_llvm_ir_with_options");

    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = tmp.path().join("stage3_bin");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        extra_c_sources: vec![],
        runtime_c_path: Some(repo_root().join("runtime/phase_rt.c")),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let output = Command::new(&bin).output().expect("run stage3_bin");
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

    (code, stdout, stderr, bin, tmp)
}

#[test]
fn test_stage3_split_scalar_slice_abi_and_par_reduce_fast_math_ir() {
    let src = r#"
pub fn saxpy(a: f32, x: &[f32], y: &mut [f32])
  requires x.len == y.len
{
  par for i in 0..x.len {
    y[i] = a * x[i] + y[i]
  }
}

pub fn dot_f64(a: &[f64], b: &[f64]) -> f64
  requires a.len == b.len
{
  par reduce(+, 0.0) for i in 0..a.len {
    a[i] * b[i]
  }
}

pub fn norm2_f64(a: &[f64]) -> f64 {
  dot_f64(a, a)
}

pub fn strict_sum(a: f64, b: f64) -> f64 {
  a + b * 2.0
}

pub fn main() {
  region r {
    let n: usize = 5000
    let x = alloc<f32>(n) in r
    let y = alloc<f32>(n) in r
    for i in 0..n {
      x[i] = 2.0f32
      y[i] = 1.0f32
    }
    saxpy(3.0f32, x, y)
    assert y[0] == 7.0f32
    assert y[4999] == 7.0f32

    let d = alloc<f64>(n) in r
    for i in 0..n {
      d[i] = 1.5
    }
    let s = norm2_f64(d)
    assert abs(s - (5000.0 * 2.25)) < 1e-9
    assert strict_sum(1.0, 2.0) == 5.0
    print_f64(s)
  }
}
"#;

    let ir = emit_stage3_ir(src, 3);
    // Split-scalar slice ABI: &mut [f32] has `ptr noalias`, &[f32] does NOT
    let saxpy_def = ir.lines().find(|l| l.starts_with("define void @saxpy(")).expect("saxpy def");
    assert!(
        saxpy_def.contains("ptr %arg_1_ptr, i64 %arg_1_len, ptr noalias %arg_2_ptr, i64 %arg_2_len"),
        "expected split-scalar ABI on saxpy: {saxpy_def}"
    );
    let dot_def = ir.lines().find(|l| l.starts_with("define double @dot_f64(")).expect("dot_f64 def");
    assert!(!dot_def.contains("noalias"), "shared slices must not have noalias: {dot_def}");
    // par reduce emits reassoc contract + GCD phase_par_reduce_f64, while strict_sum does NOT
    assert!(ir.contains("fadd reassoc contract"));
    assert!(ir.contains("fmul contract"));
    assert!(ir.contains("@phase_par_for_ranges"));
    assert!(ir.contains("@phase_par_reduce_f64"));
    assert!(!ir.contains("@phase_metal_"), "CPU program must not declare Metal");
    assert!(!ir.contains("@phase_sme2_"), "non-GEMM program must not declare SME2");

    let (code_san, out_san, err_san, _, _) = compile_and_run_stage3(src, true, 2, false);
    assert_eq!(code_san, 0, "sanitized failed: {err_san}");
    assert_eq!(out_san.trim(), "11250");

    let (code_rel, out_rel, err_rel, bin_rel, _tmp) = compile_and_run_stage3(src, false, 3, true);
    assert_eq!(code_rel, 0, "release failed: {err_rel}");
    assert_eq!(out_rel.trim(), "11250");

    // Verify Metal.framework is NOT linked when #gpu is absent
    let otool = Command::new("otool").args(["-L", bin_rel.to_str().unwrap()]).output().unwrap();
    let deps = String::from_utf8_lossy(&otool.stdout);
    assert!(!deps.contains("Metal.framework"), "unexpected Metal linkage:\n{deps}");
}

#[test]
fn test_stage3_gcd_par_reduce_types_and_loop_hoisted_region_reset() {
    let src = r#"
pub fn sum_with_init_f32(a: &[f32]) -> f32 {
  par reduce(+, 10.0f32) for i in 0..a.len {
    a[i]
  }
}

pub fn sum_i64(a: &[i64]) -> i64 {
  par reduce(+, 5) for i in 0..a.len {
    a[i]
  }
}

pub fn max_f64(a: &[f64]) -> f64 {
  par reduce(max, -1000.0) for i in 0..a.len {
    a[i]
  }
}

pub fn hoisted_loop_test() -> f64 {
  let mut acc = 0.0
  for frame in 0..40 {
    region r {
      let buf = alloc<f64>(1024) in r
      for i in 0..1024 {
        buf[i] = ((frame + i) % 7) as f64
      }
      if frame == 39 {
        acc += buf[0]
        break
      }
      if frame % 2 == 0 {
        acc += buf[1]
        continue
      }
      acc += buf[2]
    }
  }
  acc
}

pub fn main() {
  region r {
    let n: usize = 10000
    let sf = alloc<f32>(n) in r
    let si = alloc<i64>(n) in r
    let df = alloc<f64>(n) in r
    for i in 0..n {
      sf[i] = 1.0f32
      si[i] = (i as i64) % 5
      df[i] = (i as f64) * 0.5
    }
    let rf32 = sum_with_init_f32(sf)
    let ri64 = sum_i64(si)
    let rmax = max_f64(df)
    assert abs((rf32 as f64) - 10010.0) < 1e-3
    assert ri64 == 20005
    assert abs(rmax - 4999.5) < 1e-9

    // Small slice (N=33 < GCD threshold) + empty slice (N=0)
    let small = alloc<f64>(33) in r
    for i in 0..33 { small[i] = i as f64 }
    assert abs(max_f64(small) - 32.0) < 1e-9

    let empty = alloc<f64>(0) in r
    assert max_f64(empty) == -1000.0

    let h = hoisted_loop_test()
    print_i64(ri64)
    print_f64(rmax)
    print_f64(h)
  }
}
"#;

    let ir = emit_stage3_ir(src, 3);
    assert!(ir.contains("@phase_par_reduce_f32"));
    assert!(ir.contains("@phase_par_reduce_i64"));
    assert!(ir.contains("@phase_par_reduce_f64"));
    assert!(ir.contains("@phase_region_reset"));

    let (code_san, _, err_san, _, _) = compile_and_run_stage3(src, true, 2, false);
    assert_eq!(code_san, 0, "sanitized failed: {err_san}");

    let (code_rel, out_rel, err_rel, _, _) = compile_and_run_stage3(src, false, 3, true);
    assert_eq!(code_rel, 0, "release failed: {err_rel}");
    let lines: Vec<&str> = out_rel.lines().collect();
    assert_eq!(lines[0], "20005");
    assert_eq!(lines[1], "4999.5");
}

#[test]
fn test_stage3_sme2_fmopa_gemm_bias_relu_dgemm_and_tensor_matmul() {
    let src = r#"
#tile(32, 32)
pub fn gemm_bias_relu(
  a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32],
  m: usize, n: usize, k: usize
)
  requires a.len == m * k && b.len == k * n && bias.len == n && c.len == m * n
{
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0f32
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      let z = acc + bias[j]
      c[i * n + j] = if z > 0.0f32 { z } else { 0.0f32 }
    }
  }
}

pub fn dgemm(a: &[f64], b: &[f64], c: &mut [f64], m: usize, n: usize, k: usize)
  requires a.len == m * k && b.len == k * n && c.len == m * n
{
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      c[i * n + j] = acc
    }
  }
}

pub fn main() {
  region r {
    // Non-aligned 35 x 33 x 40 GEMM + Bias + ReLU
    let m: usize = 35
    let n: usize = 33
    let k: usize = 40
    let a = alloc<f32>(m * k) in r
    let b = alloc<f32>(k * n) in r
    let bias = alloc<f32>(n) in r
    let c = alloc<f32>(m * n) in r
    for i in 0..m {
      for p in 0..k {
        a[i * k + p] = ((i + p) % 5) as f32 * 0.25f32 - 0.3f32
      }
    }
    for p in 0..k {
      for j in 0..n {
        b[p * n + j] = ((p * 3 + j) % 7) as f32 * 0.2f32 - 0.5f32
      }
    }
    for j in 0..n {
      bias[j] = ((j % 4) as f32) - 1.5f32
    }
    gemm_bias_relu(a, b, bias, c, m, n, k)

    // Verify spot elements against scalar reference
    for row in 0..3 {
      for col in 0..3 {
        let mut ref_acc = 0.0f32
        for p in 0..k {
          ref_acc += a[row * k + p] * b[p * n + col]
        }
        let ref_z = ref_acc + bias[col]
        let ref_v = if ref_z > 0.0f32 { ref_z } else { 0.0f32 }
        assert abs((c[row * n + col] - ref_v) as f64) < 1e-4
      }
    }

    // Zero-K edge case: should emit relu(0 + bias[j])
    let empty_a = alloc<f32>(0) in r
    let empty_b = alloc<f32>(0) in r
    let c_zk = alloc<f32>(4 * n) in r
    gemm_bias_relu(empty_a, empty_b, bias, c_zk, 4, n, 0)
    assert c_zk[0] == 0.0f32 // bias[0] == -1.5 -> relu = 0
    assert c_zk[3] == 1.5f32 // bias[3] == +1.5 -> relu = 1.5

    // FP64 DGEMM (17 x 19 x 23)
    let dm: usize = 17
    let dn: usize = 19
    let dk: usize = 23
    let da = alloc<f64>(dm * dk) in r
    let db = alloc<f64>(dk * dn) in r
    let dc = alloc<f64>(dm * dn) in r
    for i in 0..dm {
      for p in 0..dk { da[i * dk + p] = ((i + p) as f64) * 0.1 }
    }
    for p in 0..dk {
      for j in 0..dn { db[p * dn + j] = ((p + 2 * j) as f64) * 0.05 }
    }
    dgemm(da, db, dc, dm, dn, dk)
    let mut ref_d = 0.0
    for p in 0..dk { ref_d += da[5 * dk + p] * db[p * dn + 7] }
    assert abs(dc[5 * dn + 7] - ref_d) < 1e-11

    // 2D tensor<f32> `@` matmul inside region
    let ta = tensor<f32>[2, 3](1.0f32)
    let tb = tensor<f32>[3, 2](2.0f32)
    let tc = ta @ tb
    assert abs((tc[0, 0] - 6.0f32) as f64) < 1e-5
    assert abs((tc[1, 1] - 6.0f32) as f64) < 1e-5

    print_f64(dc[5 * dn + 7])
    print_f64(tc[0, 0] as f64)
  }
}
"#;

    let ir = emit_stage3_ir(src, 3);
    assert!(ir.contains("@phase_sme2_sgemm_bias_relu"));
    assert!(ir.contains("@phase_sme2_dgemm"));
    assert!(ir.contains("@phase_sme2_sgemm"));
    assert!(!ir.contains("@phase_metal_"));

    let (code_san, _, err_san, _, _) = compile_and_run_stage3(src, true, 2, false);
    assert_eq!(code_san, 0, "sanitized SME2 failed: {err_san}");

    let (code_rel, out_rel, err_rel, _, _) = compile_and_run_stage3(src, false, 3, true);
    assert_eq!(code_rel, 0, "release SME2 failed: {err_rel}");
    let lines: Vec<&str> = out_rel.lines().collect();
    assert_eq!(lines[1], "6");
}

#[test]
fn test_stage3_gpu_metal4_kernels_sanitized_and_leak_free() {
    let src = r#"
extern "C" {
  fn phase_metal_last_copy_fallback_count(ctx: usize) -> u64;
  fn phase_metal_last_zero_copy_count(ctx: usize) -> u64;
}

#gpu
#tile(64, 64)
pub fn matmul_gpu(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize)
  requires a.len == m * k && b.len == k * n && c.len == m * n
{
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0f32
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      c[i * n + j] = acc
    }
  }
}

#gpu
pub fn sum_gpu(a: &[f32]) -> f32 {
  par reduce(+, 0.0f32) for i in 0..a.len {
    a[i]
  }
}

pub fn main() {
  region r {
    let m: usize = 64
    let n: usize = 64
    let k: usize = 64
    let a = alloc<f32>(m * k) in r
    let b = alloc<f32>(k * n) in r
    let c = alloc<f32>(m * n) in r
    for i in 0..m {
      for p in 0..k { a[i * k + p] = 0.5f32 }
    }
    for p in 0..k {
      for j in 0..n { b[p * n + j] = 1.5f32 }
    }
    matmul_gpu(a, b, c, m, n, k)
    assert phase_metal_last_copy_fallback_count(0usize) == 0u64
    assert phase_metal_last_zero_copy_count(0usize) >= 3u64
    // 64 * (0.5 * 1.5) = 48.0
    assert abs((c[0] - 48.0f32) as f64) < 1e-4
    assert abs((c[m * n - 1] - 48.0f32) as f64) < 1e-4

    let s = sum_gpu(c)
    assert phase_metal_last_copy_fallback_count(0usize) == 0u64
    // 64 * 64 * 48.0 = 196608.0
    assert abs((s - 196608.0f32) as f64) < 1.0
    print_f64(c[0] as f64)
    print_f64(s as f64)
  }
}
"#;

    let ir = emit_stage3_ir(src, 3);
    assert!(ir.contains("@phase_metal_sgemm"));
    assert!(ir.contains("@phase_metal_reduce_sum_f32"));
    assert!(ir.contains("@phase_metal_shutdown"));

    let (code_san, out_san, err_san, _, _) = compile_and_run_stage3(src, true, 2, false);
    assert_eq!(code_san, 0, "sanitized Metal failed: {err_san}");
    assert_eq!(out_san.lines().collect::<Vec<_>>(), vec!["48", "196608"]);

    let (code_rel, out_rel, err_rel, bin_rel, _tmp) = compile_and_run_stage3(src, false, 3, true);
    assert_eq!(code_rel, 0, "release Metal failed: {err_rel}");
    assert_eq!(out_rel.lines().collect::<Vec<_>>(), vec!["48", "196608"]);

    let otool = Command::new("otool").args(["-L", bin_rel.to_str().unwrap()]).output().unwrap();
    let deps = String::from_utf8_lossy(&otool.stdout);
    assert!(deps.contains("Metal.framework"), "expected Metal.framework linkage:\n{deps}");
}

#[test]
fn test_stage3_egraph_opt_changes_ir_and_runs_cleanly() {
    let src = r#"
#fast_math
pub fn fma_and_shift(x: usize, a: f32, b: f32, c: f32) -> (usize, f32) {
  let s = x * 8usize + 0usize
  let y = a * b + c
  (s, y)
}

pub fn red_fma(xs: &[f64]) -> f64 {
  par reduce(+, 0.0) for i in 0..xs.len {
    xs[i] * 2.5 + 1.0
  }
}

pub fn main() {
  region r {
    let (s, y) = fma_and_shift(7usize, 2.0f32, 3.0f32, 4.5f32)
    assert s == 56usize
    assert abs((y - 10.5f32) as f64) < 1e-5
    let arr = alloc<f64>(4) in r
    arr[0] = 1.0
    arr[1] = 2.0
    arr[2] = 3.0
    arr[3] = 4.0
    let rf = red_fma(arr)
    assert abs(rf - 29.0) < 1e-10
    print_i64(s as i64)
    print_f64(rf)
  }
}
"#;
    let ir_opt0 = emit_stage3_ir(src, 0);
    let ir_opt3 = emit_stage3_ir(src, 3);
    assert!(!ir_opt0.contains("@llvm.fma.f32"), "opt0 should not force FMA");
    assert!(
        ir_opt3.contains("@llvm.fma.f32") && ir_opt3.contains("@llvm.fma.f64"),
        "expected e-graph Fma lowering in opt3 IR:\n{ir_opt3}"
    );
    assert!(
        ir_opt3.contains(" = shl i64 ") && ir_opt3.contains(", 3"),
        "expected e-graph ShiftLeft in opt3 IR:\n{ir_opt3}"
    );

    let (code_san, out_san, err_san, _, _) = compile_and_run_stage3(src, true, 3, false);
    assert_eq!(code_san, 0, "sanitized egraph test failed: {err_san}");
    assert_eq!(out_san.lines().collect::<Vec<_>>(), vec!["56", "29"]);

    let (code_rel, out_rel, err_rel, _, _) = compile_and_run_stage3(src, false, 3, true);
    assert_eq!(code_rel, 0, "release egraph test failed: {err_rel}");
    assert_eq!(out_rel.lines().collect::<Vec<_>>(), vec!["56", "29"]);
}

#[test]
fn test_stage3_gemm_signed_negative_dims_zero_iters() {
    let src = r#"
pub fn gemm_neg(a: &[f32], b: &[f32], c: &mut [f32], m: i64, n: i64, k: i64) {
  par for i in 0i64..m {
    for j in 0i64..n {
      let mut acc = 0.0f32
      for p in 0i64..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      c[i * n + j] = acc
    }
  }
}

pub fn main() {
  region r {
    let a = alloc<f32>(16) in r
    let b = alloc<f32>(16) in r
    let c = alloc<f32>(16) in r
    c[0] = 7.0f32
    gemm_neg(a, b, c, -5, -5, 4)
    assert c[0] == 7.0f32
    print_f64(c[0] as f64)
  }
}
"#;
    let (code_san, out_san, err_san, _, _) = compile_and_run_stage3(src, true, 3, false);
    assert_eq!(code_san, 0, "sanitized negative GEMM dims failed: {err_san}");
    assert_eq!(out_san.lines().collect::<Vec<_>>(), vec!["7"]);
}

#[test]
fn test_stage3_critic_tuple_shadowing_bounds_check_preserved() {
    let src = r#"
fn bad(s: &[f64]) -> f64 {
  let mut acc: f64 = 0.0
  for i in 0usize..s.len {
    let (i, _) = (999999usize, 0usize)
    acc = acc + s[i]
  }
  return acc
}
fn main() -> i32 {
  let tiny: [f64; 1] = [42.0]
  return bad(&tiny) as i32
}
"#;
    let (code, _, stderr, _, _) = compile_and_run_stage3(src, true, 3, false);
    assert!(
        code != 0 && stderr.contains("index out of bounds"),
        "tuple-destructured `i` shadowing inside `for` skipped bounds check! exit={code} stderr={stderr}"
    );
}

#[test]
fn test_stage5_unroll_simd_loop_metadata_and_tile_chunks() {
    let src = r#"
#unroll(4)
#simd(4)
pub fn dot_unroll_simd(a: &[f32], b: &[f32]) -> f32
  requires a.len == b.len
{
  let mut sum = 0.0f32
  for i in 0usize..a.len {
    sum = sum + a[i] * b[i]
  }
  return sum
}

#tile(30, 30)
pub fn saxpy_tiled(a: f32, x: &[f32], y: &mut [f32])
  requires x.len == y.len
{
  par for i in 0usize..y.len {
    y[i] = y[i] + a * x[i]
  }
}

#unroll(4)
#tile(30, 30)
pub fn sum_par_tiled(x: &[f64]) -> f64 {
  return par reduce(+, 0.0) for i in 0usize..x.len {
    x[i]
  }
}

pub fn main() {
  region r {
    let a = alloc<f32>(64) in r
    let b = alloc<f32>(64) in r
    let y = alloc<f32>(64) in r
    let d = alloc<f64>(64) in r
    for i in 0usize..64usize {
      a[i] = 2.0f32
      b[i] = 3.0f32
      y[i] = 1.0f32
      d[i] = 1.5
    }
    saxpy_tiled(2.0f32, a, y)
    let dt = dot_unroll_simd(a, y)
    let sm = sum_par_tiled(d)
    print_f64(dt as f64)
    print_f64(sm)
  }
}
"#;

    let ir = emit_stage3_ir(src, 3);
    assert!(
        ir.contains("!llvm.loop"),
        "expected !llvm.loop metadata in opt3 IR:\n{ir}"
    );
    assert!(
        ir.contains("\"llvm.loop.unroll.count\", i32 4"),
        "expected llvm.loop.unroll.count 4 in opt3 IR:\n{ir}"
    );
    assert!(
        ir.contains("\"llvm.loop.vectorize.width\", i32 4"),
        "expected llvm.loop.vectorize.width 4 in opt3 IR:\n{ir}"
    );
    assert!(
        ir.contains("\"llvm.loop.vectorize.enable\", i1 true"),
        "expected llvm.loop.vectorize.enable true in opt3 IR:\n{ir}"
    );
    assert!(
        ir.contains("call void @phase_par_for_ranges(i64 ") && ir.contains(", i64 30, ptr "),
        "expected #tile(30, 30) to set 30 GCD chunks in @phase_par_for_ranges:\n{ir}"
    );
    assert!(
        ir.contains("call double @phase_par_reduce_f64(i64 ") && ir.contains(", i64 30, double "),
        "expected #tile(30, 30) to set 30 GCD chunks in @phase_par_reduce_f64:\n{ir}"
    );

    let (code_san, out_san, err_san, _, _) = compile_and_run_stage3(src, true, 3, false);
    assert_eq!(code_san, 0, "sanitized stage5 unroll/simd/tile failed: {err_san}");
    assert_eq!(out_san.lines().collect::<Vec<_>>(), vec!["640", "96"]);

    let (code_rel, out_rel, err_rel, _, _) = compile_and_run_stage3(src, false, 3, false);
    assert_eq!(code_rel, 0, "release stage5 unroll/simd/tile failed: {err_rel}");
    assert_eq!(out_rel.lines().collect::<Vec<_>>(), vec!["640", "96"]);
}
