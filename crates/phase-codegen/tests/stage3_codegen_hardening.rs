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

fn compile_and_check_both(name: &str, src: &str, expected_stdout: &str) {
    for &(sanitize, opt_level, check_leaks) in &[
        (true, 1u8, false),
        (false, 2u8, true),
        (false, 3u8, true),
    ] {
        let toks = tokenize(0, src).expect("lex");
        let prog = parse_program(&toks).expect("parse");
        let hir = check_program(&prog).unwrap_or_else(|errs| {
            panic!("[{name}] HIR errors: {errs:?}");
        });
        let ir = emit_llvm_ir_with_options(
            &prog,
            &hir,
            Target::NativeArm64,
            "hardening.ph",
            sanitize,
            opt_level,
        )
        .unwrap_or_else(|e| panic!("[{name}] codegen failed (san={sanitize} opt={opt_level}): {e:?}"));

        let tmp = tempfile::tempdir().expect("tempdir");
        let bin = tmp.path().join("h_bin");
        let opts = CompileOptions {
            target: Target::NativeArm64,
            opt_level,
            sanitize,
            emit_obj: false,
            extra_c_sources: vec![],
            runtime_c_path: Some(repo_root().join("runtime/phase_rt.c")),
        };
        compile_to_executable(&ir, &opts, &bin).unwrap_or_else(|e| {
            panic!("[{name}] clang failed (san={sanitize} opt={opt_level}): {e:?}\nIR:\n{ir}")
        });

        let out = Command::new(&bin).output().expect("run binary");
        let code = out.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        assert_eq!(
            code, 0,
            "[{name}] non-zero exit {code} (san={sanitize} opt={opt_level})\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert_eq!(
            stdout.trim(),
            expected_stdout.trim(),
            "[{name}] stdout mismatch (san={sanitize} opt={opt_level})"
        );

        if check_leaks && std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1") {
            let leaks_out = Command::new("leaks")
                .arg("--atExit")
                .arg("--")
                .arg(&bin)
                .output()
                .expect("run leaks");
            assert!(
                leaks_out.status.success(),
                "[{name}] leaks --atExit failed (opt={opt_level}):\n{}\n{}",
                String::from_utf8_lossy(&leaks_out.stdout),
                String::from_utf8_lossy(&leaks_out.stderr)
            );
            let leaks_stdout = String::from_utf8_lossy(&leaks_out.stdout);
            assert!(
                leaks_stdout.contains("0 leaks for 0 total leaked bytes"),
                "[{name}] memory leak detected (opt={opt_level}):\n{leaks_stdout}"
            );
        }
    }
}

#[test]
fn test_b1_enum_alignment_and_alloc_stride() {
    let src = r#"
enum Opt {
    Some(i64),
    None,
}

enum Mixed {
    Pair(i32, i64),
    Tag(i64),
    Zero,
}

fn check_opt(o: Opt) -> i64 {
    match o {
        Opt::Some(v) => v,
        Opt::None => -1,
    }
}

pub fn main() {
    let mut sum: i64 = 0
    sum += check_opt(Opt::Some(41))
    sum += check_opt(Opt::None)
    region r {
        let arr = alloc<Opt>(4) in r
        arr[0] = Opt::Some(10)
        arr[1] = Opt::None
        arr[2] = Opt::Some(20)
        arr[3] = Opt::Some(30)
        sum += check_opt(arr[0]) + check_opt(arr[1]) + check_opt(arr[2]) + check_opt(arr[3])

        let marr = alloc<Mixed>(3) in r
        marr[0] = Mixed::Pair(3i32, 100)
        marr[1] = Mixed::Tag(200)
        marr[2] = Mixed::Zero
        let m0 = match marr[0] {
            Mixed::Pair(a, b) => (a as i64) + b,
            Mixed::Tag(v) => v,
            Mixed::Zero => 0,
        }
        let m1 = match marr[1] {
            Mixed::Pair(a, b) => (a as i64) + b,
            Mixed::Tag(v) => v,
            Mixed::Zero => 0,
        }
        let m2 = match marr[2] {
            Mixed::Pair(a, b) => (a as i64) + b,
            Mixed::Tag(v) => v,
            Mixed::Zero => 0,
        }
        sum += m0 + m1 + m2
    }
    print_i64(sum)
}
"#;
    // 41 + (-1) + (10 + (-1) + 20 + 30) + (103 + 200 + 0) = 40 + 59 + 303 = 402
    compile_and_check_both("B1_enum_align", src, "402");
}

#[test]
fn test_b2_nested_match_subpatterns() {
    let src = r#"
enum Opt {
    Some(i64),
    None,
}

enum Nest {
    Wrap(Opt, i64),
    Empty,
}

fn eval_opt(o: Opt) -> i64 {
    match o {
        Opt::Some(0) => 10,
        Opt::Some(x) => x,
        Opt::None => 0,
    }
}

fn eval_nest(n: Nest) -> i64 {
    match n {
        Nest::Wrap(Opt::Some(0), k) => 1000 + k,
        Nest::Wrap(Opt::Some(v), 2) => 500 + v,
        Nest::Wrap(Opt::None, k) => 200 + k,
        Nest::Wrap(Opt::Some(v), k) => v + k,
        Nest::Empty => -9,
    }
}

pub fn main() {
    let a = eval_opt(Opt::Some(42))
    let b = eval_opt(Opt::Some(0))
    let c = eval_nest(Nest::Wrap(Opt::Some(42), 2))
    let d = eval_nest(Nest::Wrap(Opt::Some(7), 9))
    let e = match (1, 2) {
        (1, 0) => 999,
        (1, x) => x * 10,
        _ => 0,
    }
    print_i64(a + b + c + d + e)
}
"#;
    // 42 + 10 + 542 + 16 + 20 = 630
    compile_and_check_both("B2_nested_match", src, "630");
}

#[test]
fn test_b3_partial_move_reassignment_no_leak() {
    let src = r#"
struct Pair {
    a: tensor<f64>[20],
    b: tensor<f64>[20],
}

fn mk(v: f64) -> tensor<f64>[20] {
    tensor<f64>[20](v)
}

pub fn main() {
    let mut p = Pair(mk(1.0), mk(2.0))
    let x = p.a
    let xv = x[0]
    drop(x)
    p = Pair(mk(3.0), mk(4.0))
    let sum = xv + p.a[0] + p.b[0]
    print_i64(sum as i64)
}
"#;
    compile_and_check_both("B3_partial_move_reassign", src, "8");
}

#[test]
fn test_b4_self_assignment_no_uaf() {
    let src = r#"
struct Wrap {
    t: tensor<f64>[20],
}

fn mk(v: f64) -> tensor<f64>[20] {
    tensor<f64>[20](v)
}

pub fn main() {
    let mut t = mk(42.0)
    t = t
    let mut w = Wrap(mk(8.0))
    w = w
    print_i64((t[0] + w.t[0]) as i64)
}
"#;
    compile_and_check_both("B4_self_assign", src, "50");
}

#[test]
fn test_b5_array_element_overwrite_no_leak() {
    let src = r#"
fn mk(v: f64) -> tensor<f64>[20] {
    tensor<f64>[20](v)
}

pub fn main() {
    let mut a = [mk(1.0), mk(2.0)]
    a[0] = mk(3.0)
    a[1] = mk(4.0)
    print_i64((a[0][0] + a[1][0]) as i64)
}
"#;
    compile_and_check_both("B5_array_elem_overwrite", src, "7");
}

#[test]
fn test_b6_match_wildcard_drop_no_leak() {
    let src = r#"
enum BoxT {
    Has(tensor<f64>[20]),
    Empty,
}

fn mk(v: f64) -> tensor<f64>[20] {
    tensor<f64>[20](v)
}

pub fn main() {
    let b1 = BoxT::Has(mk(9.0))
    let r1 = match b1 {
        BoxT::Empty => 0,
        _ => 1,
    }
    let b2 = BoxT::Has(mk(11.0))
    let r2 = match b2 {
        BoxT::Has(_) => 2,
        BoxT::Empty => 0,
    }
    print_i64(r1 + r2)
}
"#;
    compile_and_check_both("B6_match_wildcard_drop", src, "3");
}

#[test]
fn test_b7_else_if_no_double_free() {
    let src = r#"
fn mk(v: f64) -> tensor<f64>[20] {
    tensor<f64>[20](v)
}

fn pick(c1: bool, c2: bool) -> tensor<f64>[20] {
    let t = if c1 {
        mk(1.0)
    } else if c2 {
        mk(2.0)
    } else {
        mk(3.0)
    }
    t
}

pub fn main() {
    let a = pick(false, true)
    let b = pick(false, false)
    let c = pick(true, false)
    print_i64((a[0] + b[0] + c[0]) as i64)
}
"#;
    compile_and_check_both("B7_else_if_double_free", src, "6");
}

#[test]
fn test_b8_uninit_drop_flag_else_if_no_sigtrap() {
    let src = r#"
fn mk(v: f64) -> tensor<f64>[20] {
    tensor<f64>[20](v)
}

pub fn main() {
    let x = if true {
        10
    } else if mk(2.0)[0] > 0.0 {
        20
    } else {
        30
    }
    let y = if false {
        1
    } else if mk(2.0)[0] > 0.0 {
        2
    } else {
        3
    }
    print_i64(x + y)
}
"#;
    compile_and_check_both("B8_else_if_drop_flag", src, "12");
}

#[test]
fn test_b9_short_circuit_and_or_drop_flag_no_sigtrap() {
    let src = r#"
fn mk(v: f64) -> tensor<f64>[20] {
    tensor<f64>[20](v)
}

pub fn main() {
    let ok1 = false && (mk(2.0)[0] > 0.0)
    let ok2 = true || (mk(3.0)[0] > 0.0)
    let ok3 = true && (mk(4.0)[0] > 0.0)
    let ok4 = false || (mk(5.0)[0] > 0.0)
    let mut sum = 0
    if ok1 { sum += 1 }
    if ok2 { sum += 2 }
    if ok3 { sum += 4 }
    if ok4 { sum += 8 }
    print_i64(sum)
}
"#;
    compile_and_check_both("B9_short_circuit_drop_flag", src, "14");
}

#[test]
fn test_b10a_while_cond_temp_no_leak() {
    let src = r#"
fn mk(v: f64) -> tensor<f64>[20] {
    tensor<f64>[20](v)
}

pub fn main() {
    let mut i = 0
    while i < 5 && (mk(2.0)[0] > 0.0) {
        i += 1
    }
    print_i64(i)
}
"#;
    compile_and_check_both("B10a_while_cond_leak", src, "5");
}

#[test]
fn test_b10b_dup_enum_deep_copy_no_uaf() {
    let src = r#"
enum BoxT {
    Has(tensor<f64>[20]),
    Empty,
}

fn mk(v: f64) -> tensor<f64>[20] {
    tensor<f64>[20](v)
}

fn unwrap_val(b: BoxT) -> f64 {
    match b {
        BoxT::Has(t) => t[0],
        BoxT::Empty => 0.0,
    }
}

pub fn main() {
    let b1 = BoxT::Has(mk(7.0))
    let mut s2 = 0.0
    region r {
        let b2 = dup(b1)
        let b3 = dup(BoxT::Empty)
        s2 = unwrap_val(b2) + unwrap_val(b3)
    }
    let s1 = unwrap_val(b1)
    print_i64((s1 + s2) as i64)
}
"#;
    compile_and_check_both("B10b_dup_enum", src, "14");
}

#[test]
fn test_b10c_forbid_moving_aff_out_of_indexed_array() {
    let src = r#"
fn mk_arr() -> [tensor<f64>[4]; 2] {
    [tensor<f64>[4](1.0), tensor<f64>[4](2.0)]
}

pub fn main() {
    let t = mk_arr()[0]
    print_f64(t[0])
}
"#;
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir_res = check_program(&prog);
    assert!(
        hir_res.is_err(),
        "expected HIR E_USE_AFTER_MOVE when moving affine Tensor out of indexed array"
    );
    let errs = hir_res.unwrap_err();
    assert!(
        errs.iter().any(|e| e.code == "E_USE_AFTER_MOVE"),
        "expected E_USE_AFTER_MOVE diagnostic, got {errs:?}"
    );
}
