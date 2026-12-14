use std::path::PathBuf;
use std::process::Command;

use phase_codegen::{compile_to_executable, emit_llvm_ir, CompileOptions, Target};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn hir_check(src: &str) -> Result<(), Vec<String>> {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    check_program(&prog)
        .map(|_| ())
        .map_err(|diags| diags.into_iter().map(|d| d.code).collect())
}

fn compile_and_run(
    src: &str,
    sanitize: bool,
    opt_level: u8,
    extra_c: Option<(&str, &str)>,
    check_leaks: bool,
) -> (i32, String, String, String) {
    let toks = tokenize(0, src).expect("lex");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir");
    let ir = emit_llvm_ir(&prog, &hir, Target::NativeArm64, "adv_reg.ph").expect("emit_llvm_ir");

    let tmp = tempfile::tempdir().expect("tempdir");
    let mut c_files = Vec::new();
    if let Some((cname, csrc)) = extra_c {
        let rt_h = repo_root().join("runtime/phase_rt.h");
        std::fs::copy(&rt_h, tmp.path().join("phase_rt.h")).expect("copy phase_rt.h");
        let cpath = tmp.path().join(cname);
        std::fs::write(&cpath, csrc).expect("write c helper");
        c_files.push(cpath);
    }

    let bin = tmp.path().join("adv_bin");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        extra_c_sources: c_files,
        runtime_c_path: Some(repo_root().join("runtime/phase_rt.c")),
    };
    compile_to_executable(&ir, &opts, &bin).expect("compile_to_executable");

    let output = Command::new(&bin).output().expect("run adv_bin");
    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    let mut leaks_stdout = String::new();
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
        leaks_stdout = String::from_utf8_lossy(&leaks_out.stdout).to_string();
    }

    (code, stdout, stderr, leaks_stdout)
}

#[test]
fn regression_lin_wildcard_and_unused_expr_must_reject() {
    let r1 = hir_check("fn f() { let _ = qreg<2>() }");
    assert!(r1.is_err(), "wildcard `let _ = qreg<2>()` must not silently leak linear value");

    let r2 = hir_check("fn f() { qreg<2>()\n let _x = 1 }");
    assert!(r2.is_err(), "unused `qreg<2>()` expression must not silently leak linear value");

    let r3 = hir_check("fn f() { let (a, _) = (qreg<2>(), qreg<2>())\n let _r = measure_all(a) }");
    assert!(r3.is_err(), "tuple wildcard `(a, _)` must not silently leak linear value");
}

#[test]
fn regression_qbit_struct_field_and_index_no_cloning() {
    let r_field = hir_check(
        r#"
lin struct QPair { a: qbit, b: qbit }
fn f(p: QPair) -> (bool, bool) {
    let q1 = p.a
    let q2 = p.a
    drop(p)
    (measure(q1), measure(q2))
}
"#,
    );
    assert!(r_field.is_err(), "reading `p.a` twice must not clone a linear `qbit`");

    let r_idx = hir_check(
        r#"
fn f(q: qreg<2>) -> (bool, bool) {
    let q1 = q[0]
    let q2 = q[0]
    let _r = measure_all(q)
    (measure(q1), measure(q2))
}
"#,
    );
    assert!(r_idx.is_err(), "indexing `q[0]` twice as values must not clone a `qbit`");
}

#[test]
fn regression_lin_in_while_cond_and_wrapper_struct_must_reject() {
    let r_while = hir_check("fn f(q: qbit) { while measure(q) {} }");
    assert!(r_while.is_err(), "consuming `lin` in `while` condition must be rejected");

    let r_box = hir_check("struct Box<T> { v: T }\nfn f() { let b = Box(qreg<2>()) }");
    assert!(r_box.is_err(), "generic wrapper over `qreg<2>` must remain linear and reject leak");

    let r_fnbox = hir_check(
        "struct FnBox { f: fn() -> bool }\nfn f(q: qbit) { let g = || measure(q)\n let b = FnBox(g) }",
    );
    assert!(r_fnbox.is_err(), "wrapping `lin` closure in struct must not drop linear obligation");
}

#[test]
fn regression_valid_diverging_if_with_lin_must_accept() {
    let res = hir_check(
        r#"
fn f(q: qbit, flag: bool) -> bool {
    if flag {
        return measure(q)
    }
    measure(q)
}
"#,
    );
    assert!(res.is_ok(), "diverging `if` consuming `q` before `return` is sound: {res:?}");
}

#[test]
fn regression_region_escape_through_fn_struct_enum_closure_must_reject() {
    let r_fn = hir_check(
        r#"
fn id(x: &f64) -> &f64 { x }
fn bad() -> &f64 {
    region r {
        let a = alloc<f64>(4) in r
        id(&a[0])
    }
}
"#,
    );
    assert!(r_fn.is_err(), "region reference must not escape through helper fn");

    let r_struct = hir_check(
        r#"
struct RefBox { p: &f64 }
fn bad() -> RefBox {
    region r {
        let a = alloc<f64>(4) in r
        RefBox(&a[0])
    }
}
"#,
    );
    assert!(r_struct.is_err(), "region reference must not escape inside struct");

    let r_enum = hir_check(
        r#"
enum OptRef { None, Some(&f64) }
fn bad() -> OptRef {
    region r {
        let a = alloc<f64>(4) in r
        OptRef::Some(&a[0])
    }
}
"#,
    );
    assert!(r_enum.is_err(), "region reference must not escape inside enum");

    let r_closure = hir_check(
        r#"
fn bad() -> fn() -> f64 {
    region r {
        let a = alloc<f64>(4) in r
        || a[0]
    }
}
"#,
    );
    assert!(r_closure.is_err(), "closure capturing `&mut [f64]` from region `r` must not escape `r`");
}

#[test]
fn regression_par_for_mul_zero_nested_and_helper_call_must_reject() {
    let r_mul0 = hir_check(
        "fn f(a: &mut [f64], n: usize) { par for i in 0..n { a[i * 0] = 1.0 } }",
    );
    assert!(r_mul0.is_err(), "`a[i * 0]` is non-injective in `par for`");

    let r_nested = hir_check(
        "fn f(a: &mut [f64], n: usize) { par for i in 0..n { for j in 0..n { a[i + j] = 1.0 } } }",
    );
    assert!(r_nested.is_err(), "`a[i + j]` across nested loops races across `par for` iterations");

    let r_call = hir_check(
        r#"
fn set_elem(s: &mut [f64], idx: usize, v: f64) { s[idx] = v }
fn f(a: &mut [f64], n: usize) { par for i in 0..n { set_elem(a, 0usize, 1.0) } }
"#,
    );
    assert!(r_call.is_err(), "mutating `&mut [f64]` via helper call inside `par for` races");
}

#[test]
fn regression_no_alias_mut_slice_elem_user_fn() {
    let src = r#"
pub fn swap_bad(a: &mut f64, b: &mut f64) {
    let tmp = *a
    *a = *b
    *b = tmp + 1.0
}
pub fn main() {
    let mut arr = [10.0, 20.0, 30.0]
    let i: usize = 1usize
    let j: usize = 1usize
    swap_bad(&mut arr[i], &mut arr[j])
}
"#;
    // Either HIR rejects dynamic aliasing of two &mut borrows into a user fn,
    // or runtime traps, or `swap_bad` does not emit `noalias` on aliasing args.
    if hir_check(src).is_ok() {
        let (code, _, _, _) = compile_and_run(src, true, 1, None, false);
        assert_ne!(code, 0, "aliasing `&mut arr[i], &mut arr[j]` with i==j must trap or be rejected");
    }
}

#[test]
fn regression_closure_return_no_stack_use_after_return() {
    let src = r#"
fn make_adder(base: i64) -> fn(i64) -> i64 {
    |x| base + x
}
fn clobber_stack() -> i64 {
    let a = [111, 222, 333, 444, 555, 666, 777, 888]
    a[0] + a[7]
}
pub fn main() {
    let f = make_adder(100)
    let _c = clobber_stack()
    print_i64(f(23))
}
"#;
    let (code, stdout, stderr, _) = compile_and_run(src, false, 0, None, false);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stdout.trim(), "123", "returned closure suffered stack-use-after-return");
}

#[test]
fn regression_uncalled_aff_closure_and_enum_tensor_no_leaks() {
    let src_closure = r#"
fn make_leak() {
    let t = tensor<f64>[1024](1.0)
    let f = || drop(t)
}
fn clobber_stack() -> i64 {
    let a = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    a[0]
}
pub fn main() {
    make_leak()
    let _c = clobber_stack()
}
"#;
    let (code, _, stderr, leaks_out) = compile_and_run(src_closure, false, 0, None, true);
    assert_eq!(code, 0, "stderr: {stderr}");
    if std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1") {
        assert!(
            leaks_out.contains("0 leaks for 0 total leaked bytes"),
            "uncalled aff closure leaked tensor:\n{leaks_out}"
        );
    }

    let src_enum = r#"
enum BoxT { Empty, Has(tensor<f64>[1024]) }
fn make_drop() {
    let e = BoxT::Has(tensor<f64>[1024](1.0))
}
pub fn main() {
    make_drop()
}
"#;
    let (code, _, stderr, leaks_out) = compile_and_run(src_enum, false, 0, None, true);
    assert_eq!(code, 0, "stderr: {stderr}");
    if std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1") {
        assert!(
            leaks_out.contains("0 leaks for 0 total leaked bytes"),
            "enum holding tensor leaked:\n{leaks_out}"
        );
    }
}

#[test]
fn regression_shift_width_checked_before_narrowing() {
    let src = r#"
pub fn main() {
    let x: i8 = 1i8
    let sh: u16 = 256u16
    print_i64((x << sh) as i64)
}
"#;
    let (code, stdout, _, _) = compile_and_run(src, true, 1, None, false);
    assert_ne!(code, 0, "1i8 << 256u16 must trap instead of truncating 256 to 0 (stdout={stdout})");
}

#[test]
fn regression_c_ffi_non_multiple_of_8_structs_arm64() {
    let c_src = r#"
#include <stdint.h>
typedef struct { uint8_t a; } S1;
typedef struct { int32_t a; int32_t b; int32_t c; } S12;
S1 roundtrip_s1(S1 s) { S1 r = { (uint8_t)(s.a + 10) }; return r; }
S12 roundtrip_s12(S12 s) { S12 r = { s.a + 1, s.b + 2, s.c + 3 }; return r; }
"#;
    let ph_src = r#"
#repr(C)
copy struct S1 { a: u8 }
#repr(C)
copy struct S12 { a: i32, b: i32, c: i32 }
extern "C" {
    fn roundtrip_s1(s: S1) -> S1;
    fn roundtrip_s12(s: S12) -> S12;
}
pub fn main() {
    let s1 = roundtrip_s1(S1(5u8))
    print_i64(s1.a as i64)
    let s12 = roundtrip_s12(S12(10i32, 20i32, 30i32))
    print_i64((s12.a + s12.b + s12.c) as i64)
}
"#;
    let (code, stdout, stderr, _) =
        compile_and_run(ph_src, true, 1, Some(("ffi_small.c", c_src)), false);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stdout.lines().collect::<Vec<_>>(), vec!["15", "66"]);
}

#[test]
fn regression_r2_par_for_colliding_multi_write_must_reject() {
    let r_ww = hir_check(
        "fn f(c: &mut [f64], n: usize) { par for i in 0..n { c[i] = 1.0\n c[i + 1] = 2.0 } }",
    );
    assert!(r_ww.is_err(), "`c[i] = ...; c[i + 1] = ...` collides across iterations");

    let r_rw = hir_check(
        "fn f(c: &mut [f64], n: usize) { par for i in 0..n { c[i] = c[i + 1]\n c[i + 1] = 2.0 } }",
    );
    assert!(
        r_rw.is_err(),
        "`c[i] = c[i + 1]; c[i + 1] = 2.0` races across iterations"
    );

    let r_stride = hir_check(
        "fn f(c: &mut [f64], m: usize) { par for i in 0..m { for j in 0..4 { c[i * 4 + j] = 1.0 }\n c[(i + 1) * 4] = 2.0 } }",
    );
    assert!(
        r_stride.is_err(),
        "`c[i * 4 + j]` and `c[(i + 1) * 4]` collide at c[4]"
    );
}

#[test]
fn regression_r2_requires_add_sub_overflow_must_trap() {
    let src = r#"
fn bad(a: &[f64], x: usize, y: usize) -> usize
  requires a.len == x + y
{
    a.len
}
pub fn main() {
    let a = [1.0]
    let x: usize = 18446744073709551615usize
    let y: usize = 2usize
    print_i64(bad(&a, x, y) as i64)
}
"#;
    let (code, stdout, _, _) = compile_and_run(src, true, 1, None, false);
    assert_ne!(
        code, 0,
        "requires add overflow must trap instead of wrapping to 1 == a.len (stdout={stdout})"
    );
}

#[test]
fn regression_r2_copy_closure_with_captures_no_heap_leak() {
    let src = r#"
fn make_adder(base: i64) -> fn(i64) -> i64 {
    |x| base + x
}
pub fn main() {
    let f = make_adder(100)
    print_i64(f(23))
}
"#;
    let (code, stdout, stderr, leaks_out) = compile_and_run(src, false, 0, None, true);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stdout.trim(), "123");
    if std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1") {
        assert!(
            leaks_out.contains("0 leaks for 0 total leaked bytes"),
            "Copy closure capturing `base` leaked heap env:\n{leaks_out}"
        );
    }
}

#[test]
fn regression_r2_generic_fn_region_escape_must_reject() {
    let res = hir_check(
        r#"
fn id<T>(x: T) -> T { x }
fn bad() -> &f64 {
    region r {
        let a = alloc<f64>(4) in r
        id(&a[0])
    }
}
"#,
    );
    assert!(
        res.is_err(),
        "region reference must not escape through generic `fn id<T>(x: T) -> T`"
    );
}

