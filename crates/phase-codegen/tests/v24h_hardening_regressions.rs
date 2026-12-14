use std::path::Path;
use std::process::Command;

use phase_codegen::{
    CompileOptions, Target, compile_to_dylib, compile_to_executable, emit_llvm_ir_with_dylib,
    emit_llvm_ir_with_options,
};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn expect_hir_err(src: &str, needle: &str, label: &str) {
    let toks = tokenize(0, src).expect("tokenize");
    let prog = parse_program(&toks).expect("parse");
    let err = check_program(&prog).expect_err(&format!("{label}: expected HIR error"));
    let joined = err
        .iter()
        .map(|d| format!("{}: {}", d.code, d.message))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        joined.contains(needle),
        "{label}: expected diagnostic containing `{needle}`, got:\n{joined}"
    );
}

fn compile_and_run_opt(src: &str, opt_level: u8, sanitize: bool, name: &str) -> (String, String) {
    let toks = tokenize(0, src).expect("tokenize");
    let prog = parse_program(&toks).expect("parse");
    let hir = check_program(&prog).expect("hir check");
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

    let mut cmd = Command::new(&bin);
    if sanitize {
        cmd.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
    }
    let out = cmd.output().expect("run binary");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        out.status.success(),
        "{name} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (ir, stdout)
}

fn build_dylib(src: &str, sanitize: bool, name: &str, out_path: &Path) -> String {
    let toks = tokenize(0, src).expect("tokenize dylib");
    let prog = parse_program(&toks).expect("parse dylib");
    let hir = check_program(&prog).expect("hir check dylib");
    let ir = emit_llvm_ir_with_dylib(
        &prog,
        &hir,
        Target::NativeArm64,
        &format!("{name}.ph"),
        sanitize,
        if sanitize { 1 } else { 2 },
        true,
    )
    .expect("emit dylib ir");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level: if sanitize { 1 } else { 2 },
        sanitize,
        emit_obj: false,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_dylib(&ir, &opts, out_path).expect("compile_to_dylib");
    ir
}

#[test]
fn v24h_group1_soa_borrow_par_and_opaque_tensor_hir_rejections() {
    // [V22-1] Bare column slice ents.px must be region-tied and cannot escape region r
    expect_hir_err(
        r#"
soa table Ents { px: f32 }
fn main() -> i32 {
  let leaked = region r {
    let ents = Ents::new(4usize) in r
    ents.px
  }
  let _ = leaked.len
  0i32
}
"#,
        "region",
        "V22-1 region escape",
    );

    // [V22-2] Shadowing bypass + block-arg alias bypass + bare column vs &mut
    expect_hir_err(
        r#"
soa table Ents { px: f32 }
fn take_two(a: &mut [f32], b: &mut [f32]) {
  a[0usize] = 1.0f32
  b[0usize] = 2.0f32
}
fn main() -> i32 {
  region r {
    let mut ents = Ents::new(4usize) in r
    let a = &mut ents.px
    let _inner = {
      let ents = 123i32
      ents
    }
    let b = &mut ents.px
    take_two(a, b)
  }
  0i32
}
"#,
        "borrow",
        "V22-2 shadow bypass",
    );

    expect_hir_err(
        r#"
soa table Ents { px: f32 }
fn take_two(a: &mut [f32], b: &mut [f32]) {
  a[0usize] = 1.0f32
  b[0usize] = 2.0f32
}
fn main() -> i32 {
  region r {
    let mut ents = Ents::new(4usize) in r
    take_two({ &mut ents.px }, { &mut ents.px })
  }
  0i32
}
"#,
        "borrow",
        "V22-2 block-arg alias bypass",
    );

    expect_hir_err(
        r#"
soa table Ents { px: f32 }
fn use_both(a: &[f32], b: &mut [f32]) {
  b[0usize] = a[0usize] + 1.0f32
}
fn main() -> i32 {
  region r {
    let mut ents = Ents::new(4usize) in r
    let s = ents.px
    let m = &mut ents.px
    use_both(s, m)
  }
  0i32
}
"#,
        "borrow",
        "V22-2 bare column shared borrow vs &mut",
    );

    // [V22-3] let mut r = ro where ro: &Ents must reject &mut r.px
    expect_hir_err(
        r#"
soa table Ents { px: f32 }
fn bad(ro: &Ents) {
  let mut r = ro
  let m = &mut r.px
  m[0usize] = 1.0f32
}
fn main() -> i32 { 0i32 }
"#,
        "mut",
        "V22-3 immutable ref mut bypass",
    );

    // [NEW-V22-A] Lexical par_locals: outer mutation before inner shadow `let x = 1` must be caught as race
    expect_hir_err(
        r#"
fn bad(x: &mut [usize]) {
  par for i in 0usize..4usize {
    x[0usize] = i
    let x = 1usize
    let _ = x
  }
}
fn main() -> i32 { 0i32 }
"#,
        "E_PAR",
        "NEW-V22-A lexical par_locals shadow race",
    );

    // [NEW-V22-C] Uninhabited copy enum Void {} cannot be zeroable SoA POD
    expect_hir_err(
        r#"
copy enum Void {}
soa table Bad { v: Void }
fn main() -> i32 { 0i32 }
"#,
        "E_SOA_COLUMN_TYPE",
        "NEW-V22-C uninhabited enum SoA column",
    );

    // [V22-10] Unsupported generic soa table Foo<T> must be rejected cleanly in HIR
    expect_hir_err(
        r#"
soa table Gen<T> { x: T }
fn main() -> i32 { 0i32 }
"#,
        "generic",
        "V22-10 generic soa table",
    );

    // [V22-5] + [NEW-V22-F] Opaque packed tensor<t2> rejects dup / as_flat / as_flat_mut / index / reshape
    for (label, body, expected_diag) in [
        ("dup", "let _ = dup(w)", "E_NOT_DUP"),
        ("as_flat", "let _ = w.as_flat()", "opaque packed"),
        ("as_flat_mut", "let _ = w.as_flat_mut()", "opaque packed"),
        ("index", "let _ = w[0usize, 0usize]", "opaque packed"),
        ("reshape", "let _ = w.reshape(8usize, 2usize)", "opaque packed"),
    ] {
        let src = format!(
            r#"
fn main() -> i32 {{
  let mut w = tensor<t2>[4usize, 4usize](1u64)
  {body}
  0i32
}}
"#
        );
        expect_hir_err(&src, expected_diag, &format!("V22-5 opaque tensor<t2> {label}"));
    }

    // [V23-8] Double reference &(&tensor<f32>[4,4]) rejected cleanly
    expect_hir_err(
        r#"
fn bad(t: &tensor<f32>[4usize, 4usize]) -> i64 {
  qtt_compress_l1sh(&t, 4usize, 4usize, 1e-3f64)
}
fn main() -> i32 { 0i32 }
"#,
        "E_TYPE_MISMATCH",
        "V23-8 double-ref qtt_compress_l1sh",
    );
}

#[test]
fn v24h_group1_and_group2_live_runtime_regressions() {
    // [NEW-V22-H] --sanitize --opt-level 0 + [V23-8] empty slice -> -4 + 4294967296i64 range check
    // + [NEW-V23-EG-1] field read across loop write returns 32 (NOT 0!)
    let src = r#"
struct S { x: i64 }

fn read_across_loop_write() -> i64 {
  let mut s = S(10i64)
  let a = s.x
  for _i in 0usize..1usize {
    s.x = 42i64
  }
  let b = s.x
  b - a
}

fn main() -> i32 {
  let diff = read_across_loop_write()
  region reg {
    let empty = alloc<f32>(0usize) in reg
    let qh = qtt_compress_l1sh(&empty, 8usize, 8usize, 1e-3f64)
    let mut q = alloc<f32>(16usize) in reg
    q[0usize] = -1.0f32
    q[1usize] = 2.0f32
    q[4usize] = 2.0f32
    q[5usize] = -1.0f32
    let mut out = alloc<i32>(4usize) in reg
    let bad_mode: i64 = 4294967296i64
    let e_bad = sb_solve_qubo_mode(&q, &mut out, 4usize, 16usize, 8usize, 6usize, bad_mode, 1u64)
    let b_bad = sb_last_backend()
    let anon_rows = tensor<t2>[32usize, 32usize](9u64).rows()
    let live_a = bitnet_live_allocs()
    let live_b = bitnet_live_bytes()
    if anon_rows != 32usize || live_a != 0i64 || live_b != 0i64 {
      return 2i32
    }
    print_i64(diff)
    print_str("|")
    print_i64(qh)
    print_str("|")
    print_f64(e_bad)
    print_str("|")
    print_i64(b_bad as i64)
    print_str("\n")
  }
  0i32
}
"#;
    let (_ir_o2, out_o2) = compile_and_run_opt(src, 2, false, "v24h_g1_g2_o2");
    assert!(
        out_o2.contains("32") && out_o2.contains("-4") && out_o2.contains("-1"),
        "Expected diff=32, qh=-4, b_bad=-1 under -O2; got:\n{out_o2}"
    );
    let (_ir_san0, out_san0) = compile_and_run_opt(src, 0, true, "v24h_g1_g2_san_o0");
    assert!(
        out_san0.contains("32") && out_san0.contains("-4") && out_san0.contains("-1"),
        "Expected diff=32, qh=-4, b_bad=-1 under --sanitize -O0; got:\n{out_san0}"
    );
}

#[test]
fn v24h_group3_split_brain_aba_swap_nested_enum_and_tensor_dim_abi() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. [V23-1] Host + --dylib plugin share a single QTT runtime handle table (host_v == plug_v)
    let plug_qtt_src = r#"
struct Shared { qtt_h: i64, plug_v: f32 }
pub fn phase_plugin_step(s: &mut Shared, _dt: f32, _tick: u64) {
  s.plug_v = qtt_eval_voxel(s.qtt_h, 0usize, 0usize, 0usize, 0usize)
}
"#;
    let plug_qtt_path = tmp.path().join("plug_qtt.dylib");
    build_dylib(plug_qtt_src, true, "v24h_plug_qtt", &plug_qtt_path);

    let host_qtt_src = format!(
        r#"
struct Shared {{ qtt_h: i64, plug_v: f32 }}
fn main() -> i32 {{
  let qh = qtt_compress_l1sh(8usize, 8usize, 1e-3f64)
  let host_v = qtt_eval_voxel(qh, 0usize, 0usize, 0usize, 0usize) as f64
  let mut s = Shared(qh, -999.0f32)
  let hr = hot_reload_open("{}", &s)
  let rc = hot_reload_step(hr, &mut s, 0.016f32, 1u64)
  let _ = hot_reload_close(hr)
  let _ = qtt_free(qh)
  let pv = s.plug_v as f64
  let diff = if host_v >= pv {{ host_v - pv }} else {{ pv - host_v }}
  if hr <= 0i64 || rc != 0i32 || diff > 0.000001 {{
    return 1i32
  }}
  print_f64(diff)
  print_str("\n")
  0i32
}}
"#,
        plug_qtt_path.display()
    );
    let (_ir_q, out_q) = compile_and_run_opt(&host_qtt_src, 1, true, "v24h_host_qtt");
    assert!(out_q.trim().starts_with('0'), "Unexpected host/plug QTT diff: {out_q}");

    // 2. [V23-3] Hot-reload swap + [V23-4] Nested enum offset (+8) + static tensor dim [2,2] vs [100,100] ABI
    let p_a1 = tmp.path().join("aba_a.dylib");
    let p_b = tmp.path().join("aba_b.dylib");
    let p_bad_dim = tmp.path().join("bad_dim.dylib");

    let mk_plug = |v: i64| {
        format!(
            r#"
struct W {{ val: i64 }}
pub fn phase_plugin_step(w: &mut W, _dt: f32, _tick: u64) {{
  w.val = {v}i64
}}
"#
        )
    };
    build_dylib(&mk_plug(100), true, "v24h_aba_100", &p_a1);
    build_dylib(&mk_plug(200), true, "v24h_aba_200", &p_b);

    let bad_dim_plug = r#"
struct TD { t: tensor<f32>[100usize, 100usize] }
pub fn phase_plugin_step(_d: &mut TD, _dt: f32, _tick: u64) {}
"#;
    let _bad_dim_ir = build_dylib(bad_dim_plug, false, "v24h_bad_dim", &p_bad_dim);

    // [V23-4] Nested enum reflection payload offset must include +8 header offset
    let enum_src = r#"
enum State { Idle, Active(i64, i64) }
struct WorldEnum { pad0: i64, pad1: i64, st: State }
pub fn phase_plugin_step(_w: &mut WorldEnum, _dt: f32, _tick: u64) {}
"#;
    let enum_ir = build_dylib(enum_src, false, "v24h_enum_abi", &tmp.path().join("enum_abi.dylib"));
    assert!(
        enum_ir.contains("WorldEnum.st::V1:Active.0") && enum_ir.contains("i32 24"),
        "expected nested enum payload field 0 at byte offset 16 + 8 = 24 in reflection IR"
    );

    // Test static tensor dim mismatch rejection at runtime
    let host_dim_src = format!(
        r#"
struct TD {{ t: tensor<f32>[2usize, 2usize] }}
fn main() -> i32 {{
  region r {{
    let d = TD(tensor<f32>[2usize, 2usize](1.5f32))
    let hr = hot_reload_open("{}", &d)
    print_i64(hr)
    print_str("\n")
    if hr >= 0i64 {{ return 1i32 }}
  }}
  0i32
}}
"#,
        p_bad_dim.display()
    );
    let (_ir_d, out_d) = compile_and_run_opt(&host_dim_src, 1, false, "v24h_host_dim");
    assert_eq!(out_d.trim(), "-14", "expected ABI mismatch -14, got {out_d}");

    let host_ab_src = format!(
        r#"
struct W {{ val: i64 }}
fn main() -> i32 {{
  let mut w = W(0i64)
  let hr = hot_reload_open("{}", &w)
  let _ = hot_reload_step(hr, &mut w, 0.016f32, 1u64)
  let v1 = w.val
  let sw = hot_reload_swap(hr, "{}")
  let _ = hot_reload_step(hr, &mut w, 0.016f32, 2u64)
  let v2 = w.val
  let _ = hot_reload_close(hr)
  if hr <= 0i64 || sw != 0i32 || v1 != 100i64 || v2 != 200i64 {{
    return 1i32
  }}
  0i32
}}
"#,
        p_a1.display(),
        p_b.display()
    );
    let _ = compile_and_run_opt(&host_ab_src, 1, true, "v24h_host_ab");
}

#[test]
fn v24h_post_review_adversarial_regressions() {
    // 1. Popped block-local borrow escape (`{ let t = &mut ents.px; t }`)
    expect_hir_err(
        r#"
soa table Entities { px: f32, py: f32 }
fn alias_two(a: &mut [f32], b: &mut [f32]) -> i64 { a[0usize] = 10.0f32; b[0usize] = 20.0f32; a[0usize] as i64 }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(8usize) in r
    let _ = alias_two(&mut ents.px, { let t = &mut ents.px; t })
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
        "post-review popped block-local borrow in call arg",
    );
    expect_hir_err(
        r#"
soa table Entities { px: f32, py: f32 }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(8usize) in r
    let r1 = { let t = &mut ents.px; t }
    ents.px[0usize] = 99.0f32
    r1[0usize] = 77.0f32
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
        "post-review popped block-local borrow bound to outer let",
    );

    // 2. Tuple destructuring borrow escape (`let pair = (...); let (a, _b) = pair;`)
    expect_hir_err(
        r#"
soa table Entities { px: f32, py: f32 }
fn alias_two(a: &mut [f32], b: &mut [f32]) -> i64 { a[0usize] = 10.0f32; b[0usize] = 20.0f32; a[0usize] as i64 }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(8usize) in r
    let pair = (&mut ents.px, &mut ents.py)
    let (a, _b) = pair
    let _ = alias_two(a, &mut ents.px)
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
        "post-review tuple destructure borrow escape",
    );

    // 3. Struct wrapper & Enum match borrow escape
    expect_hir_err(
        r#"
soa table Entities { px: f32, py: f32 }
struct Wrap { p: &mut [f32] }
fn alias_two(a: &mut [f32], b: &mut [f32]) -> i64 { a[0usize] = 10.0f32; b[0usize] = 20.0f32; a[0usize] as i64 }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(8usize) in r
    let w = Wrap(&mut ents.px)
    let _ = alias_two(w.p, &mut ents.px)
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
        "post-review struct wrapper borrow escape",
    );
    expect_hir_err(
        r#"
soa table Entities { px: f32, py: f32 }
enum OptRef { Some(&mut [f32]), None }
fn alias_two(a: &mut [f32], b: &mut [f32]) -> i64 { a[0usize] = 10.0f32; b[0usize] = 20.0f32; a[0usize] as i64 }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(8usize) in r
    let o = OptRef::Some(&mut ents.px)
    match o {
      OptRef::Some(p) => { let _ = alias_two(p, &mut ents.px) }
      OptRef::None => {}
    }
  }
  0i32
}
"#,
        "E_BORROW_ALIAS",
        "post-review enum match borrow escape",
    );

    // Legitimate disjoint struct field borrows MUST still compile cleanly (no false positive!)
    {
        let ok_src = r#"
soa table Entities { px: f32, py: f32 }
struct Pair { a: &mut [f32], b: &mut [f32] }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(8usize) in r
    let mut w = Pair(&mut ents.px, &mut ents.py)
    w.a[0usize] = 1.0f32
    w.b[0usize] = 2.0f32
  }
  0i32
}
"#;
        let tokens = phase_lexer::tokenize(0, ok_src).expect("tokenize");
        let prog = phase_parser::parse_program(&tokens).expect("parse");
        phase_hir::check_program(&prog).expect("disjoint Pair(&mut ents.px, &mut ents.py) must pass");
    }

    // 4. `par for` loop variable shadowing (both write and read!)
    expect_hir_err(
        r#"
soa table Entities { px: f32 }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(64usize) in r
    par for i in 0usize..64usize {
      let i = 0usize
      ents.px[i] = ents.px[i] + 1.0f32
    }
  }
  0i32
}
"#,
        "E_PAR_ALIAS",
        "post-review par for write with shadowed loop var",
    );
    expect_hir_err(
        r#"
soa table Entities { px: f32, py: f32 }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(64usize) in r
    par for i in 0usize..64usize {
      ents.px[i] = 1.0f32
      let i = 0usize
      ents.py[0usize] = ents.px[i]
    }
  }
  0i32
}
"#,
        "E_PAR_ALIAS",
        "post-review par for read with shadowed loop var",
    );

    // 5. Reassigned outer and conditional in-loop alias in `par for`
    expect_hir_err(
        r#"
soa table Entities { px: f32, py: f32 }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(64usize) in r
    let mut s = ents.py
    s = ents.px
    par for i in 0usize..64usize {
      ents.px[i] = s[(i + 1usize) % 64usize] + 1.0f32
    }
  }
  0i32
}
"#,
        "E_PAR_ALIAS",
        "post-review par for reassigned outer alias",
    );
    expect_hir_err(
        r#"
soa table Entities { px: f32, py: f32 }
fn main() -> i32 {
  region r {
    let mut ents = Entities::new(64usize) in r
    par for i in 0usize..64usize {
      let mut s = ents.py
      if i >= 0usize {
        s = ents.px
      }
      ents.px[i] = s[(i + 1usize) % 64usize] + 1.0f32
    }
  }
  0i32
}
"#,
        "E_PAR_ALIAS",
        "post-review par for conditionally reassigned inner alias",
    );

    // 6. Type-alias static tensor dimensions preserved in ABI reflection
    let tmp = tempfile::tempdir().expect("tempdir");
    let alias_plug_100 = r#"
type Mat = tensor<f32>[100usize, 100usize]
struct TD { m: Mat }
pub fn phase_plugin_step(_d: &mut TD, _dt: f32, _tick: u64) {}
"#;
    let p_alias_100 = tmp.path().join("alias_100.dylib");
    let _ = build_dylib(alias_plug_100, false, "v24h_alias_100", &p_alias_100);
    let host_alias_2 = format!(
        r#"
type Mat = tensor<f32>[2usize, 2usize]
struct TD {{ m: Mat }}
fn main() -> i32 {{
  region r {{
    let d = TD(tensor<f32>[2usize, 2usize](1.0f32))
    let hr = hot_reload_open("{}", &d)
    print_i64(hr)
    print_str("\n")
    if hr >= 0i64 {{ return 1i32 }}
  }}
  0i32
}}
"#,
        p_alias_100.display()
    );
    let (_ir_a, out_a) = compile_and_run_opt(&host_alias_2, 1, false, "v24h_host_alias_dim");
    assert_eq!(
        out_a.trim(),
        "-14",
        "type-aliased static tensor extent mismatch [2,2] vs [100,100] must fail ABI check with -14, got {out_a}"
    );
}
