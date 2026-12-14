use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn phasec_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_phasec"))
}

fn run_check(src: &str, dir: &Path, name: &str) -> (bool, String) {
    let p = dir.join(name);
    fs::write(&p, src).expect("write test .ph");
    let out = Command::new(phasec_bin())
        .args(["check", p.to_str().unwrap()])
        .output()
        .expect("run phasec check");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), combined)
}

fn build_and_run_in_dir(
    ph_path: &Path,
    build_dir: &Path,
    run_cwd: &Path,
    stem: &str,
) -> (String, String) {
    let bin = phasec_bin();
    let mut outs = Vec::new();
    for (tag, sanitize) in [("rel", false), ("asan", true)] {
        let exe = build_dir.join(format!("{stem}_{tag}"));
        let mut cmd = Command::new(&bin);
        cmd.arg("build");
        if sanitize {
            cmd.arg("--sanitize");
        } else {
            cmd.args(["--opt-level", "3"]);
        }
        cmd.args([ph_path.to_str().unwrap(), "-o", exe.to_str().unwrap()]);
        let b = cmd.output().expect("phasec build");
        assert!(
            b.status.success(),
            "{stem} {tag} build failed:\nstdout:{}\nstderr:{}",
            String::from_utf8_lossy(&b.stdout),
            String::from_utf8_lossy(&b.stderr)
        );

        let mut run = Command::new(&exe);
        run.current_dir(run_cwd);
        if sanitize {
            run.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
        }
        let r = run.output().expect("run compiled phase binary");
        assert!(
            r.status.success(),
            "{stem} {tag} run failed (rc={:?}):\nstdout:{}\nstderr:{}",
            r.status.code(),
            String::from_utf8_lossy(&r.stdout),
            String::from_utf8_lossy(&r.stderr)
        );
        outs.push(String::from_utf8_lossy(&r.stdout).into_owned());
    }
    (outs.remove(0), outs.remove(0))
}

fn extract_metric_f64(stdout: &str, key: &str, occurrence: usize) -> f64 {
    let lines: Vec<&str> = stdout.lines().collect();
    let mut seen = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        if line.trim() == key {
            if seen == occurrence {
                let val_str = lines
                    .get(idx + 1)
                    .unwrap_or_else(|| panic!("missing value line after `{key}`"))
                    .trim();
                return val_str.parse::<f64>().unwrap_or_else(|e| {
                    panic!("failed to parse f64 after `{key}` (`{val_str}`): {e}")
                });
            }
            seen += 1;
        }
    }
    panic!("metric `{key}` occurrence {occurrence} not found in:\n{stdout}");
}

#[test]
fn test_v27_part1_numeric_literal_suffix_and_range_validation() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Unrecognized numeric literal suffixes MUST fail with [E_INVALID_LITERAL_SUFFIX]
    let bad_suffix_cases = [
        ("int_foo.ph", "pub fn main() -> i32 { let _x = 42foo; 0i32 }\n"),
        (
            "bin_f32.ph",
            "pub fn main() -> i32 { let _x = 0b101f32; 0i32 }\n",
        ),
        (
            "flt_foo.ph",
            "pub fn main() -> i32 { let _x = 1.5foo; 0i32 }\n",
        ),
        (
            "flt_i32.ph",
            "pub fn main() -> i32 { let _x = 1.5i32; 0i32 }\n",
        ),
        (
            "exp_bar.ph",
            "pub fn main() -> i32 { let _x = 1.5e2bar; 0i32 }\n",
        ),
        (
            "neg_foo.ph",
            "pub fn main() -> i32 { let _x = -42foo; 0i32 }\n",
        ),
        (
            "hex_bad.ph",
            "pub fn main() -> i32 { let _x = 0x10zzz; 0i32 }\n",
        ),
        (
            "pat_foo.ph",
            "pub fn main() -> i32 { let x: i64 = 1; match x { 42foo => 1i32, _ => 0i32 } }\n",
        ),
        (
            "qreg_foo.ph",
            "fn f(q: qreg<4foo>) -> qreg<4> { q }\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "tensor_dim_foo.ph",
            "fn f(t: tensor<f32>[4foo]) -> i32 { 0i32 }\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "mps_dim_foo.ph",
            "fn f(m: mps<f32>[4foo; 8bar]) -> i32 { 0i32 }\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "arr_len_expr_foo.ph",
            "fn f(a: [i32; 1 + 2foo]) -> i32 { 0i32 }\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "arr_len_flt_foo.ph",
            "fn f(a: [i32; 1.5foo]) -> i32 { 0i32 }\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "slice_len_expr_foo.ph",
            "fn f(a: &[i32; 1 + 2foo]) -> i32 { 0i32 }\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "type_alias_arr_foo.ph",
            "type Bad = [i32; 1 + 2foo]\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "struct_field_arr_foo.ph",
            "struct S { a: [i32; 1 + 2foo] }\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "attr_expr_foo.ph",
            "#tile(1 + 2foo, 4)\npub fn main() -> i32 { 0i32 }\n",
        ),
    ];
    for (name, src) in bad_suffix_cases {
        let (ok, out) = run_check(src, tmp.path(), name);
        assert!(!ok, "{name} must fail phasec check:\n{out}");
        assert!(
            out.contains("E_INVALID_LITERAL_SUFFIX"),
            "{name} expected [E_INVALID_LITERAL_SUFFIX], got:\n{out}"
        );
    }

    // 2. Out-of-range integer literals MUST fail with [E_INT_LITERAL_OVERFLOW]
    let overflow_cases = [
        (
            "ovf_i8_big.ph",
            "pub fn main() -> i32 { let _x: i8 = 999999i8; 0i32 }\n",
        ),
        (
            "ovf_i8_pos128.ph",
            "pub fn main() -> i32 { let _x: i8 = 128i8; 0i32 }\n",
        ),
        (
            "ovf_i8_neg129.ph",
            "pub fn main() -> i32 { let _x: i8 = -129i8; 0i32 }\n",
        ),
        (
            "ovf_u8_256.ph",
            "pub fn main() -> i32 { let _x: u8 = 256u8; 0i32 }\n",
        ),
        (
            "ovf_i16_pos.ph",
            "pub fn main() -> i32 { let _x: i16 = 32768i16; 0i32 }\n",
        ),
        (
            "ovf_i16_neg.ph",
            "pub fn main() -> i32 { let _x: i16 = -32769i16; 0i32 }\n",
        ),
        (
            "ovf_u16.ph",
            "pub fn main() -> i32 { let _x: u16 = 65536u16; 0i32 }\n",
        ),
        (
            "ovf_i32_pos.ph",
            "pub fn main() -> i32 { let _x: i32 = 2147483648i32; 0i32 }\n",
        ),
        (
            "ovf_i32_neg.ph",
            "pub fn main() -> i32 { let _x: i32 = -2147483649i32; 0i32 }\n",
        ),
        (
            "ovf_u32.ph",
            "pub fn main() -> i32 { let _x: u32 = 4294967296u32; 0i32 }\n",
        ),
        (
            "ovf_i64_u64max.ph",
            "pub fn main() -> i32 { let _x: i64 = 18446744073709551615i64; 0i32 }\n",
        ),
        (
            "ovf_i64_pos.ph",
            "pub fn main() -> i32 { let _x: i64 = 9223372036854775808i64; 0i32 }\n",
        ),
        (
            "ovf_i64_neg.ph",
            "pub fn main() -> i32 { let _x: i64 = -9223372036854775809i64; 0i32 }\n",
        ),
        (
            "ovf_pat_u8.ph",
            "pub fn main() -> i32 { let x: u8 = 1u8; match x { 256u8 => 1i32, _ => 0i32 } }\n",
        ),
        (
            "ovf_tensor_dim_i8.ph",
            "fn f(t: tensor<f32>[999999i8]) -> i32 { 0i32 }\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "ovf_neg_u8.ph",
            "pub fn main() -> i32 { let _x: u8 = -1u8; 0i32 }\n",
        ),
        (
            "ovf_neg_u64.ph",
            "pub fn main() -> i32 { let _x: u64 = -1u64; 0i32 }\n",
        ),
    ];
    for (name, src) in overflow_cases {
        let (ok, out) = run_check(src, tmp.path(), name);
        assert!(!ok, "{name} must fail phasec check:\n{out}");
        assert!(
            out.contains("E_INT_LITERAL_OVERFLOW"),
            "{name} expected [E_INT_LITERAL_OVERFLOW], got:\n{out}"
        );
    }

    // 3. Valid boundary literals (including signed MIN under unary `-`) MUST check, build, and run
    let valid_bounds = tmp.path().join("valid_literal_bounds.ph");
    fs::write(
        &valid_bounds,
        r#"
const C_I8_MIN: i8 = -128i8
const C_I16_MIN: i16 = -32768i16
const C_I32_MIN: i32 = -2147483648i32
const C_I64_MIN: i64 = -9223372036854775808i64

pub fn main() -> i32 {
  let a_min: i8 = -128i8
  let a_max: i8 = 127i8
  let au_max: u8 = 255u8
  let b_min: i16 = -32768i16
  let b_max: i16 = 32767i16
  let bu_max: u16 = 65535u16
  let c_min: i32 = -2147483648i32
  let c_max: i32 = 2147483647i32
  let cu_max: u32 = 4294967295u32
  let d_min: i64 = -9223372036854775808i64
  let d_max: i64 = 9223372036854775807i64
  let du_max: u64 = 18446744073709551615u64
  let bin_ok: i32 = 0b101i32
  let hex_ok: u8 = 0xFFu8
  let f_ok: f32 = 1.5f32
  let d_ok: f64 = 2.25f64

  if a_min != C_I8_MIN || a_min as i64 != -128i64 || a_max as i64 != 127i64 { return 1i32 }
  if au_max as u64 != 255u64 || hex_ok != au_max { return 2i32 }
  if b_min != C_I16_MIN || b_min as i64 != -32768i64 || b_max as i64 != 32767i64 { return 3i32 }
  if bu_max as u64 != 65535u64 { return 4i32 }
  if c_min != C_I32_MIN || c_min as i64 != -2147483648i64 || c_max as i64 != 2147483647i64 { return 5i32 }
  if cu_max as u64 != 4294967295u64 { return 6i32 }
  if d_min != C_I64_MIN || (d_min + 1i64) != -9223372036854775807i64 { return 7i32 }
  if d_max != 9223372036854775807i64 || du_max != 18446744073709551615u64 { return 8i32 }
  if bin_ok != 5i32 || abs(f_ok - 1.5f32) > 1e-6f32 || abs(d_ok - 2.25f64) > 1e-12f64 { return 9i32 }
  print_str("PASS_BOUNDS")
  0i32
}
"#,
    )
    .unwrap();

    let (rel_out, asan_out) =
        build_and_run_in_dir(&valid_bounds, tmp.path(), tmp.path(), "valid_bounds");
    assert!(rel_out.contains("PASS_BOUNDS"), "rel: {rel_out}");
    assert!(asan_out.contains("PASS_BOUNDS"), "asan: {asan_out}");
}

#[test]
fn test_v27_part1_agent_spec_attributes_equal_hir_and_gbnf_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let gbnf_tmp = tmp.path().join("phase.gbnf");
    let out = Command::new(phasec_bin())
        .args([
            "agent-spec",
            "--format",
            "json",
            "--gbnf",
            gbnf_tmp.to_str().unwrap(),
        ])
        .output()
        .expect("run phasec agent-spec");
    assert!(
        out.status.success(),
        "agent-spec failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let spec: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("parse agent-spec JSON");
    assert_eq!(spec["spec_version"].as_str(), Some("2.7"));

    let spec_attrs: BTreeSet<String> = spec["attributes"]
        .as_array()
        .expect("attributes array")
        .iter()
        .map(|v| {
            let s = v.as_str().expect("attribute string");
            assert!(s.starts_with('#'), "attribute `{s}` must start with `#`");
            s.trim_start_matches('#')
                .split('(')
                .next()
                .expect("attr name")
                .to_string()
        })
        .collect();
    let hir_attrs: BTreeSet<String> = phase_hir::VALID_HIR_ATTRIBUTES
        .iter()
        .map(|s| (*s).to_string())
        .collect();

    assert_eq!(
        spec_attrs, hir_attrs,
        "agent_spec attributes drifted from phase_hir::VALID_HIR_ATTRIBUTES"
    );
    for required in ["clifford", "exact", "inline", "pure", "statevector"] {
        assert!(
            spec_attrs.contains(required),
            "missing required V2.7 attribute `{required}`"
        );
    }

    // Verify grammar/phase.gbnf is 100% byte-for-byte parity-locked with generated GBNF
    let repo_gbnf = fs::read_to_string(repo_root().join("grammar/phase.gbnf"))
        .expect("read grammar/phase.gbnf");
    let gen_gbnf = fs::read_to_string(&gbnf_tmp).expect("read generated phase.gbnf");
    assert_eq!(
        repo_gbnf, gen_gbnf,
        "grammar/phase.gbnf drifted from phase-agent GBNF generator"
    );
}

#[test]
fn test_v27_part1_grad_deep_else_if_iterative_no_stack_overflow() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Build a 550-branch chained `else if` directly inside a `grad()` closure
    // to prove `ad_eval_expr` and `ad_reverse_ops` run in O(1) Rust stack even in debug builds.
    let n_branches: usize = 550;
    let mut chain = String::with_capacity(32 * 1024);
    for i in 0..n_branches {
        let thresh = (i + 1) as f64;
        let coeff = (i % 7 + 1) as f64;
        let lin = (i % 5) as f64;
        if i == 0 {
            chain.push_str(&format!(
                "    if x < {thresh:.1}f64 {{ {coeff:.1}f64 * x * x + {lin:.1}f64 * x }}\n"
            ));
        } else {
            chain.push_str(&format!(
                "    else if x < {thresh:.1}f64 {{ {coeff:.1}f64 * x * x + {lin:.1}f64 * x }}\n"
            ));
        }
    }
    chain.push_str("    else { 9.0f64 * x * x + 3.0f64 * x }\n");

    let mut multi_chain = String::with_capacity(48 * 1024);
    for i in 0..n_branches {
        let thresh = (i + 1) as f64;
        let kw = if i == 0 { "if" } else { "else if" };
        if i % 3 == 0 {
            multi_chain.push_str(&format!(
                "    {kw} x < {thresh:.1}f64 {{ a = a + 2.0f64 * x; if x > 0.25f64 {{ b = b * 3.0f64; }} else {{ b = b + x; }}; }}\n"
            ));
        } else if i % 3 == 1 {
            multi_chain.push_str(&format!(
                "    {kw} x < {thresh:.1}f64 {{ b = b + 4.0f64 * x; }}\n"
            ));
        } else {
            multi_chain.push_str(&format!(
                "    {kw} x < {thresh:.1}f64 {{ a = a * 2.0f64; b = b * 2.0f64; }}\n"
            ));
        }
    }

    let mut no_else_chain = String::with_capacity(32 * 1024);
    for i in 0..n_branches {
        let thresh = (i + 1) as f64;
        let coeff = (i % 7 + 1) as f64;
        let kw = if i == 0 { "if" } else { "else if" };
        no_else_chain.push_str(&format!(
            "    {kw} x < {thresh:.1}f64 {{ acc = acc + {coeff:.1}f64 * x * x; }}\n"
        ));
    }

    let src = format!(
        r#"
fn eval_grad(pt: f64) -> (f64, f64) {{
  grad(|x| {{
{chain}  }}, pt)
}}

fn eval_grad_multi_mut(pt: f64) -> (f64, f64) {{
  grad(|x| {{
    let mut a: f64 = x;
    let mut b: f64 = x + 1.0f64;
{multi_chain}    else {{ a = a + 5.0f64 * x; }};
    a * b
  }}, pt)
}}

fn eval_grad_stmt_no_else(pt: f64) -> (f64, f64) {{
  grad(|x| {{
    let mut acc: f64 = 2.0f64 * x;
{no_else_chain};
    acc
  }}, pt)
}}

fn eval_grad_expr_with_mut(pt: f64) -> (f64, f64) {{
  grad(|x| {{
    let mut a: f64 = x;
    let res: f64 = if x < 1.0f64 {{
      a = a + 2.0f64 * x;
      a * x
    }} else {{
      a = a + 3.0f64 * x;
      2.0f64 * a
    }};
    res + a
  }}, pt)
}}

pub fn main() -> i32 {{
  let (v0, g0) = eval_grad(0.5f64)
  // i = 0 -> coeff = 1.0, lin = 0.0 -> f = 0.25, d/dx = 1.0
  if abs(v0 - 0.25f64) > 1e-9f64 || abs(g0 - 1.0f64) > 1e-9f64 {{ return 1i32 }}

  let (vm, gm) = eval_grad(275.5f64)
  // i = 275 -> 275 % 7 + 1 = 3.0, 275 % 5 = 0.0 -> f = 3*275.5^2, d/dx = 1653.0
  if abs(vm - 3.0f64 * 275.5f64 * 275.5f64) > 1e-5f64 || abs(gm - 1653.0f64) > 1e-7f64 {{ return 2i32 }}

  let (vl, gl) = eval_grad(540.5f64)
  // i = 540 -> 540 % 7 + 1 = 2.0, 540 % 5 = 0.0 -> f = 2*540.5^2, d/dx = 2162.0
  if abs(vl - 2.0f64 * 540.5f64 * 540.5f64) > 1e-5f64 || abs(gl - 2162.0f64) > 1e-7f64 {{ return 3i32 }}

  let (ve, ge) = eval_grad(600.5f64)
  // else -> coeff = 9.0, lin = 3.0 -> f = 9*600.5^2 + 3*600.5, d/dx = 10812.0
  if abs(ve - (9.0f64 * 600.5f64 * 600.5f64 + 3.0f64 * 600.5f64)) > 1e-4f64 || abs(ge - 10812.0f64) > 1e-7f64 {{ return 4i32 }}

  // 550-branch multi-mut + nested if/else (verifies LLVM PHI grouping at top of merge_bb)
  let (mm0, mg0) = eval_grad_multi_mut(0.5f64)
  if abs(mm0 - 6.75f64) > 1e-7f64 || abs(mg0 - 18.0f64) > 1e-7f64 {{ return 5i32 }}
  let (mm1, mg1) = eval_grad_multi_mut(1.5f64)
  if abs(mm1 - 12.75f64) > 1e-7f64 || abs(mg1 - 16.0f64) > 1e-7f64 {{ return 6i32 }}
  let (_mme, mge) = eval_grad_multi_mut(600.5f64)
  if abs(mge - 7212.0f64) > 1e-6f64 {{ return 7i32 }}

  // 550-branch statement-form mutated local WITHOUT trailing else
  let (ns0, ng0) = eval_grad_stmt_no_else(0.5f64)
  if abs(ns0 - 1.25f64) > 1e-9f64 || abs(ng0 - 3.0f64) > 1e-9f64 {{ return 8i32 }}
  let (nse, nge) = eval_grad_stmt_no_else(600.5f64)
  if abs(nse - 1201.0f64) > 1e-7f64 || abs(nge - 2.0f64) > 1e-9f64 {{ return 9i32 }}

  // Expression-valued if/else that also mutates outer scalar (both m_phi and ad_ifv grouped at top)
  let (ev0, eg0) = eval_grad_expr_with_mut(0.5f64)
  if abs(ev0 - 2.25f64) > 1e-7f64 || abs(eg0 - 6.0f64) > 1e-7f64 {{ return 10i32 }}
  let (ev1, eg1) = eval_grad_expr_with_mut(2.0f64)
  if abs(ev1 - 24.0f64) > 1e-7f64 || abs(eg1 - 12.0f64) > 1e-7f64 {{ return 11i32 }}

  print_str("PASS_GRAD_550")
  0i32
}}
"#
    );

    let ph_path = tmp.path().join("grad_deep_550.ph");
    fs::write(&ph_path, &src).unwrap();
    let (rel_out, asan_out) =
        build_and_run_in_dir(&ph_path, tmp.path(), tmp.path(), "grad_deep_550");
    assert!(rel_out.contains("PASS_GRAD_550"), "rel: {rel_out}");
    assert!(asan_out.contains("PASS_GRAD_550"), "asan: {asan_out}");
}

#[test]
fn test_v27_part2_phasefable_next_v3_5_speculative_e2e() {
    let root = repo_root();
    let ph_path = root.join("demos/11_phasefable_next/phasefable_next_v3_5_speculative.ph");
    let src = fs::read_to_string(&ph_path).expect("read phasefable_next_v3_5_speculative.ph");
    let toks = phase_lexer::tokenize(0, &src).expect("tokenize phasefable_next_v3_5_speculative.ph");
    let prog = phase_parser::parse_program(&toks).expect("parse phasefable_next_v3_5_speculative.ph");
    assert!(
        !prog
            .items
            .iter()
            .any(|it| matches!(it.body, phase_ast::ItemBody::Extern(_))),
        "phasefable_next_v3_5_speculative.ph must be 100% pure .ph (ZERO extern \"C\" items)"
    );

    // Format check + HIR check
    let fmt = Command::new(phasec_bin())
        .args(["fmt", "--check", ph_path.to_str().unwrap()])
        .output()
        .expect("phasec fmt --check");
    assert!(
        fmt.status.success(),
        "fmt --check failed:\n{}",
        String::from_utf8_lossy(&fmt.stderr)
    );
    let chk = Command::new(phasec_bin())
        .args(["check", ph_path.to_str().unwrap()])
        .output()
        .expect("phasec check");
    assert!(
        chk.status.success(),
        "check failed:\n{}",
        String::from_utf8_lossy(&chk.stderr)
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let (rel_out, asan_out) =
        build_and_run_in_dir(&ph_path, tmp.path(), tmp.path(), "phasefable_v3_5");

    for (tag, out) in [("rel", &rel_out), ("asan", &asan_out)] {
        assert!(
            out.contains("PASS: PhaseFable-Next v3.5 Batched Self-Speculative Decoding (0 drift, 0 leaks)!"),
            "{tag} missing PASS banner:\n{out}"
        );
        for occ in 0..2 {
            assert_eq!(extract_metric_f64(out, "spec_K4_token_drift:", occ), 0.0);
            assert_eq!(extract_metric_f64(out, "spec_K8_token_drift:", occ), 0.0);
            assert_eq!(extract_metric_f64(out, "spec_K4_max_logit_diff:", occ), 0.0);
            assert_eq!(extract_metric_f64(out, "spec_K8_max_logit_diff:", occ), 0.0);
            assert!(
                extract_metric_f64(out, "spec_K4_rejections:", occ) >= 1.0,
                "{tag} occ={occ} expected >= 1 speculative K=4 rejection to verify rollback recovery"
            );
            assert!(
                extract_metric_f64(out, "spec_K8_rejections:", occ) >= 1.0,
                "{tag} occ={occ} expected >= 1 speculative K=8 rejection to verify rollback recovery"
            );
        }
        assert_eq!(extract_metric_f64(out, "bitnet_live_allocs:", 0), 0.0);
        assert_eq!(extract_metric_f64(out, "mpo_live_allocs:", 0), 0.0);
    }

    // Release speedup checks on BOTH D=256 (occ 0) and D=512 (occ 1)
    let d256_k4 = extract_metric_f64(&rel_out, "spec_K4_speedup_x:", 0);
    let d256_k8 = extract_metric_f64(&rel_out, "spec_K8_speedup_x:", 0);
    let d512_k4 = extract_metric_f64(&rel_out, "spec_K4_speedup_x:", 1);
    let d512_k8 = extract_metric_f64(&rel_out, "spec_K8_speedup_x:", 1);
    assert!(
        d256_k4 >= 1.5 && d256_k8 >= 1.5,
        "D=256 speculative speedup regressed below 1.5x (K4={d256_k4:.2}x, K8={d256_k8:.2}x):\n{rel_out}"
    );
    assert!(
        d512_k4 >= 1.5 && d512_k8 >= 1.5,
        "D=512 speculative speedup regressed below 1.5x (K4={d512_k4:.2}x, K8={d512_k8:.2}x):\n{rel_out}"
    );
}

#[test]
fn test_v27_part3_phasedrift_ultra_native_e2e() {
    let root = repo_root();
    let ph_path = root.join("demos/10_phasedrift_3d/phasedrift_ultra_native.ph");
    let src = fs::read_to_string(&ph_path).expect("read phasedrift_ultra_native.ph");
    let toks = phase_lexer::tokenize(0, &src).expect("tokenize phasedrift_ultra_native.ph");
    let prog = phase_parser::parse_program(&toks).expect("parse phasedrift_ultra_native.ph");
    assert!(
        !prog
            .items
            .iter()
            .any(|it| matches!(it.body, phase_ast::ItemBody::Extern(_))),
        "phasedrift_ultra_native.ph must be 100% pure .ph (ZERO extern \"C\" items)"
    );

    // Format check + HIR check
    let fmt = Command::new(phasec_bin())
        .args(["fmt", "--check", ph_path.to_str().unwrap()])
        .output()
        .expect("phasec fmt --check");
    assert!(
        fmt.status.success(),
        "fmt --check failed:\n{}",
        String::from_utf8_lossy(&fmt.stderr)
    );
    let chk = Command::new(phasec_bin())
        .args(["check", ph_path.to_str().unwrap()])
        .output()
        .expect("phasec check");
    assert!(
        chk.status.success(),
        "check failed:\n{}",
        String::from_utf8_lossy(&chk.stderr)
    );

    // Verify committed PNG exists and transient .ppm does not pollute the repository
    assert!(
        root.join("demos/10_phasedrift_3d/renders/phasedrift_ultra_native.png")
            .is_file(),
        "missing demos/10_phasedrift_3d/renders/phasedrift_ultra_native.png"
    );
    assert!(
        !root
            .join("demos/10_phasedrift_3d/renders/phasedrift_ultra_native.ppm")
            .exists(),
        "transient .ppm must be deleted from repo after PNG conversion"
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let renders_dir = tmp.path().join("demos/10_phasedrift_3d/renders");
    fs::create_dir_all(&renders_dir).expect("create temp renders dir");

    let (rel_out, asan_out) =
        build_and_run_in_dir(&ph_path, tmp.path(), tmp.path(), "phasedrift_ultra_native");

    for (tag, out) in [("rel", &rel_out), ("asan", &asan_out)] {
        assert!(
            out.contains("PASS: PhaseDrift 3D ULTRA 100% Pure Native .ph Metal PBR Complete (0 leaks)!"),
            "{tag} missing PASS banner:\n{out}"
        );
        assert_eq!(extract_metric_f64(out, "ppm_bytes_written:", 0), 2_764_816.0);
        assert_eq!(extract_metric_f64(out, "bitnet_live_allocs:", 0), 0.0);
        assert_eq!(extract_metric_f64(out, "mpo_live_allocs:", 0), 0.0);
        assert_eq!(extract_metric_f64(out, "gpu_gfx_live_allocs:", 0), 0.0);
    }

    let fps = extract_metric_f64(&rel_out, "metal_pbr_fps:", 0);
    assert!(
        fps >= 60.0,
        "PhaseDrift 3D ULTRA native Metal PBR FPS fell below 60 FPS (got {fps:.2}):\n{rel_out}"
    );

    let ppm_path = renders_dir.join("phasedrift_ultra_native.ppm");
    let ppm_bytes = fs::read(&ppm_path).expect("read generated temp PPM");
    assert_eq!(ppm_bytes.len(), 2_764_816);
    assert!(
        ppm_bytes.starts_with(b"P6\n1280 720\n255\n"),
        "invalid PPM header"
    );
}
