use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn phasec_bin() -> PathBuf {
    let root = repo_root();
    let rel = root.join("target/release/phasec");
    if rel.exists() {
        return rel;
    }
    PathBuf::from(env!("CARGO_BIN_EXE_phasec"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn test_v25a_cli_new_run_and_test() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");
    let proj = tmp.path().join("demo_app");

    // 1. `phasec new`
    let out = Command::new(&bin)
        .args(["new", proj.to_str().unwrap()])
        .output()
        .expect("phasec new");
    assert!(
        out.status.success(),
        "phasec new failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(proj.join("Phase.toml").exists());
    assert!(proj.join("src/main.ph").exists());
    assert!(proj.join("tests/basic.ph").exists());

    // 2. `phasec run src/main.ph`
    let run_out = Command::new(&bin)
        .args(["run", proj.join("src/main.ph").to_str().unwrap()])
        .output()
        .expect("phasec run");
    assert!(
        run_out.status.success(),
        "phasec run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(stdout.contains("45"), "expected sum(0..10)=45, got:\n{stdout}");

    // 3. `phasec test <proj>`
    let test_out = Command::new(&bin)
        .args(["test", proj.to_str().unwrap()])
        .output()
        .expect("phasec test");
    let t_stdout = String::from_utf8_lossy(&test_out.stdout);
    assert!(
        test_out.status.success(),
        "phasec test failed:\nstdout:\n{t_stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&test_out.stderr)
    );
    assert!(
        t_stdout.contains("2 passed, 0 failed"),
        "expected 2 passed tests, got:\n{t_stdout}"
    );

    // 4. Failing test must exit non-zero and report FAIL
    let bad_test = tmp.path().join("bad_test.ph");
    fs::write(
        &bad_test,
        "#test\npub fn check_fail() {\n  assert(1 == 2)\n}\n",
    )
    .unwrap();
    let fail_out = Command::new(&bin)
        .args(["test", bad_test.to_str().unwrap()])
        .output()
        .expect("phasec test fail");
    assert!(!fail_out.status.success(), "failing test must exit non-zero");
    assert!(
        String::from_utf8_lossy(&fail_out.stdout).contains("FAIL"),
        "expected FAIL line in output"
    );
}

#[test]
fn test_v25a_cli_bindgen_phase_rt_and_custom_header() {
    let bin = phasec_bin();
    let root = repo_root();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Real `runtime/phase_rt.h` -> bindgen -> `phasec check` MUST PASS!
    let rt_out = tmp.path().join("phase_rt_bindings.ph");
    let out = Command::new(&bin)
        .args([
            "bindgen",
            root.join("runtime/phase_rt.h").to_str().unwrap(),
            "-o",
            rt_out.to_str().unwrap(),
        ])
        .output()
        .expect("phasec bindgen phase_rt.h");
    assert!(
        out.status.success(),
        "bindgen phase_rt.h failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rt_src = fs::read_to_string(&rt_out).unwrap();
    assert!(rt_src.contains("struct phase_slice_t"));
    assert!(rt_src.contains("fn phase_region_enter"));
    assert!(rt_src.contains("fn phase_par_for"));
    let chk = Command::new(&bin)
        .args(["check", rt_out.to_str().unwrap()])
        .output()
        .expect("phasec check phase_rt_bindings.ph");
    assert!(
        chk.status.success(),
        "phasec check on phase_rt bindings failed:\nstderr: {}\nstdout: {}\n--- bindings ---\n{rt_src}",
        String::from_utf8_lossy(&chk.stderr),
        String::from_utf8_lossy(&chk.stdout)
    );

    // 2. Custom C header with enum, typedef, struct, arrays, keyword-named params
    let custom_h = tmp.path().join("custom_api.h");
    fs::write(
        &custom_h,
        r#"
#ifndef CUSTOM_API_H
#define CUSTOM_API_H
#include <stdint.h>
#include <stddef.h>
#define API_MAGIC 0x50484153u
typedef uint32_t handle_t;
typedef enum {
    STATUS_OK = 0,
    STATUS_ERR = 1,
    STATUS_BUSY = 2
} api_status_t;
typedef struct {
    handle_t id;
    float pos[3];
    const uint8_t *payload;
    size_t len;
} packet_t;
api_status_t dispatch_pkt(const packet_t *in, uint32_t type, int32_t (*fn)(void *ctx, size_t n));
#endif
"#,
    )
    .unwrap();
    let custom_ph = tmp.path().join("custom_bindings.ph");
    let out2 = Command::new(&bin)
        .args([
            "bindgen",
            custom_h.to_str().unwrap(),
            "-o",
            custom_ph.to_str().unwrap(),
        ])
        .output()
        .expect("phasec bindgen custom");
    assert!(out2.status.success());
    let chk2 = Command::new(&bin)
        .args(["check", custom_ph.to_str().unwrap()])
        .output()
        .expect("phasec check custom bindings");
    assert!(
        chk2.status.success(),
        "phasec check on custom bindings failed:\n{}",
        String::from_utf8_lossy(&chk2.stderr)
    );
}

#[test]
fn test_v25a_cli_agent_spec_and_gbnf() {
    let bin = phasec_bin();
    let root = repo_root();
    let tmp = tempfile::tempdir().expect("tempdir");
    let gbnf_path = tmp.path().join("out.gbnf");

    let out = Command::new(&bin)
        .args([
            "agent-spec",
            "--format",
            "json",
            "--gbnf",
            gbnf_path.to_str().unwrap(),
            "--workspace",
            root.to_str().unwrap(),
        ])
        .output()
        .expect("phasec agent-spec");
    assert!(
        out.status.success(),
        "agent-spec failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("valid JSON from agent-spec");
    assert_eq!(val["gbnf_lr_cycles"], 0);
    assert_eq!(val["gbnf_undefined_refs"], 0);
    assert!(val["re_primitives"].as_array().unwrap().len() >= 24);
    assert!(gbnf_path.exists());
    let gbnf_text = fs::read_to_string(&gbnf_path).unwrap();
    assert!(gbnf_text.contains("ident-raw ::="));
    assert!(gbnf_text.contains("block-comment-multiline ::="));
    assert!(gbnf_text.contains("ws1 ::="));
}

#[test]
fn test_v25a_cli_migrate_all_4_languages_verify_equiv() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. C (.c) with struct, loop, bitwise, and slice dot product
    let c_in = tmp.path().join("kernel.c");
    let c_out = tmp.path().join("kernel_c.ph");
    fs::write(
        &c_in,
        r#"
#include <stdint.h>
#include <math.h>
struct Vec2 {
    float x;
    float y;
};
uint32_t mix_c(uint32_t a, uint32_t b) {
    uint32_t acc = a ^ b;
    for (uint32_t i = 0u; i < 6u; ++i) {
        acc = (acc + (i * 17u)) ^ (acc >> 3u);
    }
    return acc;
}
float dot_c(const float *a, const float *b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}
"#,
    )
    .unwrap();
    let st = Command::new(&bin)
        .args([
            "migrate",
            c_in.to_str().unwrap(),
            "-o",
            c_out.to_str().unwrap(),
            "--lossless",
            "--verify-equiv",
        ])
        .output()
        .expect("migrate C");
    assert!(
        st.status.success(),
        "migrate C failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(c_out.with_extension("phir").exists(), "expected --lossless .phir");
    assert!(String::from_utf8_lossy(&st.stdout).contains("0 mismatches"));

    // 2. C++ (.cpp)
    let cpp_in = tmp.path().join("kernel.cpp");
    let cpp_out = tmp.path().join("kernel_cpp.ph");
    fs::write(
        &cpp_in,
        r#"
#include <cmath>
#include <cstddef>
double norm_cpp(const double *xs, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += xs[i] * xs[i];
    }
    return std::sqrt(s + 1.0);
}
"#,
    )
    .unwrap();
    let st = Command::new(&bin)
        .args([
            "migrate",
            cpp_in.to_str().unwrap(),
            "-o",
            cpp_out.to_str().unwrap(),
            "--verify-equiv",
        ])
        .output()
        .expect("migrate C++");
    assert!(
        st.status.success(),
        "migrate C++ failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(String::from_utf8_lossy(&st.stdout).contains("0 mismatches"));

    // 3. Rust (.rs)
    let rs_in = tmp.path().join("kernel.rs");
    let rs_out = tmp.path().join("kernel_rs.ph");
    fs::write(
        &rs_in,
        r#"
pub fn hash_rs(a: u32, b: u32) -> u32 {
    let mut x: u32 = a.wrapping_add(b);
    x = x.wrapping_mul(2654435761u32);
    x = x.rotate_left(7u32);
    x.swap_bytes()
}
pub fn sum_rs(xs: &[f64]) -> f64 {
    let mut acc: f64 = 0.0;
    for i in 0usize..xs.len() {
        acc += xs[i] * 0.5;
    }
    acc
}
"#,
    )
    .unwrap();
    let st = Command::new(&bin)
        .args([
            "migrate",
            rs_in.to_str().unwrap(),
            "-o",
            rs_out.to_str().unwrap(),
            "--verify-equiv",
        ])
        .output()
        .expect("migrate Rust");
    assert!(
        st.status.success(),
        "migrate Rust failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(String::from_utf8_lossy(&st.stdout).contains("0 mismatches"));

    // 4. Python (.py)
    let py_in = tmp.path().join("kernel.py");
    let py_out = tmp.path().join("kernel_py.ph");
    fs::write(
        &py_in,
        r#"
import math

def tri_py(n: int) -> int:
    acc: int = 0
    for i in range(n):
        if i % 2 == 0:
            acc += i * 3
        else:
            acc += i
    return acc

def energy_py(xs: list[float]) -> float:
    total: float = 0.0
    for i in range(len(xs)):
        total += xs[i] * xs[i]
    return math.sqrt(total + 0.25)
"#,
    )
    .unwrap();
    let st = Command::new(&bin)
        .args([
            "migrate",
            py_in.to_str().unwrap(),
            "-o",
            py_out.to_str().unwrap(),
            "--verify-equiv",
        ])
        .output()
        .expect("migrate Python");
    assert!(
        st.status.success(),
        "migrate Python failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(String::from_utf8_lossy(&st.stdout).contains("0 mismatches"));
}

#[test]
fn test_v25a_cli_lift_ll_o_s_fshl_and_reject_unknown() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Real C kernels -> clang -O2 -S -emit-llvm (.ll) + -c (.o)
    let c_src = tmp.path().join("re_kernels.c");
    let ll_path = tmp.path().join("re_kernels.ll");
    let o_path = tmp.path().join("re_kernels.o");
    fs::write(
        &c_src,
        r#"
#include <stdint.h>
#include <string.h>

uint32_t orig_chacha_mix(const uint8_t *buf, uint32_t seed) {
    uint32_t a, b, c, d;
    memcpy(&a, buf + 0, 4);
    memcpy(&b, buf + 4, 4);
    memcpy(&c, buf + 8, 4);
    memcpy(&d, buf + 12, 4);
    a += seed;
    for (uint32_t r = 0; r < 4; ++r) {
        a += b; d ^= a; d = (d << 16) | (d >> 16);
        c += d; b ^= c; b = (b << 12) | (b >> 20);
        a += b; d ^= a; d = (d << 8)  | (d >> 24);
        c += d; b ^= c; b = (b << 7)  | (b >> 25);
    }
    return __builtin_bswap32(a ^ b ^ c ^ d) + (a ? (uint32_t)__builtin_clz(a) : 32u);
}

uint32_t orig_bit_loop(uint32_t x, uint32_t y) {
    uint32_t acc = x;
    uint32_t n = (y & 31u) + 1u;
    for (uint32_t i = 0; i < n; ++i) {
        acc = (acc * 2654435761u) + (y ^ i);
        acc = (acc << 5) | (acc >> 27);
    }
    return acc ^ (y ? (uint32_t)__builtin_ctz(y) : 32u);
}
"#,
    )
    .unwrap();
    assert!(
        Command::new("clang")
            .args([
                "-O2",
                "-mcpu=native",
                "-S",
                "-emit-llvm",
                c_src.to_str().unwrap(),
                "-o",
                ll_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("clang")
            .args([
                "-O2",
                "-mcpu=native",
                "-c",
                c_src.to_str().unwrap(),
                "-o",
                o_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );

    // Lift `.ll` with `--verify-equiv` (compiles lifted `.ph` through `phasec`, proves 0 bit diffs across 2,048 fuzzed inputs!)
    let lifted_ll_ph = tmp.path().join("lifted_from_ll.ph");
    let st = Command::new(&bin)
        .args([
            "lift",
            ll_path.to_str().unwrap(),
            "-o",
            lifted_ll_ph.to_str().unwrap(),
            "--verify-equiv",
        ])
        .output()
        .expect("phasec lift .ll");
    let ll_stdout = String::from_utf8_lossy(&st.stdout);
    let ll_stderr = String::from_utf8_lossy(&st.stderr);
    assert!(
        st.status.success(),
        "phasec lift .ll failed:\nstdout:\n{ll_stdout}\nstderr:\n{ll_stderr}"
    );
    assert!(ll_stdout.contains("0 bit diffs"), "expected 0 bit diffs:\n{ll_stdout}");
    let ph_text = fs::read_to_string(&lifted_ll_ph).unwrap();
    assert!(!ph_text.contains("__restrict"), "must NOT emit __restrict");
    assert!(!ph_text.contains("// -> goto"), "must NOT emit commented pseudocode");
    assert!(ph_text.contains("#orig_addr("));
    assert!(ph_text.contains("#orig_sym("));
    assert!(ph_text.contains("wrapping_add"));

    // 2. Explicit `llvm.fshl.i32(a, b, s)` with `a != b` (true funnel shift, NOT rotation!)
    let fshl_ll = tmp.path().join("fshl_ab.ll");
    let fshl_ph = tmp.path().join("fshl_ab.ph");
    fs::write(
        &fshl_ll,
        r#"
declare i32 @llvm.fshl.i32(i32, i32, i32)
define i32 @orig_funnel_ab(i32 %a, i32 %b, i32 %s) {
entry:
  %r = call i32 @llvm.fshl.i32(i32 %a, i32 %b, i32 %s)
  ret i32 %r
}
"#,
    )
    .unwrap();
    let st_fshl = Command::new(&bin)
        .args([
            "lift",
            fshl_ll.to_str().unwrap(),
            "-o",
            fshl_ph.to_str().unwrap(),
            "--verify-equiv",
        ])
        .output()
        .expect("lift fshl a!=b");
    assert!(
        st_fshl.status.success(),
        "lift fshl a!=b failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&st_fshl.stdout),
        String::from_utf8_lossy(&st_fshl.stderr)
    );
    let fshl_text = fs::read_to_string(&fshl_ph).unwrap();
    assert!(
        !fshl_text.contains("rotl32("),
        "fshl(a, b, s) with a != b MUST NOT lower to rotl32!"
    );

    // 3. Standalone Mach-O ARM64 object (`.o`) lifting via `nm -n` + `otool -tv` (NO sibling `.ll`!)
    let arm_c = tmp.path().join("arm_scalar.c");
    let arm_o = tmp.path().join("arm_scalar.o");
    let arm_ph = tmp.path().join("lifted_arm_o.ph");
    fs::write(
        &arm_c,
        r#"
#include <stdint.h>
uint32_t orig_arm_hash(uint32_t x, uint32_t y) {
    uint32_t a = (x + y) * 2654435761u;
    a = (a << 11) | (a >> 21);
    return __builtin_bswap32(a ^ x) + __builtin_clz(y | 1u);
}
"#,
    )
    .unwrap();
    assert!(
        Command::new("clang")
            .args([
                "-O2",
                "-mcpu=native",
                "-c",
                arm_c.to_str().unwrap(),
                "-o",
                arm_o.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    let st_o = Command::new(&bin)
        .args([
            "lift",
            arm_o.to_str().unwrap(),
            "-o",
            arm_ph.to_str().unwrap(),
            "--verify-equiv",
        ])
        .output()
        .expect("phasec lift .o");
    assert!(
        st_o.status.success(),
        "phasec lift .o failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&st_o.stdout),
        String::from_utf8_lossy(&st_o.stderr)
    );
    assert!(String::from_utf8_lossy(&st_o.stdout).contains("0 bit diffs"));

    // 4. ARM64 assembly (`.s`) lifting
    let arm_s = tmp.path().join("arm_kernel.s");
    let arm_s_ph = tmp.path().join("lifted_arm_s.ph");
    fs::write(
        &arm_s,
        r#"
.text
.globl _orig_asm_rot
.p2align 2
_orig_asm_rot:
    add w0, w0, w1
    eor w0, w0, w1, ror #7
    rev w0, w0
    ret
"#,
    )
    .unwrap();
    let st_s = Command::new(&bin)
        .args([
            "lift",
            arm_s.to_str().unwrap(),
            "-o",
            arm_s_ph.to_str().unwrap(),
            "--verify-equiv",
        ])
        .output()
        .expect("phasec lift .s");
    assert!(
        st_s.status.success(),
        "phasec lift .s failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&st_s.stdout),
        String::from_utf8_lossy(&st_s.stderr)
    );
    assert!(String::from_utf8_lossy(&st_s.stdout).contains("0 bit diffs"));

    // 5. Unsupported LLVM opcode MUST fail cleanly (NO silent `+` fallback!)
    let bad_ll = tmp.path().join("bad_op.ll");
    fs::write(
        &bad_ll,
        r#"
define i32 @orig_bad(i32 %a) {
entry:
  %r = freeze i32 %a
  ret i32 %r
}
"#,
    )
    .unwrap();
    let st_bad = Command::new(&bin)
        .args(["lift", bad_ll.to_str().unwrap()])
        .output()
        .expect("phasec lift bad opcode");
    assert!(
        !st_bad.status.success(),
        "unsupported opcode `freeze` MUST fail cleanly"
    );
    assert!(
        String::from_utf8_lossy(&st_bad.stderr).contains("unsupported"),
        "expected unsupported opcode error, got: {}",
        String::from_utf8_lossy(&st_bad.stderr)
    );
}

#[test]
fn test_v25a_cli_evolve_4_gates_live_install_and_3_rollbacks() {
    let bin = phasec_bin();
    let root = repo_root();
    let tmp_ws = tempfile::tempdir().expect("tempdir ws");
    let ws = tmp_ws.path();

    // Seed isolated workspace pointing at real repo grammar/lexer/corpus (no repo mutation!)
    fs::create_dir_all(ws.join("grammar")).unwrap();
    fs::create_dir_all(ws.join("crates/phase-lexer/src")).unwrap();
    fs::copy(root.join("grammar/phase.y"), ws.join("grammar/phase.y")).unwrap();
    fs::copy(
        root.join("crates/phase-lexer/src/lib.rs"),
        ws.join("crates/phase-lexer/src/lib.rs"),
    )
    .unwrap();
    // Symlink demos & examples read-only into isolated workspace so Gate 3 validates ALL 40+ real files!
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(root.join("demos"), ws.join("demos")).unwrap();
        std::os::unix::fs::symlink(root.join("examples"), ws.join("examples")).unwrap();
    }

    // 1. Valid capability `.phcap.json` (adds KW_BITCAST syntax -> 0 Bison conflicts, pure witness_v6, candidate GBNF updated!)
    let good_cap = ws.join("cap_bitcast.phcap.json");
    fs::write(
        &good_cap,
        r#"{
  "schema_version": 1,
  "cap_id": "cap_v25a_bitcast_syntax",
  "semver": "2.5.1",
  "title": "Add lossless bitcast<type>(expr) RE primary syntax",
  "author_agent": "phase-re-lifter-v2.5a",
  "grammar_delta": {
    "new_tokens": ["KW_BITCAST"],
    "rule_patch_target": "| KW_QREG '<' const_dim '>' '(' ')'",
    "rule_patch_replacement": "| KW_QREG '<' const_dim '>' '(' ')'\n    | KW_BITCAST '<' type '>' '(' expr ')'",
    "require_zero_conflicts": true,
    "regenerate_gbnf": true
  },
  "witness_v6_spec": {
    "effect_mask": 1,
    "float_mode": "strict",
    "rewrite_rule": "add_zero_i32",
    "bijection_verified": true
  },
  "perf_gate": {
    "max_regression_pct": 15.0,
    "extra_check_passes": 0
  },
  "cli_capability": {
    "summary": "Lossless bitcast<T>(expr) RE expression syntax",
    "syntax_forms": ["bitcast<u32>(x)"],
    "builtins": ["bitcast_f32_u32", "bitcast_u32_f32"]
  }
}"#,
    )
    .unwrap();

    // Propose
    let p_st = Command::new(&bin)
        .args([
            "evolve",
            "propose",
            good_cap.to_str().unwrap(),
            "--workspace",
            ws.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        p_st.status.success(),
        "propose failed: {}",
        String::from_utf8_lossy(&p_st.stderr)
    );

    // Dry-run Verify (must pass all 4 gates without advancing generation)
    let v_st = Command::new(&bin)
        .args([
            "evolve",
            "verify",
            good_cap.to_str().unwrap(),
            "--workspace",
            ws.to_str().unwrap(),
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        v_st.status.success(),
        "verify failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&v_st.stdout),
        String::from_utf8_lossy(&v_st.stderr)
    );
    let v_json: serde_json::Value = serde_json::from_slice(&v_st.stdout).unwrap();
    assert_eq!(v_json["passed"], true);
    assert_eq!(v_json["bison_sr"], 0);
    assert_eq!(v_json["bison_rr"], 0);
    assert_eq!(v_json["staging_cleaned"], true);
    assert_eq!(v_json["pre_registry_sha256"], v_json["post_registry_sha256"]);

    // Live Install!
    let i_st = Command::new(&bin)
        .args([
            "evolve",
            "install",
            good_cap.to_str().unwrap(),
            "--workspace",
            ws.to_str().unwrap(),
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        i_st.status.success(),
        "install failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&i_st.stdout),
        String::from_utf8_lossy(&i_st.stderr)
    );
    let i_json: serde_json::Value = serde_json::from_slice(&i_st.stdout).unwrap();
    assert_eq!(i_json["passed"], true);
    assert_eq!(i_json["staging_cleaned"], true);
    assert_ne!(i_json["pre_registry_sha256"], i_json["post_registry_sha256"]);
    let new_gbnf_sha = i_json["candidate_gbnf_sha256"].as_str().unwrap().to_string();

    // Verify subsequent `phasec agent-spec` INHERITS the installed capability & updated candidate GBNF!
    let spec_out = Command::new(&bin)
        .args([
            "agent-spec",
            "--format",
            "json",
            "--workspace",
            ws.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(spec_out.status.success());
    let spec_json: serde_json::Value = serde_json::from_slice(&spec_out.stdout).unwrap();
    assert_eq!(spec_json["evolution_generation"], 1);
    assert_eq!(spec_json["gbnf_sha256"].as_str().unwrap(), new_gbnf_sha);
    assert_eq!(
        spec_json["active_capabilities"][0]["cap_id"],
        "cap_v25a_bitcast_syntax"
    );

    // 2. Adversarial Gate 1 Rollback (Bison S/R conflict)
    let bad_sr = ws.join("bad_sr.phcap.json");
    fs::write(
        &bad_sr,
        r#"{
  "cap_id": "cap_bad_sr_conflict",
  "semver": "2.5.2",
  "title": "Ambiguous operator causing Bison S/R conflict",
  "grammar_delta": {
    "new_tokens": ["KW_PROB"],
    "rule_patch_target": "| bin_expr '@' bin_expr",
    "rule_patch_replacement": "| bin_expr '@' bin_expr\n    | bin_expr KW_PROB bin_expr"
  },
  "witness_v6_spec": { "effect_mask": 1, "float_mode": "strict", "rewrite_rule": "refl_pure" }
}"#,
    )
    .unwrap();
    let r1 = Command::new(&bin)
        .args([
            "evolve",
            "install",
            bad_sr.to_str().unwrap(),
            "--workspace",
            ws.to_str().unwrap(),
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(!r1.status.success(), "Gate 1 S/R conflict must fail");
    let r1_j: serde_json::Value = serde_json::from_slice(&r1.stdout).unwrap();
    assert_eq!(r1_j["gate_reached"], "GATE1_GRAMMAR");
    assert_eq!(r1_j["pre_registry_sha256"], r1_j["post_registry_sha256"]);
    assert_eq!(r1_j["staging_cleaned"], true);

    // 3a. Adversarial Gate 2 Rollback (contradictory PURE|MEM_READ effect mask 0x0003)
    let bad_mask = ws.join("bad_mask.phcap.json");
    fs::write(
        &bad_mask,
        r#"{
  "cap_id": "cap_bad_effect_mask",
  "semver": "2.5.2",
  "title": "Contradictory PURE|MEM_READ effect mask",
  "grammar_delta": {},
  "witness_v6_spec": { "effect_mask": 3, "float_mode": "strict", "rewrite_rule": "refl_pure" }
}"#,
    )
    .unwrap();
    let r2a = Command::new(&bin)
        .args([
            "evolve",
            "install",
            bad_mask.to_str().unwrap(),
            "--workspace",
            ws.to_str().unwrap(),
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(!r2a.status.success(), "Gate 2 contradictory mask must fail");
    let r2a_j: serde_json::Value = serde_json::from_slice(&r2a.stdout).unwrap();
    assert_eq!(r2a_j["gate_reached"], "GATE2_WITNESS_V6");
    assert_eq!(r2a_j["pre_registry_sha256"], r2a_j["post_registry_sha256"]);
    assert_eq!(r2a_j["staging_cleaned"], true);

    // 3b. Adversarial Gate 2 Rollback (unsound IEEE-754 float reassociation under strict mode!)
    let bad_fp = ws.join("bad_fp.phcap.json");
    fs::write(
        &bad_fp,
        r#"{
  "cap_id": "cap_bad_fp_assoc",
  "semver": "2.5.2",
  "title": "Unsound FP AddAssoc under strict IEEE-754",
  "grammar_delta": {},
  "witness_v6_spec": { "effect_mask": 1, "float_mode": "strict", "rewrite_rule": "float_add_assoc" }
}"#,
    )
    .unwrap();
    let r2b = Command::new(&bin)
        .args([
            "evolve",
            "install",
            bad_fp.to_str().unwrap(),
            "--workspace",
            ws.to_str().unwrap(),
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(!r2b.status.success(), "Gate 2 unsound FP fold must fail");
    let r2b_j: serde_json::Value = serde_json::from_slice(&r2b.stdout).unwrap();
    assert_eq!(r2b_j["gate_reached"], "GATE2_WITNESS_V6");
    assert_eq!(r2b_j["pre_registry_sha256"], r2b_j["post_registry_sha256"]);

    // 4. Adversarial Gate 4 Rollback (real M5 Pro `phasec check` perf regression > +5%)
    let bad_perf = ws.join("bad_perf.phcap.json");
    fs::write(
        &bad_perf,
        r#"{
  "cap_id": "cap_bad_perf_reg",
  "semver": "2.5.2",
  "title": "Slow capability adding +200% check overhead",
  "grammar_delta": {},
  "witness_v6_spec": { "effect_mask": 1, "float_mode": "strict", "rewrite_rule": "refl_pure" },
  "perf_gate": { "max_regression_pct": 5.0, "extra_check_passes": 2 }
}"#,
    )
    .unwrap();
    let r4 = Command::new(&bin)
        .args([
            "evolve",
            "install",
            bad_perf.to_str().unwrap(),
            "--workspace",
            ws.to_str().unwrap(),
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(!r4.status.success(), "Gate 4 perf regression must fail");
    let r4_j: serde_json::Value = serde_json::from_slice(&r4.stdout).unwrap();
    assert_eq!(r4_j["gate_reached"], "GATE4_PERF");
    assert_eq!(r4_j["pre_registry_sha256"], r4_j["post_registry_sha256"]);
    assert_eq!(r4_j["staging_cleaned"], true);

    // 5. `phasec evolve list` + manual `phasec evolve rollback` restores generation 0!
    let list_st = Command::new(&bin)
        .args(["evolve", "list", "--workspace", ws.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(list_st.status.success());
    assert!(String::from_utf8_lossy(&list_st.stdout).contains("cap_v25a_bitcast_syntax"));

    let rb_st = Command::new(&bin)
        .args(["evolve", "rollback", "--workspace", ws.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        rb_st.status.success(),
        "rollback failed: {}",
        String::from_utf8_lossy(&rb_st.stderr)
    );
    assert!(String::from_utf8_lossy(&rb_st.stdout).contains("generation=0"));

    // Verify EVOLUTION_LOG.jsonl has all 6 hash-chained records with 0 broken links
    let log_text = fs::read_to_string(ws.join(".phase/EVOLUTION_LOG.jsonl")).unwrap();
    let log_lines: Vec<serde_json::Value> = log_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid log json"))
        .collect();
    assert_eq!(log_lines.len(), 6);
    let mut prev = "0".repeat(64);
    for (idx, rec) in log_lines.iter().enumerate() {
        assert_eq!(
            rec["prev_log_sha256"].as_str().unwrap(),
            prev,
            "broken EVOLUTION_LOG.jsonl hash chain at index {idx}"
        );
        prev = rec["entry_sha256"].as_str().unwrap().to_string();
    }
    // Verify Gate 1 failure recorded actual non-zero Bison conflict count
    assert!(
        r1_j["bison_sr"].as_u64().unwrap() > 0 || r1_j["bison_rr"].as_u64().unwrap() > 0,
        "Gate 1 failure must report real Bison conflict counts, got: {r1_j}"
    );
}

#[test]
fn test_v25a_adversarial_review_regressions_cli() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. `phasec test` supports `-> i32` (0=pass, nonzero=fail) and `-> bool` (true=pass, false=fail)
    let ret_test = tmp.path().join("ret_types.ph");
    fs::write(
        &ret_test,
        r#"
#test
pub fn test_i32_ok() -> i32 { 0i32 }
#test
pub fn test_bool_ok() -> bool { true }
"#,
    )
    .unwrap();
    let rt_ok = Command::new(&bin)
        .args(["test", ret_test.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        rt_ok.status.success(),
        "phasec test -> i32/bool pass failed:\n{}\n{}",
        String::from_utf8_lossy(&rt_ok.stdout),
        String::from_utf8_lossy(&rt_ok.stderr)
    );
    let ret_fail = tmp.path().join("ret_fail.ph");
    fs::write(
        &ret_fail,
        "#test\npub fn test_i32_nz() -> i32 { 5i32 }\n#test\npub fn test_bool_f() -> bool { false }\n",
    )
    .unwrap();
    let rt_fail = Command::new(&bin)
        .args(["test", ret_fail.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!rt_fail.status.success(), "nonzero i32 / false bool tests must fail");
    assert!(String::from_utf8_lossy(&rt_fail.stdout).contains("0 passed, 2 failed"));

    // 2. `phasec bindgen`: extern "C" { static inline ... }, multi-declarator fields, fn-ptr typedef, packed, forward struct
    let nasty_h = tmp.path().join("nasty_api.h");
    let nasty_ph = tmp.path().join("nasty_api.ph");
    fs::write(
        &nasty_h,
        r#"
#ifdef __cplusplus
extern "C" {
#endif
typedef void (*cb_fn_t)(void *ctx, int code);
typedef struct Node Node_t;
typedef struct __attribute__((packed)) {
    uint8_t tag;
    float x, y, z;
} Vec3P;
static inline int helper_inline(int a) {
    if (a > 0) { return a + 1; }
    return 0;
}
struct Node {
    int id;
    struct Node *next;
    cb_fn_t cb;
};
int api_after_inline(Node_t *n, const Vec3P *v, cb_fn_t cb);
#ifdef __cplusplus
}
#endif
"#,
    )
    .unwrap();
    let bg = Command::new(&bin)
        .args(["bindgen", nasty_h.to_str().unwrap(), "-o", nasty_ph.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bg.status.success(), "bindgen nasty_api.h failed: {}", String::from_utf8_lossy(&bg.stderr));
    let bg_src = fs::read_to_string(&nasty_ph).unwrap();
    assert!(bg_src.contains("pub type cb_fn_t = *u8;"));
    assert!(bg_src.contains("#packed"));
    assert!(bg_src.contains("pub x: f32") && bg_src.contains("pub y: f32") && bg_src.contains("pub z: f32"));
    assert!(bg_src.contains("pub next: *mut Node"));
    assert!(bg_src.contains("fn api_after_inline("));
    let bg_chk = Command::new(&bin)
        .args(["check", nasty_ph.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        bg_chk.status.success(),
        "phasec check nasty_api.ph failed:\n{}\n{bg_src}",
        String::from_utf8_lossy(&bg_chk.stderr)
    );

    // 3. `phasec migrate --verify-equiv` adversarial regressions (C else-if/^=/main, C++ std::vector, Rust u64/paren-recv, Py 2-space/step/ternary/floordiv)
    let c_adv = tmp.path().join("adv.c");
    fs::write(
        &c_adv,
        r#"
#include <stdint.h>
uint32_t branch_xor(uint32_t x, uint32_t y) {
    uint32_t acc = x;
    if (x > 100u) {
        acc ^= y;
    } else if (x > 10u) {
        acc <<= 2u;
    } else {
        acc += y;
    }
    return acc;
}
int main(void) { return 0; }
"#,
    )
    .unwrap();
    let mc = Command::new(&bin)
        .args(["migrate", c_adv.to_str().unwrap(), "-o", tmp.path().join("adv_c.ph").to_str().unwrap(), "--verify-equiv"])
        .output()
        .unwrap();
    assert!(mc.status.success(), "migrate C adv failed:\n{}\n{}", String::from_utf8_lossy(&mc.stdout), String::from_utf8_lossy(&mc.stderr));

    let cpp_adv = tmp.path().join("adv.cpp");
    fs::write(
        &cpp_adv,
        r#"
#include <vector>
double sum_vec(const std::vector<double>& xs) {
    double s = 0.0;
    for (size_t i = 0; i < xs.size(); ++i) {
        if (xs[i] > 0.5) { s += xs[i]; }
        else if (xs[i] < -0.5) { s -= xs[i]; }
        else { s += 0.1; }
    }
    return s;
}
"#,
    )
    .unwrap();
    let mcpp = Command::new(&bin)
        .args(["migrate", cpp_adv.to_str().unwrap(), "-o", tmp.path().join("adv_cpp.ph").to_str().unwrap(), "--verify-equiv"])
        .output()
        .unwrap();
    assert!(mcpp.status.success(), "migrate C++ adv failed:\n{}\n{}", String::from_utf8_lossy(&mcpp.stdout), String::from_utf8_lossy(&mcpp.stderr));

    let rs_adv = tmp.path().join("adv.rs");
    fs::write(
        &rs_adv,
        r#"
pub fn hash64(a: u64, b: u64) -> u64 {
    let x: u64 = (a + 1u64).wrapping_mul(b.wrapping_add(3u64));
    x.rotate_left(13u32).swap_bytes() ^ (x.leading_zeros() as u64)
}
"#,
    )
    .unwrap();
    let mrs = Command::new(&bin)
        .args(["migrate", rs_adv.to_str().unwrap(), "-o", tmp.path().join("adv_rs.ph").to_str().unwrap(), "--verify-equiv"])
        .output()
        .unwrap();
    assert!(mrs.status.success(), "migrate Rust adv failed:\n{}\n{}", String::from_utf8_lossy(&mrs.stdout), String::from_utf8_lossy(&mrs.stderr));

    let py_adv = tmp.path().join("adv.py");
    fs::write(
        &py_adv,
        "def py_edge(a: int, b: int) -> int:\n  s: int = 0\n  for i in range(0, 10, 2):\n    s += i if i > 4 else 1\n  d: int = a // (b if b != 0 else 3)\n  return s + d\n",
    )
    .unwrap();
    let mpy = Command::new(&bin)
        .args(["migrate", py_adv.to_str().unwrap(), "-o", tmp.path().join("adv_py.ph").to_str().unwrap(), "--verify-equiv"])
        .output()
        .unwrap();
    assert!(mpy.status.success(), "migrate Python adv failed:\n{}\n{}", String::from_utf8_lossy(&mpy.stdout), String::from_utf8_lossy(&mpy.stderr));

    // 4. `phasec lift --verify-equiv`: Clang -O2 `sext i1`/neg-GEP/`sdiv` + ARM64 `.o` `sxtw #2` + `sdiv`
    let lift_c = tmp.path().join("lift_edge.c");
    let lift_ll = tmp.path().join("lift_edge.ll");
    let lift_o = tmp.path().join("lift_edge.o");
    fs::write(
        &lift_c,
        r#"
#include <stdint.h>
int32_t orig_sext_div(int32_t a, int32_t b) {
    int32_t mask = -(a > b);
    int32_t d = (b == 0) ? 1 : b;
    return (a / d) ^ mask;
}
int64_t orig_sxtw_idx(int64_t base, int32_t idx) {
    return base + ((int64_t)idx << 2);
}
"#,
    )
    .unwrap();
    assert!(Command::new("clang")
        .args(["-O2", "-mcpu=native", "-S", "-emit-llvm", lift_c.to_str().unwrap(), "-o", lift_ll.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new("clang")
        .args(["-O2", "-mcpu=native", "-c", lift_c.to_str().unwrap(), "-o", lift_o.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let l_ll = Command::new(&bin)
        .args(["lift", lift_ll.to_str().unwrap(), "-o", tmp.path().join("lift_edge_ll.ph").to_str().unwrap(), "--verify-equiv"])
        .output()
        .unwrap();
    assert!(l_ll.status.success(), "lift edge .ll failed:\n{}\n{}", String::from_utf8_lossy(&l_ll.stdout), String::from_utf8_lossy(&l_ll.stderr));
    assert!(String::from_utf8_lossy(&l_ll.stdout).contains("0 bit diffs"));

    let l_o = Command::new(&bin)
        .args(["lift", lift_o.to_str().unwrap(), "-o", tmp.path().join("lift_edge_o.ph").to_str().unwrap(), "--verify-equiv"])
        .output()
        .unwrap();
    assert!(l_o.status.success(), "lift edge .o failed:\n{}\n{}", String::from_utf8_lossy(&l_o.stdout), String::from_utf8_lossy(&l_o.stderr));
    assert!(String::from_utf8_lossy(&l_o.stdout).contains("0 bit diffs"));

    // 5. `phasec evolve` duplicate cap rejection + `agent-spec` surfacing attributes/builtins
    let root = repo_root();
    let ews = tmp.path().join("evolve_dup_ws");
    fs::create_dir_all(ews.join("grammar")).unwrap();
    fs::create_dir_all(ews.join("crates/phase-lexer/src")).unwrap();
    fs::copy(root.join("grammar/phase.y"), ews.join("grammar/phase.y")).unwrap();
    fs::copy(root.join("crates/phase-lexer/src/lib.rs"), ews.join("crates/phase-lexer/src/lib.rs")).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(root.join("demos"), ews.join("demos")).unwrap();
        std::os::unix::fs::symlink(root.join("examples"), ews.join("examples")).unwrap();
    }
    let cap_p = ews.join("cap_dup.phcap.json");
    fs::write(
        &cap_p,
        r##"{
  "cap_id": "cap_dup_check",
  "semver": "1.0.0",
  "title": "Test attr+builtin surfacing & duplicate rejection",
  "grammar_delta": {},
  "witness_v6_spec": { "effect_mask": 1, "float_mode": "strict", "rewrite_rule": "refl_pure" },
  "perf_gate": { "max_regression_pct": 25.0, "extra_check_passes": 0 },
  "cli_capability": {
    "summary": "Custom attr+builtin",
    "attributes": ["#custom_attr"],
    "builtins": ["custom_builtin_op"]
  }
}"##,
    )
    .unwrap();
    let e1 = Command::new(&bin)
        .args(["evolve", "install", cap_p.to_str().unwrap(), "--workspace", ews.to_str().unwrap(), "--format", "json"])
        .output()
        .unwrap();
    assert!(e1.status.success(), "first install failed: {}", String::from_utf8_lossy(&e1.stdout));
    let e2 = Command::new(&bin)
        .args(["evolve", "install", cap_p.to_str().unwrap(), "--workspace", ews.to_str().unwrap(), "--format", "json"])
        .output()
        .unwrap();
    assert!(!e2.status.success(), "duplicate cap_id must be rejected");
    let e2_j: serde_json::Value = serde_json::from_slice(&e2.stdout).unwrap();
    assert_eq!(e2_j["gate_reached"], "GATE0_DUPLICATE_CAP");
    let sp = Command::new(&bin)
        .args(["agent-spec", "--format", "json", "--workspace", ews.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(sp.status.success());
    let sp_j: serde_json::Value = serde_json::from_slice(&sp.stdout).unwrap();
    let attrs: Vec<&str> = sp_j["attributes"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    let prims: Vec<&str> = sp_j["re_primitives"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    assert!(attrs.contains(&"#custom_attr"), "agent-spec must surface installed attr: {attrs:?}");
    assert!(prims.contains(&"custom_builtin_op"), "agent-spec must surface installed builtin: {prims:?}");
}
