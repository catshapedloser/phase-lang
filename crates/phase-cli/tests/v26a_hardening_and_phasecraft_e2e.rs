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

fn read_png_dims(path: &Path) -> (u32, u32) {
    let data = fs::read(path).expect("read png");
    assert!(data.len() >= 24, "png too short: {}", path.display());
    assert_eq!(
        &data[0..8],
        &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a],
        "invalid PNG signature: {}",
        path.display()
    );
    assert_eq!(&data[12..16], b"IHDR", "missing IHDR chunk");
    let w = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
    let h = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
    (w, h)
}

#[test]
fn test_v26a_wave9b_gbnf_edge_cases() {
    let root = repo_root();
    let y_src = fs::read_to_string(root.join("grammar/phase.y")).expect("read grammar/phase.y");
    let lex_src =
        fs::read_to_string(root.join("crates/phase-lexer/src/lib.rs")).expect("read lexer");
    let g = phase_agent::gbnf::generate_gbnf(&y_src, Some(&lex_src)).expect("generate_gbnf");
    assert_eq!(g.lr_cycles, 0, "GBNF must have 0 LR cycles");
    assert_eq!(g.undefined_refs, 0, "GBNF must have 0 undefined refs");
    assert!(g.rule_count >= 500, "unexpected rule count {}", g.rule_count);

    let pure = phase_agent::gbnf::PureGbnfEarley::from_gbnf(&g.parsed).expect("from_gbnf");
    let acc = |s: &str| pure.accepts_rule("root", s).expect("earley root");
    let acc_rule = |r: &str, s: &str| pure.accepts_rule(r, s).expect("earley rule");

    // 9B-1: `>=` after nonterminal `>` (false-accept regressions closed) + exact even-`>>=` parity
    for bad in [
        "type T<A>=i32\n",
        "fn f(a: Box<i32>) { let b: Box<i32>=a }",
        "const X: Vec<i32>=1\n",
        "fn f() { let q: qreg<4>=qreg<4>() }",
        "fn f(a: i32) { let b: fn() -> Box<i32>=a }",
        "fn f(a: i32) { let b: Vec<Box<i32> >=a }",
        "fn f(a: i32) { let b: Vec<Vec<Box<i32>>>=a }",
    ] {
        assert!(
            !acc(bad),
            "9B-1: GBNF must reject `>=` after odd nonterminal `>`: {bad:?}"
        );
    }
    for good in [
        "type T<A> = i32\n",
        "type T=i32\n",
        "fn f(a: Box<i32>) { let b: Box<i32> = a }",
        "const X: Vec<i32> = 1\n",
        "fn f(a: i32) { let b: Box<i32>@gpu=a }",
        "fn f(a: i32) { let b: Vec<Box<i32>>=a }",
        "fn f(a: i32) { let b: Vec<Vec<Vec<Box<i32>>>>=a }",
        "fn f(a: i32) { let b: Vec<Vec<Box<i32> >>=a }",
    ] {
        assert!(
            acc(good),
            "9B-1: GBNF must accept valid spaced/non-gt/even->>= eq: {good:?}"
        );
    }

    // 9B-2: `f16`/`f32`/`f64` excluded from `int-lit-raw`
    for bad_int in ["1f32", "0f64", "1f16", "1_f32"] {
        assert!(
            !acc_rule("int-lit-raw", bad_int),
            "9B-2: int-lit-raw must reject float-suffixed literal {bad_int:?}"
        );
        assert!(
            acc_rule("float-lit-raw", bad_int),
            "9B-2: float-lit-raw must accept {bad_int:?}"
        );
    }
    assert!(
        !acc("fn f(q: qreg<1f32>) {}"),
        "9B-2: qreg<1f32> must be rejected"
    );
    assert!(
        !acc("fn f(x: i32) -> i32 { match x { 1f32 => 0, _ => 1 } }"),
        "9B-2: match 1f32 must be rejected"
    );
    assert!(
        acc("fn f() -> f32 { return 1f32 }"),
        "9B-2: float expr 1f32 must be accepted"
    );
    assert!(
        acc("fn f() -> i32 { return 0x1f32 }"),
        "9B-2: hex literal 0x1f32 must be accepted"
    );

    // 9B-3: Unicode scalar escape bounds (reject D800..DFFF & > 10FFFF & > 6 digits)
    for bad_uni in [
        "fn f() { let s = \"\\u{D800}\" }",
        "fn f() { let s = \"\\u{00D800}\" }",
        "fn f() { let s = \"\\u{0DFFF}\" }",
        "fn f() { let s = \"\\u{110000}\" }",
        "fn f() { let s = \"\\u{FFFFFF}\" }",
        "fn f() { let s = \"\\u{0000041}\" }",
        "fn f() { let c = '\\u{D800}' }",
        "fn f() { let c = '\\u{FFFFFF}' }",
    ] {
        assert!(
            !acc(bad_uni),
            "9B-3: GBNF must reject invalid Unicode scalar: {bad_uni:?}"
        );
    }
    for good_uni in [
        "fn f() { let s = \"\\u{D7FF}\" }",
        "fn f() { let s = \"\\u{E000}\" }",
        "fn f() { let s = \"\\u{10FFFF}\" }",
        "fn f() { let s = \"\\u{01D800}\" }",
        "fn f() { let c = '\\u{D7FF}' }",
        "fn f() { let c = '\\u{E000}' }",
    ] {
        assert!(
            acc(good_uni),
            "9B-3: GBNF must accept valid Unicode scalar: {good_uni:?}"
        );
    }

    // 9B-4: `#attr\n(args)` ASI suppression
    assert!(
        acc("#tile\n(4)\nfn f() {}"),
        "9B-4: #tile\\n(4) item attr must be accepted"
    );
    assert!(
        acc("fn f() {\n#tile\n(4)\nfor i in 0..4 {}\n}"),
        "9B-4: #tile\\n(4) stmt attr must be accepted"
    );

    // 9B-5: standalone `\r` in wsh/wsh1 + `1.5e2e` float suffix parity
    assert!(
        acc("fn f() -> i32 { let\rx = 1\r + 2; return x }"),
        "9B-5: standalone \\r must be accepted in wsh/wsh1"
    );
    assert!(
        acc("fn f() -> f64 { return 1.5e2e }"),
        "9B-5: 1.5e2e must match phase-lexer acceptance"
    );
    assert!(
        !acc("fn f() -> f64 { return 1.5e }"),
        "9B-5: 1.5e without exponent digits must be rejected"
    );
}

#[test]
fn test_v26a_wave9c_runtime_regressions() {
    let root = repo_root();
    let rt_dir = root.join("runtime");
    let tmp = tempfile::tempdir().expect("tempdir");
    let c_path = tmp.path().join("rt_reg_test.c");
    let bin_path = tmp.path().join("rt_reg_test");

    fs::write(
        &c_path,
        r#"
#include "phase_bitnet.h"
#include "phase_hotreload.h"
#include "phase_qtt.h"
#include "phase_rt.h"
#include "phase_sb.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    /* 9C-HR1 / 9C-NEW-4 / 9C-NEW-5: NULL-pointer hardening in phase_hotreload */
    uint8_t digest[32] = {0};
    assert(phase_hotreload_fnv1a64(NULL, 16) == 0xcbf29ce484222325ULL);
    /* sha256(NULL, 4, digest) and sha256(buf, 4, NULL) must NOT crash/UB */
    phase_hotreload_sha256(NULL, 4, digest);
    phase_hotreload_sha256((const uint8_t *)"abc", 3, NULL);
    phase_hotreload_sha256(NULL, 0, digest);

    PhaseAbiFieldDesc ok_fields[1] = {
        { .name = "px", .offset = 0, .size = 4, .align = 4, .type_tag = 1 }
    };
    PhaseAbiFieldDesc bad_fields[1] = {
        { .name = NULL, .offset = 0, .size = 4, .align = 4, .type_tag = 1 }
    };
    PhaseAbiManifest host_abi = {
        .magic = PHASE_HOTRELOAD_MAGIC,
        .abi_version = PHASE_HOTRELOAD_ABI_VERSION,
        .world_size = 64,
        .world_align = 8,
        .region_cacheline_align = PHASE_HOTRELOAD_REGION_ALIGN,
        .field_count = 1,
        .fn_sig_hash = 0x123456789abcdef0ULL,
    };
    assert(phase_hotreload_finalize_manifest(&host_abi, ok_fields, 1) == PHASE_HR_OK);
    PhaseAbiManifest bad_abi = host_abi;
    assert(phase_hotreload_finalize_manifest(&bad_abi, bad_fields, 1) == PHASE_HR_ERR_BAD_FIELDS);

    PhasePluginDescriptor ok_desc = {
        .abi = host_abi,
        .fields = ok_fields,
        .plugin_version = 1,
        .plugin_name = "ok_field",
        .step_fn = (PhasePluginStepFn)(uintptr_t)0x1000,
    };
    PhasePluginDescriptor bad_desc = {
        .abi = host_abi,
        .fields = bad_fields,
        .plugin_version = 1,
        .plugin_name = "bad_null_field",
        .step_fn = (PhasePluginStepFn)(uintptr_t)0x1000,
    };
    /* 9C-HR1 exact regression: host_fields[0].name == NULL AND plugin_fields[0].name == NULL */
    assert(phase_hotreload_verify_descriptor(&host_abi, bad_fields, &ok_desc) == PHASE_HR_ERR_BAD_FIELDS);
    assert(phase_hotreload_verify_descriptor(&host_abi, ok_fields, &bad_desc) == PHASE_HR_ERR_BAD_FIELDS);
    assert(phase_hotreload_open(NULL, 0, ok_fields, 1, 64, 8, PHASE_HOTRELOAD_REGION_ALIGN, host_abi.fn_sig_hash) < 0);
    assert(phase_hotreload_live_allocs() == 0 && phase_hotreload_live_bytes() == 0);

    /* 9C-NEW-2 & 9C-NEW-6: CPU FlashGQA (1e38f & V=NaN) + CPU BitNet GEMV t2/b1 extreme/NaN w_scale */
    {
        float q[4 * 64], k[8 * 64], v[8 * 64], out[4 * 64];
        for (int i = 0; i < 4 * 64; ++i) q[i] = 1e38f;
        for (int i = 0; i < 8 * 64; ++i) { k[i] = 1e38f; v[i] = 1.0f; }
        assert(phase_bitnet_cpu_flash_gqa_decode(q, k, v, out, 4, 1, 64, 8, 8, 0) == 0);
        for (int i = 0; i < 4 * 64; ++i) assert(isfinite(out[i]));
        for (int i = 0; i < 4 * 64; ++i) q[i] = 0.25f;
        for (int i = 0; i < 8 * 64; ++i) { k[i] = 0.25f; v[i] = 1.0f; }
        v[0] = NAN;
        assert(phase_bitnet_cpu_flash_gqa_decode(q, k, v, out, 4, 1, 64, 8, 8, 0) == 0);
        for (int i = 0; i < 4 * 64; ++i) assert(isfinite(out[i]));

        phase_bitnet_t2_t *t2 = phase_bitnet_cpu_t2_new_seeded(16, 32, 42u);
        phase_bitnet_b1_t *b1 = phase_bitnet_cpu_b1_new_seeded(16, 32, 42u);
        float x[32], yt[16], yb[16];
        for (int i = 0; i < 32; ++i) x[i] = 1e38f;
        phase_bitnet_cpu_gemv_t2(t2, x, yt, 1e38f);
        phase_bitnet_cpu_gemv_b1(b1, x, yb, NAN);
        for (int i = 0; i < 16; ++i) {
            assert(isfinite(yt[i]));
            assert(isfinite(yb[i]));
        }
        phase_bitnet_cpu_t2_free(t2);
        phase_bitnet_cpu_b1_free(b1);
        assert(phase_bitnet_cpu_live_allocs() == 0 && phase_bitnet_cpu_live_bytes() == 0);
    }

    /* 9C-QTT2: dyn_gain=1e38f overflow must return -5 (never rc=0 with +Inf) */
    {
        float vol[512], brick[512];
        for (int i = 0; i < 512; ++i) vol[i] = 10.0f;
        int64_t h10 = phase_qtt_cpu_compress(vol, 512u, 8u, 1u, 8u, 1e-4);
        assert(h10 > 0);
        assert(phase_qtt_cpu_decompress_brick(h10, 0, 0, 0, 1e38f, brick, 512u) == -5);
        phase_qtt_cpu_free(h10);
        assert(phase_qtt_cpu_live_allocs() == 0 && phase_qtt_cpu_live_bytes() == 0);
    }

    /* 9C-SB1: Symplectic Bifurcation SME2 vs Portable exact bit parity under 1e38f Euler overflow! */
    {
        const size_t N = 32;
        float H[32];
        uint32_t j_pl[1 * 2 * 1 * 32];
        int8_t j_i8[1 * 8 * 2 * 16 * 4];
        memset(j_pl, 0, sizeof(j_pl));
        for (size_t i = 0; i < N; ++i) H[i] = 1e38f;
        for (size_t i = 0; i < 32u; ++i) j_pl[i] = 0xAAAAAAAAu;
        memset(j_i8, 127, sizeof(j_i8));
        uint32_t ds[32] = {0}, dp[32] = {0}, bs[32] = {0}, bp[32] = {0};
        assert(phase_sb_cpu_dsb_solve_batched(j_pl, H, ds, N, 2u, 1u, 4u, 123ULL, 1e38f, 1e38f, 1.0f, 1e38f, 0.0f, 0.0f, 0.5f, 0) == 0);
        assert(phase_sb_cpu_dsb_solve_batched(j_pl, H, dp, N, 2u, 1u, 4u, 123ULL, 1e38f, 1e38f, 1.0f, 1e38f, 0.0f, 0.0f, 0.5f, 1) == 0);
        assert(phase_sb_cpu_bsb_i8_solve_batched(j_i8, H, bs, N, 1u, 4u, 123ULL, 1e38f, 1e38f, 1.0f, 1e38f, 0.0f, 0.0f, 0.5f, 0) == 0);
        assert(phase_sb_cpu_bsb_i8_solve_batched(j_i8, H, bp, N, 1u, 4u, 123ULL, 1e38f, 1e38f, 1.0f, 1e38f, 0.0f, 0.0f, 0.5f, 1) == 0);
        for (size_t i = 0; i < 32; ++i) {
            assert(ds[i] == dp[i]);
            assert(bs[i] == bp[i]);
        }
        assert(phase_sb_cpu_live_allocs() == 0 && phase_sb_cpu_live_bytes() == 0);
    }

    /* Native phase_write_bytes / phase_read_bytes C ABI edge checks (incl. directory + len=4096) */
    uint8_t dummy[8] = {0, 1, 2, 255, 0, 42, 13, 10};
    uint8_t rbuf[8] = {0};
    char long_path[4097];
    memset(long_path, 'a', 4096);
    long_path[0] = '/';
    long_path[4096] = '\0';
    assert(phase_write_bytes(NULL, 5, dummy, 8) < 0);
    assert(phase_write_bytes("", 0, dummy, 8) < 0);
    assert(phase_write_bytes("a\0b", 3, dummy, 8) < 0);
    assert(phase_write_bytes("/tmp/should_not_open", 20, NULL, 8) < 0);
    assert(phase_write_bytes(long_path, 4096, dummy, 8) == -1);
    assert(phase_write_bytes("/tmp", 4, dummy, 0) < 0);
    assert(phase_read_bytes(NULL, 5, rbuf, 8) < 0);
    assert(phase_read_bytes("", 0, rbuf, 8) < 0);
    assert(phase_read_bytes("a\0b", 3, rbuf, 8) < 0);
    assert(phase_read_bytes("/tmp/should_not_open", 20, NULL, 8) < 0);
    assert(phase_read_bytes(long_path, 4096, rbuf, 8) == -1);
    assert(phase_read_bytes("/tmp", 4, rbuf, 0) < 0);
    assert(phase_read_bytes("/tmp", 4, rbuf, 8) < 0);

    printf("RT_REGRESSIONS_OK\n");
    return 0;
}
"#,
    )
    .expect("write C test");

    let cc = Command::new("clang")
        .args([
            "-O2",
            "-mcpu=native",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-I",
            rt_dir.to_str().unwrap(),
            c_path.to_str().unwrap(),
            rt_dir.join("phase_bitnet.c").to_str().unwrap(),
            rt_dir.join("phase_hotreload.c").to_str().unwrap(),
            rt_dir.join("phase_qtt.c").to_str().unwrap(),
            rt_dir.join("phase_sb.c").to_str().unwrap(),
            rt_dir.join("phase_rt.c").to_str().unwrap(),
            "-framework",
            "Accelerate",
            "-lpthread",
            "-lm",
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("compile runtime regression test");
    assert!(
        cc.status.success(),
        "clang failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&cc.stdout),
        String::from_utf8_lossy(&cc.stderr)
    );

    let run = Command::new(&bin_path)
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .expect("run runtime regression test");
    assert!(
        run.status.success(),
        "runtime regression test failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("RT_REGRESSIONS_OK"));
}

#[test]
fn test_v26a_native_write_read_bytes_e2e() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Negative HIR checks: immutable slice for read_bytes, wrong arity, impure inside par for
    let bad_imm = tmp.path().join("bad_imm.ph");
    fs::write(
        &bad_imm,
        r#"
fn f(buf: &[u8]) -> i64 {
  read_bytes("/tmp/x.bin", buf)
}
pub fn main() -> i32 { 0i32 }
"#,
    )
    .unwrap();
    let st_imm = Command::new(&bin)
        .args(["check", bad_imm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !st_imm.status.success(),
        "read_bytes with immutable &[u8] must fail phasec check"
    );

    let bad_par = tmp.path().join("bad_par.ph");
    fs::write(
        &bad_par,
        r#"
pub fn main() -> i32 {
  region r {
    let mut b = alloc<u8>(4usize) in r
    par for i in 0usize..4usize {
      let _rc: i64 = write_bytes("/tmp/par_bad.bin", b)
    }
  }
  0i32
}
"#,
    )
    .unwrap();
    let st_par = Command::new(&bin)
        .args(["check", bad_par.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !st_par.status.success(),
        "write_bytes inside par for must fail phasec check"
    );

    // 2. Positive Release + ASan+UBSan round-trip + edge cases (empty slice, short read, missing file)
    let data_file = tmp.path().join("io_roundtrip.bin");
    let empty_file = tmp.path().join("io_empty.bin");
    let missing_file = tmp.path().join("does_not_exist_v26a.bin");
    let ph_path = tmp.path().join("io_e2e.ph");
    let ph_src = format!(
        r#"
fn write_helper(p: &str, d: &[u8]) -> i64 {{
  write_bytes(p, d)
}}

pub fn main() -> i32 {{
  region r {{
    let mut wbuf = alloc<u8>(8usize) in r
    wbuf[0] = 0u8
    wbuf[1] = 1u8
    wbuf[2] = 2u8
    wbuf[3] = 255u8
    wbuf[4] = 0u8
    wbuf[5] = 42u8
    wbuf[6] = 13u8
    wbuf[7] = 10u8
    let p_str: str = "{data}"
    let nw: i64 = write_helper(&p_str, wbuf)
    if nw != 8i64 {{ return 1i32 }}

    let mut rbuf = alloc<u8>(16usize) in r
    let nr: i64 = read_bytes("{data}", rbuf)
    if nr != 8i64 {{ return 2i32 }}
    for i in 0usize..8usize {{
      if rbuf[i] != wbuf[i] {{ return 3i32 }}
    }}

    // Short buffer partial read (len 3)
    let mut sbuf = alloc<u8>(3usize) in r
    let ns: i64 = read_bytes("{data}", sbuf)
    if ns != 3i64 {{ return 4i32 }}
    if sbuf[0] != 0u8 || sbuf[1] != 1u8 || sbuf[2] != 2u8 {{ return 5i32 }}

    // Empty 0-byte write & read
    let mut ebuf = alloc<u8>(0usize) in r
    let new0: i64 = write_bytes("{empty}", ebuf)
    if new0 != 0i64 {{ return 6i32 }}
    let ner0: i64 = read_bytes("{empty}", rbuf)
    if ner0 != 0i64 {{ return 7i32 }}

    // Missing file and directory (even with 0-len buffer) return negative errors
    let nmiss: i64 = read_bytes("{missing}", rbuf)
    if !(nmiss < 0i64) {{ return 8i32 }}
    let ndir0: i64 = read_bytes("/tmp", ebuf)
    if !(ndir0 < 0i64) {{ return 9i32 }}
  }}
  print_str("NATIVE_IO_E2E_PASS")
  0i32
}}
"#,
        data = data_file.to_str().unwrap(),
        empty = empty_file.to_str().unwrap(),
        missing = missing_file.to_str().unwrap(),
    );
    fs::write(&ph_path, &ph_src).unwrap();

    for (tag, extra) in [("rel", "--opt-level"), ("asan", "--sanitize")] {
        let exe = tmp.path().join(format!("io_e2e_{tag}"));
        let mut cmd = Command::new(&bin);
        cmd.arg("build");
        if extra == "--opt-level" {
            cmd.args(["--opt-level", "3"]);
        } else {
            cmd.arg("--sanitize");
        }
        cmd.args([ph_path.to_str().unwrap(), "-o", exe.to_str().unwrap()]);
        let b = cmd.output().expect("phasec build io_e2e");
        assert!(
            b.status.success(),
            "io_e2e {tag} build failed:\nstdout:{}\nstderr:{}",
            String::from_utf8_lossy(&b.stdout),
            String::from_utf8_lossy(&b.stderr)
        );
        let r = Command::new(&exe)
            .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
            .output()
            .expect("run io_e2e");
        assert!(
            r.status.success(),
            "io_e2e {tag} run failed (rc={:?}):\nstdout:{}\nstderr:{}",
            r.status.code(),
            String::from_utf8_lossy(&r.stdout),
            String::from_utf8_lossy(&r.stderr)
        );
        assert!(String::from_utf8_lossy(&r.stdout).contains("NATIVE_IO_E2E_PASS"));
    }
}

#[test]
fn test_v26a_migrate_and_lift_auto_format() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. `phasec migrate --lossless --verify-equiv` auto-formats output (passes `phasec fmt --check`)
    let py_src = tmp.path().join("unfmt_kernel.py");
    let mig_ph = tmp.path().join("migrated_auto_fmt.ph");
    fs::write(
        &py_src,
        "def energy_v26a(a: list[float], b: list[float]) -> float:\n    acc: float = 0.0\n    for i in range(len(a)):\n        acc += a[i] * 2.5 + b[i]\n    return acc\n",
    )
    .unwrap();
    let mig = Command::new(&bin)
        .args([
            "migrate",
            py_src.to_str().unwrap(),
            "-o",
            mig_ph.to_str().unwrap(),
            "--lossless",
            "--verify-equiv",
        ])
        .output()
        .expect("phasec migrate");
    assert!(
        mig.status.success(),
        "migrate failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&mig.stdout),
        String::from_utf8_lossy(&mig.stderr)
    );
    let fmt_mig = Command::new(&bin)
        .args(["fmt", "--check", mig_ph.to_str().unwrap()])
        .output()
        .expect("phasec fmt --check migrated");
    assert!(
        fmt_mig.status.success(),
        "migrated .ph was NOT auto-formatted!\nstdout:{}\nstderr:{}\nsrc:\n{}",
        String::from_utf8_lossy(&fmt_mig.stdout),
        String::from_utf8_lossy(&fmt_mig.stderr),
        fs::read_to_string(&mig_ph).unwrap()
    );

    // 2. `phasec lift --verify-equiv` auto-formats output (passes `phasec fmt --check`)
    let ll_src = tmp.path().join("lift_auto_fmt.ll");
    let lift_ph = tmp.path().join("lifted_auto_fmt.ph");
    fs::write(
        &ll_src,
        r#"
define i32 @orig_mix_v26a(i32 %x, i32 %y) {
entry:
  %a = add i32 %x, %y
  %b = xor i32 %a, 305419896
  ret i32 %b
}
"#,
    )
    .unwrap();
    let lift = Command::new(&bin)
        .args([
            "lift",
            ll_src.to_str().unwrap(),
            "-o",
            lift_ph.to_str().unwrap(),
            "--verify-equiv",
        ])
        .output()
        .expect("phasec lift");
    assert!(
        lift.status.success(),
        "lift failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&lift.stdout),
        String::from_utf8_lossy(&lift.stderr)
    );
    assert!(String::from_utf8_lossy(&lift.stdout).contains("0 bit diffs"));
    let fmt_lift = Command::new(&bin)
        .args(["fmt", "--check", lift_ph.to_str().unwrap()])
        .output()
        .expect("phasec fmt --check lifted");
    assert!(
        fmt_lift.status.success(),
        "lifted .ph was NOT auto-formatted!\nstdout:{}\nstderr:{}\nsrc:\n{}",
        String::from_utf8_lossy(&fmt_lift.stdout),
        String::from_utf8_lossy(&fmt_lift.stderr),
        fs::read_to_string(&lift_ph).unwrap()
    );
}

#[test]
fn test_v26a_phasecraft_demo7_release_asan_and_bit_exact() {
    let root = repo_root();
    let bin = phasec_bin();
    let demo_dir = root.join("demos/07_phasecraft_voxel_rewrite");
    let ph_path = demo_dir.join("phasecraft_phase.ph");
    let cpp_path = demo_dir.join("phasecraft_before_oop.cpp");

    let ph_src = fs::read_to_string(&ph_path).expect("read phasecraft_phase.ph");
    assert!(
        !ph_src.lines().any(|line| {
            let trimmed = line.trim_start();
            !trimmed.starts_with("//")
                && (trimmed.contains("extern \"C\"") || trimmed.contains("extern \"c\""))
        }),
        "phasecraft_phase.ph must contain ZERO extern \"C\" declarations"
    );
    assert!(
        ph_src.contains("write_bytes("),
        "phasecraft_phase.ph must use native write_bytes"
    );

    // Verify rendered PNG assets exist and are exact 1280x720
    assert_eq!(
        read_png_dims(&demo_dir.join("renders/phasecraft_3d_world.png")),
        (1280, 720)
    );
    assert_eq!(
        read_png_dims(&demo_dir.join("renders/phasecraft_before_after.png")),
        (1280, 720)
    );

    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Build & run PhaseCraft in Release (--opt-level 3)
    let rel_exe = tmp.path().join("phasecraft_rel");
    let b_rel = Command::new(&bin)
        .args([
            "build",
            "--opt-level",
            "3",
            ph_path.to_str().unwrap(),
            "-o",
            rel_exe.to_str().unwrap(),
        ])
        .output()
        .expect("build phasecraft release");
    assert!(
        b_rel.status.success(),
        "phasecraft Release build failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&b_rel.stdout),
        String::from_utf8_lossy(&b_rel.stderr)
    );
    let r_rel = Command::new(&rel_exe)
        .current_dir(tmp.path())
        .output()
        .expect("run phasecraft release");
    let rel_out = String::from_utf8_lossy(&r_rel.stdout);
    assert!(
        r_rel.status.success(),
        "phasecraft Release run failed:\nstdout:{rel_out}\nstderr:{}",
        String::from_utf8_lossy(&r_rel.stderr)
    );
    assert!(
        rel_out.contains("PARITY_VERDICT: PASS_5_OF_5_BIT_EXACT_ZERO_DRIFT"),
        "missing 5/5 bit-exact verdict:\n{rel_out}"
    );
    assert!(rel_out.contains("2764816"), "expected 2764816 written PPM bytes");

    // 2. Build & run PhaseCraft under ASan + UBSan (--sanitize)
    let asan_exe = tmp.path().join("phasecraft_asan");
    let b_asan = Command::new(&bin)
        .args([
            "build",
            "--sanitize",
            ph_path.to_str().unwrap(),
            "-o",
            asan_exe.to_str().unwrap(),
        ])
        .output()
        .expect("build phasecraft asan");
    assert!(
        b_asan.status.success(),
        "phasecraft ASan build failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&b_asan.stdout),
        String::from_utf8_lossy(&b_asan.stderr)
    );
    let r_asan = Command::new(&asan_exe)
        .current_dir(tmp.path())
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .expect("run phasecraft asan");
    let asan_out = String::from_utf8_lossy(&r_asan.stdout);
    assert!(
        r_asan.status.success(),
        "phasecraft ASan run failed:\nstdout:{asan_out}\nstderr:{}",
        String::from_utf8_lossy(&r_asan.stderr)
    );
    assert!(
        asan_out.contains("PARITY_VERDICT: PASS_5_OF_5_BIT_EXACT_ZERO_DRIFT"),
        "ASan missing 5/5 bit-exact verdict:\n{asan_out}"
    );

    // 3. Cross-verify C++20 OOP baseline matches the exact same 5 canonical hex hashes
    let cpp_exe = tmp.path().join("phasecraft_cpp");
    let cc = Command::new("clang++")
        .args([
            "-std=c++20",
            "-O3",
            "-mcpu=native",
            "-ffp-contract=off",
            cpp_path.to_str().unwrap(),
            "-o",
            cpp_exe.to_str().unwrap(),
        ])
        .output()
        .expect("compile C++ baseline");
    assert!(cc.status.success(), "C++ baseline compile failed");
    let r_cpp = Command::new(&cpp_exe).output().expect("run C++ baseline");
    assert!(r_cpp.status.success(), "C++ baseline run failed");
    let cpp_out = String::from_utf8_lossy(&r_cpp.stdout);
    for hash in [
        "0xeae00a0e48f354af",
        "0xa4a84adc9d269a3b",
        "0xd985b4f4bf1cc83f",
        "0x6673ac7dcff4b3cb",
        "0xc52b9f734bbd2325",
    ] {
        assert!(
            cpp_out.contains(hash),
            "C++ baseline missing canonical hash {hash}:\n{cpp_out}"
        );
    }
}
