use std::process::Command;

use phase_codegen::{
    CompileOptions, Target, compile_to_executable, emit_llvm_ir_with_egraph_toggle,
};

fn build_and_run_bench(
    src: &str,
    tag: &str,
    opt_level: u8,
    enable_egraph: bool,
    sanitize: bool,
) -> (String, String) {
    let tokens = phase_lexer::tokenize(0, src).expect("lex");
    let prog = phase_parser::parse_program(&tokens).expect("parse");
    let hir = phase_hir::check_program(&prog).expect("hir");
    let ir = emit_llvm_ir_with_egraph_toggle(
        &prog,
        &hir,
        Target::NativeArm64,
        &format!("{tag}.ph"),
        sanitize,
        opt_level,
        false,
        enable_egraph,
    )
    .expect("emit ir");

    let tmp = tempfile::tempdir().expect("tempdir");
    let exe = tmp.path().join(tag);
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level,
        sanitize,
        emit_obj: false,
        runtime_c_path: None,
        extra_c_sources: vec![],
    };
    compile_to_executable(&ir, &opts, &exe).expect("compile");

    let mut cmd = Command::new(&exe);
    if sanitize {
        cmd.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
    }
    let out = cmd.output().expect("run");
    assert!(
        out.status.success(),
        "{tag} failed (rc={:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (ir, String::from_utf8_lossy(&out.stdout).into_owned())
}

fn parse_metric(stdout: &str, label: &str) -> f64 {
    let lines: Vec<&str> = stdout.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() == label {
            return lines[i + 1].trim().parse::<f64>().unwrap_or_else(|e| {
                panic!("parse f64 for `{label}` (`{}`): {e}", lines[i + 1])
            });
        }
    }
    panic!("label `{label}` not found in:\n{stdout}");
}

fn parse_i64_metric(stdout: &str, label: &str) -> i64 {
    let lines: Vec<&str> = stdout.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() == label {
            return lines[i + 1].trim().parse::<i64>().unwrap_or_else(|e| {
                panic!("parse i64 for `{label}` (`{}`): {e}", lines[i + 1])
            });
        }
    }
    panic!("label `{label}` not found in:\n{stdout}");
}

#[test]
fn test_v28_egraph_superopt_bit_exact_correctness_and_wallclock_speedup() {
    // Part A: Exhaustive bit-exact integer + strict IEEE-754 float superoptimization correctness
    // Compares E-Graph OFF vs E-Graph ON at -O3 (plus ASan+UBSan) across edge inputs.
    let src_exact = r#"
fn kernel_int_superopt(n: usize) -> u64 {
  let mut acc: u64 = 14695981039346656037u64
  let mut x: u64 = 0x123456789abcdef1u64
  let mut y: u64 = 0xfedcba9876543213u64
  for i in 0usize..n {
    let r = (x << 13u64) | (x >> 51u64)
    let m = r % 64u64
    let d = r / 16u64
    let hx = (r | y) - (r & y)
    let ha = (r & y) + (r | y)
    let h2 = (r ^ y) + ((r & y) << 1u64)
    let fac = r * 5u64 + r * 3u64
    let sh = (r << 2u64) << 3u64
    let inv = (r ^ y) ^ y
    let abs_and = r & (r | y)
    let abs_or = r | (r & y)
    let dm = (!r) & (!y)
    let z = m + d + hx + ha + h2 + fac + sh + inv + abs_and + abs_or + dm + (i as u64)
    acc = (acc ^ z) * 1099511628211u64
    x = r + 0x9e3779b97f4a7c15u64
    y = y ^ z
  }
  acc
}

fn kernel_strict_fp_pow2(n: usize) -> u64 {
  let mut v: f64 = 1234567.890123f64
  let mut acc: f64 = 0.0f64
  for i in 0usize..n {
    let a = v / 8.0f64
    let b = a / 4.0f64
    let c = b / -2.0f64
    acc = acc + c + (i as f64) / 16.0f64
    v = (v + 1.375f64) / 2.0f64 + 1024.0f64
  }
  bitcast_f64_u64(acc)
}

pub fn main() -> i32 {
  let t0: u64 = now_ns()
  let h_int: u64 = kernel_int_superopt(4000000usize)
  let t1: u64 = now_ns()
  let h_fp: u64 = kernel_strict_fp_pow2(4000000usize)
  let t2: u64 = now_ns()
  print_str("INT_HASH_LO")
  print_i64((h_int & 2147483647u64) as i64)
  print_str("INT_HASH_HI")
  print_i64(((h_int >> 32u64) & 2147483647u64) as i64)
  print_str("FP_BITS_LO")
  print_i64((h_fp & 2147483647u64) as i64)
  print_str("FP_BITS_HI")
  print_i64(((h_fp >> 32u64) & 2147483647u64) as i64)
  print_str("INT_MS")
  print_f64((t1 - t0) as f64 / 1000000.0f64)
  print_str("FP_MS")
  print_f64((t2 - t1) as f64 / 1000000.0f64)
  0i32
}
"#;

    let (ir_off, out_off) = build_and_run_bench(src_exact, "v28_exact_off", 3, false, false);
    let (ir_on, out_on) = build_and_run_bench(src_exact, "v28_exact_on", 3, true, false);
    let (_, out_asan) = build_and_run_bench(src_exact, "v28_exact_asan", 3, true, true);
    let (_, out_o0) = build_and_run_bench(src_exact, "v28_exact_o0", 0, false, false);

    // Verify E-Graph IR actually emitted the new superoptimization primitives!
    assert!(ir_on.contains("llvm.fshl.i64"), "expected @llvm.fshl.i64 rotate in E-Graph IR");
    assert!(ir_on.contains("%eg_andmask"), "expected BitAndMask in E-Graph IR");
    assert!(ir_on.contains("%eg_xor"), "expected Hacker's Delight BitXor in E-Graph IR");
    assert!(ir_on.contains("%eg_add"), "expected Hacker's Delight BitAdd in E-Graph IR");
    assert!(ir_on.contains("%eg_fmul_recip"), "expected strict IEEE-754 pow2 MulConstFloat in E-Graph IR");
    assert!(!ir_off.contains("%eg_andmask"), "baseline IR must have E-Graph disabled");

    // Bit-exact 64-bit checksum & IEEE-754 bit-pattern parity across O0, O3-no-egraph, O3-egraph, and ASan!
    for key in ["INT_HASH_LO", "INT_HASH_HI", "FP_BITS_LO", "FP_BITS_HI"] {
        let v_off = parse_i64_metric(&out_off, key);
        let v_on = parse_i64_metric(&out_on, key);
        let v_asan = parse_i64_metric(&out_asan, key);
        let v_o0 = parse_i64_metric(&out_o0, key);
        assert_eq!(v_off, v_on, "bit-exact mismatch on {key}: off={v_off} vs on={v_on}");
        assert_eq!(v_off, v_asan, "bit-exact mismatch on {key}: off={v_off} vs asan={v_asan}");
        assert_eq!(v_off, v_o0, "bit-exact mismatch on {key}: off={v_off} vs o0={v_o0}");
    }

    // Part B: Wall-clock speedup benchmark — E-Graph OFF vs E-Graph ON at IDENTICAL Clang -O3 -mcpu=native!
    // Uses #fast_math FMA/FMS/FNMA + reciprocal division strength reduction inside a heavy serial recurrence
    // (where Clang -O3 without -ffast-math / without E-Graph MUST keep slow serial fdiv + unfused fmul/fsub).
    let src_bench = r#"
#fast_math
fn fast_physics_recurrence(n: usize, seed: f64) -> f64 {
  let mut x: f64 = seed
  let mut y: f64 = seed * 0.75f64 + 1.0f64
  let c1: f64 = 0.999991f64
  let c2: f64 = 0.000013f64
  for i in 0usize..n {
    let d1: f64 = x / 3.0f64
    let d2: f64 = y / 7.0f64
    let d3: f64 = (d1 + d2) / 5.0f64
    let t1: f64 = x * c1 - d3
    let t2: f64 = y - t1 * c2
    let t3: f64 = t1 * c1 + t2
    x = t3 / 3.0f64 + 0.5f64
    y = t2 / 7.0f64 + 0.25f64 + ((i & 7usize) as f64) * 1e-6f64
  }
  x + y
}

pub fn main() -> i32 {
  let warm: f64 = fast_physics_recurrence(50000usize, 1.25f64)
  let t0: u64 = now_ns()
  let res: f64 = fast_physics_recurrence(25000000usize, 1.25f64 + warm * 0.0f64)
  let t1: u64 = now_ns()
  let ms: f64 = (t1 - t0) as f64 / 1000000.0f64
  print_str("RESULT")
  print_f64(res)
  print_str("WALL_MS")
  print_f64(ms)
  0i32
}
"#;

    let (bir_off, bout_off) = build_and_run_bench(src_bench, "v28_bench_off", 3, false, false);
    let (bir_on, bout_on) = build_and_run_bench(src_bench, "v28_bench_on", 3, true, false);
    let (_, bout_o0) = build_and_run_bench(src_bench, "v28_bench_o0", 0, false, false);

    assert!(bir_on.contains("%eg_fmul_recip"), "expected reciprocal fmul in fast_physics_recurrence IR");
    assert!(bir_on.contains("%eg_fms"), "expected hardware FMS (@llvm.fma) in fast_physics_recurrence IR");
    assert!(bir_on.contains("%eg_fnma"), "expected hardware FNMA (@llvm.fma) in fast_physics_recurrence IR");
    assert!(bir_on.contains("%eg_fma"), "expected hardware FMA (@llvm.fma) in fast_physics_recurrence IR");
    assert!(!bir_off.contains("%eg_fmul_recip"));

    let res_off = parse_metric(&bout_off, "RESULT");
    let res_on = parse_metric(&bout_on, "RESULT");
    let ms_off = parse_metric(&bout_off, "WALL_MS");
    let ms_on = parse_metric(&bout_on, "WALL_MS");
    let ms_o0 = parse_metric(&bout_o0, "WALL_MS");

    let int_ms_off = parse_metric(&out_off, "INT_MS");
    let int_ms_o0 = parse_metric(&out_o0, "INT_MS");
    let int_ms_on = parse_metric(&out_on, "INT_MS");
    let fp_ms_off = parse_metric(&out_off, "FP_MS");
    let fp_ms_o0 = parse_metric(&out_o0, "FP_MS");
    let fp_ms_on = parse_metric(&out_on, "FP_MS");

    let rel_err = (res_off - res_on).abs() / res_off.abs().max(1.0);
    assert!(
        rel_err < 1e-10,
        "fast_physics_recurrence diverged: off={res_off} on={res_on} rel_err={rel_err}"
    );
    let egraph_speedup = ms_off / ms_on;
    let o0_vs_o3_speedup = ms_o0 / ms_on;
    eprintln!(
        "[V2.8 E-Graph Bench] fast_physics: O0={ms_o0:.2}ms | O3(EGraph OFF)={ms_off:.2}ms | O3(EGraph ON)={ms_on:.2}ms | EGraph-only speedup={egraph_speedup:.2}x | O0->O3={o0_vs_o3_speedup:.2}x | rel_err={rel_err:.2e}"
    );
    eprintln!(
        "[V2.8 E-Graph Exact] int_superopt: O0={int_ms_o0:.2}ms | O3(OFF)={int_ms_off:.2}ms | O3(ON)={int_ms_on:.2}ms | strict_fp_pow2: O0={fp_ms_o0:.2}ms | O3(OFF)={fp_ms_off:.2}ms | O3(ON)={fp_ms_on:.2}ms [0-bit diff]"
    );
    assert!(
        egraph_speedup > 1.35,
        "expected measurable E-Graph-only speedup > 1.35x at identical -O3, got {egraph_speedup:.2}x (off={ms_off:.2}ms, on={ms_on:.2}ms)"
    );
}

#[test]
fn test_v28_egraph_soundness_traps_ssa_aliases_and_contextual_u64_parity() {
    // 1. Contextual u64 compound div/shr + SSA alias across loop/if mutations + #fast_math IR flags
    let parity_src = r#"
fn bug_for(mut x: i64) -> i64 {
  let a: i64 = x
  for _i in 0usize..1usize {
    x = 100
  }
  a + x
}

fn bug_if(mut x: i64, c: bool) -> i64 {
  let a: i64 = x
  if c {
    x = 100
  }
  a + x
}

#fast_math
fn fast_div2(x: f64) -> f64 {
  x / 2.0
}

pub fn main() -> i32 {
  let u1: u64 = 18446744073709551615 / 3
  let u2: u64 = 18446744073709551615 >> 1
  let z: f64 = 0.0
  let nan_v: f64 = z / z
  let r_nan: f64 = fast_div2(nan_v)
  let nan_ok: i64 = if r_nan == r_nan { 0 } else { 1 }
  print_str("U1")
  print_i64(u1 as i64)
  print_str("U2")
  print_i64(u2 as i64)
  print_str("A_FOR")
  print_i64(bug_for(10))
  print_str("A_IF")
  print_i64(bug_if(10, true))
  print_str("NAN_OK")
  print_i64(nan_ok)
  0i32
}
"#;
    let (_, out_o0) = build_and_run_bench(parity_src, "v28_sound_o0", 0, false, false);
    let (ir_o3, out_o3) = build_and_run_bench(parity_src, "v28_sound_o3", 3, true, false);
    let (_, out_asan) = build_and_run_bench(parity_src, "v28_sound_asan", 3, true, true);

    assert!(
        ir_o3.contains("fmul reassoc contract double"),
        "expected safe `reassoc contract` on #fast_math MulConstFloat (never LLVM `fmul fast`):\n{ir_o3}"
    );
    assert!(
        !ir_o3.contains("fmul fast "),
        "must never emit `fmul fast` (nnan/ninf poison UB):\n{ir_o3}"
    );
    for (k, expected) in [
        ("U1", 6_148_914_691_236_517_205i64),
        ("U2", 9_223_372_036_854_775_807i64),
        ("A_FOR", 110),
        ("A_IF", 110),
        ("NAN_OK", 1),
    ] {
        assert_eq!(parse_i64_metric(&out_o0, k), expected, "O0 mismatch on {k}");
        assert_eq!(parse_i64_metric(&out_o3, k), expected, "O3 mismatch on {k}");
        assert_eq!(parse_i64_metric(&out_asan, k), expected, "ASan mismatch on {k}");
    }

    // 2. Runtime traps inside discarded/reducible subexpressions MUST be preserved at -O3!
    let trap_cases = [
        (
            "shl_trap_shiftleft",
            "fn bad(x: i64, a: i64, s: i64) -> i64 { x * (((a << s) & 0) + 8) }\npub fn main() -> i32 { print_i64(bad(5, 1, 99)); 0i32 }\n",
            "shift count out of bit-width bounds",
        ),
        (
            "shl_trap_bitxor",
            "fn bad(x: i64, y: i64, a: i64, s: i64) -> i64 { (x | (y | ((a << s) & 0))) - (x & (y | ((a << s) & 0))) }\npub fn main() -> i32 { print_i64(bad(7, 3, 1, 99)); 0i32 }\n",
            "shift count out of bit-width bounds",
        ),
        (
            "u8_div_256_zero_trap",
            "fn bad(x: u8, y: u8) -> u8 { y * (((x / 256) * 0u8) + 8u8) }\npub fn main() -> i32 { print_i64(bad(42u8, 3u8) as i64); 0i32 }\n",
            "division by zero",
        ),
        (
            "i8_min_div_255_ovf_trap",
            "fn bad(x: i8, y: i8) -> i8 { y * (((x / 255) * 0i8) + 4i8) }\npub fn main() -> i32 { print_i64(bad(-128i8, 3i8) as i64); 0i32 }\n",
            "signed division overflow",
        ),
    ];

    for (tag, src, expected_msg) in trap_cases {
        let tokens = phase_lexer::tokenize(0, src).expect("lex");
        let prog = phase_parser::parse_program(&tokens).expect("parse");
        let hir = phase_hir::check_program(&prog).expect("hir");
        let ir = emit_llvm_ir_with_egraph_toggle(
            &prog,
            &hir,
            Target::NativeArm64,
            &format!("{tag}.ph"),
            false,
            3,
            false,
            true,
        )
        .expect("emit ir");
        let tmp = tempfile::tempdir().expect("tempdir");
        let exe = tmp.path().join(tag);
        let opts = CompileOptions {
            target: Target::NativeArm64,
            opt_level: 3,
            sanitize: false,
            emit_obj: false,
            runtime_c_path: None,
            extra_c_sources: vec![],
        };
        compile_to_executable(&ir, &opts, &exe).expect("compile");
        let out = Command::new(&exe).output().expect("run");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(expected_msg),
            "{tag} at -O3 MUST trap with `{expected_msg}`, got rc={:?} stdout={} stderr={stderr}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout)
        );
    }
}
