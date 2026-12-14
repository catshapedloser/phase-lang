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

fn build_and_run_phase(ph_path: &Path, dir: &Path, stem: &str, args: &[&str]) -> (String, String) {
    let bin = phasec_bin();
    let mut outs = Vec::new();
    for (tag, sanitize) in [("rel", false), ("asan", true)] {
        let exe = dir.join(format!("{stem}_{tag}"));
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
        run.args(args);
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

#[test]
fn test_v26b_part1_math_prng_requires_escapes_and_deref_non_ptr() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. 10A-HIR-1: `a * *2` MUST fail `phasec check` with `[E_DEREF_NON_PTR]`
    let bad_deref = tmp.path().join("bad_deref.ph");
    fs::write(
        &bad_deref,
        "fn f(a: i32) -> i32 {\n  a * *2\n}\npub fn main() -> i32 { f(3i32) }\n",
    )
    .unwrap();
    let chk = Command::new(&bin)
        .args(["check", bad_deref.to_str().unwrap()])
        .output()
        .expect("check bad_deref");
    assert!(!chk.status.success(), "a * *2 must fail phasec check");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    assert!(
        combined.contains("E_DEREF_NON_PTR"),
        "expected [E_DEREF_NON_PTR], got:\n{combined}"
    );

    // 2. Math builtins (atan, atan2, tan, floor, ceil, pow f32+f64), prng_u64 (seq + par for),
    //    `requires x.len >= seq * dim` (zero LLVM basic-block collision!), and `\"` string escapes.
    let ph_path = tmp.path().join("part1_math_req_esc.ph");
    fs::write(
        &ph_path,
        r#"
fn checked_dot(x: &[f32], seq: usize, dim: usize) -> f32
  requires x.len >= seq * dim
{
  let mut acc: f32 = 0.0f32
  for i in 0usize..(seq * dim) {
    acc = acc + x[i]
  }
  acc
}

pub fn main() -> i32 {
  // f64 math builtins
  let a64: f64 = atan(1.0)
  let a264: f64 = atan2(1.0, 1.0)
  let t64: f64 = tan(0.7853981633974483)
  let fl64: f64 = floor(3.7)
  let ce64: f64 = ceil(3.1)
  let pw64: f64 = pow(2.0, 10.0)
  if abs(a64 - 0.7853981633974483) > 1e-9 { return 1i32 }
  if abs(a264 - 0.7853981633974483) > 1e-9 { return 2i32 }
  if abs(t64 - 1.0) > 1e-9 { return 3i32 }
  if abs(fl64 - 3.0) > 1e-12 { return 4i32 }
  if abs(ce64 - 4.0) > 1e-12 { return 5i32 }
  if abs(pw64 - 1024.0) > 1e-9 { return 6i32 }

  // f32 math builtins
  let a32: f32 = atan(1.0f32)
  let a232: f32 = atan2(1.0f32, -1.0f32)
  let t32: f32 = tan(0.78539816f32)
  let fl32: f32 = floor(-2.3f32)
  let ce32: f32 = ceil(-2.3f32)
  let pw32: f32 = pow(3.0f32, 4.0f32)
  if abs(a32 - 0.78539816f32) > 1e-5f32 { return 7i32 }
  if abs(a232 - 2.3561945f32) > 1e-5f32 { return 8i32 }
  if abs(t32 - 1.0f32) > 1e-5f32 { return 9i32 }
  if abs(fl32 + 3.0f32) > 1e-6f32 { return 10i32 }
  if abs(ce32 + 2.0f32) > 1e-6f32 { return 11i32 }
  if abs(pw32 - 81.0f32) > 1e-4f32 { return 12i32 }

  // prng_u64 sequential + inside par for + requires x.len >= seq * dim
  let r0: u64 = prng_u64(42u64, 0u64)
  let r1: u64 = prng_u64(42u64, 1u64)
  if r0 == 0u64 || r0 == r1 { return 13i32 }

  region r {
    let mut rng_out = alloc<u64>(64usize) in r
    par for i in 0usize..64usize {
      rng_out[i] = prng_u64(42u64, i as u64)
    }
    if rng_out[0] != r0 || rng_out[1] != r1 { return 14i32 }

    let mut xs = alloc<f32>(12usize) in r
    for i in 0usize..12usize { xs[i] = 1.5f32 }
    let s: f32 = checked_dot(xs, 3usize, 4usize)
    if abs(s - 18.0f32) > 1e-5f32 { return 15i32 }
  }

  // Escaped quotes in string literal
  print_str("ESCAPED_QUOTE: \"phase_v26b\"")
  print_str("PART1_MATH_REQ_ESC_PASS")
  0i32
}
"#,
    )
    .unwrap();

    let (rel_out, asan_out) = build_and_run_phase(&ph_path, tmp.path(), "part1_math", &[]);
    for out in [&rel_out, &asan_out] {
        assert!(out.contains("ESCAPED_QUOTE: \"phase_v26b\""), "out={out}");
        assert!(out.contains("PART1_MATH_REQ_ESC_PASS"), "out={out}");
    }
}

#[test]
fn test_v26b_part1_par_alias_strided_subslice_stdio_cli_and_agent_spec() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Negative [E_PAR_ALIAS]: c >= stride in row-strided par for MUST fail
    let bad_stride = tmp.path().join("bad_stride.ph");
    fs::write(
        &bad_stride,
        r#"
pub fn main() -> i32 {
  region r {
    let w: usize = 8usize
    let mut rgb = alloc<u8>(w * 4usize * 3usize + 4usize) in r
    par for py in 0usize..4usize {
      for px in 0usize..w {
        rgb[(py * w + px) * 3usize + 0usize] = 1u8
        rgb[(py * w + px) * 3usize + 3usize] = 2u8
      }
    }
  }
  0i32
}
"#,
    )
    .unwrap();
    let st_s = Command::new(&bin)
        .args(["check", bad_stride.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!st_s.status.success(), "c >= stride must fail [E_PAR_ALIAS]");
    let err_s = format!(
        "{}{}",
        String::from_utf8_lossy(&st_s.stdout),
        String::from_utf8_lossy(&st_s.stderr)
    );
    assert!(err_s.contains("E_PAR_ALIAS"), "expected E_PAR_ALIAS:\n{err_s}");

    // 2. Negative [E_PAR_ALIAS]: overlapping par for subslice `&mut pool[k * 8 .. (k + 2) * 8]` MUST fail
    let bad_sub = tmp.path().join("bad_par_subslice.ph");
    fs::write(
        &bad_sub,
        r#"
fn touch(s: &mut [u32]) { s[0] = 7u32 }
pub fn main() -> i32 {
  region r {
    let mut pool = alloc<u32>(64usize) in r
    par for k in 0usize..4usize {
      touch(&mut pool[k * 8usize .. (k + 2usize) * 8usize])
    }
  }
  0i32
}
"#,
    )
    .unwrap();
    let st_sub = Command::new(&bin)
        .args(["check", bad_sub.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !st_sub.status.success(),
        "overlapping par for subslice must fail [E_PAR_ALIAS]"
    );

    // 3. Positive: row-strided `par for` + `&buf[a..b]`/`&mut buf[a..b]` + disjoint `par for` subslice
    //    + `write_stdout_bytes` + `cli_arg_count` + `cli_arg_bytes`
    let good_ph = tmp.path().join("part1_par_sub_cli.ph");
    fs::write(
        &good_ph,
        r#"
fn fill_chunk(chunk: &mut [u32], val: u32) {
  for i in 0usize..chunk.len {
    chunk[i] = val + i as u32
  }
}

fn sum_slice(s: &[u32]) -> u32 {
  let mut acc: u32 = 0u32
  for i in 0usize..s.len {
    acc = acc + s[i]
  }
  acc
}

pub fn main() -> i32 {
  // CLI args check: invoked with `--alpha` `beta123`
  let argc: i64 = cli_arg_count()
  if argc != 3i64 { return 1i32 }

  region r {
    let mut abuf = alloc<u8>(32usize) in r
    let n1: i64 = cli_arg_bytes(1usize, abuf)
    if n1 != 7i64 { return 2i32 }
    // "--alpha"
    if abuf[0] != 45u8 || abuf[2] != 97u8 || abuf[6] != 97u8 { return 3i32 }
    let n2: i64 = cli_arg_bytes(2usize, abuf)
    if n2 != 7i64 { return 4i32 }
    // "beta123"
    if abuf[0] != 98u8 || abuf[4] != 49u8 || abuf[6] != 51u8 { return 5i32 }
    // Short output buffer truncates safely
    let mut sbuf = alloc<u8>(4usize) in r
    let ns: i64 = cli_arg_bytes(2usize, sbuf)
    if ns != 4i64 || sbuf[0] != 98u8 || sbuf[3] != 97u8 { return 6i32 }
    // Out-of-range arg index returns -1
    if cli_arg_bytes(99usize, abuf) != -1i64 { return 7i32 }

    // Row-strided par for injectivity: rgb[(py * w + px) * 3 + c]
    let w: usize = 8usize
    let h: usize = 4usize
    let mut rgb = alloc<u8>(w * h * 3usize) in r
    par for py in 0usize..h {
      for px in 0usize..w {
        let base: usize = (py * w + px) * 3usize
        rgb[base] = (px * 10usize) as u8
        rgb[base + 1usize] = (py * 20usize) as u8
        rgb[base + 2usize] = (px + py) as u8
      }
    }
    if rgb[(3usize * w + 5usize) * 3usize] != 50u8 { return 8i32 }
    if rgb[(3usize * w + 5usize) * 3usize + 1usize] != 60u8 { return 9i32 }
    if rgb[(3usize * w + 5usize) * 3usize + 2usize] != 8u8 { return 10i32 }

    // Disjoint par for subslices & immutable subslices (incl. inclusive `..=` and empty `a..a`)
    let mut pool = alloc<u32>(64usize) in r
    par for k in 0usize..4usize {
      fill_chunk(&mut pool[k * 16usize .. (k + 1usize) * 16usize], (k * 100usize) as u32)
    }
    let s0: u32 = sum_slice(&pool[0usize..4usize])
    let s0_inc: u32 = sum_slice(&pool[0usize..=3usize])
    let s_empty: u32 = sum_slice(&pool[5usize..5usize])
    if s0 != 6u32 || s0_inc != 6u32 || s_empty != 0u32 { return 11i32 }
    if pool[32usize] != 200u32 || pool[63usize] != 315u32 { return 12i32 }

    // write_stdout_bytes raw emission
    let mut msg = alloc<u8>(11usize) in r
    // "RAW_OK_V26B"
    msg[0] = 82u8; msg[1] = 65u8; msg[2] = 87u8; msg[3] = 95u8
    msg[4] = 79u8; msg[5] = 75u8; msg[6] = 95u8; msg[7] = 86u8
    msg[8] = 50u8; msg[9] = 54u8; msg[10] = 66u8
    let nw: i64 = write_stdout_bytes(msg)
    if nw != 11i64 { return 13i32 }
  }
  0i32
}
"#,
    )
    .unwrap();
    let (rel_out, asan_out) =
        build_and_run_phase(&good_ph, tmp.path(), "part1_par_sub_cli", &["--alpha", "beta123"]);
    assert_eq!(rel_out, "RAW_OK_V26B");
    assert_eq!(asan_out, "RAW_OK_V26B");

    // 3b. [E_PAR_ALIAS] soundness & expressiveness regressions:
    //   - Builtin mutable-output race inside `par for` MUST be rejected with [E_PAR_ALIAS]
    //   - `const STRIDE: usize = 3usize` strided `par for` AND local `let base = k * 16usize` subslice MUST pass
    let race_builtin_ph = tmp.path().join("par_builtin_race.ph");
    fs::write(
        &race_builtin_ph,
        r#"
pub fn main() -> i32 {
  region r {
    let mut x = alloc<f32>(4usize) in r
    let mut out = alloc<f32>(4usize) in r
    par for k in 0usize..4usize {
      let _rc: i32 = tensor_softmax_f32(x, out, 1usize, 4usize)
      let _k = k
    }
  }
  0i32
}
"#,
    )
    .unwrap();
    let rb_chk = Command::new(&bin)
        .args(["check", race_builtin_ph.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !rb_chk.status.success(),
        "par for writing shared `out` via tensor_softmax_f32 must fail [E_PAR_ALIAS]"
    );
    let rb_err = format!(
        "{}{}",
        String::from_utf8_lossy(&rb_chk.stdout),
        String::from_utf8_lossy(&rb_chk.stderr)
    );
    assert!(
        rb_err.contains("E_PAR_ALIAS"),
        "expected [E_PAR_ALIAS] on builtin mutable output race, got:\n{rb_err}"
    );

    let const_stride_and_let_sub_ph = tmp.path().join("par_const_stride_and_let_sub.ph");
    fs::write(
        &const_stride_and_let_sub_ph,
        r#"
const STRIDE: usize = 3usize
fn fill_c(dst: &mut [u32], v: u32) {
  for i in 0usize..dst.len { dst[i] = v }
}
pub fn main() -> i32 {
  region r {
    let w: usize = 8usize
    let mut rgb = alloc<u8>(w * 4usize * STRIDE) in r
    par for py in 0usize..4usize {
      for px in 0usize..w {
        let base = (py * w + px) * STRIDE
        rgb[base] = 1u8
        rgb[base + 1usize] = 2u8
        rgb[base + 2usize] = 3u8
      }
    }
    let mut pool = alloc<u32>(64usize) in r
    par for k in 0usize..4usize {
      let base: usize = k * 16usize
      fill_c(&mut pool[base .. base + 16usize], k as u32)
    }
  }
  0i32
}
"#,
    )
    .unwrap();
    let cs_chk = Command::new(&bin)
        .args(["check", const_stride_and_let_sub_ph.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        cs_chk.status.success(),
        "const STRIDE and local `let base = k * 16usize` subslice must pass check:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&cs_chk.stdout),
        String::from_utf8_lossy(&cs_chk.stderr)
    );

    // 4. Out-of-bounds subslice MUST trap cleanly at runtime (non-zero exit)
    let oob_ph = tmp.path().join("oob_subslice.ph");
    fs::write(
        &oob_ph,
        r#"
fn len_of(s: &[u8]) -> usize { s.len }
pub fn main() -> i32 {
  region r {
    let mut b = alloc<u8>(4usize) in r
    let _n: usize = len_of(&b[2usize..9usize])
  }
  0i32
}
"#,
    )
    .unwrap();
    let oob_exe = tmp.path().join("oob_subslice_bin");
    let ob = Command::new(&bin)
        .args(["build", "--sanitize", oob_ph.to_str().unwrap(), "-o", oob_exe.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ob.status.success(), "oob subslice build failed");
    let or = Command::new(&oob_exe)
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .unwrap();
    assert!(!or.status.success(), "OOB subslice must trap at runtime");

    // 5. `phasec agent-spec` reports spec_version == "2.7" and documents all new builtins
    let sp = Command::new(&bin)
        .arg("agent-spec")
        .output()
        .expect("phasec agent-spec");
    assert!(sp.status.success(), "agent-spec failed");
    let sp_json = String::from_utf8_lossy(&sp.stdout);
    let val: serde_json::Value = serde_json::from_str(&sp_json).expect("valid agent-spec JSON");
    assert_eq!(val["spec_version"], "2.7");
    let sigs = val["builtin_signatures"]
        .as_array()
        .expect("builtin_signatures array");
    let joined: String = sigs
        .iter()
        .filter_map(|v| v.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    for required in [
        "atan(",
        "atan2(",
        "tan(",
        "floor(",
        "ceil(",
        "pow(",
        "prng_u64(",
        "write_stdout_bytes(",
        "cli_arg_count(",
        "cli_arg_bytes(",
        "bitnet_gemm_t2_cpu(",
        "mpo_export_f32(",
        "mpo_import_f32(",
        "tensor_rmsnorm_f32(",
        "tensor_silu_mul_f32(",
        "tensor_softmax_f32(",
        "tensor_rope_f32(",
        "tensor_kl_div_f32(",
        "tensor_adamw_f32(",
        "gpu_shader_load(",
        "gpu_dispatch_rgb(",
        "gpu_shader_free(",
        "gpu_gfx_live_allocs(",
    ] {
        assert!(
            joined.contains(required),
            "agent-spec builtin_signatures missing {required}"
        );
    }
}

#[test]
fn test_v26b_part2_native_ml_and_metal_shader_e2e_with_link_isolation() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Pure `.ph` (ZERO extern "C") ML silicon ops:
    //    bitnet_gemm_t2_cpu (bit-exact vs bitnet_gemv_t2_cpu), mpo_export_f32/mpo_import_f32,
    //    tensor_rmsnorm_f32, tensor_silu_mul_f32, tensor_softmax_f32, tensor_rope_f32,
    //    tensor_kl_div_f32 (analytic grad vs central FD < 1e-5!), tensor_adamw_f32.
    let ml_ph = tmp.path().join("part2_native_ml.ph");
    let ml_src = r#"
pub fn main() -> i32 {
  region r {
    // A. Batched BitNet 1.58-bit GEMM bit-exact vs row-wise GEMV
    let rows: usize = 32usize
    let cols: usize = 64usize
    let batch: usize = 4usize
    let mut w_i8 = alloc<i8>(rows * cols) in r
    for i in 0usize..(rows * cols) {
      let m: usize = (i * 7usize + 3usize) % 3usize
      w_i8[i] = if m == 0usize { -1i8 } else if m == 1usize { 0i8 } else { 1i8 }
    }
    let w_t2 = bitnet_pack_t2(w_i8, rows, cols)
    let mut x_batch = alloc<f32>(batch * cols) in r
    let mut y_batch = alloc<f32>(batch * rows) in r
    let mut y_ref = alloc<f32>(rows) in r
    for b in 0usize..batch {
      for c in 0usize..cols {
        x_batch[b * cols + c] = (((b * 31usize + c * 17usize) % 19usize) as f32 - 9.0f32) * 0.125f32
      }
    }
    let rc_gemm: i32 = bitnet_gemm_t2_cpu(w_t2, x_batch, y_batch, batch, 0.75f32)
    if rc_gemm != 0i32 { return 1i32 }
    for b in 0usize..batch {
      bitnet_gemv_t2_cpu(w_t2, &x_batch[b * cols .. (b + 1usize) * cols], y_ref, 0.75f32)
      for rr in 0usize..rows {
        let diff: f32 = abs(y_batch[b * rows + rr] - y_ref[rr])
        if diff != 0.0f32 { return 2i32 }
      }
    }

    // B. MPO export_f32 / import_f32 exact roundtrip
    let h1: i64 = mpo_create(2usize, 2usize, 2usize, 2usize, 2usize, 12345u64)
    let h2: i64 = mpo_create(2usize, 2usize, 2usize, 2usize, 2usize, 99999u64)
    if h1 <= 0i64 || h2 <= 0i64 { return 3i32 }
    let nparams: i64 = mpo_total_params(h1)
    let dim_tot: i64 = mpo_dim_total(h1)
    if nparams <= 0i64 || dim_tot != 16i64 { return 4i32 }
    let mut pbuf = alloc<f32>(nparams as usize) in r
    let nexp: i64 = mpo_export_f32(h1, pbuf)
    if nexp != nparams { return 5i32 }
    let nimp: i64 = mpo_import_f32(h2, pbuf)
    if nimp != nparams { return 6i32 }
    let mut mx = alloc<f32>(16usize) in r
    let mut my1 = alloc<f32>(16usize) in r
    let mut my2 = alloc<f32>(16usize) in r
    for i in 0usize..16usize { mx[i] = (i as f32 + 1.0f32) * 0.1f32 }
    if mpo_forward(h1, mx, my1, 1usize) != 0i32 { return 7i32 }
    if mpo_forward(h2, mx, my2, 1usize) != 0i32 { return 8i32 }
    for i in 0usize..16usize {
      if abs(my1[i] - my2[i]) > 1e-6f32 { return 9i32 }
    }
    let _f1: i32 = mpo_free(h1)
    let _f2: i32 = mpo_free(h2)
    if mpo_live_allocs() != 0i64 { return 10i32 }

    // C. Fused NEON RMSNorm
    let mut rx = alloc<f32>(8usize) in r
    let mut rw = alloc<f32>(4usize) in r
    let mut ro = alloc<f32>(8usize) in r
    rx[0] = 1.0f32; rx[1] = 2.0f32; rx[2] = 3.0f32; rx[3] = 4.0f32
    rx[4] = 2.0f32; rx[5] = 2.0f32; rx[6] = 2.0f32; rx[7] = 2.0f32
    for i in 0usize..4usize { rw[i] = 1.0f32 }
    if tensor_rmsnorm_f32(rx, rw, ro, 2usize, 4usize, 1e-6f32) != 0i32 { return 11i32 }
    // Row 1 is all 2.0 -> rms = 2.0 -> normalized = 1.0
    for i in 4usize..8usize {
      if abs(ro[i] - 1.0f32) > 1e-5f32 { return 12i32 }
    }

    // D. Fused NEON SiLU * up
    let mut gate = alloc<f32>(4usize) in r
    let mut up = alloc<f32>(4usize) in r
    let mut sout = alloc<f32>(4usize) in r
    gate[0] = 0.0f32; gate[1] = 1.0f32; gate[2] = -1.0f32; gate[3] = 2.0f32
    up[0] = 3.0f32; up[1] = 2.0f32; up[2] = 4.0f32; up[3] = 0.5f32
    if tensor_silu_mul_f32(gate, up, sout, 4usize) != 0i32 { return 13i32 }
    // silu(0)*3 = 0, silu(1)*2 = 2/(1+e^-1) ~= 1.4621172
    if abs(sout[0]) > 1e-6f32 { return 14i32 }
    if abs(sout[1] - 1.4621172f32) > 1e-5f32 { return 15i32 }

    // E. Fused NEON Softmax
    let mut sl = alloc<f32>(4usize) in r
    let mut sp = alloc<f32>(4usize) in r
    sl[0] = 1.0f32; sl[1] = 2.0f32; sl[2] = 3.0f32; sl[3] = 4.0f32
    if tensor_softmax_f32(sl, sp, 1usize, 4usize) != 0i32 { return 16i32 }
    let psum: f32 = sp[0] + sp[1] + sp[2] + sp[3]
    if abs(psum - 1.0f32) > 1e-6f32 || !(sp[3] > sp[2] && sp[2] > sp[1]) { return 17i32 }

    // F. Fused NEON RoPE (must preserve vector L2 norm)
    let mut rq = alloc<f32>(8usize) in r
    let mut rk = alloc<f32>(8usize) in r
    for i in 0usize..8usize {
      rq[i] = (i as f32 + 1.0f32) * 0.25f32
      rk[i] = (8usize - i) as f32 * 0.25f32
    }
    let mut qn0: f32 = 0.0f32
    for i in 0usize..8usize { qn0 = qn0 + rq[i] * rq[i] }
    if tensor_rope_f32(rq, rk, 2usize, 2usize, 4usize, 7usize, 10000.0f32) != 0i32 { return 18i32 }
    let mut qn1: f32 = 0.0f32
    for i in 0usize..8usize { qn1 = qn1 + rq[i] * rq[i] }
    if abs(qn0 - qn1) > 1e-5f32 { return 19i32 }

    // G. Fused NEON KL-Divergence + Analytic Gradient vs Central Finite Difference (< 1e-5)
    let mut stu = alloc<f32>(6usize) in r
    let mut tea = alloc<f32>(6usize) in r
    let mut grad_s = alloc<f32>(6usize) in r
    let mut grad_tmp = alloc<f32>(6usize) in r
    stu[0] = 0.4f32; stu[1] = -0.3f32; stu[2] = 0.9f32
    stu[3] = -0.5f32; stu[4] = 0.2f32; stu[5] = 0.1f32
    tea[0] = 1.1f32; tea[1] = 0.2f32; tea[2] = -0.4f32
    tea[3] = 0.3f32; tea[4] = 0.8f32; tea[5] = -0.2f32
    let loss0: f64 = tensor_kl_div_f32(stu, tea, grad_s, 2usize, 3usize, 1.5f32)
    if !(loss0 > 0.0) { return 20i32 }
    let eps_fd: f32 = 1e-3f32
    for j in 0usize..6usize {
      let orig: f32 = stu[j]
      stu[j] = orig + eps_fd
      let lp: f64 = tensor_kl_div_f32(stu, tea, grad_tmp, 2usize, 3usize, 1.5f32)
      stu[j] = orig - eps_fd
      let lm: f64 = tensor_kl_div_f32(stu, tea, grad_tmp, 2usize, 3usize, 1.5f32)
      stu[j] = orig
      let fd: f64 = (lp - lm) / (2.0 * eps_fd as f64)
      if abs(fd - grad_s[j] as f64) > 1e-5 { return 21i32 }
    }

    // H. Fused NEON AdamW step decreases quadratic objective
    let mut params = alloc<f32>(4usize) in r
    let mut grads = alloc<f32>(4usize) in r
    let mut am = alloc<f32>(4usize) in r
    let mut av = alloc<f32>(4usize) in r
    for i in 0usize..4usize {
      params[i] = 2.0f32
      grads[i] = 4.0f32
      am[i] = 0.0f32
      av[i] = 0.0f32
    }
    if tensor_adamw_f32(params, grads, am, av, 4usize, 0.1f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32, 1u64) != 0i32 {
      return 22i32
    }
    if !(params[0] < 1.95f32 && params[0] > 1.80f32) { return 23i32 }

    // I. Adversarial overflow/atomicity guards on fused NEON ops (must fail non-zero & leave outputs untouched)
    let p0_before: f32 = params[0]
    if tensor_adamw_f32(params, grads, am, av, 4usize, 1e30f32, 0.9f32, 0.999f32, 1e-8f32, 1e10f32, 1u64) == 0i32 {
      return 24i32
    }
    if params[0] != p0_before { return 25i32 }
    am[0] = 1e36f32; av[0] = 1e36f32; grads[0] = 1e18f32
    if tensor_adamw_f32(params, grads, am, av, 4usize, 1e-3f32, 0.999f32, 0.999f32, 1e-8f32, 0.0f32, 1u64) == 0i32 {
      return 26i32
    }
    if params[0] != p0_before { return 27i32 }
    let s0_before: f32 = sout[0]
    gate[0] = 1e38f32; up[0] = 1e38f32
    if tensor_silu_mul_f32(gate, up, sout, 4usize) == 0i32 { return 28i32 }
    if sout[0] != s0_before { return 29i32 }
    let ro0_before: f32 = ro[0]
    rx[0] = 10.0f32; rx[1] = 0.0f32; rx[2] = 0.0f32; rx[3] = 0.0f32
    rw[0] = 2e38f32
    if tensor_rmsnorm_f32(rx, rw, ro, 2usize, 4usize, 0.0f32) == 0i32 { return 30i32 }
    if ro[0] != ro0_before { return 31i32 }
    let rq0_before: f32 = rq[0]
    rq[0] = 3e38f32; rq[2] = 3e38f32
    if tensor_rope_f32(rq, rk, 2usize, 2usize, 4usize, 1usize, 10000.0f32) == 0i32 { return 32i32 }
    if rq[0] != 3e38f32 { return 33i32 }
    let _ = rq0_before
  }
  print_str("PART2_NATIVE_ML_PASS")
  0i32
}
"#;
    assert!(!ml_src.contains("extern \"C\""));
    fs::write(&ml_ph, ml_src).unwrap();
    let (ml_rel, ml_asan) = build_and_run_phase(&ml_ph, tmp.path(), "part2_ml", &[]);
    assert!(ml_rel.contains("PART2_NATIVE_ML_PASS"), "ml_rel={ml_rel}");
    assert!(ml_asan.contains("PART2_NATIVE_ML_PASS"), "ml_asan={ml_asan}");

    // Pure-CPU ML binary MUST NOT link Metal or Foundation!
    let otool_cpu = Command::new("otool")
        .args(["-L", tmp.path().join("part2_ml_rel").to_str().unwrap()])
        .output()
        .expect("otool -L cpu binary");
    assert!(otool_cpu.status.success());
    let otool_cpu_s = String::from_utf8_lossy(&otool_cpu.stdout);
    assert!(
        !otool_cpu_s.contains("Metal.framework") && !otool_cpu_s.contains("Foundation.framework"),
        "pure-CPU binary unexpectedly linked Metal/Foundation:\n{otool_cpu_s}"
    );

    // 2. Pure `.ph` (ZERO extern "C") Native Metal Compute Shader E2E (Release + ASan+UBSan)
    let metal_ph = tmp.path().join("part2_metal_shader.ph");
    let metal_src = r##"
pub fn main() -> i32 {
  // Invalid MSL must return negative handle and keep live_allocs == 0
  let bad_sh: i64 = gpu_shader_load("not valid metal syntax {{{", "missing_kernel")
  if !(bad_sh < 0i64) { return 1i32 }
  if gpu_gfx_live_allocs() != 0i64 { return 2i32 }

  let msl: str = "#include <metal_stdlib>\nusing namespace metal;\nkernel void phase_grad_rgb(device uchar *out_rgb [[buffer(0)]], constant float *u [[buffer(1)]], constant uint2 *dims [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {\n  uint w = dims->x;\n  uint h = dims->y;\n  if (gid.x >= w || gid.y >= h) return;\n  uint idx = (gid.y * w + gid.x) * 3u;\n  out_rgb[idx + 0u] = (uchar)min(255u, gid.x * 4u + (uint)u[0]);\n  out_rgb[idx + 1u] = (uchar)min(255u, gid.y * 8u + (uint)u[1]);\n  out_rgb[idx + 2u] = (uchar)min(255u, (uint)u[2]);\n}\n"
  let sh: i64 = gpu_shader_load(&msl, "phase_grad_rgb")
  if sh <= 0i64 { return 3i32 }
  if gpu_gfx_live_allocs() != 1i64 { return 4i32 }

  region r {
    let w: usize = 32usize
    let h: usize = 16usize
    let mut uniforms = alloc<f32>(4usize) in r
    uniforms[0] = 10.0f32
    uniforms[1] = 5.0f32
    uniforms[2] = 177.0f32
    uniforms[3] = 0.0f32
    let mut out_rgb = alloc<u8>(w * h * 3usize) in r
    let rc: i32 = gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h)
    if rc != 0i32 { return 5i32 }

    // Check multiple pixels across grid
    // (x=0, y=0) -> (10, 5, 177)
    if out_rgb[0] != 10u8 || out_rgb[1] != 5u8 || out_rgb[2] != 177u8 { return 6i32 }
    // (x=15, y=7) -> (70, 61, 177)
    let off: usize = (7usize * w + 15usize) * 3usize
    if out_rgb[off] != 70u8 || out_rgb[off + 1usize] != 61u8 || out_rgb[off + 2usize] != 177u8 {
      return 7i32
    }
    // (x=31, y=15) -> (134, 125, 177)
    let off2: usize = (15usize * w + 31usize) * 3usize
    if out_rgb[off2] != 134u8 || out_rgb[off2 + 1usize] != 125u8 || out_rgb[off2 + 2usize] != 177u8 {
      return 8i32
    }
  }

  gpu_shader_free(sh)
  if gpu_gfx_live_allocs() != 0i64 { return 9i32 }
  print_str("PART2_METAL_SHADER_PASS")
  0i32
}
"##;
    assert!(!metal_src.contains("extern \"C\""));
    fs::write(&metal_ph, metal_src).unwrap();
    let (m_rel, m_asan) = build_and_run_phase(&metal_ph, tmp.path(), "part2_metal", &[]);
    assert!(m_rel.contains("PART2_METAL_SHADER_PASS"), "m_rel={m_rel}");
    assert!(m_asan.contains("PART2_METAL_SHADER_PASS"), "m_asan={m_asan}");

    let otool_gpu = Command::new("otool")
        .args(["-L", tmp.path().join("part2_metal_rel").to_str().unwrap()])
        .output()
        .expect("otool -L metal binary");
    assert!(otool_gpu.status.success());
    let otool_gpu_s = String::from_utf8_lossy(&otool_gpu.stdout);
    assert!(
        otool_gpu_s.contains("Metal.framework") && otool_gpu_s.contains("Foundation.framework"),
        "Metal binary must link Metal & Foundation:\n{otool_gpu_s}"
    );
}

#[test]
fn test_v26b_part3_wave10_re_safety_gbnf_migrate_bindgen_lift_and_evolve() {
    let root = repo_root();
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. 10A-RE-1/2: reject overlapping, backwards, overflow, and > i64::MAX #offset
    for (name, src) in [
        (
            "overlap.ph",
            "#repr(C)\nstruct Bad {\n  #offset(0) a: u32,\n  #offset(2) b: u32,\n}\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "backwards.ph",
            "#repr(C)\nstruct Bad {\n  #offset(8) a: u32,\n  #offset(4) b: u32,\n}\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "huge_offset.ph",
            "#repr(C)\nstruct Bad {\n  #offset(9223372036854775808) a: u8,\n}\npub fn main() -> i32 { 0i32 }\n",
        ),
    ] {
        let p = tmp.path().join(name);
        fs::write(&p, src).unwrap();
        let out = Command::new(&bin)
            .args(["check", p.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out.status.success(), "10A-RE must reject {name}");
    }

    // 2. 10A-RE-3: EVERY @phase_region_alloc in emitted IR MUST be NULL-checked -> @phase_trap
    let alloc_ph = tmp.path().join("region_alloc_check.ph");
    let alloc_ll = tmp.path().join("region_alloc_check.ll");
    fs::write(
        &alloc_ph,
        r#"
soa table Items {
  x: f32,
  @cold tag: u64,
}
pub fn main() -> i32 {
  region r {
    let mut a = alloc<u8>(16usize) in r
    let mut b = alloc<f32>(32usize) in r
    let mut t = Items::new(8usize) in r
    a[0] = 1u8; b[0] = 2.0f32; t.x[0] = 3.0f32
  }
  0i32
}
"#,
    )
    .unwrap();
    let eir = Command::new(&bin)
        .args(["emit-ir", alloc_ph.to_str().unwrap(), "-o", alloc_ll.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(eir.status.success(), "emit-ir failed");
    let ir = fs::read_to_string(&alloc_ll).unwrap();
    let lines: Vec<&str> = ir.lines().collect();
    let mut alloc_sites = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        if line.contains("call ") && line.contains("@phase_region_alloc(") {
            alloc_sites += 1;
            let window = lines[idx..(idx + 12).min(lines.len())].join("\n");
            assert!(
                window.contains("icmp eq ptr") && window.contains(", null") && window.contains("@phase_trap"),
                "10A-RE-3: @phase_region_alloc at line {idx} missing NULL->phase_trap guard:\n{window}"
            );
        }
    }
    assert!(alloc_sites >= 4, "expected >= 4 region_alloc calls, saw {alloc_sites}");

    // 3. Wave 10 GBNF divergences (G1, G3, G4-G6/G24, G7, G8, G9/G10/G12, \")
    let y_src = fs::read_to_string(root.join("grammar/phase.y")).unwrap();
    let lex_src = fs::read_to_string(root.join("crates/phase-lexer/src/lib.rs")).unwrap();
    let g = phase_agent::gbnf::generate_gbnf(&y_src, Some(&lex_src)).unwrap();
    assert_eq!(g.lr_cycles, 0);
    assert_eq!(g.undefined_refs, 0);
    let pure = phase_agent::gbnf::PureGbnfEarley::from_gbnf(&g.parsed).unwrap();
    let acc = |s: &str| pure.accepts_rule("root", s).unwrap();
    // G1: soa table attrs restricted to @cold/@hot
    assert!(acc("soa table T { @cold a: i32, @hot b: f32 }\n"));
    assert!(!acc("soa table T { @gpu a: i32 }\n"));
    // G3: `;` allowed inside extern "C"
    assert!(acc("extern \"C\" { fn foo(x: i32) -> i32; fn bar(); }\n"));
    // G4-G6/G24: decimal f16/f32/f64 floats
    assert!(acc("fn f() -> f32 { let a: f16 = 1.5f16; let b: f32 = 2.5f32; let c: f64 = 3.5f64; b }\n"));
    // G7: reject '\u{110000}'
    assert!(!acc("fn f() { let c = '\\u{110000}' }\n"));
    // G8: reject const X: Box<i32>=1
    assert!(!acc("const X: Box<i32>=1\n"));
    // G9/G10/G12: multiline ==, !=, <, <=, >= (operator before newline) accepted; `>\n` rejected per lexer ASI
    assert!(acc("fn f(a: i32, b: i32) -> bool { a ==\n b && a !=\n b && a <\n b && a <=\n b && a >=\n b }\n"));
    assert!(!acc("fn f(a: i32, b: i32) -> bool { return a >\n b }\n"));
    // Escaped quotes inside strings
    assert!(acc("fn f() { let s = \"hi \\\"world\\\"\" }\n"));

    // 4. 10A-MIG-1..5: Python precedence (`a + b // c`), floored `%` (with negative mixed sign!),
    //    `a ** 2`, chained comparisons `0 < x < 10`, C ternary `?:`, C++ bare nested block `{ ... }`
    let py_mig = tmp.path().join("w10_py_edge.py");
    let py_out = tmp.path().join("w10_py_edge.ph");
    fs::write(
        &py_mig,
        r#"def py_w10(a: int, b: int, c: int) -> int:
    q: int = a + b // 3
    q2: int = abs(a + b // 3)
    r: int = b % 5
    p: int = (c ** 2) - (-c ** 2)
    in_rng: int = 1 if 0 < a < 10 else 0
    return q + q2 + r + p + in_rng
"#,
    )
    .unwrap();
    let m_py = Command::new(&bin)
        .args([
            "migrate",
            py_mig.to_str().unwrap(),
            "-o",
            py_out.to_str().unwrap(),
            "--lossless",
            "--verify-equiv",
        ])
        .output()
        .unwrap();
    assert!(
        m_py.status.success(),
        "10A-MIG Python migrate failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&m_py.stdout),
        String::from_utf8_lossy(&m_py.stderr)
    );

    let cpp_mig = tmp.path().join("w10_cpp_edge.cpp");
    let cpp_out = tmp.path().join("w10_cpp_edge.ph");
    fs::write(
        &cpp_mig,
        r#"int cpp_w10(int x, int y) {
    int ans = (x > y) ? (x - y) : (y - x);
    int bonus = 10 + (x > y ? x : y);
    {
        int tmp = ans + bonus + 7;
        ans = tmp * 2;
    }
    return ans;
}
"#,
    )
    .unwrap();
    let m_cpp = Command::new(&bin)
        .args([
            "migrate",
            cpp_mig.to_str().unwrap(),
            "-o",
            cpp_out.to_str().unwrap(),
            "--lossless",
            "--verify-equiv",
        ])
        .output()
        .unwrap();
    assert!(
        m_cpp.status.success(),
        "10A-MIG C++ migrate failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&m_cpp.stdout),
        String::from_utf8_lossy(&m_cpp.stderr)
    );

    // 5. 10A-BG-1/2: bindgen `#define (1u << 16)`, `const char * const *argv`, anon nested struct, bitfields
    let hdr = tmp.path().join("w10_header.h");
    let bg_ph = tmp.path().join("w10_bindings.ph");
    fs::write(
        &hdr,
        r#"
#define W10_FLAG (1u << 16)
#define W10_NEG (-42)

struct W10Packet {
    unsigned int version : 4;
    unsigned int flags : 12;
    unsigned int length : 16;
    struct {
        int x;
        int y;
    } pt;
};

int w10_exec(int argc, const char * const *argv);
"#,
    )
    .unwrap();
    let bg = Command::new(&bin)
        .args(["bindgen", hdr.to_str().unwrap(), "-o", bg_ph.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        bg.status.success(),
        "10A-BG bindgen failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&bg.stdout),
        String::from_utf8_lossy(&bg.stderr)
    );
    let bg_txt = fs::read_to_string(&bg_ph).unwrap();
    assert!(bg_txt.contains("65536"), "expected folded 1u<<16 = 65536:\n{bg_txt}");
    assert!(bg_txt.contains("-42"), "expected folded -42:\n{bg_txt}");
    assert!(bg_txt.contains("_bitfield_"), "expected packed bitfield storage unit:\n{bg_txt}");
    assert!(bg_txt.contains("* *i8"), "expected `const char * const *argv` -> `* *i8`:\n{bg_txt}");
    let bg_chk = Command::new(&bin)
        .args(["check", bg_ph.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        bg_chk.status.success(),
        "bindgen output failed phasec check:\nstdout:{}\nstderr:{}\nsrc:\n{bg_txt}",
        String::from_utf8_lossy(&bg_chk.stdout),
        String::from_utf8_lossy(&bg_chk.stderr)
    );

    // 6. 10A-LIFT-1/2: `sdiv` with `b = 0` safe + CFG loop `phi_swap_cycle` does not hang
    let ll_div = tmp.path().join("w10_sdiv.ll");
    let ph_div = tmp.path().join("w10_sdiv.ph");
    fs::write(
        &ll_div,
        r#"
define i32 @safe_sdiv_w10(i32 %a, i32 %b) {
entry:
  %c = icmp eq i32 %b, 0
  br i1 %c, label %ret0, label %dodiv
ret0:
  ret i32 0
dodiv:
  %q = sdiv i32 %a, %b
  ret i32 %q
}
"#,
    )
    .unwrap();
    let lf_div = Command::new(&bin)
        .args(["lift", ll_div.to_str().unwrap(), "-o", ph_div.to_str().unwrap(), "--verify-equiv"])
        .output()
        .unwrap();
    assert!(
        lf_div.status.success(),
        "10A-LIFT-1 sdiv failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&lf_div.stdout),
        String::from_utf8_lossy(&lf_div.stderr)
    );

    let ll_loop = tmp.path().join("phi_swap_cycle.ll");
    let ph_loop = tmp.path().join("phi_swap_cycle.ph");
    fs::write(
        &ll_loop,
        r#"
define i32 @phi_swap_cycle(i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %a = phi i32 [ 1, %entry ], [ %b, %loop ]
  %b = phi i32 [ 2, %entry ], [ %sum, %loop ]
  %sum = add i32 %a, %b
  %inext = add i32 %i, 1
  %cond = icmp slt i32 %inext, %n
  br i1 %cond, label %loop, label %done
done:
  ret i32 %b
}
"#,
    )
    .unwrap();
    let lf_loop = Command::new(&bin)
        .args(["lift", ll_loop.to_str().unwrap(), "-o", ph_loop.to_str().unwrap(), "--verify-equiv"])
        .output()
        .unwrap();
    assert!(
        lf_loop.status.success(),
        "10A-LIFT-2 phi_swap_cycle failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&lf_loop.stdout),
        String::from_utf8_lossy(&lf_loop.stderr)
    );

    let ll_ult = tmp.path().join("ult_fib64.ll");
    let ph_ult = tmp.path().join("ult_fib64.ph");
    fs::write(
        &ll_ult,
        r#"
define i64 @ult_fib64(i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %a = phi i64 [ 1, %entry ], [ %b, %loop ]
  %b = phi i64 [ 2, %entry ], [ %sum, %loop ]
  %sum = add i64 %a, %b
  %inext = add i64 %i, 1
  %cond = icmp ult i64 %inext, %n
  br i1 %cond, label %loop, label %done
done:
  ret i64 %b
}
"#,
    )
    .unwrap();
    let lf_ult = Command::new(&bin)
        .args(["lift", ll_ult.to_str().unwrap(), "-o", ph_ult.to_str().unwrap(), "--verify-equiv"])
        .output()
        .unwrap();
    assert!(
        lf_ult.status.success(),
        "10A-LIFT unsigned 64-bit loop must not hang or fail:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&lf_ult.stdout),
        String::from_utf8_lossy(&lf_ult.stderr)
    );

    // 7. 10A-EVO-1..7: Real CLI workspace path traversal, Gate 1 Bison conflict, and snapshot swap rejection
    let evo_ws = tmp.path().join("evo_ws");
    fs::create_dir_all(evo_ws.join("grammar")).unwrap();
    fs::create_dir_all(evo_ws.join("crates/phase-lexer/src")).unwrap();
    fs::copy(root.join("grammar/phase.y"), evo_ws.join("grammar/phase.y")).unwrap();
    fs::copy(root.join("grammar/phase.gbnf"), evo_ws.join("grammar/phase.gbnf")).unwrap();
    fs::copy(
        root.join("crates/phase-lexer/src/lib.rs"),
        evo_ws.join("crates/phase-lexer/src/lib.rs"),
    )
    .unwrap();
    let make_cap = |cap_id: &str, req_zero: bool, patch_target: &str, patch_repl: &str| {
        serde_json::json!({
            "schema_version": 1,
            "cap_id": cap_id,
            "semver": "0.1.0",
            "title": "W10 CLI test cap",
            "author_agent": "v26b_e2e",
            "grammar_delta": {
                "new_tokens": [],
                "rule_patch_target": patch_target,
                "rule_patch_replacement": patch_repl,
                "require_zero_conflicts": req_zero,
                "regenerate_gbnf": true
            },
            "witness_v6_spec": {
                "effect_mask": 1,
                "float_mode": "strict",
                "rewrite_rule": "refl_pure",
                "trusted_var_env": {},
                "bijection_verified": true
            },
            "perf_gate": {
                "max_regression_pct": 15.0,
                "extra_check_passes": 0
            },
            "cli_capability": {
                "summary": "test"
            }
        })
        .to_string()
    };

    for bad_id in ["../escape", "bad/slash", "dot..dot", "a b"] {
        let cap_f = tmp.path().join("bad_cap.phcap.json");
        fs::write(&cap_f, make_cap(bad_id, true, "", "")).unwrap();
        for sub in ["propose", "verify", "install"] {
            let out = Command::new(&bin)
                .args([
                    "evolve",
                    sub,
                    cap_f.to_str().unwrap(),
                    "--workspace",
                    evo_ws.to_str().unwrap(),
                ])
                .output()
                .unwrap();
            assert!(!out.status.success(), "10A-EVO-1 {sub} must reject bad cap_id {bad_id:?}");
            let msg = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                msg.contains("E_EVOLVE_INVALID_CAP_ID"),
                "10A-EVO-1 {sub} for {bad_id:?} must emit E_EVOLVE_INVALID_CAP_ID (not clap usage error), got:\n{msg}"
            );
        }
        let rb_bad = Command::new(&bin)
            .args([
                "evolve",
                "rollback",
                "--cap-id",
                bad_id,
                "--workspace",
                evo_ws.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(!rb_bad.status.success(), "10A-EVO-1 rollback must reject {bad_id:?}");
        let rb_msg = format!(
            "{}{}",
            String::from_utf8_lossy(&rb_bad.stdout),
            String::from_utf8_lossy(&rb_bad.stderr)
        );
        assert!(
            rb_msg.contains("E_EVOLVE_INVALID_CAP_ID"),
            "10A-EVO-1 rollback for {bad_id:?} must emit E_EVOLVE_INVALID_CAP_ID, got:\n{rb_msg}"
        );
    }

    // Gate 1 hard Bison conflict enforcement even when `require_zero_conflicts: false`
    let conflict_cap = tmp.path().join("conflict_cap.phcap.json");
    fs::write(
        &conflict_cap,
        make_cap(
            "cap_rr_conflict",
            false,
            "opt_pub\n    : /* empty */\n    | KW_PUB\n    ;",
            "opt_pub\n    : /* empty */\n    | KW_PUB\n    | KW_PUB\n    ;",
        ),
    )
    .unwrap();
    let v_conf = Command::new(&bin)
        .args([
            "evolve",
            "verify",
            conflict_cap.to_str().unwrap(),
            "--workspace",
            evo_ws.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!v_conf.status.success(), "Gate 1 must reject Bison R/R conflicts even with require_zero_conflicts=false");
    let v_conf_msg = format!(
        "{}{}",
        String::from_utf8_lossy(&v_conf.stdout),
        String::from_utf8_lossy(&v_conf.stderr)
    );
    assert!(
        v_conf_msg.contains("E_GATE1_BISON_CONFLICTS") && v_conf_msg.contains("reduce/reduce="),
        "expected E_GATE1_BISON_CONFLICTS with real conflict counts, got:\n{v_conf_msg}"
    );

    // Snapshot swap attack rejection (`gen_0001_cap_a` copied over `gen_0002_cap_b`)
    let cap_a = tmp.path().join("cap_a.phcap.json");
    let cap_b = tmp.path().join("cap_b.phcap.json");
    fs::write(&cap_a, make_cap("cap_a", true, "", "")).unwrap();
    fs::write(&cap_b, make_cap("cap_b", true, "", "")).unwrap();
    for (label, cf) in [("cap_a", &cap_a), ("cap_b", &cap_b)] {
        let ins = Command::new(&bin)
            .args([
                "evolve",
                "install",
                cf.to_str().unwrap(),
                "--workspace",
                evo_ws.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            ins.status.success(),
            "install {label} failed:\nstdout:{}\nstderr:{}",
            String::from_utf8_lossy(&ins.stdout),
            String::from_utf8_lossy(&ins.stderr)
        );
    }
    let snap1 = evo_ws.join(".phase/snapshots/gen_0001_cap_a.json");
    let snap2 = evo_ws.join(".phase/snapshots/gen_0002_cap_b.json");
    let orig_snap2 = fs::read(&snap2).unwrap();
    fs::copy(&snap1, &snap2).unwrap();
    let rb_swap = Command::new(&bin)
        .args([
            "evolve",
            "rollback",
            "--cap-id",
            "cap_b",
            "--workspace",
            evo_ws.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!rb_swap.status.success(), "snapshot swap attack must be rejected!");
    let rb_swap_msg = format!(
        "{}{}",
        String::from_utf8_lossy(&rb_swap.stdout),
        String::from_utf8_lossy(&rb_swap.stderr)
    );
    assert!(
        rb_swap_msg.contains("E_EVOLVE_SNAPSHOT_TAMPERED"),
        "expected E_EVOLVE_SNAPSHOT_TAMPERED on snapshot swap, got:\n{rb_swap_msg}"
    );
    // Restore legitimate snap2 and verify clean LIFO rollback succeeds
    fs::write(&snap2, &orig_snap2).unwrap();
    let rb_ok = Command::new(&bin)
        .args([
            "evolve",
            "rollback",
            "--cap-id",
            "cap_b",
            "--workspace",
            evo_ws.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        rb_ok.status.success(),
        "legitimate rollback failed:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&rb_ok.stdout),
        String::from_utf8_lossy(&rb_ok.stderr)
    );
}

#[test]
fn test_v26b_part4_phasecraft_fmt_no_fallback_and_zero_per_frame_alloc() {
    let root = repo_root();
    let bin = phasec_bin();
    let ph_path = root.join("demos/07_phasecraft_voxel_rewrite/phasecraft_phase.ph");

    // 1. Must pass `phasec fmt --check`
    let fmt = Command::new(&bin)
        .args(["fmt", "--check", ph_path.to_str().unwrap()])
        .output()
        .expect("phasec fmt --check");
    assert!(
        fmt.status.success(),
        "phasecraft_phase.ph must pass `phasec fmt --check`:\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&fmt.stdout),
        String::from_utf8_lossy(&fmt.stderr)
    );

    // 2. Must NOT contain hardcoded external scratch V26A-Verify fallback path
    let src = fs::read_to_string(&ph_path).unwrap();
    assert!(
        !src.contains("V26A-Verify"),
        "phasecraft_phase.ph must not retain V26A-Verify fallback path"
    );

    // 3. Hot per-frame functions must have ZERO `alloc<` or `region ` inside them
    for fn_sig in [
        "fn relight_dirty_par(",
        "fn remesh_dirty_par(",
        "fn detonate_tnt_cluster(",
    ] {
        let start = src.find(fn_sig).expect(fn_sig);
        let next_fn = src[start + fn_sig.len()..]
            .find("\nfn ")
            .map(|i| start + fn_sig.len() + i)
            .unwrap_or(src.len());
        let body = &src[start..next_fn];
        assert!(
            !body.contains("alloc<") && !body.contains("region "),
            "Hot per-frame function {fn_sig} must have ZERO per-frame alloc/region!"
        );
    }

    // 4. Explicit BFS ring-buffer bounds guard present
    assert!(
        src.contains("(tail - head) < 16384usize") || src.contains("tail - head < 16384usize"),
        "expected explicit BFS ring-buffer bounds check in phasecraft_phase.ph"
    );
}

#[test]
fn test_v26c_deep_else_if_debug_cli_verify_and_build_no_stack_overflow() {
    let root = repo_root();
    let bin = phasec_bin();
    let td = tempfile::tempdir().expect("tempdir");

    // 1. Real integrated Demo 10 file (~820 chained `else if`s): debug `phasec` must not stack overflow
    let v2_path = root.join("demos/10_phasedrift_3d/phasedrift_video_render_v2.ph");
    let v2_str = v2_path.to_str().unwrap();
    let v2_graph = td.path().join("v2.phir");
    let v2_bin = td.path().join("v2_bin");
    for args in [
        vec!["check", v2_str],
        vec!["fmt", "--check", v2_str],
        vec!["verify", v2_str],
        vec!["query", v2_str],
        vec!["emit-graph", v2_str, "-o", v2_graph.to_str().unwrap()],
        vec!["build", "--opt-level", "3", v2_str, "-o", v2_bin.to_str().unwrap()],
    ] {
        let out = Command::new(&bin)
            .args(&args)
            .output()
            .expect("run debug phasec");
        assert!(
            out.status.success(),
            "debug phasec {:?} failed (status={:?}):\nstderr:{}",
            args,
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. Synthetic 1,000-branch `else if` chain: check + fmt + verify + build + execute exact tail branch
    let mut src = String::from("fn classify(x: i64) -> i64 {\n  if x == 0i64 {\n    10i64\n");
    for i in 1..1000 {
        src.push_str(&format!(
            "  }} else if x == {i}i64 {{\n    {}i64\n",
            i * 3 + 7
        ));
    }
    src.push_str(
        "  } else {\n    -1i64\n  }\n}\n\npub fn main() -> i32 {\n  let a: i64 = classify(0i64)\n  let b: i64 = classify(999i64)\n  let c: i64 = classify(1234i64)\n  if a == 10i64 && b == 3004i64 && c == -1i64 {\n    0i32\n  } else {\n    1i32\n  }\n}\n",
    );
    let deep_ph = td.path().join("deep_1000.ph");
    fs::write(&deep_ph, &src).unwrap();
    let deep_str = deep_ph.to_str().unwrap();
    let deep_bin = td.path().join("deep_1000_bin");
    for args in [
        vec!["check", deep_str],
        vec!["fmt", "--check", deep_str],
        vec!["verify", deep_str],
        vec!["build", "--opt-level", "3", deep_str, "-o", deep_bin.to_str().unwrap()],
    ] {
        let out = Command::new(&bin)
            .args(&args)
            .output()
            .expect("run debug phasec on deep_1000");
        assert!(
            out.status.success(),
            "debug phasec {:?} failed (status={:?}):\nstderr:{}",
            args,
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let run = Command::new(&deep_bin).output().expect("exec deep_1000_bin");
    assert!(
        run.status.success(),
        "deep_1000_bin returned non-zero: {:?}",
        run.status
    );
}
