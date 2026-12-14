use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn phasec_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_phasec"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn v24_write_ppm_and_mpo_builtin_type_and_bounds_safety() {
    let phasec = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Negative HIR type/mutability checks for `write_ppm` and `mpo_*`
    let bad_cases = [
        (
            "bad_ppm_elem",
            r#"
fn main() -> i32 {
  region r {
    let buf = alloc<f32>(12usize) in r
    let _rc = write_ppm("/tmp/nope.ppm", 2usize, 2usize, buf)
  }
  0i32
}
"#,
            "E_TYPE_MISMATCH",
        ),
        (
            "bad_mpo_immut_y",
            r#"
fn f(x: &[f32], y: &[f32]) -> i32 {
  let h = mpo_create(2usize, 2usize, 2usize, 2usize, 2usize, 1u64)
  let rc = mpo_forward(h, x, y, 1usize)
  let _ = mpo_free(h)
  rc
}
fn main() -> i32 { 0i32 }
"#,
            "E_TYPE_MISMATCH",
        ),
        (
            "bad_mpo_elem_x",
            r#"
fn f(x: &[i32], y: &mut [f32]) -> i32 {
  let h = mpo_create(2usize, 2usize, 2usize, 2usize, 2usize, 1u64)
  let rc = mpo_forward(h, x, y, 1usize)
  let _ = mpo_free(h)
  rc
}
fn main() -> i32 { 0i32 }
"#,
            "E_TYPE_MISMATCH",
        ),
    ];

    for (name, src, expected_code) in bad_cases {
        let p = tmp.path().join(format!("{name}.ph"));
        fs::write(&p, src).unwrap();
        let out = Command::new(&phasec)
            .args(["check", p.to_str().unwrap(), "--format", "json"])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{name} must fail HIR check");
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let diags = v["diagnostics"].as_array().unwrap();
        assert!(
            diags.iter().any(|d| d["code"] == expected_code),
            "{name}: expected {expected_code}, got {v}"
        );
    }

    // 2. Runtime ASan trap when `write_ppm` receives a short slice (< width * height * 3)
    let trap_src = r#"
fn main() -> i32 {
  region r {
    let buf = alloc<u8>(6usize) in r
    let _rc = write_ppm("/tmp/should_trap.ppm", 4usize, 4usize, buf)
  }
  0i32
}
"#;
    let trap_ph = tmp.path().join("ppm_trap.ph");
    let trap_bin = tmp.path().join("ppm_trap");
    fs::write(&trap_ph, trap_src).unwrap();
    let b = Command::new(&phasec)
        .args(["build", "--sanitize", trap_ph.to_str().unwrap(), "-o", trap_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b.status.success(), "build ppm_trap failed: {}", String::from_utf8_lossy(&b.stderr));
    let run = Command::new(&trap_bin)
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .unwrap();
    assert!(!run.status.success(), "short slice write_ppm MUST trap!");
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("write_ppm"),
        "expected write_ppm trap message, got: {}",
        String::from_utf8_lossy(&run.stderr)
    );

    // 3. Runtime ASan check: mpo_backward_adamw before forward rejected (-7), verify_fd preserves
    //    live forward tape & rejects NaN, and inner-loop unroll.full skips empty/break/region loops!
    let mpo_and_unroll_src = r#"
#simd
#unroll(4)
pub fn inner_loop_edge_cases(out: &mut [i64], n: usize)
  requires n <= out.len
{
  par for i in 0usize..n {
    let mut acc: i64 = 0
    for k in 5usize..=2usize {
      acc += (k as i64) + 100
    }
    for k in 0usize..8usize {
      if k == 3usize {
        break
      }
      acc += k as i64
    }
    for k in 0usize..4usize {
      region r {
        let tmp = alloc<i64>(2usize) in r
        tmp[0] = k as i64
        acc += tmp[0]
      }
    }
    for sub in 0usize..4usize {
      acc += (sub as i64) * 2i64
    }
    out[i] = acc
  }
}

pub fn main() -> i32 {
  let h1: i64 = mpo_create(2usize, 2usize, 2usize, 2usize, 2usize, 77u64)
  let h2: i64 = mpo_create(2usize, 2usize, 2usize, 2usize, 2usize, 77u64)
  if h1 < 1i64 || h2 < 1i64 {
    return 1i32
  }
  region mem {
    let mut x1 = alloc<f32>(64usize) in mem
    let mut x2 = alloc<f32>(64usize) in mem
    let mut y1 = alloc<f32>(64usize) in mem
    let mut dy = alloc<f32>(64usize) in mem
    let mut dx1 = alloc<f32>(64usize) in mem
    let mut dx2 = alloc<f32>(64usize) in mem
    for i in 0usize..64usize {
      x1[i] = 0.25f32 * sin(i as f64) as f32
      x2[i] = 9.0f32 * cos(i as f64) as f32
      dy[i] = 0.1f32
    }
    // backward before forward MUST be rejected (< 0.0)
    if mpo_backward_adamw(h1, x1, dy, dx1, 4usize, 0.01f32, 0.0f32) >= 0.0f64 {
      return 2i32
    }
    if mpo_forward(h1, x1, y1, 4usize) != 0i32 || mpo_forward(h2, x1, y1, 4usize) != 0i32 {
      return 3i32
    }
    // verify_fd with x2 MUST NOT clobber h2's forward tape for x1
    let fd: f64 = mpo_verify_fd(h2, x2, dy, 4usize, 2usize)
    if fd < 0.0f64 || fd > 1e-3f64 {
      return 4i32
    }
    let g1: f64 = mpo_backward_adamw(h1, x1, dy, dx1, 4usize, 0.0f32, 0.0f32)
    let g2: f64 = mpo_backward_adamw(h2, x1, dy, dx2, 4usize, 0.0f32, 0.0f32)
    let mut diff: f64 = g1 - g2
    if diff < 0.0f64 { diff = -diff }
    if g1 <= 0.0f64 || diff > 1e-6f64 {
      return 5i32
    }
    // After lr > 0 weight update, 2nd backward without new forward MUST be rejected
    if mpo_backward_adamw(h1, x1, dy, dx1, 4usize, 0.01f32, 0.0f32) < 0.0f64 {
      return 6i32
    }
    if mpo_backward_adamw(h1, x1, dy, dx1, 4usize, 0.01f32, 0.0f32) >= 0.0f64 {
      return 7i32
    }
    let mut out = alloc<i64>(32usize) in mem
    inner_loop_edge_cases(out, 32usize)
    // Expected: 0 (5..=2) + (0+1+2=3) + (0+1+2+3=6) + (0+2+4+6=12) = 21
    for i in 0usize..32usize {
      if out[i] != 21i64 {
        return 8i32
      }
    }
  }
  if mpo_free(h1) != 0i32 || mpo_free(h2) != 0i32 {
    return 9i32
  }
  if mpo_live_allocs() != 0i64 || mpo_live_bytes() != 0i64 {
    return 10i32
  }
  0i32
}
"#;
    let mu_ph = tmp.path().join("mpo_unroll.ph");
    let mu_ll = tmp.path().join("mpo_unroll.ll");
    let mu_bin = tmp.path().join("mpo_unroll_asan");
    fs::write(&mu_ph, mpo_and_unroll_src).unwrap();
    let ir_out = Command::new(&phasec)
        .args(["emit-ir", "--opt-level", "3", mu_ph.to_str().unwrap(), "-o", mu_ll.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ir_out.status.success(), "emit-ir failed: {}", String::from_utf8_lossy(&ir_out.stderr));
    let ll_txt = fs::read_to_string(&mu_ll).unwrap();
    let unroll_full_cnt = ll_txt.matches("\"llvm.loop.unroll.full\"").count();
    assert_eq!(
        unroll_full_cnt, 1,
        "only the straight-line `for sub in 0..4` loop should get llvm.loop.unroll.full (not 5..=2, break, or region!), got {unroll_full_cnt}"
    );
    let mu_b = Command::new(&phasec)
        .args(["build", "--sanitize", mu_ph.to_str().unwrap(), "-o", mu_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(mu_b.status.success(), "build mpo_unroll failed: {}", String::from_utf8_lossy(&mu_b.stderr));
    let mu_run = Command::new(&mu_bin)
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .unwrap();
    assert!(
        mu_run.status.success(),
        "mpo_unroll ASan run failed (exit={:?}):\n{}",
        mu_run.status.code(),
        String::from_utf8_lossy(&mu_run.stderr)
    );
}

#[test]
fn v24_demo1_swarm_engine_check_fmt_verify_and_png_renders() {
    let phasec = phasec_bin();
    let demo1 = repo_root().join("demos/01_phase_swarm_engine");

    for fname in ["ai_v1_flank.ph", "ai_v2_vortex.ph", "ai_bad_abi.ph", "main.ph"] {
        let p = demo1.join(fname);
        let src = fs::read_to_string(&p).expect("read demo1 file");
        let non_comment_has_extern = src
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .any(|l| l.contains("extern \"C\""));
        assert!(
            !non_comment_has_extern,
            "Demo 1 `{fname}` must be 100% pure native Phase (ZERO extern \"C\")!"
        );
        let chk = Command::new(&phasec)
            .args(["check", p.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(chk.status.success(), "check {fname} failed");
        let fmt = Command::new(&phasec)
            .args(["fmt", p.to_str().unwrap(), "--check"])
            .output()
            .unwrap();
        assert!(fmt.status.success(), "fmt --check {fname} failed");
        if fname != "ai_bad_abi.ph" {
            let ver = Command::new(&phasec)
                .args(["verify", p.to_str().unwrap(), "--format", "json"])
                .output()
                .unwrap();
            assert!(ver.status.success(), "verify {fname} failed");
            let vj: serde_json::Value = serde_json::from_slice(&ver.stdout).unwrap();
            assert_eq!(vj["ok"], true);
            assert!(vj["unproven_contracts"].as_array().unwrap().is_empty());
        }
    }

    // Confirm all 3 visual PNG renders exist and carry valid PNG magic headers
    for img in ["before_hotswap.png", "after_hotswap.png", "qtt_gi_heatmap.png"] {
        let p = demo1.join("renders").join(img);
        let bytes = fs::read(&p).unwrap_or_else(|e| panic!("missing render {}: {e}", p.display()));
        assert!(bytes.len() > 2048, "render {img} unexpectedly tiny ({}B)", bytes.len());
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "render {img} invalid PNG header");
    }

    // Verify pure-CPU `.dylib` builds exclude Metal framework
    let tmp = tempfile::tempdir().unwrap();
    let v1_dylib = tmp.path().join("ai_v1_flank.dylib");
    let b1 = Command::new(&phasec)
        .args([
            "build",
            "--dylib",
            "--opt-level",
            "3",
            demo1.join("ai_v1_flank.ph").to_str().unwrap(),
            "-o",
            v1_dylib.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b1.status.success(), "build v1 dylib failed");
    let otool = Command::new("otool").args(["-L", v1_dylib.to_str().unwrap()]).output().unwrap();
    let libs = String::from_utf8_lossy(&otool.stdout);
    assert!(
        !libs.contains("Metal") && !libs.contains("Accelerate"),
        "plugin dylib must remain pure CPU/NEON without Metal/Accelerate:\n{libs}"
    );

    // End-to-end ASan+UBSan execution of Demo 1 host + all 3 `.dylib`s in isolated temp dir:
    // (1) Missing `ai_bad_abi.dylib` MUST fail with exit code 11 (never false-pass on dlopen -3!)
    // (2) Present `ai_bad_abi.dylib` MUST be rejected for ABI drift (-11) and complete cleanly!
    let d1_run = tmp.path().join("demo1_asan_run");
    fs::create_dir_all(d1_run.join("renders")).unwrap();
    for (src_name, out_name) in [
        ("ai_v1_flank.ph", "ai_v1_flank.dylib"),
        ("ai_v2_vortex.ph", "ai_v2_vortex.dylib"),
    ] {
        let b = Command::new(&phasec)
            .args([
                "build",
                "--dylib",
                "--sanitize",
                demo1.join(src_name).to_str().unwrap(),
                "-o",
                d1_run.join(out_name).to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(b.status.success(), "ASan build {src_name} failed: {}", String::from_utf8_lossy(&b.stderr));
    }
    let host_bin = d1_run.join("demo1_host_asan");
    let bh = Command::new(&phasec)
        .args([
            "build",
            "--sanitize",
            demo1.join("main.ph").to_str().unwrap(),
            "-o",
            host_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(bh.status.success(), "ASan build Demo 1 host failed: {}", String::from_utf8_lossy(&bh.stderr));

    // Only run missing-bad-abi negative check if `/tmp/phase_demo1/ai_bad_abi.dylib` does not exist
    if !PathBuf::from("/tmp/phase_demo1/ai_bad_abi.dylib").exists()
        && !demo1.join("ai_bad_abi.dylib").exists()
    {
        let miss = Command::new(&host_bin)
            .current_dir(&d1_run)
            .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
            .output()
            .unwrap();
        assert_eq!(
            miss.status.code(),
            Some(11),
            "Demo 1 MUST fail with exit 11 when ai_bad_abi.dylib is missing (no false pass on -3)!"
        );
    }

    let bbad = Command::new(&phasec)
        .args([
            "build",
            "--dylib",
            "--sanitize",
            demo1.join("ai_bad_abi.ph").to_str().unwrap(),
            "-o",
            d1_run.join("ai_bad_abi.dylib").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(bbad.status.success(), "ASan build ai_bad_abi.ph failed: {}", String::from_utf8_lossy(&bbad.stderr));

    let run_ok = Command::new(&host_bin)
        .current_dir(&d1_run)
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&run_ok.stdout);
    assert!(
        run_ok.status.success()
            && stdout.contains("=== DEMO 1 PASSED ===")
            && stdout.contains("last_error=\n-11"),
        "Demo 1 ASan E2E failed:\nstdout:\n{stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&run_ok.stderr)
    );
}

#[test]
fn v24_demo3_regenerated_qft16_clifford_t_and_demo32_mps_entangled() {
    let phasec = phasec_bin();
    let demo3 = repo_root().join("demos/03_phase_quantum_studio");

    // 1. Regenerated qft16_clifford_t.qasm must contain ZERO rx/ry/rz gates ([NEW-V21-A])
    let qasm = fs::read_to_string(demo3.join("qft16_clifford_t.qasm")).expect("read qft16");
    assert!(!qasm.contains("rx("), "qft16_clifford_t.qasm contains illegal rx gate!");
    assert!(!qasm.contains("ry("), "qft16_clifford_t.qasm contains illegal ry gate!");
    assert!(!qasm.contains("rz("), "qft16_clifford_t.qasm contains illegal rz gate!");
    assert!(qasm.contains("\nt q[") || qasm.contains("\ntdg q["), "expected Clifford+T T-gates");

    // 2. Demo 3.2 uses genuine entangled PI / 3.0 angle on 26Q #mps(16) ([V21-10])
    let d32 = demo3.join("02_vqe_12q_20q_qlicm_studio.ph");
    let d32_src = fs::read_to_string(&d32).unwrap();
    assert!(d32_src.contains("mps_26q_ansatz(PI / 3.0)"));
    assert!(d32_src.contains("mps_chi > 1usize"));
    let fmt = Command::new(&phasec)
        .args(["fmt", d32.to_str().unwrap(), "--check"])
        .output()
        .unwrap();
    assert!(fmt.status.success(), "Demo 3.2 fmt --check failed");
}

#[test]
fn v24_demo4_ml_trainer_check_fmt_verify_and_asan() {
    let phasec = phasec_bin();
    let demo4 = repo_root().join("demos/04_phase_ml_trainer");

    for fname in ["main.ph", "mpo_swiglu_train.ph"] {
        let p = demo4.join(fname);
        let src = fs::read_to_string(&p).unwrap();
        let non_comment_has_extern = src
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .any(|l| l.contains("extern \"C\""));
        assert!(
            !non_comment_has_extern,
            "Demo 4 `{fname}` must have ZERO extern \"C\""
        );
        assert!(Command::new(&phasec).args(["check", p.to_str().unwrap()]).status().unwrap().success());
        assert!(Command::new(&phasec).args(["fmt", p.to_str().unwrap(), "--check"]).status().unwrap().success());
        let ver = Command::new(&phasec)
            .args(["verify", p.to_str().unwrap(), "--format", "json"])
            .output()
            .unwrap();
        assert!(ver.status.success(), "verify {fname} failed");
        let vj: serde_json::Value = serde_json::from_slice(&ver.stdout).unwrap();
        assert_eq!(vj["ok"], true);
        assert!(vj["unproven_contracts"].as_array().unwrap().is_empty());
    }

    // Build & run full Demo 4 under ASan+UBSan
    let tmp = tempfile::tempdir().unwrap();
    let bin = tmp.path().join("demo4_asan");
    let b = Command::new(&phasec)
        .args([
            "build",
            "--sanitize",
            demo4.join("main.ph").to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b.status.success(), "Demo 4 ASan build failed: {}", String::from_utf8_lossy(&b.stderr));
    let run = Command::new(&bin)
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && stdout.contains("=== DEMO 4 PASSED ==="),
        "Demo 4 ASan run failed:\nstdout:\n{stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn v24_demo5_agent_autopilot_phpt_verify_and_asan() {
    let phasec = phasec_bin();
    let demo5 = repo_root().join("demos/05_phase_agent_autopilot");
    let tmp = tempfile::tempdir().unwrap();

    // 1. Draft fails check with E_NO_ACTIVE_REGION
    let chk_d = Command::new(&phasec)
        .args(["check", demo5.join("draft.ph").to_str().unwrap(), "--format", "json"])
        .output()
        .unwrap();
    assert!(!chk_d.status.success());
    let dj: serde_json::Value = serde_json::from_slice(&chk_d.stdout).unwrap();
    assert!(dj["diagnostics"].as_array().unwrap().iter().any(|d| d["code"] == "E_NO_ACTIVE_REGION"));

    // 2. Binary CRC-32C PHPT patch applies cleanly & 1-bit flip is rejected
    let out_rep = tmp.path().join("repaired.ph");
    let ap = Command::new(&phasec)
        .args([
            "patch",
            demo5.join("draft.ph").to_str().unwrap(),
            "--patch",
            demo5.join("repair.phpt").to_str().unwrap(),
            "-o",
            out_rep.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(ap.status.success(), "repair.phpt apply failed");

    let mut corrupt = fs::read(demo5.join("repair.phpt")).unwrap();
    corrupt[16] ^= 0x80;
    let corrupt_p = tmp.path().join("corrupt.phpt");
    fs::write(&corrupt_p, corrupt).unwrap();
    let bad = Command::new(&phasec)
        .args([
            "patch",
            demo5.join("draft.ph").to_str().unwrap(),
            "--patch",
            corrupt_p.to_str().unwrap(),
            "-o",
            tmp.path().join("bad.ph").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success(), "corrupt PHPT must be rejected");

    // 3. `repaired.ph` and `best.ph` pass fmt --check, verify (0 unproven), and ASan+UBSan
    for fname in ["repaired.ph", "best.ph"] {
        let p = demo5.join(fname);
        let src = fs::read_to_string(&p).unwrap();
        assert!(!src.contains("extern \"C\""));
        assert!(Command::new(&phasec).args(["fmt", p.to_str().unwrap(), "--check"]).status().unwrap().success());
        let ver = Command::new(&phasec)
            .args(["verify", p.to_str().unwrap(), "--format", "json"])
            .output()
            .unwrap();
        assert!(ver.status.success(), "verify {fname} failed");
        let vj: serde_json::Value = serde_json::from_slice(&ver.stdout).unwrap();
        assert_eq!(vj["ok"], true);
        assert!(vj["unproven_contracts"].as_array().unwrap().is_empty());
    }

    let best_asan = tmp.path().join("demo5_best_asan");
    let b = Command::new(&phasec)
        .args([
            "build",
            "--sanitize",
            demo5.join("best.ph").to_str().unwrap(),
            "-o",
            best_asan.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b.status.success(), "Demo 5 best.ph ASan build failed");
    let run = Command::new(&best_asan)
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "Demo 5 best.ph ASan run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}
