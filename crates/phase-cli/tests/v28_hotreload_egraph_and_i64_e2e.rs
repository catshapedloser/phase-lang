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

fn extract_metric_f64(stdout: &str, key: &str) -> f64 {
    let lines: Vec<&str> = stdout.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        if line.trim() == key {
            let val_str = lines
                .get(idx + 1)
                .unwrap_or_else(|| panic!("missing value line after `{key}`"))
                .trim();
            return val_str.parse::<f64>().unwrap_or_else(|e| {
                panic!("failed to parse f64 after `{key}` (`{val_str}`): {e}")
            });
        }
    }
    panic!("metric `{key}` not found in:\n{stdout}");
}

#[test]
fn test_v28_contextually_typed_i64_literal_overflow_and_valid_bounds_e2e() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Compile-fail cases: unsuffixed integer literals > i64::MAX (or < i64::MIN / negative u64)
    //    MUST fail cleanly with [E_INT_LITERAL_OVERFLOW] and NEVER silently wrap negative.
    let overflow_cases = [
        (
            "let_i64_max_plus_1.ph",
            "pub fn main() -> i32 { let _x: i64 = 9223372036854775808; 0i32 }\n",
        ),
        (
            "let_i64_u64_max.ph",
            "pub fn main() -> i32 { let _x: i64 = 18446744073709551615; 0i32 }\n",
        ),
        (
            "let_i64_hex_overflow.ph",
            "pub fn main() -> i32 { let _x: i64 = 0x8000000000000000; 0i32 }\n",
        ),
        (
            "let_default_i64_overflow.ph",
            "pub fn main() -> i32 { let _x = 9223372036854775808; 0i32 }\n",
        ),
        (
            "let_i64_min_minus_1.ph",
            "pub fn main() -> i32 { let _x: i64 = -9223372036854775809; 0i32 }\n",
        ),
        (
            "const_i64_overflow.ph",
            "const C: i64 = 9223372036854775808;\npub fn main() -> i32 { 0i32 }\n",
        ),
        (
            "fn_ret_i64_overflow.ph",
            "fn f() -> i64 { 9223372036854775808 }\npub fn main() -> i32 { let _ = f(); 0i32 }\n",
        ),
        (
            "call_arg_i64_overflow.ph",
            "fn g(a: i64) -> i64 { a }\npub fn main() -> i32 { let _ = g(9223372036854775808); 0i32 }\n",
        ),
        (
            "assign_i64_overflow.ph",
            "pub fn main() -> i32 { let mut x: i64 = 0; x = 9223372036854775808; 0i32 }\n",
        ),
        (
            "binary_i64_overflow.ph",
            "pub fn main() -> i32 { let x: i64 = 1; let _y = x + 9223372036854775808; 0i32 }\n",
        ),
        (
            "alias_i64_overflow.ph",
            "type MyInt = i64;\npub fn main() -> i32 { let _x: MyInt = 9223372036854775808; 0i32 }\n",
        ),
        (
            "match_pat_i64_overflow.ph",
            "pub fn main() -> i32 { let x: i64 = 0; let _r: i64 = match x { 9223372036854775808 => 1, _ => 0 }; 0i32 }\n",
        ),
        (
            "neg_u64_unsuffixed.ph",
            "pub fn main() -> i32 { let _x: u64 = -1; 0i32 }\n",
        ),
        (
            "cmp_both_unsuf.ph",
            "pub fn main() -> i32 { if 9223372036854775808 > 0 { 0i32 } else { 1i32 } }\n",
        ),
        (
            "cmp_eq_expr.ph",
            "pub fn main() -> i32 { let x: i64 = 1; let _b = x == (1 + 9223372036854775808); 0i32 }\n",
        ),
        (
            "shl_rhs.ph",
            "pub fn main() -> i32 { let _x: i64 = 1 << 9223372036854775808; 0i32 }\n",
        ),
        (
            "cast_f64_overflow.ph",
            "pub fn main() -> i32 { let _f: f64 = 9223372036854775808 as f64; 0i32 }\n",
        ),
        (
            "cast_i64_overflow.ph",
            "pub fn main() -> i32 { let _x: i64 = 9223372036854775808 as i64; 0i32 }\n",
        ),
        (
            "expr_stmt_overflow.ph",
            "pub fn main() -> i32 { 9223372036854775808; 0i32 }\n",
        ),
        (
            "match_scrut_overflow.ph",
            "pub fn main() -> i32 { let _r: i64 = match 9223372036854775808 { _ => 0 }; 0i32 }\n",
        ),
        (
            "assert_cmp_overflow.ph",
            "pub fn main() -> i32 { assert(9223372036854775808 > 0); 0i32 }\n",
        ),
    ];

    for (name, src) in overflow_cases {
        let (ok, out) = run_check(src, tmp.path(), name);
        assert!(
            !ok,
            "expected `{name}` to fail check with [E_INT_LITERAL_OVERFLOW], got success:\n{out}"
        );
        assert!(
            out.contains("E_INT_LITERAL_OVERFLOW"),
            "expected [E_INT_LITERAL_OVERFLOW] for `{name}`, got:\n{out}"
        );
    }

    // 2. Positive compile+run E2E under BOTH Release (--opt-level 3) and ASan+UBSan (--sanitize)
    let valid_src = r#"
const K_IMAX: i64 = 9223372036854775807;
const K_IMIN: i64 = -9223372036854775808;
const K_UMAX: u64 = 18446744073709551615;

fn take_i64(a: i64) -> i64 {
  a
}

fn take_u64(a: u64) -> u64 {
  a
}

pub fn main() -> i32 {
  let a: i64 = 9223372036854775807
  let b: i64 = -9223372036854775808
  let c: i64 = 9223372036854775807i64
  let d: u64 = 18446744073709551615
  let e: u64 = 9223372036854775808
  let f: usize = 18446744073709551615
  if a != K_IMAX || b != K_IMIN || c != K_IMAX {
    return 1i32
  }
  if take_i64(9223372036854775807) != K_IMAX || take_i64(-9223372036854775808) != K_IMIN {
    return 2i32
  }
  if d != K_UMAX || e != 9223372036854775808u64 || take_u64(18446744073709551615) != K_UMAX {
    return 3i32
  }
  if f != 18446744073709551615usize {
    return 4i32
  }
  let g_div: u64 = 18446744073709551615 / 3
  let g_shr: u64 = 18446744073709551615 >> 1
  let g_cu1: u64 = 9223372036854775808 as u64
  let g_cu2: u64 = -1 as u64
  if g_div != 6148914691236517205u64 || g_shr != 9223372036854775807u64 {
    return 5i32
  }
  if g_cu1 != 9223372036854775808u64 || g_cu2 != 18446744073709551615u64 {
    return 6i32
  }
  print_str("V28_I64_BOUNDS_OK")
  0i32
}
"#;
    let valid_path = tmp.path().join("valid_bounds.ph");
    fs::write(&valid_path, valid_src).expect("write valid_bounds.ph");

    for (tag, sanitize) in [("rel", false), ("asan", true)] {
        let exe = tmp.path().join(format!("valid_bounds_{tag}"));
        let mut build = Command::new(phasec_bin());
        build.arg("build");
        if sanitize {
            build.arg("--sanitize");
        } else {
            build.args(["--opt-level", "3"]);
        }
        build.args([valid_path.to_str().unwrap(), "-o", exe.to_str().unwrap()]);
        let b = build.output().expect("phasec build valid_bounds");
        assert!(
            b.status.success(),
            "valid_bounds {tag} build failed:\nstdout:{}\nstderr:{}",
            String::from_utf8_lossy(&b.stdout),
            String::from_utf8_lossy(&b.stderr)
        );

        let mut run = Command::new(&exe);
        if sanitize {
            run.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
        }
        let r = run.output().expect("run valid_bounds");
        let stdout = String::from_utf8_lossy(&r.stdout);
        assert!(
            r.status.success() && stdout.contains("V28_I64_BOUNDS_OK"),
            "valid_bounds {tag} run failed (rc={:?}):\nstdout:{stdout}\nstderr:{}",
            r.status.code(),
            String::from_utf8_lossy(&r.stderr)
        );
    }
}

#[test]
fn test_v28_demo13_live_3d_hotreload_e2e() {
    let root = repo_root();
    let demo_dir = root.join("demos/13_phase_live_3d_hotreload");
    let v1 = demo_dir.join("world_v1_sunset.ph");
    let v2 = demo_dir.join("world_v2_aurora_ice.ph");
    let v3 = demo_dir.join("world_v3_quantum_warp.ph");
    let host = demo_dir.join("phase_live_3d_hotreload.ph");

    // 1. All 4 Demo 13 pure-.ph sources must pass `phasec fmt --check` and `phasec check`
    for src in [&v1, &v2, &v3, &host] {
        let fmt = Command::new(phasec_bin())
            .args(["fmt", "--check", src.to_str().unwrap()])
            .output()
            .expect("phasec fmt --check");
        assert!(
            fmt.status.success(),
            "fmt --check failed for {}:\n{}",
            src.display(),
            String::from_utf8_lossy(&fmt.stderr)
        );
        let chk = Command::new(phasec_bin())
            .args(["check", src.to_str().unwrap()])
            .output()
            .expect("phasec check");
        assert!(
            chk.status.success(),
            "check failed for {}:\n{}",
            src.display(),
            String::from_utf8_lossy(&chk.stderr)
        );
    }

    // 2. Verify `phasec emit-ir --dylib` emits ABI descriptor symbol
    let tmp = tempfile::tempdir().expect("tempdir");
    let ir_out = tmp.path().join("v1_plugin.ll");
    let emit_ir = Command::new(phasec_bin())
        .args([
            "emit-ir",
            "--dylib",
            v1.to_str().unwrap(),
            "-o",
            ir_out.to_str().unwrap(),
        ])
        .output()
        .expect("phasec emit-ir --dylib");
    assert!(
        emit_ir.status.success(),
        "emit-ir --dylib failed:\n{}",
        String::from_utf8_lossy(&emit_ir.stderr)
    );
    let ir_txt = fs::read_to_string(&ir_out).expect("read v1_plugin.ll");
    assert!(
        ir_txt.contains("@__phase_plugin_fill_descriptor") && ir_txt.contains("@phase_plugin_step"),
        "expected @__phase_plugin_fill_descriptor and @phase_plugin_step in emitted dylib LLVM IR"
    );

    // 3. Build & execute full 600-frame live hot-reload drive in BOTH Release & ASan+UBSan
    //    Stage transient ~120 KB dylibs on SSD `/tmp` for Release timing (auto-cleaned on drop)
    //    so spinning USB HDD `TMPDIR` never skews < 1 ms swap latency measurements.
    let ssd_tmp = tempfile::tempdir_in("/tmp").expect("ssd tempdir in /tmp");
    for (tag, sanitize) in [("rel", false), ("asan", true)] {
        let work = if sanitize {
            tmp.path().join(format!("run_{tag}"))
        } else {
            ssd_tmp.path().join(format!("run_{tag}"))
        };
        fs::create_dir_all(work.join("renders")).expect("mkdir work/renders");

        for (src, out_name) in [
            (&v1, "world_v1_sunset.dylib"),
            (&v2, "world_v2_aurora_ice.dylib"),
            (&v3, "world_v3_quantum_warp.dylib"),
        ] {
            let mut cmd = Command::new(phasec_bin());
            cmd.args(["build", "--dylib"]);
            if sanitize {
                cmd.arg("--sanitize");
            } else {
                cmd.args(["--opt-level", "3"]);
            }
            cmd.args([
                src.to_str().unwrap(),
                "-o",
                work.join(out_name).to_str().unwrap(),
            ]);
            let b = cmd.output().expect("build dylib");
            assert!(
                b.status.success(),
                "{out_name} {tag} build failed:\nstdout:{}\nstderr:{}",
                String::from_utf8_lossy(&b.stdout),
                String::from_utf8_lossy(&b.stderr)
            );
        }

        let host_exe = work.join("phase_live_3d_hotreload");
        let mut hcmd = Command::new(phasec_bin());
        hcmd.arg("build");
        if sanitize {
            hcmd.arg("--sanitize");
        } else {
            hcmd.args(["--opt-level", "3"]);
        }
        hcmd.args([host.to_str().unwrap(), "-o", host_exe.to_str().unwrap()]);
        let hb = hcmd.output().expect("build host");
        assert!(
            hb.status.success(),
            "host {tag} build failed:\nstdout:{}\nstderr:{}",
            String::from_utf8_lossy(&hb.stdout),
            String::from_utf8_lossy(&hb.stderr)
        );

        // Warm macOS AMFI CDHash cache once on Release before measuring 3-run median swap latency
        if !sanitize {
            let w = Command::new(&host_exe)
                .arg("--no-ppm")
                .current_dir(&work)
                .env("TMPDIR", "/tmp")
                .output()
                .expect("warmup run");
            assert!(w.status.success(), "warmup run failed");
        }

        let trials = if sanitize { 1 } else { 3 };
        let mut swaps_12 = Vec::with_capacity(trials);
        let mut swaps_23 = Vec::with_capacity(trials);
        for trial in 0..trials {
            let mut run = Command::new(&host_exe);
            run.arg("--no-ppm").current_dir(&work).env("TMPDIR", "/tmp");
            if sanitize {
                run.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
            }
            let r = run.output().expect("run Demo 13");
            let stdout = String::from_utf8_lossy(&r.stdout);
            assert!(
                r.status.success(),
                "Demo 13 {tag} trial {trial} failed (rc={:?}):\nstdout:{stdout}\nstderr:{}",
                r.status.code(),
                String::from_utf8_lossy(&r.stderr)
            );

            let swap_12 = extract_metric_f64(&stdout, "swap_v1_to_v2_us:");
            let swap_23 = extract_metric_f64(&stdout, "swap_v2_to_v3_us:");
            let drift_12 = extract_metric_f64(&stdout, "kinematic_drift_v1_to_v2:");
            let drift_23 = extract_metric_f64(&stdout, "kinematic_drift_v2_to_v3:");
            let dropped = extract_metric_f64(&stdout, "dropped_frames_over_16_67ms:");
            let fps = extract_metric_f64(&stdout, "sustained_mean_fps:");
            let kmh = extract_metric_f64(&stdout, "final_hero_kmh:");
            let hr_la = extract_metric_f64(&stdout, "hot_reload_live_allocs:");
            let hr_lb = extract_metric_f64(&stdout, "hot_reload_live_bytes:");
            let gfx_la = extract_metric_f64(&stdout, "gpu_gfx_live_allocs:");

            assert_eq!(drift_12, 0.0, "{tag} V1->V2 drift must be 0.0");
            assert_eq!(drift_23, 0.0, "{tag} V2->V3 drift must be 0.0");
            assert_eq!(hr_la, 0.0, "{tag} hot_reload_live_allocs must be 0");
            assert_eq!(hr_lb, 0.0, "{tag} hot_reload_live_bytes must be 0");
            assert_eq!(gfx_la, 0.0, "{tag} gpu_gfx_live_allocs must be 0");
            assert!(kmh > 220.0, "{tag} expected V3 overdrive > 220 km/h, got {kmh}");
            assert!(fps > 60.0, "{tag} expected > 60 FPS, got {fps}");
            if !sanitize {
                assert_eq!(dropped, 0.0, "Release trial {trial} expected 0 dropped frames, got {dropped}");
            }
            swaps_12.push(swap_12);
            swaps_23.push(swap_23);
        }
        if !sanitize {
            swaps_12.sort_by(|a, b| a.total_cmp(b));
            swaps_23.sort_by(|a, b| a.total_cmp(b));
            let med_12 = swaps_12[swaps_12.len() / 2];
            let med_23 = swaps_23[swaps_23.len() / 2];
            assert!(
                med_12 < 1000.0 && med_23 < 1000.0,
                "Release expected < 1,000 us median live swaps, got V1->V2={med_12} us ({swaps_12:?}), V2->V3={med_23} us ({swaps_23:?})"
            );
        }
    }

    // 4. Adversarial ABI-mismatched `.dylib` rejection against Demo 13's DriftWorld schema
    {
        let abi_dir = tmp.path().join("abi_reject");
        fs::create_dir_all(&abi_dir).expect("mkdir abi_reject");
        let bad_plugin_src = r#"
const PHASE_PLUGIN_VERSION: u32 = 99u32;
soa table DriftWorld {
  px: f32,
  py: f32,
  pz: f32,
  yaw: f32,
  @cold car_id: u64,
}
fn phase_plugin_step(w: &mut DriftWorld, _dt: f32, _frame: u64) {
  for i in 0usize..w.len {
    w.px[i] = w.px[i] + 999.0f32
  }
}
"#;
        let abi_host_src = r#"
soa table DriftWorld {
  px: f32, py: f32, pz: f32, yaw: f32, vx: f32, vy: f32, yr: f32, steer: f32,
  drift_score: f32, boost: f32, grip_mu: f32, world_mode: f32,
  sky_zen_r: f32, sky_zen_g: f32, sky_zen_b: f32,
  sky_hor_r: f32, sky_hor_g: f32, sky_hor_b: f32,
  road_gloss: f32, accent_r: f32, accent_g: f32, accent_b: f32,
  trail_glow: f32, warp_phase: f32,
  @cold car_id: u64, @cold chassis_hash: u64,
}
pub fn main() -> i32 {
  let mut rc_out: i32 = 0i32
  region r {
    let mut w = DriftWorld::new(2usize) in r
    w.px[0usize] = 42.5f32
    w.car_id[0usize] = 10001u64
    let hr: i64 = hot_reload_open("world_v1_sunset.dylib", &w)
    if hr < 1i64 {
      rc_out = 1i32
    } else {
      let bad_rc: i32 = hot_reload_swap(hr, "world_bad_abi.dylib")
      if bad_rc >= 0i32 {
        rc_out = 2i32
      } else if hot_reload_epoch(hr) != 1u64 || hot_reload_plugin_version(hr) != 1u32 {
        rc_out = 3i32
      } else if w.px[0usize] != 42.5f32 || w.car_id[0usize] != 10001u64 {
        rc_out = 4i32
      }
      let _cl: i32 = hot_reload_close(hr)
    }
  }
  if rc_out != 0i32 { return rc_out }
  if hot_reload_live_allocs() != 0i64 || hot_reload_live_bytes() != 0i64 { return 5i32 }
  print_str("DEMO13_ABI_REJECT_OK")
  0i32
}
"#;
        let bad_ph = abi_dir.join("world_bad_abi.ph");
        let host_ph = abi_dir.join("abi_host.ph");
        fs::write(&bad_ph, bad_plugin_src).expect("write bad plugin");
        fs::write(&host_ph, abi_host_src).expect("write abi host");

        for (src, out, is_dylib) in [
            (v1.as_path(), abi_dir.join("world_v1_sunset.dylib"), true),
            (bad_ph.as_path(), abi_dir.join("world_bad_abi.dylib"), true),
            (host_ph.as_path(), abi_dir.join("abi_host"), false),
        ] {
            let mut c = Command::new(phasec_bin());
            c.arg("build");
            if is_dylib {
                c.arg("--dylib");
            }
            c.args(["--opt-level", "3", src.to_str().unwrap(), "-o", out.to_str().unwrap()]);
            let b = c.output().expect("build abi test");
            assert!(
                b.status.success(),
                "build {} failed:\n{}",
                out.display(),
                String::from_utf8_lossy(&b.stderr)
            );
        }
        let r = Command::new(abi_dir.join("abi_host"))
            .current_dir(&abi_dir)
            .env("TMPDIR", "/tmp")
            .output()
            .expect("run abi_host");
        let out_s = String::from_utf8_lossy(&r.stdout);
        assert!(
            r.status.success() && out_s.contains("DEMO13_ABI_REJECT_OK"),
            "Demo 13 ABI-mismatch rejection failed (rc={:?}):\nstdout:{out_s}\nstderr:{}",
            r.status.code(),
            String::from_utf8_lossy(&r.stderr)
        );
    }
}
