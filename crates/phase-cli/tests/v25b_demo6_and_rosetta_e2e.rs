use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn phasec_bin() -> PathBuf {
    let rel = repo_root().join("target/release/phasec");
    if rel.exists() {
        return rel;
    }
    PathBuf::from(env!("CARGO_BIN_EXE_phasec"))
}

fn parse_hi_lo_hex(stdout: &str, marker: &str) -> String {
    let lines: Vec<&str> = stdout.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    let idx = lines
        .iter()
        .position(|l| *l == marker)
        .unwrap_or_else(|| panic!("missing marker `{marker}` in stdout:\n{stdout}"));
    let hi: u64 = lines[idx + 1]
        .parse::<i64>()
        .unwrap_or_else(|e| panic!("bad hi after `{marker}`: {e}\n{stdout}"))
        as u64;
    let lo: u64 = lines[idx + 2]
        .parse::<i64>()
        .unwrap_or_else(|e| panic!("bad lo after `{marker}`: {e}\n{stdout}"))
        as u64;
    format!("0x{:016x}", (hi << 32) | (lo & 0xffff_ffff))
}

fn parse_after_marker_f64(stdout: &str, marker: &str) -> f64 {
    let lines: Vec<&str> = stdout.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    let idx = lines
        .iter()
        .position(|l| *l == marker)
        .unwrap_or_else(|| panic!("missing marker `{marker}` in stdout:\n{stdout}"));
    lines[idx + 1]
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad f64 after `{marker}`: {e}\n{stdout}"))
}

#[test]
fn test_v25b_demo6a_megabase_release_and_asan_parity() {
    let root = repo_root();
    let bin = phasec_bin();
    let demo_dir = root.join("demos/06_laggy_game_and_software_killer");
    let ph_src = demo_dir.join("phase_megabase_killer.ph");
    let cpp_src = demo_dir.join("legacy_megabase_oop.cpp");
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. `phasec check` & `phasec fmt --check`
    for sub in [&["check"][..], &["fmt", "--check"][..]] {
        let mut cmd = Command::new(&bin);
        cmd.args(sub).arg(&ph_src);
        let out = cmd.output().expect("phasec check/fmt");
        assert!(
            out.status.success(),
            "phasec {:?} failed:\nstdout: {}\nstderr: {}",
            sub,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. Compile legacy C++20 baseline honestly with `-O3 -mcpu=native`
    let cpp_bin = tmp.path().join("legacy_megabase_oop");
    let c_build = Command::new("clang++")
        .args([
            "-std=c++20",
            "-O3",
            "-mcpu=native",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-Wall",
            "-Wextra",
            "-Werror",
        ])
        .arg(&cpp_src)
        .arg("-o")
        .arg(&cpp_bin)
        .output()
        .expect("compile legacy_megabase_oop.cpp");
    assert!(
        c_build.status.success(),
        "clang++ failed: {}",
        String::from_utf8_lossy(&c_build.stderr)
    );

    // 3. Compile Phase Release & ASan+UBSan binaries
    let ph_rel = tmp.path().join("phase_megabase_rel");
    let ph_asan = tmp.path().join("phase_megabase_asan");
    let b_rel = Command::new(&bin)
        .args(["build", "--opt-level", "3"])
        .arg(&ph_src)
        .arg("-o")
        .arg(&ph_rel)
        .output()
        .expect("build demo6a release");
    assert!(
        b_rel.status.success(),
        "demo6a release build failed: {}",
        String::from_utf8_lossy(&b_rel.stderr)
    );
    let b_asan = Command::new(&bin)
        .args(["build", "--sanitize", "--opt-level", "2"])
        .arg(&ph_src)
        .arg("-o")
        .arg(&ph_asan)
        .output()
        .expect("build demo6a asan");
    assert!(
        b_asan.status.success(),
        "demo6a asan build failed: {}",
        String::from_utf8_lossy(&b_asan.stderr)
    );

    // 4. Execute legacy baseline + Phase Release + Phase ASan+UBSan
    let cpp_run = Command::new(&cpp_bin).output().expect("run legacy_megabase_oop");
    assert!(cpp_run.status.success());
    let cpp_out = String::from_utf8_lossy(&cpp_run.stdout);
    let legacy_phys = cpp_out
        .lines()
        .find_map(|l| l.strip_prefix("phys_checksum="))
        .expect("legacy phys_checksum")
        .trim()
        .to_string();
    let legacy_cold = cpp_out
        .lines()
        .find_map(|l| l.strip_prefix("cold_checksum="))
        .expect("legacy cold_checksum")
        .trim()
        .to_string();

    // Run Phase inside tmp dir (uses `/tmp/demo6a_before_after.ppm` fallback, never mutating repo renders)
    let rel_run = Command::new(&ph_rel)
        .current_dir(tmp.path())
        .output()
        .expect("run demo6a release");
    let rel_out = String::from_utf8_lossy(&rel_run.stdout);
    assert!(
        rel_run.status.success(),
        "demo6a release failed:\nstdout: {rel_out}\nstderr: {}",
        String::from_utf8_lossy(&rel_run.stderr)
    );
    assert!(rel_out.contains("=== DEMO 6A PASSED ==="));
    assert_eq!(parse_hi_lo_hex(&rel_out, "phys_checksum_hi_lo:"), legacy_phys);
    assert_eq!(parse_hi_lo_hex(&rel_out, "cold_checksum_hi_lo:"), legacy_cold);
    let p50_ms = parse_after_marker_f64(&rel_out, "p50_ms:");
    assert!(p50_ms < 5.0, "expected Phase Demo 6A p50 < 5.0 ms, got {p50_ms}");

    let asan_run = Command::new(&ph_asan)
        .current_dir(tmp.path())
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .expect("run demo6a asan");
    let asan_out = String::from_utf8_lossy(&asan_run.stdout);
    assert!(
        asan_run.status.success(),
        "demo6a asan failed:\nstdout: {asan_out}\nstderr: {}",
        String::from_utf8_lossy(&asan_run.stderr)
    );
    assert!(asan_out.contains("=== DEMO 6A PASSED ==="));
    assert_eq!(parse_hi_lo_hex(&asan_out, "phys_checksum_hi_lo:"), legacy_phys);
    assert_eq!(parse_hi_lo_hex(&asan_out, "cold_checksum_hi_lo:"), legacy_cold);
}

#[test]
fn test_v25b_demo6b_python_migrate_verify_equiv_and_4k_parity() {
    let root = repo_root();
    let bin = phasec_bin();
    let demo_dir = root.join("demos/06_laggy_game_and_software_killer");
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Real `phasec migrate legacy_pipeline.py -o ... --lossless --verify-equiv`
    let mig_out = tmp.path().join("migrated_pipeline.ph");
    let m = Command::new(&bin)
        .args(["migrate"])
        .arg(demo_dir.join("legacy_pipeline.py"))
        .args(["-o", mig_out.to_str().unwrap(), "--lossless", "--verify-equiv"])
        .output()
        .expect("phasec migrate demo6b");
    let m_stdout = String::from_utf8_lossy(&m.stdout);
    assert!(
        m.status.success(),
        "phasec migrate demo6b failed:\nstdout: {m_stdout}\nstderr: {}",
        String::from_utf8_lossy(&m.stderr)
    );
    assert!(m_stdout.contains("2 fn(s), 64/64 differential vectors matched (0 mismatches)"));
    assert!(mig_out.with_extension("phir").exists(), "expected lossless .phir");

    // 2. Check & fmt-check `phase_pipeline_4k.ph`, AND compile+run BOTH `phase_pipeline_4k.ph`
    //    AND a freshly concatenated driver directly wrapping the live `phasec migrate` output!
    let ph_4k = demo_dir.join("phase_pipeline_4k.ph");
    let chk = Command::new(&bin).args(["check"]).arg(&ph_4k).output().expect("check 4k");
    assert!(chk.status.success(), "{}", String::from_utf8_lossy(&chk.stderr));
    let fmt_chk = Command::new(&bin)
        .args(["fmt", "--check"])
        .arg(&ph_4k)
        .output()
        .expect("fmt --check 4k");
    assert!(fmt_chk.status.success(), "{}", String::from_utf8_lossy(&fmt_chk.stderr));

    // Dynamically concatenate freshly migrated `migrated_pipeline.ph` with a minimal 4K driver
    let mig_src = fs::read_to_string(&mig_out).expect("read migrated_pipeline.ph");
    assert!(mig_src.contains("#orig_sym(\"stencil_row_at\")"));
    assert!(mig_src.contains("#orig_sym(\"histogram_row_at\")"));
    let live_ph = tmp.path().join("live_migrated_4k.ph");
    let live_driver = format!(
        "{mig_src}\n\
fn mix32(x0: u32) -> u32 {{\n\
  let mut x: u32 = x0 ^ x0 >> 16u32\n\
  x = wrapping_mul(x, 0x7feb352du32)\n\
  x = x ^ x >> 15u32\n\
  x = wrapping_mul(x, 0x846ca68bu32)\n\
  x ^ x >> 16u32\n\
}}\n\
#tile(15)\n\
fn run_live_par(img: &[f64], row_scores: &mut [f64])\n\
  requires img.len == 16777216usize\n\
  requires row_scores.len == 4096usize\n\
{{\n\
  par for y in 0usize..4096usize {{\n\
    let hs: f64 = histogram_row_at(img, 4096i64, y as i64)\n\
    let ss: f64 = if y >= 1usize && y < 4095usize {{\n\
      stencil_row_at(img, 4096i64, y as i64)\n\
    }} else {{\n\
      0.0\n\
    }}\n\
    row_scores[y] = ss + hs\n\
  }}\n\
}}\n\
pub fn main() -> i32 {{\n\
  region mem {{\n\
    let mut img = alloc<f64>(16777216usize) in mem\n\
    let mut rs = alloc<f64>(4096usize) in mem\n\
    par for i in 0usize..16777216usize {{\n\
      let m: u32 = mix32(wrapping_add(i as u32, 0x51a7u32))\n\
      img[i] = (m >> 16u32 & 1023u32) as f64 * (1.0 / 1024.0)\n\
    }}\n\
    run_live_par(img, rs)\n\
    let mut acc: f64 = 0.0\n\
    for y in 0usize..4096usize {{ acc = acc + rs[y] }}\n\
    print_str(\"LIVE_MIG_TOTAL\")\n\
    print_f64(acc)\n\
  }}\n\
  0i32\n\
}}\n"
    );
    fs::write(&live_ph, live_driver).unwrap();
    let live_bin = tmp.path().join("live_migrated_4k");
    let b_live = Command::new(&bin)
        .args(["build", "--opt-level", "3"])
        .arg(&live_ph)
        .arg("-o")
        .arg(&live_bin)
        .output()
        .expect("build live migrated 4k");
    assert!(b_live.status.success(), "{}", String::from_utf8_lossy(&b_live.stderr));
    let live_run = Command::new(&live_bin).output().expect("run live migrated 4k");
    assert!(live_run.status.success());
    let live_tot = parse_after_marker_f64(&String::from_utf8_lossy(&live_run.stdout), "LIVE_MIG_TOTAL");

    let ph_bin = tmp.path().join("phase_4k");
    let b_ph = Command::new(&bin)
        .args(["build", "--opt-level", "3"])
        .arg(&ph_4k)
        .arg("-o")
        .arg(&ph_bin)
        .output()
        .expect("build phase_4k");
    assert!(b_ph.status.success(), "{}", String::from_utf8_lossy(&b_ph.stderr));

    let cpp_bin = tmp.path().join("cpp_4k");
    let b_cpp = Command::new("clang++")
        .args([
            "-std=c++20",
            "-O3",
            "-mcpu=native",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-Wall",
            "-Wextra",
            "-Werror",
        ])
        .arg(demo_dir.join("cpp_pipeline_4k.cpp"))
        .arg("-o")
        .arg(&cpp_bin)
        .output()
        .expect("build cpp_4k");
    assert!(b_cpp.status.success(), "{}", String::from_utf8_lossy(&b_cpp.stderr));

    let ph_run = Command::new(&ph_bin).output().expect("run phase_4k");
    assert!(ph_run.status.success());
    let ph_out = String::from_utf8_lossy(&ph_run.stdout);
    let ph_1t = parse_after_marker_f64(&ph_out, "PHASE_1T_TOTAL");
    let ph_par = parse_after_marker_f64(&ph_out, "PHASE_PAR_TOTAL");

    let cpp_run = Command::new(&cpp_bin).output().expect("run cpp_4k");
    assert!(cpp_run.status.success());
    let cpp_out = String::from_utf8_lossy(&cpp_run.stdout);
    let cpp_par: f64 = cpp_out
        .lines()
        .find_map(|l| l.strip_prefix("CPP_PAR_TOTAL "))
        .expect("CPP_PAR_TOTAL")
        .trim()
        .parse()
        .unwrap();

    let rel_live = (live_tot - cpp_par).abs() / cpp_par.abs().max(1.0);
    let rel1 = (ph_1t - cpp_par).abs() / cpp_par.abs().max(1.0);
    let relp = (ph_par - cpp_par).abs() / cpp_par.abs().max(1.0);
    assert!(rel_live < 1e-11, "Live verbatim migrated Phase vs C++ 4K drift: {rel_live:.3e}");
    assert!(rel1 < 1e-11, "Phase 1T vs C++ 4K drift: {rel1:.3e}");
    assert!(relp < 1e-11, "Phase 15c vs C++ 4K drift: {relp:.3e}");
}

#[test]
fn test_v25b_demo6c_binary_lift_ll_and_o_and_par_batch() {
    let root = repo_root();
    let bin = phasec_bin();
    let demo_dir = root.join("demos/06_laggy_game_and_software_killer");
    let tmp = tempfile::tempdir().expect("tempdir");

    let c_src = demo_dir.join("legacy_crypto.c");
    let ll_path = tmp.path().join("legacy_crypto.ll");
    let o_path = tmp.path().join("legacy_crypto.o");

    assert!(
        Command::new("clang")
            .args(["-O2", "-mcpu=native", "-S", "-emit-llvm"])
            .arg(&c_src)
            .args(["-o", ll_path.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("clang")
            .args(["-O2", "-mcpu=native", "-c"])
            .arg(&c_src)
            .args(["-o", o_path.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );

    // 1. Lift `.ll` with `--verify-equiv`
    let lifted_ll = tmp.path().join("lifted_ll.ph");
    let l1 = Command::new(&bin)
        .args(["lift", ll_path.to_str().unwrap(), "-o", lifted_ll.to_str().unwrap(), "--verify-equiv"])
        .output()
        .expect("lift .ll");
    let l1_out = String::from_utf8_lossy(&l1.stdout);
    assert!(
        l1.status.success(),
        "lift .ll failed:\nstdout: {l1_out}\nstderr: {}",
        String::from_utf8_lossy(&l1.stderr)
    );
    assert!(l1_out.contains("0 bit diffs"));
    let ll_ph_src = fs::read_to_string(&lifted_ll).unwrap();
    assert!(ll_ph_src.contains("#orig_addr("));
    assert!(ll_ph_src.contains("#orig_sym("));

    // 2. Lift standalone Mach-O ARM64 `.o` with `--verify-equiv`
    let lifted_o = tmp.path().join("lifted_o.ph");
    let l2 = Command::new(&bin)
        .args(["lift", o_path.to_str().unwrap(), "-o", lifted_o.to_str().unwrap(), "--verify-equiv"])
        .output()
        .expect("lift .o");
    let l2_out = String::from_utf8_lossy(&l2.stdout);
    assert!(
        l2.status.success(),
        "lift .o failed:\nstdout: {l2_out}\nstderr: {}",
        String::from_utf8_lossy(&l2.stderr)
    );
    assert!(l2_out.contains("0 bit diffs"));

    // 3. Compare original `-O2` C binary vs accelerated lifted Phase `par for` batch (4M outputs)
    let orig_bin = tmp.path().join("legacy_crypto_bench");
    assert!(
        Command::new("clang")
            .args(["-O2", "-mcpu=native"])
            .arg(demo_dir.join("legacy_crypto_bench.c"))
            .arg(&o_path)
            .arg("-o")
            .arg(&orig_bin)
            .status()
            .unwrap()
            .success()
    );
    let orig_run = Command::new(&orig_bin).output().expect("run legacy_crypto_bench");
    assert!(orig_run.status.success());
    let orig_out = String::from_utf8_lossy(&orig_run.stdout);
    let orig_chk = orig_out
        .lines()
        .find_map(|l| l.strip_prefix("LEGACY_O2_CHECKSUM "))
        .expect("LEGACY_O2_CHECKSUM")
        .trim()
        .to_string();
    let orig_ms: f64 = orig_out
        .lines()
        .find_map(|l| l.strip_prefix("LEGACY_O2_MS "))
        .expect("LEGACY_O2_MS")
        .trim()
        .parse()
        .unwrap();

    let acc_bin = tmp.path().join("accelerated_crypto_batch");
    let acc_build = Command::new(&bin)
        .args(["build", "--opt-level", "3"])
        .arg(demo_dir.join("accelerated_crypto_batch.ph"))
        .arg("-o")
        .arg(&acc_bin)
        .output()
        .expect("build accelerated_crypto_batch");
    assert!(
        acc_build.status.success(),
        "build accelerated_crypto_batch failed: {}",
        String::from_utf8_lossy(&acc_build.stderr)
    );
    let acc_run = Command::new(&acc_bin).output().expect("run accelerated_crypto_batch");
    assert!(acc_run.status.success());
    let acc_out = String::from_utf8_lossy(&acc_run.stdout);
    let phase_chk = parse_hi_lo_hex(&acc_out, "PHASE_LIFTED_PAR_CHK_HI_LO");
    let phase_ms = parse_after_marker_f64(&acc_out, "PHASE_LIFTED_PAR_MS");
    assert_eq!(phase_chk, orig_chk, "4M batch bit mismatch between lifted Phase and -O2 C!");
    assert!(
        phase_ms * 3.0 < orig_ms,
        "expected >=3x speedup over -O2 C, got phase={phase_ms} ms vs orig={orig_ms} ms"
    );
}

#[test]
fn test_v25b_rosetta_phase_all_4_workloads_exact_parity() {
    let root = repo_root();
    let bin = phasec_bin();
    let phase_dir = root.join("benches/multi_lang_gauntlet/phase");
    let tmp = tempfile::tempdir().expect("tempdir");

    let cases: &[(&str, &str)] = &[
        ("r1_swarm_1t.ph", "0x0f71e6f3cbd32e3b"),
        ("r1_swarm_par.ph", "0x0f71e6f3cbd32e3b"),
        ("r2_stencil_1t.ph", "0x8a0825e64ce3b76d"),
        ("r2_stencil_par.ph", "0x8a0825e64ce3b76d"),
        ("r3_dense_1t.ph", "0x3078ee82f570f325"),
        ("r3_dense_par.ph", "0x3078ee82f570f325"),
        ("r3_ternary_lut_1t.ph", "0xd8228648a4911a33"),
        ("r3_ternary_lut_par.ph", "0xd8228648a4911a33"),
        ("r3_ternary_t2_sme2.ph", "0xd8228648a4911a33"),
        ("r3_ternary_t2_metal.ph", "0xd8228648a4911a33"),
        ("r4_crypto_1t.ph", "0xa1b7ad4d5ad04139"),
        ("r4_crypto_par.ph", "0xa1b7ad4d5ad04139"),
    ];

    for (fname, expected_chk) in cases {
        let src = phase_dir.join(fname);
        assert!(src.exists(), "missing Rosetta Phase source {}", src.display());
        let chk_cmd = Command::new(&bin).args(["check"]).arg(&src).output().expect("check");
        assert!(
            chk_cmd.status.success(),
            "phasec check failed for {fname}: {}",
            String::from_utf8_lossy(&chk_cmd.stderr)
        );
        let fmt_cmd = Command::new(&bin)
            .args(["fmt", "--check"])
            .arg(&src)
            .output()
            .expect("fmt --check");
        assert!(
            fmt_cmd.status.success(),
            "phasec fmt --check failed for {fname}: {}",
            String::from_utf8_lossy(&fmt_cmd.stderr)
        );

        let exe = tmp.path().join(src.file_stem().unwrap());
        let b = Command::new(&bin)
            .args(["build", "--opt-level", "3"])
            .arg(&src)
            .arg("-o")
            .arg(&exe)
            .output()
            .expect("build rosetta phase");
        assert!(
            b.status.success(),
            "build failed for {fname}: {}",
            String::from_utf8_lossy(&b.stderr)
        );
        let r = Command::new(&exe).output().expect("run rosetta phase");
        let stdout = String::from_utf8_lossy(&r.stdout);
        assert!(
            r.status.success(),
            "run failed for {fname}: stdout={stdout}\nstderr={}",
            String::from_utf8_lossy(&r.stderr)
        );
        let lines: Vec<&str> = stdout.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
        let idx = lines
            .iter()
            .position(|l| l.starts_with("PHASE_RESULT "))
            .unwrap_or_else(|| panic!("no PHASE_RESULT in {fname}:\n{stdout}"));
        let hi: u64 = lines[idx + 4].parse::<i64>().unwrap() as u64;
        let lo: u64 = lines[idx + 5].parse::<i64>().unwrap() as u64;
        let got = format!("0x{:016x}", (hi << 32) | (lo & 0xffff_ffff));
        assert_eq!(
            got, *expected_chk,
            "Rosetta checksum drift in {fname}: got {got}, expected {expected_chk}"
        );
    }

    // Verify clean 7-language `rosetta_results.json` artifact has 0 drift errors
    let results_path = root.join("benches/multi_lang_gauntlet/rosetta_results.json");
    assert!(results_path.exists(), "missing rosetta_results.json");
    let val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&results_path).unwrap()).expect("valid JSON");
    assert_eq!(val["language_count"], 7);
    assert_eq!(val["drift_errors"], 0);
    assert!(val["variant_count"].as_u64().unwrap() >= 83);
}

#[test]
fn test_v25b_re_primitives_in_par_for_dispatch_parallel() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");
    let ph = tmp.path().join("par_re.ph");
    let ll = tmp.path().join("par_re.ll");
    fs::write(
        &ph,
        r#"
#tile(15)
pub fn hash_batch(out: &mut [u32])
  requires out.len == 4096usize
{
  par for i in 0usize..4096usize {
    let r: u64 = prng_u64(42u64, i as u64)
    let x: u32 = wrapping_add(wrapping_mul(i as u32, 2654435761u32), r as u32)
    out[i] = bswap32(rotl32(x, 11u32)) ^ clz32(x | 1u32)
  }
}
"#,
    )
    .unwrap();
    let out = Command::new(&bin)
        .args(["emit-ir", ph.to_str().unwrap(), "-o", ll.to_str().unwrap()])
        .output()
        .expect("emit-ir");
    assert!(
        out.status.success(),
        "emit-ir failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ir = fs::read_to_string(&ll).unwrap();
    assert!(
        ir.contains("@phase_par_for_ranges"),
        "RE primitives + prng_u64 inside `par for` MUST emit parallel `@phase_par_for_ranges`, not serialize!"
    );
    assert!(
        ir.contains("pend_cok") && ir.contains("pmin_ok"),
        "constant `par for` upper bound and `requires slice.len == C` MUST emit O(1) hoisted worker guards!"
    );
}

#[test]
fn test_v25b_bitnet_pack_t2_escapes_staging_region_zero_leaks() {
    let bin = phasec_bin();
    let tmp = tempfile::tempdir().expect("tempdir");
    let ph = tmp.path().join("t2_region_escape.ph");
    let exe_rel = tmp.path().join("t2_region_escape_rel");
    let exe_asan = tmp.path().join("t2_region_escape_asan");
    fs::write(
        &ph,
        r#"
pub fn main() -> i32 {
  let m: usize = 64usize
  let k: usize = 64usize
  region outer {
    let w_t2 = region pack_tmp {
      let mut trits = alloc<i8>(m * k) in pack_tmp
      for i in 0usize..m * k {
        let r: usize = i % 3usize
        trits[i] = if r == 0usize { 1i8 } else if r == 1usize { -1i8 } else { 0i8 }
      }
      bitnet_pack_t2(trits, m, k)
    }
    let mut x = alloc<f32>(k) in outer
    let mut y_cpu = alloc<f32>(m) in outer
    let mut y_ref = alloc<f32>(m) in outer
    for c in 0usize..k {
      x[c] = (c as i32 - 32i32) as f32
    }
    bitnet_gemv_t2_cpu(&w_t2, x, y_cpu, 1.0f32)
    bitnet_ref_gemv_t2(&w_t2, x, y_ref, 1.0f32)
    for row in 0usize..m {
      let diff: f32 = fabs(y_cpu[row] - y_ref[row])
      if !(diff < 0.001f32) {
        return 2i32
      }
    }
  }
  if bitnet_live_allocs() != 0i64 || bitnet_live_bytes() != 0i64 {
    return 3i32
  }
  0i32
}
"#,
    )
    .unwrap();
    for (flags, exe, is_asan) in [
        (&["build", "--opt-level", "3"][..], &exe_rel, false),
        (&["build", "--sanitize", "--opt-level", "2"][..], &exe_asan, true),
    ] {
        let b = Command::new(&bin)
            .args(flags)
            .arg(&ph)
            .arg("-o")
            .arg(exe)
            .output()
            .expect("build t2 region escape");
        assert!(
            b.status.success(),
            "build failed (asan={is_asan}): {}",
            String::from_utf8_lossy(&b.stderr)
        );
        let mut cmd = Command::new(exe);
        if is_asan {
            cmd.env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0");
        }
        let r = cmd.output().expect("run t2 region escape");
        assert!(
            r.status.success(),
            "run failed (asan={is_asan}): stderr={}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
}
