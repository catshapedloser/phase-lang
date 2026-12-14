use std::fs;
use std::path::PathBuf;
use std::process::Command;

use phase_agent::patch::{
    DecodedPhpt, PhptPatch, decode_phpt_any, decode_phpt_patch, encode_phpt_patch,
};
use phase_qasm::validate_openqasm3;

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
fn test_phasec_stage5_check_json_fmt_and_verify() {
    let phasec = phasec_bin();
    let root = repo_root();
    let agent_dir = root.join("examples/agent_opt");
    let tmp = tempfile::tempdir().expect("tempdir");

    let cases = [
        (
            "drafts/01_gamedev_rollback_physics_draft.ph",
            "01_gamedev_rollback_physics.ph",
            "E_NO_ACTIVE_REGION",
        ),
        (
            "drafts/02_gamedev_raymarch_fields_draft.ph",
            "02_gamedev_raymarch_fields.ph",
            "E_PAR_ALIAS",
        ),
        (
            "drafts/03_ml_fused_mlp_gemm_draft.ph",
            "03_ml_fused_mlp_gemm.ph",
            "E_BORROW_ALIAS",
        ),
        (
            "drafts/04_systems_csr_analytics_draft.ph",
            "04_systems_csr_analytics.ph",
            "E_REGION_ESCAPE",
        ),
        (
            "drafts/05_quantum_mps_vqe_draft.ph",
            "05_quantum_mps_vqe.ph",
            "E_QUANTUM_SHARED_BORROW",
        ),
    ];

    for (draft_rel, clean_rel, expected_code) in cases {
        let draft = agent_dir.join(draft_rel);
        let out_err = Command::new(&phasec)
            .args(["check", draft.to_str().unwrap(), "--format", "json"])
            .output()
            .unwrap();
        assert!(
            !out_err.status.success(),
            "draft {draft_rel} must fail check --format json"
        );
        let v: serde_json::Value =
            serde_json::from_slice(&out_err.stdout).expect("valid JSON diagnostic");
        assert_eq!(v["schema_version"], 1);
        assert_eq!(v["ok"], false);
        let diags = v["diagnostics"].as_array().unwrap();
        assert!(
            diags.iter().any(|d| d["code"] == expected_code),
            "expected {expected_code} in {draft_rel}, got {v}"
        );
        assert!(diags[0]["suggested_fix"].as_str().is_some_and(|s| !s.is_empty()));

        let clean = agent_dir.join(clean_rel);
        let out_ok = Command::new(&phasec)
            .args(["check", clean.to_str().unwrap(), "--format", "json"])
            .output()
            .unwrap();
        assert!(out_ok.status.success(), "clean {clean_rel} must pass check");
        let vok: serde_json::Value = serde_json::from_slice(&out_ok.stdout).unwrap();
        assert_eq!(vok["ok"], true);
        assert!(vok["diagnostics"].as_array().unwrap().is_empty());

        let fmt_chk = Command::new(&phasec)
            .args(["fmt", clean.to_str().unwrap(), "--check"])
            .output()
            .unwrap();
        assert!(
            fmt_chk.status.success(),
            "fmt --check failed on {clean_rel}: {}",
            String::from_utf8_lossy(&fmt_chk.stderr)
        );

        let ver_json = Command::new(&phasec)
            .args(["verify", clean.to_str().unwrap(), "--format", "json"])
            .output()
            .unwrap();
        assert!(
            ver_json.status.success(),
            "verify --format json failed on {clean_rel}: {}",
            String::from_utf8_lossy(&ver_json.stderr)
        );
        let vrep: serde_json::Value = serde_json::from_slice(&ver_json.stdout).unwrap();
        assert_eq!(vrep["ok"], true);
        assert!(vrep["unproven_contracts"].as_array().unwrap().is_empty());
        assert!(!vrep["discharged_contracts"].as_array().unwrap().is_empty());
        assert!(!vrep["elided_bounds_checks"].as_array().unwrap().is_empty());
        assert_eq!(vrep["witness_sha256"].as_str().unwrap().len(), 64);

        let ver_txt = Command::new(&phasec)
            .args(["verify", clean.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(ver_txt.status.success());
        let txt = String::from_utf8_lossy(&ver_txt.stdout);
        assert!(txt.contains("(VERIFIED)"));
        assert!(txt.contains("witness_sha256:"));
    }

    // fmt --check / --write idempotency test
    let unfmt = tmp.path().join("unfmt.ph");
    fs::write(&unfmt, "pub fn add(a:i64,b:i64)->i64{a+b}\n").unwrap();
    let chk1 = Command::new(&phasec)
        .args(["fmt", unfmt.to_str().unwrap(), "--check"])
        .output()
        .unwrap();
    assert!(!chk1.status.success());
    let wr = Command::new(&phasec)
        .args(["fmt", unfmt.to_str().unwrap(), "--write"])
        .output()
        .unwrap();
    assert!(wr.status.success());
    let chk2 = Command::new(&phasec)
        .args(["fmt", unfmt.to_str().unwrap(), "--check"])
        .output()
        .unwrap();
    assert!(chk2.status.success());

    // Negative verify test (unproven ensures)
    let bad_ver = tmp.path().join("bad_ver.ph");
    fs::write(
        &bad_ver,
        "pub fn f(x: i64) -> i64\n  ensures x >= 0\n{\n  x\n}\n",
    )
    .unwrap();
    let bad_v = Command::new(&phasec)
        .args(["verify", bad_ver.to_str().unwrap(), "--format", "json"])
        .output()
        .unwrap();
    assert!(!bad_v.status.success());
    let bad_vj: serde_json::Value = serde_json::from_slice(&bad_v.stdout).unwrap();
    assert_eq!(bad_vj["ok"], false);
    assert_eq!(bad_vj["unproven_contracts"].as_array().unwrap().len(), 1);
}

#[test]
fn test_phasec_stage5_patch_json_and_phpt_roundtrip() {
    let phasec = phasec_bin();
    let root = repo_root();
    let agent_dir = root.join("examples/agent_opt");
    let tmp = tempfile::tempdir().expect("tempdir");

    let repairs = [
        (
            "drafts/01_gamedev_rollback_physics_draft.ph",
            "patches/01_repair.json",
            "patches/01_repair.phpt",
            "01_gamedev_rollback_physics.ph",
        ),
        (
            "drafts/02_gamedev_raymarch_fields_draft.ph",
            "patches/02_repair.json",
            "patches/02_repair.phpt",
            "02_gamedev_raymarch_fields.ph",
        ),
        (
            "drafts/03_ml_fused_mlp_gemm_draft.ph",
            "patches/03_repair.json",
            "patches/03_repair.phpt",
            "03_ml_fused_mlp_gemm.ph",
        ),
        (
            "drafts/04_systems_csr_analytics_draft.ph",
            "patches/04_repair.json",
            "patches/04_repair.phpt",
            "04_systems_csr_analytics.ph",
        ),
        (
            "drafts/05_quantum_mps_vqe_draft.ph",
            "patches/05_repair.json",
            "patches/05_repair.phpt",
            "05_quantum_mps_vqe.ph",
        ),
    ];

    for (idx, (draft_rel, patch_rel, phpt_rel, clean_rel)) in repairs.iter().enumerate() {
        let out_ph = tmp.path().join(format!("repaired_{idx}.ph"));
        let out_phpt = tmp.path().join(format!("repair_{idx}.phpt"));
        let res = Command::new(&phasec)
            .args([
                "patch",
                agent_dir.join(draft_rel).to_str().unwrap(),
                "--patch",
                agent_dir.join(patch_rel).to_str().unwrap(),
                "--emit-phpt",
                out_phpt.to_str().unwrap(),
                "-o",
                out_ph.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "patch {patch_rel} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let got = fs::read_to_string(&out_ph).unwrap();
        let expected = fs::read_to_string(agent_dir.join(clean_rel)).unwrap();
        assert_eq!(got, expected, "repaired output mismatch for {clean_rel}");

        let wire = fs::read(&out_phpt).unwrap();
        assert_eq!(&wire[..4], b"PHPT");
        match decode_phpt_any(&wire).expect("emitted PHPT must decode and pass CRC-32C") {
            DecodedPhpt::Source(_) => {}
            other => panic!("expected self-contained PhptSourcePatch for {patch_rel}, got {other:?}"),
        }

        // Apply committed self-contained binary .phpt patch directly with --input
        let out_from_bin = tmp.path().join(format!("repaired_bin_{idx}.ph"));
        let res_bin = Command::new(&phasec)
            .args([
                "patch",
                "--input",
                agent_dir.join(draft_rel).to_str().unwrap(),
                "--patch",
                agent_dir.join(phpt_rel).to_str().unwrap(),
                "-o",
                out_from_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            res_bin.status.success(),
            "binary PHPT repair {phpt_rel} failed: {}",
            String::from_utf8_lossy(&res_bin.stderr)
        );
        let got_bin = fs::read_to_string(&out_from_bin).unwrap();
        assert_eq!(got_bin, expected, "binary PHPT repair mismatch for {clean_rel}");
    }

    let scheds = [
        (
            "01_gamedev_rollback_physics.ph",
            "patches/01_sched.phpt",
            "autotuned/01_gamedev_rollback_physics_best.ph",
        ),
        (
            "02_gamedev_raymarch_fields.ph",
            "patches/02_sched.phpt",
            "autotuned/02_gamedev_raymarch_fields_best.ph",
        ),
        (
            "03_ml_fused_mlp_gemm.ph",
            "patches/03_sched.phpt",
            "autotuned/03_ml_fused_mlp_gemm_best.ph",
        ),
        (
            "04_systems_csr_analytics.ph",
            "patches/04_sched.phpt",
            "autotuned/04_systems_csr_analytics_best.ph",
        ),
        (
            "05_quantum_mps_vqe.ph",
            "patches/05_sched.phpt",
            "autotuned/05_quantum_mps_vqe_best.ph",
        ),
    ];

    for (idx, (clean_rel, sched_rel, best_rel)) in scheds.iter().enumerate() {
        let sched_wire = fs::read(agent_dir.join(sched_rel)).unwrap();
        assert_eq!(sched_wire.len(), 23, "compact PHPT size for {sched_rel}");
        decode_phpt_patch(&sched_wire).expect("sched PHPT must decode and pass CRC-32C");

        let out_best = tmp.path().join(format!("sched_applied_{idx}.ph"));
        let res = Command::new(&phasec)
            .args([
                "patch",
                "--input",
                agent_dir.join(clean_rel).to_str().unwrap(),
                "--patch",
                agent_dir.join(sched_rel).to_str().unwrap(),
                "-o",
                out_best.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "binary PHPT sched {sched_rel} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let got = fs::read_to_string(&out_best).unwrap();
        let expected_best = fs::read_to_string(agent_dir.join(best_rel)).unwrap();
        assert_eq!(got, expected_best, "binary PHPT sched mismatch for {best_rel}");
    }

    // Emit and apply a 23-byte PHPT SwapSchedule wire patch directly via `phasec patch --patch <file.phpt>`
    let sched_json = tmp.path().join("sched.json");
    fs::write(
        &sched_json,
        r##"{
  "module_name": "sched_test",
  "ops": [
    {
      "op": "swap_schedule",
      "target_id": null,
      "target_fn": "step_physics_and_score",
      "attrs": ["#simd", "#tile(32, 32)", "#fast_math"]
    }
  ]
}"##,
    )
    .unwrap();
    let sched_ph = tmp.path().join("sched_out.ph");
    let sched_phpt = tmp.path().join("sched.phpt");
    let p_json = Command::new(&phasec)
        .args([
            "patch",
            agent_dir.join("01_gamedev_rollback_physics.ph").to_str().unwrap(),
            "--patch",
            sched_json.to_str().unwrap(),
            "--emit-phpt",
            sched_phpt.to_str().unwrap(),
            "-o",
            sched_ph.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(p_json.status.success());

    let phpt_bytes = fs::read(&sched_phpt).unwrap();
    assert_eq!(phpt_bytes.len(), 23);

    let applied_from_phpt = tmp.path().join("from_phpt.ph");
    let p_bin = Command::new(&phasec)
        .args([
            "patch",
            agent_dir.join("01_gamedev_rollback_physics.ph").to_str().unwrap(),
            "--patch",
            sched_phpt.to_str().unwrap(),
            "-o",
            applied_from_phpt.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        p_bin.status.success(),
        "binary PHPT patch failed: {}",
        String::from_utf8_lossy(&p_bin.stderr)
    );
    let patched_src = fs::read_to_string(&applied_from_phpt).unwrap();
    assert!(patched_src.contains("#simd"));
    assert!(patched_src.contains("#tile(32, 32)"));
    assert!(patched_src.contains("#fast_math"));

    // 1-bit corrupted PHPT must be rejected
    let mut bad_phpt = phpt_bytes;
    bad_phpt[14] ^= 0x01;
    let bad_path = tmp.path().join("bad.phpt");
    fs::write(&bad_path, &bad_phpt).unwrap();
    let p_bad = Command::new(&phasec)
        .args([
            "patch",
            agent_dir.join("01_gamedev_rollback_physics.ph").to_str().unwrap(),
            "--patch",
            bad_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!p_bad.status.success(), "1-bit corrupted PHPT must fail");
}

#[test]
fn test_phasec_stage5_all5_sanitize_leaks_qasm_and_autotune() {
    let phasec = phasec_bin();
    let root = repo_root();
    let agent_dir = root.join("examples/agent_opt");
    let tmp = tempfile::tempdir().expect("tempdir");

    let programs = [
        "01_gamedev_rollback_physics.ph",
        "02_gamedev_raymarch_fields.ph",
        "03_ml_fused_mlp_gemm.ph",
        "04_systems_csr_analytics.ph",
        "05_quantum_mps_vqe.ph",
    ];

    for (idx, rel) in programs.iter().enumerate() {
        let ph = agent_dir.join(rel);
        let san = Command::new(&phasec)
            .args(["run", ph.to_str().unwrap(), "--sanitize"])
            .output()
            .unwrap();
        assert!(
            san.status.success(),
            "sanitize run failed for {rel}: {}",
            String::from_utf8_lossy(&san.stderr)
        );
        let val: f64 = String::from_utf8_lossy(&san.stdout)
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("expected finite float output on {rel}"));
        assert!(val.is_finite(), "non-finite output on {rel}: {val}");

        let bin = tmp.path().join(format!("s5_bin_{idx}"));
        let bld = Command::new(&phasec)
            .args([
                "build",
                ph.to_str().unwrap(),
                "--opt-level",
                "3",
                "-o",
                bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(bld.status.success(), "build failed for {rel}");

        let run = Command::new(&bin).output().unwrap();
        assert!(
            run.status.success(),
            "release run failed for {rel}:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        if std::env::var("PHASE_RUN_MACOS_LEAKS").as_deref() == Ok("1") {
            let leaks = Command::new("leaks")
                .args(["--atExit", "--", bin.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                String::from_utf8_lossy(&leaks.stdout).contains("0 leaks for 0 total leaked bytes"),
                "leaks detected on {rel}:\n{}",
                String::from_utf8_lossy(&leaks.stdout)
            );
        }
    }

    // Validate OpenQASM 3.0 export on 05_quantum_mps_vqe.ph
    let qasm_out = Command::new(&phasec)
        .args([
            "qasm",
            agent_dir.join("05_quantum_mps_vqe.ph").to_str().unwrap(),
            "--opt",
            "--validate",
            "--resources",
        ])
        .output()
        .unwrap();
    assert!(qasm_out.status.success());
    let qtxt = String::from_utf8_lossy(&qasm_out.stdout);
    assert!(qtxt.contains("qkernel vqe_4q_ansatz: qubits=4"));
    validate_openqasm3(&qtxt).expect("OpenQASM 3.0 output must validate");

    // Live CLI autotune test on a compute kernel
    let tune_in = tmp.path().join("tune_dot.ph");
    fs::write(
        &tune_in,
        r#"
pub fn vec_fma_kernel(a: &[f32], b: &[f32], out: &mut [f32], n: usize)
  requires a.len == n && b.len == n && out.len == n
{
  par for i in 0..n {
    let x = a[i]
    let y = b[i]
    out[i] = x * y + x * 0.5f32 - y * 0.25f32
  }
}

pub fn sum_out(out: &[f32], n: usize) -> f64
  requires out.len == n
{
  par reduce(+, 0.0) for i in 0..n {
    out[i] as f64
  }
}

pub fn main() {
  region r {
    let n: usize = 131072
    let a = alloc<f32>(n) in r
    let b = alloc<f32>(n) in r
    let out = alloc<f32>(n) in r
    for i in 0..n {
      let fi = (i % 64usize) as f32
      a[i] = fi * 0.03125f32 + 0.5f32
      b[i] = fi * 0.015625f32 - 0.25f32
    }
    let mut s = 0.0
    for rep in 0..64 {
      vec_fma_kernel(a, b, out, n)
      s += sum_out(out, n) * (0.001 + rep as f64 * 0.0001)
    }
    print_f64(s)
  }
}
"#,
    )
    .unwrap();
    let best_ph = tmp.path().join("best.ph");
    let rep_json = tmp.path().join("report.json");
    let tune = Command::new(&phasec)
        .args([
            "autotune",
            tune_in.to_str().unwrap(),
            "--iters",
            "4",
            "--runs",
            "3",
            "-o",
            best_ph.to_str().unwrap(),
            "--report",
            rep_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        tune.status.success(),
        "autotune failed: {}",
        String::from_utf8_lossy(&tune.stderr)
    );
    let rj: serde_json::Value =
        serde_json::from_slice(&fs::read(&rep_json).unwrap()).expect("valid autotune report JSON");
    assert_eq!(rj["target_fn"], "vec_fma_kernel");
    assert!(rj["baseline_ms"].as_f64().unwrap() > 0.0);
    assert!(rj["best_ms"].as_f64().unwrap() <= rj["baseline_ms"].as_f64().unwrap());
    assert_eq!(rj["crc_rejects"], 0);
    assert_eq!(rj["oracle_rejects"], 0);
    assert!(best_ph.exists());
}

#[test]
fn test_phasec_stage5_query_all6_phpt_ops_and_multi_qkernel_qasm() {
    let phasec = phasec_bin();
    let root = repo_root();
    let agent_dir = root.join("examples/agent_opt");
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. phasec query JSON + strict unknown --node error
    let target_ph = agent_dir.join("01_gamedev_rollback_physics.ph");
    let q_all = Command::new(&phasec)
        .args(["query", target_ph.to_str().unwrap(), "--format", "json"])
        .output()
        .unwrap();
    assert!(
        q_all.status.success(),
        "query failed: {}",
        String::from_utf8_lossy(&q_all.stderr)
    );
    let qj: serde_json::Value = serde_json::from_slice(&q_all.stdout).expect("valid query json");
    let nodes = qj["nodes"].as_array().unwrap();
    assert!(!nodes.is_empty());
    let first_fn_id = nodes
        .iter()
        .find(|n| n["kind"] == "FnDecl")
        .and_then(|n| n["node_id"].as_u64())
        .expect("FnDecl node_id in query");

    let q_one = Command::new(&phasec)
        .args([
            "query",
            target_ph.to_str().unwrap(),
            "--node",
            &first_fn_id.to_string(),
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(q_one.status.success());
    let q1j: serde_json::Value = serde_json::from_slice(&q_one.stdout).unwrap();
    assert_eq!(q1j["nodes"].as_array().unwrap().len(), 1);
    assert_eq!(q1j["nodes"][0]["node_id"].as_u64().unwrap(), first_fn_id);

    let q_bad = Command::new(&phasec)
        .args([
            "query",
            target_ph.to_str().unwrap(),
            "--node",
            "999999",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        !q_bad.status.success(),
        "unknown --node must return non-zero error, never silently fall back"
    );

    // 2. Round-trip all 6 PatchOps via binary .phpt
    let base_src = "pub fn target_fn(a: &[f64], n: usize) -> f64\n{\n  let mut s = 0.0\n  for i in 0..n {\n    s += a[i]\n  }\n  s\n}\n\npub fn helper_fn(x: f64) -> f64 {\n  x + 1.0\n}\n\npub fn unused_fn(x: f64) -> f64 {\n  x - 1.0\n}\n\npub fn main() {\n  print_f64(helper_fn(2.0))\n}\n";
    let base_ph = tmp.path().join("base6.ph");
    fs::write(&base_ph, base_src).unwrap();

    let op_cases = [
        (
            "add_contract",
            r#"{"module_name":"t","ops":[{"op":"add_contract","target_fn":"target_fn","kind":"requires","expr_src":"a.len == n"}]}"#,
            "requires a.len == n",
        ),
        (
            "insert_attr",
            r##"{"module_name":"t","ops":[{"op":"insert_attr","target_id":null,"target_fn":"target_fn","attr_src":"#fast_math"}]}"##,
            "#fast_math",
        ),
        (
            "swap_schedule",
            r##"{"module_name":"t","ops":[{"op":"swap_schedule","target_id":null,"target_fn":"target_fn","attrs":["#simd","#tile(32, 16)","#unroll(6)"]}]}"##,
            "#unroll(6)",
        ),
        (
            "insert_node",
            r#"{"module_name":"t","ops":[{"op":"insert_node","target_id":null,"target_fn":"helper_fn","position":"before","node_src":"pub fn added_fn(z: f64) -> f64 {\n  z * 2.0\n}"}]}"#,
            "pub fn added_fn",
        ),
        (
            "replace_node",
            r#"{"module_name":"t","ops":[{"op":"replace_node","target_id":null,"target_fn":"helper_fn","replacement_src":"pub fn helper_fn(x: f64) -> f64 {\n  x + 3.0\n}"}]}"#,
            "x + 3.0",
        ),
        (
            "delete_node",
            r#"{"module_name":"t","ops":[{"op":"delete_node","target_id":null,"target_fn":"unused_fn"}]}"#,
            "pub fn target_fn",
        ),
    ];

    for (name, json_str, expected_substr) in op_cases {
        let jpath = tmp.path().join(format!("{name}.json"));
        let phpt_path = tmp.path().join(format!("{name}.phpt"));
        let out_from_json = tmp.path().join(format!("{name}_json.ph"));
        let out_from_bin = tmp.path().join(format!("{name}_bin.ph"));
        fs::write(&jpath, json_str).unwrap();

        let p1 = Command::new(&phasec)
            .args([
                "patch",
                base_ph.to_str().unwrap(),
                "--patch",
                jpath.to_str().unwrap(),
                "--emit-phpt",
                phpt_path.to_str().unwrap(),
                "-o",
                out_from_json.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            p1.status.success(),
            "emit-phpt failed for {name}: {}",
            String::from_utf8_lossy(&p1.stderr)
        );
        let wire = fs::read(&phpt_path).unwrap();
        decode_phpt_any(&wire).expect("emitted PHPT must decode");

        let p2 = Command::new(&phasec)
            .args([
                "patch",
                "--input",
                base_ph.to_str().unwrap(),
                "--patch",
                phpt_path.to_str().unwrap(),
                "-o",
                out_from_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            p2.status.success(),
            "binary PHPT apply failed for {name}: {}",
            String::from_utf8_lossy(&p2.stderr)
        );
        let s1 = fs::read_to_string(&out_from_json).unwrap();
        let s2 = fs::read_to_string(&out_from_bin).unwrap();
        assert_eq!(s1, s2, "JSON vs PHPT output mismatch for {name}");
        assert!(
            s2.contains(expected_substr),
            "expected `{expected_substr}` in {name} output:\n{s2}"
        );
        if name == "delete_node" {
            assert!(!s2.contains("pub fn unused_fn"));
        }
    }

    // 3. Multi-qkernel OpenQASM 3.0 export & validation (q parameter collision + if (c[0] == 1))
    let multi_q = tmp.path().join("multi_qkernel.ph");
    fs::write(
        &multi_q,
        r#"
pub qkernel qec(q: f64) -> [bool; 2] {
  let mut qr = qreg<2>()
  h(&mut qr[0])
  cnot(&mut qr[0], &mut qr[1])
  rz(&mut qr[1], q)
  measure_all(qr)
}

pub qkernel vqc(c: f64) -> [bool; 2] {
  let mut qr = qreg<2>()
  ry(&mut qr[0], c)
  cnot(&mut qr[0], &mut qr[1])
  measure_all(qr)
}

pub fn main() {
  let a = qec(0.25)
  let b = vqc(0.5)
  if a[0] && b[1] {
    print_f64(1.0)
  } else {
    print_f64(0.0)
  }
}
"#,
    )
    .unwrap();
    let mq_out = Command::new(&phasec)
        .args(["qasm", multi_q.to_str().unwrap(), "--opt", "--validate", "--resources"])
        .output()
        .unwrap();
    assert!(
        mq_out.status.success(),
        "multi-qkernel qasm --validate failed: {}\nstdout: {}",
        String::from_utf8_lossy(&mq_out.stderr),
        String::from_utf8_lossy(&mq_out.stdout)
    );
    let mq_txt = String::from_utf8_lossy(&mq_out.stdout);
    assert!(mq_txt.contains("qkernel qec:"));
    assert!(mq_txt.contains("qkernel vqc:"));
    assert!(mq_txt.contains("rz(q) q_qec[1];"));
    assert!(mq_txt.contains("ry(c) q_vqc[0];"));
    validate_openqasm3(&mq_txt).expect("multi-qkernel OpenQASM 3.0 must validate");
    validate_openqasm3(
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\nh q[0];\nc[0] = measure q[0];\nif (c[0] == 1) { x q[1]; }\nc[1] = measure q[1];\n",
    )
    .expect("if (c[0] == 1) dynamic circuit OpenQASM 3.0 must validate");
}

#[test]
fn test_phasec_stage5_cli5_rejects_unknown_attr_code_and_query1_full_ast_and_clean_contracts() {
    let phasec = phasec_bin();
    let root = repo_root();
    let agent_dir = root.join("examples/agent_opt");
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. CLI-5: compact PHPT InsertAttr with unknown attr_code = 999 must fail cleanly (no fallback to #inline)
    let target_ph = agent_dir.join("01_gamedev_rollback_physics.ph");
    let bad_attr_phpt = tmp.path().join("bad_attr_999.phpt");
    let wire_999 = encode_phpt_patch(&PhptPatch::InsertAttr {
        node_id: 1,
        attr_code: 999,
        arg0: 0,
        arg1: 0,
    });
    fs::write(&bad_attr_phpt, &wire_999).unwrap();
    let bad_attr_res = Command::new(&phasec)
        .args([
            "patch",
            "--input",
            target_ph.to_str().unwrap(),
            "--patch",
            bad_attr_phpt.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !bad_attr_res.status.success(),
        "unknown attr_code=999 must exit nonzero, got stdout:\n{}",
        String::from_utf8_lossy(&bad_attr_res.stdout)
    );
    let err_txt = String::from_utf8_lossy(&bad_attr_res.stderr);
    assert!(
        err_txt.contains("unknown PHPT attr_code: 999"),
        "expected unknown PHPT attr_code error, got: {err_txt}"
    );

    // 2. QUERY-1: verify all expression/pattern node kinds are queryable by --node and contracts use canonical Phase syntax
    let q_out = Command::new(&phasec)
        .args(["query", target_ph.to_str().unwrap(), "--format", "json"])
        .output()
        .unwrap();
    assert!(
        q_out.status.success(),
        "query failed: {}",
        String::from_utf8_lossy(&q_out.stderr)
    );
    let qj: serde_json::Value = serde_json::from_slice(&q_out.stdout).expect("valid query json");
    let nodes = qj["nodes"].as_array().unwrap();

    // Verify clean Phase contract expression (not Rust Debug AST dump)
    let fn_node = nodes
        .iter()
        .find(|n| n["kind"] == "FnDecl" && n["name"] == "step_physics_and_score")
        .expect("step_physics_and_score FnDecl");
    let contract_expr = fn_node["contracts"][0]["expr"].as_str().unwrap();
    assert!(
        contract_expr.contains("px.len == n"),
        "expected clean Phase syntax in contract expr, got: {contract_expr}"
    );
    assert!(
        !contract_expr.contains("Binary {") && !contract_expr.contains("Expr {"),
        "contract expr leaked Rust Debug output: {contract_expr}"
    );

    // Every required AST kind must appear and resolve cleanly via `phasec query --node <id>`
    for required_kind in ["Binary", "Index", "Path", "Literal", "Cast", "Pattern"] {
        let found = nodes
            .iter()
            .find(|n| n["kind"] == required_kind)
            .unwrap_or_else(|| panic!("missing AST kind `{required_kind}` in phasec query output"));
        let nid = found["node_id"].as_u64().unwrap();
        let by_id = Command::new(&phasec)
            .args([
                "query",
                target_ph.to_str().unwrap(),
                "--node",
                &nid.to_string(),
                "--format",
                "json",
            ])
            .output()
            .unwrap();
        assert!(
            by_id.status.success(),
            "phasec query --node {nid} ({required_kind}) failed: {}",
            String::from_utf8_lossy(&by_id.stderr)
        );
        let single: serde_json::Value = serde_json::from_slice(&by_id.stdout).unwrap();
        assert_eq!(single["nodes"][0]["kind"], required_kind);
        assert_eq!(single["nodes"][0]["node_id"].as_u64().unwrap(), nid);
    }
}
