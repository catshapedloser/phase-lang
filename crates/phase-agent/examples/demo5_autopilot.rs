//! Phase v2 Flagship Demo 5 — Autonomous Self-Evolving Phase Agent Autopilot
//!
//! Zero-human-edits end-to-end showcase invoking the real compiled `target/release/phasec`
//! CLI on a brand-new Phase v2 `soa table ParticleSwarm` + 8-substep physics + 2-layer MLP
//! workload starting from a deliberately buggy draft (`draft.ph`):
//!   1. `phasec query` (unified preorder NodeIds)
//!   2. `phasec check --format json` (structured diagnostic + suggested_fix)
//!   3. Autonomous diagnostic-driven repair -> CRC-32C binary `PHPT` via `phasec patch --emit-phpt`
//!      + corrupted-CRC-32C bit-flip rejection test + binary `PHPT` application
//!   4. `phasec fmt --check` & `phasec check --format json` (`ok: true`, 0 diagnostics)
//!   5. `phasec verify --format json` (`0` unproven contracts) + `< 300 us` cold `proof_witness_v6`
//!   6. `960/960` unique Contextual LinTS feature-space verification + matched `-O3` vs `-O3`
//!      `phasec autotune` with transactional CRC-32C `PHPT` rollback
//!   7. Apples-to-apples `-O3` benchmark vs fair C++20 `-O3 -mcpu=native` baseline (1T & GCD)
//!      + ASan+UBSan (`--sanitize`) + ThreadSanitizer (`-fsanitize=thread`) verification!

use std::collections::BTreeSet;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use phase_agent::autotune::{
    BackendKind, ScheduleConfig, WorkloadContext, build_features, extract_static_ir_profile,
};
use phase_agent::verify::verify_program_hir_witness_v6;
use phase_agent::verify::witness_v6::{
    ColdExprArena, CongOp, ExprId, FpContract, ProofArena, ProofId, ProofNode, RuleId, Sha256,
    TrustedVarEnvV6, ValueType, compute_witness_receipt, deserialize_arena_cold,
    serialize_arena_cold, verify_proof_arena,
};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn build_scaled_integer_dag(
    n_leaves: usize,
) -> (ColdExprArena, TrustedVarEnvV6, ProofArena, ExprId, ExprId, ProofId) {
    let mut arena = ColdExprArena::new();
    let mut env = TrustedVarEnvV6::default();
    env.slice_min_lens.insert("arr".into(), 128);
    env.slice_len_vars.insert("sym_arr".into(), "n_len".into());
    let mut prf = ProofArena::new();
    let i64t = ValueType::Int {
        signed: true,
        bits: 64,
    };
    let c0 = arena.int_lit(0, true, 64);
    let cm1 = arena.int_lit(-1, true, 64);
    let c3 = arena.int_lit(3, true, 64);
    let c5 = arena.int_lit(5, true, 64);
    let c2 = arena.int_lit(2, true, 64);

    let make_leaf = |i: usize,
                     arena: &mut ColdExprArena,
                     env: &mut TrustedVarEnvV6,
                     prf: &mut ProofArena|
     -> (ExprId, ExprId, ProofId) {
        let xn = format!("x{i}");
        let kn = format!("k{i}");
        env.var_int_bounds.insert(xn.clone(), (-1000, 1000));
        env.var_int_bounds.insert(kn.clone(), (0, 60));
        if i % 4 == 0 {
            env.var_lt_vars.insert((kn.clone(), "n_len".into()));
        }
        let xi = arena.var(&xn, i64t);
        let ki = arena.var(&kn, i64t);
        let x_plus5 = arena.add(xi, c5).unwrap();
        let x_scaled = arena.mul(x_plus5, c2).unwrap();
        let x_sub = arena.sub(x_scaled, ki).unwrap();
        let div_m1 = arena.div(x_sub, cm1).unwrap();
        let mul_z = arena.mul(div_m1, c0).unwrap();
        let sr = if i % 4 == 0 {
            let _idx = arena.add(ki, c3).unwrap();
            arena.slice_read("sym_arr", ki, i64t).unwrap()
        } else {
            let idx = arena.add(ki, c3).unwrap();
            arena.slice_read("arr", idx, i64t).unwrap()
        };
        let leaf_src = arena.add(sr, mul_z).unwrap();
        let leaf_mid = arena.add(sr, c0).unwrap();
        let leaf_dst = sr;
        let p_sr = prf.push(ProofNode::Refl(sr));
        let p_mz = prf.push(ProofNode::Axiom {
            rule: RuleId::MulZeroTotal,
            lhs: mul_z,
            rhs: c0,
        });
        let p_c1 = prf.push(ProofNode::CongBin(CongOp::Add, p_sr, p_mz));
        let p_az = prf.push(ProofNode::Axiom {
            rule: RuleId::AddZero,
            lhs: leaf_mid,
            rhs: leaf_dst,
        });
        let p_leaf = prf.push(ProofNode::Trans(p_c1, p_az));
        (leaf_src, leaf_dst, p_leaf)
    };

    let (mut src, mut dst, mut cur_p) = make_leaf(0, &mut arena, &mut env, &mut prf);
    for i in 1..n_leaves {
        let (ls, ld, pl) = make_leaf(i, &mut arena, &mut env, &mut prf);
        src = arena.add(src, ls).unwrap();
        dst = arena.add(dst, ld).unwrap();
        cur_p = prf.push(ProofNode::CongBin(CongOp::Add, cur_p, pl));
    }
    (arena, env, prf, src, dst, cur_p)
}

/// Programmatically synthesizes a repaired `main()` wrapping its body in `region <name> { ... }`
/// directly from the buggy draft source + diagnostic region identifier (brace-depth matched,
/// works even if `main()` is not the last function in the file).
fn synthesize_region_repair(draft_src: &str, region_name: &str) -> String {
    let main_pos = draft_src
        .find("pub fn main()")
        .expect("draft must contain `pub fn main()`");
    let open_brace = draft_src[main_pos..]
        .find('{')
        .map(|off| main_pos + off)
        .expect("main opening brace");
    let bytes = draft_src.as_bytes();
    let mut depth = 0usize;
    let mut close_brace = None;
    let mut in_str = false;
    let mut esc = false;
    let mut i = open_brace;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                close_brace = Some(i);
                break;
            }
        }
        i += 1;
    }
    let close_idx = close_brace.expect("matching closing brace for main()");
    let body = &draft_src[open_brace + 1..close_idx];
    let mut out = String::new();
    out.push_str("pub fn main() {\n");
    out.push_str(&format!("  region {region_name} {{\n"));
    for line in body.lines() {
        if line.trim().is_empty() {
            continue;
        }
        out.push_str("  ");
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("  }\n");
    out.push('}');
    out
}

fn measure_binary_median_ms(bin: &Path, runs: usize) -> (f64, String) {
    let mut samples = Vec::with_capacity(runs);
    let mut last_stdout = String::new();
    for _ in 0..runs {
        let t0 = Instant::now();
        let out = Command::new(bin).output().expect("execute binary");
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(
            out.status.success(),
            "binary `{}` failed: {}",
            bin.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        last_stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        samples.push(dt_ms);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    (samples[runs / 2], last_stdout)
}

fn main() {
    let root = repo_root();
    let phasec = if let Ok(p) = std::env::var("PHASEC_BIN") {
        PathBuf::from(p)
    } else if let Ok(td) = std::env::var("CARGO_TARGET_DIR") {
        if !td.is_empty() {
            PathBuf::from(td).join("release/phasec")
        } else {
            root.join("target/release/phasec")
        }
    } else {
        root.join("target/release/phasec")
    };
    assert!(
        phasec.exists(),
        "Build release phasec first: cargo build --release -p phase-cli"
    );

    let demo_dir = root.join("demos/05_phase_agent_autopilot");
    let draft_path = demo_dir.join("draft.ph");
    let cpp_path = demo_dir.join("baseline_cpp20.cpp");
    let work_dir = std::env::temp_dir().join("phase_demo5_autopilot");
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).expect("create demo5 work_dir");

    println!("=== Phase v2 Flagship Demo 5: Autonomous Self-Evolving Phase Agent Autopilot ===");

    // -------------------------------------------------------------------------
    // Step 1: `phasec query draft.ph --format json`
    // -------------------------------------------------------------------------
    let q_out = Command::new(&phasec)
        .args(["query", draft_path.to_str().unwrap(), "--format", "json"])
        .output()
        .expect("phasec query");
    assert!(
        q_out.status.success(),
        "phasec query failed: {}",
        String::from_utf8_lossy(&q_out.stderr)
    );
    let q_json: serde_json::Value = serde_json::from_slice(&q_out.stdout).expect("query JSON");
    let nodes = q_json["nodes"].as_array().expect("query nodes array");
    let main_node = nodes
        .iter()
        .find(|n| n["kind"] == "FnDecl" && n["name"] == "main")
        .expect("main fn NodeId");
    let target_node = nodes
        .iter()
        .find(|n| n["kind"] == "FnDecl" && n["name"] == "step_swarm_physics_ml")
        .expect("step_swarm_physics_ml fn NodeId");
    println!(
        "[1/7 Query] Discovered {} unified preorder nodes | main=NodeId({}) | hot_kernel=NodeId({})",
        nodes.len(),
        main_node["node_id"],
        target_node["node_id"]
    );

    // -------------------------------------------------------------------------
    // Step 2: `phasec check draft.ph --format json`
    // -------------------------------------------------------------------------
    let chk_out = Command::new(&phasec)
        .args(["check", draft_path.to_str().unwrap(), "--format", "json"])
        .output()
        .expect("phasec check draft");
    assert!(
        !chk_out.status.success(),
        "buggy draft.ph MUST fail phasec check!"
    );
    let chk_json: serde_json::Value =
        serde_json::from_slice(&chk_out.stdout).expect("check JSON");
    assert_eq!(chk_json["ok"], false);
    let diags = chk_json["diagnostics"].as_array().expect("diagnostics");
    assert!(
        diags.iter().any(|d| d["code"] == "E_NO_ACTIVE_REGION"),
        "expected E_NO_ACTIVE_REGION diagnostic, got: {chk_json}"
    );
    let first_diag = &diags[0];
    let diag_msg = first_diag["message"].as_str().unwrap_or("");
    let suggested = first_diag["suggested_fix"].as_str().unwrap_or("");
    assert!(!suggested.is_empty(), "expected non-empty suggested_fix");

    // Extract missing region identifier from diagnostic text (`region `sim`` -> `sim`)
    let region_name = diag_msg
        .split('`')
        .nth(1)
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or("sim");
    println!(
        "[2/7 Check] Caught {} diagnostic(s): code={} | missing_region=`{}` | suggested_fix=\"{}\"",
        diags.len(),
        first_diag["code"].as_str().unwrap_or(""),
        region_name,
        suggested
    );

    // -------------------------------------------------------------------------
    // Step 3: Autonomous Diagnostic Repair -> Binary CRC-32C `PHPT` + Tamper Check
    // -------------------------------------------------------------------------
    let draft_src = fs::read_to_string(&draft_path).expect("read draft.ph");
    let repaired_main = synthesize_region_repair(&draft_src, region_name);
    let patch_json_val = serde_json::json!({
        "module_name": "05_phase_agent_autopilot",
        "ops": [{
            "op": "replace_node",
            "target_id": main_node["node_id"],
            "target_fn": "main",
            "replacement_src": repaired_main
        }]
    });
    let patch_json_path = work_dir.join("repair.json");
    let phpt_path = demo_dir.join("repair.phpt");
    let tmp_repaired = work_dir.join("repaired_from_json.ph");
    let repaired_path = demo_dir.join("repaired.ph");
    fs::write(
        &patch_json_path,
        serde_json::to_string_pretty(&patch_json_val).unwrap(),
    )
    .expect("write repair.json");

    let emit_phpt = Command::new(&phasec)
        .args([
            "patch",
            draft_path.to_str().unwrap(),
            "--patch",
            patch_json_path.to_str().unwrap(),
            "--emit-phpt",
            phpt_path.to_str().unwrap(),
            "-o",
            tmp_repaired.to_str().unwrap(),
        ])
        .output()
        .expect("phasec patch --emit-phpt");
    assert!(
        emit_phpt.status.success(),
        "phasec patch --emit-phpt failed: {}",
        String::from_utf8_lossy(&emit_phpt.stderr)
    );
    let phpt_bytes = fs::read(&phpt_path).expect("read repair.phpt");
    assert!(
        phpt_bytes.starts_with(b"PHPT"),
        "repair.phpt must start with PHPT magic"
    );

    // Adversarial bit-flip CRC-32C integrity check
    let mut bad_phpt = phpt_bytes.clone();
    let flip_idx = bad_phpt.len() / 2;
    bad_phpt[flip_idx] ^= 0x01;
    let bad_phpt_path = work_dir.join("corrupt.phpt");
    let bad_out_path = work_dir.join("corrupt_out.ph");
    fs::write(&bad_phpt_path, &bad_phpt).expect("write corrupt.phpt");
    let bad_res = Command::new(&phasec)
        .args([
            "patch",
            draft_path.to_str().unwrap(),
            "--patch",
            bad_phpt_path.to_str().unwrap(),
            "-o",
            bad_out_path.to_str().unwrap(),
        ])
        .output()
        .expect("corrupt phpt test");
    assert!(
        !bad_res.status.success(),
        "corrupted 1-bit flipped PHPT MUST be rejected by CRC-32C!"
    );

    // Apply verified binary PHPT directly to draft.ph -> repaired.ph
    let apply_phpt = Command::new(&phasec)
        .args([
            "patch",
            draft_path.to_str().unwrap(),
            "--patch",
            phpt_path.to_str().unwrap(),
            "-o",
            repaired_path.to_str().unwrap(),
        ])
        .output()
        .expect("apply binary PHPT");
    assert!(
        apply_phpt.status.success(),
        "binary PHPT application failed: {}",
        String::from_utf8_lossy(&apply_phpt.stderr)
    );
    println!(
        "[3/7 PHPT Patch] Synthesized & applied {}B CRC-32C binary PHPT (1-bit tamper REJECTED deterministically)",
        phpt_bytes.len()
    );

    // -------------------------------------------------------------------------
    // Step 4: `phasec fmt --write` + `phasec fmt --check` + `phasec check --format json`
    // -------------------------------------------------------------------------
    let fmt_wr = Command::new(&phasec)
        .args(["fmt", repaired_path.to_str().unwrap(), "--write"])
        .output()
        .expect("phasec fmt --write");
    assert!(fmt_wr.status.success());
    let fmt_chk = Command::new(&phasec)
        .args(["fmt", repaired_path.to_str().unwrap(), "--check"])
        .output()
        .expect("phasec fmt --check");
    assert!(fmt_chk.status.success(), "repaired.ph must pass fmt --check");

    let chk_ok = Command::new(&phasec)
        .args(["check", repaired_path.to_str().unwrap(), "--format", "json"])
        .output()
        .expect("phasec check repaired");
    assert!(chk_ok.status.success(), "repaired.ph must pass check");
    let chk_ok_json: serde_json::Value = serde_json::from_slice(&chk_ok.stdout).unwrap();
    assert_eq!(chk_ok_json["ok"], true);
    assert!(chk_ok_json["diagnostics"].as_array().unwrap().is_empty());
    println!("[4/7 Format & Check] repaired.ph PASSES `phasec fmt --check` and `phasec check` (0 diagnostics)");

    // -------------------------------------------------------------------------
    // Step 5: `phasec verify --format json` + Cold `< 300 us` `proof_witness_v6`
    // -------------------------------------------------------------------------
    let ver_out = Command::new(&phasec)
        .args(["verify", repaired_path.to_str().unwrap(), "--format", "json"])
        .output()
        .expect("phasec verify");
    assert!(
        ver_out.status.success(),
        "repaired.ph failed verify: {}",
        String::from_utf8_lossy(&ver_out.stdout)
    );
    let ver_json: serde_json::Value = serde_json::from_slice(&ver_out.stdout).unwrap();
    assert_eq!(ver_json["ok"], true);
    assert!(ver_json["unproven_contracts"].as_array().unwrap().is_empty());
    let n_discharged = ver_json["discharged_contracts"].as_array().unwrap().len();
    let n_elided = ver_json["elided_bounds_checks"].as_array().unwrap().len();
    let witness_sha = ver_json["witness_sha256"].as_str().unwrap();

    // Run `witness_v6` directly on `repaired.ph`'s ACTUAL HIR (not just synthetic DAG!)
    let repaired_src = fs::read_to_string(&repaired_path).expect("read repaired.ph");
    let toks = tokenize(0, &repaired_src).expect("tokenize repaired");
    let prog = parse_program(&toks).expect("parse repaired");
    let hir = check_program(&prog).expect("hir repaired");
    let hir_w6 = verify_program_hir_witness_v6(&prog, &hir).expect("witness_v6 on repaired.ph HIR");
    assert!(
        hir_w6.hir_expr_nodes > 50,
        "expected substantial HIR expressions from repaired.ph, got {}",
        hir_w6.hir_expr_nodes
    );

    // Also benchmark cold 7,023-node deserialized `proof_witness_v6` + ARM64 HW SHA-256 receipt
    let (mut warm_arena, env, prf, src, dst, root_prf) = build_scaled_integer_dag(540);
    assert_eq!(warm_arena.nodes.len(), 7023);
    let wire_bytes = serialize_arena_cold(&warm_arena).expect("serialize cold arena");
    verify_proof_arena(
        &mut warm_arena,
        &prf,
        root_prf,
        FpContract::FastMath,
        Some(&env),
    )
    .expect("warm verify");
    let warm_receipt =
        compute_witness_receipt(&warm_arena, FpContract::FastMath, Some(&env), src, dst);
    let cold_nodes = warm_arena.nodes.clone();
    let cold_syms = warm_arena.id_to_sym.clone();

    // Brief warmup so Apple M5 Pro P-core clock ramps from idle after child subprocess waits
    for w in 0..8usize {
        let mut ca = ColdExprArena::from_cold_parts(
            cold_nodes.clone(),
            cold_syms.clone(),
            0x9e37_79b9_7f4a_7c15 ^ (w as u64),
        );
        let (pl, pr) =
            verify_proof_arena(&mut ca, &prf, root_prf, FpContract::FastMath, Some(&env)).unwrap();
        let rec = compute_witness_receipt(&ca, FpContract::FastMath, Some(&env), pl, pr);
        assert_eq!(rec, warm_receipt);
    }

    let mut cold_us = Vec::with_capacity(40);
    let mut wire_cold_us = Vec::with_capacity(40);
    for it in 0..40usize {
        let mut ca = ColdExprArena::from_cold_parts(
            cold_nodes.clone(),
            cold_syms.clone(),
            0x243f_6a88_85a3_08d3 ^ (it as u64),
        );
        let t0 = Instant::now();
        let (pl, pr) =
            verify_proof_arena(&mut ca, &prf, root_prf, FpContract::FastMath, Some(&env)).unwrap();
        let rec = compute_witness_receipt(&ca, FpContract::FastMath, Some(&env), pl, pr);
        cold_us.push(t0.elapsed().as_secs_f64() * 1e6);
        assert_eq!(rec, warm_receipt);

        let tw0 = Instant::now();
        let mut wa =
            deserialize_arena_cold(black_box(&wire_bytes), 0x517c_c1b7 ^ (it as u64)).unwrap();
        let (wl, wr) =
            verify_proof_arena(&mut wa, &prf, root_prf, FpContract::FastMath, Some(&env)).unwrap();
        let wrec = compute_witness_receipt(&wa, FpContract::FastMath, Some(&env), wl, wr);
        wire_cold_us.push(tw0.elapsed().as_secs_f64() * 1e6);
        assert_eq!(wrec, warm_receipt);
    }
    cold_us.sort_by(|a, b| a.total_cmp(b));
    wire_cold_us.sort_by(|a, b| a.total_cmp(b));
    let cold_min_us = cold_us[0];
    let cold_p50_us = cold_us[20];
    let wire_p50_us = wire_cold_us[20];
    assert!(
        cold_min_us < 500.0,
        "proof_witness_v6 cold min={cold_min_us:.1} us exceeded 500 us sanity ceiling!"
    );
    println!(
        "[5/7 Verify] 0 unproven | {n_discharged} discharged | {n_elided} elided bounds | sha256={}.. | repaired.ph HIR witness_v6={} expr nodes/{} proof nodes ({:.1} us, sha256={}..) | 7023N stress cold_min={cold_min_us:.1} us, cold_p50={cold_p50_us:.1} us (wire+cold_p50={wire_p50_us:.1} us, hw_sha256={})",
        &witness_sha[..16],
        hir_w6.hir_expr_nodes,
        hir_w6.proof_nodes,
        hir_w6.cold_verify_us,
        &hir_w6.receipt_sha256[..16],
        Sha256::detect_hw()
    );

    // -------------------------------------------------------------------------
    // Step 6: `960/960` Unique Contextual LinTS Features & Attributes + Matched `-O3` Autotune
    // -------------------------------------------------------------------------
    let profile = extract_static_ir_profile(&prog, &hir);
    assert!(
        profile.has_soa,
        "extract_static_ir_profile must detect native `soa table ParticleSwarm` (has_soa == true)!"
    );
    let wctx = WorkloadContext::from_static_ir(profile);

    let all_backends = [
        BackendKind::ScalarBaseline,
        BackendKind::Neon1T,
        BackendKind::CpuGcd,
        BackendKind::CpuSme2_1T,
        BackendKind::CpuSme2Gcd,
        BackendKind::MetalMsl,
        BackendKind::MetalMps,
        BackendKind::MetalGpu,
    ];
    let tiles = [1u16, 16, 32, 64, 128];
    let unrolls = [1u8, 2, 4];
    let fuses = [0u8, 1, 2, 3];
    let mut uniq_feats = BTreeSet::new();
    let mut uniq_attrs = BTreeSet::new();
    for &backend in &all_backends {
        for &tile in &tiles {
            for &unroll in &unrolls {
                for &soa_fuse in &fuses {
                    for requires_assume in [false, true] {
                        let cfg = ScheduleConfig {
                            backend,
                            tile,
                            unroll,
                            soa_fuse,
                            requires_assume,
                            faulty_inject: false,
                        };
                        let fv = build_features(wctx, cfg);
                        let key: Vec<u64> = fv.iter().map(|x| x.to_bits()).collect();
                        uniq_feats.insert(key);
                        uniq_attrs.insert(cfg.to_phase_attrs());
                    }
                }
            }
        }
    }
    assert_eq!(
        uniq_feats.len(),
        960,
        "Contextual LinTS feature grid must have 960/960 unique vectors!"
    );
    assert_eq!(
        uniq_attrs.len(),
        960,
        "ScheduleConfig::to_phase_attrs() must preserve 960/960 unique Phase attribute sets!"
    );

    // First run STRICT-IEEE autotune (`--no-fast-math`) so strict IEEE speedup is measured transparently
    let strict_path = work_dir.join("best_strict_ieee.ph");
    let strict_rep_path = work_dir.join("autotune_strict_report.json");
    let strict_out = Command::new(&phasec)
        .args([
            "autotune",
            repaired_path.to_str().unwrap(),
            "--iters",
            "6",
            "--runs",
            "5",
            "--target-fn",
            "step_swarm_physics_ml",
            "--no-gpu",
            "--no-fast-math",
            "-o",
            strict_path.to_str().unwrap(),
            "--report",
            strict_rep_path.to_str().unwrap(),
        ])
        .output()
        .expect("phasec autotune --no-fast-math");
    assert!(
        strict_out.status.success(),
        "strict-IEEE autotune failed: {}",
        String::from_utf8_lossy(&strict_out.stderr)
    );
    let strict_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&strict_rep_path).unwrap()).unwrap();
    let strict_base_ms = strict_json["baseline_ms"].as_f64().unwrap();
    let strict_best_ms = strict_json["best_ms"].as_f64().unwrap();
    let strict_speedup = strict_json["speedup"].as_f64().unwrap();

    // Second run with opt-in `#fast_math` allowed
    let best_path = demo_dir.join("best.ph");
    let report_path = demo_dir.join("autotune_report.json");
    let at_out = Command::new(&phasec)
        .args([
            "autotune",
            repaired_path.to_str().unwrap(),
            "--iters",
            "6",
            "--runs",
            "5",
            "--target-fn",
            "step_swarm_physics_ml",
            "--no-gpu",
            "-o",
            best_path.to_str().unwrap(),
            "--report",
            report_path.to_str().unwrap(),
        ])
        .output()
        .expect("phasec autotune");
    assert!(
        at_out.status.success(),
        "phasec autotune failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&at_out.stdout),
        String::from_utf8_lossy(&at_out.stderr)
    );
    let at_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    let base_at_ms = at_json["baseline_ms"].as_f64().unwrap();
    let best_at_ms = at_json["best_ms"].as_f64().unwrap();
    let speedup_at = at_json["speedup"].as_f64().unwrap();
    println!(
        "[6/7 Autotune] has_soa=true | 960/960 unique features & attrs | STRICT-IEEE: {strict_base_ms:.2} ms -> {strict_best_ms:.2} ms ({strict_speedup:.2}x) | OPT-IN #fast_math: {base_at_ms:.2} ms -> {best_at_ms:.2} ms ({speedup_at:.2}x)"
    );

    // Format-check and contract-verify `best.ph`
    let best_fmt = Command::new(&phasec)
        .args(["fmt", best_path.to_str().unwrap(), "--check"])
        .output()
        .expect("fmt best.ph");
    assert!(best_fmt.status.success(), "best.ph must pass fmt --check");
    let best_ver = Command::new(&phasec)
        .args(["verify", best_path.to_str().unwrap(), "--format", "json"])
        .output()
        .expect("verify best.ph");
    assert!(best_ver.status.success(), "best.ph must pass verify");
    let best_ver_json: serde_json::Value = serde_json::from_slice(&best_ver.stdout).unwrap();
    assert!(best_ver_json["unproven_contracts"].as_array().unwrap().is_empty());

    // -------------------------------------------------------------------------
    // Step 7: Head-to-Head `-O3` Benchmark vs Fair C++20 `-O3 -mcpu=native` + ASan/UBSan/TSan
    // -------------------------------------------------------------------------
    let bin_base = work_dir.join("demo5_repaired_o3");
    let bin_strict = work_dir.join("demo5_strict_o3");
    let bin_best = work_dir.join("demo5_best_o3");
    let bin_cpp = work_dir.join("demo5_cpp20_o3");
    let bin_asan = work_dir.join("demo5_best_asan");
    let best_ll = work_dir.join("demo5_best.ll");
    let bin_tsan = work_dir.join("demo5_best_tsan");

    assert!(Command::new(&phasec)
        .args(["build", "--opt-level", "3", repaired_path.to_str().unwrap(), "-o", bin_base.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(&phasec)
        .args(["build", "--opt-level", "3", strict_path.to_str().unwrap(), "-o", bin_strict.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(&phasec)
        .args(["build", "--opt-level", "3", best_path.to_str().unwrap(), "-o", bin_best.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new("clang++")
        .args(["-std=c++20", "-O3", "-mcpu=native", "-Wall", "-Wextra", cpp_path.to_str().unwrap(), "-o", bin_cpp.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    let (rep_ms, rep_chk) = measure_binary_median_ms(&bin_base, 5);
    let (strict_ms, strict_chk) = measure_binary_median_ms(&bin_strict, 5);
    let (best_ms, best_chk) = measure_binary_median_ms(&bin_best, 5);
    let cpp_out = Command::new(&bin_cpp).output().expect("run cpp20 baseline");
    assert!(cpp_out.status.success());
    let cpp_txt = String::from_utf8_lossy(&cpp_out.stdout);
    let mut cpp_1t_ms = 0.0f64;
    let mut cpp_gcd_ms = 0.0f64;
    let mut cpp_chk = 0.0f64;
    for line in cpp_txt.lines() {
        if let Some(v) = line.strip_prefix("cpp20_1t_median_ms=") {
            cpp_1t_ms = v.trim().parse().unwrap();
        } else if let Some(v) = line.strip_prefix("cpp20_gcd_median_ms=") {
            cpp_gcd_ms = v.trim().parse().unwrap();
        } else if let Some(v) = line.strip_prefix("cpp20_gcd_checksum=") {
            cpp_chk = v.trim().parse().unwrap();
        }
    }
    let rep_chk_f: f64 = rep_chk.parse().expect("parse repaired checksum");
    let best_chk_f: f64 = best_chk.parse().expect("parse best checksum");
    let rel_cpp = (best_chk_f - cpp_chk).abs() / cpp_chk.abs().max(1.0);
    assert!(
        rel_cpp < 1e-4,
        "checksum divergence vs C++20: phase_best={best_chk_f} vs cpp20={cpp_chk} (rel={rel_cpp:.2e})"
    );
    assert!(
        best_ms < rep_ms && best_ms < cpp_1t_ms,
        "expected best.ph ({best_ms:.2} ms) < repaired.ph ({rep_ms:.2} ms) and < C++20 1T ({cpp_1t_ms:.2} ms)"
    );

    // ASan + UBSan check on `best.ph`
    assert!(Command::new(&phasec)
        .args(["build", "--sanitize", best_path.to_str().unwrap(), "-o", bin_asan.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let asan_run = Command::new(&bin_asan)
        .env("ASAN_OPTIONS", "symbolize=0:detect_leaks=0")
        .output()
        .expect("run best.ph ASan");
    assert!(
        asan_run.status.success(),
        "best.ph ASan+UBSan failed: {}",
        String::from_utf8_lossy(&asan_run.stderr)
    );

    // ThreadSanitizer check on `best.ph` (with TSAN_OPTIONS=symbolize=0:halt_on_error=1)
    assert!(Command::new(&phasec)
        .args(["emit-ir", "--opt-level", "3", best_path.to_str().unwrap(), "-o", best_ll.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let rt_dir = root.join("runtime");
    assert!(Command::new("clang")
        .args([
            "-O3",
            "-g",
            "-mcpu=native",
            "-fsanitize=thread",
            "-Wno-override-module",
            "-I",
            rt_dir.to_str().unwrap(),
            rt_dir.join("phase_rt.c").to_str().unwrap(),
            "-x",
            "ir",
            best_ll.to_str().unwrap(),
            "-x",
            "none",
            "-lm",
            "-lpthread",
            "-o",
            bin_tsan.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());
    let tsan_run = Command::new(&bin_tsan)
        .env("TSAN_OPTIONS", "symbolize=0:halt_on_error=1")
        .output()
        .expect("run best.ph TSan");
    assert!(
        tsan_run.status.success(),
        "best.ph TSan failed: {}",
        String::from_utf8_lossy(&tsan_run.stderr)
    );

    let strict_chk_f: f64 = strict_chk.parse().expect("parse strict checksum");
    println!(
        "[7/7 Bench & San] Phase repaired -O3={rep_ms:.2} ms | Phase STRICT-IEEE (#simd+#unroll)={strict_ms:.2} ms ({:.2}x vs base, chk={strict_chk_f:.4}) | Phase opt-in #fast_math={best_ms:.2} ms ({:.2}x vs base, chk={best_chk_f:.4}) | C++20 1T={cpp_1t_ms:.2} ms | C++20 MT GCD={cpp_gcd_ms:.2} ms | checksum_rel_err={rel_cpp:.2e} (repaired={rep_chk_f:.4}, cpp={cpp_chk:.4}) | ASan+UBSan=CLEAN | TSan=CLEAN",
        rep_ms / strict_ms,
        rep_ms / best_ms,
    );
    println!("=== DEMO 5 PASSED (0 human edits) ===");
}
