use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use phase_agent::autotune::{AutotuneConfig, AutotuneResult, autotune_source};
use phase_agent::diagnostics::check_source_json;
use phase_agent::fmt::{ast_structurally_eq, format_source};
use phase_agent::patch::{
    DecodedPhpt, PatchOp, PatchRequest, apply_patch, apply_phpt, apply_phpt_source, crc32c,
    decode_phpt_any,
};
use phase_agent::verify::{verify_program, verify_witness};
use phase_graph::ast_to_graph;
use phase_lexer::tokenize;
use phase_parser::parse_program;
use phase_qasm::{
    circuits_to_openqasm3, estimate_resources, lower_program_to_circuits, optimize_circuit,
    validate_openqasm3,
};

struct Workload<'a> {
    name: &'a str,
    draft_rel: &'a str,
    expected_diag: &'a str,
    repair_rel: &'a str,
    repair_phpt_rel: &'a str,
    sched_phpt_rel: &'a str,
    clean_rel: &'a str,
    report_rel: &'a str,
    best_rel: &'a str,
}

const WORKLOADS: &[Workload<'_>] = &[
    Workload {
        name: "01_gamedev_rollback_physics",
        draft_rel: "drafts/01_gamedev_rollback_physics_draft.ph",
        expected_diag: "E_NO_ACTIVE_REGION",
        repair_rel: "patches/01_repair.json",
        repair_phpt_rel: "patches/01_repair.phpt",
        sched_phpt_rel: "patches/01_sched.phpt",
        clean_rel: "01_gamedev_rollback_physics.ph",
        report_rel: "autotuned/01_gamedev_rollback_physics_report.json",
        best_rel: "autotuned/01_gamedev_rollback_physics_best.ph",
    },
    Workload {
        name: "02_gamedev_raymarch_fields",
        draft_rel: "drafts/02_gamedev_raymarch_fields_draft.ph",
        expected_diag: "E_PAR_ALIAS",
        repair_rel: "patches/02_repair.json",
        repair_phpt_rel: "patches/02_repair.phpt",
        sched_phpt_rel: "patches/02_sched.phpt",
        clean_rel: "02_gamedev_raymarch_fields.ph",
        report_rel: "autotuned/02_gamedev_raymarch_fields_report.json",
        best_rel: "autotuned/02_gamedev_raymarch_fields_best.ph",
    },
    Workload {
        name: "03_ml_fused_mlp_gemm",
        draft_rel: "drafts/03_ml_fused_mlp_gemm_draft.ph",
        expected_diag: "E_BORROW_ALIAS",
        repair_rel: "patches/03_repair.json",
        repair_phpt_rel: "patches/03_repair.phpt",
        sched_phpt_rel: "patches/03_sched.phpt",
        clean_rel: "03_ml_fused_mlp_gemm.ph",
        report_rel: "autotuned/03_ml_fused_mlp_gemm_report.json",
        best_rel: "autotuned/03_ml_fused_mlp_gemm_best.ph",
    },
    Workload {
        name: "04_systems_csr_analytics",
        draft_rel: "drafts/04_systems_csr_analytics_draft.ph",
        expected_diag: "E_REGION_ESCAPE",
        repair_rel: "patches/04_repair.json",
        repair_phpt_rel: "patches/04_repair.phpt",
        sched_phpt_rel: "patches/04_sched.phpt",
        clean_rel: "04_systems_csr_analytics.ph",
        report_rel: "autotuned/04_systems_csr_analytics_report.json",
        best_rel: "autotuned/04_systems_csr_analytics_best.ph",
    },
    Workload {
        name: "05_quantum_mps_vqe",
        draft_rel: "drafts/05_quantum_mps_vqe_draft.ph",
        expected_diag: "E_QUANTUM_SHARED_BORROW",
        repair_rel: "patches/05_repair.json",
        repair_phpt_rel: "patches/05_repair.phpt",
        sched_phpt_rel: "patches/05_sched.phpt",
        clean_rel: "05_quantum_mps_vqe.ph",
        report_rel: "autotuned/05_quantum_mps_vqe_report.json",
        best_rel: "autotuned/05_quantum_mps_vqe_best.ph",
    },
];

fn agent_opt_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/agent_opt")
}

fn main() {
    let live = env::args().any(|a| a == "--live");
    let root = agent_opt_root();

    println!(
        "{:<30} | {:<23} | {:<10} | {:<12} | {:<12} | {:<8} | {:<14}",
        "Workload", "Diag -> Repair", "PHPT", "Base (ms)", "Best (ms)", "Speedup", "Schedule"
    );
    println!("{}", "-".repeat(124));

    for w in WORKLOADS {
        let draft_src = fs::read_to_string(root.join(w.draft_rel)).expect("read draft");
        let diag = check_source_json(0, w.draft_rel, &draft_src);
        assert!(!diag.ok, "draft {} should fail check", w.name);
        assert!(
            diag.diagnostics.iter().any(|d| d.code == w.expected_diag),
            "expected {} in {}, got {:?}",
            w.expected_diag,
            w.name,
            diag.diagnostics
        );

        let repair_json = fs::read_to_string(root.join(w.repair_rel)).expect("read repair json");
        let req: PatchRequest = serde_json::from_str(&repair_json).expect("parse PatchRequest");
        let patched = apply_patch(&draft_src, &req).expect("apply repair patch");
        let clean_src = fs::read_to_string(root.join(w.clean_rel)).expect("read clean .ph");
        assert_eq!(patched.formatted_source, clean_src, "repaired mismatch for {}", w.name);

        let repair_wire = fs::read(root.join(w.repair_phpt_rel)).expect("read repair phpt");
        match decode_phpt_any(&repair_wire).expect("decode repair phpt") {
            DecodedPhpt::Source(_) => {}
            other => panic!("expected self-contained source PHPT for {}, got {other:?}", w.name),
        }
        let patched_phpt = apply_phpt_source(&draft_src, None, &repair_wire).expect("apply repair phpt");
        assert_eq!(
            patched_phpt.formatted_source, clean_src,
            "repair phpt mismatch for {}",
            w.name
        );

        let fmt2 = format_source(&patched.formatted_source).expect("fmt idempotent");
        assert_eq!(fmt2, patched.formatted_source);
        let ast1 = parse_program(&tokenize(0, &clean_src).unwrap()).unwrap();
        let ast2 = parse_program(&tokenize(0, &fmt2).unwrap()).unwrap();
        assert!(ast_structurally_eq(&ast1, &ast2));

        let vrep = verify_program(&clean_src).expect("verify clean");
        assert!(vrep.ok && vrep.unproven_contracts.is_empty());
        for kw in &vrep.witnesses {
            verify_witness(kw).expect("valid witness");
        }

        let autotune_res: AutotuneResult = if live {
            let mut cfg = AutotuneConfig::default();
            cfg.budget = 6;
            cfg.runs_per_candidate = 5;
            cfg.allow_gpu = true;
            cfg.allow_fast_math = true;
            autotune_source(&clean_src, &cfg).expect("live autotune")
        } else {
            let rep_s = fs::read_to_string(root.join(w.report_rel)).expect("read saved report");
            serde_json::from_str(&rep_s).expect("parse AutotuneResult")
        };

        let best_src = fs::read_to_string(root.join(w.best_rel)).expect("read best .ph");
        let best_prog = parse_program(&tokenize(0, &best_src).unwrap()).unwrap();
        let mut best_ir = ast_to_graph(&best_prog);
        let sched_wire = fs::read(root.join(w.sched_phpt_rel)).expect("read sched phpt");
        assert!((20..=24).contains(&sched_wire.len()));
        assert!(decode_phpt_any(&sched_wire).is_ok());
        assert!(apply_phpt(&mut best_ir, &sched_wire).is_ok());
        let sched_applied = apply_phpt_source(&clean_src, None, &sched_wire).expect("apply sched phpt");
        if !live {
            assert_eq!(
                sched_applied.formatted_source, best_src,
                "sched phpt mismatch for {}",
                w.name
            );
        }
        let crc = crc32c(&sched_wire[..sched_wire.len() - 4]);

        let best_vrep = verify_program(&best_src).expect("verify best");
        assert!(best_vrep.ok && best_vrep.unproven_contracts.is_empty());

        if w.name.starts_with("05_") {
            let circuits = lower_program_to_circuits(&best_prog).expect("lower qkernels");
            assert_eq!(circuits.len(), 1);
            let opt_c: Vec<_> = circuits.iter().map(optimize_circuit).collect();
            let qasm = circuits_to_openqasm3(&opt_c).expect("circuits_to_openqasm3");
            validate_openqasm3(&qasm).expect("validate OpenQASM 3.0");
            let est = estimate_resources(&opt_c[0]);
            assert_eq!(est.num_qubits, 4);
        }

        let _ = PatchOp::DeleteNode {
            target_id: None,
            target_fn: None,
        };
        println!(
            "{:<30} | {:<23} | {:>2}B {:08x} | {:>10.3}ms | {:>10.3}ms | {:>6.3}x | {}",
            w.name,
            w.expected_diag,
            sched_wire.len(),
            crc,
            autotune_res.baseline_ms,
            autotune_res.best_ms,
            autotune_res.speedup,
            autotune_res.best_schedule.label()
        );
    }
}
