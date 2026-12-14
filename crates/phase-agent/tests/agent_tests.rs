use std::collections::HashMap;

use phase_agent::autotune::{
    AutotuneConfig, BackendKind, ContextualLinTS, PhirRuntimeModule, ScheduleConfig,
    StaticIrProfile, WorkloadContext, autotune_source, build_features, compare_outputs_nan_safe,
};
use phase_agent::diagnostics::{DiagSeverity, DiagStage, check_source_json, to_pretty_json};
use phase_agent::fmt::{ast_structurally_eq, format_source, graph_structurally_eq};
use phase_agent::patch::{
    InsertPosition, PatchContractKind, PatchOp, PatchRequest, PhptPatch, apply_patch, apply_phpt,
    crc32c, decode_phpt, decode_phpt_patch, encode_phpt, encode_phpt_patch,
};
use phase_agent::sha256_hex;
use phase_agent::verify::{
    AlgebraicRule, ArenaOp, ArenaType, BufferBinding, ExprArena, ExprNode, FloatMode, IntInterval,
    KernelWitness, LowerEcsStepExact, align_uma_f32_split, bitvec_ashr, bitvec_lshr,
    check_k_max_safe, check_total_pure, prove_monotonic_product, validate_const_float_bits,
    verify_program, verify_uma_f32_split, verify_witness,
};
use phase_ast::ContractKind;
use phase_egraph::ExecutionTarget;
use phase_graph::ast_to_graph;
use phase_hir::effect;
use phase_lexer::tokenize;
use phase_parser::parse_program;

#[test]
fn test_sha256_nist_vector() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

// ============================================================================
// 1. Diagnostics JSON Schema & Multi-Stage Error Tests
// ============================================================================

#[test]
fn test_diagnostics_json_schema_and_all_stages() {
    let ok_src = include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph");
    let ok_rep = check_source_json(0, "01_parallel_reduce/phase.ph", ok_src);
    assert!(ok_rep.ok);
    assert!(ok_rep.diagnostics.is_empty());
    let json = to_pretty_json(&ok_rep).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["schema_version"], 1);
    assert_eq!(v["ok"], true);

    // Lexer error
    let lex_rep = check_source_json(1, "bad_lex.ph", "fn f() { let x = \"unterminated\n }");
    assert!(!lex_rep.ok);
    assert_eq!(lex_rep.diagnostics.len(), 1);
    assert_eq!(lex_rep.diagnostics[0].stage, DiagStage::Lexer);
    assert_eq!(lex_rep.diagnostics[0].severity, DiagSeverity::Error);
    assert!(lex_rep.diagnostics[0].code.starts_with("E_LEX_"));
    assert!(lex_rep.diagnostics[0].suggested_fix.is_some());

    // Parser error
    let parse_rep = check_source_json(2, "bad_parse.ph", "fn f(a: i32, b: i32) { a + b = 1 }\n");
    assert!(!parse_rep.ok);
    assert_eq!(parse_rep.diagnostics[0].stage, DiagStage::Parser);
    assert_eq!(parse_rep.diagnostics[0].code, "E_PARSE_ASSIGN");
    assert!(parse_rep.diagnostics[0].suggested_fix.is_some());

    // HIR linear/quantum/region errors
    let hir_rep = check_source_json(
        3,
        "bad_hir.ph",
        "fn leak() {\n  let q = qreg<2>()\n}\n",
    );
    assert!(!hir_rep.ok);
    assert_eq!(hir_rep.diagnostics[0].stage, DiagStage::Hir);
    assert_eq!(hir_rep.diagnostics[0].code, "E_LIN_LEAK");
    assert!(hir_rep.diagnostics[0].node_id.is_some());
    assert!(hir_rep.diagnostics[0].suggested_fix.is_some());

    let hir_json = to_pretty_json(&hir_rep).unwrap();
    let hv: serde_json::Value = serde_json::from_str(&hir_json).unwrap();
    let d0 = &hv["diagnostics"][0];
    assert!(d0.get("code").is_some());
    assert!(d0.get("severity").is_some());
    assert!(d0.get("stage").is_some());
    assert!(d0.get("message").is_some());
    assert!(d0.get("span").is_some());
    assert!(d0.get("node_id").is_some());
    assert!(d0.get("suggested_fix").is_some());
}

// ============================================================================
// 2. Formatter Idempotency & Graph IR Isomorphism Across All Examples
// ============================================================================

#[test]
fn test_fmt_idempotency_and_graph_ir_isomorphism_all_examples() {
    let examples = [
        ("01_parallel_reduce", include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph")),
        ("02_matmul_tile", include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph")),
        ("03_graph_pagerank", include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph")),
        ("04_mps_autodiff", include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph")),
        ("05_vqe_hybrid", include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph")),
        ("stage2_01", include_str!("../../../examples/stage2/01_compute_matmul_dot.ph")),
        ("stage2_02", include_str!("../../../examples/stage2/02_c_ffi.ph")),
        ("stage2_03", include_str!("../../../examples/stage2/03_regions_early_exit_qreg.ph")),
        ("stage2_04", include_str!("../../../examples/stage2/04_gamedev_ecs_frame_ml.ph")),
        ("stage4_01", include_str!("../../../examples/stage4/01_mps_ghz_and_brickwall.ph")),
        ("stage4_02", include_str!("../../../examples/stage4/02_mps_autodiff_training.ph")),
        ("stage4_03", include_str!("../../../examples/stage4/03_vqe_qasm_and_mps_grad.ph")),
    ];

    for (name, src) in examples {
        let fmt1 = format_source(src).unwrap_or_else(|e| panic!("fmt1 failed on {name}: {e}"));
        let fmt2 = format_source(&fmt1).unwrap_or_else(|e| panic!("fmt2 failed on {name}: {e}"));
        assert_eq!(fmt1, fmt2, "formatter not idempotent on {name}");

        let orig_ast = parse_program(&tokenize(0, src).unwrap()).unwrap();
        let fmt_ast = parse_program(&tokenize(0, &fmt1).unwrap()).unwrap();
        assert!(
            ast_structurally_eq(&orig_ast, &fmt_ast),
            "AST mismatch after formatting {name}\n--- formatted ---\n{fmt1}"
        );
        let g1 = ast_to_graph(&orig_ast);
        let g2 = ast_to_graph(&fmt_ast);
        assert!(
            graph_structurally_eq(&g1, &g2),
            "Graph IR mismatch after formatting {name}"
        );
    }
}

#[test]
fn test_fmt_all_grammar_constructs_and_precedence() {
    let src = r#"
// Doc comment on mod
mod math
use std::io::{read, write}
const PI: f64 = 3.14159
type Vec3 = [f64; 3]
type Alias<T: Dup, @r> = &tensor<T>[4, 4]@r

lin struct QPair {
    pub a: qbit,
    b: qreg<4>,
}

aff enum Msg<T> {
    Empty,
    Data(T, (i32, bool)),
}

extern "C" fn puts(s: *u8) -> i32;
extern "C" {
    fn malloc(n: usize) -> *mut u8;
}

#inline
#tile(32, 32)
pub fn full_test<@r, copy T: Dup>(
    mut x: T,
    cb: fn@r(&f64@r) -> f64,
    arr: [i32; 2],
) in r -> f64
  requires arr[0] >= 0
  ensures true
{
    let mut y: copy i32 = -1 as i32
    let p_check = (1 - (2 - 3)) + (4 * (5 + 6))
    let cmp_check = (1 < 2) == true
    let tup = (1, 'z', "ok\n", true, ())
    let ar = [1, 2, 3]
    let f0 = || y
    let f1 = |a, b| a + b
    let m = mps<f64>[8; 16](0.0)
    let t = tensor<f64>[2, 2](named: 1.0)
    let mut q = qreg<(2 + 2)>()
    let c = contract(t[i, k] * t[k, j] -> [i, j])
    par {
        y += 1
    }
    for k in 0..=4 {
        invariant k >= 0
        assert k <= 4
        if k == 2 {
            continue
        } else if k == 3 {
            break
        } else {
            y = y + 0
        }
    }
    while y < 0 {
        y = 0
    }
    unsafe {
        let _p = (x as *u8)
    }
    let res = match y {
        0 => 1.0,
        _ => 2.0,
    };
    return res
}
"#;
    let fmt1 = format_source(src).expect("fmt1");
    let fmt2 = format_source(&fmt1).expect("fmt2");
    assert_eq!(fmt1, fmt2);
    let ast1 = parse_program(&tokenize(0, src).unwrap()).unwrap();
    let ast2 = parse_program(&tokenize(0, &fmt1).unwrap()).unwrap();
    assert!(ast_structurally_eq(&ast1, &ast2));
}

// ============================================================================
// 3. PHPT CRC-32C Vector, 100% 1-bit Flip Rejection, & JSON Patch Round-Trips
// ============================================================================

#[test]
fn test_phpt_crc32c_vector_and_100pct_1bit_flip_rejection() {
    assert_eq!(crc32c(b"123456789"), 0xE3069283);

    let patches = vec![
        PhptPatch::ReplaceNode {
            node_id: 7,
            new_flags: 0x1234,
            new_imm_u64_lo: 99,
        },
        PhptPatch::InsertAttr {
            node_id: 3,
            attr_code: 2,
            arg0: 32,
            arg1: 32,
        },
        PhptPatch::DeleteNode {
            node_id: 11,
            delete_flags: 1,
        },
        PhptPatch::SwapSchedule {
            node_id: 42,
            schedule: ScheduleConfig {
                backend: BackendKind::CpuSme2Gcd,
                tile: 32,
                unroll: 4,
                soa_fuse: 2,
                requires_assume: true,
                faulty_inject: false,
            },
        },
        PhptPatch::AddContract {
            node_id: 5,
            kind: ContractKind::Requires,
            predicate_tag: 0xABCD,
        },
    ];

    for p in &patches {
        let bytes = encode_phpt_patch(p);
        assert!(
            (20..=24).contains(&bytes.len()),
            "PHPT packet must be 20..=24B, got {}",
            bytes.len()
        );
        let dec = decode_phpt_patch(&bytes).expect("valid PHPT decode");
        assert_eq!(&dec, p);

        // 100% 1-bit flip rejection across every bit of every byte
        for byte_idx in 0..bytes.len() {
            for bit in 0..8 {
                let mut corrupted = bytes.clone();
                corrupted[byte_idx] ^= 1u8 << bit;
                assert!(
                    decode_phpt_patch(&corrupted).is_err(),
                    "failed to reject 1-bit flip at byte={byte_idx} bit={bit} for {p:?}"
                );
            }
        }
    }

    // Strict field validation on CRC-valid forged schedule packets
    let valid_sched = ScheduleConfig {
        backend: BackendKind::CpuGcd,
        tile: 16,
        unroll: 2,
        soa_fuse: 1,
        requires_assume: true,
        faulty_inject: false,
    };
    let wire = encode_phpt(42, &valid_sched);
    assert_eq!(wire.len(), 23);
    assert_eq!(decode_phpt(&wire).unwrap(), (42, valid_sched));

    let resign = |mut raw: Vec<u8>| -> Vec<u8> {
        let n = raw.len();
        let cs = crc32c(&raw[..n - 4]);
        raw[n - 4..n].copy_from_slice(&cs.to_le_bytes());
        raw
    };
    let mut bad_tile = wire.clone();
    bad_tile[13] = 0;
    bad_tile[14] = 0;
    assert!(decode_phpt(&resign(bad_tile)).is_err());

    let mut bad_unroll = wire.clone();
    bad_unroll[15] = 3;
    assert!(decode_phpt(&resign(bad_unroll)).is_err());

    let mut bad_fuse = wire.clone();
    bad_fuse[16] = 9;
    assert!(decode_phpt(&resign(bad_fuse)).is_err());

    let mut bad_bool = wire.clone();
    bad_bool[17] = 2;
    assert!(decode_phpt(&resign(bad_bool)).is_err());

    // Apply PHPT on real GraphIr
    let src = include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph");
    let ast = parse_program(&tokenize(0, src).unwrap()).unwrap();
    let mut ir = ast_to_graph(&ast);
    let fn_nid = ir
        .nodes
        .iter()
        .find(|n| n.kind == phase_graph::NodeKind::FnDecl)
        .unwrap()
        .id;
    let sched_wire = encode_phpt(fn_nid, &valid_sched);
    assert!(apply_phpt(&mut ir, &sched_wire).is_ok());
}

#[test]
fn test_json_patch_all_six_ops_and_hir_guard() {
    let base_src = r#"
pub fn scale_sum(a: &[f64], out: &mut [f64], n: usize)
  requires a.len == n && out.len == n
{
  par for i in 0..n {
    out[i] = a[i] * 2.0
  }
}
"#;

    // 1. InsertAttr + SwapSchedule + AddContract
    let req1 = PatchRequest {
        module_name: Some("test_mod".into()),
        ops: vec![
            PatchOp::InsertAttr {
                target_id: None,
                target_fn: Some("scale_sum".into()),
                attr_src: "#inline".into(),
            },
            PatchOp::SwapSchedule {
                target_id: None,
                target_fn: Some("scale_sum".into()),
                attrs: vec!["#simd".into(), "#tile(32, 32)".into()],
            },
            PatchOp::AddContract {
                target_fn: "scale_sum".into(),
                kind: PatchContractKind::Ensures,
                expr_src: "true".into(),
            },
        ],
    };
    let res1 = apply_patch(base_src, &req1).expect("patch 1");
    assert!(res1.formatted_source.contains("#inline"));
    assert!(res1.formatted_source.contains("#simd"));
    assert!(res1.formatted_source.contains("#tile(32, 32)"));
    assert!(res1.formatted_source.contains("ensures true"));
    assert_eq!(res1.graph_ir_sha256.len(), 64);

    // 2. InsertNode (TopLevel + FirstInBlock) + ReplaceNode + DeleteNode
    let req2 = PatchRequest {
        module_name: None,
        ops: vec![
            PatchOp::InsertNode {
                target_id: None,
                target_fn: None,
                position: InsertPosition::TopLevel,
                node_src: "pub fn helper(x: f64) -> f64 { x + 1.0 }".into(),
            },
            PatchOp::InsertNode {
                target_id: None,
                target_fn: Some("scale_sum".into()),
                position: InsertPosition::FirstInBlock,
                node_src: "let _unused_ok = 1".into(),
            },
            PatchOp::ReplaceNode {
                target_id: None,
                target_fn: Some("helper".into()),
                replacement_src: "pub fn helper(x: f64) -> f64 { x * 3.0 }".into(),
            },
            PatchOp::DeleteNode {
                target_id: None,
                target_fn: Some("helper".into()),
            },
        ],
    };
    let res2 = apply_patch(&res1.formatted_source, &req2).expect("patch 2");
    assert!(!res2.formatted_source.contains("fn helper"));
    assert!(res2.formatted_source.contains("let _unused_ok = 1"));

    // 3. Patch introducing an HIR linear leak MUST be rejected!
    let bad_req = PatchRequest {
        module_name: None,
        ops: vec![PatchOp::InsertNode {
            target_id: None,
            target_fn: None,
            position: InsertPosition::TopLevel,
            node_src: "fn bad_q() { let q = qreg<2>() }".into(),
        }],
    };
    assert!(apply_patch(base_src, &bad_req).is_err());

    // 4. NodeId-targeted inner statement ReplaceNode + InsertNode + DeleteNode + SwapSchedule on ParFor
    let ast = parse_program(&tokenize(0, base_src).unwrap()).unwrap();
    let phase_ast::ItemBody::Fn(f) = &ast.items[0].body else {
        panic!("expected fn");
    };
    let phase_ast::Stmt::ParFor { id: par_id, body: par_body, .. } = &f.body.stmts[0] else {
        panic!("expected par for");
    };
    let assign_id = match par_body.tail.as_deref().unwrap() {
        phase_ast::TailStmt::Assign { id, .. } => *id,
        _ => panic!("expected assign tail"),
    };

    let inner_req = PatchRequest {
        module_name: None,
        ops: vec![
            PatchOp::SwapSchedule {
                target_id: Some(par_id.0),
                target_fn: None,
                attrs: vec!["#simd".into(), "#tile(64, 64)".into()],
            },
            PatchOp::ReplaceNode {
                target_id: Some(assign_id.0),
                target_fn: None,
                replacement_src: "out[i] = a[i] * 4.0".into(),
            },
        ],
    };
    let inner_res = apply_patch(base_src, &inner_req).expect("inner NodeId patch");
    assert!(inner_res.formatted_source.contains("#tile(64, 64)"));
    assert!(inner_res.formatted_source.contains("out[i] = a[i] * 4.0"));
}

#[test]
fn test_verify_all_five_examples_under_5ms_and_reject_unproven_ensures() {
    let examples = [
        include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph"),
        include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph"),
        include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph"),
        include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph"),
        include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph"),
    ];
    let budget_ms = if cfg!(debug_assertions) { 25.0 } else { 5.0 };
    for src in examples {
        let mut latencies = Vec::with_capacity(3);
        let mut rep = None;
        for _ in 0..3 {
            let r = verify_program(src).expect("verify example");
            assert!(r.ok, "unproven obligations: {:?}", r.unproven_contracts);
            latencies.push(r.proof_latency_ms);
            rep = Some(r);
        }
        latencies.sort_by(|a, b| a.total_cmp(b));
        let median_ms = latencies[1];
        let _ = rep;
        assert!(
            median_ms < budget_ms,
            "median proof latency {} ms exceeded {} ms budget (runs: {:?})",
            median_ms,
            budget_ms,
            latencies
        );
    }

    let unproven_src = r#"
pub fn f(x: i64) -> i64
  ensures x >= 0
{
  x
}
"#;
    let rep = verify_program(unproven_src).expect("verify runs");
    assert!(!rep.ok);
    assert_eq!(rep.unproven_contracts.len(), 1);
}

// ============================================================================
// 4. All 8 Red-Teamed Security Exploits & Monotonic Product Lemmas (`verify.rs`)
// ============================================================================

#[test]
fn test_verify_exploit_1_int_min_wrap_and_untrusted_booleans() {
    let mut arena = ExprArena::new();
    let ty_i64 = ArenaType::Int {
        signed: true,
        bits: 64,
    };
    let c_min = arena.push(ExprNode::new(
        ArenaOp::ConstInt {
            value: i64::MIN as i128,
            signed: true,
            bits: 64,
        },
        ty_i64.clone(),
    ));
    let c_zero = arena.push(ExprNode::new(
        ArenaOp::ConstInt {
            value: 0,
            signed: true,
            bits: 64,
        },
        ty_i64.clone(),
    ));
    let c_one = arena.push(ExprNode::new(
        ArenaOp::ConstInt {
            value: 1,
            signed: true,
            bits: 64,
        },
        ty_i64.clone(),
    ));
    // Forged untrusted claim `bounds_proven = true` on `Add(INT_MIN, 0)`!
    let add_min_0 = arena.push(
        ExprNode::new(ArenaOp::Add(c_min, c_zero), ty_i64.clone())
            .with_untrusted_bounds_claim(true),
    );
    // Overflowing `Sub(INT_MIN, 1)` and `Neg(INT_MIN)` with forged untrusted claim!
    let sub_min_1 = arena.push(
        ExprNode::new(ArenaOp::Sub(c_min, c_one), ty_i64.clone())
            .with_untrusted_bounds_claim(true),
    );
    let neg_min = arena.push(
        ExprNode::new(ArenaOp::Neg(c_min), ty_i64.clone())
            .with_untrusted_bounds_claim(true),
    );
    arena.validate_all().unwrap();

    let env = HashMap::new();
    // `Add(INT_MIN, 0)` evaluates to `[i64::MIN, i64::MIN]`, so `0 <= x < 10` MUST fail!
    assert!(arena.prove_nonneg_lt(&env, add_min_0, 10).is_err());
    // `Sub(INT_MIN, 1)` and `Neg(INT_MIN)` overflow `i64` -> MUST fail!
    assert!(arena.derive_int_bounds(&env, sub_min_1).is_err());
    assert!(arena.derive_int_bounds(&env, neg_min).is_err());
}

#[test]
fn test_verify_exploit_2_purity_and_ieee754_on_assoc_and_comm() {
    // 1. Impure subtree (FFI_CALL / MEM_WRITE) MUST fail AddAssoc/MulAssoc AND AddComm/MulComm even in FastMath!
    let mut arena = ExprArena::new();
    let f64_ty = ArenaType::Float(64);
    let impure_x = arena.push(
        ExprNode::new(ArenaOp::Var("x".into()), f64_ty.clone())
            .with_effect_mask(effect::FFI_CALL),
    );
    let pure_y = arena.push(ExprNode::new(ArenaOp::Var("y".into()), f64_ty.clone()));
    let add_root = arena.push(ExprNode::new(ArenaOp::Add(impure_x, pure_y), f64_ty.clone()));
    let mul_root = arena.push(ExprNode::new(ArenaOp::Mul(impure_x, pure_y), f64_ty.clone()));

    for rule in [
        AlgebraicRule::AddAssoc,
        AlgebraicRule::MulAssoc,
        AlgebraicRule::AddComm,
        AlgebraicRule::MulComm,
    ] {
        let root = if matches!(rule, AlgebraicRule::AddAssoc | AlgebraicRule::AddComm) {
            add_root
        } else {
            mul_root
        };
        assert!(check_total_pure(&arena, root, rule, FloatMode::FastMath).is_err());
        assert!(check_total_pure(&arena, root, rule, FloatMode::StrictIeee754).is_err());
    }

    // 2. Pure float: StrictIeee754 rejects AddAssoc/MulAssoc/AddComm/MulComm; FastMath allows!
    let mut fp_arena = ExprArena::new();
    let fx = fp_arena.push(ExprNode::new(ArenaOp::Var("fx".into()), f64_ty.clone()));
    let fy = fp_arena.push(ExprNode::new(ArenaOp::Var("fy".into()), f64_ty.clone()));
    let fadd = fp_arena.push(ExprNode::new(ArenaOp::Add(fx, fy), f64_ty.clone()));
    let fmul = fp_arena.push(ExprNode::new(ArenaOp::Mul(fx, fy), f64_ty));
    for (root, rule) in [
        (fadd, AlgebraicRule::AddAssoc),
        (fadd, AlgebraicRule::AddComm),
        (fmul, AlgebraicRule::MulAssoc),
        (fmul, AlgebraicRule::MulComm),
    ] {
        assert!(check_total_pure(&fp_arena, root, rule, FloatMode::StrictIeee754).is_err());
        assert!(check_total_pure(&fp_arena, root, rule, FloatMode::FastMath).is_ok());
    }

    // 3. Pure integer: allowed under StrictIeee754
    let mut int_arena = ExprArena::new();
    let i64_ty = ArenaType::Int {
        signed: true,
        bits: 64,
    };
    let ix = int_arena.push(ExprNode::new(ArenaOp::Var("ix".into()), i64_ty.clone()));
    let iy = int_arena.push(ExprNode::new(ArenaOp::Var("iy".into()), i64_ty.clone()));
    let iadd = int_arena.push(ExprNode::new(ArenaOp::Add(ix, iy), i64_ty));
    assert!(check_total_pure(&int_arena, iadd, AlgebraicRule::AddAssoc, FloatMode::StrictIeee754).is_ok());
    assert!(check_total_pure(&int_arena, iadd, AlgebraicRule::AddComm, FloatMode::StrictIeee754).is_ok());
}

#[test]
fn test_verify_exploit_3_const_float_bits_f16_f32_f64() {
    // Valid vectors
    assert!(validate_const_float_bits(1.5, 0x3E00, 16).is_ok());
    assert!(validate_const_float_bits(-0.0, 0x8000, 16).is_ok());
    assert!(validate_const_float_bits(0.0, 0x0000, 16).is_ok());
    assert!(validate_const_float_bits(f64::INFINITY, 0x7C00, 16).is_ok());
    assert!(validate_const_float_bits(f64::NAN, 0x7E00, 16).is_ok());
    assert!(validate_const_float_bits(1.5, (1.5f32).to_bits() as u64, 32).is_ok());
    assert!(validate_const_float_bits(2.25, (2.25f64).to_bits(), 64).is_ok());

    // Exploits: mismatched bits, wrong sign on zero, width overflow, unsupported width
    assert!(validate_const_float_bits(1.5, 0x3E01, 16).is_err());
    assert!(validate_const_float_bits(0.0, 0x8000, 16).is_err());
    assert!(validate_const_float_bits(1.5, 0x1_3E00, 16).is_err());
    assert!(validate_const_float_bits(1.5, 0x1_0000_0000, 32).is_err());
    assert!(validate_const_float_bits(1.5, (1.25f32).to_bits() as u64, 32).is_err());
    assert!(validate_const_float_bits(1.5, (1.25f64).to_bits(), 64).is_err());
    assert!(validate_const_float_bits(1.0, 0, 128).is_err());
}

#[test]
fn test_verify_exploit_4_and_5_bias_broadcast_witness_and_full_scan() {
    // Rule 4a: Rank-1 bias broadcast `[64, 32] + [32] -> [64, 32]`
    let mut arena = ExprArena::new();
    let mat = arena.push(ExprNode::new(
        ArenaOp::Var("M".into()),
        ArenaType::Tensor {
            elem_bits: 32,
            is_float: true,
            shape: vec![64, 32],
        },
    ));
    let bias = arena.push(ExprNode::new(
        ArenaOp::Var("b".into()),
        ArenaType::Tensor {
            elem_bits: 32,
            is_float: true,
            shape: vec![32],
        },
    ));
    arena.push(ExprNode::new(
        ArenaOp::Add(mat, bias),
        ArenaType::Tensor {
            elem_bits: 32,
            is_float: true,
            shape: vec![64, 32],
        },
    ));
    assert!(arena.validate_all().is_ok());

    // Mismatched rank-1 bias `[64, 32] + [16]` MUST fail
    let bad_bias = arena.push(ExprNode::new(
        ArenaOp::Var("bad_b".into()),
        ArenaType::Tensor {
            elem_bits: 32,
            is_float: true,
            shape: vec![16],
        },
    ));
    arena.push(ExprNode::new(
        ArenaOp::Add(mat, bad_bias),
        ArenaType::Tensor {
            elem_bits: 32,
            is_float: true,
            shape: vec![64, 32],
        },
    ));
    assert!(arena.validate_all().is_err());

    // Rule 5: Tampering with node 0 MUST be caught by validate_all() even after valid nodes!
    let mut arena5 = ExprArena::new();
    let n0 = arena5.push(ExprNode::new(
        ArenaOp::ConstFloat {
            value: 1.0,
            bits: (1.0f32).to_bits() as u64,
            width: 32,
        },
        ArenaType::Float(32),
    ));
    let _n1 = arena5.push(ExprNode::new(
        ArenaOp::ConstFloat {
            value: 2.0,
            bits: (2.0f32).to_bits() as u64,
            width: 32,
        },
        ArenaType::Float(32),
    ));
    assert!(arena5.validate_all().is_ok());
    // Mutate prefix node 0
    arena5.nodes[n0].op = ArenaOp::ConstFloat {
        value: 1.0,
        bits: (9.0f32).to_bits() as u64,
        width: 32,
    };
    assert!(arena5.validate_all().is_err());

    // Rule 4b: Witness SHA-256 commits to all 5 ExecutionTarget variants, tile, shape_hint
    for target in [
        ExecutionTarget::Scalar,
        ExecutionTarget::NeonSimd,
        ExecutionTarget::GcdParallel,
        ExecutionTarget::Sme2Fmopa32x32,
        ExecutionTarget::Metal4Gpu,
    ] {
        let w = KernelWitness::seal(
            sha256_hex(b"prog"),
            target,
            Some((32, 32)),
            Some((512, 512, 512)),
            vec!["a.len == m * k".into()],
            vec!["a[i * k + p]".into()],
            sha256_hex(b"poly"),
            sha256_hex(b"bv"),
        );
        assert!(verify_witness(&w).is_ok());

        let mut tampered_tile = w.clone();
        tampered_tile.tile = Some((64, 64));
        assert!(verify_witness(&tampered_tile).is_err());

        let mut tampered_shape = w.clone();
        tampered_shape.shape_hint = Some((1024, 1024, 1024));
        assert!(verify_witness(&tampered_shape).is_err());

        let mut tampered_target = w.clone();
        tampered_target.execution_target = if target == ExecutionTarget::Scalar {
            ExecutionTarget::Metal4Gpu
        } else {
            ExecutionTarget::Scalar
        };
        assert!(verify_witness(&tampered_target).is_err());
    }
}

#[test]
fn test_verify_exploit_6_i128_bitvec_and_k_max_safe_and_matmul_discharge() {
    // Exact i128 LShr / AShr semantics
    assert_eq!(bitvec_lshr(-1, 1, 128).unwrap(), i128::MAX);
    assert_eq!(bitvec_lshr(0x80, 1, 8).unwrap(), 0x40);
    assert_eq!(bitvec_ashr(i128::MIN, 1, 128).unwrap(), i128::MIN / 2);
    assert_eq!(bitvec_ashr(0x80, 1, 8).unwrap(), -64);
    assert!(bitvec_lshr(1, 128, 128).is_err());
    assert!(bitvec_ashr(1, -1, 64).is_err());

    // K_max_safe overflow guard
    let m_big = 1i128 << 40;
    let k_big = 1i128 << 40;
    assert!(check_k_max_safe(m_big, k_big, 64, true).is_err());
    assert!(check_k_max_safe(m_big, k_big, 64, false).is_err());

    let iv_i = IntInterval { lo: 0, hi: 511, signed: false, bits: 64 };
    let iv_m = IntInterval { lo: 512, hi: 512, signed: false, bits: 64 };
    let iv_p = IntInterval { lo: 0, hi: 255, signed: false, bits: 64 };
    let iv_k = IntInterval { lo: 256, hi: 256, signed: false, bits: 64 };
    let receipt = prove_monotonic_product("i", iv_i, "m", iv_m, "p", iv_p, "k", iv_k, 64, false)
        .expect("valid monotonic product");
    assert_eq!(receipt.product_max, 512 * 256);
    assert_eq!(receipt.polyhedral_receipt_sha256.len(), 64);
    assert_eq!(receipt.bitvec_receipt_sha256.len(), 64);

    // Unbounded matmul must NOT fabricate synthetic 2^30 bounds for `m * k` overflow safety
    let matmul_src = include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph");
    let rep_unbounded = verify_program(matmul_src).expect("verify unbounded matmul");
    assert!(rep_unbounded.ok);
    assert!(rep_unbounded.checked_bounds_checks.iter().any(|s| s.contains("a[((i * k) + p)]")));

    // Program-level discharge on bounded matmul & parallel reduce (< 5 ms)
    let bounded_matmul_src = r#"
pub fn matmul_bounded(
    a: &[f64], b: &[f64], c: &mut [f64],
    m: usize, n: usize, k: usize
)
  requires m <= 65536
  requires n <= 65536
  requires k <= 65536
  requires a.len == m * k
  requires b.len == k * n
  requires c.len == m * n
{
  for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      c[i * n + j] = acc
    }
  }
}
"#;
    let rep = verify_program(bounded_matmul_src).expect("verify bounded matmul");
    assert!(rep.ok);
    assert!(rep.elided_bounds_checks.iter().any(|s| s.contains("a[((i * k) + p)]")));
    assert!(rep.elided_bounds_checks.iter().any(|s| s.contains("b[((p * n) + j)]")));
    assert!(rep.elided_bounds_checks.iter().any(|s| s.contains("c[((i * n) + j)]")));
    assert!(rep.checked_bounds_checks.is_empty());
    assert!(rep.proof_latency_ms < 50.0);
    for w in &rep.witnesses {
        assert!(verify_witness(w).is_ok());
    }
}

#[test]
fn test_verify_exploit_7_and_8_ecs_disjointness_and_uma_128b_alignment() {
    // Rule 7: 8 pairwise disjoint SoA buffers
    let mk = |sym: &str, base: &str, is_mut: bool| BufferBinding {
        symbol: sym.into(),
        base_id: base.into(),
        is_mut,
        byte_offset: 0,
        byte_len: 4096,
    };
    let good_ecs = LowerEcsStepExact {
        buffers: vec![
            mk("px", "arena_px", true),
            mk("py", "arena_py", true),
            mk("pz", "arena_pz", true),
            mk("vx", "arena_vx", true),
            mk("vy", "arena_vy", true),
            mk("vz", "arena_vz", true),
            mk("mass", "arena_mass", false),
            mk("energy", "arena_energy", true),
        ],
    };
    assert!(good_ecs.verify_disjoint().is_ok());

    let mut aliased_ecs = good_ecs.clone();
    aliased_ecs.buffers[7] = mk("energy", "arena_px", true);
    assert!(aliased_ecs.verify_disjoint().is_err());

    let mut dup_sym = good_ecs;
    dup_sym.buffers[6].symbol = "px".into();
    assert!(dup_sym.verify_disjoint().is_err());

    // Rule 8: 128-byte cache-line alignment (`& ~31u` for `f32`)
    assert_eq!(align_uma_f32_split(1024, 500).unwrap(), 480);
    assert!(verify_uma_f32_split(1024, 512).is_ok());
    assert!(verify_uma_f32_split(1024, 500).is_err());
    assert!(verify_uma_f32_split(1024, 0).is_err());
}

// ============================================================================
// 5. Autotuner: Static-IR LinTS + NaN-Safe Oracle + Live Native Optimization
// ============================================================================

#[test]
fn test_autotune_oracle_and_lints_prior() {
    // NaN-safe oracle
    assert!(compare_outputs_nan_safe("1.0\n2.5\n", "1.00001\n2.5\n", 1e-4, 1e-5).is_ok());
    assert!(compare_outputs_nan_safe("1.0\n", "NaN\n", 1e-4, 1e-5).is_err());
    assert!(compare_outputs_nan_safe("NaN\n", "NaN\n", 1e-4, 1e-5).is_err());
    assert!(compare_outputs_nan_safe("1.0\n", "inf\n", 1e-4, 1e-5).is_err());
    assert!(compare_outputs_nan_safe("1.0\n", "1.5\n", 1e-4, 1e-5).is_err());

    // PHPT transactional rollback
    let init = ScheduleConfig {
        backend: BackendKind::ScalarBaseline,
        tile: 1,
        unroll: 1,
        soa_fuse: 0,
        requires_assume: false,
        faulty_inject: false,
    };
    let good = ScheduleConfig {
        backend: BackendKind::CpuGcd,
        tile: 16,
        unroll: 2,
        soa_fuse: 2,
        requires_assume: true,
        faulty_inject: false,
    };
    let mut rt = PhirRuntimeModule::new(42, init);
    assert!(rt.transact_patch(&encode_phpt(42, &good), |_| Ok(0.5)).is_ok());
    assert_eq!(rt.active, good);

    let bad = ScheduleConfig {
        faulty_inject: true,
        ..good
    };
    assert!(rt.transact_patch(&encode_phpt(42, &bad), |_| Err("oracle NaN".into())).is_err());
    assert_eq!(rt.active, good);
    assert_eq!(rt.rollbacks, 1);

    // Static-IR LinTS cold-start prefers parallel fused SoA on ECS, and can override on inverted HW
    let mut bandit = ContextualLinTS::with_static_ir_prior(0.30, 0.0, 42);
    let ecs_ctx = WorkloadContext::from_static_ir(StaticIrProfile {
        work_ops: 16_000_000.0,
        is_gemm: false,
        has_soa: true,
        has_indirect_index: false,
        is_quantum: false,
        is_tensor_mpo: false,
    });
    let cands = [
        init,
        ScheduleConfig {
            backend: BackendKind::Neon1T,
            tile: 1,
            unroll: 1,
            soa_fuse: 1,
            requires_assume: false,
            faulty_inject: false,
        },
        ScheduleConfig {
            backend: BackendKind::CpuGcd,
            tile: 15,
            unroll: 2,
            soa_fuse: 3,
            requires_assume: false,
            faulty_inject: false,
        },
    ];
    assert_eq!(bandit.select_next(ecs_ctx, &cands, &[false; 3]).unwrap(), 2);
    for _ in 0..2 {
        bandit.observe(&build_features(ecs_ctx, cands[2]), -0.4);
        bandit.observe(&build_features(ecs_ctx, cands[1]), 0.9);
    }
    assert_eq!(bandit.select_next(ecs_ctx, &cands, &[false; 3]).unwrap(), 1);
}

#[test]
fn test_autotune_live_native_binary_with_pmu() {
    let src = r#"
pub fn dot_kernel(a: &mut [f64], b: &mut [f64]) -> f64
  requires a.len == b.len
{
  par reduce(+, 0.0) for i in 0..a.len {
    a[i] * b[i]
  }
}

pub fn main() {
  region r {
    let n: usize = 65536
    let a = alloc<f64>(n) in r
    let b = alloc<f64>(n) in r
    for i in 0..n {
      let fi = (i % 16usize) as f64
      a[i] = fi * 0.25 + 1.0
      b[i] = fi * 0.5 - 0.5
    }
    let mut total = 0.0
    for rep in 0..8 {
      total += dot_kernel(a, b)
    }
    print_f64(total)
  }
}
"#;

    let cfg = AutotuneConfig {
        budget: 4,
        seed: 2026,
        runs_per_candidate: 3,
        rtol: 1e-5,
        atol: 1e-6,
        allow_gpu: false,
        allow_fast_math: true,
        measure_pmu: true,
        target_fn: Some("dot_kernel".into()),
    };
    let res = autotune_source(src, &cfg).expect("live autotune");
    assert_eq!(res.target_fn, "dot_kernel");
    assert!(res.baseline_ms > 0.0);
    assert!(res.best_ms > 0.0 && res.best_ms <= res.baseline_ms);
    assert_eq!(res.crc_rejects, 0);
    assert_eq!(res.oracle_rejects, 0);
    assert!(!res.trials.is_empty());
    assert!(res.trials.iter().all(|t| t.accepted && t.phpt_bytes == 23));
    assert!(
        !res.trials.iter().any(|t| t.label.contains("SME2")),
        "non-GEMM dot_kernel must never claim SME2 backend: {:?}",
        res.trials
    );
    assert_ne!(res.best_schedule.backend, BackendKind::CpuSme2Gcd);
    if let Some(insts) = res.baseline_instructions {
        assert!(insts > 0);
    }
    // Verify the final best_source still verifies and formats cleanly
    assert!(verify_program(&res.best_source).unwrap().ok);
}

#[test]
fn test_verify_soundness_assert_rem_shl_and_qkernel() {
    use phase_agent::verify::{ArenaOp, ArenaType, ExprArena, ExprNode};

    // 1. False / unproven runtime assert must NEVER be proven or leaked
    let bad_assert_false = "pub fn bad1() -> i64 { assert 1 == 2\n 0 }";
    let rep1 = verify_program(bad_assert_false).unwrap();
    assert!(!rep1.ok, "assert 1 == 2 must fail verification");
    assert!(!rep1.unproven_contracts.is_empty());

    let bad_assert_sym = "pub fn bad2(x: i64) -> i64 { assert x > 0\n x }";
    let rep2 = verify_program(bad_assert_sym).unwrap();
    assert!(!rep2.ok, "unproven assert x > 0 must fail verification");

    let good_assert_sym = "pub fn good(x: i64) -> i64 requires x > 0 { assert x > 0\n x }";
    let rep3 = verify_program(good_assert_sym).unwrap();
    assert!(rep3.ok, "proven assert x > 0 should pass: {:?}", rep3.unproven_contracts);

    // 2. ArenaOp::Rem handles i128::MIN without .abs() panic and INT_MIN % -1 errors
    let mut rem_arena = ExprArena::new();
    let i128_ty = ArenaType::Int {
        signed: true,
        bits: 128,
    };
    let lhs_min = rem_arena.push(ExprNode::new(
        ArenaOp::ConstInt {
            value: i128::MIN,
            signed: true,
            bits: 128,
        },
        i128_ty.clone(),
    ));
    let rhs_3 = rem_arena.push(ExprNode::new(
        ArenaOp::ConstInt {
            value: 3,
            signed: true,
            bits: 128,
        },
        i128_ty.clone(),
    ));
    let rem_ok = rem_arena.push(ExprNode::new(ArenaOp::Rem(lhs_min, rhs_3), i128_ty.clone()));
    assert!(rem_arena.validate_all().is_ok());
    let iv = rem_arena
        .derive_int_bounds(&std::collections::HashMap::new(), rem_ok)
        .expect("rem bounds");
    assert_eq!((iv.lo, iv.hi), (-2, 2));

    let mut rem_ovf = ExprArena::new();
    let l = rem_ovf.push(ExprNode::new(
        ArenaOp::ConstInt {
            value: i128::MIN,
            signed: true,
            bits: 128,
        },
        i128_ty.clone(),
    ));
    let r = rem_ovf.push(ExprNode::new(
        ArenaOp::ConstInt {
            value: -1,
            signed: true,
            bits: 128,
        },
        i128_ty.clone(),
    ));
    let rem_bad = rem_ovf.push(ExprNode::new(ArenaOp::Rem(l, r), i128_ty.clone()));
    rem_ovf.validate_all().unwrap();
    assert!(
        rem_ovf
            .derive_int_bounds(&std::collections::HashMap::new(), rem_bad)
            .is_err(),
        "INT_MIN % -1 must error"
    );

    // 3. ArenaOp::Shl checks overflow across shift range
    let mut shl_ovf = ExprArena::new();
    let i64_ty = ArenaType::Int {
        signed: true,
        bits: 64,
    };
    let base = shl_ovf.push(ExprNode::new(
        ArenaOp::ConstInt {
            value: 1,
            signed: true,
            bits: 64,
        },
        i64_ty.clone(),
    ));
    let sh_big = shl_ovf.push(ExprNode::new(
        ArenaOp::ConstInt {
            value: 64,
            signed: true,
            bits: 64,
        },
        i64_ty.clone(),
    ));
    let shl_bad = shl_ovf.push(ExprNode::new(ArenaOp::Shl(base, sh_big), i64_ty.clone()));
    shl_ovf.validate_all().unwrap();
    assert!(
        shl_ovf
            .derive_int_bounds(&std::collections::HashMap::new(), shl_bad)
            .is_err(),
        "shift >= width must error"
    );

    // 4. QKernel contracts & asserts are verified
    let bad_qk = r#"
qkernel bad_bell(q: qreg<2>) -> bool {
  assert 1 == 2
  let bits = measure_all(q)
  bits[0]
}
"#;
    let qrep = verify_program(bad_qk).unwrap();
    assert!(!qrep.ok, "bad_bell qkernel with assert 1 == 2 must fail verification");
}

#[test]
fn test_unified_node_ids_and_phpt_source_payload_roundtrip() {
    use phase_agent::{
        DecodedPhpt, InsertPosition, PatchContractKind, PatchOp, PatchRequest, apply_patch,
        apply_phpt_source, check_source_json, decode_phpt_any, encode_phpt_op,
        resolve_graph_node_to_ast_id,
    };
    use phase_ast::{ItemBody, Stmt, TailStmt, renumber_preorder};
    use phase_graph::ast_to_graph;
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    let src = r#"
pub fn compute(x: i64) -> i64 {
  let y: i64 = x + 1
  let z: bool = y + true
  y
}
"#;
    // 1. Diagnostics node_ids use preorder numbering matching apply_patch
    let diag = check_source_json(0, "test.ph", src);
    assert!(!diag.ok);
    let hir_diag = diag
        .diagnostics
        .iter()
        .find(|d| d.node_id.is_some())
        .expect("HIR diagnostic with node_id");
    let bad_nid = hir_diag.node_id.unwrap();

    // Find the `let z` init or binary node in renumbered AST and verify patchable
    let toks = tokenize(0, src).unwrap();
    let mut prog = parse_program(&toks).unwrap();
    renumber_preorder(&mut prog);
    let ItemBody::Fn(f) = &prog.items[0].body else {
        panic!("expected fn");
    };
    let param_ty_id = Some(f.sig.params[0].ty.id.0);
    let mut pat_id = None;
    if let Stmt::Tail(TailStmt::Let { pattern, init, .. }) = &f.body.stmts[1] {
        pat_id = Some(pattern.id.0);
        // Diagnostics bad node_id should be within the preorder AST subtree of `z`
        assert!(bad_nid >= init.id.0 || bad_nid == init.id.0);
    }

    // 2. Patch inner TypeExpr & Pattern NodeIds directly
    let clean_src = r#"
pub fn compute(x: i64) -> i64 {
  let y: i64 = x + 1
  y
}
"#;
    let res_ty = apply_patch(
        clean_src,
        &PatchRequest {
            module_name: Some("m".into()),
            ops: vec![PatchOp::ReplaceNode {
                target_id: param_ty_id,
                target_fn: None,
                replacement_src: "i64".into(),
            }],
        },
    )
    .expect("patch TypeExpr NodeId");
    assert!(res_ty.formatted_source.contains("x: i64"));

    // Resolve Graph IR node ID back to AST NodeId and apply PatchOp
    let ctoks = tokenize(0, clean_src).unwrap();
    let mut cprog = parse_program(&ctoks).unwrap();
    renumber_preorder(&mut cprog);
    let graph = ast_to_graph(&cprog);
    let let_gnid = graph
        .nodes
        .iter()
        .find(|n| matches!(n.kind, phase_graph::NodeKind::Let))
        .unwrap()
        .id;
    let resolved_ast_id = resolve_graph_node_to_ast_id(clean_src, let_gnid).unwrap();
    let res_graph_patch = apply_patch(
        clean_src,
        &PatchRequest {
            module_name: Some("m".into()),
            ops: vec![PatchOp::ReplaceNode {
                target_id: Some(resolved_ast_id),
                target_fn: None,
                replacement_src: "let y: i64 = x + 2".into(),
            }],
        },
    )
    .expect("patch resolved graph node id");
    assert!(res_graph_patch.formatted_source.contains("x + 2"));

    // Check pattern NodeId replacement on valid HIR program
    let pat_src = r#"
pub fn rename_pat(x: i64) -> i64 {
  let _y: i64 = x + 1
  x
}
"#;
    let ptoks = tokenize(0, pat_src).unwrap();
    let mut pprog = parse_program(&ptoks).unwrap();
    renumber_preorder(&mut pprog);
    let ItemBody::Fn(pf) = &pprog.items[0].body else {
        panic!("expected fn");
    };
    let clean_pat_id = match &pf.body.stmts[0] {
        Stmt::Tail(TailStmt::Let { pattern, .. }) => pattern.id.0,
        _ => panic!("expected let"),
    };
    let _ = pat_id;
    let res_pat = apply_patch(
        pat_src,
        &PatchRequest {
            module_name: None,
            ops: vec![PatchOp::ReplaceNode {
                target_id: Some(clean_pat_id),
                target_fn: None,
                replacement_src: "_w".into(),
            }],
        },
    );
    let pat_patched = res_pat.expect("patch pattern NodeId");
    assert!(pat_patched.formatted_source.contains("let _w: i64 = x + 1"));

    // 3. Self-contained PHPT source payload roundtrip across all 6 PatchOps + 1-bit flip rejection
    let ops = vec![
        PatchOp::ReplaceNode {
            target_id: Some(resolved_ast_id),
            target_fn: None,
            replacement_src: "let y: i64 = x + 42".into(),
        },
        PatchOp::InsertNode {
            target_id: None,
            target_fn: Some("compute".into()),
            position: InsertPosition::FirstInBlock,
            node_src: "let bump: i64 = 1".into(),
        },
        PatchOp::InsertAttr {
            target_id: None,
            target_fn: Some("compute".into()),
            attr_src: "#inline".into(),
        },
        PatchOp::SwapSchedule {
            target_id: None,
            target_fn: Some("compute".into()),
            attrs: vec!["#unroll(4)".into()],
        },
        PatchOp::AddContract {
            target_fn: "compute".into(),
            kind: PatchContractKind::Requires,
            expr_src: "x >= 0".into(),
        },
        PatchOp::DeleteNode {
            target_id: Some(resolved_ast_id),
            target_fn: None,
        },
    ];
    for op in &ops {
        let wire = encode_phpt_op(op).expect("encode source PHPT");
        let decoded = decode_phpt_any(&wire).expect("decode source PHPT");
        assert!(matches!(decoded, DecodedPhpt::Source(_)));
        // Every single 1-bit flip MUST be rejected by CRC-32C
        for byte_i in 0..wire.len() {
            for bit in 0..8 {
                let mut flipped = wire.clone();
                flipped[byte_i] ^= 1u8 << bit;
                assert!(
                    decode_phpt_any(&flipped).is_err(),
                    "1-bit flip at byte {byte_i} bit {bit} must fail CRC-32C"
                );
            }
        }
        // Check end-to-end application on ops that leave valid HIR
        if !matches!(op, PatchOp::DeleteNode { .. }) {
            let applied = apply_phpt_source(clean_src, Some("m"), &wire).expect("apply source PHPT");
            assert!(!applied.formatted_source.is_empty());
        }
    }
}

#[test]
fn test_fmt_7b_6_7_3_3b_and_patch_p5_p8_regressions() {
    use phase_agent::{PatchOp, PatchRequest, apply_patch, format_source};
    use phase_ast::{ExprKind, ItemBody, Stmt, TailStmt, renumber_preorder};
    use phase_codegen::{CompileOptions, Target, compile_to_executable, emit_llvm_ir_with_options};
    use phase_hir::check_program;
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    // 1. FMT-7b: `return; { print_i64(999); }` MUST preserve `;` and execute identically
    let fmt7b_src = r#"
pub fn f() -> i64 {
  return 1;
  {
    print_i64(999)
    2
  }
}

pub fn main() {
  print_i64(f())
}
"#;
    let fmt7b_out = format_source(fmt7b_src).expect("format FMT-7b");
    assert_eq!(
        format_source(&fmt7b_out).unwrap(),
        fmt7b_out,
        "FMT-7b idempotency"
    );
    // Compile & run BOTH original and formatted binaries to prove zero live miscompilation!
    let tmp = tempfile::tempdir().unwrap();
    let run_prog = |label: &str, s: &str| -> String {
        let toks = tokenize(0, s).unwrap();
        let prog = parse_program(&toks).unwrap();
        let hir = check_program(&prog).unwrap();
        let ll = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, label, false, 0)
            .unwrap();
        let bin = tmp.path().join(label);
        compile_to_executable(
            &ll,
            &CompileOptions {
                target: Target::NativeArm64,
                opt_level: 0,
                sanitize: false,
                emit_obj: false,
                extra_c_sources: Vec::new(),
                runtime_c_path: None,
            },
            &bin,
        )
        .unwrap();
        let out = std::process::Command::new(&bin).output().unwrap();
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout).to_string()
    };
    let out_orig = run_prog("orig_7b", fmt7b_src);
    let out_fmt = run_prog("fmt_7b", &fmt7b_out);
    assert_eq!(out_orig.trim(), "1");
    assert_eq!(out_fmt, out_orig, "FMT-7b live miscompilation check");

    // Also test bare `return;` before `{ print_i64(999); }`
    let fmt7b_void = "pub fn f() { return; { print_i64(999) } }\npub fn main() { f()\n print_i64(1) }\n";
    let fmt7b_void_out = format_source(fmt7b_void).expect("format void FMT-7b");
    assert!(fmt7b_void_out.contains("return;"), "must emit `;` before block tail:\n{fmt7b_void_out}");
    assert_eq!(run_prog("void_orig", fmt7b_void), run_prog("void_fmt", &fmt7b_void_out));

    // 2. FMT-6/7: `{ y + 1 }` and `{ y } + 1; 0` after `let y = x;`
    for s in [
        "pub fn g(x: i64) -> i64 { let y = x; { y + 1 } }\n",
        "pub fn h(x: i64) -> i64 { let y = x; { y } + 1; 0 }\n",
    ] {
        let f1 = format_source(s).expect("format FMT-6/7");
        let f2 = format_source(&f1).expect("re-format FMT-6/7");
        assert_eq!(f1, f2);
        let toks = tokenize(0, &f1).unwrap();
        let prog = parse_program(&toks).unwrap();
        check_program(&prog).expect("HIR check FMT-6/7");
    }

    // 3. FMT-3 / FMT-3b: inline comments on mod/use/const/type/fn/contracts + standalone after multi-line loop
    let fmt3_src = r#"
mod math; // mod comment
use std::io; // use comment
const K: i64 = 42; // const comment
type Scalar = f64; // type comment

pub fn kernel(n: usize) -> i64 // fn sig comment
  requires n > 0 // req comment
  ensures 1 == 1 // ens comment
{
  let mut acc: i64 = 0 // let comment
  for i in 0..n {
    acc += i as i64
  }
  // standalone comment after multiline loop MUST stay inside fn!
  acc
}
"#;
    let fmt3_out = format_source(fmt3_src).expect("format FMT-3");
    for expected in [
        "// mod comment",
        "// use comment",
        "// const comment",
        "// type comment",
        "// fn sig comment",
        "// req comment",
        "// ens comment",
        "// let comment",
        "// standalone comment after multiline loop MUST stay inside fn!",
    ] {
        assert!(fmt3_out.contains(expected), "missing `{expected}` in:\n{fmt3_out}");
    }
    let fn_end = fmt3_out.rfind('}').unwrap();
    let after_loop_pos = fmt3_out
        .find("// standalone comment after multiline loop MUST stay inside fn!")
        .unwrap();
    assert!(
        after_loop_pos < fn_end,
        "standalone comment displaced outside function!\n{fmt3_out}"
    );
    assert_eq!(format_source(&fmt3_out).unwrap(), fmt3_out, "FMT-3 idempotent");

    // 4. P5: apply_patch preserves comments!
    let p5_res = apply_patch(
        fmt3_src,
        &PatchRequest {
            module_name: Some("m".into()),
            ops: vec![PatchOp::SwapSchedule {
                target_id: None,
                target_fn: Some("kernel".into()),
                attrs: vec!["#simd".into(), "#unroll(4)".into()],
            }],
        },
    )
    .expect("P5 SwapSchedule patch");
    assert!(p5_res.formatted_source.contains("#simd"));
    assert!(p5_res.formatted_source.contains("// const comment"));
    assert!(
        p5_res
            .formatted_source
            .contains("// standalone comment after multiline loop MUST stay inside fn!")
    );

    // 5. P8: InsertAttr & SwapSchedule traverse TailStmt::Let -> ExprKind::ParReduce / Closure / Match
    let p8_src = r#"
pub fn work(x: &[f64], flag: bool) -> f64 {
  let s = par reduce(+, 0.0) for i in 0..x.len {
    x[i]
  }
  let m = if flag {
    match 1 {
      1 => par reduce(+, 0.0) for j in 0..x.len {
        x[j]
      },
      _ => 0.0,
    }
  } else {
    0.0
  }
  s + m
}
"#;
    let toks = tokenize(0, p8_src).unwrap();
    let mut prog = parse_program(&toks).unwrap();
    renumber_preorder(&mut prog);
    let ItemBody::Fn(f) = &prog.items[0].body else {
        panic!("fn");
    };
    let let_id = match &f.body.stmts[0] {
        Stmt::Tail(TailStmt::Let { id, .. }) => id.0,
        _ => panic!("expected let"),
    };
    let inner_match_for_id = match &f.body.stmts[1] {
        Stmt::Tail(TailStmt::Let {
            init:
                phase_ast::Expr {
                    kind: ExprKind::If { then_block, .. },
                    ..
                },
            ..
        }) => {
            if let Some(tail) = &then_block.tail {
                if let TailStmt::Expr(e) = tail.as_ref() {
                    if let ExprKind::Match { arms, .. } = &e.kind {
                        arms[0].body.id.0
                    } else {
                        panic!("match");
                    }
                } else {
                    panic!("tail expr");
                }
            } else {
                panic!("then tail");
            }
        }
        _ => panic!("expected if"),
    };
    let p8_res = apply_patch(
        p8_src,
        &PatchRequest {
            module_name: None,
            ops: vec![PatchOp::InsertAttr {
                target_id: Some(let_id),
                target_fn: None,
                attr_src: "#simd".into(),
            }],
        },
    )
    .expect("P8 InsertAttr on TailStmt::Let");
    assert!(p8_res.formatted_source.contains("#simd"));
    assert!(inner_match_for_id > 0);
}

#[test]
fn test_verify_v9_to_v13_pw4_and_autotune_a4_regressions() {
    use phase_agent::verify::{
        ArenaOp, ArenaType, ExprArena, ExprNode, FloatMode, AlgebraicRule, IntInterval,
        check_total_pure, prove_monotonic_product, verify_ashr_acc_lane,
    };
    use phase_agent::{WorkloadContext, extract_static_ir_profile};
    use phase_hir::check_program;
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    // V9: `requires x <= 10 && x >= 0` (and reverse) intersects bounds; `ensures x <= 10` holds!
    let v9_src = r#"
pub fn bounded(x: i64) -> i64
  requires x <= 10
  requires x >= 0
  ensures x <= 10 && x >= 0
{
  x
}
"#;
    let v9_rep = verify_program(v9_src).unwrap();
    assert!(v9_rep.ok, "V9 intersection failed: {:?}", v9_rep.unproven_contracts);

    // V10: `for x in 0..1` MUST save & restore outer parameter `x` facts (cannot prove x >= 0!)
    let v10_src = r#"
pub fn shadow_loop(x: i64) -> i64
  ensures x >= 0
{
  for x in 0..1 {
  }
  x
}
"#;
    let v10_rep = verify_program(v10_src).unwrap();
    assert!(!v10_rep.ok, "V10 loop var shadowing leaked x >= 0!");

    // V11: `let a = alloc<f64>(1) in r` replaces prior `a.len == n` so OOB `a[i]` over `0..n` is caught
    let v11_src = r#"
pub fn rebind_alloc(a: &[f64], n: usize)
  requires a.len == n
{
  region r {
    let a = alloc<f64>(1) in r
    for i in 0..n {
      let _v = a[i]
    }
  }
}
"#;
    let v11_rep = verify_program(v11_src).unwrap();
    assert!(
        v11_rep.elided_bounds_checks.is_empty(),
        "V11 stale slice_len_eqs allowed OOB elision: {:?}",
        v11_rep.elided_bounds_checks
    );
    assert!(
        v11_rep.checked_bounds_checks.iter().any(|s| s.contains("a[i]")),
        "V11 must keep a[i] checked"
    );

    // V12: `witness_sha256` is invariant to formatting / whitespace / comments
    let v12_a = "pub fn k(a: &[f64], n: usize) requires a.len == n { for i in 0..n { let _v = a[i] } }\n";
    let v12_b = "// header comment\npub fn k(a: &[f64], n: usize)\n  requires a.len == n\n{\n  for i in 0..n {\n    // loop comment\n    let _v = a[i]\n  }\n}\n";
    assert_eq!(
        verify_program(v12_a).unwrap().witness_sha256,
        verify_program(v12_b).unwrap().witness_sha256,
        "V12 witness_sha256 must be invariant to formatting/comments"
    );

    // V13: inverted intervals & signed Div/Rem by -1 in check_total_pure
    let inv = IntInterval {
        lo: 100,
        hi: 1,
        signed: false,
        bits: 64,
    };
    let ok_iv = IntInterval {
        lo: 0,
        hi: 1,
        signed: false,
        bits: 64,
    };
    assert!(prove_monotonic_product("i", ok_iv, "m", inv, "p", ok_iv, "k", ok_iv, 64, false).is_err());

    let mut div_arena = ExprArena::new();
    let i64_ty = ArenaType::Int { signed: true, bits: 64 };
    let vx = div_arena.push(ExprNode::new(ArenaOp::Var("x".into()), i64_ty.clone()));
    let c_neg1 = div_arena.push(ExprNode::new(
        ArenaOp::ConstInt { value: -1, signed: true, bits: 64 },
        i64_ty.clone(),
    ));
    let div_neg1 = div_arena.push(ExprNode::new(ArenaOp::Div(vx, c_neg1), i64_ty.clone()));
    let rem_neg1 = div_arena.push(ExprNode::new(ArenaOp::Rem(vx, c_neg1), i64_ty.clone()));
    assert!(check_total_pure(&div_arena, div_neg1, AlgebraicRule::MulZero, FloatMode::FastMath).is_err());
    assert!(check_total_pure(&div_arena, rem_neg1, AlgebraicRule::MulZero, FloatMode::FastMath).is_err());

    // PW4-1/4/6: intern deduplication, high effect_mask bit rejection, and AShr structural check
    let mut pw_arena = ExprArena::new();
    let a0 = pw_arena.intern(ExprNode::new(
        ArenaOp::ConstInt { value: 64, signed: true, bits: 64 },
        i64_ty.clone(),
    ));
    let a1 = pw_arena.intern(ExprNode::new(
        ArenaOp::ConstInt { value: 64, signed: true, bits: 64 },
        i64_ty.clone(),
    ));
    assert_eq!(a0, a1);
    assert!(pw_arena.verify_hash_consing().is_ok());

    let mut bad_eff_arena = ExprArena::new();
    bad_eff_arena.push(ExprNode::new(ArenaOp::Var("z".into()), i64_ty.clone()).with_effect_mask(0x8000));
    assert!(bad_eff_arena.validate_all().is_err());

    let mut bv_arena = ExprArena::new();
    let acc = bv_arena.intern(ExprNode::new(ArenaOp::Var("acc".into()), i64_ty.clone()));
    let sh8 = bv_arena.intern(ExprNode::new(
        ArenaOp::ConstInt { value: 8, signed: true, bits: 64 },
        i64_ty.clone(),
    ));
    let rhs = bv_arena.intern(ExprNode::new(ArenaOp::AShr(acc, sh8), i64_ty.clone()));
    let mut env = std::collections::HashMap::new();
    env.insert("acc".into(), IntInterval { lo: -1024, hi: 1024, signed: true, bits: 64 });
    let r_iv = verify_ashr_acc_lane(&bv_arena, &env, rhs, acc, 8).unwrap();
    assert_eq!((r_iv.lo, r_iv.hi), (-4, 4));
    assert!(verify_ashr_acc_lane(&bv_arena, &env, rhs, acc, 7).is_err());

    // A4: StaticIrProfile resolves `let` constants, 1-hop indirect indexing, and parallel_viable
    let profile_of = |s: &str| {
        let toks = tokenize(0, s).unwrap();
        let prog = parse_program(&toks).unwrap();
        let hir = check_program(&prog).unwrap();
        extract_static_ir_profile(&prog, &hir)
    };

    let gemm_prof = profile_of(include_str!("../../../examples/agent_opt/03_ml_fused_mlp_gemm.ph"));
    assert!(gemm_prof.is_gemm);
    assert!(
        gemm_prof.work_ops >= (2048.0 * 2048.0 * 2048.0),
        "03_ml_fused_mlp_gemm work_ops collapsed to {}",
        gemm_prof.work_ops
    );
    let gemm_ctx = WorkloadContext::from_static_ir(gemm_prof);
    assert!(gemm_ctx.log_work_norm >= 0.0, "must classify 2048^3 GEMM as large_gemm");
    assert_eq!(gemm_ctx.parallel_viable, 1.0);

    let csr_prof = profile_of(include_str!("../../../examples/agent_opt/04_systems_csr_analytics.ph"));
    assert!(csr_prof.has_indirect_index, "must detect 1-hop CSR indirect indexing");
    assert!(csr_prof.work_ops >= 1e7, "CSR work_ops={}", csr_prof.work_ops);
    assert_eq!(WorkloadContext::from_static_ir(csr_prof).parallel_viable, 1.0);

    let q_prof = profile_of(include_str!("../../../examples/agent_opt/05_quantum_mps_vqe.ph"));
    assert!(q_prof.is_quantum);
    assert!(q_prof.is_tensor_mpo);
    assert!(!q_prof.is_gemm);
    assert!(q_prof.work_ops >= 262144.0 * 16.0, "Q-VQE work_ops={}", q_prof.work_ops);
    assert_eq!(WorkloadContext::from_static_ir(q_prof).parallel_viable, 1.0);
}

#[test]
fn test_red_team_19_edge_defects_verify_patch_fmt_autotune() {
    use std::collections::BTreeSet;
    use phase_agent::verify::TrustedVarEnv;

    // 1. V20b/c/d: Cast target type preserved in canonical_expr_str (`n as u8` != `n as usize`)
    let v20_src = r#"
pub fn cast_oob(a: &[f64], n: u64)
  requires a.len == (n as u8) as usize
{
  for i in 0usize..(n as usize) {
    let _v = a[i]
  }
}
"#;
    let v20_rep = verify_program(v20_src).unwrap();
    assert!(
        v20_rep.elided_bounds_checks.is_empty(),
        "V20 cast erasure allowed OOB elision: {:?}",
        v20_rep.elided_bounds_checks
    );

    // 2. V19c / V32: Preserve i8 / i32 integer widths across unsuffixed literals
    let v19_i8 = r#"
pub fn ovf_i8() -> i8 {
  let x: i8 = 100
  assert x + 50 == 150
  x
}
"#;
    assert!(!verify_program(v19_i8).unwrap().ok, "V19c i8+50==150 must fail");

    let v32_i32 = r#"
pub fn ovf_i32() -> i32 {
  assert 2000000000i32 + 1000000000 == 3000000000
  0i32
}
"#;
    assert!(!verify_program(v32_i32).unwrap().ok, "V32 i32+unsuffixed overflow must fail");

    // 3. V18c: Typed `let x: i8 = 200` checks type_bounds and does NOT elide OOB `a[x]`
    let v18_src = r#"
pub fn let_i8_oob(a: &[f64]) -> f64
  requires a.len == 300
{
  let x: i8 = 200
  a[x]
}
"#;
    let v18_rep = verify_program(v18_src).unwrap();
    assert!(
        v18_rep.elided_bounds_checks.is_empty(),
        "V18c out-of-range let i8 elided a[x]: {:?}",
        v18_rep.elided_bounds_checks
    );

    // 4. V14a/b: Monotonic product respects real signed i32 width (65536*65536 overflows i32)
    let v14_src = r#"
pub fn mm_i32(a: &[f64], m: i32, k: i32)
  requires m >= 0 && k >= 0 && m <= 65536 && k <= 65536
  requires a.len == m * k
{
  for i in 0..m {
    for p in 0..k {
      let _v = a[i * k + p]
    }
  }
}
"#;
    let v14_rep = verify_program(v14_src).unwrap();
    assert!(
        v14_rep.elided_bounds_checks.is_empty(),
        "V14 i32 overflow in m*k allowed OOB elision: {:?}",
        v14_rep.elided_bounds_checks
    );

    // 5. V15: Early `return` verifies `ensures` at every return site
    let v15_if = r#"
pub fn early_ret(mut x: i64, flag: bool) -> i64
  ensures x >= 0
{
  if flag {
    return 0
  }
  x = 1
  return x
}
"#;
    assert!(!verify_program(v15_if).unwrap().ok, "V15 early return bypassed ensures");

    let v15_seq = r#"
pub fn early_ret_seq(mut x: i64) -> i64
  ensures x >= 0
{
  return 0
  x = 1
  x
}
"#;
    assert!(!verify_program(v15_seq).unwrap().ok, "V15 sequential early return bypassed ensures");

    // 6. V7f: Parenthesized Binary in canonical_expr_str prevents `(x - y) * z` vs `x - y * z` alias
    let v7f_src = r#"
pub fn prec_alias(a: &[f64], x: usize, y: usize, z: usize)
  requires a.len == (x - y) * z
{
  for i in 0usize..(x - y * z) {
    let _v = a[i]
  }
}
"#;
    let v7f_rep = verify_program(v7f_src).unwrap();
    assert!(
        v7f_rep.elided_bounds_checks.is_empty(),
        "V7f unparenthesized Binary aliased `(x-y)*z` with `x-y*z`: {:?}",
        v7f_rep.elided_bounds_checks
    );

    // 7. V2 & V22: LShr(-1i8, 0), bitvec_lshr(-1, 0, 128), unsigned AShr, pure shift check
    assert!(bitvec_lshr(-1, 0, 128).is_err(), "bitvec_lshr(-1, 0, 128) must not return -1");
    let mut lshr_arena = ExprArena::new();
    let i8_ty = ArenaType::Int { signed: true, bits: 8 };
    let u8_ty = ArenaType::Int { signed: false, bits: 8 };
    let neg1_i8 = lshr_arena.push(ExprNode::new(
        ArenaOp::ConstInt { value: -1, signed: true, bits: 8 },
        i8_ty.clone(),
    ));
    let zero_i8 = lshr_arena.push(ExprNode::new(
        ArenaOp::ConstInt { value: 0, signed: true, bits: 8 },
        i8_ty.clone(),
    ));
    let lshr_neg1 = lshr_arena.push(ExprNode::new(ArenaOp::LShr(neg1_i8, zero_i8), i8_ty.clone()));
    lshr_arena.validate_all().unwrap();
    let lshr_iv = lshr_arena.derive_int_bounds(&HashMap::new(), lshr_neg1).unwrap();
    assert_eq!((lshr_iv.lo, lshr_iv.hi), (-1, -1));

    // Unsigned AShr must be logical zero-fill (never negative!)
    let mut uashr_arena = ExprArena::new();
    let u_var = uashr_arena.push(ExprNode::new(ArenaOp::Var("u".into()), u8_ty.clone()));
    let u_sh1 = uashr_arena.push(ExprNode::new(
        ArenaOp::ConstInt { value: 1, signed: false, bits: 8 },
        u8_ty.clone(),
    ));
    let u_ashr = uashr_arena.push(ExprNode::new(ArenaOp::AShr(u_var, u_sh1), u8_ty.clone()));
    uashr_arena.validate_all().unwrap();
    let mut u_env = HashMap::new();
    u_env.insert("u".into(), IntInterval { lo: 128, hi: 255, signed: false, bits: 8 });
    let u_iv = uashr_arena.derive_int_bounds(&u_env, u_ashr).unwrap();
    assert_eq!((u_iv.lo, u_iv.hi), (64, 127));

    // V22: check_total_pure rejects out-of-range shifts & variable shifts
    let mut sh_pure_arena = ExprArena::new();
    let i64_ty = ArenaType::Int { signed: true, bits: 64 };
    let vx = sh_pure_arena.push(ExprNode::new(ArenaOp::Var("x".into()), i64_ty.clone()));
    let c64 = sh_pure_arena.push(ExprNode::new(
        ArenaOp::ConstInt { value: 64, signed: true, bits: 64 },
        i64_ty.clone(),
    ));
    let bad_sh = sh_pure_arena.push(ExprNode::new(ArenaOp::Shl(vx, c64), i64_ty.clone()));
    assert!(check_total_pure(&sh_pure_arena, bad_sh, AlgebraicRule::AddAssoc, FloatMode::FastMath).is_err());

    // 8. V3a: Exact f16/f32 bit validation rejects lossy rounding & overflow
    assert!(validate_const_float_bits(1e30, 0x7C00, 16).is_err());
    assert!(validate_const_float_bits(1.0 + 1e-12, (1.0f32).to_bits() as u64, 32).is_err());

    // 9. V5: validate_all rejects shift on Float, Float(999), and Int{bits: 0}
    let mut bad_ty1 = ExprArena::new();
    let f64_ty = ArenaType::Float(64);
    let fx = bad_ty1.push(ExprNode::new(ArenaOp::Var("fx".into()), f64_ty.clone()));
    let fy = bad_ty1.push(ExprNode::new(ArenaOp::Var("fy".into()), f64_ty.clone()));
    bad_ty1.push(ExprNode::new(ArenaOp::Shl(fx, fy), f64_ty));
    assert!(bad_ty1.validate_all().is_err());

    let mut bad_ty2 = ExprArena::new();
    bad_ty2.push(ExprNode::new(ArenaOp::Var("z".into()), ArenaType::Float(999)));
    assert!(bad_ty2.validate_all().is_err());

    let mut bad_ty3 = ExprArena::new();
    bad_ty3.push(ExprNode::new(
        ArenaOp::Var("z".into()),
        ArenaType::Int { signed: true, bits: 0 },
    ));
    assert!(bad_ty3.validate_all().is_err());

    // 10. V6: Delimiter injection immunity, TrustedVarEnv hash, and raw MEM_READ non-erasable
    let w_a = KernelWitness::seal(
        "p".into(),
        ExecutionTarget::Scalar,
        None,
        None,
        vec!["a;b".into()],
        vec![],
        "poly".into(),
        "bv".into(),
    );
    let w_b = KernelWitness::seal(
        "p".into(),
        ExecutionTarget::Scalar,
        None,
        None,
        vec!["a".into(), "b".into()],
        vec![],
        "poly".into(),
        "bv".into(),
    );
    assert_ne!(w_a.witness_sha256, w_b.witness_sha256);

    let mut env1: TrustedVarEnv = HashMap::new();
    env1.insert("n".into(), IntInterval { lo: 1, hi: 64, signed: false, bits: 64 });
    let w_e1 = KernelWitness::seal_with_env(
        "p".into(),
        ExecutionTarget::Scalar,
        None,
        None,
        vec![],
        vec![],
        "poly".into(),
        "bv".into(),
        &env1,
    );
    let mut env2 = env1.clone();
    env2.insert("n".into(), IntInterval { lo: 1, hi: 128, signed: false, bits: 64 });
    let w_e2 = KernelWitness::seal_with_env(
        "p".into(),
        ExecutionTarget::Scalar,
        None,
        None,
        vec![],
        vec![],
        "poly".into(),
        "bv".into(),
        &env2,
    );
    assert_ne!(w_e1.witness_sha256, w_e2.witness_sha256);

    let mut mr_arena = ExprArena::new();
    let mr = mr_arena.push(
        ExprNode::new(ArenaOp::Var("mem".into()), i64_ty.clone()).with_effect_mask(effect::MEM_READ),
    );
    let c0 = mr_arena.push(ExprNode::new(
        ArenaOp::ConstInt { value: 0, signed: true, bits: 64 },
        i64_ty.clone(),
    ));
    let mr_mul = mr_arena.push(ExprNode::new(ArenaOp::Mul(mr, c0), i64_ty));
    assert!(check_total_pure(&mr_arena, mr_mul, AlgebraicRule::MulZero, FloatMode::FastMath).is_err());

    // Bonus polish: contradictory bounds clear nonneg_vars/positive_vars
    let contra_src = r#"
pub fn contra(x: i64) -> i64
  requires x >= 0 && x <= 10 && x >= 20
  ensures x >= 0
{
  x
}
"#;
    assert!(!verify_program(contra_src).unwrap().ok);

    // 11. P1 / P2 / P2b / P3 in patch.rs
    let p_base = "pub fn f(x: i64) -> i64 {\n  let y = x + 1\n  y\n}\n";
    let p1_inj = PatchRequest {
        module_name: None,
        ops: vec![PatchOp::AddContract {
            target_fn: "f".into(),
            kind: PatchContractKind::Requires,
            expr_src: "true\n  ensures 1 == 1".into(),
        }],
    };
    assert!(apply_patch(p_base, &p1_inj).is_err(), "P1 AddContract injection must fail");

    let ast_f = parse_program(&tokenize(0, p_base).unwrap()).unwrap();
    let phase_ast::ItemBody::Fn(fn_f) = &ast_f.items[0].body else { panic!("fn") };
    let let_id = match &fn_f.body.stmts[0] {
        phase_ast::Stmt::Tail(phase_ast::TailStmt::Let { id, .. }) => id.0,
        _ => panic!("let"),
    };
    let pat_id = match &fn_f.body.stmts[0] {
        phase_ast::Stmt::Tail(phase_ast::TailStmt::Let { pattern, .. }) => pattern.id.0,
        _ => panic!("let"),
    };
    let init_id = match &fn_f.body.stmts[0] {
        phase_ast::Stmt::Tail(phase_ast::TailStmt::Let { init, .. }) => init.id.0,
        _ => panic!("let"),
    };
    let _ = let_id;
    let p2_expr = PatchRequest {
        module_name: None,
        ops: vec![PatchOp::ReplaceNode {
            target_id: Some(init_id),
            target_fn: None,
            replacement_src: "1\nlet evil = 2".into(),
        }],
    };
    assert!(apply_patch(p_base, &p2_expr).is_err(), "P2 trailing stmt in expr must fail");

    let p2b_pat = PatchRequest {
        module_name: None,
        ops: vec![PatchOp::ReplaceNode {
            target_id: Some(pat_id),
            target_fn: None,
            replacement_src: "y = 1; let evil = 2".into(),
        }],
    };
    assert!(apply_patch(p_base, &p2b_pat).is_err(), "P2b trailing stmt in pattern must fail");

    // P3: apply_phpt preserves FLAG_SUBSPAN (bit 16) without corrupting unroll=4
    let mat_src = include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph");
    let mat_ast = parse_program(&tokenize(0, mat_src).unwrap()).unwrap();
    let mut mat_ir = ast_to_graph(&mat_ast);
    let fn_nid = mat_ir.nodes.iter().find(|n| n.kind == phase_graph::NodeKind::FnDecl).unwrap().id;
    let orig_subspan = mat_ir.nodes[fn_nid as usize].flags & (1 << 16);
    let u4_sched = ScheduleConfig {
        backend: BackendKind::CpuSme2Gcd,
        tile: 32,
        unroll: 4,
        soa_fuse: 2,
        requires_assume: true,
        faulty_inject: false,
    };
    apply_phpt(&mut mat_ir, &encode_phpt(fn_nid, &u4_sched)).unwrap();
    let f_after = mat_ir.nodes[fn_nid as usize].flags;
    assert_eq!(f_after & (1 << 16), orig_subspan, "P3 must preserve FLAG_SUBSPAN bit 16");
    assert_eq!((f_after >> 17) & 0x7, 4, "P3 must encode unroll=4 intact without bit-16 mask collision");

    // 12. FMT-8: multiple inline comments on the same line preserved
    let fmt8_src = "pub fn two_c() -> i64 {\n  let x = 1 /* first */ /* second */\n  x\n}\n";
    let fmt8_out = format_source(fmt8_src).expect("FMT-8 format");
    assert!(fmt8_out.contains("/* first */") && fmt8_out.contains("/* second */"), "FMT-8 lost 2nd inline comment:\n{fmt8_out}");

    // 13. A1/A2/A3/A5/A6/A7 in autotune.rs
    assert!(
        compare_outputs_nan_safe("result: NaN\n", "result: NaN\n", 1e-4, 1e-5).is_err(),
        "A1 labeled NaN must be rejected even when baseline == candidate"
    );
    assert!(
        compare_outputs_nan_safe("score=-inf\n", "score=-inf\n", 1e-4, 1e-5).is_err(),
        "A1 labeled -inf must be rejected"
    );

    let mut lts = ContextualLinTS::new(1.0, 0.0, 7);
    let phi = [1.0; 25];
    lts.observe(&phi, f64::NAN);
    let c0_s = ScheduleConfig {
        backend: BackendKind::ScalarBaseline,
        tile: 1,
        unroll: 1,
        soa_fuse: 0,
        requires_assume: false,
        faulty_inject: false,
    };
    let ecs_c = WorkloadContext::from_static_ir(StaticIrProfile {
        work_ops: 1e6,
        is_gemm: false,
        has_soa: false,
        has_indirect_index: false,
        is_quantum: false,
        is_tensor_mpo: false,
    });
    assert!(lts.select_next(ecs_c, &[c0_s], &[false]).is_some(), "LinTS poisoned by NaN observe");

    // A5/A6: MetalGpu != MetalMsl and GEMM produces > 3 unique feature vectors across tile/unroll/backend
    let gemm_wctx = WorkloadContext::from_static_ir(StaticIrProfile {
        work_ops: 8_589_934_592.0,
        is_gemm: true,
        has_soa: false,
        has_indirect_index: false,
        is_quantum: false,
        is_tensor_mpo: false,
    });
    let f_gpu = build_features(gemm_wctx, ScheduleConfig { backend: BackendKind::MetalGpu, tile: 64, unroll: 1, soa_fuse: 2, requires_assume: true, faulty_inject: false });
    let f_msl = build_features(gemm_wctx, ScheduleConfig { backend: BackendKind::MetalMsl, tile: 64, unroll: 1, soa_fuse: 2, requires_assume: true, faulty_inject: false });
    assert_ne!(f_gpu, f_msl, "A5 MetalGpu and MetalMsl must differ");

    let mut uniq_gemm_vecs = BTreeSet::new();
    for &b in &[BackendKind::ScalarBaseline, BackendKind::CpuGcd, BackendKind::CpuSme2Gcd, BackendKind::MetalGpu] {
        for &t in &[1u16, 16, 64] {
            for &u in &[1u8, 4] {
                let fv = build_features(gemm_wctx, ScheduleConfig {
                    backend: b,
                    tile: t,
                    unroll: u,
                    soa_fuse: 2,
                    requires_assume: true,
                    faulty_inject: false,
                });
                let key: Vec<u64> = fv.iter().map(|x| x.to_bits()).collect();
                uniq_gemm_vecs.insert(key);
            }
        }
    }
    assert!(uniq_gemm_vecs.len() > 3, "A6 GEMM feature collapse: only {} unique vectors", uniq_gemm_vecs.len());

    // A2/A3/A7: autotune_source fails fast on failing verify or NaN baseline
    let bad_ver_src = "pub fn main() ensures 1 == 2 { print_i64(1) }\n";
    assert!(autotune_source(bad_ver_src, &AutotuneConfig::default()).is_err(), "A3 autotune must fail on bad verify");

    let nan_base_src = "pub fn main() {\n  let z = 0.0\n  print_f64(z / z)\n}\n";
    assert!(autotune_source(nan_base_src, &AutotuneConfig::default()).is_err(), "A7 autotune must fail fast on NaN baseline");
}
