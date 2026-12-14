use phase_egraph::{
    EGraph, ENode, EffectMask, HardwareCostModel, KernelHints, PhaseOp, SaturationConfig,
    ValueType, default_sound_rewrites, extract_collective_amortized, optimize_hir, saturate,
};
use phase_hir::effect;

#[test]
fn regression_egraph_must_not_drop_nested_barrier_via_unary_neg_fast_math_or_int_zero() {
    let model = HardwareCostModel::m5_pro();
    let rules = default_sound_rewrites();

    // 1. Float: (-barrier) * 0.0 under fast_math must NOT drop the MEM_WRITE barrier!
    {
        let mut eg = EGraph::new();
        let x = eg.add(ENode::new(PhaseOp::Var("x".into()), vec![], ValueType::Float(64)));
        let barrier = eg.add(
            ENode::new(
                PhaseOp::Barrier {
                    effect_mask: effect::MEM_WRITE,
                    label: "store_flag".into(),
                },
                vec![x],
                ValueType::Float(64),
            )
            .with_effect(EffectMask::MEM_WRITE_MASK),
        );
        let neg = eg.add(
            ENode::new(PhaseOp::Neg, vec![barrier], ValueType::Float(64)).with_fast_math(true),
        );
        let zero = eg.add(
            ENode::new(
                PhaseOp::ConstFloat {
                    bits: 0.0f64.to_bits(),
                    width: 64,
                },
                vec![],
                ValueType::Float(64),
            )
            .with_fast_math(true),
        );
        let prod = eg.add(
            ENode::new(PhaseOp::Mul, vec![neg, zero], ValueType::Float(64)).with_fast_math(true),
        );

        saturate(&mut eg, &rules, SaturationConfig::default());
        let dag = extract_collective_amortized(&eg, prod, &model, KernelHints::default()).unwrap();
        let has_barrier = dag.nodes.iter().any(|n| n.effect_mask.is_barrier());
        assert!(
            has_barrier,
            "FastMathFloatIdentity dropped MEM_WRITE barrier wrapped in Neg! extracted={:?}",
            dag.nodes.iter().map(|n| &n.op).collect::<Vec<_>>()
        );
    }

    // 2. Integer: (-quantum_barrier) * 0 must NOT drop the QUANTUM_UNITARY barrier!
    {
        let mut eg = EGraph::new();
        let ity = ValueType::Int {
            signed: true,
            bits: 64,
        };
        let x = eg.add(ENode::new(PhaseOp::Var("x".into()), vec![], ity));
        let qbarrier = eg.add(
            ENode::new(
                PhaseOp::Barrier {
                    effect_mask: effect::QUANTUM_UNITARY,
                    label: "measure_or_gate".into(),
                },
                vec![x],
                ity,
            )
            .with_effect(EffectMask::QUANTUM_UNITARY_MASK),
        );
        let neg = eg.add(ENode::new(PhaseOp::Neg, vec![qbarrier], ity));
        let zero = eg.add(ENode::new(
            PhaseOp::ConstInt {
                value: 0,
                signed: true,
                bits: 64,
            },
            vec![],
            ity,
        ));
        let prod = eg.add(ENode::new(PhaseOp::Mul, vec![neg, zero], ity));

        saturate(&mut eg, &rules, SaturationConfig::default());
        let dag = extract_collective_amortized(&eg, prod, &model, KernelHints::default()).unwrap();
        let has_barrier = dag.nodes.iter().any(|n| n.effect_mask.is_barrier());
        assert!(
            has_barrier,
            "IntAlgebraicIdentity dropped QUANTUM_UNITARY barrier wrapped in Neg! extracted={:?}",
            dag.nodes.iter().map(|n| &n.op).collect::<Vec<_>>()
        );
    }
}

#[test]
fn regression_egraph_optimize_hir_must_not_rewrite_wrapped_barrier() {
    let model = HardwareCostModel::m5_pro();
    let src = r#"
extern "C" {
  fn side_effect() -> i64;
}
pub fn drop_via_neg() -> i64 {
  let x = -side_effect()
  x * 0
}
"#;
    let tokens = phase_lexer::tokenize(0, src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(
        !report.functions[0]
            .rewrites
            .iter()
            .any(|r| r.detail.contains("x * 0 -> 0")),
        "optimize_hir rewrote `(-side_effect()) * 0 -> 0` across barrier! rewrites={:?}",
        report.functions[0].rewrites
    );
}

#[test]
fn regression_v2_egraph_must_not_fold_loop_mutated_vars() {
    let model = HardwareCostModel::m5_pro();
    let src = r#"
pub fn loop_sum(buf: &[u8]) -> usize {
  let mut acc: usize = 0
  let mut b: usize = 0
  while b < 11 {
    let ct: usize = b * 2 + 1
    acc = acc + (buf[ct] as usize)
    b += 1
  }
  acc
}
"#;
    let tokens = phase_lexer::tokenize(0, src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(
        !report
            .plan
            .node_rewrites
            .values()
            .any(|opt| matches!(opt, phase_egraph::EGraphNodeOpt::ConstInt { value: 1, .. })),
        "optimize_hir folded loop-mutated `ct = b * 2 + 1` to constant 1! node_rewrites={:?}",
        report.plan.node_rewrites
    );
}

#[test]
fn regression_v2_egraph_block_region_tuple_shadow_and_index_mutation_soundness() {
    let model = HardwareCostModel::m5_pro();
    let src = r#"
pub fn shadow_zero_transitive(z: i64) -> i64 {
    let x: i64 = 10
    let _u: i64 = {
        let x: i64 = 0
        x + z
    }
    let y: i64 = x * 2
    y + 1
}

pub fn tuple_zero_transitive() -> i64 {
    let a: i64 = 0
    let (a, _b): (i64, i64) = (55, 2)
    let y: i64 = a * 2
    y + 1
}

pub fn region_zero_transitive(z: i64) -> i64 {
    let x: i64 = 10
    region r {
        let x: i64 = 0
        let _y = x + z
    }
    let y: i64 = x * 2
    y + 1
}
"#;
    let tokens = phase_lexer::tokenize(0, src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(
        !report
            .plan
            .node_rewrites
            .values()
            .any(|opt| matches!(opt, phase_egraph::EGraphNodeOpt::ConstInt { value: 1, .. })),
        "optimize_hir leaked block/region/tuple shadow into outer `y + 1`! node_rewrites={:?}",
        report.plan.node_rewrites
    );
}
