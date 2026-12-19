use phase_ast::NodeId;
use phase_egraph::{
    EClassId, EGraph, EGraphNodeOpt, ENode, EffectMask, ExecutionTarget, ExtractError,
    FusedKernelKind, HardwareCostModel, KernelHints, PhaseOp, SaturationConfig, ValueType,
    default_sound_rewrites, extract_collective_amortized, optimize_hir, saturate,
};
use phase_hir::effect;

#[test]
fn test_bias_relu_and_barrier_blocking_fusion() {
    let model = HardwareCostModel::m5_pro();
    let rules = default_sound_rewrites();
    let tensor_ty = ValueType::Tensor {
        elem_bits: 32,
        is_float: true,
        rank: 2,
    };

    // 1. BiasRelu(MatMul(a, b), bias) fuses cleanly under fast_math, and refuses without fast_math
    {
        let mut eg = EGraph::new();
        let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], tensor_ty));
        let b = eg.add(ENode::new(PhaseOp::Var("b".into()), vec![], tensor_ty));
        let bias = eg.add(ENode::new(PhaseOp::Var("bias".into()), vec![], tensor_ty));
        let mm = eg.add(
            ENode::new(PhaseOp::MatMul, vec![a, b], tensor_ty)
                .with_fast_math(true)
                .with_shape_hint(Some((256, 256, 256))),
        );
        let br = eg.add(ENode::new(PhaseOp::BiasRelu, vec![mm, bias], tensor_ty).with_fast_math(true));

        saturate(&mut eg, &rules, SaturationConfig::default());
        let dag = extract_collective_amortized(&eg, br, &model, KernelHints::default()).unwrap();
        assert_eq!(dag.nodes[dag.root_index].op, PhaseOp::FusedMatMulBiasRelu);
        assert_eq!(
            dag.nodes[dag.root_index].target,
            ExecutionTarget::Sme2Fmopa32x32
        );
    }
    {
        let mut eg = EGraph::new();
        let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], tensor_ty));
        let b = eg.add(ENode::new(PhaseOp::Var("b".into()), vec![], tensor_ty));
        let bias = eg.add(ENode::new(PhaseOp::Var("bias".into()), vec![], tensor_ty));
        let mm = eg.add(
            ENode::new(PhaseOp::MatMul, vec![a, b], tensor_ty).with_shape_hint(Some((256, 256, 256))),
        );
        let br = eg.add(ENode::new(PhaseOp::BiasRelu, vec![mm, bias], tensor_ty));

        saturate(&mut eg, &rules, SaturationConfig::default());
        let dag = extract_collective_amortized(&eg, br, &model, KernelHints::default()).unwrap();
        assert_eq!(dag.nodes[dag.root_index].op, PhaseOp::BiasRelu);
    }

    // 2. MatMul separated by MEM_WRITE barrier must NOT fuse across the barrier
    {
        let mut eg = EGraph::new();
        let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], tensor_ty));
        let b = eg.add(ENode::new(PhaseOp::Var("b".into()), vec![], tensor_ty));
        let bias = eg.add(ENode::new(PhaseOp::Var("bias".into()), vec![], tensor_ty));
        let mm = eg.add(ENode::new(PhaseOp::MatMul, vec![a, b], tensor_ty));
        let barrier = eg.add(
            ENode::new(
                PhaseOp::Barrier {
                    effect_mask: effect::MEM_WRITE,
                    label: "flush".into(),
                },
                vec![mm],
                tensor_ty,
            )
            .with_effect(EffectMask::MEM_WRITE_MASK),
        );
        let add_bias = eg.add(ENode::new(PhaseOp::Add, vec![barrier, bias], tensor_ty));
        let relu = eg.add(ENode::new(PhaseOp::Relu, vec![add_bias], tensor_ty));

        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(
            !stats
                .records
                .iter()
                .any(|r| r.rule_name == "matmul_bias_relu_fusion"),
            "must not fuse MatMul+Bias+Relu across MEM_WRITE barrier"
        );
        let dag = extract_collective_amortized(&eg, relu, &model, KernelHints::default()).unwrap();
        assert_eq!(dag.nodes[dag.root_index].op, PhaseOp::Relu);
    }
}

#[test]
fn test_pure_cycle_only_returns_error_without_hanging() {
    let model = HardwareCostModel::m5_pro();
    let purely_cyclic = EGraph::from_raw_classes(vec![
        vec![ENode::synthetic(1, vec![EClassId(1)])],
        vec![ENode::synthetic(1, vec![EClassId(0)])],
    ]);
    let res = extract_collective_amortized(&purely_cyclic, EClassId(0), &model, KernelHints::default());
    assert_eq!(res.unwrap_err(), ExtractError::NoAcyclicExtraction(EClassId(0)));
}

#[test]
fn test_m5_pro_schedule_target_selection() {
    let model = HardwareCostModel::m5_pro();

    let par_for_gcd = PhaseOp::ParFor {
        tile: Some((64, 64)),
        gpu_hint: false,
        simd_hint: true,
    };
    assert_eq!(
        model.select_target(
            &par_for_gcd,
            &KernelHints {
                parallel_trip_count: Some(1_000_000),
                simd_attr: true,
                ..Default::default()
            }
        ),
        ExecutionTarget::GcdParallel
    );

    assert_eq!(
        model.select_target(
            &par_for_gcd,
            &KernelHints {
                parallel_trip_count: Some(128),
                simd_attr: true,
                ..Default::default()
            }
        ),
        ExecutionTarget::NeonSimd
    );

    let par_for_gpu = PhaseOp::ParFor {
        tile: Some((64, 64)),
        gpu_hint: true,
        simd_hint: false,
    };
    assert_eq!(
        model.select_target(
            &par_for_gpu,
            &KernelHints {
                gpu_attr: true,
                parallel_trip_count: Some(65_536),
                ..Default::default()
            }
        ),
        ExecutionTarget::Metal4Gpu
    );
}

#[test]
fn test_optimize_hir_pagerank_example_and_int_identities() {
    let model = HardwareCostModel::m5_pro();
    let pagerank_src = include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph");
    let tokens = phase_lexer::tokenize(0, pagerank_src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(report.all_acyclic);
    assert_eq!(report.functions.len(), 1);
    assert_eq!(report.functions[0].name, "pagerank_step");
    assert!(!report.plan.par_reduce_plans.is_empty());

    // Also test integer strength reduction + identities in real HIR
    let int_src = r#"
pub fn fast_index(i: usize, x: i64) -> usize {
  let a = i * 16
  let b = a / 4
  let c = (x - x) + 0
  let _unused = c
  b + 0
}
"#;
    let tokens = phase_lexer::tokenize(1, int_src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(report.all_acyclic);
    assert!(report.rewrites_applied >= 4);
    let _ = (NodeId(0), FusedKernelKind::Fma);
}

#[test]
fn test_region_alloc_and_tensor_ad_rejected_by_reorderable_pure() {
    let model = HardwareCostModel::m5_pro();
    let rules = default_sound_rewrites();
    let ity = ValueType::Int {
        signed: true,
        bits: 64,
    };

    for mask in [EffectMask::REGION_ALLOC_MASK, EffectMask::TENSOR_AD_MASK] {
        let mut eg = EGraph::new();
        let alloc_expr = eg.add(
            ENode::new(PhaseOp::Opaque("region_or_ad".into()), vec![], ity).with_effect(mask),
        );
        let neg = eg.add(ENode::new(PhaseOp::Neg, vec![alloc_expr], ity));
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
        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(
            stats.records.is_empty(),
            "must not drop REGION_ALLOC or TENSOR_AD expression via x * 0 -> 0"
        );
        let dag = extract_collective_amortized(&eg, prod, &model, KernelHints::default()).unwrap();
        assert!(matches!(dag.nodes[dag.root_index].op, PhaseOp::Mul));
    }
}

#[test]
fn test_closure_isolation_real_shapes_trip_counts_and_node_rewrites() {
    let model = HardwareCostModel::m5_pro();
    let src = r#"
extern "C" {
  fn side_effect() -> i64;
}

fn relu(x: tensor<f32>[128, 64]) -> tensor<f32>[128, 64] {
  x
}

#fast_math
pub fn closure_isolated_and_shapes(
  a: &tensor<f32>[128, 256],
  b: &tensor<f32>[256, 64],
  bias: &tensor<f32>[128, 64],
  small_a: &tensor<f32>[8, 8],
  small_b: &tensor<f32>[8, 8],
  x: usize,
  out_small: &mut [usize],
  out_big: &mut [usize],
) -> (f32, f32, usize)
  requires out_small.len >= 128 && out_big.len >= 65536
{
  let _cb = || side_effect()
  let small_n = 128
  #simd
  par for i in 0..small_n {
    out_small[i] = i
  }
  let big_n = 65536
  par for j in 0..big_n {
    out_big[j] = j
  }
  let fast = (x * 8) / 4 + 0
  region r {
    let small_mm = small_a @ small_b
    let m = a @ b
    let z = m + bias
    let y = relu(z)
    (y.as_flat()[0], small_mm.as_flat()[0], fast)
  }
}
"#;
    let tokens = phase_lexer::tokenize(0, src).unwrap();
    let mut prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    // Remove stub `fn relu` item so `relu(z)` models a true compiler intrinsic.
    prog.items
        .retain(|item| !matches!(&item.body, phase_ast::ItemBody::Fn(f) if f.sig.name == "relu"));
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(report.all_acyclic);

    let fplan = report
        .functions
        .iter()
        .find(|f| f.name == "closure_isolated_and_shapes")
        .unwrap();

    // Small par_for (0..128) selects NeonSimd, big par_for (0..65536) selects GcdParallel
    let par_fors: Vec<_> = fplan
        .schedule_decisions
        .iter()
        .filter(|d| d.op_kind == "par_for")
        .collect();
    assert_eq!(par_fors.len(), 2);
    assert_eq!(par_fors[0].target, ExecutionTarget::NeonSimd);
    assert_eq!(par_fors[1].target, ExecutionTarget::GcdParallel);

    // Small 8x8 MatMul gets shape_hint (8, 8, 8) and picks NeonSimd (not SME2!)
    let small_mm = fplan
        .schedule_decisions
        .iter()
        .find(|d| d.op_kind == "matmul")
        .unwrap();
    assert_eq!(small_mm.target, ExecutionTarget::NeonSimd);

    // 128x256 @ 256x64 + bias + relu fuses with exact shape_hint (128, 64, 256) and picks Sme2Fmopa32x32
    let fused = fplan
        .fused_kernels
        .iter()
        .find(|k| k.kind == FusedKernelKind::MatMulBiasRelu)
        .unwrap();
    assert_eq!(fused.shape_hint, Some((128, 64, 256)));
    assert_eq!(fused.target, ExecutionTarget::Sme2Fmopa32x32);

    // node_rewrites map contains ShiftLeft, ShiftRightU, Identity, and FusedMatMulBiasRelu!
    let has_shl = report
        .plan
        .node_rewrites
        .values()
        .any(|opt| matches!(opt, EGraphNodeOpt::ShiftLeft { shift: 3, .. }));
    let has_shr = report
        .plan
        .node_rewrites
        .values()
        .any(|opt| matches!(opt, EGraphNodeOpt::ShiftRightU { shift: 2, .. }));
    let has_fused = report
        .plan
        .node_rewrites
        .values()
        .any(|opt| matches!(opt, EGraphNodeOpt::FusedMatMulBiasRelu { shape_hint: Some((128, 64, 256)), target: ExecutionTarget::Sme2Fmopa32x32, .. }));
    assert!(has_shl, "expected ShiftLeft in node_rewrites: {:?}", report.plan.node_rewrites);
    assert!(has_shr, "expected ShiftRightU in node_rewrites: {:?}", report.plan.node_rewrites);
    assert!(has_fused, "expected FusedMatMulBiasRelu in node_rewrites: {:?}", report.plan.node_rewrites);
}

#[test]
fn test_may_trap_forbids_erasing_div_rem_and_oob_index() {
    let model = HardwareCostModel::m5_pro();
    let rules = default_sound_rewrites();

    // 1. Direct EGraph: (1 / d) * 0 must NOT collapse to 0 (div-by-zero trap!)
    {
        let mut eg = EGraph::new();
        let ity = ValueType::Int {
            signed: true,
            bits: 64,
        };
        let one = eg.add(ENode::new(
            PhaseOp::ConstInt {
                value: 1,
                signed: true,
                bits: 64,
            },
            vec![],
            ity,
        ));
        let d = eg.add(ENode::new(PhaseOp::Var("d".into()), vec![], ity));
        let div = eg.add(ENode::new(PhaseOp::Div, vec![one, d], ity));
        let zero = eg.add(ENode::new(
            PhaseOp::ConstInt {
                value: 0,
                signed: true,
                bits: 64,
            },
            vec![],
            ity,
        ));
        let mul = eg.add(ENode::new(PhaseOp::Mul, vec![div, zero], ity));

        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(
            stats.records.is_empty(),
            "MAY_TRAP Div must never be erased by x * 0 -> 0: {:?}",
            stats.records
        );
        let dag = extract_collective_amortized(&eg, mul, &model, KernelHints::default()).unwrap();
        assert!(dag.nodes.iter().any(|n| matches!(n.op, PhaseOp::Div)));
    }

    // 2. Direct EGraph: a[999] * 0 and a[999] - a[999] must preserve SoaLoad (OOB trap!)
    {
        let mut eg = EGraph::new();
        let ity = ValueType::Int {
            signed: true,
            bits: 64,
        };
        let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], ValueType::Opaque));
        let idx = eg.add(ENode::new(
            PhaseOp::ConstInt {
                value: 999,
                signed: false,
                bits: 64,
            },
            vec![],
            ValueType::Int {
                signed: false,
                bits: 64,
            },
        ));
        let load = eg.add(ENode::new(
            PhaseOp::SoaLoad { field: "a".into() },
            vec![a, idx],
            ity,
        ));
        let zero = eg.add(ENode::new(
            PhaseOp::ConstInt {
                value: 0,
                signed: true,
                bits: 64,
            },
            vec![],
            ity,
        ));
        let mul = eg.add(ENode::new(PhaseOp::Mul, vec![load, zero], ity));
        let sub = eg.add(ENode::new(PhaseOp::Sub, vec![load, load], ity));

        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(
            stats.records.is_empty(),
            "MAY_TRAP SoaLoad must never be erased: {:?}",
            stats.records
        );
        let dag_mul = extract_collective_amortized(&eg, mul, &model, KernelHints::default()).unwrap();
        assert!(dag_mul.nodes.iter().any(|n| matches!(n.op, PhaseOp::SoaLoad { .. })));
        let dag_sub = extract_collective_amortized(&eg, sub, &model, KernelHints::default()).unwrap();
        assert!(dag_sub.nodes.iter().any(|n| matches!(n.op, PhaseOp::SoaLoad { .. })));
    }

    // 3. End-to-end optimize_hir: `(1 / d) * 0`, `(1.0 / d) * 0.0` (#fast_math), and `a[999] * 0`
    let src = r#"
pub fn div_trap(d: i64) -> i64 {
  (1 / d) * 0
}

#fast_math
pub fn fdiv_trap(d: f64) -> f64 {
  (1.0 / d) * 0.0
}

pub fn oob_trap(a: &[i64]) -> i64 {
  a[999] * 0
}
"#;
    let tokens = phase_lexer::tokenize(0, src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(report.all_acyclic);
    assert!(
        report.plan.rewrites.is_empty(),
        "trapping Div / Index ops must not be collapsed: {:?}",
        report.plan.rewrites
    );
    assert!(
        report.plan.node_rewrites.is_empty(),
        "node_rewrites must not erase trapping Div / Index ops: {:?}",
        report.plan.node_rewrites
    );
}

#[test]
fn test_user_defined_relu_and_bias_relu_are_never_hijacked() {
    let model = HardwareCostModel::m5_pro();
    let src = r#"
fn bias_relu(x: tensor<f32>[64, 64], _b: &tensor<f32>[64, 64]) -> tensor<f32>[64, 64] {
  x
}

fn relu(x: tensor<f32>[64, 64]) -> tensor<f32>[64, 64] {
  x
}

pub fn user_shadowed(
  a: &tensor<f32>[64, 64],
  b: &tensor<f32>[64, 64],
  bias: &tensor<f32>[64, 64],
) -> f32 {
  region r {
    let m1 = a @ b
    let r1 = bias_relu(m1, bias)
    let m2 = a @ b
    let r2 = relu(m2 + bias)
    r1.as_flat()[0] + r2.as_flat()[0]
  }
}
"#;
    let tokens = phase_lexer::tokenize(0, src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(report.all_acyclic);
    assert!(
        report.plan.fused_kernels.is_empty(),
        "user-defined fn bias_relu / fn relu must NEVER be hijacked into FusedMatMulBiasRelu: {:?}",
        report.plan.fused_kernels
    );
    assert!(
        !report
            .plan
            .node_rewrites
            .values()
            .any(|opt| matches!(opt, EGraphNodeOpt::FusedMatMulBiasRelu { .. })),
        "node_rewrites must not hijack user-defined relu / bias_relu"
    );
}

#[test]
fn test_egraph_saturation_and_extraction_100_percent_deterministic() {
    let model = HardwareCostModel::m5_pro();
    let src = r#"
pub fn det_kernel(a: &[f64], b: &[f64], c: &[f64], x: usize) -> (f64, usize)
  requires a.len == b.len && b.len == c.len
{
  let s = par reduce(+, 0.0) for i in 0..a.len {
    (a[i] * b[i] + c[i]) + (a[i] + b[i])
  }
  let y = ((x * 8) + 0) * 1
  (s, y)
}
"#;
    let tokens = phase_lexer::tokenize(0, src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();

    let baseline = optimize_hir(&prog, &mut hir, &model);
    let base_ops: Vec<_> = baseline.functions[0]
        .extracted_dag
        .as_ref()
        .unwrap()
        .nodes
        .iter()
        .map(|n| (n.class_id, n.op.clone(), n.node_cost, n.target))
        .collect();

    for _ in 0..20 {
        let mut h = hir.clone();
        let rep = optimize_hir(&prog, &mut h, &model);
        assert_eq!(rep.total_baseline_cost, baseline.total_baseline_cost);
        assert_eq!(rep.total_optimized_cost, baseline.total_optimized_cost);
        assert_eq!(rep.plan.rewrites, baseline.plan.rewrites);
        assert_eq!(rep.plan.node_rewrites, baseline.plan.node_rewrites);
        let ops: Vec<_> = rep.functions[0]
            .extracted_dag
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .map(|n| (n.class_id, n.op.clone(), n.node_cost, n.target))
            .collect();
        assert_eq!(ops, base_ops);
    }
}

#[test]
fn test_v24h_mem_read_across_loop_write_not_csed_and_fast_math_matmul_gate() {
    let model = HardwareCostModel::m5_pro();

    // [NEW-V23-EG-1] Field read across mutating loop must NEVER be CSE'd to 0!
    let src = r#"
struct S { x: i64 }

pub fn read_across_loop_write() -> i64 {
  let mut s = S(10i64)
  let a = s.x
  for i in 0usize..1usize {
    s.x = 42i64
  }
  let b = s.x
  b - a
}
"#;
    let tokens = phase_lexer::tokenize(0, src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(report.all_acyclic);
    assert!(
        report.plan.node_rewrites.is_empty() && report.plan.rewrites.is_empty(),
        "MEM_READ across loop MEM_WRITE must never CSE b - a to 0: {:?}",
        report.plan.node_rewrites
    );

    // [NEW-V23-EG-2] Strict IEEE-754 relu(a @ b + bias) must NOT fuse; #fast_math MAY fuse!
    let src_fusion = r#"
pub fn strict_mm(
  a: &tensor<f32>[16, 16],
  b: &tensor<f32>[16, 16],
  bias: &tensor<f32>[16, 16],
) -> tensor<f32>[16, 16] {
  relu((a @ b) + bias)
}

#fast_math
pub fn fast_mm(
  a: &tensor<f32>[16, 16],
  b: &tensor<f32>[16, 16],
  bias: &tensor<f32>[16, 16],
) -> tensor<f32>[16, 16] {
  relu((a @ b) + bias)
}
"#;
    let t2 = phase_lexer::tokenize(0, src_fusion).unwrap();
    let p2 = phase_parser::parse_program(&t2).unwrap();
    let mut h2 = phase_hir::check_program(&p2).unwrap();
    let r2 = optimize_hir(&p2, &mut h2, &model);
    let strict_fn = r2.functions.iter().find(|f| f.name == "strict_mm").unwrap();
    let fast_fn = r2.functions.iter().find(|f| f.name == "fast_mm").unwrap();
    assert!(
        strict_fn.extracted_dag.as_ref().unwrap().nodes.iter().all(|n| !matches!(n.op, PhaseOp::FusedMatMulBiasRelu)),
        "Strict IEEE-754 MatMul+Bias+ReLU must never fuse"
    );
    assert!(
        fast_fn.extracted_dag.as_ref().unwrap().nodes.iter().any(|n| matches!(n.op, PhaseOp::FusedMatMulBiasRelu)),
        "#fast_math MatMul+Bias+ReLU should fuse cleanly"
    );

    // [V23-6] Extractor must handle merged/empty e-classes and extract optimal 5802 fused MatMulBiasRelu cost
    let mut eg = EGraph::new();
    let fty = ValueType::Tensor { elem_bits: 32, is_float: true, rank: 2 };
    let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], fty));
    let b = eg.add(ENode::new(PhaseOp::Var("b".into()), vec![], fty));
    let bias = eg.add(ENode::new(PhaseOp::Var("bias".into()), vec![], fty));
    let mm = eg.add(ENode::new(PhaseOp::MatMul, vec![a, b], fty).with_fast_math(true));
    let add = eg.add(ENode::new(PhaseOp::Add, vec![mm, bias], fty).with_fast_math(true));
    let relu = eg.add(ENode::new(PhaseOp::Relu, vec![add], fty).with_fast_math(true));
    // Also union two unused classes so an empty/merged e-class exists in the graph
    let u1 = eg.add(ENode::new(PhaseOp::Var("u1".into()), vec![], fty));
    let u2 = eg.add(ENode::new(PhaseOp::Var("u2".into()), vec![], fty));
    eg.union(u1, u2);
    eg.rebuild();
    let rules = default_sound_rewrites();
    let _ = saturate(&mut eg, &rules, SaturationConfig::default());
    let dag = extract_collective_amortized(&eg, relu, &model, KernelHints::default()).unwrap();
    assert!(
        dag.nodes.iter().any(|n| matches!(n.op, PhaseOp::FusedMatMulBiasRelu)),
        "Normalized BP extractor must pick fused MatMulBiasRelu (5802) over unfused (8002), got total_cost={}",
        dag.total_cost
    );
    assert!(dag.total_cost < 7000, "Expected fused cost ~5802, got {}", dag.total_cost);
}

#[test]
fn test_v24h_loop_entry_mem_epoch_and_deref_mem_read() {
    let model = HardwareCostModel::m5_pro();
    // Loop body read BEFORE in-loop write must NOT share mem_epoch with pre-loop read
    // (on iteration 1, `s.x` has been mutated to 42!).
    let src = r#"
struct S { x: i64 }

pub fn loop_pre_write_read() -> i64 {
  let mut s = S(10i64)
  let a = s.x
  let mut acc: i64 = 0i64
  for _i in 0usize..2usize {
    let cur = s.x
    acc = acc + (cur - a)
    s.x = 42i64
  }
  acc
}

pub fn deref_not_folded(p: &i64) -> i64 {
  let a = *p
  let b = *p
  b - a
}
"#;
    let tokens = phase_lexer::tokenize(0, src).unwrap();
    let prog = phase_parser::parse_program(&tokens).unwrap();
    let mut hir = phase_hir::check_program(&prog).unwrap();
    let report = optimize_hir(&prog, &mut hir, &model);
    assert!(report.all_acyclic);
    assert!(
        report.plan.node_rewrites.is_empty() && report.plan.rewrites.is_empty(),
        "loop-entry MEM_READ and UnaryOp::Deref must never CSE to 0: {:?}",
        report.plan.node_rewrites
    );
}

#[test]
fn test_v28_egraph_superopt_algebraic_fma_strength_and_bittwiddle_soundness() {
    let model = HardwareCostModel::m5_pro();
    let rules = default_sound_rewrites();

    // 1. Exhaustive bit-exact IEEE-754 check for strict power-of-2 float division -> reciprocal mul
    let f32_edge_inputs: [f32; 14] = [
        0.0f32,
        -0.0f32,
        f32::from_bits(1),                  // smallest positive subnormal
        f32::from_bits(0x8000_0001),        // smallest negative subnormal
        f32::from_bits(0x007f_ffff),        // largest subnormal
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0f32,
        -1.0f32,
        std::f32::consts::PI,
        -12345.678f32,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for exp_k in [-126i32, -64, -3, -1, 1, 2, 3, 8, 64, 126] {
        for sign in [1.0f32, -1.0f32] {
            let c = sign * 2.0f32.powi(exp_k);
            let inv = phase_egraph::exact_pow2_float_recip(c as f64, 32)
                .expect("normal power-of-2 with normal reciprocal must be accepted")
                as f32;
            for &x in &f32_edge_inputs {
                let d = x / c;
                let m = x * inv;
                assert_eq!(
                    d.to_bits(),
                    m.to_bits(),
                    "f32 bit-exact mismatch for x={x:?} c={c:?} inv={inv:?}"
                );
            }
            assert!((f32::NAN / c).is_nan() && (f32::NAN * inv).is_nan());
        }
    }
    // 2^127 (whose reciprocal 2^-127 is subnormal in f32) and non-pow2 3.0 MUST be rejected in strict mode!
    assert!(phase_egraph::exact_pow2_float_recip(2.0f64.powi(127), 32).is_none());
    assert!(phase_egraph::exact_pow2_float_recip(3.0, 32).is_none());
    assert!(phase_egraph::exact_pow2_float_recip(2.0f64.powi(1023), 64).is_none());
    assert!(phase_egraph::exact_pow2_float_recip(3.0, 64).is_none());

    // 2. Strict IEEE-754: x / 8.0 rewrites to x * 0.125, while x / 3.0 and a*b - c do NOT rewrite
    {
        let src = r#"
pub fn strict_fp(x: f64, a: f64, b: f64, c: f64) -> (f64, f64, f64, f64) {
  let d8 = x / 8.0
  let d3 = x / 3.0
  let s1 = a * b - c
  let s2 = c - a * b
  (d8, d3, s1, s2)
}

#fast_math
pub fn fast_fp(x: f64, a: f64, b: f64, c: f64) -> (f64, f64, f64, f64) {
  let d8 = x / 8.0
  let d3 = x / 3.0
  let s1 = a * b - c
  let s2 = c - a * b
  (d8, d3, s1, s2)
}
"#;
        let tokens = phase_lexer::tokenize(0, src).unwrap();
        let prog = phase_parser::parse_program(&tokens).unwrap();
        let mut hir = phase_hir::check_program(&prog).unwrap();
        let report = optimize_hir(&prog, &mut hir, &model);
        assert!(report.all_acyclic);

        let strict_fn = report.functions.iter().find(|f| f.name == "strict_fp").unwrap();
        let fast_fn = report.functions.iter().find(|f| f.name == "fast_fp").unwrap();

        // Strict: exactly 1 MulConstFloat (x / 8.0 -> x * 0.125), 0 Fms, 0 Fnma
        let strict_muls: Vec<_> = strict_fn
            .node_rewrites
            .values()
            .filter(|o| matches!(o, EGraphNodeOpt::MulConstFloat { .. }))
            .collect();
        assert_eq!(strict_muls.len(), 1, "strict_fp should only fold x/8.0: {:?}", strict_fn.node_rewrites);
        assert!(!strict_fn.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::Fms { .. } | EGraphNodeOpt::Fnma { .. })));

        // Fast-math: 2 MulConstFloat (x/8.0 and x/3.0), 1 Fms (a*b - c), 1 Fnma (c - a*b)
        let fast_muls = fast_fn
            .node_rewrites
            .values()
            .filter(|o| matches!(o, EGraphNodeOpt::MulConstFloat { .. }))
            .count();
        assert_eq!(fast_muls, 2, "fast_fp should fold both x/8.0 and x/3.0: {:?}", fast_fn.node_rewrites);
        assert!(fast_fn.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::Fms { fast_math: true, .. })));
        assert!(fast_fn.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::Fnma { fast_math: true, .. })));
    }

    // 3. Bit-twiddling, strength reduction, factoring, rotate, and signed vs unsigned `%` soundness
    {
        let src = r#"
pub fn superopt_bits(x: u64, y: u64, s: i64) -> (u64, u64, u64, u64, u64, u64, i64, i64) {
  let rem_u = x % 64u64
  let rot_u = (x << 13u64) | (x >> 51u64)
  let hd_xor = (x | y) - (x & y)
  let hd_add = (x & y) + (x | y)
  let fac = x * 5u64 + x * 3u64
  let sh_comb = (x << 2u64) << 3u64
  let rem_s = s % 64i64
  let sh_ovf = (s << 40i64) << 30i64
  (rem_u, rot_u, hd_xor, hd_add, fac, sh_comb, rem_s, sh_ovf)
}
"#;
        let tokens = phase_lexer::tokenize(0, src).unwrap();
        let prog = phase_parser::parse_program(&tokens).unwrap();
        let mut hir = phase_hir::check_program(&prog).unwrap();
        let report = optimize_hir(&prog, &mut hir, &model);
        assert!(report.all_acyclic);
        let fplan = &report.functions[0];
        assert!(
            fplan.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::BitAndMask { mask: 63, .. })),
            "expected unsigned x % 64 -> BitAndMask(63): {:?}",
            fplan.node_rewrites
        );
        assert!(
            fplan.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::Rotl { shift: 13, .. })),
            "expected unsigned rotate -> Rotl(13): {:?}",
            fplan.node_rewrites
        );
        assert!(
            fplan.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::BitXor { .. })),
            "expected (x | y) - (x & y) -> BitXor: {:?}",
            fplan.node_rewrites
        );
        assert!(
            fplan.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::BitAdd { .. })),
            "expected (x & y) + (x | y) -> BitAdd: {:?}",
            fplan.node_rewrites
        );
        // x * 5 + x * 3 -> x * (5 + 3) -> x * 8 -> x << 3!
        assert!(
            fplan.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::ShiftLeft { shift: 3, .. })),
            "expected x*5 + x*3 -> ShiftLeft(3): {:?}",
            fplan.node_rewrites
        );
        assert!(
            fplan.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::ShiftLeft { shift: 5, .. })),
            "expected (x << 2) << 3 -> ShiftLeft(5): {:?}",
            fplan.node_rewrites
        );
        // Signed `s % 64` MUST NOT be turned into `BitAndMask` (only 1 BitAndMask for `x % 64u64`),
        // and overflowing `(s << 40) << 30` MUST NOT be combined to `<< 70`!
        assert_eq!(
            fplan.node_rewrites.values().filter(|o| matches!(o, EGraphNodeOpt::BitAndMask { .. })).count(),
            1
        );
        assert!(!fplan.node_rewrites.values().any(|o| matches!(o, EGraphNodeOpt::ShiftLeft { shift, .. } if *shift >= 64)));
    }

    // 4. Trapping constant folds (`1 / 0`, `i64::MIN / -1`, `1 << 64`) MUST NEVER fold
    {
        let mut eg = EGraph::new();
        let ity = ValueType::Int { signed: true, bits: 64 };
        let one = eg.add(ENode::new(PhaseOp::ConstInt { value: 1, signed: true, bits: 64 }, vec![], ity));
        let zero = eg.add(ENode::new(PhaseOp::ConstInt { value: 0, signed: true, bits: 64 }, vec![], ity));
        let min_i = eg.add(ENode::new(PhaseOp::ConstInt { value: i64::MIN as i128, signed: true, bits: 64 }, vec![], ity));
        let neg1 = eg.add(ENode::new(PhaseOp::ConstInt { value: -1, signed: true, bits: 64 }, vec![], ity));
        let s64 = eg.add(ENode::new(PhaseOp::ConstInt { value: 64, signed: true, bits: 64 }, vec![], ity));

        let d0 = eg.add(ENode::new(PhaseOp::Div, vec![one, zero], ity));
        let dmin = eg.add(ENode::new(PhaseOp::Div, vec![min_i, neg1], ity));
        let sh64 = eg.add(ENode::new(PhaseOp::Shl, vec![one, s64], ity));

        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(stats.records.is_empty(), "trapping const ops must not fold: {:?}", stats.records);
        for root in [d0, dmin, sh64] {
            let dag = extract_collective_amortized(&eg, root, &model, KernelHints::default()).unwrap();
            assert!(!matches!(dag.nodes[dag.root_index].op, PhaseOp::ConstInt { .. }));
        }
    }

    // 5. SSA var versioning across mutations, dynamic/unsafe shift MAY_TRAP, and narrow wrapping divisors
    {
        let src = r#"
pub fn alias_after_for(mut x: i64) -> i64 {
  let a: i64 = x
  for _i in 0usize..1usize {
    x = 100
  }
  a + x
}

pub fn alias_after_if(mut x: i64, c: bool) -> i64 {
  let a: i64 = x
  if c {
    x = 100
  }
  a + x
}

pub fn trap_shift_preserved(x: i64, a: i64, s: i64) -> i64 {
  x * (((a << s) & 0) + 8)
}

pub fn trap_narrow_u8_div_preserved(x: u8, y: u8) -> u8 {
  y * (((x / 256) * 0u8) + 8u8)
}

pub fn trap_narrow_i8_div_preserved(x: i8, y: i8) -> i8 {
  y * (((x / 255) * 0i8) + 4i8)
}
"#;
        let tokens = phase_lexer::tokenize(0, src).unwrap();
        let prog = phase_parser::parse_program(&tokens).unwrap();
        let mut hir = phase_hir::check_program(&prog).unwrap();
        let report = optimize_hir(&prog, &mut hir, &model);
        assert!(report.all_acyclic);
        for fname in [
            "alias_after_for",
            "alias_after_if",
            "trap_shift_preserved",
            "trap_narrow_u8_div_preserved",
            "trap_narrow_i8_div_preserved",
        ] {
            let fplan = report
                .functions
                .iter()
                .find(|f| f.name == fname)
                .unwrap_or_else(|| panic!("missing fn `{fname}`"));
            assert!(
                fplan.node_rewrites.is_empty(),
                "`{fname}` must NOT emit unsound alias or trap-deleting rewrites: {:?}",
                fplan.node_rewrites
            );
        }
    }
}

#[test]
fn test_wave26_const_fold_cmp_bool_and_select_soundness() {
    let model = HardwareCostModel::m5_pro();
    let rules = default_sound_rewrites();
    let i8_ty = ValueType::Int {
        signed: true,
        bits: 8,
    };
    let u8_ty = ValueType::Int {
        signed: false,
        bits: 8,
    };

    // 1. Signed vs unsigned integer constant comparisons + boolean const folding
    {
        let mut eg = EGraph::new();
        let neg1 = eg.add(ENode::new(
            PhaseOp::ConstInt {
                value: -1,
                signed: true,
                bits: 8,
            },
            vec![],
            i8_ty,
        ));
        let zero_s = eg.add(ENode::new(
            PhaseOp::ConstInt {
                value: 0,
                signed: true,
                bits: 8,
            },
            vec![],
            i8_ty,
        ));
        let max_u = eg.add(ENode::new(
            PhaseOp::ConstInt {
                value: 255,
                signed: false,
                bits: 8,
            },
            vec![],
            u8_ty,
        ));
        let zero_u = eg.add(ENode::new(
            PhaseOp::ConstInt {
                value: 0,
                signed: false,
                bits: 8,
            },
            vec![],
            u8_ty,
        ));

        let s_lt = eg.add(ENode::new(PhaseOp::Lt, vec![neg1, zero_s], ValueType::Bool));
        let u_gt = eg.add(ENode::new(PhaseOp::Gt, vec![max_u, zero_u], ValueType::Bool));
        let both = eg.add(ENode::new(PhaseOp::And, vec![s_lt, u_gt], ValueType::Bool));

        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(stats.saturated, "const fold must saturate cleanly");
        let dag = extract_collective_amortized(&eg, both, &model, KernelHints::default()).unwrap();
        assert_eq!(dag.nodes[dag.root_index].op, PhaseOp::ConstBool(true));
    }

    // 2. Select folding (true, false, identical branches) and barrier protection
    {
        let mut eg = EGraph::new();
        let ity = ValueType::Int {
            signed: true,
            bits: 64,
        };
        let x = eg.add(ENode::new(PhaseOp::Var("x".into()), vec![], ity));
        let y = eg.add(ENode::new(PhaseOp::Var("y".into()), vec![], ity));
        let cond = eg.add(ENode::new(PhaseOp::Var("cond".into()), vec![], ValueType::Bool));
        let c_true = eg.add(ENode::new(PhaseOp::ConstBool(true), vec![], ValueType::Bool));
        let c_false = eg.add(ENode::new(PhaseOp::ConstBool(false), vec![], ValueType::Bool));

        let sel_t = eg.add(ENode::new(PhaseOp::Select, vec![c_true, x, y], ity));
        let sel_f = eg.add(ENode::new(PhaseOp::Select, vec![c_false, x, y], ity));
        let sel_same = eg.add(ENode::new(PhaseOp::Select, vec![cond, x, x], ity));

        let barrier = eg.add(
            ENode::new(
                PhaseOp::Barrier {
                    effect_mask: effect::FFI_CALL,
                    label: "side".into(),
                },
                vec![],
                ity,
            )
            .with_effect(EffectMask::FFI_CALL_MASK),
        );
        let sel_barrier = eg.add(ENode::new(PhaseOp::Select, vec![c_true, x, barrier], ity));

        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(stats.saturated);

        let dt = extract_collective_amortized(&eg, sel_t, &model, KernelHints::default()).unwrap();
        assert_eq!(dt.nodes[dt.root_index].op, PhaseOp::Var("x".into()));
        let df = extract_collective_amortized(&eg, sel_f, &model, KernelHints::default()).unwrap();
        assert_eq!(df.nodes[df.root_index].op, PhaseOp::Var("y".into()));
        let ds = extract_collective_amortized(&eg, sel_same, &model, KernelHints::default()).unwrap();
        assert_eq!(ds.nodes[ds.root_index].op, PhaseOp::Var("x".into()));

        // Select with FFI barrier in discarded branch MUST NOT drop the barrier
        let db = extract_collective_amortized(&eg, sel_barrier, &model, KernelHints::default()).unwrap();
        assert_eq!(db.nodes[db.root_index].op, PhaseOp::Select);
        assert!(db.nodes.iter().any(|n| n.effect_mask.is_barrier()));
    }
}

#[test]
fn test_wave26_algebraic_cancellation_bool_and_reflexive_cmp_soundness() {
    let model = HardwareCostModel::m5_pro();
    let rules = default_sound_rewrites();
    let ity = ValueType::Int {
        signed: true,
        bits: 64,
    };

    // Exhaustive i8 two's complement soundness check for cancellation & (-a)*(-b) == a*b
    for a in [i8::MIN, -127, -1, 0, 1, 42, i8::MAX] {
        for b in [i8::MIN, -127, -1, 0, 1, 73, i8::MAX] {
            assert_eq!(a.wrapping_add(b).wrapping_sub(b), a);
            assert_eq!(b.wrapping_add(a).wrapping_sub(b), a);
            assert_eq!(a.wrapping_sub(b).wrapping_add(b), a);
            assert_eq!(a.wrapping_sub(b).wrapping_sub(a), b.wrapping_neg());
            assert_eq!(
                a.wrapping_neg().wrapping_mul(b.wrapping_neg()),
                a.wrapping_mul(b)
            );
        }
    }

    // 1. Algebraic cancellations & (-a)*(-b) -> a*b
    {
        let mut eg = EGraph::new();
        let x = eg.add(ENode::new(PhaseOp::Var("x".into()), vec![], ity));
        let y = eg.add(ENode::new(PhaseOp::Var("y".into()), vec![], ity));

        let xpy = eg.add(ENode::new(PhaseOp::Add, vec![x, y], ity));
        let cancel1 = eg.add(ENode::new(PhaseOp::Sub, vec![xpy, y], ity));

        let xmy = eg.add(ENode::new(PhaseOp::Sub, vec![x, y], ity));
        let cancel2 = eg.add(ENode::new(PhaseOp::Add, vec![xmy, y], ity));
        let cancel3 = eg.add(ENode::new(PhaseOp::Sub, vec![xmy, x], ity));

        let nx = eg.add(ENode::new(PhaseOp::Neg, vec![x], ity));
        let ny = eg.add(ENode::new(PhaseOp::Neg, vec![y], ity));
        let neg_prod = eg.add(ENode::new(PhaseOp::Mul, vec![nx, ny], ity));

        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(stats.saturated);

        let d1 = extract_collective_amortized(&eg, cancel1, &model, KernelHints::default()).unwrap();
        assert_eq!(d1.nodes[d1.root_index].op, PhaseOp::Var("x".into()));

        let d2 = extract_collective_amortized(&eg, cancel2, &model, KernelHints::default()).unwrap();
        assert_eq!(d2.nodes[d2.root_index].op, PhaseOp::Var("x".into()));

        let d3 = extract_collective_amortized(&eg, cancel3, &model, KernelHints::default()).unwrap();
        assert_eq!(d3.nodes[d3.root_index].op, PhaseOp::Neg);
        assert_eq!(d3.total_cost, 2); // Neg(1) + Var(y)(1)

        let d4 = extract_collective_amortized(&eg, neg_prod, &model, KernelHints::default()).unwrap();
        assert_eq!(d4.nodes[d4.root_index].op, PhaseOp::Mul);
        assert_eq!(d4.total_cost, 5); // Mul(3) + x(1) + y(1) vs 7 with two Negs
    }

    // 2. Boolean identities & reflexive int comparisons vs strict IEEE-754 float NaN guard
    {
        let mut eg = EGraph::new();
        let b = eg.add(ENode::new(PhaseOp::Var("b".into()), vec![], ValueType::Bool));
        let nb = eg.add(ENode::new(PhaseOp::Not, vec![b], ValueType::Bool));
        let x = eg.add(ENode::new(PhaseOp::Var("x".into()), vec![], ity));
        let f = eg.add(ENode::new(PhaseOp::Var("f".into()), vec![], ValueType::Float(64)));

        let b_and_nb = eg.add(ENode::new(PhaseOp::And, vec![b, nb], ValueType::Bool));
        let b_or_nb = eg.add(ENode::new(PhaseOp::Or, vec![b, nb], ValueType::Bool));
        let b_and_b = eg.add(ENode::new(PhaseOp::And, vec![b, b], ValueType::Bool));
        let x_eq_x = eg.add(ENode::new(PhaseOp::Eq, vec![x, x], ValueType::Bool));
        let x_lt_x = eg.add(ENode::new(PhaseOp::Lt, vec![x, x], ValueType::Bool));
        let f_eq_f = eg.add(ENode::new(PhaseOp::Eq, vec![f, f], ValueType::Bool));

        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(stats.saturated);

        assert_eq!(
            extract_collective_amortized(&eg, b_and_nb, &model, KernelHints::default())
                .unwrap()
                .nodes[0]
                .op,
            PhaseOp::ConstBool(false)
        );
        assert_eq!(
            extract_collective_amortized(&eg, b_or_nb, &model, KernelHints::default())
                .unwrap()
                .nodes[0]
                .op,
            PhaseOp::ConstBool(true)
        );
        assert_eq!(
            extract_collective_amortized(&eg, b_and_b, &model, KernelHints::default())
                .unwrap()
                .nodes[0]
                .op,
            PhaseOp::Var("b".into())
        );
        assert_eq!(
            extract_collective_amortized(&eg, x_eq_x, &model, KernelHints::default())
                .unwrap()
                .nodes[0]
                .op,
            PhaseOp::ConstBool(true)
        );
        assert_eq!(
            extract_collective_amortized(&eg, x_lt_x, &model, KernelHints::default())
                .unwrap()
                .nodes[0]
                .op,
            PhaseOp::ConstBool(false)
        );
        // Float f == f MUST NOT fold to true (NaN != NaN)
        let df = extract_collective_amortized(&eg, f_eq_f, &model, KernelHints::default()).unwrap();
        assert_eq!(df.nodes[df.root_index].op, PhaseOp::Eq);
    }
}

#[test]
fn test_wave26_bittwiddle_coalesce_factor_twos_comp_and_neg_pow2_strength_reduction() {
    let model = HardwareCostModel::m5_pro();
    let rules = default_sound_rewrites();
    let ity = ValueType::Int {
        signed: true,
        bits: 64,
    };
    let uty = ValueType::Int {
        signed: false,
        bits: 64,
    };

    // Exhaustive i8 check for ~x + 1 == -x, x + ~x == -1, and x * (-2^k) == -(x << k)
    for x in i8::MIN..=i8::MAX {
        assert_eq!((!x).wrapping_add(1), x.wrapping_neg());
        assert_eq!(x.wrapping_add(!x), -1i8);
        for k in 1u32..8u32 {
            let neg_pow2 = (1u8 << k).wrapping_neg() as i8;
            assert_eq!(
                x.wrapping_mul(neg_pow2),
                x.wrapping_shl(k).wrapping_neg(),
                "mismatch for i8 x={x} k={k} neg_pow2={neg_pow2}"
            );
        }
    }

    let mut eg = EGraph::new();
    let x = eg.add(ENode::new(PhaseOp::Var("x".into()), vec![], ity));
    let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], uty));
    let b = eg.add(ENode::new(PhaseOp::Var("b".into()), vec![], uty));
    let m = eg.add(ENode::new(PhaseOp::Var("m".into()), vec![], uty));
    let one_i = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 1,
            signed: true,
            bits: 64,
        },
        vec![],
        ity,
    ));
    let neg8 = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: -8,
            signed: true,
            bits: 64,
        },
        vec![],
        ity,
    ));
    let neg3 = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: -3,
            signed: true,
            bits: 64,
        },
        vec![],
        ity,
    ));
    let mask_ff = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 0xFF,
            signed: false,
            bits: 64,
        },
        vec![],
        uty,
    ));
    let mask_0f = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 0x0F,
            signed: false,
            bits: 64,
        },
        vec![],
        uty,
    ));
    let zero_u = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 0,
            signed: false,
            bits: 64,
        },
        vec![],
        uty,
    ));

    // ~x + 1 -> -x
    let not_x = eg.add(ENode::new(PhaseOp::Not, vec![x], ity));
    let twos_neg = eg.add(ENode::new(PhaseOp::Add, vec![not_x, one_i], ity));
    // x + ~x -> -1
    let x_plus_not_x = eg.add(ENode::new(PhaseOp::Add, vec![x, not_x], ity));
    // (a & 0xFF) & 0x0F -> a & 0x0F
    let a_ff = eg.add(ENode::new(PhaseOp::BitAnd, vec![a, mask_ff], uty));
    let a_ff_0f = eg.add(ENode::new(PhaseOp::BitAnd, vec![a_ff, mask_0f], uty));
    // (a & m) | (b & m) -> (a | b) & m
    let am = eg.add(ENode::new(PhaseOp::BitAnd, vec![a, m], uty));
    let bm = eg.add(ENode::new(PhaseOp::BitAnd, vec![b, m], uty));
    let bit_fac = eg.add(ENode::new(PhaseOp::BitOr, vec![am, bm], uty));
    // rotl(a, 0) -> a
    let rot0 = eg.add(ENode::new(PhaseOp::Rotl, vec![a, zero_u], uty));
    // x * -8 -> -(x << 3), while x * -3 stays Mul
    let mul_neg8 = eg.add(ENode::new(PhaseOp::Mul, vec![x, neg8], ity));
    let mul_neg3 = eg.add(ENode::new(PhaseOp::Mul, vec![x, neg3], ity));

    let stats = saturate(&mut eg, &rules, SaturationConfig::default());
    assert!(stats.saturated, "all Wave 26 rules must saturate cleanly");

    let d_neg = extract_collective_amortized(&eg, twos_neg, &model, KernelHints::default()).unwrap();
    assert_eq!(d_neg.nodes[d_neg.root_index].op, PhaseOp::Neg);
    assert_eq!(d_neg.total_cost, 2);

    let d_all1 = extract_collective_amortized(&eg, x_plus_not_x, &model, KernelHints::default()).unwrap();
    assert_eq!(
        d_all1.nodes[d_all1.root_index].op,
        PhaseOp::ConstInt {
            value: -1,
            signed: true,
            bits: 64
        }
    );

    let d_mask = extract_collective_amortized(&eg, a_ff_0f, &model, KernelHints::default()).unwrap();
    assert_eq!(d_mask.nodes[d_mask.root_index].op, PhaseOp::BitAnd);
    assert_eq!(d_mask.total_cost, 3); // BitAnd(1) + a(1) + 0x0F(1) vs 5 uncoalesced

    let d_bf = extract_collective_amortized(&eg, bit_fac, &model, KernelHints::default()).unwrap();
    assert_eq!(d_bf.nodes[d_bf.root_index].op, PhaseOp::BitAnd);
    assert_eq!(d_bf.total_cost, 5); // BitAnd(1) + BitOr(1) + a(1) + b(1) + m(1) vs 6 unfactored

    let d_rot0 = extract_collective_amortized(&eg, rot0, &model, KernelHints::default()).unwrap();
    assert_eq!(d_rot0.nodes[d_rot0.root_index].op, PhaseOp::Var("a".into()));

    let d_n8 = extract_collective_amortized(&eg, mul_neg8, &model, KernelHints::default()).unwrap();
    assert_eq!(d_n8.nodes[d_n8.root_index].op, PhaseOp::Neg);
    assert!(d_n8.nodes.iter().any(|n| n.op == PhaseOp::Shl));

    let d_n3 = extract_collective_amortized(&eg, mul_neg3, &model, KernelHints::default()).unwrap();
    assert_eq!(d_n3.nodes[d_n3.root_index].op, PhaseOp::Mul);
}

#[test]
fn test_int_neg_sub_swap_soundness_and_cost_drop() {
    let mut eg = EGraph::new();
    let i64_ty = ValueType::Int { signed: true, bits: 64 };
    let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], i64_ty));
    let b = eg.add(ENode::new(PhaseOp::Var("b".into()), vec![], i64_ty));
    let sub = eg.add(ENode::new(PhaseOp::Sub, vec![a, b], i64_ty));
    let neg_sub = eg.add(ENode::new(PhaseOp::Neg, vec![sub], i64_ty));

    let stats = saturate(&mut eg, &default_sound_rewrites(), SaturationConfig::default());
    assert!(
        stats.records.iter().any(|r| r.rule_name == "int_neg_sub_swap"),
        "expected int_neg_sub_swap rule to fire"
    );
    let model = HardwareCostModel::m5_pro();
    let dag = extract_collective_amortized(&eg, neg_sub, &model, KernelHints::default()).unwrap();
    assert_eq!(dag.nodes[dag.root_index].op, PhaseOp::Sub);
    assert_eq!(dag.total_cost, 4); // M5 Pro cost: Sub(b,a) omits Neg op
    assert!(dag.nodes.iter().all(|n| n.op != PhaseOp::Neg));
}

#[test]
fn int_add_neg_left_sound_and_eliminates_neg() {
    let mut eg = EGraph::new();
    let i64_ty = ValueType::Int { signed: true, bits: 64 };
    let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], i64_ty));
    let b = eg.add(ENode::new(PhaseOp::Var("b".into()), vec![], i64_ty));
    let neg_a = eg.add(ENode::new(PhaseOp::Neg, vec![a], i64_ty));
    let root = eg.add(ENode::new(PhaseOp::Add, vec![neg_a, b], i64_ty));

    let stats = saturate(
        &mut eg,
        &[Box::new(phase_egraph::rewrite::IntAddNegLeft)],
        SaturationConfig::default(),
    );
    assert!(
        stats.records.iter().any(|r| r.rule_name == "int_add_neg_left"),
        "expected int_add_neg_left rule to fire"
    );
    let model = HardwareCostModel::m5_pro();
    let dag = extract_collective_amortized(&eg, root, &model, KernelHints::default()).unwrap();
    assert_eq!(dag.nodes[dag.root_index].op, PhaseOp::Sub);
    assert!(dag.nodes.iter().all(|n| n.op != PhaseOp::Neg));

    // Exhaustive wrapping two's-complement boundary check (including i64::MIN / i64::MAX).
    let vals: &[i64] = &[i64::MIN, i64::MIN + 1, -1000, -1, 0, 1, 42, i64::MAX - 1, i64::MAX];
    for &va in vals {
        for &vb in vals {
            assert_eq!(va.wrapping_neg().wrapping_add(vb), vb.wrapping_sub(va));
        }
    }
}

#[test]
fn int_sub_neg_right_sound_and_eliminates_neg() {
    let mut eg = EGraph::new();
    let i64_ty = ValueType::Int { signed: true, bits: 64 };
    let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], i64_ty));
    let b = eg.add(ENode::new(PhaseOp::Var("b".into()), vec![], i64_ty));
    let neg_b = eg.add(ENode::new(PhaseOp::Neg, vec![b], i64_ty));
    let root = eg.add(ENode::new(PhaseOp::Sub, vec![a, neg_b], i64_ty));

    let stats = saturate(
        &mut eg,
        &[Box::new(phase_egraph::rewrite::IntSubNegRight)],
        SaturationConfig::default(),
    );
    assert!(
        stats.records.iter().any(|r| r.rule_name == "int_sub_neg_right"),
        "expected int_sub_neg_right rule to fire"
    );
    let model = HardwareCostModel::m5_pro();
    let dag = extract_collective_amortized(&eg, root, &model, KernelHints::default()).unwrap();
    assert_eq!(dag.nodes[dag.root_index].op, PhaseOp::Add);
    assert!(dag.nodes.iter().all(|n| n.op != PhaseOp::Neg));

    // Exhaustive wrapping two's-complement boundary check (including i64::MIN / i64::MAX).
    let vals: &[i64] = &[i64::MIN, i64::MIN + 1, -1000, -1, 0, 1, 42, i64::MAX - 1, i64::MAX];
    for &va in vals {
        for &vb in vals {
            assert_eq!(va.wrapping_sub(vb.wrapping_neg()), va.wrapping_add(vb));
        }
    }
}

#[test]
fn int_neg_neg_cancel_soundness() {
    let i64_ty = ValueType::Int { bits: 64, signed: true };
    let mut eg = EGraph::new();
    let a = eg.add(ENode::new(PhaseOp::Var("a".into()), vec![], i64_ty));
    let neg_a = eg.add(ENode::new(PhaseOp::Neg, vec![a], i64_ty));
    let root = eg.add(ENode::new(PhaseOp::Neg, vec![neg_a], i64_ty));
    let stats = saturate(
        &mut eg,
        &[Box::new(phase_egraph::rewrite::IntNegNegCancel)],
        SaturationConfig::default(),
    );
    assert!(
        stats.records.iter().any(|r| r.rule_name == "int-neg-neg-cancel"),
        "expected int-neg-neg-cancel to fire"
    );
    assert_eq!(eg.find(root), eg.find(a), "-(-a) must unify with a");
    // Bit-exact verification across extremes including i64::MIN.
    for x in [i64::MIN, i64::MIN + 1, -1, 0, 1, 42, i64::MAX] {
        assert_eq!(x.wrapping_neg().wrapping_neg(), x);
    }
}
