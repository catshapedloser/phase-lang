pub mod cost;
pub mod egraph;
pub mod extractor;
pub mod hir_opt;
pub mod ir;
pub mod rewrite;

pub use cost::{ACCEL_REGIMES, ExecutionTarget, HardwareCostModel, HwRegime, KernelHints};
pub use egraph::{EClass, EGraph};
pub use extractor::{
    ExtractError, ExtractedDag, ExtractedNode, extract_collective_amortized,
    extract_greedy_tree, extract_r3_collective_only, extract_real_tnbp,
};
pub use hir_opt::{
    EGraphNodeOpt, EGraphReport, FunctionOptPlan, FusedKernelKind, FusedKernelPlan,
    OptimizationPlan, ParReducePlan, ScheduleDecision, optimize_hir,
};
pub use ir::{EClassId, ENode, ENodeKey, EffectMask, PhaseOp, ReduceKind, ValueType};
pub use rewrite::{
    AssociativeReassoc, FastMathFloatIdentity, FloatStrengthReduction, FmaFusion,
    IntAlgebraicIdentity, IntBitTwiddle, IntConstFold, IntStrengthReduction, MatMulBiasReluFusion,
    RewriteRecord, RewriteRule, SaturationConfig, SaturationStats, default_sound_rewrites,
    exact_pow2_float_recip, saturate,
};

#[cfg(test)]
mod tests {
    use super::*;
    use phase_ast::NodeId;
    use phase_hir::effect;

    fn var(eg: &mut EGraph, name: &str, ty: ValueType) -> EClassId {
        eg.add(ENode::new(PhaseOp::Var(name.into()), vec![], ty))
    }

    fn int_c(eg: &mut EGraph, value: i128, signed: bool, bits: u16) -> EClassId {
        eg.add(ENode::new(
            PhaseOp::ConstInt {
                value,
                signed,
                bits,
            },
            vec![],
            ValueType::Int { signed, bits },
        ))
    }

    fn f64_c(eg: &mut EGraph, val: f64, fast_math: bool) -> EClassId {
        eg.add(
            ENode::new(
                PhaseOp::ConstFloat {
                    bits: val.to_bits(),
                    width: 64,
                },
                vec![],
                ValueType::Float(64),
            )
            .with_fast_math(fast_math),
        )
    }

    /// Requirement 4(a): Cyclic & shuffled e-graphs ALWAYS extract 100% acyclic DAGs,
    /// including self-cycles, mutual 2-cycles, 0-cost cycles, decoy bases, and collective sharing.
    #[test]
    fn test_cyclic_egraphs_extract_100_percent_acyclic_dags() {
        let model = HardwareCostModel::m5_pro();

        // 1. Non-topological root=0 + tempting cost-1 mutual cycle `2 <-> 1`
        let cyclic = EGraph::from_raw_classes(vec![
            vec![ENode::synthetic(1, vec![EClassId(2)])],
            vec![ENode::synthetic(1, vec![EClassId(2)])],
            vec![
                ENode::synthetic(10, vec![]),
                ENode::synthetic(1, vec![EClassId(1)]),
            ],
        ]);
        let dag = extract_collective_amortized(&cyclic, EClassId(0), &model, KernelHints::default())
            .expect("cyclic egraph must yield valid acyclic DAG");
        assert!(dag.acyclic_verified);
        assert!(dag.verify_acyclic());
        assert_eq!(dag.total_cost, 11);

        // 2. Zero-cost cycle `0 -> 1 -> 0` with valid leaf cost 5 on class 1
        let zero_cycle = EGraph::from_raw_classes(vec![
            vec![ENode::synthetic(0, vec![EClassId(1)])],
            vec![
                ENode::synthetic(0, vec![EClassId(0)]),
                ENode::synthetic(5, vec![]),
            ],
        ]);
        let zdag =
            extract_collective_amortized(&zero_cycle, EClassId(0), &model, KernelHints::default())
                .expect("zero-cost cycle must extract acyclic leaf");
        assert!(zdag.acyclic_verified);
        assert_eq!(zdag.total_cost, 5);

        // 3. Collective sharing barrier + decoy eviction + Fisher-Yates shuffled cyclic IDs (30 trials)
        for seed in 2000u64..2030u64 {
            let mut s = seed;
            let mut next_u64 = || {
                s = s.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^ (z >> 31)
            };

            let n_leaves = 8usize;
            let n_bases = 8usize;
            let n_outputs = 24usize;
            let mut raw: Vec<Vec<ENode>> = Vec::new();
            for _ in 0..n_leaves {
                raw.push(vec![ENode::synthetic(1, vec![])]);
            }
            for b in 0..n_bases {
                let l0 = EClassId((next_u64() as usize % n_leaves) as u32);
                let l1 = EClassId((next_u64() as usize % n_leaves) as u32);
                let cost = if b % 2 == 0 {
                    30 + (next_u64() % 16)
                } else {
                    95 + (next_u64() % 45)
                };
                raw.push(vec![
                    ENode::synthetic(cost, vec![l0, l1]),
                    ENode::synthetic(cost + 6, vec![l0]),
                ]);
            }
            let base_start = n_leaves;
            for out_i in 0..n_outputs {
                let l0 = EClassId((next_u64() as usize % n_leaves) as u32);
                let l1 = EClassId((next_u64() as usize % n_leaves) as u32);
                let priv_cost = 15 + (next_u64() % 9);
                let b_primary = EClassId((base_start + (out_i % n_bases)) as u32);
                let b_alt = EClassId((base_start + ((out_i + 3) % n_bases)) as u32);
                raw.push(vec![
                    ENode::synthetic(priv_cost, vec![l0, l1]),
                    ENode::synthetic(2 + (next_u64() % 4), vec![b_primary]),
                    ENode::synthetic(3 + (next_u64() % 5), vec![b_alt]),
                ]);
            }
            let out_start = n_leaves + n_bases;
            let root_children = (out_start..(out_start + n_outputs))
                .map(|i| EClassId(i as u32))
                .collect();
            raw.push(vec![ENode::synthetic(1, root_children)]);
            let orig_root = raw.len() - 1;

            // Inject self-cycles + mutual 2-cycles
            for b in 0..n_bases {
                let cid = base_start + b;
                raw[cid].push(ENode::synthetic(1, vec![EClassId(cid as u32)]));
            }
            for out_i in 0..n_outputs {
                let cid = out_start + out_i;
                let aux_id = raw.len();
                raw.push(vec![ENode::synthetic(1, vec![EClassId(cid as u32)])]);
                raw[cid].push(ENode::synthetic(1, vec![EClassId(aux_id as u32)]));
            }

            // Shuffle all IDs
            let total = raw.len();
            let mut perm: Vec<usize> = (0..total).collect();
            for i in (1..total).rev() {
                let j = (next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
            let mut inv = vec![0usize; total];
            for (new_id, &old_id) in perm.iter().enumerate() {
                inv[old_id] = new_id;
            }
            let mut shuffled = vec![Vec::new(); total];
            for (new_id, &old_id) in perm.iter().enumerate() {
                let mut nodes = raw[old_id].clone();
                for n in &mut nodes {
                    for ch in &mut n.children {
                        *ch = EClassId(inv[ch.as_usize()] as u32);
                    }
                }
                shuffled[new_id] = nodes;
            }
            let eg = EGraph::from_raw_classes(shuffled);
            let root_id = EClassId(inv[orig_root] as u32);
            let extracted =
                extract_collective_amortized(&eg, root_id, &model, KernelHints::default())
                    .expect("shuffled cyclic egraph must extract cleanly");
            assert!(extracted.acyclic_verified);
            assert!(extracted.verify_acyclic());
            assert!(extracted.total_cost <= extracted.greedy_baseline_cost);
        }
    }

    /// Requirement 4(b): Strict IEEE-754 does NOT turn `f64 * 0.0 -> 0.0` (nor FMA/reassoc)
    /// unless `#fast_math`, while `par reduce` allows FMA and associative reassociation
    /// (still without unsafe `f64 * 0.0 -> 0.0`), and integer identities apply soundly.
    #[test]
    fn test_ieee754_strictness_fast_math_and_par_reduce() {
        let model = HardwareCostModel::m5_pro();
        let rules = default_sound_rewrites();

        // Case 1: Strict IEEE-754 f64 * 0.0 MUST NOT simplify to 0.0
        {
            let mut eg = EGraph::new();
            let x = var(&mut eg, "x", ValueType::Float(64));
            let z = f64_c(&mut eg, 0.0, false);
            let mul = eg.add(ENode::new(PhaseOp::Mul, vec![x, z], ValueType::Float(64)));
            let stats = saturate(&mut eg, &rules, SaturationConfig::default());
            assert!(
                stats.records.is_empty(),
                "strict IEEE-754 must not rewrite f64 * 0.0: {:?}",
                stats.records
            );
            let dag =
                extract_collective_amortized(&eg, mul, &model, KernelHints::default()).unwrap();
            assert!(matches!(dag.nodes[dag.root_index].op, PhaseOp::Mul));
        }

        // Case 2: #fast_math DOES turn f64 * 0.0 -> 0.0 AND a * b + c -> fma(a, b, c)
        {
            let mut eg = EGraph::new();
            let x = var(&mut eg, "x", ValueType::Float(64));
            let z = f64_c(&mut eg, 0.0, true);
            let mul = eg.add(
                ENode::new(PhaseOp::Mul, vec![x, z], ValueType::Float(64)).with_fast_math(true),
            );
            let stats = saturate(&mut eg, &rules, SaturationConfig::default());
            assert!(stats.records.iter().any(|r| r.detail.contains("x * 0.0")));
            let dag =
                extract_collective_amortized(&eg, mul, &model, KernelHints::default()).unwrap();
            assert!(matches!(
                dag.nodes[dag.root_index].op,
                PhaseOp::ConstFloat { .. }
            ));
        }

        // Case 3: Inside `par reduce` (fast_math == false, in_par_reduce == true):
        //   - `f64 * 0.0 -> 0.0` MUST NOT fire!
        //   - `a * b + c -> fma(a, b, c)` and `(a + b) + c -> a + (b + c)` MUST fire!
        {
            let mut eg = EGraph::new();
            let a = var(&mut eg, "a", ValueType::Float(64));
            let b = var(&mut eg, "b", ValueType::Float(64));
            let c = var(&mut eg, "c", ValueType::Float(64));
            let z = f64_c(&mut eg, 0.0, false);

            let mul0 = eg.add(
                ENode::new(PhaseOp::Mul, vec![a, z], ValueType::Float(64)).with_par_reduce(true),
            );
            let ab = eg.add(
                ENode::new(PhaseOp::Mul, vec![a, b], ValueType::Float(64)).with_par_reduce(true),
            );
            let fma_expr = eg.add(
                ENode::new(PhaseOp::Add, vec![ab, c], ValueType::Float(64)).with_par_reduce(true),
            );
            let ab_add = eg.add(
                ENode::new(PhaseOp::Add, vec![a, b], ValueType::Float(64)).with_par_reduce(true),
            );
            let reassoc_expr = eg.add(
                ENode::new(PhaseOp::Add, vec![ab_add, c], ValueType::Float(64))
                    .with_par_reduce(true),
            );

            let stats = saturate(&mut eg, &rules, SaturationConfig::default());
            assert!(
                !stats.records.iter().any(|r| r.detail.contains("0.0")),
                "par reduce without #fast_math must not drop f64 * 0.0"
            );
            assert!(
                stats.records.iter().any(|r| r.rule_name == "fma_fusion"),
                "par reduce must permit FMA fusion"
            );
            assert!(
                stats
                    .records
                    .iter()
                    .any(|r| r.rule_name == "associative_reassoc"),
                "par reduce must permit associative reassociation"
            );

            let dag_mul0 =
                extract_collective_amortized(&eg, mul0, &model, KernelHints::default()).unwrap();
            assert!(matches!(
                dag_mul0.nodes[dag_mul0.root_index].op,
                PhaseOp::Mul
            ));

            let dag_fma =
                extract_collective_amortized(&eg, fma_expr, &model, KernelHints::default()).unwrap();
            assert!(matches!(dag_fma.nodes[dag_fma.root_index].op, PhaseOp::Fma));

            let re_cls = eg.class(reassoc_expr).unwrap();
            assert!(re_cls.nodes.len() >= 2, "associative reassociation must populate equivalence class");
        }

        // Case 4: Integer-only identities & strength reduction (unsigned div vs signed div)
        {
            let mut eg = EGraph::new();
            let xi = var(
                &mut eg,
                "xi",
                ValueType::Int {
                    signed: true,
                    bits: 64,
                },
            );
            let xu = var(
                &mut eg,
                "xu",
                ValueType::Int {
                    signed: false,
                    bits: 64,
                },
            );
            let eight_s = int_c(&mut eg, 8, true, 64);
            let eight_u = int_c(&mut eg, 8, false, 64);
            let zero_s = int_c(&mut eg, 0, true, 64);

            let mul_zero = eg.add(ENode::new(
                PhaseOp::Mul,
                vec![xi, zero_s],
                ValueType::Int {
                    signed: true,
                    bits: 64,
                },
            ));
            let sdiv = eg.add(ENode::new(
                PhaseOp::Div,
                vec![xi, eight_s],
                ValueType::Int {
                    signed: true,
                    bits: 64,
                },
            ));
            let udiv = eg.add(ENode::new(
                PhaseOp::Div,
                vec![xu, eight_u],
                ValueType::Int {
                    signed: false,
                    bits: 64,
                },
            ));

            saturate(&mut eg, &rules, SaturationConfig::default());

            let d_zero =
                extract_collective_amortized(&eg, mul_zero, &model, KernelHints::default()).unwrap();
            assert!(matches!(
                d_zero.nodes[d_zero.root_index].op,
                PhaseOp::ConstInt { value: 0, .. }
            ));

            // Signed div by 8 must NOT be turned into logical shift right
            let d_sdiv =
                extract_collective_amortized(&eg, sdiv, &model, KernelHints::default()).unwrap();
            assert!(matches!(d_sdiv.nodes[d_sdiv.root_index].op, PhaseOp::Div));

            // Unsigned div by 8 MUST strengthen-reduce to `Shr(_, 3)`
            let d_udiv =
                extract_collective_amortized(&eg, udiv, &model, KernelHints::default()).unwrap();
            assert!(matches!(d_udiv.nodes[d_udiv.root_index].op, PhaseOp::Shr));
        }
    }

    /// Requirement 4(c): `EffectMask` barriers (`MEM_WRITE`, `QUANTUM_*`, `FFI_CALL`, `PARALLEL_FORK`)
    /// are preserved, never eliminated by `x * 0 -> 0` or `x - x -> 0`, and never merged across barriers.
    #[test]
    fn test_effect_mask_barriers_preserved() {
        let model = HardwareCostModel::m5_pro();
        let rules = default_sound_rewrites();
        let mut eg = EGraph::new();

        let ty_i64 = ValueType::Int {
            signed: true,
            bits: 64,
        };
        let zero = int_c(&mut eg, 0, true, 64);

        let ffi_call = eg.add(
            ENode::new(PhaseOp::Call { name: "ext_side_effect".into() }, vec![], ty_i64)
                .with_effect(EffectMask::FFI_CALL_MASK)
                .with_hir_node(NodeId(10)),
        );
        let ffi_call_2 = eg.add(
            ENode::new(PhaseOp::Call { name: "ext_side_effect".into() }, vec![], ty_i64)
                .with_effect(EffectMask::FFI_CALL_MASK)
                .with_hir_node(NodeId(11)),
        );
        // Two identical FFI barrier calls must NOT be deduplicated by hashconsing!
        assert_ne!(eg.find(ffi_call), eg.find(ffi_call_2));

        // Multiplying an FFI barrier by 0 must NOT drop the FFI barrier!
        let mul_barrier_zero = eg.add(ENode::new(PhaseOp::Mul, vec![ffi_call, zero], ty_i64));
        // Subtracting an FFI barrier from itself must NOT fold to 0!
        let sub_barrier_self = eg.add(ENode::new(PhaseOp::Sub, vec![ffi_call, ffi_call], ty_i64));

        // Quantum unitary + measure barriers must stay distinct and ordered
        let q_h = eg.add(
            ENode::new(
                PhaseOp::Barrier {
                    effect_mask: effect::QUANTUM_UNITARY,
                    label: "h".into(),
                },
                vec![],
                ValueType::Unit,
            )
            .with_effect(EffectMask::QUANTUM_UNITARY_MASK),
        );
        let q_m = eg.add(
            ENode::new(
                PhaseOp::Barrier {
                    effect_mask: effect::QUANTUM_MEASURE,
                    label: "measure".into(),
                },
                vec![q_h],
                ValueType::Bool,
            )
            .with_effect(EffectMask::QUANTUM_MEASURE_MASK),
        );
        let (_, merged_barriers) = eg.union_sound(q_h, q_m);
        assert!(
            !merged_barriers,
            "distinct effect barriers must never be unioned"
        );

        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(
            stats.records.is_empty(),
            "no algebraic deletion may discard barrier nodes: {:?}",
            stats.records
        );

        let dag_mul =
            extract_collective_amortized(&eg, mul_barrier_zero, &model, KernelHints::default())
                .unwrap();
        assert!(matches!(dag_mul.nodes[dag_mul.root_index].op, PhaseOp::Mul));

        let dag_sub =
            extract_collective_amortized(&eg, sub_barrier_self, &model, KernelHints::default())
                .unwrap();
        assert!(matches!(dag_sub.nodes[dag_sub.root_index].op, PhaseOp::Sub));
    }

    /// Requirement 4(d): `MatMul + Bias + ReLU` fuses into `FusedMatMulBiasRelu` and
    /// selects SME2 `32x32` `FMOPA` under the calibrated Apple M5 Pro cost model.
    #[test]
    fn test_matmul_bias_relu_fuses_and_selects_sme2_fmopa_on_m5_pro() {
        let model = HardwareCostModel::m5_pro();
        assert_eq!(model.cache_line, 128);
        assert_eq!(model.l1d_super, 128 * 1024);
        assert_eq!(model.l1d_perf, 64 * 1024);
        assert_eq!(model.l2_clusters, 3);
        assert_eq!(model.sme2_svl_bytes, 64);
        assert!((model.dram_gbps - 232.0).abs() < 1e-9);

        let tensor_ty = ValueType::Tensor {
            elem_bits: 32,
            is_float: true,
            rank: 2,
        };
        let mut eg = EGraph::new();
        let a = var(&mut eg, "A", tensor_ty);
        let b = var(&mut eg, "B", tensor_ty);
        let bias = var(&mut eg, "bias", tensor_ty);

        let mm = eg.add(
            ENode::new(PhaseOp::MatMul, vec![a, b], tensor_ty)
                .with_fast_math(true)
                .with_shape_hint(Some((512, 512, 512)))
                .with_tile_hint(Some((32, 32))),
        );
        let add_bias = eg.add(ENode::new(PhaseOp::Add, vec![mm, bias], tensor_ty).with_fast_math(true));
        let relu = eg.add(ENode::new(PhaseOp::Relu, vec![add_bias], tensor_ty).with_fast_math(true));

        let pre = extract_greedy_tree(&eg, relu, &model, KernelHints::default()).unwrap();
        let rules = default_sound_rewrites();
        let stats = saturate(&mut eg, &rules, SaturationConfig::default());
        assert!(
            stats
                .records
                .iter()
                .any(|r| r.rule_name == "matmul_bias_relu_fusion")
        );

        // Strict IEEE-754 (fast_math == false) must NEVER fuse MatMul+Bias+ReLU!
        {
            let mut strict_eg = EGraph::new();
            let sa = var(&mut strict_eg, "A", tensor_ty);
            let sb = var(&mut strict_eg, "B", tensor_ty);
            let sbias = var(&mut strict_eg, "bias", tensor_ty);
            let smm = strict_eg.add(
                ENode::new(PhaseOp::MatMul, vec![sa, sb], tensor_ty)
                    .with_shape_hint(Some((512, 512, 512))),
            );
            let sadd = strict_eg.add(ENode::new(PhaseOp::Add, vec![smm, sbias], tensor_ty));
            let _srelu = strict_eg.add(ENode::new(PhaseOp::Relu, vec![sadd], tensor_ty));
            let sstats = saturate(&mut strict_eg, &rules, SaturationConfig::default());
            assert!(
                !sstats
                    .records
                    .iter()
                    .any(|r| r.rule_name == "matmul_bias_relu_fusion"),
                "strict IEEE-754 MatMul+Bias+ReLU must not fuse without fast_math"
            );
        }

        let post = extract_collective_amortized(&eg, relu, &model, KernelHints::default()).unwrap();
        assert!(post.acyclic_verified);
        assert!(
            post.total_cost < pre.total_cost,
            "fused cost {} must beat unfused cost {}",
            post.total_cost,
            pre.total_cost
        );
        let root_node = &post.nodes[post.root_index];
        assert_eq!(root_node.op, PhaseOp::FusedMatMulBiasRelu);
        assert_eq!(root_node.target, ExecutionTarget::Sme2Fmopa32x32);

        // Verify Metal 4 crossover for huge #gpu workload
        let huge_gpu_hints = KernelHints {
            gpu_attr: true,
            shape: Some((4096, 4096, 4096)),
            ..Default::default()
        };
        assert_eq!(
            model.select_target(&PhaseOp::FusedMatMulBiasRelu, &huge_gpu_hints),
            ExecutionTarget::Metal4Gpu
        );
    }

    /// Requirement 4(e): `optimize_hir` runs cleanly on real Phase AST + TypedHir programs.
    #[test]
    fn test_optimize_hir_on_real_phase_programs() {
        let model = HardwareCostModel::m5_pro();

        // 1. Test real side-by-side 01_parallel_reduce + 02_matmul_tile + 04_mps_autodiff + 05_vqe_hybrid
        let real_programs = [
            include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph"),
            include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph"),
            include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph"),
            include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph"),
        ];

        for src in real_programs {
            let tokens = phase_lexer::tokenize(0, src).expect("lex real phase program");
            let prog = phase_parser::parse_program(&tokens).expect("parse real phase program");
            let mut hir = phase_hir::check_program(&prog).expect("typecheck real phase program");
            let report = optimize_hir(&prog, &mut hir, &model);
            assert!(report.all_acyclic);
            assert!(!report.functions.is_empty());
        }

        // 2. Test end-to-end Phase program combining:
        //    - MatMul + Bias + ReLU fusion -> SME2 FMOPA
        //    - par reduce with FMA + associative reassociation (without #fast_math)
        //    - strict IEEE-754 function (preserving f64 * 0.0)
        //    - #fast_math function (folding f64 * 0.0 -> 0.0)
        //    - integer identity & strength reduction
        let ml_and_math_src = r#"
fn relu(x: tensor<f32>[64, 64]) -> tensor<f32>[64, 64] {
  x
}

#fast_math
#tile(32, 32)
pub fn mlp_layer(
  a: &tensor<f32>[64, 64],
  b: &tensor<f32>[64, 64],
  bias: &tensor<f32>[64, 64],
) -> tensor<f32>[64, 64] {
  region r {
    let m = a @ b
    let z = m + bias
    relu(z)
  }
}

#tile(32, 32)
pub fn strict_mlp_layer(
  a: &tensor<f32>[64, 64],
  b: &tensor<f32>[64, 64],
  bias: &tensor<f32>[64, 64],
) -> tensor<f32>[64, 64] {
  region r {
    let m = a @ b
    let z = m + bias
    relu(z)
  }
}

pub fn par_fma_dot(a: &[f64], b: &[f64], c: &[f64]) -> f64
  requires a.len == b.len && b.len == c.len
{
  par reduce(+, 0.0) for i in 0..a.len {
    a[i] * b[i] + c[i]
  }
}

pub fn strict_ieee_mul_zero(x: f64) -> f64 {
  x * 0.0
}

#fast_math
pub fn fast_mul_zero(x: f64) -> f64 {
  x * 0.0
}

pub fn int_strength(x: usize) -> usize {
  (x * 8) + 0
}
"#;
        let tokens = phase_lexer::tokenize(1, ml_and_math_src).expect("lex test program");
        let mut prog = phase_parser::parse_program(&tokens).expect("parse test program");
        let mut hir = phase_hir::check_program(&prog).expect("typecheck test program");
        // Remove the stub `fn relu` item so `relu(z)` models a true builtin intrinsic
        // (user-defined `fn relu` is tested separately for non-hijacking).
        prog.items.retain(|item| !matches!(&item.body, phase_ast::ItemBody::Fn(f) if f.sig.name == "relu"));

        let report = optimize_hir(&prog, &mut hir, &model);
        assert!(report.all_acyclic);
        assert!(report.total_cost_delta > 0);
        assert!(
            report
                .plan
                .fused_kernels
                .iter()
                .any(|k| k.fn_name == "mlp_layer"
                    && k.kind == FusedKernelKind::MatMulBiasRelu
                    && k.target == ExecutionTarget::Sme2Fmopa32x32),
            "mlp_layer must fuse MatMul+Bias+Relu and target SME2 FMOPA: {:?}",
            report.plan.fused_kernels
        );
        assert!(
            !report
                .plan
                .fused_kernels
                .iter()
                .any(|k| k.fn_name == "strict_mlp_layer"
                    && k.kind == FusedKernelKind::MatMulBiasRelu),
            "strict_mlp_layer (no #fast_math) must NOT fuse MatMul+Bias+Relu: {:?}",
            report.plan.fused_kernels
        );
        assert!(
            report
                .plan
                .par_reduce_plans
                .iter()
                .any(|p| p.fn_name == "par_fma_dot" && p.allows_fma_and_reassoc && !p.fast_math)
        );
        assert!(
            report
                .plan
                .fused_kernels
                .iter()
                .any(|k| k.fn_name == "par_fma_dot" && k.kind == FusedKernelKind::ParReduceFma)
        );

        let strict_fn = report
            .functions
            .iter()
            .find(|f| f.name == "strict_ieee_mul_zero")
            .unwrap();
        assert!(
            strict_fn.rewrites.is_empty(),
            "strict IEEE-754 fn must have zero rewrites on x * 0.0"
        );

        let fast_fn = report
            .functions
            .iter()
            .find(|f| f.name == "fast_mul_zero")
            .unwrap();
        assert!(
            fast_fn
                .rewrites
                .iter()
                .any(|r| r.rule_name == "fast_math_float_identity")
        );

        let int_fn = report
            .functions
            .iter()
            .find(|f| f.name == "int_strength")
            .unwrap();
        assert!(
            int_fn
                .rewrites
                .iter()
                .any(|r| r.rule_name == "int_strength_reduction")
        );
        assert!(
            int_fn
                .rewrites
                .iter()
                .any(|r| r.rule_name == "int_algebraic_identity")
        );
    }

    fn build_frustrated_regime_diamond(seed: u64, n_hubs: usize, n_outputs: usize) -> (EGraph, EClassId) {
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
            fn range(&mut self, lo: u64, hi: u64) -> u64 {
                lo + (self.next_u64() % (hi - lo))
            }
        }
        let mut rng = Rng(seed);

        let n_leaves = 8usize;
        let mut raw: Vec<Vec<ENode>> = Vec::new();
        for _ in 0..n_leaves {
            raw.push(vec![ENode::synthetic_with_regime(1, vec![], HwRegime::Neutral)]);
        }

        let winner_r = (rng.next_u64() as usize) % 3;
        let ctx_start = raw.len();
        for r in 0..3 {
            let l0 = EClassId((rng.next_u64() as usize % n_leaves) as u32);
            let setup_cost = if r == winner_r { rng.range(70, 95) } else { rng.range(115, 150) };
            raw.push(vec![ENode::synthetic_with_regime(
                setup_cost,
                vec![l0],
                ACCEL_REGIMES[r],
            )]);
        }

        let mut hubs = [Vec::new(), Vec::new(), Vec::new()];
        for r in 0..3 {
            for _ in 0..n_hubs {
                let id = raw.len();
                let l0 = EClassId((rng.next_u64() as usize % n_leaves) as u32);
                let h_cost = if r == winner_r { rng.range(18, 28) } else { rng.range(24, 36) };
                raw.push(vec![
                    ENode::synthetic_with_regime(h_cost + 38, vec![l0], HwRegime::Scalar),
                    ENode::synthetic_with_regime(
                        h_cost,
                        vec![EClassId((ctx_start + r) as u32), l0],
                        ACCEL_REGIMES[r],
                    ),
                ]);
                hubs[r].push(id);
            }
        }

        let out_start = raw.len();
        for oi in 0..n_outputs {
            let l0 = EClassId((rng.next_u64() as usize % n_leaves) as u32);
            let l1 = EClassId((rng.next_u64() as usize % n_leaves) as u32);
            let mut nodes = vec![ENode::synthetic_with_regime(
                rng.range(18, 26),
                vec![l0, l1],
                HwRegime::Scalar,
            )];
            for r in 0..3 {
                let h = EClassId(hubs[r][oi % n_hubs] as u32);
                let poison = (rng.next_u64() % 100) < 20;
                let ad = if poison {
                    rng.range(52, 78)
                } else if r == winner_r {
                    rng.range(2, 5)
                } else {
                    rng.range(3, 7)
                };
                nodes.push(ENode::synthetic_with_regime(ad, vec![h], ACCEL_REGIMES[r]));
            }
            raw.push(nodes);
        }

        let root_children: Vec<EClassId> = (out_start..(out_start + n_outputs))
            .map(|i| EClassId(i as u32))
            .collect();
        let root_idx = raw.len();
        raw.push(vec![ENode::synthetic_with_regime(
            1,
            root_children,
            HwRegime::Neutral,
        )]);

        // Inject self-cycles + 2-cycles so acyclicity is stressed too
        for c in (ctx_start..root_idx).step_by(4) {
            raw[c].push(ENode::synthetic_with_regime(
                1,
                vec![EClassId(c as u32)],
                HwRegime::Neutral,
            ));
        }
        (EGraph::from_raw_classes(raw), EClassId(root_idx as u32))
    }

    fn permute_egraph_regimes(eg: &EGraph, perm: [HwRegime; 3]) -> EGraph {
        let canon = eg.canonical_classes();
        let raw: Vec<Vec<ENode>> = canon
            .into_iter()
            .map(|(_, cls)| {
                cls.nodes
                    .iter()
                    .map(|nd| {
                        let mut c = nd.clone();
                        if let Some(r) = c.regime_override {
                            c.regime_override = Some(r.permute_accel(perm));
                        }
                        c
                    })
                    .collect()
            })
            .collect();
        EGraph::from_raw_classes(raw)
    }

    /// V2.3 Wave 2A: Verify exact structural S_3 permutation invariance (spread == 0 across
    /// all 6 permutations of {Sme2, Metal4, NeonSoa}) for both raw & polished 0-Trig Real TN-BP
    /// AND Hybrid extraction, thanks to per-regime RNG seed resets and canonical tie-breaking.
    #[test]
    fn test_v23_real_tnbp_exact_s3_permutation_invariance() {
        let model = HardwareCostModel::m5_pro();
        let perms: [[HwRegime; 3]; 6] = [
            [HwRegime::Sme2, HwRegime::Metal4, HwRegime::NeonSoa],
            [HwRegime::Sme2, HwRegime::NeonSoa, HwRegime::Metal4],
            [HwRegime::Metal4, HwRegime::Sme2, HwRegime::NeonSoa],
            [HwRegime::Metal4, HwRegime::NeonSoa, HwRegime::Sme2],
            [HwRegime::NeonSoa, HwRegime::Sme2, HwRegime::Metal4],
            [HwRegime::NeonSoa, HwRegime::Metal4, HwRegime::Sme2],
        ];

        for seed in [101u64, 202, 303, 404, 505] {
            let (base_eg, root) = build_frustrated_regime_diamond(seed, 5, 36);
            let mut raw_costs = Vec::new();
            let mut full_costs = Vec::new();
            let mut hybrid_costs = Vec::new();

            for &perm in &perms {
                let peg = permute_egraph_regimes(&base_eg, perm);
                let raw = extract_real_tnbp(&peg, root, &model, KernelHints::default(), false, 0xCAFE)
                    .unwrap();
                let full = extract_real_tnbp(&peg, root, &model, KernelHints::default(), true, 0xCAFE)
                    .unwrap();
                let hyb = extract_collective_amortized(&peg, root, &model, KernelHints::default())
                    .unwrap();
                assert!(raw.acyclic_verified && raw.verify_acyclic());
                assert!(full.acyclic_verified && full.verify_acyclic());
                assert!(hyb.acyclic_verified && hyb.verify_acyclic());
                raw_costs.push(raw.total_cost);
                full_costs.push(full.total_cost);
                hybrid_costs.push(hyb.total_cost);
            }

            assert_eq!(
                raw_costs.iter().min(),
                raw_costs.iter().max(),
                "raw 0-Trig Real TN-BP must be exact S_3 invariant (seed={seed}): {raw_costs:?}"
            );
            assert_eq!(
                full_costs.iter().min(),
                full_costs.iter().max(),
                "polished 0-Trig Real TN-BP must be exact S_3 invariant (seed={seed}): {full_costs:?}"
            );
            assert_eq!(
                hybrid_costs.iter().min(),
                hybrid_costs.iter().max(),
                "hybrid R3 + Real TN-BP must be exact S_3 invariant (seed={seed}): {hybrid_costs:?}"
            );
        }
    }

    /// V2.3 Wave 2A: Verify Hybrid R3 + 0-Trig Real TN-BP + early-exit polish_dag_fair
    /// strictly beats R3-only on frustrated 3-regime diamond e-graphs while never regressing.
    #[test]
    fn test_v23_hybrid_real_tnbp_beats_r3_on_frustrated_multiregime() {
        let model = HardwareCostModel::m5_pro();
        let mut r3_sum = 0u64;
        let mut hyb_sum = 0u64;
        let mut wins = 0usize;

        for seed in 1000u64..1012u64 {
            let (eg, root) = build_frustrated_regime_diamond(seed, 6, 48);
            let r3 = extract_r3_collective_only(&eg, root, &model, KernelHints::default()).unwrap();
            let hyb = extract_collective_amortized(&eg, root, &model, KernelHints::default()).unwrap();
            assert!(hyb.acyclic_verified && hyb.verify_acyclic());
            assert!(
                hyb.total_cost <= r3.total_cost,
                "hybrid must never regress vs R3 (seed={seed}): hyb={} > r3={}",
                hyb.total_cost,
                r3.total_cost
            );
            if hyb.total_cost < r3.total_cost {
                wins += 1;
            }
            r3_sum += r3.total_cost;
            hyb_sum += hyb.total_cost;
        }
        assert!(
            wins >= 6 && hyb_sum < r3_sum,
            "Hybrid Real TN-BP should decisively beat R3 on frustrated multi-regime diamonds: wins={wins}/12, r3_sum={r3_sum}, hyb_sum={hyb_sum}"
        );
    }
}
