use std::time::Instant;

use phase_egraph::{
    EClassId, EGraph, ENode, HardwareCostModel, KernelHints, PhaseOp, SaturationConfig, ValueType,
    default_sound_rewrites, extract_collective_amortized, saturate,
};

fn build_representative_workload() -> (EGraph, EClassId) {
    let mut eg = EGraph::new();
    let ity = ValueType::Int {
        signed: true,
        bits: 64,
    };
    let uty = ValueType::Int {
        signed: false,
        bits: 64,
    };
    let fty = ValueType::Float(64);

    let zero_i = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 0,
            signed: true,
            bits: 64,
        },
        vec![],
        ity,
    ));
    let one_i = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 1,
            signed: true,
            bits: 64,
        },
        vec![],
        ity,
    ));
    let two_i = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 2,
            signed: true,
            bits: 64,
        },
        vec![],
        ity,
    ));
    let three_i = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 3,
            signed: true,
            bits: 64,
        },
        vec![],
        ity,
    ));
    let five_i = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 5,
            signed: true,
            bits: 64,
        },
        vec![],
        ity,
    ));
    let eight_u = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 8,
            signed: false,
            bits: 64,
        },
        vec![],
        uty,
    ));
    let sixty_four_u = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 64,
            signed: false,
            bits: 64,
        },
        vec![],
        uty,
    ));
    let k13_u = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 13,
            signed: false,
            bits: 64,
        },
        vec![],
        uty,
    ));
    let k51_u = eg.add(ENode::new(
        PhaseOp::ConstInt {
            value: 51,
            signed: false,
            bits: 64,
        },
        vec![],
        uty,
    ));
    let f8 = eg.add(
        ENode::new(
            PhaseOp::ConstFloat {
                bits: 8.0f64.to_bits(),
                width: 64,
            },
            vec![],
            fty,
        )
        .with_fast_math(true),
    );
    let f0 = eg.add(
        ENode::new(
            PhaseOp::ConstFloat {
                bits: 0.0f64.to_bits(),
                width: 64,
            },
            vec![],
            fty,
        )
        .with_fast_math(true),
    );
    let f1 = eg.add(
        ENode::new(
            PhaseOp::ConstFloat {
                bits: 1.0f64.to_bits(),
                width: 64,
            },
            vec![],
            fty,
        )
        .with_fast_math(true),
    );

    let mut roots = Vec::with_capacity(64);
    for idx in 0..24 {
        let x = eg.add(ENode::new(PhaseOp::Var(format!("x_{idx}")), vec![], ity));
        let y = eg.add(ENode::new(PhaseOp::Var(format!("y_{idx}")), vec![], ity));
        let z = eg.add(ENode::new(PhaseOp::Var(format!("z_{idx}")), vec![], ity));

        // Algebraic chain: ((x * 1 + 0) + (y - y)) + (x * 3 + x * 5) + ((x + y) + z)
        let xm1 = eg.add(ENode::new(PhaseOp::Mul, vec![x, one_i], ity));
        let xm1p0 = eg.add(ENode::new(PhaseOp::Add, vec![xm1, zero_i], ity));
        let ymy = eg.add(ENode::new(PhaseOp::Sub, vec![y, y], ity));
        let t1 = eg.add(ENode::new(PhaseOp::Add, vec![xm1p0, ymy], ity));

        let x3 = eg.add(ENode::new(PhaseOp::Mul, vec![x, three_i], ity));
        let x5 = eg.add(ENode::new(PhaseOp::Mul, vec![x, five_i], ity));
        let fac = eg.add(ENode::new(PhaseOp::Add, vec![x3, x5], ity));

        let xy = eg.add(ENode::new(PhaseOp::Add, vec![x, y], ity));
        let xyz = eg.add(ENode::new(PhaseOp::Add, vec![xy, z], ity));
        let x2 = eg.add(ENode::new(PhaseOp::Mul, vec![x, two_i], ity));
        let s1 = eg.add(ENode::new(PhaseOp::Add, vec![t1, fac], ity));
        let s2 = eg.add(ENode::new(PhaseOp::Add, vec![xyz, x2], ity));
        roots.push(eg.add(ENode::new(PhaseOp::Add, vec![s1, s2], ity)));

        // Unsigned bit-twiddling & strength reduction chain
        let ux = eg.add(ENode::new(PhaseOp::Var(format!("ux_{idx}")), vec![], uty));
        let uy = eg.add(ENode::new(PhaseOp::Var(format!("uy_{idx}")), vec![], uty));
        let udiv = eg.add(ENode::new(PhaseOp::Div, vec![ux, eight_u], uty));
        let urem = eg.add(ENode::new(PhaseOp::Rem, vec![ux, sixty_four_u], uty));
        let shl13 = eg.add(ENode::new(PhaseOp::Shl, vec![ux, k13_u], uty));
        let shr51 = eg.add(ENode::new(PhaseOp::Shr, vec![ux, k51_u], uty));
        let rot = eg.add(ENode::new(PhaseOp::BitOr, vec![shl13, shr51], uty));
        let uand = eg.add(ENode::new(PhaseOp::BitAnd, vec![ux, uy], uty));
        let uor = eg.add(ENode::new(PhaseOp::BitOr, vec![ux, uy], uty));
        let hdxor = eg.add(ENode::new(PhaseOp::Sub, vec![uor, uand], uty));
        let b1 = eg.add(ENode::new(PhaseOp::BitXor, vec![udiv, urem], uty));
        let b2 = eg.add(ENode::new(PhaseOp::BitXor, vec![rot, hdxor], uty));
        roots.push(eg.add(ENode::new(PhaseOp::BitXor, vec![b1, b2], uty)));

        // Fast-math FMA + reciprocal chain
        let fa = eg.add(ENode::new(PhaseOp::Var(format!("fa_{idx}")), vec![], fty).with_fast_math(true));
        let fb = eg.add(ENode::new(PhaseOp::Var(format!("fb_{idx}")), vec![], fty).with_fast_math(true));
        let fc = eg.add(ENode::new(PhaseOp::Var(format!("fc_{idx}")), vec![], fty).with_fast_math(true));
        let fmul = eg.add(ENode::new(PhaseOp::Mul, vec![fa, fb], fty).with_fast_math(true));
        let fadd = eg.add(ENode::new(PhaseOp::Add, vec![fmul, fc], fty).with_fast_math(true));
        let fdiv = eg.add(ENode::new(PhaseOp::Div, vec![fadd, f8], fty).with_fast_math(true));
        let fnoop = eg.add(ENode::new(PhaseOp::Mul, vec![fdiv, f1], fty).with_fast_math(true));
        let fnoop2 = eg.add(ENode::new(PhaseOp::Add, vec![fnoop, f0], fty).with_fast_math(true));
        roots.push(fnoop2);
    }

    let root = eg.add(ENode::new(PhaseOp::RootList, roots, ValueType::Unit));
    (eg, root)
}

#[test]
fn bench_representative_saturation_and_extraction_5run_median() {
    let model = HardwareCostModel::m5_pro();
    let rules = default_sound_rewrites();
    let cfg = SaturationConfig::default();

    // Warmup
    {
        let (mut eg, root) = build_representative_workload();
        let _ = saturate(&mut eg, &rules, cfg);
        let dag = extract_collective_amortized(&eg, root, &model, KernelHints::default()).unwrap();
        assert!(dag.acyclic_verified);
    }

    const RUNS: usize = 5;
    const ITERS_PER_RUN: usize = 5;
    let mut run_us = Vec::with_capacity(RUNS);
    let mut final_cost = 0u64;
    let mut final_nodes = 0usize;
    let mut final_iters = 0usize;

    for _ in 0..RUNS {
        let t0 = Instant::now();
        for _ in 0..ITERS_PER_RUN {
            let (mut eg, root) = build_representative_workload();
            let stats = saturate(&mut eg, &rules, cfg);
            let dag = extract_collective_amortized(&eg, root, &model, KernelHints::default()).unwrap();
            assert!(dag.acyclic_verified);
            final_cost = dag.total_cost;
            final_nodes = eg.total_nodes();
            final_iters = stats.iterations;
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (ITERS_PER_RUN as f64);
        run_us.push(elapsed_us);
    }

    run_us.sort_by(|a, b| a.total_cmp(b));
    let median_us = run_us[RUNS / 2];
    eprintln!(
        "BENCH_5RUN_US: runs={:?} median_us={:.2} median_ms={:.3} final_cost={} final_nodes={} iters={}",
        run_us.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>(),
        median_us,
        median_us / 1000.0,
        final_cost,
        final_nodes,
        final_iters
    );
}

