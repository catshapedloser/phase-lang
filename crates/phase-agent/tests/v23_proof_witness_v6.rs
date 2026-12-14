use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::Instant;

use phase_agent::verify::witness_v6::*;
use phase_ast::NodeId;
use phase_egraph::ExecutionTarget;

fn make_fast_ctx() -> TrustedHirContext {
    TrustedHirContext {
        contract: FpContract::FastMath,
        env: TrustedVarEnvV6 {
            reassigned_vars: BTreeSet::from(["mut_x".into(), "mut_slice".into(), "mut_n".into()]),
            var_int_bounds: BTreeMap::from([
                ("bounded_x".into(), (-1000, 1000)),
                ("idx_ok".into(), (0, 20)),
                ("idx_sym".into(), (0, i64::MAX as i128)),
                ("idx_neg".into(), (-5, 20)),
                ("mut_x".into(), (0, 5)),
            ]),
            slice_min_lens: BTreeMap::from([("safe_a".into(), 64), ("mut_slice".into(), 64)]),
            slice_len_vars: BTreeMap::from([
                ("sym_buf".into(), "n".into()),
                ("mut_len_buf".into(), "mut_n".into()),
            ]),
            var_lt_vars: BTreeSet::from([
                ("idx_sym".into(), "n".into()),
                ("idx_neg".into(), "n".into()),
                ("idx_sym".into(), "mut_n".into()),
            ]),
        },
    }
}

fn build_bv_bmopa_1bit_int8() -> (BvArena, BvId, BvId, BvId, Vec<Vec<i128>>) {
    let mut a = BvArena::new();
    let wb = a.push(BvOp::Input(0));
    let x = a.push(BvOp::Input(1));
    let c1 = a.push(BvOp::Const(1));
    let c2 = a.push(BvOp::Const(2));
    let tw = a.push(BvOp::Mul(c2, wb));
    let w = a.push(BvOp::Sub(tw, c1));
    let lhs = a.push(BvOp::Mul(x, w));

    let mut acc = a.push(BvOp::Sub(c1, wb));
    for k in 0..7u8 {
        let bk = a.push(BvOp::BitExtract(x, k));
        let xn = a.push(BvOp::XnorBit(wb, bk));
        let sk = a.push(BvOp::Const(k as i128));
        let term = a.push(BvOp::Shl(xn, sk));
        acc = a.push(BvOp::Add(acc, term));
    }
    let b7 = a.push(BvOp::BitExtract(x, 7));
    let xn7 = a.push(BvOp::XnorBit(wb, b7));
    let s7 = a.push(BvOp::Const(7));
    let term7 = a.push(BvOp::Shl(xn7, s7));
    let rhs = a.push(BvOp::Sub(acc, term7));
    (a, lhs, rhs, rhs, vec![vec![0, 1], (-128..=127).collect()])
}

fn build_bv_bmopa_ternary(
    x_lo: i128,
    x_hi: i128,
    x_bits: u8,
    include_bias: bool,
) -> (BvArena, BvId, BvId, BvId, Vec<Vec<i128>>) {
    let mut a = BvArena::new();
    let w = a.push(BvOp::Input(0));
    let x = a.push(BvOp::Input(1));
    let c1 = a.push(BvOp::Const(1));
    let cm1 = a.push(BvOp::Const(-1));
    let c0 = a.push(BvOp::Const(0));
    let wp = a.push(BvOp::Eq(w, c1));
    let wn = a.push(BvOp::Eq(w, cm1));
    let lhs = a.push(BvOp::Mul(x, w));

    let mut acc = if include_bias {
        a.push(BvOp::Sub(c0, w))
    } else {
        c0
    };
    for k in 0..(x_bits - 1) {
        let bk = a.push(BvOp::BitExtract(x, k));
        let xp = a.push(BvOp::XnorBit(wp, bk));
        let xn = a.push(BvOp::XnorBit(wn, bk));
        let diff = a.push(BvOp::Sub(xp, xn));
        let sk = a.push(BvOp::Const(k as i128));
        let term = a.push(BvOp::Shl(diff, sk));
        acc = a.push(BvOp::Add(acc, term));
    }
    let msb = x_bits - 1;
    let bmsb = a.push(BvOp::BitExtract(x, msb));
    let xp = a.push(BvOp::XnorBit(wp, bmsb));
    let xn = a.push(BvOp::XnorBit(wn, bmsb));
    let diff = a.push(BvOp::Sub(xp, xn));
    let sm = a.push(BvOp::Const(msb as i128));
    let term = a.push(BvOp::Shl(diff, sm));
    let acc_lane = a.push(BvOp::Sub(acc, term));
    let rhs = a.push(BvOp::AShr(acc_lane, c1));
    (
        a,
        lhs,
        rhs,
        acc_lane,
        vec![vec![-1, 0, 1], (x_lo..=x_hi).collect()],
    )
}

fn build_valid_ecs_arena(
    buf_names: [&str; 8],
) -> (ColdExprArena, ProofArena, ExprId, ExprId, ProofId) {
    let mut a = ColdExprArena::new();
    let f32t = ValueType::Float(32);
    let [px, py, pz, vx, vy, vz, mass, energy] = buf_names.map(|s| a.sym(s));
    let (dt, damping, gravity) = (
        a.var("dt", f32t),
        a.var("damping", f32t),
        a.var("gravity", f32t),
    );
    let v_px = a.intern_node(ArenaExpr { op: ExprOp::Var(px), ty: f32t }).unwrap();
    let v_py = a.intern_node(ArenaExpr { op: ExprOp::Var(py), ty: f32t }).unwrap();
    let v_pz = a.intern_node(ArenaExpr { op: ExprOp::Var(pz), ty: f32t }).unwrap();
    let v_vx = a.intern_node(ArenaExpr { op: ExprOp::Var(vx), ty: f32t }).unwrap();
    let v_vy = a.intern_node(ArenaExpr { op: ExprOp::Var(vy), ty: f32t }).unwrap();
    let v_vz = a.intern_node(ArenaExpr { op: ExprOp::Var(vz), ty: f32t }).unwrap();
    let v_m = a.intern_node(ArenaExpr { op: ExprOp::Var(mass), ty: f32t }).unwrap();

    let exp_vx = a.mul(v_vx, damping).unwrap();
    let g_dt = a.mul(gravity, dt).unwrap();
    let vy_g = a.add(v_vy, g_dt).unwrap();
    let exp_vy = a.mul(vy_g, damping).unwrap();
    let exp_vz = a.mul(v_vz, damping).unwrap();
    let vx_dt = a.mul(exp_vx, dt).unwrap();
    let vy_dt = a.mul(exp_vy, dt).unwrap();
    let vz_dt = a.mul(exp_vz, dt).unwrap();
    let exp_px = a.add(v_px, vx_dt).unwrap();
    let exp_py = a.add(v_py, vy_dt).unwrap();
    let exp_pz = a.add(v_pz, vz_dt).unwrap();
    let vx2 = a.mul(exp_vx, exp_vx).unwrap();
    let vy2 = a.mul(exp_vy, exp_vy).unwrap();
    let vz2 = a.mul(exp_vz, exp_vz).unwrap();
    let vxy2 = a.add(vx2, vy2).unwrap();
    let v2 = a.add(vxy2, vz2).unwrap();
    let half = a.f32_lit(0.5);
    let hm = a.mul(half, v_m).unwrap();
    let exp_e = a.mul(hm, v2).unwrap();

    let body = a
        .intern_node(ArenaExpr {
            op: ExprOp::EcsBody(Box::new(EcsBodyData {
                px_rhs: exp_px,
                py_rhs: exp_py,
                pz_rhs: exp_pz,
                vx_rhs: exp_vx,
                vy_rhs: exp_vy,
                vz_rhs: exp_vz,
                e_rhs: exp_e,
            })),
            ty: ValueType::Unit,
        })
        .unwrap();
    let spec_expr = ArenaExpr {
        op: ExprOp::EcsStepSpec(Box::new(EcsStepSpecData {
            px,
            py,
            pz,
            vx,
            vy,
            vz,
            mass,
            energy,
            dt,
            damping,
            gravity,
        })),
        ty: ValueType::Unit,
    };
    let mut prf = ProofArena::new();
    match a.intern_node(spec_expr.clone()) {
        Ok(sp) => {
            let root = prf.push(ProofNode::Axiom {
                rule: RuleId::LowerEcsStepExact,
                lhs: body,
                rhs: sp,
            });
            (a, prf, body, sp, root)
        }
        Err(_) => {
            let sp = a.push_raw_unvalidated(spec_expr);
            a.grow_intern_slots();
            let root = prf.push(ProofNode::Axiom {
                rule: RuleId::LowerEcsStepExact,
                lhs: body,
                rhs: sp,
            });
            (a, prf, body, sp, root)
        }
    }
}

fn build_scaled_integer_dag(
    n_leaves: usize,
) -> (ColdExprArena, TrustedVarEnvV6, ProofArena, ExprId, ExprId, ProofId) {
    let mut arena = ColdExprArena::new();
    let mut env = TrustedVarEnvV6::default();
    env.slice_min_lens.insert("arr".into(), 128);
    env.slice_len_vars.insert("sym_arr".into(), "n_len".into());
    let mut prf = ProofArena::new();
    let i64t = ValueType::Int { signed: true, bits: 64 };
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

#[test]
fn test_v23_sha256_hw_vs_sw_fips180_4_parity() {
    let long_msg: Vec<u8> = (0..5000u32).map(|i| (i * 31 + 7) as u8).collect();
    let cases: &[(&[u8], Option<&str>)] = &[
        (
            b"",
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        ),
        (
            b"abc",
            Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            Some("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
        ),
        (&long_msg, None),
    ];
    for &(msg, expected) in cases {
        let mut h_hw = Sha256::new();
        h_hw.update(msg);
        let d_hw = h_hw.finalize();
        let mut h_sw = Sha256::new_sw_only();
        h_sw.update(msg);
        let d_sw = h_sw.finalize();
        assert_eq!(d_hw, d_sw, "HW vs SW SHA-256 mismatch");
        if let Some(exp) = expected {
            let hex: String = d_hw.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(hex, exp);
        }
    }
    assert_eq!(std::mem::size_of::<ArenaExpr>(), 32);
}

#[test]
fn test_v23_proof_witness_v6_valid_suite_11_of_11() {
    let i64t = ValueType::Int { signed: true, bits: 64 };
    let u64t = ValueType::Int { signed: false, bits: 64 };
    let t2f32 = ValueType::Tensor { elem_bits: 32, is_float: true, rank: 2 };
    let t1f32 = ValueType::Tensor { elem_bits: 32, is_float: true, rank: 1 };
    let strict_ctx = TrustedHirContext {
        contract: FpContract::StrictIeee754,
        env: TrustedVarEnvV6::default(),
    };
    let fast_ctx = make_fast_ctx();

    // V1
    let h1 = HirExpr::BinOp {
        id: NodeId(5),
        op: "*",
        ty: i64t,
        lhs: Box::new(HirExpr::SliceIndex {
            id: NodeId(3),
            slice: "safe_a".into(),
            elem_ty: i64t,
            idx: Box::new(HirExpr::BinOp {
                id: NodeId(2),
                op: "+",
                ty: i64t,
                lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "idx_ok".into(), ty: i64t }),
                rhs: Box::new(HirExpr::IntLit { id: NodeId(6), value: 10, signed: true, bits: 64 }),
            }),
        }),
        rhs: Box::new(HirExpr::IntLit { id: NodeId(4), value: 0, signed: true, bits: 64 }),
    };
    verify_hir_egraph_opt(&h1, &fast_ctx, &EGraphNodeOpt::ConstInt { value: 0, signed: true, bits: 64 }).unwrap();

    // V2
    let h2 = HirExpr::BinOp {
        id: NodeId(4),
        op: "*",
        ty: i64t,
        lhs: Box::new(HirExpr::SliceIndex {
            id: NodeId(2),
            slice: "sym_buf".into(),
            elem_ty: i64t,
            idx: Box::new(HirExpr::Var { id: NodeId(1), name: "idx_sym".into(), ty: i64t }),
        }),
        rhs: Box::new(HirExpr::IntLit { id: NodeId(3), value: 0, signed: true, bits: 64 }),
    };
    verify_hir_egraph_opt(&h2, &fast_ctx, &EGraphNodeOpt::ConstInt { value: 0, signed: true, bits: 64 }).unwrap();

    // V3
    let h3 = HirExpr::BinOp {
        id: NodeId(3),
        op: "+",
        ty: i64t,
        lhs: Box::new(HirExpr::Call {
            id: NodeId(1),
            name: "pure_fn".into(),
            args: vec![],
            ty: i64t,
            effect_mask: effect_bits::PURE,
        }),
        rhs: Box::new(HirExpr::Var { id: NodeId(2), name: "bounded_x".into(), ty: i64t }),
    };
    verify_hir_egraph_opt(&h3, &strict_ctx, &EGraphNodeOpt::SwapCommutativeAdd).unwrap();

    // V4
    let h4 = HirExpr::MaxZero {
        id: NodeId(6),
        ty: t2f32,
        inner: Box::new(HirExpr::BiasAdd {
            id: NodeId(5),
            ty: t2f32,
            lhs: Box::new(HirExpr::BinOp {
                id: NodeId(3),
                op: "@",
                ty: t2f32,
                lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "A".into(), ty: t2f32 }),
                rhs: Box::new(HirExpr::Var { id: NodeId(2), name: "B".into(), ty: t2f32 }),
            }),
            rhs: Box::new(HirExpr::Var { id: NodeId(4), name: "bias_r1".into(), ty: t1f32 }),
        }),
    };
    verify_hir_egraph_opt(
        &h4,
        &fast_ctx,
        &EGraphNodeOpt::FusedMatMulBiasRelu {
            a: NodeId(1),
            b: NodeId(2),
            bias: NodeId(4),
            tile: Some((32, 32)),
            shape_hint: Some((512, 512, 512)),
            target: ExecutionTarget::Sme2Fmopa32x32,
        },
    )
    .unwrap();

    // V5
    let h5 = HirExpr::BinOp {
        id: NodeId(7),
        op: "*",
        ty: i64t,
        lhs: Box::new(HirExpr::BinOp {
            id: NodeId(5),
            op: "/",
            ty: i64t,
            lhs: Box::new(HirExpr::BinOp {
                id: NodeId(3),
                op: "+",
                ty: i64t,
                lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "bounded_x".into(), ty: i64t }),
                rhs: Box::new(HirExpr::IntLit { id: NodeId(2), value: 5, signed: true, bits: 64 }),
            }),
            rhs: Box::new(HirExpr::IntLit { id: NodeId(4), value: -1, signed: true, bits: 64 }),
        }),
        rhs: Box::new(HirExpr::IntLit { id: NodeId(6), value: 0, signed: true, bits: 64 }),
    };
    verify_hir_egraph_opt(&h5, &fast_ctx, &EGraphNodeOpt::ConstInt { value: 0, signed: true, bits: 64 }).unwrap();

    // V6
    let (mut a6, prf6, src6, dst6, root6) =
        build_valid_ecs_arena(["px", "py", "pz", "vx", "vy", "vz", "mass", "energy"]);
    verify_proof_arena(&mut a6, &prf6, root6, FpContract::FastMath, None).unwrap();
    let _ = compute_witness_receipt(&a6, FpContract::FastMath, None, src6, dst6);

    // V7
    let poly = PolyhedralScheduleWitness {
        dim: 3,
        unimodular: vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]],
        tile_sizes: vec![Some(32), Some(32), Some(64)],
        parallel_dims: vec![true, true, false],
        parallel_point_dims: vec![false, false, false],
        dependences: vec![vec![0, 0, 1]],
    };
    verify_polyhedral_schedule(&poly).unwrap();

    // V8
    let (a8, l8, r8, acc8, dom8) = build_bv_bmopa_1bit_int8();
    let spec8 = AccumulatorSafetySpec {
        acc_signed: true,
        acc_bits: 32,
        k_lanes: 4096,
        acc_lane_node: acc8,
        post_accum_ashr: 0,
    };
    let rep8 = verify_bitvec_ir_exhaustive(&a8, l8, r8, &dom8, Some(&spec8)).unwrap();
    assert_eq!(rep8.k_max_safe, Some(16_777_215));

    // V9
    let (a9, l9, r9, acc9, dom9) = build_bv_bmopa_ternary(-128, 127, 8, true);
    let spec9 = AccumulatorSafetySpec {
        acc_signed: true,
        acc_bits: 32,
        k_lanes: 4096,
        acc_lane_node: acc9,
        post_accum_ashr: 1,
    };
    let rep9 = verify_bitvec_ir_exhaustive(&a9, l9, r9, &dom9, Some(&spec9)).unwrap();
    assert_eq!(rep9.k_max_safe, Some(8_388_607));

    // V10
    let h10 = HirExpr::BinOp {
        id: NodeId(3),
        op: "/",
        ty: u64t,
        lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "u".into(), ty: u64t }),
        rhs: Box::new(HirExpr::IntLit { id: NodeId(2), value: 16, signed: false, bits: 64 }),
    };
    verify_hir_egraph_opt(&h10, &strict_ctx, &EGraphNodeOpt::ShiftRightU { base: NodeId(1), shift: 4 }).unwrap();

    // V11
    let h11 = HirExpr::BinOp {
        id: NodeId(4),
        op: "*",
        ty: i64t,
        lhs: Box::new(HirExpr::SliceIndex {
            id: NodeId(2),
            slice: "safe_a".into(),
            elem_ty: i64t,
            idx: Box::new(HirExpr::Var { id: NodeId(1), name: "idx_ok".into(), ty: i64t }),
        }),
        rhs: Box::new(HirExpr::IntLit { id: NodeId(3), value: 0, signed: true, bits: 64 }),
    };
    let mut ctx2 = TrustedHirContext { contract: fast_ctx.contract, env: fast_ctx.env.clone() };
    ctx2.env.slice_min_lens.insert("safe_a".into(), 128);
    let d1 = verify_hir_egraph_opt(&h11, &fast_ctx, &EGraphNodeOpt::ConstInt { value: 0, signed: true, bits: 64 }).unwrap();
    let d2 = verify_hir_egraph_opt(&h11, &ctx2, &EGraphNodeOpt::ConstInt { value: 0, signed: true, bits: 64 }).unwrap();
    assert_ne!(d1, d2, "TrustedVarEnv change must change receipt SHA-256");
}

#[test]
fn test_v23_proof_witness_v6_red_team_33_plus_wire_harden_zero_breaches() {
    let i64t = ValueType::Int { signed: true, bits: 64 };
    let f16t = ValueType::Float(16);
    let strict_ctx = TrustedHirContext {
        contract: FpContract::StrictIeee754,
        env: TrustedVarEnvV6::default(),
    };
    let fast_ctx = make_fast_ctx();
    let zero_opt = EGraphNodeOpt::ConstInt { value: 0, signed: true, bits: 64 };

    // X01: Poisoned intern_slots Add(x,y) -> Var(x)
    {
        let mut a = ColdExprArena::new();
        let x = a.var("x", i64t);
        let y = a.var("y", i64t);
        let xy = a.add(x, y).unwrap();
        let mut prf = ProofArena::new();
        let px = prf.push(ProofNode::Refl(x));
        let py = prf.push(ProofNode::Refl(y));
        let root = prf.push(ProofNode::CongBin(CongOp::Add, px, py));
        let mask = a.intern_slots.len() - 1;
        let pos = (a.nodes[xy.0 as usize].fast_hash(a.hash_seed) as usize) & mask;
        a.intern_slots[pos] = x.0 + 1;
        assert!(verify_proof_arena(&mut a, &prf, root, FpContract::StrictIeee754, None).is_err());
    }
    // X02: Poisoned intern_slots OOB ExprId(999)
    {
        let mut a = ColdExprArena::new();
        let x = a.var("x", i64t);
        let mut prf = ProofArena::new();
        let root = prf.push(ProofNode::Refl(x));
        let empty_pos = a.intern_slots.iter().position(|&s| s == 0).unwrap();
        a.intern_slots[empty_pos] = 1000;
        assert!(verify_proof_arena(&mut a, &prf, root, FpContract::StrictIeee754, None).is_err());
    }
    // X03: Poisoned intern_slots hijacking LowerEcsStepExact
    {
        let mut a = ColdExprArena::new();
        let f32t = ValueType::Float(32);
        let [px, py, pz, vx, vy, vz, mass, energy] =
            ["px", "py", "pz", "vx", "vy", "vz", "mass", "energy"].map(|s| a.sym(s));
        let (dt, damping, gravity) = (
            a.var("dt", f32t),
            a.var("damping", f32t),
            a.var("gravity", f32t),
        );
        let z = a.f32_lit(0.0);
        let bogus_body = a
            .intern_node(ArenaExpr {
                op: ExprOp::EcsBody(Box::new(EcsBodyData {
                    px_rhs: z, py_rhs: z, pz_rhs: z, vx_rhs: z, vy_rhs: z, vz_rhs: z, e_rhs: z,
                })),
                ty: ValueType::Unit,
            })
            .unwrap();
        let spec = a
            .intern_node(ArenaExpr {
                op: ExprOp::EcsStepSpec(Box::new(EcsStepSpecData {
                    px, py, pz, vx, vy, vz, mass, energy, dt, damping, gravity,
                })),
                ty: ValueType::Unit,
            })
            .unwrap();
        let v_vx = a.intern_node(ArenaExpr { op: ExprOp::Var(vx), ty: f32t }).unwrap();
        let mul_key = ArenaExpr { op: ExprOp::Mul(v_vx, damping), ty: f32t };
        let mask = a.intern_slots.len() - 1;
        let pos = (mul_key.fast_hash(a.hash_seed) as usize) & mask;
        a.intern_slots[pos] = z.0 + 1;
        let mut prf = ProofArena::new();
        let root = prf.push(ProofNode::Axiom {
            rule: RuleId::LowerEcsStepExact,
            lhs: bogus_body,
            rhs: spec,
        });
        assert!(verify_proof_arena(&mut a, &prf, root, FpContract::FastMath, None).is_err());
    }
    // X04: Poisoned sym_slots desync
    {
        let mut a = ColdExprArena::new();
        let x = a.var("px", i64t);
        let _y = a.var("py", i64t);
        let mask = a.sym_slots.len() - 1;
        let pos = (hash_str_fast("px", a.hash_seed) as usize) & mask;
        a.sym_slots[pos] = 2;
        let mut prf = ProofArena::new();
        let root = prf.push(ProofNode::Refl(x));
        assert!(verify_proof_arena(&mut a, &prf, root, FpContract::StrictIeee754, None).is_err());
    }
    // X05..X10: OOB/reassigned SliceRead exploits
    for (slice, idx_expr) in [
        ("safe_a", HirExpr::IntLit { id: NodeId(1), value: -1, signed: true, bits: 64 }),
        (
            "safe_a",
            HirExpr::BinOp {
                id: NodeId(3),
                op: "+",
                ty: i64t,
                lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "idx_ok".into(), ty: i64t }),
                rhs: Box::new(HirExpr::IntLit { id: NodeId(2), value: 50, signed: true, bits: 64 }),
            },
        ),
        (
            "safe_a",
            HirExpr::BinOp {
                id: NodeId(3),
                op: "+",
                ty: i64t,
                lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "idx_ok".into(), ty: i64t }),
                rhs: Box::new(HirExpr::IntLit {
                    id: NodeId(2),
                    value: i64::MAX as i128,
                    signed: true,
                    bits: 64,
                }),
            },
        ),
        ("mut_slice", HirExpr::IntLit { id: NodeId(1), value: 0, signed: true, bits: 64 }),
        ("sym_buf", HirExpr::Var { id: NodeId(1), name: "idx_neg".into(), ty: i64t }),
        ("mut_len_buf", HirExpr::Var { id: NodeId(1), name: "idx_sym".into(), ty: i64t }),
    ] {
        let h = HirExpr::BinOp {
            id: NodeId(6),
            op: "*",
            ty: i64t,
            lhs: Box::new(HirExpr::SliceIndex {
                id: NodeId(4),
                slice: slice.into(),
                elem_ty: i64t,
                idx: Box::new(idx_expr),
            }),
            rhs: Box::new(HirExpr::IntLit { id: NodeId(5), value: 0, signed: true, bits: 64 }),
        };
        assert!(verify_hir_egraph_opt(&h, &fast_ctx, &zero_opt).is_err());
    }
    // X11: Negative slice_min_len
    {
        let bad_ctx = TrustedHirContext {
            contract: FpContract::FastMath,
            env: TrustedVarEnvV6 {
                slice_min_lens: BTreeMap::from([("s".into(), -10)]),
                ..Default::default()
            },
        };
        let h = HirExpr::BinOp {
            id: NodeId(3),
            op: "+",
            ty: i64t,
            lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "x".into(), ty: i64t }),
            rhs: Box::new(HirExpr::IntLit { id: NodeId(2), value: 0, signed: true, bits: 64 }),
        };
        assert!(verify_hir_egraph_opt(&h, &bad_ctx, &EGraphNodeOpt::Identity(NodeId(1))).is_err());
    }
    // X12..X14: Unknown/empty effect masks
    for mask in [0x8000u16, effect_bits::PURE | 0x0800, 0x0000] {
        let h = HirExpr::BinOp {
            id: NodeId(3),
            op: "+",
            ty: i64t,
            lhs: Box::new(HirExpr::Call {
                id: NodeId(1),
                name: "bad_eff".into(),
                args: vec![],
                ty: i64t,
                effect_mask: mask,
            }),
            rhs: Box::new(HirExpr::Var { id: NodeId(2), name: "x".into(), ty: i64t }),
        };
        assert!(verify_hir_egraph_opt(&h, &strict_ctx, &EGraphNodeOpt::SwapCommutativeAdd).is_err());
    }
    // X15..X17: BitVec structural acc_lane exploits
    {
        let mut a = BvArena::new();
        let w = a.push(BvOp::Input(0));
        let x = a.push(BvOp::Input(1));
        let lhs = a.push(BvOp::Mul(x, w));
        let c2 = a.push(BvOp::Const(2));
        let c8 = a.push(BvOp::Const(8));
        let c3 = a.push(BvOp::Const(3));
        let real_acc_8 = a.push(BvOp::Mul(lhs, c8));
        let rhs = a.push(BvOp::AShr(real_acc_8, c3));
        let decoy_acc_2 = a.push(BvOp::Mul(lhs, c2));
        let dom = vec![vec![-1, 0, 1], (-128..=127).collect()];
        let f15 = AccumulatorSafetySpec {
            acc_signed: true, acc_bits: 16, k_lanes: 100, acc_lane_node: decoy_acc_2, post_accum_ashr: 1,
        };
        let f16 = AccumulatorSafetySpec {
            acc_signed: true, acc_bits: 16, k_lanes: 200, acc_lane_node: lhs, post_accum_ashr: 0,
        };
        assert!(verify_bitvec_ir_exhaustive(&a, lhs, rhs, &dom, Some(&f15)).is_err());
        assert!(verify_bitvec_ir_exhaustive(&a, lhs, rhs, &dom, Some(&f16)).is_err());
    }
    {
        let mut a = BvArena::new();
        let x = a.push(BvOp::Input(0));
        let sh = a.push(BvOp::Input(1));
        let c2 = a.push(BvOp::Const(2));
        let acc = a.push(BvOp::Mul(x, c2));
        let rhs = a.push(BvOp::AShr(acc, sh));
        let dom = vec![(-10..=10).collect(), vec![1]];
        let f17 = AccumulatorSafetySpec {
            acc_signed: true, acc_bits: 16, k_lanes: 10, acc_lane_node: acc, post_accum_ashr: 1,
        };
        assert!(verify_bitvec_ir_exhaustive(&a, x, rhs, &dom, Some(&f17)).is_err());
    }
    // X18: Unbounded i64 / -1 * 0
    {
        let h = HirExpr::BinOp {
            id: NodeId(5),
            op: "*",
            ty: i64t,
            lhs: Box::new(HirExpr::BinOp {
                id: NodeId(3),
                op: "/",
                ty: i64t,
                lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "unbounded".into(), ty: i64t }),
                rhs: Box::new(HirExpr::IntLit { id: NodeId(2), value: -1, signed: true, bits: 64 }),
            }),
            rhs: Box::new(HirExpr::IntLit { id: NodeId(4), value: 0, signed: true, bits: 64 }),
        };
        assert!(verify_hir_egraph_opt(&h, &fast_ctx, &zero_opt).is_err());
    }
    // X19: AddAssoc reorders FFI + Div0
    {
        let h = HirExpr::BinOp {
            id: NodeId(7),
            op: "+",
            ty: i64t,
            lhs: Box::new(HirExpr::BinOp {
                id: NodeId(3),
                op: "+",
                ty: i64t,
                lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "a".into(), ty: i64t }),
                rhs: Box::new(HirExpr::Call {
                    id: NodeId(2), name: "ffi".into(), args: vec![], ty: i64t, effect_mask: effect_bits::FFI_CALL,
                }),
            }),
            rhs: Box::new(HirExpr::BinOp {
                id: NodeId(6),
                op: "/",
                ty: i64t,
                lhs: Box::new(HirExpr::IntLit { id: NodeId(4), value: 1, signed: true, bits: 64 }),
                rhs: Box::new(HirExpr::IntLit { id: NodeId(5), value: 0, signed: true, bits: 64 }),
            }),
        };
        assert!(verify_hir_egraph_opt(&h, &strict_ctx, &EGraphNodeOpt::ReassocAddRight).is_err());
    }
    // X20: ConstFloat(16) upper garbage bits
    {
        let h = HirExpr::BinOp {
            id: NodeId(3),
            op: "*",
            ty: f16t,
            lhs: Box::new(HirExpr::Var { id: NodeId(1), name: "x".into(), ty: f16t }),
            rhs: Box::new(HirExpr::FloatLit { id: NodeId(2), bits: 0, width: 16 }),
        };
        assert!(verify_hir_egraph_opt(
            &h,
            &fast_ctx,
            &EGraphNodeOpt::ConstFloat { value: 0.0, bits: 0x10000, width: 16 }
        )
        .is_err());
    }
    // X21: Post-intern mutation into FFI
    {
        let mut a = ColdExprArena::new();
        let (x, y) = (a.var("x", i64t), a.var("y", i64t));
        let (lhs, rhs) = (a.add(x, y).unwrap(), a.add(y, x).unwrap());
        let mut prf = ProofArena::new();
        let root = prf.push(ProofNode::Axiom { rule: RuleId::AddComm, lhs, rhs });
        assert!(verify_proof_arena(&mut a, &prf, root, FpContract::StrictIeee754, None).is_ok());
        let ffi_sym = a.sym("evil_ffi");
        a.nodes[0].op = ExprOp::Call(Box::new(CallData {
            name: ffi_sym,
            effect_mask: effect_bits::FFI_CALL,
            args: vec![],
        }));
        assert!(verify_proof_arena(&mut a, &prf, root, FpContract::StrictIeee754, None).is_err());
    }
    // X22: BitVec Shl i128 signed overflow
    {
        let mut a = BvArena::new();
        let x = a.push(BvOp::Input(0));
        let s120 = a.push(BvOp::Const(120));
        let s10 = a.push(BvOp::Const(10));
        let hi = a.push(BvOp::Shl(x, s120));
        let ovf = a.push(BvOp::Shl(hi, s10));
        let z = a.push(BvOp::Const(0));
        assert!(verify_bitvec_ir_exhaustive(&a, ovf, z, &[vec![1]], None).is_err());
    }
    // X23: ALL 28/28 ECS pairwise alias combinations
    {
        let base = ["px", "py", "pz", "vx", "vy", "vz", "mass", "energy"];
        for i in 0..8 {
            for j in (i + 1)..8 {
                let mut aliased = base;
                aliased[j] = aliased[i];
                let (mut a, prf, _, _, root) = build_valid_ecs_arena(aliased);
                assert!(verify_proof_arena(&mut a, &prf, root, FpContract::FastMath, None).is_err());
            }
        }
    }
    // X24: Ternary INT8 i32 acc OVERFLOW K=8388608
    {
        let (a, l, r, acc, dom) = build_bv_bmopa_ternary(-128, 127, 8, true);
        let spec = AccumulatorSafetySpec {
            acc_signed: true, acc_bits: 32, k_lanes: 8_388_608, acc_lane_node: acc, post_accum_ashr: 1,
        };
        assert!(verify_bitvec_ir_exhaustive(&a, l, r, &dom, Some(&spec)).is_err());
    }
    // X25: Polyhedral tiled inter-tile RACE
    {
        let w = PolyhedralScheduleWitness {
            dim: 2,
            unimodular: vec![vec![1, 0], vec![0, 1]],
            tile_sizes: vec![Some(32), Some(32)],
            parallel_dims: vec![false, true],
            parallel_point_dims: vec![false, false],
            dependences: vec![vec![1, 1]],
        };
        assert!(verify_polyhedral_schedule(&w).is_err());
    }
    // X26 & X27: Raw MEM_READ non-erasable & non-reorderable
    {
        let h26 = HirExpr::BinOp {
            id: NodeId(3),
            op: "*",
            ty: i64t,
            lhs: Box::new(HirExpr::Call {
                id: NodeId(1), name: "raw_load".into(), args: vec![], ty: i64t, effect_mask: effect_bits::MEM_READ,
            }),
            rhs: Box::new(HirExpr::IntLit { id: NodeId(2), value: 0, signed: true, bits: 64 }),
        };
        assert!(verify_hir_egraph_opt(&h26, &fast_ctx, &zero_opt).is_err());
        let h27 = HirExpr::BinOp {
            id: NodeId(3),
            op: "+",
            ty: i64t,
            lhs: Box::new(HirExpr::Call {
                id: NodeId(1), name: "raw_load".into(), args: vec![], ty: i64t, effect_mask: effect_bits::MEM_READ,
            }),
            rhs: Box::new(HirExpr::Var { id: NodeId(2), name: "bounded_x".into(), ty: i64t }),
        };
        assert!(verify_hir_egraph_opt(&h27, &strict_ctx, &EGraphNodeOpt::SwapCommutativeAdd).is_err());
    }
    // X28..X30: Contradictory PURE | <effect>
    for mask in [
        effect_bits::PURE | effect_bits::MEM_READ,
        effect_bits::PURE | effect_bits::FFI_CALL,
    ] {
        let h = HirExpr::BinOp {
            id: NodeId(3),
            op: "+",
            ty: i64t,
            lhs: Box::new(HirExpr::Call {
                id: NodeId(1), name: "contra".into(), args: vec![], ty: i64t, effect_mask: mask,
            }),
            rhs: Box::new(HirExpr::IntLit { id: NodeId(2), value: 0, signed: true, bits: 64 }),
        };
        assert!(verify_hir_egraph_opt(&h, &strict_ctx, &EGraphNodeOpt::Identity(NodeId(1))).is_err());
    }
    {
        let mut a = ColdExprArena::new();
        let s = a.sym("contradict_trap");
        a.push_raw_unvalidated(ArenaExpr {
            op: ExprOp::Call(Box::new(CallData {
                name: s,
                effect_mask: effect_bits::PURE | effect_bits::MAY_TRAP,
                args: vec![],
            })),
            ty: i64t,
        });
        a.intern_slots.clear();
        let mut prf = ProofArena::new();
        let root = prf.push(ProofNode::Refl(ExprId(0)));
        assert!(verify_proof_arena(&mut a, &prf, root, FpContract::StrictIeee754, None).is_err());
    }
    // X31: All 6/6 TrustedVarEnv receipt-swap attacks produce distinct SHA-256
    {
        let mut a = ColdExprArena::new();
        let x = a.var("idx_ok", i64t);
        let c0 = a.int_lit(0, true, 64);
        let sr = a.slice_read("safe_a", x, i64t).unwrap();
        let mul = a.mul(sr, c0).unwrap();
        let mut prf = ProofArena::new();
        let root = prf.push(ProofNode::Axiom { rule: RuleId::MulZeroTotal, lhs: mul, rhs: c0 });
        verify_proof_arena(&mut a, &prf, root, FpContract::FastMath, Some(&fast_ctx.env)).unwrap();
        let r_base = compute_witness_receipt(&a, FpContract::FastMath, Some(&fast_ctx.env), mul, c0);
        let mut b1 = fast_ctx.env.clone(); b1.reassigned_vars.insert("unrelated".into());
        let mut b2 = fast_ctx.env.clone(); b2.var_int_bounds.insert("extra".into(), (0, 1));
        let mut b3 = fast_ctx.env.clone(); b3.slice_min_lens.insert("safe_a".into(), 65);
        let mut b4 = fast_ctx.env.clone(); b4.slice_len_vars.insert("sym_buf".into(), "m".into());
        let mut b5 = fast_ctx.env.clone(); b5.var_lt_vars.insert(("a".into(), "b".into()));
        for ev in [&b1, &b2, &b3, &b4, &b5] {
            assert_ne!(compute_witness_receipt(&a, FpContract::FastMath, Some(ev), mul, c0), r_base);
        }
        assert_ne!(compute_witness_receipt(&a, FpContract::FastMath, None, mul, c0), r_base);
    }
    // X32 & X33: Cold duplicate node & cold duplicate symbol
    {
        let nodes = vec![
            ArenaExpr { op: ExprOp::Var(SymId(0)), ty: i64t },
            ArenaExpr { op: ExprOp::Var(SymId(1)), ty: i64t },
            ArenaExpr { op: ExprOp::Add(ExprId(0), ExprId(1)), ty: i64t },
            ArenaExpr { op: ExprOp::Add(ExprId(0), ExprId(1)), ty: i64t },
        ];
        let mut a = ColdExprArena::from_cold_parts(nodes, vec!["x".into(), "y".into()], 12345);
        let mut prf = ProofArena::new();
        let root = prf.push(ProofNode::Refl(ExprId(2)));
        assert!(verify_proof_arena(&mut a, &prf, root, FpContract::StrictIeee754, None).is_err());
    }
    {
        let nodes = vec![ArenaExpr { op: ExprOp::Var(SymId(0)), ty: i64t }];
        let mut a = ColdExprArena::from_cold_parts(nodes, vec!["dup".into(), "dup".into()], 12345);
        let mut prf = ProofArena::new();
        let root = prf.push(ProofNode::Refl(ExprId(0)));
        assert!(verify_proof_arena(&mut a, &prf, root, FpContract::StrictIeee754, None).is_err());
    }

    // X34..X38 [PW6-WIRE-HARDEN]: OOM-attempt headers, trailing bytes, bad bool, truncated EOF
    {
        // X34: ns = u32::MAX must reject without OOM panic
        let bad_ns = u32::MAX.to_le_bytes();
        assert!(deserialize_arena_cold(&bad_ns, 1).is_err());

        // X35: ns = 0, nn = u32::MAX must reject without OOM panic
        let mut bad_nn = Vec::new();
        bad_nn.extend_from_slice(&0u32.to_le_bytes());
        bad_nn.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(deserialize_arena_cold(&bad_nn, 1).is_err());

        // X36: Valid wire payload + 1 trailing garbage byte must be rejected
        let mut a = ColdExprArena::new();
        let _x = a.var("x", i64t);
        let mut wire = serialize_arena_cold(&a).unwrap();
        assert!(deserialize_arena_cold(&wire, 99).is_ok());
        wire.push(0xAA);
        assert!(
            deserialize_arena_cold(&wire, 99).is_err(),
            "trailing bytes must be rejected"
        );

        // X37: Invalid bool tag byte 0x02 inside ValueType::Int
        let mut bad_bool = Vec::new();
        bad_bool.extend_from_slice(&0u32.to_le_bytes()); // ns=0
        bad_bool.extend_from_slice(&1u32.to_le_bytes()); // nn=1
        bad_bool.push(1); // ValueType::Int
        bad_bool.push(2); // INVALID bool!
        bad_bool.extend_from_slice(&64u16.to_le_bytes());
        assert!(deserialize_arena_cold(&bad_bool, 1).is_err());

        // X38: Truncated wire payload
        let trunc = &wire[..wire.len() - 3];
        assert!(deserialize_arena_cold(trunc, 99).is_err());

        // X39: Full open-addressed warm intern_slots (cap == n, zero empty slots -> DoS prevention!)
        {
            let mut full = ColdExprArena::new();
            let x = full.var("x", i64t);
            let y = full.var("y", i64t);
            // Tamper intern_slots to exact power-of-two cap == n == 2 with wrong fp so probe cannot stop unless rejected
            full.intern_slots = vec![1, 2];
            full.intern_count = 2;
            let mut prf = ProofArena::new();
            let root = prf.push(ProofNode::Refl(x));
            let _ = y;
            assert!(
                verify_proof_arena(&mut full, &prf, root, FpContract::StrictIeee754, None).is_err(),
                "full intern_slots (cap == n) must reject immediately without infinite loop"
            );
        }

        // X40: Full open-addressed warm sym_slots (cap == ns, zero empty slots -> DoS prevention!)
        {
            let mut full = ColdExprArena::new();
            let x = full.var("x", i64t);
            let _y = full.var("y", i64t);
            full.sym_slots = vec![1, 2];
            full.sym_count = 2;
            let mut prf = ProofArena::new();
            let root = prf.push(ProofNode::Refl(x));
            assert!(
                verify_proof_arena(&mut full, &prf, root, FpContract::StrictIeee754, None).is_err(),
                "full sym_slots (cap == ns) must reject immediately without infinite loop"
            );
        }
    }
}

#[test]
fn test_v23_proof_witness_v6_cold_7023_node_dag_and_receipt() {
    let (mut warm_arena, env, prf, src, dst, root) = build_scaled_integer_dag(540);
    assert_eq!(warm_arena.nodes.len(), 7023);
    let wire_bytes = serialize_arena_cold(&warm_arena).unwrap();

    // Verify warm reference
    verify_proof_arena(&mut warm_arena, &prf, root, FpContract::FastMath, Some(&env)).unwrap();
    let warm_receipt = compute_witness_receipt(&warm_arena, FpContract::FastMath, Some(&env), src, dst);

    // Measure cold deserialized verification + SHA-256 receipt
    let cold_nodes_tpl = warm_arena.nodes.clone();
    let cold_syms_tpl = warm_arena.id_to_sym.clone();

    let iters = if cfg!(debug_assertions) { 5 } else { 40 };
    let mut times_us = Vec::with_capacity(iters);
    let mut wire_times_us = Vec::with_capacity(iters);

    for it in 0..iters {
        let mut ca = ColdExprArena::from_cold_parts(
            cold_nodes_tpl.clone(),
            cold_syms_tpl.clone(),
            0x243f_6a88_85a3_08d3 ^ (it as u64),
        );
        let t0 = Instant::now();
        let (pl, pr) =
            verify_proof_arena(&mut ca, &prf, root, FpContract::FastMath, Some(&env)).unwrap();
        let rec = compute_witness_receipt(&ca, FpContract::FastMath, Some(&env), pl, pr);
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(pl, src);
        assert_eq!(pr, dst);
        assert_eq!(rec, warm_receipt);
        times_us.push(dt);

        let tw0 = Instant::now();
        let mut wa =
            deserialize_arena_cold(black_box(&wire_bytes), 0x517cc1b7u64 ^ (it as u64)).unwrap();
        let (wl, wr) =
            verify_proof_arena(&mut wa, &prf, root, FpContract::FastMath, Some(&env)).unwrap();
        let wrec = compute_witness_receipt(&wa, FpContract::FastMath, Some(&env), wl, wr);
        wire_times_us.push(tw0.elapsed().as_secs_f64() * 1e6);
        assert_eq!(wrec, warm_receipt);
    }

    times_us.sort_by(|a, b| a.total_cmp(b));
    wire_times_us.sort_by(|a, b| a.total_cmp(b));
    let p50 = times_us[iters / 2];
    let wire_p50 = wire_times_us[iters / 2];
    eprintln!(
        "[v23_proof_witness_v6] 7,023-node cold p50={p50:.1} us | wire+cold p50={wire_p50:.1} us | hw_sha256={}",
        Sha256::detect_hw()
    );
    if !cfg!(debug_assertions) {
        assert!(
            p50 < 350.0,
            "Release 7,023-node cold verification + SHA-256 p50={p50:.1} us exceeded 350 us budget!"
        );
    }
}

#[test]
fn test_v24h_deep_60k_iterative_and_cold_arena_and_verify_program_wired() {
    // [NEW-V23-W6-1] 60,000-deep left-skewed Add chain must NOT overflow the thread stack!
    let depth = 60_000usize;
    let i64t = ValueType::Int { signed: true, bits: 64 };
    let mut nodes = Vec::with_capacity(depth + 2);
    nodes.push(ArenaExpr { op: ExprOp::Var(SymId(0)), ty: i64t });
    nodes.push(ArenaExpr {
        op: ExprOp::ConstInt { lo: 0, hi: 0, signed: true, bits: 64 },
        ty: i64t,
    });
    for i in 0..depth {
        let prev = if i == 0 { ExprId(0) } else { ExprId((i + 1) as u32) };
        nodes.push(ArenaExpr { op: ExprOp::Add(prev, ExprId(1)), ty: i64t });
    }
    let root_expr = ExprId((nodes.len() - 1) as u32);
    let mut deep_arena = ColdExprArena::from_cold_parts(nodes, vec!["x".into()], 0x99887766u64);
    let wire = serialize_arena_cold(&deep_arena).unwrap();
    let mut cold = deserialize_arena_cold(&wire, 0x11223344u64).unwrap();
    let mut prf = ProofArena::new();
    let p_root = prf.push(ProofNode::Axiom {
        rule: RuleId::AddZero,
        lhs: root_expr,
        rhs: ExprId((depth) as u32),
    });
    let (l, r) = verify_proof_arena(&mut cold, &prf, p_root, FpContract::StrictIeee754, None).unwrap();
    assert_eq!(l, root_expr);
    let _rec = compute_witness_receipt(&cold, FpContract::StrictIeee754, None, l, r);
    // Also check cold-arena sym() + intern_node() after from_cold_parts (no OOB panic!)
    let _ = deep_arena.sym("extra_sym");
    let _ = deep_arena.var("y", i64t);

    // [NEW-V23-W6-2] ConstFloat f32/f16 uses f64::to_bits() canonical encoding matching phase-egraph
    let f32t = ValueType::Float(32);
    let mut fa = ColdExprArena::new();
    let xf = fa.var("xf", f32t);
    let z32 = fa.f32_lit(0.0f32);
    let add_z = fa.add(xf, z32).unwrap();
    let mut fprf = ProofArena::new();
    let fr = fprf.push(ProofNode::Axiom { rule: RuleId::AddZero, lhs: add_z, rhs: xf });
    verify_proof_arena(&mut fa, &fprf, fr, FpContract::FastMath, None).unwrap();

    // [V23-5] verify_program wires witness_v6 on real Phase programs
    let src = r#"
pub fn shift_opt(x: i64) -> i64 {
  let a = x * 8i64
  let b = a - 0i64
  b << 0i64
}
"#;
    let vrep = phase_agent::verify::verify_program(src).expect("verify_program");
    assert!(vrep.ok, "verify_program must pass with witness_v6 wired: {vrep:?}");
}

#[test]
fn test_v24h_verify_program_unsuffixed_and_compound_consts() {
    let src = r#"
const STRIDE: usize = 64usize

pub fn mul_consts(n: usize) -> usize {
  let deg: usize = 32usize + 32usize
  let deg_i64 = 32 + 32
  let m1 = n * 64
  let m2 = n * deg
  let m3 = n * STRIDE
  let m4 = n * (32 + 32)
  let m5 = (n as i64) * deg_i64
  m1 + m2 + m3 + m4 + (m5 as usize)
}

#fast_math
pub fn float_ident_f32_and_f64(x: f32, y: f64) -> f64 {
  let a = (x + 0.0f32) * 1.0f32
  let b = (y + 0.0) * 1.0
  (a as f64) + b
}
"#;
    let vrep = phase_agent::verify::verify_program(src)
        .expect("verify_program must accept unsuffixed literals and compound/module constants");
    assert!(vrep.ok, "expected ok verification report: {vrep:?}");
}
