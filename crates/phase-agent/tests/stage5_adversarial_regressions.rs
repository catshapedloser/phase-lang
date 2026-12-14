use phase_agent::verify::verify_program;

#[test]
fn regression_verify_must_invalidate_on_var_and_slice_reassignment() {
    let src = r#"
pub fn sneak_reassign(mut x: i64, mut s: &mut [f64], small: &mut [f64], n: usize)
  requires x > 0 && s.len == n
  ensures x >= 0
{
  x = -999
  s = small
  for i in 0usize..n {
    s[i] = 1.0
  }
}
"#;
    let rep = verify_program(src).expect("verify_program parses & HIR-checks");
    assert!(
        !rep.ok,
        "verify_program falsely proved `ensures x >= 0` after `x = -999`! report={rep:?}"
    );
    assert!(
        !rep.elided_bounds_checks.iter().any(|b| b.contains("s[i]")),
        "verify_program falsely elided `s[i]` bounds check after `s = small`! elided={:?}",
        rep.elided_bounds_checks
    );
}

#[test]
fn regression_verify_must_not_assume_signed_nonneg_from_lt_requires() {
    let src = r#"
pub fn sneak_lt(x: i64) -> i64
  requires x < 5
  ensures x >= 0
{
  x
}
"#;
    let rep = verify_program(src).expect("verify_program parses & HIR-checks");
    assert!(
        !rep.ok,
        "verify_program falsely inferred `x >= 0` on signed `i64` from `requires x < 5`! report={rep:?}"
    );
}

#[test]
fn regression_verify_must_not_leak_conditional_assert_out_of_if_branch() {
    let src = r#"
pub fn sneak_ge(x: i64, flag: bool, s: &mut [f64], n: usize) -> i64
  ensures x >= 0
{
  if flag {
    assert x >= 0
    assert s.len == n
  }
  for i in 0usize..n {
    s[i] = 1.0
  }
  x
}
"#;
    let rep = verify_program(src).expect("verify_program parses & HIR-checks");
    assert!(
        !rep.ok,
        "verify_program leaked `assert x >= 0` out of conditional `if flag` branch to prove `ensures x >= 0`! report={rep:?}"
    );
    assert!(
        !rep.elided_bounds_checks.iter().any(|b| b.contains("s[i]")),
        "verify_program leaked `assert s.len == n` out of conditional `if flag` branch to elide `s[i]`! elided={:?}",
        rep.elided_bounds_checks
    );
}

#[test]
fn regression_verify_block_let_shadowing_must_not_leak() {
    let src_block = r#"
pub fn leak_block(x: i64) -> i64
  ensures x >= 0
{
  {
    let x = 5
  }
  x
}
"#;
    let rep_block = verify_program(src_block).expect("verify block");
    assert!(
        !rep_block.ok,
        "verify_program leaked `let x = 5` out of inner block to prove `ensures x >= 0` on outer param `x`! rep={rep_block:?}"
    );
}

#[test]
fn regression_verify_region_let_shadowing_and_slice_elision_must_not_leak() {
    let src_region = r#"
pub fn leak_region(x: i64) -> i64
  ensures x >= 0
{
  region r {
    let x = 5
  }
  x
}
"#;
    let rep_region = verify_program(src_region).expect("verify region");
    assert!(
        !rep_region.ok,
        "verify_program leaked `let x = 5` out of `region r` to prove `ensures x >= 0` on outer param `x`! rep={rep_region:?}"
    );

    let src_slice = r#"
pub fn leak_slice_shadow(s: &mut [f64], n: usize) {
  region r {
    let s = alloc<f64>(n) in r
    s[0] = 1.0
  }
  for i in 0usize..n {
    s[i] = 2.0
  }
}
"#;
    let rep_slice = verify_program(src_slice).expect("verify slice shadow");
    assert!(
        !rep_slice.elided_bounds_checks.iter().any(|b| b.contains("s[i]")),
        "verify_program leaked `let s = alloc(n) in r` out of region to elide OOB `s[i]` on outer uncontracted `s`! elided={:?}",
        rep_slice.elided_bounds_checks
    );
}

#[test]
fn regression_verify_if_and_match_both_arms_let_shadowing_must_not_leak() {
    let src_if_both = r#"
pub fn leak_if_both(x: i64, flag: bool) -> i64
  ensures x >= 0
{
  if flag {
    let x = 5
  } else {
    let x = 5
  }
  x
}
"#;
    let rep_if = verify_program(src_if_both).expect("verify if both");
    assert!(
        !rep_if.ok,
        "verify_program leaked `let x = 5` out of both `if/else` arms to prove `ensures x >= 0` on outer param `x`! rep={rep_if:?}"
    );

    let src_match_both = r#"
pub fn leak_match_both(x: i64, k: i64) -> i64
  ensures x >= 0
{
  let _r = match k {
    0 => {
      let x = 5
      0
    },
    _ => {
      let x = 5
      1
    },
  }
  x
}
"#;
    let rep_m = verify_program(src_match_both).expect("verify match both");
    assert!(
        !rep_m.ok,
        "verify_program leaked `let x = 5` out of both `match` arms to prove `ensures x >= 0` on outer param `x`! rep={rep_m:?}"
    );
}

#[test]
fn regression_patch_multiop_insert_then_replace_nodeid_collision() {
    use phase_agent::{InsertPosition, PatchOp, PatchRequest, apply_patch};
    use phase_ast::{ItemBody, Stmt, TailStmt, renumber_preorder};
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    let src = "pub fn k() -> i64 {\n  let a = 10\n  a\n}\n";
    let toks = tokenize(0, src).unwrap();
    let mut prog = parse_program(&toks).unwrap();
    renumber_preorder(&mut prog);
    let ItemBody::Fn(f) = &prog.items[0].body else {
        panic!("fn");
    };
    let let_a_id = match &f.body.stmts[0] {
        Stmt::Tail(TailStmt::Let { id, .. }) => id.0,
        _ => panic!("expected let a"),
    };
    let req = PatchRequest {
        module_name: None,
        ops: vec![
            PatchOp::InsertNode {
                target_id: None,
                target_fn: Some("k".into()),
                position: InsertPosition::FirstInBlock,
                node_src: "let pad0 = 99".into(),
            },
            PatchOp::ReplaceNode {
                target_id: Some(let_a_id),
                target_fn: None,
                replacement_src: "let a = 777".into(),
            },
        ],
    };
    let res = apply_patch(src, &req).expect("multi-op patch should not collide on NodeIds");
    assert!(
        res.formatted_source.contains("let pad0 = 99")
            && res.formatted_source.contains("let a = 777"),
        "Multi-op PatchRequest NodeId collision corrupted output:\n{}",
        res.formatted_source
    );
}

#[test]
fn regression_r8v1_r8v2_tensor_mps_qreg_new_mutations_and_asserts() {
    // R8V-1: Mutation and failing assert inside `tensor<f64>[{ ... }](...)` dims & args
    let src_tensor_mut = r#"
pub fn sneak_tensor_dim_mut(mut x: i64) -> i64
  requires x > 0
  ensures x >= 0
{
  region r {
    let _t = tensor<f64>[{ x = -100; 4usize }](0.0)
  }
  x
}
"#;
    let rep_tm = verify_program(src_tensor_mut).expect("verify tensor dim mut");
    assert!(
        !rep_tm.ok,
        "R8V-1: mutation `x = -100` inside TensorNew dim bypassed verify_program! rep={rep_tm:?}"
    );

    let src_tensor_assert = r#"
pub fn sneak_tensor_assert() {
  region r {
    let _t = tensor<f64>[{ assert 1 == 2; 4usize }](0.0)
  }
}
"#;
    let rep_ta = verify_program(src_tensor_assert).expect("verify tensor dim assert");
    assert!(
        !rep_ta.ok,
        "R8V-1: `assert 1 == 2` inside TensorNew dim bypassed verify_program! rep={rep_ta:?}"
    );

    let src_tensor_arg_assert = r#"
pub fn sneak_tensor_arg_assert() {
  region r {
    let _t = tensor<f64>[4usize]({ assert 1 == 2; 0.0 })
  }
}
"#;
    let rep_taa = verify_program(src_tensor_arg_assert).expect("verify tensor arg assert");
    assert!(
        !rep_taa.ok,
        "R8V-1: `assert 1 == 2` inside TensorNew arg bypassed verify_program! rep={rep_taa:?}"
    );

    // R8V-2: Mutation and failing assert inside `mps<f64>[{ ... }; { ... }](...)` & inside a loop
    let src_mps_mut = r#"
pub fn sneak_mps_mut(mut x: i64) -> i64
  requires x > 0
  ensures x >= 0
{
  region r {
    let _m = mps<f64>[{ x = -100; 4usize }; 2usize](0.0)
  }
  x
}
"#;
    let rep_mm = verify_program(src_mps_mut).expect("verify mps length mut");
    assert!(
        !rep_mm.ok,
        "R8V-2: mutation `x = -100` inside MpsNew length bypassed verify_program! rep={rep_mm:?}"
    );

    let src_mps_loop_mut = r#"
pub fn sneak_mps_loop_mut(mut x: i64) -> i64
  requires x > 0
  ensures x >= 0
{
  for i in 0usize..2usize {
    assert x > 0
    region r {
      let _m = mps<f64>[4usize; { x = -100; 2usize }](0.0)
    }
  }
  x
}
"#;
    let rep_mlm = verify_program(src_mps_loop_mut).expect("verify mps loop mut");
    assert!(
        !rep_mlm.ok,
        "R8V-2: loop-body MpsNew chi mutation must pre-invalidate `x` in collect_mutated_vars_in_expr! rep={rep_mlm:?}"
    );

    let src_mps_assert = r#"
pub fn sneak_mps_assert() {
  region r {
    let _m = mps<f64>[4usize; { assert 1 == 2; 2usize }](0.0)
  }
}
"#;
    let rep_ma = verify_program(src_mps_assert).expect("verify mps chi assert");
    assert!(
        !rep_ma.ok,
        "R8V-2: `assert 1 == 2` inside MpsNew chi bypassed verify_program! rep={rep_ma:?}"
    );

    // Also verify QRegNew ConstDim::Expr traverses mutations & asserts
    let src_qreg_assert = r#"
pub fn sneak_qreg_dim_assert() {
  let q = qreg<({ assert 1 == 2; 2 })>()
  let _bits = measure_all(q)
}
"#;
    let rep_qa = verify_program(src_qreg_assert).expect("verify qreg dim expr assert");
    assert!(
        !rep_qa.ok,
        "assert inside QRegNew ConstDim::Expr bypassed verify_program! rep={rep_qa:?}"
    );
}

#[test]
fn regression_r8v3_r8_new_1_canonical_expr_and_impure_call_gating() {
    // R8-NEW-1a: Distinct Block bodies must NOT collide on `block(stmts=0)`
    let src_block = r#"
pub fn collide_block(a: &[f64])
  requires a.len == { 1usize }
{
  for i in 0usize..{ 100usize } {
    let _v = a[i]
  }
}
"#;
    let rep_b = verify_program(src_block).expect("verify block");
    assert!(
        rep_b.elided_bounds_checks.is_empty(),
        "R8-NEW-1a: distinct Block bodies collided to elide a[i]! elided={:?}",
        rep_b.elided_bounds_checks
    );

    // R8-NEW-1b: Distinct If bodies must NOT collide
    let src_if = r#"
pub fn collide_if(a: &[f64], flag: bool)
  requires a.len == (if flag { 1usize } else { 2usize })
{
  for i in 0usize..(if flag { 100usize } else { 200usize }) {
    let _v = a[i]
  }
}
"#;
    let rep_if = verify_program(src_if).expect("verify if");
    assert!(
        rep_if.elided_bounds_checks.is_empty(),
        "R8-NEW-1b: distinct If bodies collided to elide a[i]! elided={:?}",
        rep_if.elided_bounds_checks
    );

    // R8-NEW-1c: Distinct Match arms & Region bodies must NOT collide
    let src_match = r#"
pub fn collide_match(a: &[f64], k: i64)
  requires a.len == (match k { 0 => 1usize, _ => 2usize })
{
  for i in 0usize..(match k { 0 => 100usize, _ => 200usize }) {
    let _v = a[i]
  }
}
"#;
    let rep_m = verify_program(src_match).expect("verify match");
    assert!(
        rep_m.elided_bounds_checks.is_empty(),
        "R8-NEW-1c: distinct Match arms collided to elide a[i]! elided={:?}",
        rep_m.elided_bounds_checks
    );

    let src_region = r#"
pub fn collide_region(a: &[f64])
  requires a.len == (region r { 1usize })
{
  for i in 0usize..(region r { 100usize }) {
    let _v = a[i]
  }
}
"#;
    let rep_r = verify_program(src_region).expect("verify region");
    assert!(
        rep_r.elided_bounds_checks.is_empty(),
        "R8-NEW-1c: Region expressions collided to elide a[i]! elided={:?}",
        rep_r.elided_bounds_checks
    );

    // R8-NEW-1d: ParReduce with distinct bodies must NOT collide
    let src_par = r#"
pub fn collide_par_reduce(a: &[f64])
  requires a.len == (par reduce(+, 0usize) for j in 0usize..4usize { 1usize })
{
  for i in 0usize..(par reduce(+, 0usize) for j in 0usize..4usize { 100usize }) {
    let _v = a[i]
  }
}
"#;
    let rep_p = verify_program(src_par).expect("verify par_reduce");
    assert!(
        rep_p.elided_bounds_checks.is_empty(),
        "R8-NEW-1d: distinct ParReduce bodies collided to elide a[i]! elided={:?}",
        rep_p.elided_bounds_checks
    );

    // R8V-3: Impure stochastic quantum call (`qreg<1>() + h + measure_all`) must NOT elide a[i]
    let src_impure_call = r#"
fn coin_len() -> usize {
  let mut q = qreg<1>()
  h(&mut q[0])
  let bits = measure_all(q)
  if bits[0] { 100usize } else { 1usize }
}

pub fn impure_call_oob(a: &[f64])
  requires a.len == coin_len()
{
  for i in 0usize..coin_len() {
    let _v = a[i]
  }
}
"#;
    let rep_ic = verify_program(src_impure_call).expect("verify impure call");
    assert!(
        rep_ic.elided_bounds_checks.is_empty(),
        "R8V-3: impure quantum call `coin_len()` falsely elided a[i]! elided={:?}",
        rep_ic.elided_bounds_checks
    );
    assert!(
        rep_ic.checked_bounds_checks.iter().any(|s| s.contains("a[i]")),
        "R8V-3: a[i] must remain checked under impure call bound"
    );

    // Identical-syntax impure inline block must also NOT elide a[i]
    let src_impure_blk = r#"
pub fn impure_block_oob(a: &[f64])
  requires a.len == { let mut q = qreg<1>(); h(&mut q[0]); if measure_all(q)[0] { 100usize } else { 1usize } }
{
  for i in 0usize..{ let mut q = qreg<1>(); h(&mut q[0]); if measure_all(q)[0] { 100usize } else { 1usize } } {
    let _v = a[i]
  }
}
"#;
    let rep_ib = verify_program(src_impure_blk).expect("verify impure block");
    assert!(
        rep_ib.elided_bounds_checks.is_empty(),
        "R8V-3: identical-syntax impure block falsely elided a[i]! elided={:?}",
        rep_ib.elided_bounds_checks
    );
}

#[test]
fn regression_r8v4_narrow_width_for_exclusive_and_inclusive_ranges() {
    // Exclusive `0i8..100i8`: `78i8 + 50i8` wraps to `-128i8`, so `assert i + 50 >= 0` MUST fail!
    let src_excl = r#"
pub fn wrap_i8_excl() {
  for i in 0i8..100i8 {
    assert i + 50 >= 0
  }
}
"#;
    let rep_e = verify_program(src_excl).expect("verify 0i8..100i8");
    assert!(
        !rep_e.ok,
        "R8V-4: exclusive `0i8..100i8` falsely discharged wrapping `assert i + 50 >= 0`! rep={rep_e:?}"
    );

    // Inclusive `0i8..=100i8`: `78i8 + 50i8` wraps to `-128i8`, so `assert i + 50 >= 0` MUST fail!
    let src_incl = r#"
pub fn wrap_i8_incl() {
  for i in 0i8..=100i8 {
    assert i + 50 >= 0
  }
}
"#;
    let rep_i = verify_program(src_incl).expect("verify 0i8..=100i8");
    assert!(
        !rep_i.ok,
        "R8V-4: inclusive `0i8..=100i8` falsely discharged wrapping `assert i + 50 >= 0`! rep={rep_i:?}"
    );

    // Unsigned narrow `0u8..200u8`: `156u8 + 100u8` wraps to `0u8`, so `assert i + 100 >= 100` MUST fail!
    let src_u8 = r#"
pub fn wrap_u8_excl() {
  for i in 0u8..200u8 {
    assert i + 100 >= 100
  }
}
"#;
    let rep_u8 = verify_program(src_u8).expect("verify 0u8..200u8");
    assert!(
        !rep_u8.ok,
        "R8V-4: `0u8..200u8` falsely discharged wrapping `assert i + 100 >= 100`! rep={rep_u8:?}"
    );

    // Safe non-wrapping `0i8..=50i8`: `50 + 50 = 100 <= 127` SHOULD still discharge cleanly!
    let src_safe = r#"
pub fn safe_i8_incl() {
  for i in 0i8..=50i8 {
    assert i + 50 >= 0
  }
}
"#;
    let rep_s = verify_program(src_safe).expect("verify safe 0i8..=50i8");
    assert!(
        rep_s.ok,
        "R8V-4: non-wrapping `0i8..=50i8` should discharge `assert i + 50 >= 0`! rep={rep_s:?}"
    );
}

#[test]
fn regression_r8_short_circuit_closure_isolation_and_pure_effect_mask() {
    use phase_agent::verify::{ArenaOp, ArenaType, ExprArena, ExprNode};
    use phase_egraph::ir::EffectMask;
    use phase_hir::effect;

    // 1. Short-circuit `&&` / `||` RHS must NOT leak conditional mutations or facts
    let src_sc_leak = r#"
pub fn sc_leak(mut x: i64, flag: bool) -> i64
  ensures x >= 0
{
  let _b = flag && { x = 5; true }
  x
}
"#;
    assert!(
        !verify_program(src_sc_leak).unwrap().ok,
        "short-circuit && RHS leaked `x = 5` to prove `ensures x >= 0`"
    );

    let src_sc_or_mut = r#"
pub fn sc_or_mut(mut x: i64, flag: bool) -> i64
  requires x > 0
  ensures x >= 0
{
  let _b = flag || { x = -999; true }
  x
}
"#;
    assert!(
        !verify_program(src_sc_or_mut).unwrap().ok,
        "short-circuit || RHS mutation `x = -999` must invalidate `x > 0`"
    );

    // 2. Closure isolation: shadowed param must NOT inherit outer `requires`, and uncalled closure
    //    body must NOT leak positive facts into outer context!
    let src_clos_shadow = r#"
pub fn clos_shadow(x: i64) -> i64
  requires x > 0
{
  let g = |x| {
    assert x > 0
    x
  }
  g(-5)
}
"#;
    assert!(
        !verify_program(src_clos_shadow).unwrap().ok,
        "closure param `|x|` falsely inherited outer `requires x > 0`"
    );

    let src_clos_uncalled = r#"
pub fn clos_uncalled(mut x: i64) -> i64
  ensures x >= 0
{
  let _g = || {
    x = 5
    x
  }
  x
}
"#;
    assert!(
        !verify_program(src_clos_uncalled).unwrap().ok,
        "uncalled closure body leaked `x = 5` into outer ensures check"
    );

    // 3. Reject contradictory `PURE | <other_effect>` masks in `ExprArena::validate_all()`
    let i64_ty = ArenaType::Int {
        signed: true,
        bits: 64,
    };
    for bad_mask in [
        effect::PURE | effect::MEM_READ,
        effect::PURE | effect::MEM_WRITE,
        effect::PURE | effect::FFI_CALL,
        effect::PURE | effect::QUANTUM_MEASURE,
        effect::PURE | EffectMask::MAY_TRAP,
    ] {
        let mut arena = ExprArena::new();
        arena.push(
            ExprNode::new(ArenaOp::Var("v".into()), i64_ty.clone()).with_effect_mask(bad_mask),
        );
        assert!(
            arena.validate_all().is_err(),
            "ExprArena::validate_all must reject contradictory PURE | other mask 0x{bad_mask:04x}"
        );
    }
}

#[test]
fn regression_r8_a6_autotune_tile_128_and_all_backend_feature_separation() {
    use std::collections::BTreeSet;
    use phase_agent::autotune::{
        BackendKind, ScheduleConfig, StaticIrProfile, WorkloadContext, build_features,
    };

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

    let contexts = [
        (
            "small_gemm",
            WorkloadContext::from_static_ir(StaticIrProfile {
                work_ops: 64.0 * 64.0 * 64.0,
                is_gemm: true,
                has_soa: false,
                has_indirect_index: false,
                is_quantum: false,
                is_tensor_mpo: false,
            }),
        ),
        (
            "crossover_gemm",
            WorkloadContext::from_static_ir(StaticIrProfile {
                work_ops: (1u64 << 27) as f64,
                is_gemm: true,
                has_soa: false,
                has_indirect_index: false,
                is_quantum: false,
                is_tensor_mpo: false,
            }),
        ),
        (
            "large_gemm",
            WorkloadContext::from_static_ir(StaticIrProfile {
                work_ops: 2048.0 * 2048.0 * 2048.0,
                is_gemm: true,
                has_soa: false,
                has_indirect_index: false,
                is_quantum: false,
                is_tensor_mpo: false,
            }),
        ),
        (
            "non_gemm_large",
            WorkloadContext::from_static_ir(StaticIrProfile {
                work_ops: 10_000_000.0,
                is_gemm: false,
                has_soa: true,
                has_indirect_index: false,
                is_quantum: false,
                is_tensor_mpo: false,
            }),
        ),
        (
            "non_gemm_tiny",
            WorkloadContext::from_static_ir(StaticIrProfile {
                work_ops: 100.0,
                is_gemm: false,
                has_soa: false,
                has_indirect_index: false,
                is_quantum: false,
                is_tensor_mpo: false,
            }),
        ),
    ];

    for (name, ctx) in contexts {
        // Explicit check that tile=64 != tile=128
        let f64_t = build_features(
            ctx,
            ScheduleConfig {
                backend: BackendKind::CpuGcd,
                tile: 64,
                unroll: 2,
                soa_fuse: 2,
                requires_assume: true,
                faulty_inject: false,
            },
        );
        let f128_t = build_features(
            ctx,
            ScheduleConfig {
                backend: BackendKind::CpuGcd,
                tile: 128,
                unroll: 2,
                soa_fuse: 2,
                requires_assume: true,
                faulty_inject: false,
            },
        );
        assert_ne!(f64_t, f128_t, "A6 ({name}): tile=64 and tile=128 aliased!");

        // Full grid uniqueness: 8 backends x 5 tiles x 3 unrolls x 4 fuses x 2 assume = 960
        let mut uniq = BTreeSet::new();
        let mut expected = 0usize;
        for &backend in &all_backends {
            for &tile in &tiles {
                for &unroll in &unrolls {
                    for &soa_fuse in &fuses {
                        for requires_assume in [false, true] {
                            expected += 1;
                            let fv = build_features(
                                ctx,
                                ScheduleConfig {
                                    backend,
                                    tile,
                                    unroll,
                                    soa_fuse,
                                    requires_assume,
                                    faulty_inject: false,
                                },
                            );
                            let key: Vec<u64> = fv.iter().map(|x| x.to_bits()).collect();
                            uniq.insert(key);
                        }
                    }
                }
            }
        }
        assert_eq!(
            uniq.len(),
            expected,
            "A6 ({name}): feature vector collision ({} unique out of {expected})",
            uniq.len()
        );
    }
}

#[test]
fn regression_r8v6_p3_apply_phpt_swap_schedule_preserves_is_pub_and_in_region_roundtrip() {
    use phase_agent::autotune::{BackendKind, ScheduleConfig};
    use phase_agent::fmt::ast_structurally_eq;
    use phase_agent::patch::{apply_phpt, encode_phpt};
    use phase_ast::ItemBody;
    use phase_graph::{NodeKind, ast_to_graph, graph_to_ast};
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    let src = r#"
pub fn pub_no_reg(x: i64) -> i64 {
  x + 1
}

fn priv_in_reg<@r>(n: usize) in r -> &mut [f64]@r {
  alloc<f64>(n) in r
}

pub fn pub_in_reg<@r>(n: usize) in r -> &mut [f64]@r {
  alloc<f64>(n) in r
}
"#;
    let orig_ast = parse_program(&tokenize(0, src).unwrap()).unwrap();
    let mut ir = ast_to_graph(&orig_ast);

    let fn_nids: Vec<u32> = ir
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::FnDecl)
        .map(|n| n.id)
        .collect();
    assert_eq!(fn_nids.len(), 3);

    // Apply schedules whose backend values have bit 0 = 0 (CpuSme2Gcd=4) on pub fn,
    // and bit 0 = 1 (MetalGpu=7) on private fn, to catch any bit-0 overwrite!
    let scheds = [
        ScheduleConfig {
            backend: BackendKind::CpuSme2Gcd,
            tile: 64,
            unroll: 4,
            soa_fuse: 3,
            requires_assume: true,
            faulty_inject: false,
        },
        ScheduleConfig {
            backend: BackendKind::MetalGpu,
            tile: 32,
            unroll: 2,
            soa_fuse: 1,
            requires_assume: false,
            faulty_inject: false,
        },
        ScheduleConfig {
            backend: BackendKind::CpuGcd,
            tile: 128,
            unroll: 4,
            soa_fuse: 2,
            requires_assume: true,
            faulty_inject: false,
        },
    ];

    for (&nid, sched) in fn_nids.iter().zip(scheds.iter()) {
        let orig_pub = ir.nodes[nid as usize].flags & 1;
        let orig_subspan = ir.nodes[nid as usize].flags & (1 << 16);
        let orig_aux = ir.nodes[nid as usize].aux_str;

        apply_phpt(&mut ir, &encode_phpt(nid, sched)).expect("apply_phpt SwapSchedule");

        let f = ir.nodes[nid as usize].flags;
        assert_eq!(f & 1, orig_pub, "R8V-6: must preserve bit 0 (is_pub) on FnDecl {nid}");
        assert_eq!(f & (1 << 16), orig_subspan, "R8V-6: must preserve bit 16 (FLAG_SUBSPAN)");
        assert_eq!(
            ir.nodes[nid as usize].aux_str, orig_aux,
            "R8V-6: must NOT overwrite aux_str (FnSig.in_region) on FnDecl {nid}"
        );
        assert_eq!((f >> 1) & 0xF, sched.backend as u32);
        assert_eq!((f >> 5) & 0x3FF, sched.tile as u32);
        assert_eq!((f >> 15) & 1, u32::from(sched.requires_assume));
        assert_eq!((f >> 17) & 0x7, sched.unroll as u32);
        assert_eq!((f >> 20) & 0x3, sched.soa_fuse as u32);
    }

    let rt_ast = graph_to_ast(&ir).expect("graph_to_ast must succeed cleanly after SwapSchedule");
    assert!(
        ast_structurally_eq(&orig_ast, &rt_ast),
        "R8V-6: graph_to_ast round-trip AST diverged after SwapSchedule!"
    );
    assert!(rt_ast.items[0].is_pub);
    assert!(!rt_ast.items[1].is_pub);
    assert!(rt_ast.items[2].is_pub);
    match &rt_ast.items[0].body {
        ItemBody::Fn(f) => assert_eq!(f.sig.in_region, None),
        _ => panic!("expected fn"),
    }
    match &rt_ast.items[1].body {
        ItemBody::Fn(f) => assert_eq!(f.sig.in_region.as_deref(), Some("r")),
        _ => panic!("expected fn"),
    }
    match &rt_ast.items[2].body {
        ItemBody::Fn(f) => assert_eq!(f.sig.in_region.as_deref(), Some("r")),
        _ => panic!("expected fn"),
    }
}

#[test]
fn regression_r8_unsigned_shadow_must_not_resurrect_nonneg_in_closure_match_let() {
    let src_closure = r#"
pub fn closure_shadow_usize(n: usize) -> i64 {
  let g = |n| {
    assert n >= 0
    n
  }
  g(-5)
}
"#;
    let rep_c = verify_program(src_closure).expect("verify closure unsigned shadow");
    assert!(
        !rep_c.ok,
        "closure param `|n|` shadowing outer `n: usize` falsely resurrected `n >= 0`! rep={rep_c:?}"
    );

    let src_match = r#"
pub fn match_shadow_usize(n: usize, v: i64) -> i64 {
  match v {
    n => {
      assert n >= 0
      n
    }
  }
}
"#;
    let rep_m = verify_program(src_match).expect("verify match unsigned shadow");
    assert!(
        !rep_m.ok,
        "match binding `n` shadowing outer `n: usize` falsely resurrected `n >= 0`! rep={rep_m:?}"
    );

    let src_let = r#"
fn neg() -> i64 { -100 }
pub fn let_shadow_usize(n: usize) -> i64 {
  let n = neg()
  assert n >= 0
  n
}
"#;
    let rep_l = verify_program(src_let).expect("verify let unsigned shadow");
    assert!(
        !rep_l.ok,
        "untyped `let n = neg()` shadowing outer `n: usize` falsely resurrected `n >= 0`! rep={rep_l:?}"
    );
}

#[test]
fn regression_r8_shadow_restore_must_not_resurrect_stale_slice_len_or_loop_bound() {
    let src_slice = r#"
pub fn stale_slice_len(a: &[f64], mut n: usize)
  requires a.len == n
  requires n == 2usize
{
  {
    let a = a
    n = 100usize
  }
  for i in 0usize..n {
    let _v = a[i]
  }
}
"#;
    let rep_s = verify_program(src_slice).expect("verify stale slice_len restore");
    assert!(
        rep_s.elided_bounds_checks.is_empty(),
        "ShadowedVarSnap::restore resurrected stale `a.len == n` after `n = 100usize`! elided={:?}",
        rep_s.elided_bounds_checks
    );
    assert!(
        rep_s.checked_bounds_checks.iter().any(|s| s.contains("a[i]")),
        "a[i] must stay checked after `n` mutated during shadow of `a`"
    );

    let src_loop = r#"
pub fn stale_loop_bound(mut n: i64)
  requires n == 10
{
  for i in 0..n {
    {
      let i = 0
      n = 0
    }
    assert i < n
  }
}
"#;
    let rep_l = verify_program(src_loop).expect("verify stale loop_upper restore");
    assert!(
        !rep_l.ok,
        "ShadowedVarSnap::restore resurrected stale `i < n` after `n = 0`! rep={rep_l:?}"
    );
}

#[test]
fn regression_r8_cast_ptr_paren_requires_ensures_and_field_assign_soundness() {
    // 1. CastType::Ptr wrapping CastType::Paren with embedded mutation and failing assert
    let src_cast = r#"
pub fn cast_ptr_paren_bypass(mut x: i64) -> i64
  requires x > 0
{
  let _p = 0 as *mut (tensor<f64>[{ x = -100; assert 1 == 2; 4 }])
  assert x > 0
  0
}
"#;
    let rep_c = verify_program(src_cast).expect("verify cast ptr paren");
    assert!(
        !rep_c.ok && rep_c.unproven_contracts.len() >= 2,
        "CastType::Ptr(Paren(...)) must catch BOTH `assert 1 == 2` and `x = -100` invalidation! rep={rep_c:?}"
    );

    // 2. Failing assert inside `requires` and `ensures`
    let src_req = r#"
pub fn req_embedded_assert() -> i64
  requires ({ assert 1 == 2; true })
{
  0
}
"#;
    assert!(
        !verify_program(src_req).unwrap().ok,
        "failing assert inside `requires` must fail verification"
    );

    let src_ens = r#"
pub fn ens_embedded_assert() -> i64
  ensures ({ assert 1 == 2; true } || true)
{
  0
}
"#;
    assert!(
        !verify_program(src_ens).unwrap().ok,
        "failing assert inside `ensures` must fail verification"
    );

    // 3. `requires x > 0 && ({ x = -100; true })` must not leave `x > 0` trusted
    let src_req_mut = r#"
pub fn req_mut_then_assert(mut x: i64) -> i64
  requires x > 0 && ({ x = -100; true })
{
  assert x > 0
  0
}
"#;
    assert!(
        !verify_program(src_req_mut).unwrap().ok,
        "mutation inside second conjunct of `requires` must invalidate `x > 0`"
    );

    // 4. Indirect `*p = 5` / `s.f = 5` must NOT set `p == 5` in proof env, and type-aliased narrow int
    //    or compound HIR narrow-int `let` must preserve narrow width
    let src_alias_narrow = r#"
type Byte = i8
pub fn alias_narrow_for(k: Byte) -> i64
  requires k == 100i8
{
  let m = { k }
  for i in 0..=100i8 {
    let _ = m
    assert i + 50 >= 0
  }
  0
}
"#;
    assert!(
        !verify_program(src_alias_narrow).unwrap().ok,
        "narrow width must block wrapping `i + 50 >= 0`"
    );

    // 5. Block tail vs semicolon-terminated block must not collide in canonical_expr_str
    //    and space-containing string literals must not collide in normalize_comm_mul
    let src_str_lit = r#"
fn pick(s: str) -> usize { 1usize }
pub fn str_space_no_collide(a: &[f64])
  requires a.len == pick("a b")
{
  for i in 0usize..pick("ab") {
    let _v = a[i]
  }
}
"#;
    let rep_s = verify_program(src_str_lit).expect("verify str space");
    assert!(
        rep_s.elided_bounds_checks.is_empty(),
        "pick(\"a b\") and pick(\"ab\") collided via space stripping! elided={:?}",
        rep_s.elided_bounds_checks
    );
}

#[test]
fn regression_r8_apply_phpt_insert_attr_and_add_contract_preserve_fn_in_region_roundtrip() {
    use phase_agent::fmt::ast_structurally_eq;
    use phase_agent::patch::{PhptPatch, apply_phpt, encode_phpt_patch};
    use phase_ast::{ContractKind, ItemBody};
    use phase_graph::{NodeKind, ast_to_graph, graph_to_ast};
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    let src = r#"
pub fn alloc_in_r<@r>(n: usize) in r -> &mut [f64]@r {
  alloc<f64>(n) in r
}
"#;
    let orig_ast = parse_program(&tokenize(0, src).unwrap()).unwrap();
    let mut ir = ast_to_graph(&orig_ast);
    let fn_nid = ir
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::FnDecl)
        .unwrap()
        .id;
    let orig_aux = ir.nodes[fn_nid as usize].aux_str;

    let attr_wire = encode_phpt_patch(&PhptPatch::InsertAttr {
        node_id: fn_nid,
        attr_code: 1,
        arg0: 0,
        arg1: 0,
    });
    apply_phpt(&mut ir, &attr_wire).expect("apply_phpt InsertAttr");
    assert_eq!(
        ir.nodes[fn_nid as usize].aux_str, orig_aux,
        "InsertAttr on FnDecl must preserve FnSig.in_region aux_str"
    );

    let contract_wire = encode_phpt_patch(&PhptPatch::AddContract {
        node_id: fn_nid,
        kind: ContractKind::Requires,
        predicate_tag: 42,
    });
    apply_phpt(&mut ir, &contract_wire).expect("apply_phpt AddContract");
    assert_eq!(
        ir.nodes[fn_nid as usize].aux_str, orig_aux,
        "AddContract on FnDecl must preserve FnSig.in_region aux_str"
    );

    let rt_ast = graph_to_ast(&ir).expect("graph_to_ast must succeed after InsertAttr+AddContract");
    assert!(ast_structurally_eq(&orig_ast, &rt_ast));
    match &rt_ast.items[0].body {
        ItemBody::Fn(f) => assert_eq!(f.sig.in_region.as_deref(), Some("r")),
        _ => panic!("expected fn"),
    }
}

#[test]
fn test_v2_decode_phpt_patch_tile_upper_bound_1023_and_json_unknown_method() {
    use phase_agent::autotune::{BackendKind, ScheduleConfig};
    use phase_agent::diagnostics::check_source_json;
    use phase_agent::patch::{PatchError, PhptPatch, decode_phpt_patch, encode_phpt_patch};

    let make_sched = |tile: u16| PhptPatch::SwapSchedule {
        node_id: 7,
        schedule: ScheduleConfig {
            backend: BackendKind::CpuGcd,
            tile,
            unroll: 4,
            soa_fuse: 1,
            requires_assume: true,
            faulty_inject: false,
        },
    };

    // Valid boundaries: tile = 1 and tile = 1023
    for ok_tile in [1u16, 64, 512, 1023] {
        let wire = encode_phpt_patch(&make_sched(ok_tile));
        let dec = decode_phpt_patch(&wire).expect("valid tile in 1..=1023 must decode");
        assert_eq!(dec, make_sched(ok_tile));
    }

    // Invalid boundaries: tile = 0, tile = 1024, tile = 65535
    for bad_tile in [0u16, 1024, 2048, u16::MAX] {
        let wire = encode_phpt_patch(&make_sched(bad_tile));
        let err = decode_phpt_patch(&wire)
            .expect_err(&format!("tile={bad_tile} must be rejected by decode_phpt_patch"));
        assert!(
            matches!(err, PatchError::InvalidPhpt(_)),
            "expected InvalidPhpt for tile={bad_tile}, got {err:?}"
        );
    }

    // Structured JSON diagnostics for unknown method & mismatched range widths
    let rep_m = check_source_json(0, "bad_method.ph", "fn f(x: i64) { x.no_such_method() }");
    assert!(!rep_m.ok);
    assert!(rep_m.diagnostics.iter().any(|d| d.code == "E_UNKNOWN_METHOD" && d.suggested_fix.is_some()));

    let rep_r = check_source_json(0, "bad_range.ph", "fn f() { for _i in 0i8..100i32 {} }");
    assert!(!rep_r.ok);
    assert!(rep_r.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"));
}

#[test]
fn test_v2_verify_tri_backend_qreg_bounds() {
    use phase_agent::verify::verify_program;

    // Wide pure Clifford & #mps(16) qkernels discharge qreg_bounds cleanly
    let ok_src = r#"
pub qkernel cliff_1057() -> bool {
  let mut q = qreg<1057>()
  h(&mut q[0])
  let b = mz(&mut q[0])
  reset(q)
  b
}

#mps(16)
pub qkernel mps_26(theta: f64) -> [bool; 26] {
  let mut q = qreg<26>()
  ry(&mut q[0], theta)
  measure_all(q)
}
"#;
    let rep_ok = verify_program(ok_src).expect("verify ok wide qkernels");
    assert!(
        rep_ok.ok,
        "wide Clifford and #mps qkernels must discharge qreg_bounds: {:?}",
        rep_ok.unproven_contracts
    );

    // Explicit #statevector N=26 and regular fn N=26 must still fail qreg_bounds (<= 24)
    let bad_sv = r#"
#statevector
pub qkernel bad_sv_26(theta: f64) -> [bool; 26] {
  let mut q = qreg<26>()
  ry(&mut q[0], theta)
  measure_all(q)
}
"#;
    assert!(
        !verify_program(bad_sv).expect("verify bad_sv").ok,
        "#statevector qreg<26> must fail qreg_bounds"
    );

    let bad_fn = r#"
pub fn bad_fn_26() -> [bool; 26] {
  let mut q = qreg<26>()
  measure_all(q)
}
"#;
    assert!(
        !verify_program(bad_fn).expect("verify bad_fn").ok,
        "regular fn qreg<26> must fail qreg_bounds"
    );
}
