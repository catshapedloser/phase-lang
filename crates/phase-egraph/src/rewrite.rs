use serde::{Deserialize, Serialize};

use phase_ast::NodeId;

use crate::egraph::EGraph;
use crate::ir::{EClassId, ENode, EffectMask, PhaseOp, ValueType};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteRecord {
    pub rule_name: String,
    pub target_class: EClassId,
    pub hir_node: Option<NodeId>,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SaturationConfig {
    pub max_iters: usize,
    pub max_nodes: usize,
}

impl Default for SaturationConfig {
    fn default() -> Self {
        Self {
            max_iters: 16,
            max_nodes: 8192,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SaturationStats {
    pub iterations: usize,
    pub saturated: bool,
    pub records: Vec<RewriteRecord>,
}

pub trait RewriteRule {
    fn name(&self) -> &'static str;
    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord>;
}

pub fn default_sound_rewrites() -> Vec<Box<dyn RewriteRule>> {
    vec![
        Box::new(IntAlgebraicIdentity),
        Box::new(IntStrengthReduction),
        Box::new(FastMathFloatIdentity),
        Box::new(FmaFusion),
        Box::new(AssociativeReassoc),
        Box::new(MatMulBiasReluFusion),
    ]
}

pub fn saturate(
    eg: &mut EGraph,
    rules: &[Box<dyn RewriteRule>],
    cfg: SaturationConfig,
) -> SaturationStats {
    let mut stats = SaturationStats::default();
    for iter in 0..cfg.max_iters {
        if eg.total_nodes() >= cfg.max_nodes {
            break;
        }
        let mut iter_records = Vec::new();
        for rule in rules {
            if eg.total_nodes() >= cfg.max_nodes {
                break;
            }
            let recs = rule.apply(eg);
            iter_records.extend(recs);
        }
        eg.rebuild();
        stats.iterations = iter + 1;
        if iter_records.is_empty() {
            stats.saturated = true;
            break;
        }
        stats.records.extend(iter_records);
    }
    stats
}

#[inline]
fn class_is_reorderable_pure(eg: &EGraph, cid: EClassId) -> bool {
    eg.class_effect_mask(cid).is_reorderable_pure()
}

#[inline]
fn class_is_fusion_safe(eg: &EGraph, cid: EClassId) -> bool {
    let mask = eg.class_effect_mask(cid);
    !mask.is_barrier() && !mask.has(phase_hir::effect::TENSOR_AD)
}

fn find_int_const(eg: &EGraph, cid: EClassId) -> Option<(i128, bool, u16)> {
    let cls = eg.class(cid)?;
    for n in &cls.nodes {
        if let PhaseOp::ConstInt { value, signed, bits } = n.op {
            return Some((value, signed, bits));
        }
    }
    None
}

fn find_float_const(eg: &EGraph, cid: EClassId) -> Option<(f64, u16)> {
    let cls = eg.class(cid)?;
    for n in &cls.nodes {
        if let PhaseOp::ConstFloat { bits, width } = n.op {
            return Some((crate::ir::decode_const_float_bits(bits, width), width));
        }
    }
    None
}

/// Integer-only pure algebraic identities (`x + 0 -> x`, `x * 1 -> x`, `x * 0 -> 0`, `x - x -> 0`, `x << 0 -> x`).
pub struct IntAlgebraicIdentity;

impl RewriteRule for IntAlgebraicIdentity {
    fn name(&self) -> &'static str {
        "int_algebraic_identity"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        let mut merges: Vec<(EClassId, EClassId, Option<NodeId>, String)> = Vec::new();
        let mut const_zeros: Vec<(EClassId, bool, u16, Option<NodeId>, String)> = Vec::new();

        for (cid, cls) in eg.canonical_classes() {
            if !class_is_reorderable_pure(eg, cid) {
                continue;
            }
            for node in &cls.nodes {
                if !node.ty.is_integer() || !node.effect_mask.is_reorderable_pure() {
                    continue;
                }
                let (signed, bits) = match node.ty {
                    ValueType::Int { signed, bits } => (signed, bits),
                    _ => continue,
                };
                match (&node.op, node.children.as_slice()) {
                    (PhaseOp::Add, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((0, _, _))) {
                            merges.push((cid, a, node.hir_node, "x + 0 -> x".into()));
                        } else if matches!(find_int_const(eg, a), Some((0, _, _))) {
                            merges.push((cid, b, node.hir_node, "0 + x -> x".into()));
                        }
                    }
                    (PhaseOp::Sub, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((0, _, _))) {
                            merges.push((cid, a, node.hir_node, "x - 0 -> x".into()));
                        } else if eg.find(a) == eg.find(b) && class_is_reorderable_pure(eg, a) {
                            const_zeros.push((cid, signed, bits, node.hir_node, "x - x -> 0".into()));
                        }
                    }
                    (PhaseOp::Mul, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((1, _, _))) {
                            merges.push((cid, a, node.hir_node, "x * 1 -> x".into()));
                        } else if matches!(find_int_const(eg, a), Some((1, _, _))) {
                            merges.push((cid, b, node.hir_node, "1 * x -> x".into()));
                        } else if matches!(find_int_const(eg, b), Some((0, _, _)))
                            && class_is_reorderable_pure(eg, a)
                        {
                            const_zeros.push((cid, signed, bits, node.hir_node, "x * 0 -> 0".into()));
                        } else if matches!(find_int_const(eg, a), Some((0, _, _)))
                            && class_is_reorderable_pure(eg, b)
                        {
                            const_zeros.push((cid, signed, bits, node.hir_node, "0 * x -> 0".into()));
                        }
                    }
                    (PhaseOp::Shl | PhaseOp::Shr, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((0, _, _))) {
                            merges.push((cid, a, node.hir_node, "x << 0 -> x".into()));
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut records = Vec::new();
        for (a, b, hir_node, detail) in merges {
            let (merged, did) = eg.union_sound(a, b);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        for (cid, signed, bits, hir_node, detail) in const_zeros {
            let zero = eg.add(ENode::new(
                PhaseOp::ConstInt {
                    value: 0,
                    signed,
                    bits,
                },
                vec![],
                ValueType::Int { signed, bits },
            ));
            let (merged, did) = eg.union_sound(cid, zero);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        records
    }
}

/// Integer strength reduction: `x * 2^k -> x << k`, unsigned `x / 2^k -> x >> k`.
pub struct IntStrengthReduction;

impl RewriteRule for IntStrengthReduction {
    fn name(&self) -> &'static str {
        "int_strength_reduction"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        let mut adds: Vec<(EClassId, ENode, Option<NodeId>, String)> = Vec::new();

        for (cid, cls) in eg.canonical_classes() {
            if !class_is_fusion_safe(eg, cid) {
                continue;
            }
            for node in &cls.nodes {
                if !node.ty.is_integer()
                    || node.effect_mask.is_barrier()
                    || node.effect_mask.has(phase_hir::effect::REGION_ALLOC | phase_hir::effect::TENSOR_AD)
                {
                    continue;
                }
                let Some(bits) = node.ty.int_bits() else {
                    continue;
                };
                let is_unsigned = node.ty.is_unsigned_int();
                match (&node.op, node.children.as_slice()) {
                    (PhaseOp::Mul, &[a, b]) => {
                        let shift = find_int_const(eg, b)
                            .and_then(|(v, _, _)| pow2_shift(v, bits))
                            .map(|k| (a, k))
                            .or_else(|| {
                                find_int_const(eg, a)
                                    .and_then(|(v, _, _)| pow2_shift(v, bits))
                                    .map(|k| (b, k))
                            });
                        if let Some((base, k)) = shift {
                            let mut shl = ENode::new(PhaseOp::Shl, vec![base], node.ty)
                                .with_effect(node.effect_mask)
                                .with_fast_math(node.fast_math)
                                .with_par_reduce(node.in_par_reduce);
                            shl.mem_epoch = node.mem_epoch;
                            shl.hir_node = node.hir_node;
                            adds.push((
                                cid,
                                shl,
                                node.hir_node,
                                format!("x * {} -> x << {k}", 1u128 << k),
                            ));
                        }
                    }
                    (PhaseOp::Div, &[a, b]) if is_unsigned => {
                        if let Some((v, _, _)) = find_int_const(eg, b) {
                            if let Some(k) = pow2_shift(v, bits) {
                                let mut shr = ENode::new(PhaseOp::Shr, vec![a], node.ty)
                                    .with_effect(node.effect_mask)
                                    .with_fast_math(node.fast_math)
                                    .with_par_reduce(node.in_par_reduce);
                                shr.mem_epoch = node.mem_epoch;
                                shr.hir_node = node.hir_node;
                                adds.push((
                                    cid,
                                    shr,
                                    node.hir_node,
                                    format!("unsigned x / {} -> x >> {k}", 1u128 << k),
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut records = Vec::new();
        for (cid, mut shift_node, hir_node, detail) in adds {
            let bits = shift_node.ty.int_bits().unwrap_or(64);
            let k = detail
                .rsplit(" ")
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1);
            let k_cid = eg.add(ENode::new(
                PhaseOp::ConstInt {
                    value: k as i128,
                    signed: false,
                    bits,
                },
                vec![],
                ValueType::Int {
                    signed: false,
                    bits,
                },
            ));
            shift_node.children.push(k_cid);
            let rhs = eg.add(shift_node);
            let (merged, did) = eg.union_sound(cid, rhs);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        records
    }
}

fn pow2_shift(v: i128, bits: u16) -> Option<u32> {
    if v <= 1 {
        return None;
    }
    let uv = v as u128;
    if uv.is_power_of_two() {
        let k = uv.trailing_zeros();
        if k < bits as u32 {
            return Some(k);
        }
    }
    None
}

/// Float zero/identity simplifications (`x * 0.0 -> 0.0`, `x + 0.0 -> x`, `x * 1.0 -> x`, `x - x -> 0.0`)
/// gated STRICTLY on `fast_math == true` (NEVER in strict IEEE-754 mode or `par reduce` alone).
pub struct FastMathFloatIdentity;

impl RewriteRule for FastMathFloatIdentity {
    fn name(&self) -> &'static str {
        "fast_math_float_identity"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        let mut merges: Vec<(EClassId, EClassId, Option<NodeId>, String)> = Vec::new();
        let mut const_zeros: Vec<(EClassId, u16, Option<NodeId>, String)> = Vec::new();

        for (cid, cls) in eg.canonical_classes() {
            if !class_is_reorderable_pure(eg, cid) {
                continue;
            }
            for node in &cls.nodes {
                if !node.fast_math || !node.effect_mask.is_reorderable_pure() {
                    continue;
                }
                let ValueType::Float(width) = node.ty else {
                    continue;
                };
                match (&node.op, node.children.as_slice()) {
                    (PhaseOp::Add, &[a, b]) => {
                        if matches!(find_float_const(eg, b), Some((v, _)) if v == 0.0 && v.is_sign_positive()) {
                            merges.push((cid, a, node.hir_node, "fast_math: x + 0.0 -> x".into()));
                        } else if matches!(find_float_const(eg, a), Some((v, _)) if v == 0.0 && v.is_sign_positive()) {
                            merges.push((cid, b, node.hir_node, "fast_math: 0.0 + x -> x".into()));
                        }
                    }
                    (PhaseOp::Sub, &[a, b]) => {
                        if matches!(find_float_const(eg, b), Some((v, _)) if v == 0.0 && v.is_sign_positive()) {
                            merges.push((cid, a, node.hir_node, "fast_math: x - 0.0 -> x".into()));
                        } else if eg.find(a) == eg.find(b) && class_is_reorderable_pure(eg, a) {
                            const_zeros.push((
                                cid,
                                width,
                                node.hir_node,
                                "fast_math: x - x -> 0.0".into(),
                            ));
                        }
                    }
                    (PhaseOp::Mul, &[a, b]) => {
                        if matches!(find_float_const(eg, b), Some((v, _)) if v == 1.0) {
                            merges.push((cid, a, node.hir_node, "fast_math: x * 1.0 -> x".into()));
                        } else if matches!(find_float_const(eg, a), Some((v, _)) if v == 1.0) {
                            merges.push((cid, b, node.hir_node, "fast_math: 1.0 * x -> x".into()));
                        } else if matches!(find_float_const(eg, b), Some((v, _)) if v == 0.0 && v.is_sign_positive())
                            && class_is_reorderable_pure(eg, a)
                        {
                            const_zeros.push((
                                cid,
                                width,
                                node.hir_node,
                                "fast_math: x * 0.0 -> 0.0".into(),
                            ));
                        } else if matches!(find_float_const(eg, a), Some((v, _)) if v == 0.0 && v.is_sign_positive())
                            && class_is_reorderable_pure(eg, b)
                        {
                            const_zeros.push((
                                cid,
                                width,
                                node.hir_node,
                                "fast_math: 0.0 * x -> 0.0".into(),
                            ));
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut records = Vec::new();
        for (a, b, hir_node, detail) in merges {
            let (merged, did) = eg.union_sound(a, b);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        for (cid, width, hir_node, detail) in const_zeros {
            let zero = eg.add(
                ENode::new(
                    PhaseOp::ConstFloat {
                        bits: crate::ir::encode_const_float_bits(0.0, width),
                        width,
                    },
                    vec![],
                    ValueType::Float(width),
                )
                .with_fast_math(true),
            );
            let (merged, did) = eg.union_sound(cid, zero);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        records
    }
}

/// FMA fusion (`a * b + c -> fma(a, b, c)`), gated strictly on `fast_math == true || in_par_reduce == true` for floats.
pub struct FmaFusion;

impl RewriteRule for FmaFusion {
    fn name(&self) -> &'static str {
        "fma_fusion"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        let mut to_add: Vec<(EClassId, ENode, Option<NodeId>, String)> = Vec::new();

        for (cid, cls) in eg.canonical_classes() {
            if !class_is_fusion_safe(eg, cid) {
                continue;
            }
            for add_node in &cls.nodes {
                if add_node.op != PhaseOp::Add || add_node.children.len() != 2 {
                    continue;
                }
                if add_node.effect_mask.is_barrier()
                    || add_node
                        .effect_mask
                        .has(phase_hir::effect::REGION_ALLOC | phase_hir::effect::TENSOR_AD)
                {
                    continue;
                }
                if !add_node.ty.is_float() {
                    continue;
                }
                if !(add_node.fast_math || add_node.in_par_reduce) {
                    continue;
                }
                let lhs = add_node.children[0];
                let rhs = add_node.children[1];
                if !class_is_fusion_safe(eg, lhs) || !class_is_fusion_safe(eg, rhs) {
                    continue;
                }

                for (idx, &(mul_cid, acc_cid)) in [(lhs, rhs), (rhs, lhs)].iter().enumerate() {
                    let reordered = idx == 1;
                    if reordered && eg.class_effect_mask(acc_cid).may_trap() {
                        continue;
                    }
                    let Some(mul_cls) = eg.class(mul_cid) else {
                        continue;
                    };
                    for mul_node in &mul_cls.nodes {
                        if mul_node.op == PhaseOp::Mul
                            && mul_node.children.len() == 2
                            && !mul_node.effect_mask.is_barrier()
                            && !mul_node
                                .effect_mask
                                .has(phase_hir::effect::REGION_ALLOC | phase_hir::effect::TENSOR_AD)
                        {
                            // Prevent flag escalation: intersection of both nodes' FP contract flags.
                            let fused_fast = add_node.fast_math && mul_node.fast_math;
                            let fused_par = add_node.in_par_reduce && mul_node.in_par_reduce;
                            if !(fused_fast || fused_par) {
                                continue;
                            }
                            let a = mul_node.children[0];
                            let b = mul_node.children[1];
                            if !class_is_fusion_safe(eg, a) || !class_is_fusion_safe(eg, b) {
                                continue;
                            }
                            let fma = ENode::new(PhaseOp::Fma, vec![a, b, acc_cid], add_node.ty)
                                .with_fast_math(fused_fast)
                                .with_par_reduce(fused_par)
                                .with_effect(EffectMask::from_raw(
                                    add_node.effect_mask.bits() | mul_node.effect_mask.bits(),
                                ));
                            let mut fma = fma;
                            fma.hir_node = add_node.hir_node;
                            let reason = if fused_fast {
                                "fast_math"
                            } else {
                                "par_reduce"
                            };
                            to_add.push((
                                cid,
                                fma,
                                add_node.hir_node,
                                format!("{reason}: a * b + c -> fma(a, b, c)"),
                            ));
                        }
                    }
                }
            }
        }

        let mut records = Vec::new();
        for (cid, fma_node, hir_node, detail) in to_add {
            let fma_id = eg.add(fma_node);
            let (merged, did) = eg.union_sound(cid, fma_id);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        records
    }
}

/// Associative reassociation: `(a + b) + c <-> a + (b + c)` and `(a * b) * c <-> a * (b * c)`.
/// For floats, gated strictly on `fast_math == true || in_par_reduce == true`.
pub struct AssociativeReassoc;

impl RewriteRule for AssociativeReassoc {
    fn name(&self) -> &'static str {
        "associative_reassoc"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        const MAX_CLASS_NODES: usize = 24;
        const MAX_NEW_PER_ITER: usize = 512;
        let mut to_add: Vec<(EClassId, ENode, ENode, Option<NodeId>, String)> = Vec::new();

        'outer_classes: for (cid, cls) in eg.canonical_classes() {
            if cls.nodes.len() >= MAX_CLASS_NODES || !class_is_reorderable_pure(eg, cid) {
                continue;
            }
            for outer in &cls.nodes {
                if !matches!(outer.op, PhaseOp::Add | PhaseOp::Mul)
                    || outer.children.len() != 2
                    || !outer.effect_mask.is_reorderable_pure()
                {
                    continue;
                }
                if outer.ty.is_float() && !(outer.fast_math || outer.in_par_reduce) {
                    continue;
                }
                if !outer.ty.is_integer() && !outer.ty.is_float() {
                    continue;
                }
                let x = outer.children[0];
                let y = outer.children[1];
                if !class_is_reorderable_pure(eg, x) || !class_is_reorderable_pure(eg, y) {
                    continue;
                }

                // `(a op b) op c -> a op (b op c)`
                if let Some(x_cls) = eg.class(x) {
                    for inner in &x_cls.nodes {
                        if inner.op == outer.op
                            && inner.children.len() == 2
                            && inner.effect_mask.is_reorderable_pure()
                        {
                            let eff_fast = outer.fast_math && inner.fast_math;
                            let eff_par = outer.in_par_reduce && inner.in_par_reduce;
                            if outer.ty.is_float() && !(eff_fast || eff_par) {
                                continue;
                            }
                            let a = inner.children[0];
                            let b = inner.children[1];
                            let c = y;
                            let combined_eff = outer.effect_mask.union(inner.effect_mask);
                            let bc = ENode::new(outer.op.clone(), vec![b, c], outer.ty)
                                .with_fast_math(eff_fast)
                                .with_par_reduce(eff_par)
                                .with_effect(combined_eff);
                            let abc = ENode::new(outer.op.clone(), vec![a], outer.ty)
                                .with_fast_math(eff_fast)
                                .with_par_reduce(eff_par)
                                .with_effect(combined_eff);
                            let reason = if outer.ty.is_integer() {
                                "int"
                            } else if eff_fast {
                                "fast_math"
                            } else {
                                "par_reduce"
                            };
                            to_add.push((
                                cid,
                                bc,
                                abc,
                                outer.hir_node,
                                format!("{reason}: (a op b) op c -> a op (b op c)"),
                            ));
                            if to_add.len() >= MAX_NEW_PER_ITER {
                                break 'outer_classes;
                            }
                        }
                    }
                }
            }
        }

        let mut records = Vec::new();
        for (cid, inner_node, mut outer_node, hir_node, detail) in to_add {
            if eg.total_nodes() >= 8192 {
                break;
            }
            let inner_id = eg.add(inner_node);
            outer_node.children.push(inner_id);
            let outer_id = eg.add(outer_node);
            let (merged, did) = eg.union_sound(cid, outer_id);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        records
    }
}

/// Fuses `MatMul + Bias + ReLU` into `FusedMatMulBiasRelu(A, B, Bias)` for SME2 32x32 FMOPA + ZA-drain.
/// Strictly gated on `fast_math == true`, preserves `effect_mask`, forbids `REGION_ALLOC` on inputs
/// or extra allocations on `Add`/`Relu`, and refuses to reorder trapping `bias` across `MatMul(A, B)`.
pub struct MatMulBiasReluFusion;

#[inline]
fn class_is_matmul_input_safe(eg: &EGraph, cid: EClassId) -> bool {
    let mask = eg.class_effect_mask(cid);
    !mask.is_barrier()
        && !mask.has(phase_hir::effect::REGION_ALLOC | phase_hir::effect::TENSOR_AD)
}

impl RewriteRule for MatMulBiasReluFusion {
    fn name(&self) -> &'static str {
        "matmul_bias_relu_fusion"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        let mut to_add: Vec<(EClassId, ENode, Option<NodeId>, String)> = Vec::new();

        for (cid, cls) in eg.canonical_classes() {
            if !class_is_fusion_safe(eg, cid) {
                continue;
            }
            for top in &cls.nodes {
                if !top.fast_math
                    || top.effect_mask.is_barrier()
                    || top.effect_mask.has(phase_hir::effect::TENSOR_AD)
                {
                    continue;
                }
                match (&top.op, top.children.as_slice()) {
                    // Pattern 1: Relu(Add(MatMul(a, b), bias)) or Relu(BiasAdd(MatMul(a, b), bias))
                    (PhaseOp::Relu, &[inner_id]) if class_is_fusion_safe(eg, inner_id) => {
                        let Some(inner_cls) = eg.class(inner_id) else {
                            continue;
                        };
                        for mid in &inner_cls.nodes {
                            if !matches!(mid.op, PhaseOp::Add | PhaseOp::BiasAdd)
                                || mid.children.len() != 2
                                || !mid.fast_math
                                || mid.effect_mask.is_barrier()
                                || mid.effect_mask.has(phase_hir::effect::TENSOR_AD)
                            {
                                continue;
                            }
                            let c0 = mid.children[0];
                            let c1 = mid.children[1];
                            let pairs: &[(EClassId, EClassId, bool)] = if mid.op == PhaseOp::BiasAdd
                            {
                                &[(c0, c1, false)]
                            } else {
                                &[(c0, c1, false), (c1, c0, true)]
                            };
                            for &(mm_cid, bias_cid, reordered) in pairs {
                                if !class_is_fusion_safe(eg, mm_cid)
                                    || !class_is_matmul_input_safe(eg, bias_cid)
                                {
                                    continue;
                                }
                                if reordered
                                    && (eg.class_effect_mask(bias_cid).may_trap()
                                        || eg.class_effect_mask(mm_cid).may_trap())
                                {
                                    continue;
                                }
                                let Some(mm_cls) = eg.class(mm_cid) else {
                                    continue;
                                };
                                for mm in &mm_cls.nodes {
                                    if mm.op == PhaseOp::MatMul
                                        && mm.children.len() == 2
                                        && mm.fast_math
                                        && !mm.effect_mask.is_barrier()
                                        && !mm.effect_mask.has(phase_hir::effect::TENSOR_AD)
                                    {
                                        // Forbid unexpected REGION_ALLOC on Add/Relu unless inherited from MatMul's output alloc.
                                        if !mm.effect_mask.has(phase_hir::effect::REGION_ALLOC)
                                            && (top.effect_mask.has(phase_hir::effect::REGION_ALLOC)
                                                || mid
                                                    .effect_mask
                                                    .has(phase_hir::effect::REGION_ALLOC))
                                        {
                                            continue;
                                        }
                                        let a = mm.children[0];
                                        let b = mm.children[1];
                                        if !class_is_matmul_input_safe(eg, a)
                                            || !class_is_matmul_input_safe(eg, b)
                                        {
                                            continue;
                                        }
                                        let fused_eff = top
                                            .effect_mask
                                            .union(mid.effect_mask)
                                            .union(mm.effect_mask);
                                        let mut fused = ENode::new(
                                            PhaseOp::FusedMatMulBiasRelu,
                                            vec![a, b, bias_cid],
                                            top.ty,
                                        )
                                        .with_effect(fused_eff)
                                        .with_fast_math(true)
                                        .with_tile_hint(mm.tile_hint.or(top.tile_hint))
                                        .with_shape_hint(mm.shape_hint.or(top.shape_hint));
                                        fused.mem_epoch = mm.mem_epoch.max(top.mem_epoch);
                                        fused.hir_node = top.hir_node.or(mm.hir_node);
                                        to_add.push((
                                            cid,
                                            fused,
                                            top.hir_node.or(mm.hir_node),
                                            "Relu(MatMul(A, B) + Bias) -> FusedMatMulBiasRelu (SME2 32x32 FMOPA)".into(),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    // Pattern 2: BiasRelu(MatMul(a, b), bias)
                    (PhaseOp::BiasRelu, &[mm_cid, bias_cid])
                        if class_is_fusion_safe(eg, mm_cid)
                            && class_is_matmul_input_safe(eg, bias_cid) =>
                    {
                        let Some(mm_cls) = eg.class(mm_cid) else {
                            continue;
                        };
                        for mm in &mm_cls.nodes {
                            if mm.op == PhaseOp::MatMul
                                && mm.children.len() == 2
                                && mm.fast_math
                                && !mm.effect_mask.is_barrier()
                                && !mm.effect_mask.has(phase_hir::effect::TENSOR_AD)
                            {
                                if !mm.effect_mask.has(phase_hir::effect::REGION_ALLOC)
                                    && top.effect_mask.has(phase_hir::effect::REGION_ALLOC)
                                {
                                    continue;
                                }
                                let a = mm.children[0];
                                let b = mm.children[1];
                                if !class_is_matmul_input_safe(eg, a)
                                    || !class_is_matmul_input_safe(eg, b)
                                {
                                    continue;
                                }
                                let fused_eff = top.effect_mask.union(mm.effect_mask);
                                let mut fused = ENode::new(
                                    PhaseOp::FusedMatMulBiasRelu,
                                    vec![a, b, bias_cid],
                                    top.ty,
                                )
                                .with_effect(fused_eff)
                                .with_fast_math(true)
                                .with_tile_hint(mm.tile_hint.or(top.tile_hint))
                                .with_shape_hint(mm.shape_hint.or(top.shape_hint));
                                fused.mem_epoch = mm.mem_epoch.max(top.mem_epoch);
                                fused.hir_node = top.hir_node.or(mm.hir_node);
                                to_add.push((
                                    cid,
                                    fused,
                                    top.hir_node.or(mm.hir_node),
                                    "BiasRelu(MatMul(A, B), Bias) -> FusedMatMulBiasRelu (SME2 32x32 FMOPA)".into(),
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut records = Vec::new();
        for (cid, fused_node, hir_node, detail) in to_add {
            let fused_id = eg.add(fused_node);
            let (merged, did) = eg.union_sound(cid, fused_id);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        records
    }
}
