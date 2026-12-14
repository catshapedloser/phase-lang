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
        Box::new(IntConstFold),
        Box::new(IntAlgebraicIdentity),
        Box::new(IntBitTwiddle),
        Box::new(IntStrengthReduction),
        Box::new(FloatStrengthReduction),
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

#[inline]
pub(crate) fn wrap_int_width(val: i128, signed: bool, bits: u16) -> i128 {
    if bits == 0 || bits > 64 {
        return val;
    }
    let mask: u128 = if bits == 64 {
        u64::MAX as u128
    } else {
        (1u128 << bits) - 1
    };
    let u = (val as u128) & mask;
    if signed {
        let sign_bit = 1u128 << (bits - 1);
        if (u & sign_bit) != 0 {
            let ext = u | (!mask);
            ext as i128
        } else {
            u as i128
        }
    } else {
        u as i128
    }
}

#[inline]
fn all_ones_int(signed: bool, bits: u16) -> i128 {
    if signed {
        -1
    } else if bits >= 64 {
        u64::MAX as i128
    } else if bits == 0 {
        0
    } else {
        ((1u128 << bits) - 1) as i128
    }
}

fn find_bool_const(eg: &EGraph, cid: EClassId) -> Option<bool> {
    let cls = eg.class(cid)?;
    for n in &cls.nodes {
        if let PhaseOp::ConstBool(b) = n.op {
            return Some(b);
        }
    }
    None
}

/// Exact width-aware wrapping integer & boolean constant folding.
/// Never folds potentially trapping divisions (`rhs == 0`, signed `MIN / -1`) or
/// out-of-range shifts (`rhs < 0 || rhs >= bits`).
pub struct IntConstFold;

impl RewriteRule for IntConstFold {
    fn name(&self) -> &'static str {
        "int_const_fold"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        let mut int_folds: Vec<(EClassId, i128, bool, u16, Option<NodeId>, String)> = Vec::new();
        let mut bool_folds: Vec<(EClassId, bool, Option<NodeId>, String)> = Vec::new();

        for (cid, cls) in eg.canonical_classes() {
            if !class_is_reorderable_pure(eg, cid) {
                continue;
            }
            if find_int_const(eg, cid).is_some() || find_bool_const(eg, cid).is_some() {
                continue;
            }
            for node in &cls.nodes {
                if !node.effect_mask.is_reorderable_pure() {
                    continue;
                }
                if node.ty == ValueType::Bool {
                    if let (PhaseOp::Not, &[a]) = (&node.op, node.children.as_slice()) {
                        if let Some(bv) = find_bool_const(eg, a) {
                            bool_folds.push((cid, !bv, node.hir_node, "const_fold: !bool".into()));
                            break;
                        }
                    }
                    continue;
                }
                let ValueType::Int { signed, bits } = node.ty else {
                    continue;
                };
                if bits == 0 || bits > 64 {
                    continue;
                }
                let folded: Option<(i128, &'static str)> = match (&node.op, node.children.as_slice())
                {
                    (PhaseOp::Neg, &[a]) => find_int_const(eg, a)
                        .map(|(v, _, _)| (wrap_int_width(-v, signed, bits), "const_fold: -c")),
                    (PhaseOp::Not, &[a]) => find_int_const(eg, a)
                        .map(|(v, _, _)| (wrap_int_width(!v, signed, bits), "const_fold: ~c")),
                    (PhaseOp::Add, &[a, b]) => match (find_int_const(eg, a), find_int_const(eg, b)) {
                        (Some((lv, _, _)), Some((rv, _, _))) => Some((
                            wrap_int_width(lv.wrapping_add(rv), signed, bits),
                            "const_fold: c1 + c2",
                        )),
                        _ => None,
                    },
                    (PhaseOp::Sub, &[a, b]) => match (find_int_const(eg, a), find_int_const(eg, b)) {
                        (Some((lv, _, _)), Some((rv, _, _))) => Some((
                            wrap_int_width(lv.wrapping_sub(rv), signed, bits),
                            "const_fold: c1 - c2",
                        )),
                        _ => None,
                    },
                    (PhaseOp::Mul, &[a, b]) => match (find_int_const(eg, a), find_int_const(eg, b)) {
                        (Some((lv, _, _)), Some((rv, _, _))) => Some((
                            wrap_int_width(lv.wrapping_mul(rv), signed, bits),
                            "const_fold: c1 * c2",
                        )),
                        _ => None,
                    },
                    (PhaseOp::BitAnd, &[a, b]) => {
                        match (find_int_const(eg, a), find_int_const(eg, b)) {
                            (Some((lv, _, _)), Some((rv, _, _))) => {
                                Some((wrap_int_width(lv & rv, signed, bits), "const_fold: c1 & c2"))
                            }
                            _ => None,
                        }
                    }
                    (PhaseOp::BitOr, &[a, b]) => {
                        match (find_int_const(eg, a), find_int_const(eg, b)) {
                            (Some((lv, _, _)), Some((rv, _, _))) => {
                                Some((wrap_int_width(lv | rv, signed, bits), "const_fold: c1 | c2"))
                            }
                            _ => None,
                        }
                    }
                    (PhaseOp::BitXor, &[a, b]) => {
                        match (find_int_const(eg, a), find_int_const(eg, b)) {
                            (Some((lv, _, _)), Some((rv, _, _))) => {
                                Some((wrap_int_width(lv ^ rv, signed, bits), "const_fold: c1 ^ c2"))
                            }
                            _ => None,
                        }
                    }
                    (PhaseOp::Shl, &[a, b]) => match (find_int_const(eg, a), find_int_const(eg, b)) {
                        (Some((lv, _, _)), Some((rv, rs, rb))) => {
                            let wr = wrap_int_width(rv, rs, rb);
                            if wr >= 0 && wr < bits as i128 {
                                Some((
                                    wrap_int_width(lv << (wr as u32), signed, bits),
                                    "const_fold: c1 << c2",
                                ))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    },
                    (PhaseOp::Shr, &[a, b]) => match (find_int_const(eg, a), find_int_const(eg, b)) {
                        (Some((lv, _, _)), Some((rv, rs, rb))) => {
                            let wr = wrap_int_width(rv, rs, rb);
                            if wr >= 0 && wr < bits as i128 {
                                let wl = wrap_int_width(lv, signed, bits);
                                let res = if signed {
                                    wrap_int_width(wl >> (wr as u32), true, bits)
                                } else {
                                    ((wl as u128) >> (wr as u32)) as i128
                                };
                                Some((res, "const_fold: c1 >> c2"))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    },
                    (PhaseOp::Div, &[a, b]) => match (find_int_const(eg, a), find_int_const(eg, b)) {
                        (Some((lv, _, _)), Some((rv, _, _))) => {
                            let wl = wrap_int_width(lv, signed, bits);
                            let wr = wrap_int_width(rv, signed, bits);
                            let min_s = -(1i128 << (bits - 1));
                            if wr != 0 && !(signed && wl == min_s && wr == -1) {
                                Some((
                                    wrap_int_width(wl / wr, signed, bits),
                                    "const_fold: c1 / c2",
                                ))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    },
                    (PhaseOp::Rem, &[a, b]) => match (find_int_const(eg, a), find_int_const(eg, b)) {
                        (Some((lv, _, _)), Some((rv, _, _))) => {
                            let wl = wrap_int_width(lv, signed, bits);
                            let wr = wrap_int_width(rv, signed, bits);
                            let min_s = -(1i128 << (bits - 1));
                            if wr != 0 && !(signed && wl == min_s && wr == -1) {
                                Some((
                                    wrap_int_width(wl % wr, signed, bits),
                                    "const_fold: c1 % c2",
                                ))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((v, label)) = folded {
                    int_folds.push((cid, v, signed, bits, node.hir_node, label.into()));
                    break;
                }
            }
        }

        let mut records = Vec::new();
        for (cid, value, signed, bits, hir_node, detail) in int_folds {
            let c_id = eg.add(ENode::new(
                PhaseOp::ConstInt {
                    value,
                    signed,
                    bits,
                },
                vec![],
                ValueType::Int { signed, bits },
            ));
            let (merged, did) = eg.union_sound(cid, c_id);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        for (cid, bv, hir_node, detail) in bool_folds {
            let c_id = eg.add(ENode::new(PhaseOp::ConstBool(bv), vec![], ValueType::Bool));
            let (merged, did) = eg.union_sound(cid, c_id);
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

/// Integer-only pure algebraic identities (`x + 0 -> x`, `x * 1 -> x`, `x * 0 -> 0`, `x - x -> 0`,
/// `x << 0 -> x`, `-(-x) -> x`, `x + (-x) -> 0`, `0 - x -> -x`, `x * (-1) -> -x`, `x - (-y) -> x + y`,
/// `x + (-y) -> x - y`, `x / 1 -> x`, `x % 1 -> 0`, `x + x -> x << 1`, `a*c ± b*c -> (a ± b)*c`).
pub struct IntAlgebraicIdentity;

impl RewriteRule for IntAlgebraicIdentity {
    fn name(&self) -> &'static str {
        "int_algebraic_identity"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        const MAX_CLASS_NODES: usize = 24;
        const MAX_FACTOR_PER_ITER: usize = 256;
        let mut merges: Vec<(EClassId, EClassId, Option<NodeId>, String)> = Vec::new();
        let mut const_zeros: Vec<(EClassId, bool, u16, Option<NodeId>, String)> = Vec::new();
        let mut new_nodes: Vec<(EClassId, ENode, Option<NodeId>, String)> = Vec::new();
        let mut shl1_adds: Vec<(EClassId, EClassId, ValueType, EffectMask, u64, Option<NodeId>)> =
            Vec::new();
        let mut factor_adds: Vec<(
            EClassId,
            PhaseOp,
            EClassId,
            EClassId,
            EClassId,
            ValueType,
            Option<NodeId>,
            String,
        )> = Vec::new();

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
                let all_ones = all_ones_int(signed, bits);
                match (&node.op, node.children.as_slice()) {
                    (PhaseOp::Neg, &[a]) => {
                        if let Some(ac) = eg.class(a) {
                            for inner in &ac.nodes {
                                if inner.op == PhaseOp::Neg
                                    && inner.children.len() == 1
                                    && inner.effect_mask.is_reorderable_pure()
                                {
                                    merges.push((
                                        cid,
                                        inner.children[0],
                                        node.hir_node,
                                        "-(-x) -> x".into(),
                                    ));
                                }
                            }
                        }
                    }
                    (PhaseOp::Add, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((0, _, _))) {
                            merges.push((cid, a, node.hir_node, "x + 0 -> x".into()));
                        } else if matches!(find_int_const(eg, a), Some((0, _, _))) {
                            merges.push((cid, b, node.hir_node, "0 + x -> x".into()));
                        } else if eg.find(a) == eg.find(b)
                            && class_is_reorderable_pure(eg, a)
                            && bits >= 2
                        {
                            shl1_adds.push((
                                cid,
                                a,
                                node.ty,
                                node.effect_mask,
                                node.mem_epoch,
                                node.hir_node,
                            ));
                        } else {
                            // x + (-x) -> 0 and x + (-y) -> x - y
                            if let Some(bc) = eg.class(b) {
                                for bn in &bc.nodes {
                                    if bn.op == PhaseOp::Neg
                                        && bn.children.len() == 1
                                        && bn.effect_mask.is_reorderable_pure()
                                    {
                                        if eg.find(bn.children[0]) == eg.find(a) {
                                            const_zeros.push((
                                                cid,
                                                signed,
                                                bits,
                                                node.hir_node,
                                                "x + (-x) -> 0".into(),
                                            ));
                                        } else if cls.nodes.len() < MAX_CLASS_NODES {
                                            let mut sub = ENode::new(
                                                PhaseOp::Sub,
                                                vec![a, bn.children[0]],
                                                node.ty,
                                            )
                                            .with_effect(node.effect_mask);
                                            sub.hir_node = node.hir_node;
                                            new_nodes.push((
                                                cid,
                                                sub,
                                                node.hir_node,
                                                "x + (-y) -> x - y".into(),
                                            ));
                                        }
                                    }
                                }
                            }
                            if let Some(ac) = eg.class(a) {
                                for an in &ac.nodes {
                                    if an.op == PhaseOp::Neg
                                        && an.children.len() == 1
                                        && an.effect_mask.is_reorderable_pure()
                                        && eg.find(an.children[0]) == eg.find(b)
                                    {
                                        const_zeros.push((
                                            cid,
                                            signed,
                                            bits,
                                            node.hir_node,
                                            "(-x) + x -> 0".into(),
                                        ));
                                    }
                                }
                            }
                            // Distributive factoring: a*c + b*c -> (a + b) * c
                            if cls.nodes.len() < MAX_CLASS_NODES
                                && factor_adds.len() < MAX_FACTOR_PER_ITER
                            {
                                if let (Some(ac), Some(bc)) = (eg.class(a), eg.class(b)) {
                                    'fac_add: for an in &ac.nodes {
                                        if an.op != PhaseOp::Mul
                                            || an.children.len() != 2
                                            || !an.effect_mask.is_reorderable_pure()
                                        {
                                            continue;
                                        }
                                        for bn in &bc.nodes {
                                            if bn.op != PhaseOp::Mul
                                                || bn.children.len() != 2
                                                || !bn.effect_mask.is_reorderable_pure()
                                            {
                                                continue;
                                            }
                                            let (a0, a1) = (an.children[0], an.children[1]);
                                            let (b0, b1) = (bn.children[0], bn.children[1]);
                                            let common = if eg.find(a1) == eg.find(b1) {
                                                Some((a0, b0, a1))
                                            } else if eg.find(a0) == eg.find(b0) {
                                                Some((a1, b1, a0))
                                            } else if eg.find(a1) == eg.find(b0) {
                                                Some((a0, b1, a1))
                                            } else if eg.find(a0) == eg.find(b1) {
                                                Some((a1, b0, a0))
                                            } else {
                                                None
                                            };
                                            if let Some((lhs_f, rhs_f, fac)) = common {
                                                factor_adds.push((
                                                    cid,
                                                    PhaseOp::Add,
                                                    lhs_f,
                                                    rhs_f,
                                                    fac,
                                                    node.ty,
                                                    node.hir_node,
                                                    "a*c + b*c -> (a + b)*c".into(),
                                                ));
                                                break 'fac_add;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (PhaseOp::Sub, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((0, _, _))) {
                            merges.push((cid, a, node.hir_node, "x - 0 -> x".into()));
                        } else if matches!(find_int_const(eg, a), Some((0, _, _))) {
                            let mut neg =
                                ENode::new(PhaseOp::Neg, vec![b], node.ty).with_effect(node.effect_mask);
                            neg.hir_node = node.hir_node;
                            new_nodes.push((cid, neg, node.hir_node, "0 - x -> -x".into()));
                        } else if eg.find(a) == eg.find(b) && class_is_reorderable_pure(eg, a) {
                            const_zeros.push((cid, signed, bits, node.hir_node, "x - x -> 0".into()));
                        } else {
                            // x - (-y) -> x + y
                            if let Some(bc) = eg.class(b) {
                                for bn in &bc.nodes {
                                    if bn.op == PhaseOp::Neg
                                        && bn.children.len() == 1
                                        && bn.effect_mask.is_reorderable_pure()
                                        && cls.nodes.len() < MAX_CLASS_NODES
                                    {
                                        let mut add = ENode::new(
                                            PhaseOp::Add,
                                            vec![a, bn.children[0]],
                                            node.ty,
                                        )
                                        .with_effect(node.effect_mask);
                                        add.hir_node = node.hir_node;
                                        new_nodes.push((
                                            cid,
                                            add,
                                            node.hir_node,
                                            "x - (-y) -> x + y".into(),
                                        ));
                                    }
                                }
                            }
                            // Distributive factoring: a*c - b*c -> (a - b) * c
                            if cls.nodes.len() < MAX_CLASS_NODES
                                && factor_adds.len() < MAX_FACTOR_PER_ITER
                            {
                                if let (Some(ac), Some(bc)) = (eg.class(a), eg.class(b)) {
                                    'fac_sub: for an in &ac.nodes {
                                        if an.op != PhaseOp::Mul
                                            || an.children.len() != 2
                                            || !an.effect_mask.is_reorderable_pure()
                                        {
                                            continue;
                                        }
                                        for bn in &bc.nodes {
                                            if bn.op != PhaseOp::Mul
                                                || bn.children.len() != 2
                                                || !bn.effect_mask.is_reorderable_pure()
                                            {
                                                continue;
                                            }
                                            let (a0, a1) = (an.children[0], an.children[1]);
                                            let (b0, b1) = (bn.children[0], bn.children[1]);
                                            let common = if eg.find(a1) == eg.find(b1) {
                                                Some((a0, b0, a1))
                                            } else if eg.find(a0) == eg.find(b0) {
                                                Some((a1, b1, a0))
                                            } else if eg.find(a1) == eg.find(b0) {
                                                Some((a0, b1, a1))
                                            } else if eg.find(a0) == eg.find(b1) {
                                                Some((a1, b0, a0))
                                            } else {
                                                None
                                            };
                                            if let Some((lhs_f, rhs_f, fac)) = common {
                                                factor_adds.push((
                                                    cid,
                                                    PhaseOp::Sub,
                                                    lhs_f,
                                                    rhs_f,
                                                    fac,
                                                    node.ty,
                                                    node.hir_node,
                                                    "a*c - b*c -> (a - b)*c".into(),
                                                ));
                                                break 'fac_sub;
                                            }
                                        }
                                    }
                                }
                            }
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
                        } else if matches!(find_int_const(eg, b), Some((v, _, _)) if wrap_int_width(v, signed, bits) == all_ones)
                        {
                            let mut neg =
                                ENode::new(PhaseOp::Neg, vec![a], node.ty).with_effect(node.effect_mask);
                            neg.hir_node = node.hir_node;
                            new_nodes.push((cid, neg, node.hir_node, "x * (-1) -> -x".into()));
                        } else if matches!(find_int_const(eg, a), Some((v, _, _)) if wrap_int_width(v, signed, bits) == all_ones)
                        {
                            let mut neg =
                                ENode::new(PhaseOp::Neg, vec![b], node.ty).with_effect(node.effect_mask);
                            neg.hir_node = node.hir_node;
                            new_nodes.push((cid, neg, node.hir_node, "(-1) * x -> -x".into()));
                        }
                    }
                    (PhaseOp::Div, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((1, _, _))) {
                            merges.push((cid, a, node.hir_node, "x / 1 -> x".into()));
                        }
                    }
                    (PhaseOp::Rem, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((1, _, _)))
                            && class_is_reorderable_pure(eg, a)
                        {
                            const_zeros.push((cid, signed, bits, node.hir_node, "x % 1 -> 0".into()));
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
        for (cid, node, hir_node, detail) in new_nodes {
            let rhs = eg.add(node);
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
        for (cid, base, ty, eff, mem_epoch, hir_node) in shl1_adds {
            let bits = ty.int_bits().unwrap_or(64);
            let one = eg.add(ENode::new(
                PhaseOp::ConstInt {
                    value: 1,
                    signed: false,
                    bits,
                },
                vec![],
                ValueType::Int {
                    signed: false,
                    bits,
                },
            ));
            let mut shl = ENode::new(PhaseOp::Shl, vec![base, one], ty).with_effect(eff);
            shl.mem_epoch = mem_epoch;
            shl.hir_node = hir_node;
            let rhs = eg.add(shl);
            let (merged, did) = eg.union_sound(cid, rhs);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail: "x + x -> x << 1".into(),
                });
            }
        }
        for (cid, op, lhs_f, rhs_f, fac, ty, hir_node, detail) in factor_adds {
            if eg.total_nodes() >= 8192 {
                break;
            }
            let sum_id = eg.add(ENode::new(op, vec![lhs_f, rhs_f], ty));
            let mut prod = ENode::new(PhaseOp::Mul, vec![sum_id, fac], ty);
            prod.hir_node = hir_node;
            let prod_id = eg.add(prod);
            let (merged, did) = eg.union_sound(cid, prod_id);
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

/// Verified bit-twiddling & bitwise superoptimization rewrites (all 100% bit-exact across
/// all integer widths and signedness, strictly respecting pure/non-trapping guards).
pub struct IntBitTwiddle;

impl RewriteRule for IntBitTwiddle {
    fn name(&self) -> &'static str {
        "int_bit_twiddle"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        let mut merges: Vec<(EClassId, EClassId, Option<NodeId>, String)> = Vec::new();
        let mut const_vals: Vec<(EClassId, i128, bool, u16, Option<NodeId>, String)> = Vec::new();
        let mut direct_nodes: Vec<(EClassId, ENode, Option<NodeId>, String)> = Vec::new();
        let mut demorgan_nodes: Vec<(
            EClassId,
            PhaseOp,
            EClassId,
            EClassId,
            ValueType,
            Option<NodeId>,
            String,
        )> = Vec::new();
        let mut shift_combines: Vec<(
            EClassId,
            PhaseOp,
            EClassId,
            u32,
            ValueType,
            Option<NodeId>,
            String,
        )> = Vec::new();

        for (cid, cls) in eg.canonical_classes() {
            if !class_is_reorderable_pure(eg, cid) {
                continue;
            }
            for node in &cls.nodes {
                if !node.effect_mask.is_reorderable_pure() {
                    continue;
                }
                if node.ty == ValueType::Bool {
                    if let (PhaseOp::Not, &[a]) = (&node.op, node.children.as_slice()) {
                        if let Some(ac) = eg.class(a) {
                            for an in &ac.nodes {
                                if an.op == PhaseOp::Not
                                    && an.children.len() == 1
                                    && an.effect_mask.is_reorderable_pure()
                                {
                                    merges.push((cid, an.children[0], node.hir_node, "!!b -> b".into()));
                                }
                            }
                        }
                    }
                    continue;
                }
                let ValueType::Int { signed, bits } = node.ty else {
                    continue;
                };
                if bits == 0 || bits > 64 {
                    continue;
                }
                let all_ones = all_ones_int(signed, bits);
                let is_all_ones = |c: EClassId| -> bool {
                    matches!(find_int_const(eg, c), Some((v, _, _)) if wrap_int_width(v, signed, bits) == all_ones)
                };
                let is_not_of = |cand: EClassId, target: EClassId| -> bool {
                    eg.class(cand).is_some_and(|c| {
                        c.nodes.iter().any(|n| {
                            n.op == PhaseOp::Not
                                && n.children.len() == 1
                                && n.effect_mask.is_reorderable_pure()
                                && eg.find(n.children[0]) == eg.find(target)
                        })
                    })
                };

                match (&node.op, node.children.as_slice()) {
                    (PhaseOp::Not, &[a]) => {
                        if let Some(ac) = eg.class(a) {
                            for an in &ac.nodes {
                                if an.op == PhaseOp::Not
                                    && an.children.len() == 1
                                    && an.effect_mask.is_reorderable_pure()
                                {
                                    merges.push((cid, an.children[0], node.hir_node, "~~x -> x".into()));
                                }
                            }
                        }
                    }
                    (PhaseOp::BitAnd, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((0, _, _)))
                            && class_is_reorderable_pure(eg, a)
                        {
                            const_vals.push((cid, 0, signed, bits, node.hir_node, "x & 0 -> 0".into()));
                        } else if matches!(find_int_const(eg, a), Some((0, _, _)))
                            && class_is_reorderable_pure(eg, b)
                        {
                            const_vals.push((cid, 0, signed, bits, node.hir_node, "0 & x -> 0".into()));
                        } else if eg.find(a) == eg.find(b) {
                            merges.push((cid, a, node.hir_node, "x & x -> x".into()));
                        } else if is_all_ones(b) {
                            merges.push((cid, a, node.hir_node, "x & ~0 -> x".into()));
                        } else if is_all_ones(a) {
                            merges.push((cid, b, node.hir_node, "~0 & x -> x".into()));
                        } else if (is_not_of(b, a) || is_not_of(a, b))
                            && class_is_reorderable_pure(eg, a)
                            && class_is_reorderable_pure(eg, b)
                        {
                            const_vals.push((cid, 0, signed, bits, node.hir_node, "x & ~x -> 0".into()));
                        } else {
                            // Absorption: x & (x | y) -> x
                            if let Some(bc) = eg.class(b) {
                                for bn in &bc.nodes {
                                    if bn.op == PhaseOp::BitOr
                                        && bn.children.len() == 2
                                        && bn.effect_mask.is_reorderable_pure()
                                    {
                                        if (eg.find(bn.children[0]) == eg.find(a)
                                            && class_is_reorderable_pure(eg, bn.children[1]))
                                            || (eg.find(bn.children[1]) == eg.find(a)
                                                && class_is_reorderable_pure(eg, bn.children[0]))
                                        {
                                            merges.push((
                                                cid,
                                                a,
                                                node.hir_node,
                                                "x & (x | y) -> x".into(),
                                            ));
                                        }
                                    }
                                }
                            }
                            if let Some(ac) = eg.class(a) {
                                for an in &ac.nodes {
                                    if an.op == PhaseOp::BitOr
                                        && an.children.len() == 2
                                        && an.effect_mask.is_reorderable_pure()
                                    {
                                        if (eg.find(an.children[0]) == eg.find(b)
                                            && class_is_reorderable_pure(eg, an.children[1]))
                                            || (eg.find(an.children[1]) == eg.find(b)
                                                && class_is_reorderable_pure(eg, an.children[0]))
                                        {
                                            merges.push((
                                                cid,
                                                b,
                                                node.hir_node,
                                                "(x | y) & x -> x".into(),
                                            ));
                                        }
                                    }
                                }
                            }
                            // De Morgan: (~x) & (~y) -> ~(x | y)
                            if let (Some(ac), Some(bc)) = (eg.class(a), eg.class(b)) {
                                'dm_and: for an in &ac.nodes {
                                    if an.op == PhaseOp::Not && an.children.len() == 1 {
                                        for bn in &bc.nodes {
                                            if bn.op == PhaseOp::Not && bn.children.len() == 1 {
                                                demorgan_nodes.push((
                                                    cid,
                                                    PhaseOp::BitOr,
                                                    an.children[0],
                                                    bn.children[0],
                                                    node.ty,
                                                    node.hir_node,
                                                    "(~a) & (~b) -> ~(a | b)".into(),
                                                ));
                                                break 'dm_and;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (PhaseOp::BitOr, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((0, _, _))) {
                            merges.push((cid, a, node.hir_node, "x | 0 -> x".into()));
                        } else if matches!(find_int_const(eg, a), Some((0, _, _))) {
                            merges.push((cid, b, node.hir_node, "0 | x -> x".into()));
                        } else if eg.find(a) == eg.find(b) {
                            merges.push((cid, a, node.hir_node, "x | x -> x".into()));
                        } else if is_all_ones(b) && class_is_reorderable_pure(eg, a) {
                            const_vals.push((
                                cid,
                                all_ones,
                                signed,
                                bits,
                                node.hir_node,
                                "x | ~0 -> ~0".into(),
                            ));
                        } else if is_all_ones(a) && class_is_reorderable_pure(eg, b) {
                            const_vals.push((
                                cid,
                                all_ones,
                                signed,
                                bits,
                                node.hir_node,
                                "~0 | x -> ~0".into(),
                            ));
                        } else if (is_not_of(b, a) || is_not_of(a, b))
                            && class_is_reorderable_pure(eg, a)
                            && class_is_reorderable_pure(eg, b)
                        {
                            const_vals.push((
                                cid,
                                all_ones,
                                signed,
                                bits,
                                node.hir_node,
                                "x | ~x -> ~0".into(),
                            ));
                        } else {
                            // Absorption: x | (x & y) -> x
                            if let Some(bc) = eg.class(b) {
                                for bn in &bc.nodes {
                                    if bn.op == PhaseOp::BitAnd
                                        && bn.children.len() == 2
                                        && bn.effect_mask.is_reorderable_pure()
                                    {
                                        if (eg.find(bn.children[0]) == eg.find(a)
                                            && class_is_reorderable_pure(eg, bn.children[1]))
                                            || (eg.find(bn.children[1]) == eg.find(a)
                                                && class_is_reorderable_pure(eg, bn.children[0]))
                                        {
                                            merges.push((
                                                cid,
                                                a,
                                                node.hir_node,
                                                "x | (x & y) -> x".into(),
                                            ));
                                        }
                                    }
                                }
                            }
                            if let Some(ac) = eg.class(a) {
                                for an in &ac.nodes {
                                    if an.op == PhaseOp::BitAnd
                                        && an.children.len() == 2
                                        && an.effect_mask.is_reorderable_pure()
                                    {
                                        if (eg.find(an.children[0]) == eg.find(b)
                                            && class_is_reorderable_pure(eg, an.children[1]))
                                            || (eg.find(an.children[1]) == eg.find(b)
                                                && class_is_reorderable_pure(eg, an.children[0]))
                                        {
                                            merges.push((
                                                cid,
                                                b,
                                                node.hir_node,
                                                "(x & y) | x -> x".into(),
                                            ));
                                        }
                                    }
                                }
                            }
                            // De Morgan: (~x) | (~y) -> ~(x & y)
                            if let (Some(ac), Some(bc)) = (eg.class(a), eg.class(b)) {
                                'dm_or: for an in &ac.nodes {
                                    if an.op == PhaseOp::Not && an.children.len() == 1 {
                                        for bn in &bc.nodes {
                                            if bn.op == PhaseOp::Not && bn.children.len() == 1 {
                                                demorgan_nodes.push((
                                                    cid,
                                                    PhaseOp::BitAnd,
                                                    an.children[0],
                                                    bn.children[0],
                                                    node.ty,
                                                    node.hir_node,
                                                    "(~a) | (~b) -> ~(a & b)".into(),
                                                ));
                                                break 'dm_or;
                                            }
                                        }
                                    }
                                }
                            }
                            // Unsigned bit-rotate recognition: (x << k) | (x >> (W - k)) -> Rotl(x, k)
                            if !signed && matches!(bits, 8 | 16 | 32 | 64) {
                                if let Some((base, k)) = match_unsigned_rotate(eg, a, b, bits) {
                                    shift_combines.push((
                                        cid,
                                        PhaseOp::Rotl,
                                        base,
                                        k,
                                        node.ty,
                                        node.hir_node,
                                        format!("(x << {k}) | (x >> {}) -> rotl(x, {k})", bits as u32 - k),
                                    ));
                                }
                            }
                        }
                    }
                    (PhaseOp::BitXor, &[a, b]) => {
                        if matches!(find_int_const(eg, b), Some((0, _, _))) {
                            merges.push((cid, a, node.hir_node, "x ^ 0 -> x".into()));
                        } else if matches!(find_int_const(eg, a), Some((0, _, _))) {
                            merges.push((cid, b, node.hir_node, "0 ^ x -> x".into()));
                        } else if eg.find(a) == eg.find(b) && class_is_reorderable_pure(eg, a) {
                            const_vals.push((cid, 0, signed, bits, node.hir_node, "x ^ x -> 0".into()));
                        } else if is_all_ones(b) {
                            let mut notn = ENode::new(PhaseOp::Not, vec![a], node.ty)
                                .with_effect(node.effect_mask);
                            notn.hir_node = node.hir_node;
                            direct_nodes.push((cid, notn, node.hir_node, "x ^ ~0 -> ~x".into()));
                        } else if is_all_ones(a) {
                            let mut notn = ENode::new(PhaseOp::Not, vec![b], node.ty)
                                .with_effect(node.effect_mask);
                            notn.hir_node = node.hir_node;
                            direct_nodes.push((cid, notn, node.hir_node, "~0 ^ x -> ~x".into()));
                        } else if (is_not_of(b, a) || is_not_of(a, b))
                            && class_is_reorderable_pure(eg, a)
                            && class_is_reorderable_pure(eg, b)
                        {
                            const_vals.push((
                                cid,
                                all_ones,
                                signed,
                                bits,
                                node.hir_node,
                                "x ^ ~x -> ~0".into(),
                            ));
                        } else {
                            // Self-inverse XOR: (x ^ y) ^ y -> x, y ^ (x ^ y) -> x
                            if let Some(ac) = eg.class(a) {
                                for an in &ac.nodes {
                                    if an.op == PhaseOp::BitXor
                                        && an.children.len() == 2
                                        && an.effect_mask.is_reorderable_pure()
                                    {
                                        if eg.find(an.children[1]) == eg.find(b)
                                            && class_is_reorderable_pure(eg, b)
                                        {
                                            merges.push((
                                                cid,
                                                an.children[0],
                                                node.hir_node,
                                                "(x ^ y) ^ y -> x".into(),
                                            ));
                                        } else if eg.find(an.children[0]) == eg.find(b)
                                            && class_is_reorderable_pure(eg, b)
                                        {
                                            merges.push((
                                                cid,
                                                an.children[1],
                                                node.hir_node,
                                                "(y ^ x) ^ y -> x".into(),
                                            ));
                                        }
                                    }
                                }
                            }
                            if let Some(bc) = eg.class(b) {
                                for bn in &bc.nodes {
                                    if bn.op == PhaseOp::BitXor
                                        && bn.children.len() == 2
                                        && bn.effect_mask.is_reorderable_pure()
                                    {
                                        if eg.find(bn.children[1]) == eg.find(a)
                                            && class_is_reorderable_pure(eg, a)
                                        {
                                            merges.push((
                                                cid,
                                                bn.children[0],
                                                node.hir_node,
                                                "y ^ (x ^ y) -> x".into(),
                                            ));
                                        } else if eg.find(bn.children[0]) == eg.find(a)
                                            && class_is_reorderable_pure(eg, a)
                                        {
                                            merges.push((
                                                cid,
                                                bn.children[1],
                                                node.hir_node,
                                                "y ^ (y ^ x) -> x".into(),
                                            ));
                                        }
                                    }
                                }
                            }
                            // Hacker's Delight: (x & y) ^ (x | y) -> x ^ y
                            if let Some((x, y)) = match_and_or_pair(eg, a, b) {
                                let xn = ENode::new(PhaseOp::BitXor, vec![x, y], node.ty)
                                    .with_effect(node.effect_mask);
                                direct_nodes.push((
                                    cid,
                                    xn,
                                    node.hir_node,
                                    "(x & y) ^ (x | y) -> x ^ y".into(),
                                ));
                            }
                            // Unsigned bit-rotate via XOR: (x << k) ^ (x >> (W - k)) -> Rotl(x, k)
                            if !signed && matches!(bits, 8 | 16 | 32 | 64) {
                                if let Some((base, k)) = match_unsigned_rotate(eg, a, b, bits) {
                                    shift_combines.push((
                                        cid,
                                        PhaseOp::Rotl,
                                        base,
                                        k,
                                        node.ty,
                                        node.hir_node,
                                        format!("(x << {k}) ^ (x >> {}) -> rotl(x, {k})", bits as u32 - k),
                                    ));
                                }
                            }
                        }
                    }
                    (PhaseOp::Sub, &[a, b]) => {
                        // Hacker's Delight: (x | y) - (x & y) -> x ^ y
                        if let Some((x, y)) = match_or_minus_and(eg, a, b) {
                            let mut xn = ENode::new(PhaseOp::BitXor, vec![x, y], node.ty)
                                .with_effect(node.effect_mask);
                            xn.hir_node = node.hir_node;
                            direct_nodes.push((
                                cid,
                                xn,
                                node.hir_node,
                                "(x | y) - (x & y) -> x ^ y".into(),
                            ));
                        }
                    }
                    (PhaseOp::Add, &[a, b]) => {
                        // Hacker's Delight: (x & y) + (x | y) -> x + y
                        if let Some((x, y)) = match_and_or_pair(eg, a, b) {
                            let addn = ENode::new(PhaseOp::Add, vec![x, y], node.ty)
                                .with_effect(node.effect_mask);
                            direct_nodes.push((
                                cid,
                                addn,
                                node.hir_node,
                                "(x & y) + (x | y) -> x + y".into(),
                            ));
                        }
                        // Hacker's Delight: (x ^ y) + ((x & y) << 1) -> x + y
                        if let Some((x, y)) = match_xor_plus_shl1_and(eg, a, b) {
                            let addn = ENode::new(PhaseOp::Add, vec![x, y], node.ty)
                                .with_effect(node.effect_mask);
                            direct_nodes.push((
                                cid,
                                addn,
                                node.hir_node,
                                "(x ^ y) + ((x & y) << 1) -> x + y".into(),
                            ));
                        }
                    }
                    (PhaseOp::Shl | PhaseOp::Shr, &[a, b]) => {
                        // Safe non-trapping shift combine: (x << k1) << k2 -> x << (k1 + k2) if k1 + k2 < bits
                        if let Some((k2_raw, k2s, k2b)) = find_int_const(eg, b) {
                            let k2_i = wrap_int_width(k2_raw, k2s, k2b);
                            if k2_i > 0 && k2_i < bits as i128 {
                                let k2 = k2_i as u32;
                                if let Some(ac) = eg.class(a) {
                                    for an in &ac.nodes {
                                        if an.op == node.op
                                            && an.children.len() == 2
                                            && an.effect_mask.is_reorderable_pure()
                                        {
                                            if let Some((k1_raw, k1s, k1b)) =
                                                find_int_const(eg, an.children[1])
                                            {
                                                let k1_i = wrap_int_width(k1_raw, k1s, k1b);
                                                if k1_i > 0 && k1_i + k2_i < bits as i128 {
                                                    let sum = (k1_i as u32) + k2;
                                                    let sym = if node.op == PhaseOp::Shl {
                                                        "<<"
                                                    } else {
                                                        ">>"
                                                    };
                                                    shift_combines.push((
                                                        cid,
                                                        node.op.clone(),
                                                        an.children[0],
                                                        sum,
                                                        node.ty,
                                                        node.hir_node,
                                                        format!(
                                                            "(x {sym} {k1_i}) {sym} {k2} -> x {sym} {sum}"
                                                        ),
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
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
        for (cid, value, signed, bits, hir_node, detail) in const_vals {
            let c_id = eg.add(ENode::new(
                PhaseOp::ConstInt {
                    value,
                    signed,
                    bits,
                },
                vec![],
                ValueType::Int { signed, bits },
            ));
            let (merged, did) = eg.union_sound(cid, c_id);
            if did {
                records.push(RewriteRecord {
                    rule_name: self.name().into(),
                    target_class: merged,
                    hir_node,
                    detail,
                });
            }
        }
        for (cid, node, hir_node, detail) in direct_nodes {
            let rhs = eg.add(node);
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
        for (cid, inner_op, x, y, ty, hir_node, detail) in demorgan_nodes {
            let inner = eg.add(ENode::new(inner_op, vec![x, y], ty));
            let mut outer = ENode::new(PhaseOp::Not, vec![inner], ty);
            outer.hir_node = hir_node;
            let rhs = eg.add(outer);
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
        for (cid, op, base, shift, ty, hir_node, detail) in shift_combines {
            let bits = ty.int_bits().unwrap_or(64);
            let k_cid = eg.add(ENode::new(
                PhaseOp::ConstInt {
                    value: shift as i128,
                    signed: false,
                    bits,
                },
                vec![],
                ValueType::Int {
                    signed: false,
                    bits,
                },
            ));
            let sn = ENode::new(op, vec![base, k_cid], ty);
            let rhs = eg.add(sn);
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

fn same_unordered_pair(eg: &EGraph, a0: EClassId, a1: EClassId, b0: EClassId, b1: EClassId) -> bool {
    let (fa0, fa1, fb0, fb1) = (eg.find(a0), eg.find(a1), eg.find(b0), eg.find(b1));
    (fa0 == fb0 && fa1 == fb1) || (fa0 == fb1 && fa1 == fb0)
}

fn match_or_minus_and(eg: &EGraph, lhs: EClassId, rhs: EClassId) -> Option<(EClassId, EClassId)> {
    let lcls = eg.class(lhs)?;
    let rcls = eg.class(rhs)?;
    for ln in &lcls.nodes {
        if ln.op != PhaseOp::BitOr || ln.children.len() != 2 || !ln.effect_mask.is_reorderable_pure()
        {
            continue;
        }
        for rn in &rcls.nodes {
            if rn.op == PhaseOp::BitAnd
                && rn.children.len() == 2
                && rn.effect_mask.is_reorderable_pure()
                && same_unordered_pair(eg, ln.children[0], ln.children[1], rn.children[0], rn.children[1])
            {
                return Some((ln.children[0], ln.children[1]));
            }
        }
    }
    None
}

fn match_and_or_pair(eg: &EGraph, a: EClassId, b: EClassId) -> Option<(EClassId, EClassId)> {
    match_or_minus_and(eg, a, b).or_else(|| match_or_minus_and(eg, b, a))
}

fn match_xor_plus_shl1_and(
    eg: &EGraph,
    a: EClassId,
    b: EClassId,
) -> Option<(EClassId, EClassId)> {
    for (xc, sc) in [(a, b), (b, a)] {
        let (Some(xcls), Some(scls)) = (eg.class(xc), eg.class(sc)) else {
            continue;
        };
        for xn in &xcls.nodes {
            if xn.op != PhaseOp::BitXor
                || xn.children.len() != 2
                || !xn.effect_mask.is_reorderable_pure()
            {
                continue;
            }
            for sn in &scls.nodes {
                if sn.op == PhaseOp::Shl
                    && sn.children.len() == 2
                    && sn.effect_mask.is_reorderable_pure()
                    && matches!(find_int_const(eg, sn.children[1]), Some((1, _, _)))
                {
                    if let Some(acls) = eg.class(sn.children[0]) {
                        for an in &acls.nodes {
                            if an.op == PhaseOp::BitAnd
                                && an.children.len() == 2
                                && an.effect_mask.is_reorderable_pure()
                                && same_unordered_pair(
                                    eg,
                                    xn.children[0],
                                    xn.children[1],
                                    an.children[0],
                                    an.children[1],
                                )
                            {
                                return Some((xn.children[0], xn.children[1]));
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn match_unsigned_rotate(
    eg: &EGraph,
    a: EClassId,
    b: EClassId,
    bits: u16,
) -> Option<(EClassId, u32)> {
    let w = bits as i128;
    for (left_c, right_c) in [(a, b), (b, a)] {
        let (Some(lcls), Some(rcls)) = (eg.class(left_c), eg.class(right_c)) else {
            continue;
        };
        for ln in &lcls.nodes {
            if ln.op != PhaseOp::Shl || ln.children.len() != 2 || !ln.effect_mask.is_reorderable_pure()
            {
                continue;
            }
            let Some((kl, _, _)) = find_int_const(eg, ln.children[1]) else {
                continue;
            };
            if kl <= 0 || kl >= w {
                continue;
            }
            for rn in &rcls.nodes {
                if rn.op == PhaseOp::Shr
                    && rn.children.len() == 2
                    && rn.effect_mask.is_reorderable_pure()
                    && eg.find(rn.children[0]) == eg.find(ln.children[0])
                {
                    if let Some((kr, _, _)) = find_int_const(eg, rn.children[1]) {
                        if kr > 0 && kr < w && kl + kr == w {
                            return Some((ln.children[0], kl as u32));
                        }
                    }
                }
            }
        }
    }
    None
}

/// Integer strength reduction: `x * 2^k -> x << k`, unsigned `x / 2^k -> x >> k`,
/// unsigned `x % 2^k -> x & (2^k - 1)`.
pub struct IntStrengthReduction;

impl RewriteRule for IntStrengthReduction {
    fn name(&self) -> &'static str {
        "int_strength_reduction"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        let mut adds: Vec<(EClassId, ENode, u32, bool, Option<NodeId>, String)> = Vec::new();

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
                                k,
                                false,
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
                                    k,
                                    false,
                                    node.hir_node,
                                    format!("unsigned x / {} -> x >> {k}", 1u128 << k),
                                ));
                            }
                        }
                    }
                    (PhaseOp::Rem, &[a, b]) if is_unsigned => {
                        if let Some((v, _, _)) = find_int_const(eg, b) {
                            if let Some(k) = pow2_shift(v, bits) {
                                let mask = (1u128 << k) - 1;
                                let mut andn = ENode::new(PhaseOp::BitAnd, vec![a], node.ty)
                                    .with_effect(node.effect_mask)
                                    .with_fast_math(node.fast_math)
                                    .with_par_reduce(node.in_par_reduce);
                                andn.mem_epoch = node.mem_epoch;
                                andn.hir_node = node.hir_node;
                                adds.push((
                                    cid,
                                    andn,
                                    k,
                                    true,
                                    node.hir_node,
                                    format!("unsigned x % {} -> x & {mask}", 1u128 << k),
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut records = Vec::new();
        for (cid, mut out_node, k, is_mask, hir_node, detail) in adds {
            let bits = out_node.ty.int_bits().unwrap_or(64);
            let rhs_val: i128 = if is_mask {
                ((1u128 << k) - 1) as i128
            } else {
                k as i128
            };
            let k_cid = eg.add(ENode::new(
                PhaseOp::ConstInt {
                    value: rhs_val,
                    signed: false,
                    bits,
                },
                vec![],
                ValueType::Int {
                    signed: false,
                    bits,
                },
            ));
            out_node.children.push(k_cid);
            let rhs = eg.add(out_node);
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

/// Float division strength reduction:
/// - **Strict IEEE-754 bit-exact** (no `#fast_math` needed): `x / (±2^k) -> x * (±2^-k)` whenever
///   both `±2^k` and `±2^-k` are exact normal floating-point numbers (zero ULP difference across
///   ALL bit patterns including `±0.0`, subnormals, `±Inf`, and `NaN`).
/// - **`#fast_math` only**: `x / c -> x * (1.0 / c)` for any finite non-zero constant `c` whose
///   reciprocal `1.0 / c` is finite and normal.
pub struct FloatStrengthReduction;

pub fn exact_pow2_float_recip(val: f64, width: u16) -> Option<f64> {
    if !val.is_finite() || val == 0.0 {
        return None;
    }
    match width {
        16 => {
            let b16 = crate::ir::encode_const_float_bits(val, 16) as u16;
            let exp = ((b16 >> 10) & 0x1F) as i32;
            let mant = b16 & 0x03FF;
            if mant == 0 && (1..=29).contains(&exp) {
                Some(1.0f64 / val)
            } else {
                None
            }
        }
        32 => {
            let c = val as f32;
            let b = c.to_bits();
            let exp = ((b >> 23) & 0xFF) as i32;
            let mant = b & 0x007F_FFFF;
            if mant == 0 && (1..=253).contains(&exp) {
                Some((1.0f32 / c) as f64)
            } else {
                None
            }
        }
        _ => {
            let b = val.to_bits();
            let exp = ((b >> 52) & 0x7FF) as i32;
            let mant = b & 0x000F_FFFF_FFFF_FFFF;
            if mant == 0 && (1..=2045).contains(&exp) {
                Some(1.0f64 / val)
            } else {
                None
            }
        }
    }
}

fn fast_math_float_recip(val: f64, width: u16) -> Option<f64> {
    if !val.is_finite() || val == 0.0 {
        return None;
    }
    match width {
        32 => {
            let inv = 1.0f32 / (val as f32);
            if inv.is_finite() && inv.abs() >= f32::MIN_POSITIVE {
                Some(inv as f64)
            } else {
                None
            }
        }
        16 => {
            let inv = 1.0f64 / val;
            if inv.is_finite() && inv.abs() >= 6.103515625e-5 && inv.abs() <= 65504.0 {
                Some(inv)
            } else {
                None
            }
        }
        _ => {
            let inv = 1.0f64 / val;
            if inv.is_finite() && inv.abs() >= f64::MIN_POSITIVE {
                Some(inv)
            } else {
                None
            }
        }
    }
}

impl RewriteRule for FloatStrengthReduction {
    fn name(&self) -> &'static str {
        "float_strength_reduction"
    }

    fn apply(&self, eg: &mut EGraph) -> Vec<RewriteRecord> {
        let mut adds: Vec<(EClassId, ENode, f64, u16, Option<NodeId>, String)> = Vec::new();

        for (cid, cls) in eg.canonical_classes() {
            if !class_is_fusion_safe(eg, cid) {
                continue;
            }
            for node in &cls.nodes {
                if node.op != PhaseOp::Div
                    || node.children.len() != 2
                    || node.effect_mask.is_barrier()
                    || node
                        .effect_mask
                        .has(phase_hir::effect::REGION_ALLOC | phase_hir::effect::TENSOR_AD)
                {
                    continue;
                }
                let ValueType::Float(width) = node.ty else {
                    continue;
                };
                let a = node.children[0];
                let b = node.children[1];
                let Some((c_val, _)) = find_float_const(eg, b) else {
                    continue;
                };
                let recip_opt = if let Some(inv) = exact_pow2_float_recip(c_val, width) {
                    Some((inv, "ieee754_exact"))
                } else if node.fast_math {
                    fast_math_float_recip(c_val, width).map(|inv| (inv, "fast_math"))
                } else {
                    None
                };
                if let Some((inv, tag)) = recip_opt {
                    let mut mul = ENode::new(PhaseOp::Mul, vec![a], node.ty)
                        .with_effect(EffectMask::from_raw(
                            node.effect_mask.bits() & !EffectMask::MAY_TRAP,
                        ))
                        .with_fast_math(node.fast_math)
                        .with_par_reduce(node.in_par_reduce);
                    mul.mem_epoch = node.mem_epoch;
                    mul.hir_node = node.hir_node;
                    adds.push((
                        cid,
                        mul,
                        inv,
                        width,
                        node.hir_node,
                        format!("{tag}: x / {c_val} -> x * {inv}"),
                    ));
                }
            }
        }

        let mut records = Vec::new();
        for (cid, mut mul_node, inv, width, hir_node, detail) in adds {
            let inv_cid = eg.add(
                ENode::new(
                    PhaseOp::ConstFloat {
                        bits: crate::ir::encode_const_float_bits(inv, width),
                        width,
                    },
                    vec![],
                    ValueType::Float(width),
                )
                .with_fast_math(mul_node.fast_math)
                .with_par_reduce(mul_node.in_par_reduce),
            );
            mul_node.children.push(inv_cid);
            let rhs = eg.add(mul_node);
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
                    (PhaseOp::Neg, &[a]) => {
                        if let Some(ac) = eg.class(a) {
                            for inner in &ac.nodes {
                                if inner.op == PhaseOp::Neg
                                    && inner.children.len() == 1
                                    && inner.effect_mask.is_reorderable_pure()
                                {
                                    merges.push((
                                        cid,
                                        inner.children[0],
                                        node.hir_node,
                                        "fast_math: -(-x) -> x".into(),
                                    ));
                                }
                            }
                        }
                    }
                    (PhaseOp::Div, &[a, b]) => {
                        if matches!(find_float_const(eg, b), Some((v, _)) if v == 1.0) {
                            merges.push((cid, a, node.hir_node, "fast_math: x / 1.0 -> x".into()));
                        }
                    }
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

/// FMA / FMS / FNMA fusion:
/// - `a * b + c` and `c + a * b` -> `Fma(a, b, c)`
/// - `a * b - c` -> `Fms(a, b, c)` (`fma(a, b, -c)`, ARM64 `fmsub`)
/// - `c - a * b` -> `Fnma(a, b, c)` (`fma(-a, b, c)`, ARM64 `fnmadd`)
/// Gated strictly on `fast_math == true || in_par_reduce == true` (intersection of both nodes' flags).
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
                if !matches!(add_node.op, PhaseOp::Add | PhaseOp::Sub) || add_node.children.len() != 2
                {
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

                let is_sub = add_node.op == PhaseOp::Sub;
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
                            let (fused_op, pat_desc) = if !is_sub {
                                (PhaseOp::Fma, "a * b + c -> fma(a, b, c)")
                            } else if idx == 0 {
                                (PhaseOp::Fms, "a * b - c -> fms(a, b, c)")
                            } else {
                                (PhaseOp::Fnma, "c - a * b -> fnma(a, b, c)")
                            };
                            let mut fma = ENode::new(fused_op, vec![a, b, acc_cid], add_node.ty)
                                .with_fast_math(fused_fast)
                                .with_par_reduce(fused_par)
                                .with_effect(EffectMask::from_raw(
                                    add_node.effect_mask.bits() | mul_node.effect_mask.bits(),
                                ));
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
                                format!("{reason}: {pat_desc}"),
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
