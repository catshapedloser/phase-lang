use std::collections::{HashMap, HashSet};

use phase_ast::{
    Attr, BaseType, BinOp, Block, ContractClause, ContractKind, ElseBranch, Expr, ExprKind,
    FnSig, ItemBody, Literal, NodeId, PatternKind, Program, RefInner, Stmt, TailStmt, TypeExpr,
    UnaryOp,
};
use phase_hir::{TypedHir, effect};
use serde::{Deserialize, Serialize};

use crate::cost::{ExecutionTarget, HardwareCostModel, KernelHints};
use crate::egraph::EGraph;
use crate::extractor::{ExtractedDag, ExtractedNode, extract_collective_amortized, extract_greedy_tree};
use crate::ir::{
    EClassId, ENode, EffectMask, PhaseOp, ReduceKind, ValueType, decode_const_float_bits,
    encode_const_float_bits,
};
use crate::rewrite::{RewriteRecord, SaturationConfig, default_sound_rewrites, saturate};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FusedKernelKind {
    MatMulBiasRelu,
    Fma,
    ParReduceFma,
    TensorContract,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EGraphNodeOpt {
    ConstInt {
        value: i128,
        signed: bool,
        bits: u16,
    },
    ConstFloat {
        value: f64,
        bits: u64,
        width: u16,
    },
    Identity(NodeId),
    ShiftLeft {
        base: NodeId,
        shift: u32,
    },
    ShiftRightU {
        base: NodeId,
        shift: u32,
    },
    ShiftRightS {
        base: NodeId,
        shift: u32,
    },
    BitAndMask {
        base: NodeId,
        mask: u64,
    },
    Rotl {
        base: NodeId,
        shift: u32,
    },
    Rotr {
        base: NodeId,
        shift: u32,
    },
    MulConstFloat {
        base: NodeId,
        value: f64,
        bits: u64,
        width: u16,
    },
    UnaryNeg {
        inner: NodeId,
    },
    UnaryNot {
        inner: NodeId,
    },
    BitXor {
        lhs: NodeId,
        rhs: NodeId,
    },
    BitAdd {
        lhs: NodeId,
        rhs: NodeId,
    },
    BitSub {
        lhs: NodeId,
        rhs: NodeId,
    },
    FactoredMul {
        a: NodeId,
        b: NodeId,
        factor: NodeId,
        is_sub: bool,
    },
    Fma {
        a: NodeId,
        b: NodeId,
        c: NodeId,
        fast_math: bool,
        in_par_reduce: bool,
    },
    Fms {
        a: NodeId,
        b: NodeId,
        c: NodeId,
        fast_math: bool,
        in_par_reduce: bool,
    },
    Fnma {
        a: NodeId,
        b: NodeId,
        c: NodeId,
        fast_math: bool,
        in_par_reduce: bool,
    },
    FmaConst {
        a: NodeId,
        b_val: f64,
        b_bits: u64,
        b_width: u16,
        c: NodeId,
        neg_a: bool,
        neg_c: bool,
        fast_math: bool,
        in_par_reduce: bool,
    },
    FusedMatMulBiasRelu {
        a: NodeId,
        b: NodeId,
        bias: NodeId,
        tile: Option<(u32, u32)>,
        shape_hint: Option<(usize, usize, usize)>,
        target: ExecutionTarget,
    },
    SwapCommutativeAdd,
    SwapCommutativeMul,
    ReassocAddRight,
    ReassocMulRight,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleDecision {
    pub node_id: NodeId,
    pub op_kind: String,
    pub target: ExecutionTarget,
    pub tile: Option<(u32, u32)>,
    pub fast_math: bool,
    pub cache_line_align: usize,
    pub l1d_budget_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedKernelPlan {
    pub fn_name: String,
    pub hir_node: Option<NodeId>,
    pub kind: FusedKernelKind,
    pub target: ExecutionTarget,
    pub tile: Option<(u32, u32)>,
    pub shape_hint: Option<(usize, usize, usize)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParReducePlan {
    pub hir_node: NodeId,
    pub fn_name: String,
    pub op: ReduceKind,
    pub target: ExecutionTarget,
    pub fast_math: bool,
    pub allows_fma_and_reassoc: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionOptPlan {
    pub name: String,
    pub fn_id: NodeId,
    pub hints: KernelHints,
    pub baseline_cost: u64,
    pub optimized_cost: u64,
    pub cost_delta: i64,
    pub acyclic_verified: bool,
    pub rewrites: Vec<RewriteRecord>,
    pub node_rewrites: HashMap<NodeId, EGraphNodeOpt>,
    pub schedule_decisions: Vec<ScheduleDecision>,
    pub fused_kernels: Vec<FusedKernelPlan>,
    pub par_reduces: Vec<ParReducePlan>,
    pub extracted_dag: Option<ExtractedDag>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OptimizationPlan {
    pub arch_name: String,
    pub schedule_by_node: HashMap<NodeId, ScheduleDecision>,
    pub schedule_by_fn: HashMap<String, ExecutionTarget>,
    pub node_rewrites: HashMap<NodeId, EGraphNodeOpt>,
    pub fused_kernels: Vec<FusedKernelPlan>,
    pub par_reduce_plans: Vec<ParReducePlan>,
    pub rewrites: Vec<RewriteRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EGraphReport {
    pub plan: OptimizationPlan,
    pub functions: Vec<FunctionOptPlan>,
    pub total_baseline_cost: u64,
    pub total_optimized_cost: u64,
    pub total_cost_delta: i64,
    pub all_acyclic: bool,
    pub rewrites_applied: usize,
    pub fusions_applied: usize,
}

/// Optimize a Phase `Program` + `TypedHir` using non-destructive equality saturation,
/// strict IEEE-754 & `EffectMask` barrier soundness rules, and the cycle-safe
/// Collective Amortized Extractor calibrated to `cost_model`.
pub fn optimize_hir(
    prog: &Program,
    hir: &mut TypedHir,
    cost_model: &HardwareCostModel,
) -> EGraphReport {
    let mut plan = OptimizationPlan {
        arch_name: cost_model.arch_name.clone(),
        ..Default::default()
    };
    let mut functions = Vec::new();
    let mut total_baseline_cost = 0u64;
    let mut total_optimized_cost = 0u64;
    let mut all_acyclic = true;
    let mut rewrites_applied = 0usize;
    let mut fusions_applied = 0usize;

    let mut user_fn_names = HashSet::new();
    for item in &prog.items {
        match &item.body {
            ItemBody::Fn(f) => {
                user_fn_names.insert(f.sig.name.clone());
            }
            ItemBody::QKernel(q) => {
                user_fn_names.insert(q.name.clone());
            }
            ItemBody::Extern(ext) => {
                for sig in &ext.sigs {
                    user_fn_names.insert(sig.name.clone());
                }
            }
            _ => {}
        }
    }

    for item in &prog.items {
        let base_hints = parse_attrs(&item.attrs, KernelHints::default());
        match &item.body {
            ItemBody::Fn(f) => {
                let (const_ints, tensor_shapes) =
                    seed_fn_metadata(&f.sig, &f.contracts);
                let local_names: HashSet<String> =
                    f.sig.params.iter().map(|p| p.name.clone()).collect();
                let fn_plan = optimize_function(
                    &f.sig.name,
                    f.sig.id,
                    &f.body,
                    base_hints,
                    const_ints,
                    tensor_shapes,
                    local_names,
                    &user_fn_names,
                    hir,
                    cost_model,
                );
                accumulate_fn_plan(
                    &fn_plan,
                    &mut plan,
                    &mut total_baseline_cost,
                    &mut total_optimized_cost,
                    &mut all_acyclic,
                    &mut rewrites_applied,
                    &mut fusions_applied,
                );
                functions.push(fn_plan);
            }
            ItemBody::QKernel(q) => {
                let mut tensor_shapes = HashMap::new();
                let mut const_ints = HashMap::new();
                collect_contract_consts(&q.contracts, &mut const_ints);
                let mut local_names = HashSet::new();
                for p in &q.params {
                    local_names.insert(p.name.clone());
                    if let Some(dims) = extract_type_dims(&p.ty, &const_ints) {
                        tensor_shapes.insert(p.name.clone(), dims);
                    }
                }
                let fn_plan = optimize_function(
                    &q.name,
                    q.id,
                    &q.body,
                    base_hints,
                    const_ints,
                    tensor_shapes,
                    local_names,
                    &user_fn_names,
                    hir,
                    cost_model,
                );
                accumulate_fn_plan(
                    &fn_plan,
                    &mut plan,
                    &mut total_baseline_cost,
                    &mut total_optimized_cost,
                    &mut all_acyclic,
                    &mut rewrites_applied,
                    &mut fusions_applied,
                );
                functions.push(fn_plan);
            }
            _ => {}
        }
    }

    let total_cost_delta = (total_baseline_cost as i128 - total_optimized_cost as i128) as i64;
    EGraphReport {
        plan,
        functions,
        total_baseline_cost,
        total_optimized_cost,
        total_cost_delta,
        all_acyclic,
        rewrites_applied,
        fusions_applied,
    }
}

fn accumulate_fn_plan(
    fn_plan: &FunctionOptPlan,
    plan: &mut OptimizationPlan,
    total_baseline_cost: &mut u64,
    total_optimized_cost: &mut u64,
    all_acyclic: &mut bool,
    rewrites_applied: &mut usize,
    fusions_applied: &mut usize,
) {
    *total_baseline_cost = total_baseline_cost.saturating_add(fn_plan.baseline_cost);
    *total_optimized_cost = total_optimized_cost.saturating_add(fn_plan.optimized_cost);
    *all_acyclic &= fn_plan.acyclic_verified;
    *rewrites_applied += fn_plan.rewrites.len();
    *fusions_applied += fn_plan.fused_kernels.len();

    for sd in &fn_plan.schedule_decisions {
        plan.schedule_by_node.insert(sd.node_id, sd.clone());
    }
    for (nid, opt) in &fn_plan.node_rewrites {
        plan.node_rewrites.insert(*nid, opt.clone());
    }
    let fn_target = fn_plan
        .fused_kernels
        .iter()
        .map(|k| k.target)
        .chain(fn_plan.schedule_decisions.iter().map(|s| s.target))
        .max_by_key(|t| target_priority(*t))
        .unwrap_or(ExecutionTarget::Scalar);
    plan.schedule_by_fn.insert(fn_plan.name.clone(), fn_target);
    plan.fused_kernels.extend(fn_plan.fused_kernels.iter().cloned());
    plan.par_reduce_plans.extend(fn_plan.par_reduces.iter().cloned());
    plan.rewrites.extend(fn_plan.rewrites.iter().cloned());
}

fn target_priority(t: ExecutionTarget) -> u8 {
    match t {
        ExecutionTarget::Scalar => 0,
        ExecutionTarget::NeonSimd => 1,
        ExecutionTarget::GcdParallel => 2,
        ExecutionTarget::Sme2Fmopa32x32 => 3,
        ExecutionTarget::Metal4Gpu => 4,
    }
}

fn parse_attrs(attrs: &[Attr], mut hints: KernelHints) -> KernelHints {
    for attr in attrs {
        match attr.name.as_str() {
            "fast_math" => hints.fast_math = true,
            "gpu" => hints.gpu_attr = true,
            "simd" => hints.simd_attr = true,
            "tile" => {
                let mut dims = Vec::new();
                for arg in &attr.args {
                    if let ExprKind::Literal(Literal::Int { value, .. }) = arg.value.kind {
                        dims.push(value as u32);
                    }
                }
                if dims.len() >= 2 {
                    hints.tile = Some((dims[0], dims[1]));
                } else if dims.len() == 1 {
                    hints.tile = Some((dims[0], dims[0]));
                }
            }
            _ => {}
        }
    }
    hints
}

fn seed_fn_metadata(
    sig: &FnSig,
    contracts: &[ContractClause],
) -> (HashMap<String, i128>, HashMap<String, Vec<usize>>) {
    let mut const_ints = HashMap::new();
    collect_contract_consts(contracts, &mut const_ints);
    let mut tensor_shapes = HashMap::new();
    for p in &sig.params {
        if let Some(dims) = extract_type_dims(&p.ty, &const_ints) {
            tensor_shapes.insert(p.name.clone(), dims);
        }
    }
    (const_ints, tensor_shapes)
}

fn collect_contract_consts(contracts: &[ContractClause], const_ints: &mut HashMap<String, i128>) {
    for c in contracts {
        if c.kind == ContractKind::Requires {
            extract_eq_consts_from_expr(&c.expr, const_ints);
        }
    }
}

fn extract_eq_consts_from_expr(expr: &Expr, const_ints: &mut HashMap<String, i128>) {
    if let ExprKind::Binary { op, lhs, rhs } = &expr.kind {
        match op {
            BinOp::AndAnd => {
                extract_eq_consts_from_expr(lhs, const_ints);
                extract_eq_consts_from_expr(rhs, const_ints);
            }
            BinOp::Eq => {
                if let (ExprKind::Path(p), Some(v)) = (&lhs.kind, eval_const_int(rhs, const_ints)) {
                    const_ints.insert(p.as_joined(), v);
                } else if let (Some(v), ExprKind::Path(p)) =
                    (eval_const_int(lhs, const_ints), &rhs.kind)
                {
                    const_ints.insert(p.as_joined(), v);
                }
            }
            _ => {}
        }
    }
}

fn eval_const_int(expr: &Expr, const_ints: &HashMap<String, i128>) -> Option<i128> {
    match &expr.kind {
        ExprKind::Literal(Literal::Int { value, .. }) => Some(*value as i128),
        ExprKind::Path(p) => const_ints.get(&p.as_joined()).copied(),
        ExprKind::Unary { op: UnaryOp::Neg, expr: inner } => {
            eval_const_int(inner, const_ints).map(|v| -v)
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let l = eval_const_int(lhs, const_ints)?;
            let r = eval_const_int(rhs, const_ints)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                BinOp::Div if r != 0 => l.checked_div(r),
                BinOp::Shl if (0..128).contains(&r) => l.checked_shl(r as u32),
                BinOp::Shr if (0..128).contains(&r) => l.checked_shr(r as u32),
                _ => None,
            }
        }
        _ => None,
    }
}

fn extract_type_dims(ty: &TypeExpr, const_ints: &HashMap<String, i128>) -> Option<Vec<usize>> {
    match &ty.base {
        BaseType::Tensor { dims, .. } => {
            let mut out = Vec::with_capacity(dims.len());
            for d in dims {
                let v = eval_const_int(d, const_ints)?;
                if v < 0 {
                    return None;
                }
                out.push(v as usize);
            }
            Some(out)
        }
        BaseType::Ref { inner, .. } => match inner.as_ref() {
            RefInner::Type(inner_ty) => extract_type_dims(inner_ty, const_ints),
            RefInner::Slice { len: Some(l), .. } => {
                let v = eval_const_int(l, const_ints)?;
                if v >= 0 {
                    Some(vec![v as usize])
                } else {
                    None
                }
            }
            _ => None,
        },
        BaseType::Array { len, .. } => {
            let v = eval_const_int(len, const_ints)?;
            if v >= 0 {
                Some(vec![v as usize])
            } else {
                None
            }
        }
        _ => None,
    }
}

fn optimize_function(
    fn_name: &str,
    fn_id: NodeId,
    body: &Block,
    hints: KernelHints,
    const_ints: HashMap<String, i128>,
    tensor_shapes: HashMap<String, Vec<usize>>,
    local_names: HashSet<String>,
    user_fn_names: &HashSet<String>,
    hir: &TypedHir,
    cost_model: &HardwareCostModel,
) -> FunctionOptPlan {
    let mut lowerer = HirLowerer {
        fn_name: fn_name.to_string(),
        hir,
        cost_model,
        eg: EGraph::new(),
        hints,
        in_par_reduce: false,
        pure_env: HashMap::new(),
        var_versions: HashMap::new(),
        barrier_vars: HashMap::new(),
        local_names,
        user_fn_names,
        const_ints,
        tensor_shapes,
        node_shapes: HashMap::new(),
        last_barrier: None,
        outputs: Vec::new(),
        expr_records: Vec::new(),
        expr_spans: HashMap::new(),
        par_reduces: Vec::new(),
        loop_decisions: Vec::new(),
        nested_rewrites: Vec::new(),
        nested_node_rewrites: HashMap::new(),
        nested_fused_kernels: Vec::new(),
        nested_par_reduces: Vec::new(),
        nested_schedule_decisions: Vec::new(),
    };

    let body_res = lowerer.lower_block(body);
    if let Some(res) = body_res {
        lowerer.outputs.push(res);
    }
    if let Some(b) = lowerer.last_barrier {
        lowerer.outputs.push(b);
    }

    let root = match lowerer.outputs.len() {
        0 => lowerer.eg.add(ENode::new(PhaseOp::Opaque("empty".into()), vec![], ValueType::Unit)),
        1 => lowerer.outputs[0],
        _ => lowerer.eg.add(ENode::new(
            PhaseOp::RootList,
            lowerer.outputs.clone(),
            ValueType::Unit,
        )),
    };

    let pre_baseline = extract_greedy_tree(&lowerer.eg, root, cost_model, hints)
        .map(|d| d.total_cost)
        .unwrap_or(0);

    let rules = default_sound_rewrites();
    let sat_stats = saturate(&mut lowerer.eg, &rules, SaturationConfig::default());

    let extracted = extract_collective_amortized(&lowerer.eg, root, cost_model, hints);
    let (extracted_dag, optimized_cost, acyclic_verified) = match extracted {
        Ok(dag) => {
            let ok = dag.acyclic_verified;
            let cost = dag.total_cost;
            (Some(dag), cost, ok)
        }
        Err(_) => (None, pre_baseline, false),
    };

    let baseline_cost = pre_baseline.max(
        extracted_dag
            .as_ref()
            .map_or(pre_baseline, |d| d.greedy_baseline_cost),
    );
    let cost_delta = (baseline_cost as i128 - optimized_cost as i128) as i64;

    let mut schedule_decisions = lowerer.loop_decisions;
    schedule_decisions.extend(lowerer.nested_schedule_decisions);
    let mut fused_kernels = lowerer.nested_fused_kernels;
    let mut par_reduces = lowerer.par_reduces;
    par_reduces.extend(lowerer.nested_par_reduces);
    let mut rewrites = sat_stats.records;
    rewrites.extend(lowerer.nested_rewrites);

    let mut node_rewrites = lowerer.nested_node_rewrites;

    if let Some(dag) = &extracted_dag {
        build_node_rewrites(
            &lowerer.eg,
            &lowerer.expr_records,
            &lowerer.expr_spans,
            dag,
            &mut node_rewrites,
        );

        for node in &dag.nodes {
            match &node.op {
                PhaseOp::FusedMatMulBiasRelu => {
                    let kind = FusedKernelKind::MatMulBiasRelu;
                    fused_kernels.push(FusedKernelPlan {
                        fn_name: fn_name.to_string(),
                        hir_node: node.hir_node,
                        kind,
                        target: node.target,
                        tile: node.tile_hint.or(hints.tile),
                        shape_hint: node.shape_hint.or(hints.shape),
                    });
                    if let Some(nid) = node.hir_node {
                        schedule_decisions.push(ScheduleDecision {
                            node_id: nid,
                            op_kind: "fused_matmul_bias_relu".to_string(),
                            target: node.target,
                            tile: node.tile_hint.or(hints.tile),
                            fast_math: node.fast_math,
                            cache_line_align: cost_model.cache_line,
                            l1d_budget_bytes: cost_model.l1d_perf,
                        });
                    }
                }
                PhaseOp::Fma | PhaseOp::Fms | PhaseOp::Fnma => {
                    let kind = if node.in_par_reduce {
                        FusedKernelKind::ParReduceFma
                    } else {
                        FusedKernelKind::Fma
                    };
                    let op_kind = match node.op {
                        PhaseOp::Fms => "fms",
                        PhaseOp::Fnma => "fnma",
                        _ => "fma",
                    };
                    fused_kernels.push(FusedKernelPlan {
                        fn_name: fn_name.to_string(),
                        hir_node: node.hir_node,
                        kind,
                        target: node.target,
                        tile: node.tile_hint,
                        shape_hint: node.shape_hint,
                    });
                    if let Some(nid) = node.hir_node {
                        schedule_decisions.push(ScheduleDecision {
                            node_id: nid,
                            op_kind: op_kind.to_string(),
                            target: node.target,
                            tile: node.tile_hint,
                            fast_math: node.fast_math,
                            cache_line_align: cost_model.cache_line,
                            l1d_budget_bytes: cost_model.l1d_perf,
                        });
                    }
                }
                PhaseOp::Contract { .. } => {
                    fused_kernels.push(FusedKernelPlan {
                        fn_name: fn_name.to_string(),
                        hir_node: node.hir_node,
                        kind: FusedKernelKind::TensorContract,
                        target: node.target,
                        tile: node.tile_hint.or(hints.tile),
                        shape_hint: node.shape_hint.or(hints.shape),
                    });
                    if let Some(nid) = node.hir_node {
                        schedule_decisions.push(ScheduleDecision {
                            node_id: nid,
                            op_kind: "tensor_contract".to_string(),
                            target: node.target,
                            tile: node.tile_hint.or(hints.tile),
                            fast_math: node.fast_math,
                            cache_line_align: cost_model.cache_line,
                            l1d_budget_bytes: cost_model.l1d_perf,
                        });
                    }
                }
                PhaseOp::MatMul => {
                    if let Some(nid) = node.hir_node {
                        schedule_decisions.push(ScheduleDecision {
                            node_id: nid,
                            op_kind: "matmul".to_string(),
                            target: node.target,
                            tile: node.tile_hint.or(hints.tile),
                            fast_math: node.fast_math,
                            cache_line_align: cost_model.cache_line,
                            l1d_budget_bytes: cost_model.l1d_perf,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    FunctionOptPlan {
        name: fn_name.to_string(),
        fn_id,
        hints,
        baseline_cost,
        optimized_cost,
        cost_delta,
        acyclic_verified,
        rewrites,
        node_rewrites,
        schedule_decisions,
        fused_kernels,
        par_reduces,
        extracted_dag,
    }
}

fn build_node_rewrites(
    eg: &EGraph,
    expr_records: &[(NodeId, EClassId, PhaseOp)],
    expr_spans: &HashMap<NodeId, (usize, usize)>,
    dag: &ExtractedDag,
    out: &mut HashMap<NodeId, EGraphNodeOpt>,
) {
    let mut dag_by_class: HashMap<EClassId, &ExtractedNode> = HashMap::with_capacity(dag.nodes.len());
    for node in &dag.nodes {
        dag_by_class.insert(eg.find(node.class_id), node);
    }

    let resolve_hir_strict_in = |cid: EClassId, owner_id: NodeId| -> Option<NodeId> {
        let rc = eg.find(cid);
        let &(lo, hi) = expr_spans.get(&owner_id)?;
        for &(sub_id, sub_cid, _) in &expr_records[lo..hi] {
            if sub_id != owner_id && eg.find(sub_cid) == rc {
                return Some(sub_id);
            }
        }
        None
    };

    let resolve_hir_in = |cid: EClassId, owner_id: NodeId| -> Option<NodeId> {
        if let Some(id) = resolve_hir_strict_in(cid, owner_id) {
            return Some(id);
        }
        let rc = eg.find(cid);
        if let Some(n) = dag_by_class.get(&rc) {
            if let Some(id) = n.hir_node {
                if id != owner_id {
                    return Some(id);
                }
            }
        }
        eg.class(rc)
            .and_then(|cls| cls.nodes.iter().find_map(|n| n.hir_node.filter(|&id| id != owner_id)))
    };

    let resolve_int_const = |cid: EClassId| -> Option<i128> {
        let rc = eg.find(cid);
        if let Some(n) = dag_by_class.get(&rc) {
            if let PhaseOp::ConstInt { value, .. } = n.op {
                return Some(value);
            }
        }
        eg.class(rc).and_then(|cls| {
            cls.nodes.iter().find_map(|n| match n.op {
                PhaseOp::ConstInt { value, .. } => Some(value),
                _ => None,
            })
        })
    };

    let resolve_shift = |cid: EClassId| -> Option<u32> {
        resolve_int_const(cid).and_then(|v| u32::try_from(v).ok())
    };

    let resolve_float_const = |cid: EClassId| -> Option<(u64, u16)> {
        let rc = eg.find(cid);
        if let Some(n) = dag_by_class.get(&rc) {
            if let PhaseOp::ConstFloat { bits, width } = n.op {
                return Some((bits, width));
            }
        }
        eg.class(rc).and_then(|cls| {
            cls.nodes.iter().find_map(|n| match n.op {
                PhaseOp::ConstFloat { bits, width } => Some((bits, width)),
                _ => None,
            })
        })
    };

    for &(expr_id, orig_cid, ref orig_op) in expr_records {
        let rc = eg.find(orig_cid);
        let Some(ext) = dag_by_class.get(&rc) else {
            // Even if this e-class was absorbed by a parent FMA/fusion in the DAG,
            // still emit local strength reduction (`Div -> MulConstFloat`, `Rem -> BitAndMask`)
            // in case the parent isn't lowered directly at this AST boundary.
            if matches!(orig_op, PhaseOp::Div) {
                if let Some(cls) = eg.class(rc) {
                    for n in &cls.nodes {
                        if n.op == PhaseOp::Mul && n.children.len() == 2 {
                            if let (Some(base), Some((bits, width))) = (
                                resolve_hir_strict_in(n.children[0], expr_id),
                                resolve_float_const(n.children[1]),
                            ) {
                                out.insert(
                                    expr_id,
                                    EGraphNodeOpt::MulConstFloat {
                                        base,
                                        value: decode_const_float_bits(bits, width),
                                        bits,
                                        width,
                                    },
                                );
                                break;
                            }
                        }
                    }
                }
            }
            continue;
        };

        match (&ext.op, ext.children_classes.as_slice()) {
            (&PhaseOp::ConstInt { value, signed, bits }, _)
                if !matches!(orig_op, PhaseOp::ConstInt { .. }) =>
            {
                out.insert(
                    expr_id,
                    EGraphNodeOpt::ConstInt {
                        value,
                        signed,
                        bits,
                    },
                );
            }
            (&PhaseOp::ConstFloat { bits, width }, _)
                if !matches!(orig_op, PhaseOp::ConstFloat { .. }) =>
            {
                out.insert(
                    expr_id,
                    EGraphNodeOpt::ConstFloat {
                        value: decode_const_float_bits(bits, width),
                        bits,
                        width,
                    },
                );
            }
            (PhaseOp::Shl, &[base_cid, shift_cid])
                if matches!(orig_op, PhaseOp::Mul | PhaseOp::Add | PhaseOp::Shl) =>
            {
                if let (Some(base), Some(shift)) =
                    (resolve_hir_in(base_cid, expr_id), resolve_shift(shift_cid))
                {
                    // Avoid emitting no-op ShiftLeft for an unchanged `x << k`.
                    let is_same_shl = matches!(orig_op, PhaseOp::Shl)
                        && ext.hir_node == Some(expr_id);
                    if !is_same_shl {
                        out.insert(expr_id, EGraphNodeOpt::ShiftLeft { base, shift });
                    }
                }
            }
            (PhaseOp::Shr, &[base_cid, shift_cid])
                if matches!(orig_op, PhaseOp::Div | PhaseOp::Shr) =>
            {
                if let (Some(base), Some(shift)) =
                    (resolve_hir_in(base_cid, expr_id), resolve_shift(shift_cid))
                {
                    let is_same_shr = matches!(orig_op, PhaseOp::Shr)
                        && ext.hir_node == Some(expr_id);
                    if !is_same_shr {
                        let is_signed = eg
                            .class(rc)
                            .and_then(|c| c.nodes.first())
                            .is_some_and(|n| matches!(n.ty, ValueType::Int { signed: true, .. }));
                        if is_signed {
                            out.insert(expr_id, EGraphNodeOpt::ShiftRightS { base, shift });
                        } else {
                            out.insert(expr_id, EGraphNodeOpt::ShiftRightU { base, shift });
                        }
                    }
                }
            }
            (PhaseOp::BitAnd, &[base_cid, mask_cid]) if matches!(orig_op, PhaseOp::Rem) => {
                if let (Some(base), Some(mask_i)) =
                    (resolve_hir_in(base_cid, expr_id), resolve_int_const(mask_cid))
                {
                    if let Ok(mask) = u64::try_from(mask_i) {
                        out.insert(expr_id, EGraphNodeOpt::BitAndMask { base, mask });
                    }
                }
            }
            (PhaseOp::Rotl, &[base_cid, shift_cid])
                if matches!(orig_op, PhaseOp::BitOr | PhaseOp::BitXor) =>
            {
                if let (Some(base), Some(shift)) =
                    (resolve_hir_in(base_cid, expr_id), resolve_shift(shift_cid))
                {
                    out.insert(expr_id, EGraphNodeOpt::Rotl { base, shift });
                }
            }
            (PhaseOp::Rotr, &[base_cid, shift_cid])
                if matches!(orig_op, PhaseOp::BitOr | PhaseOp::BitXor) =>
            {
                if let (Some(base), Some(shift)) =
                    (resolve_hir_in(base_cid, expr_id), resolve_shift(shift_cid))
                {
                    out.insert(expr_id, EGraphNodeOpt::Rotr { base, shift });
                }
            }
            (PhaseOp::Mul, &[a_cid, b_cid]) if matches!(orig_op, PhaseOp::Div) => {
                if let (Some(base), Some((bits, width))) = (
                    resolve_hir_in(a_cid, expr_id),
                    resolve_float_const(b_cid),
                ) {
                    out.insert(
                        expr_id,
                        EGraphNodeOpt::MulConstFloat {
                            base,
                            value: decode_const_float_bits(bits, width),
                            bits,
                            width,
                        },
                    );
                }
            }
            (PhaseOp::Mul, &[sum_cid, fac_cid])
                if matches!(orig_op, PhaseOp::Add | PhaseOp::Sub) =>
            {
                if let (Some(sum_ext), Some(factor)) = (
                    dag_by_class.get(&eg.find(sum_cid)),
                    resolve_hir_in(fac_cid, expr_id),
                ) {
                    if matches!(sum_ext.op, PhaseOp::Add | PhaseOp::Sub)
                        && sum_ext.children_classes.len() == 2
                    {
                        if let (Some(a), Some(b)) = (
                            resolve_hir_in(sum_ext.children_classes[0], expr_id),
                            resolve_hir_in(sum_ext.children_classes[1], expr_id),
                        ) {
                            out.insert(
                                expr_id,
                                EGraphNodeOpt::FactoredMul {
                                    a,
                                    b,
                                    factor,
                                    is_sub: sum_ext.op == PhaseOp::Sub,
                                },
                            );
                        }
                    }
                }
            }
            (PhaseOp::Neg, &[inner_cid]) if matches!(orig_op, PhaseOp::Sub | PhaseOp::Mul) => {
                if let Some(inner) = resolve_hir_in(inner_cid, expr_id) {
                    out.insert(expr_id, EGraphNodeOpt::UnaryNeg { inner });
                }
            }
            (PhaseOp::Not, &[inner_cid]) if matches!(orig_op, PhaseOp::BitXor) => {
                if let Some(inner) = resolve_hir_in(inner_cid, expr_id) {
                    out.insert(expr_id, EGraphNodeOpt::UnaryNot { inner });
                }
            }
            (PhaseOp::BitXor, &[lhs_cid, rhs_cid])
                if matches!(orig_op, PhaseOp::Sub | PhaseOp::BitXor) =>
            {
                let is_same_xor = matches!(orig_op, PhaseOp::BitXor)
                    && ext.hir_node == Some(expr_id);
                if !is_same_xor {
                    if let (Some(lhs), Some(rhs)) = (
                        resolve_hir_in(lhs_cid, expr_id),
                        resolve_hir_in(rhs_cid, expr_id),
                    ) {
                        out.insert(expr_id, EGraphNodeOpt::BitXor { lhs, rhs });
                    }
                }
            }
            (PhaseOp::Add, &[lhs_cid, rhs_cid])
                if matches!(orig_op, PhaseOp::Sub | PhaseOp::Add) =>
            {
                let is_same_add = matches!(orig_op, PhaseOp::Add)
                    && ext.hir_node == Some(expr_id);
                if !is_same_add {
                    if let (Some(lhs), Some(rhs)) = (
                        resolve_hir_in(lhs_cid, expr_id),
                        resolve_hir_in(rhs_cid, expr_id),
                    ) {
                        out.insert(expr_id, EGraphNodeOpt::BitAdd { lhs, rhs });
                    }
                }
            }
            (PhaseOp::Sub, &[lhs_cid, rhs_cid]) if matches!(orig_op, PhaseOp::Add) => {
                if let (Some(lhs), Some(rhs)) = (
                    resolve_hir_in(lhs_cid, expr_id),
                    resolve_hir_in(rhs_cid, expr_id),
                ) {
                    out.insert(expr_id, EGraphNodeOpt::BitSub { lhs, rhs });
                }
            }
            (PhaseOp::Fma, &[a_cid, b_cid, c_cid]) if matches!(orig_op, PhaseOp::Add) => {
                let try_fma = |a_c: EClassId,
                               b_c: EClassId,
                               c_c: EClassId,
                               fast_math: bool,
                               in_par_reduce: bool|
                 -> Option<EGraphNodeOpt> {
                    if let (Some(a), Some(b), Some(c)) = (
                        resolve_hir_strict_in(a_c, expr_id),
                        resolve_hir_strict_in(b_c, expr_id),
                        resolve_hir_strict_in(c_c, expr_id),
                    ) {
                        return Some(EGraphNodeOpt::Fma {
                            a,
                            b,
                            c,
                            fast_math,
                            in_par_reduce,
                        });
                    }
                    if let (Some(a), Some((b_bits, b_width)), Some(c)) = (
                        resolve_hir_strict_in(a_c, expr_id),
                        resolve_float_const(b_c),
                        resolve_hir_strict_in(c_c, expr_id),
                    ) {
                        return Some(EGraphNodeOpt::FmaConst {
                            a,
                            b_val: decode_const_float_bits(b_bits, b_width),
                            b_bits,
                            b_width,
                            c,
                            neg_a: false,
                            neg_c: false,
                            fast_math,
                            in_par_reduce,
                        });
                    }
                    if let (Some((b_bits, b_width)), Some(a), Some(c)) = (
                        resolve_float_const(a_c),
                        resolve_hir_strict_in(b_c, expr_id),
                        resolve_hir_strict_in(c_c, expr_id),
                    ) {
                        return Some(EGraphNodeOpt::FmaConst {
                            a,
                            b_val: decode_const_float_bits(b_bits, b_width),
                            b_bits,
                            b_width,
                            c,
                            neg_a: false,
                            neg_c: false,
                            fast_math,
                            in_par_reduce,
                        });
                    }
                    None
                };
                if let Some(opt) = try_fma(a_cid, b_cid, c_cid, ext.fast_math, ext.in_par_reduce) {
                    out.insert(expr_id, opt);
                } else if let Some(cls) = eg.class(rc) {
                    for n in &cls.nodes {
                        if n.op == PhaseOp::Fma && n.children.len() == 3 {
                            if let Some(opt) = try_fma(
                                n.children[0],
                                n.children[1],
                                n.children[2],
                                n.fast_math,
                                n.in_par_reduce,
                            ) {
                                out.insert(expr_id, opt);
                                break;
                            }
                        }
                    }
                }
            }
            (PhaseOp::Fms | PhaseOp::Fnma, &[a_cid, b_cid, c_cid])
                if matches!(orig_op, PhaseOp::Sub) =>
            {
                let try_sub_fma = |op: &PhaseOp,
                                   a_c: EClassId,
                                   b_c: EClassId,
                                   c_c: EClassId,
                                   fast_math: bool,
                                   in_par_reduce: bool|
                 -> Option<EGraphNodeOpt> {
                    if let (Some(a), Some(b), Some(c)) = (
                        resolve_hir_strict_in(a_c, expr_id),
                        resolve_hir_strict_in(b_c, expr_id),
                        resolve_hir_strict_in(c_c, expr_id),
                    ) {
                        return Some(if *op == PhaseOp::Fms {
                            EGraphNodeOpt::Fms {
                                a,
                                b,
                                c,
                                fast_math,
                                in_par_reduce,
                            }
                        } else {
                            EGraphNodeOpt::Fnma {
                                a,
                                b,
                                c,
                                fast_math,
                                in_par_reduce,
                            }
                        });
                    }
                    let (neg_a, neg_c) = if *op == PhaseOp::Fms {
                        (false, true)
                    } else {
                        (true, false)
                    };
                    if let (Some(a), Some((b_bits, b_width)), Some(c)) = (
                        resolve_hir_strict_in(a_c, expr_id),
                        resolve_float_const(b_c),
                        resolve_hir_strict_in(c_c, expr_id),
                    ) {
                        return Some(EGraphNodeOpt::FmaConst {
                            a,
                            b_val: decode_const_float_bits(b_bits, b_width),
                            b_bits,
                            b_width,
                            c,
                            neg_a,
                            neg_c,
                            fast_math,
                            in_par_reduce,
                        });
                    }
                    if let (Some((b_bits, b_width)), Some(a), Some(c)) = (
                        resolve_float_const(a_c),
                        resolve_hir_strict_in(b_c, expr_id),
                        resolve_hir_strict_in(c_c, expr_id),
                    ) {
                        return Some(EGraphNodeOpt::FmaConst {
                            a,
                            b_val: decode_const_float_bits(b_bits, b_width),
                            b_bits,
                            b_width,
                            c,
                            neg_a,
                            neg_c,
                            fast_math,
                            in_par_reduce,
                        });
                    }
                    None
                };
                if let Some(opt) =
                    try_sub_fma(&ext.op, a_cid, b_cid, c_cid, ext.fast_math, ext.in_par_reduce)
                {
                    out.insert(expr_id, opt);
                } else if let Some(cls) = eg.class(rc) {
                    for n in &cls.nodes {
                        if matches!(n.op, PhaseOp::Fms | PhaseOp::Fnma) && n.children.len() == 3 {
                            if let Some(opt) = try_sub_fma(
                                &n.op,
                                n.children[0],
                                n.children[1],
                                n.children[2],
                                n.fast_math,
                                n.in_par_reduce,
                            ) {
                                out.insert(expr_id, opt);
                                break;
                            }
                        }
                    }
                }
            }
            (PhaseOp::FusedMatMulBiasRelu, &[a_cid, b_cid, bias_cid])
                if ext.fast_math && matches!(orig_op, PhaseOp::Relu | PhaseOp::BiasRelu) =>
            {
                if let (Some(a), Some(b), Some(bias)) = (
                    resolve_hir_in(a_cid, expr_id),
                    resolve_hir_in(b_cid, expr_id),
                    resolve_hir_in(bias_cid, expr_id),
                ) {
                    out.insert(
                        expr_id,
                        EGraphNodeOpt::FusedMatMulBiasRelu {
                            a,
                            b,
                            bias,
                            tile: ext.tile_hint,
                            shape_hint: ext.shape_hint,
                            target: ext.target,
                        },
                    );
                }
            }
            _ => {
                if !matches!(orig_op, PhaseOp::Var(_)) {
                    if let Some(target_id) = resolve_hir_in(rc, expr_id).or(ext.hir_node) {
                        if target_id != expr_id && ext.op != *orig_op {
                            out.insert(expr_id, EGraphNodeOpt::Identity(target_id));
                        } else if target_id != expr_id
                            && matches!(
                                orig_op,
                                PhaseOp::Add
                                    | PhaseOp::Sub
                                    | PhaseOp::Mul
                                    | PhaseOp::Div
                                    | PhaseOp::Shl
                                    | PhaseOp::Shr
                                    | PhaseOp::BitAnd
                                    | PhaseOp::BitOr
                                    | PhaseOp::BitXor
                                    | PhaseOp::Neg
                                    | PhaseOp::Not
                            )
                            && !matches!(
                                ext.op,
                                PhaseOp::Add
                                    | PhaseOp::Sub
                                    | PhaseOp::Mul
                                    | PhaseOp::Div
                                    | PhaseOp::Shl
                                    | PhaseOp::Shr
                                    | PhaseOp::BitAnd
                                    | PhaseOp::BitOr
                                    | PhaseOp::BitXor
                                    | PhaseOp::Neg
                                    | PhaseOp::Not
                            )
                        {
                            out.insert(expr_id, EGraphNodeOpt::Identity(target_id));
                        }
                    }
                }
            }
        }
    }
}

struct HirLowerer<'a> {
    fn_name: String,
    hir: &'a TypedHir,
    cost_model: &'a HardwareCostModel,
    eg: EGraph,
    hints: KernelHints,
    in_par_reduce: bool,
    pure_env: HashMap<String, EClassId>,
    var_versions: HashMap<String, u64>,
    barrier_vars: HashMap<String, EffectMask>,
    local_names: HashSet<String>,
    user_fn_names: &'a HashSet<String>,
    const_ints: HashMap<String, i128>,
    tensor_shapes: HashMap<String, Vec<usize>>,
    node_shapes: HashMap<NodeId, Vec<usize>>,
    last_barrier: Option<EClassId>,
    outputs: Vec<EClassId>,
    expr_records: Vec<(NodeId, EClassId, PhaseOp)>,
    expr_spans: HashMap<NodeId, (usize, usize)>,
    par_reduces: Vec<ParReducePlan>,
    loop_decisions: Vec<ScheduleDecision>,
    nested_rewrites: Vec<RewriteRecord>,
    nested_node_rewrites: HashMap<NodeId, EGraphNodeOpt>,
    nested_fused_kernels: Vec<FusedKernelPlan>,
    nested_par_reduces: Vec<ParReducePlan>,
    nested_schedule_decisions: Vec<ScheduleDecision>,
}

impl<'a> HirLowerer<'a> {
    fn node_type(&self, id: NodeId) -> ValueType {
        self.hir
            .node_types
            .get(&id)
            .map(ValueType::from_hir)
            .unwrap_or(ValueType::Opaque)
    }

    fn node_effect(&self, id: NodeId) -> EffectMask {
        self.hir
            .node_effects
            .get(&id)
            .copied()
            .map(EffectMask::from_raw)
            .unwrap_or(EffectMask::PURE_MASK)
    }

    fn push_barrier(
        &mut self,
        id: NodeId,
        mask: EffectMask,
        label: String,
        mut deps: Vec<EClassId>,
    ) -> EClassId {
        // Barriers invalidate cached pure local bindings and advance memory epoch so
        // nothing reorders or CSEs loads across the barrier.
        self.pure_env.clear();
        self.eg.bump_mem_epoch();
        if let Some(prev) = self.last_barrier {
            deps.push(prev);
        }
        let mut node = ENode::new(
            PhaseOp::Barrier {
                effect_mask: mask.bits(),
                label,
            },
            deps,
            self.node_type(id),
        )
        .with_effect(mask);
        node.hir_node = Some(id);
        let cid = self.eg.add(node);
        self.last_barrier = Some(cid);
        cid
    }

    fn strip_mem_dependent_pure_env(&mut self) {
        let eg = &self.eg;
        self.pure_env.retain(|_, cid| {
            let m = eg.class_effect_mask(*cid);
            !m.is_barrier() && !m.has(effect::MEM_READ | effect::REGION_ALLOC | effect::TENSOR_AD)
        });
    }

    fn lower_block(&mut self, block: &Block) -> Option<EClassId> {
        let mut last = None;
        for stmt in &block.stmts {
            last = self.lower_stmt(stmt);
        }
        if let Some(tail) = &block.tail {
            last = self.lower_tail(tail);
        }
        last
    }

    fn lower_stmt(&mut self, stmt: &Stmt) -> Option<EClassId> {
        match stmt {
            Stmt::Tail(tail) => self.lower_tail(tail),
            Stmt::ParBlock { id, attrs, body, .. } => {
                let mut mutated = HashSet::new();
                collect_mutated_vars_in_block(body, &mut mutated);
                let epoch_before = self.eg.mem_epoch();
                let saved_env = (
                    self.pure_env.clone(),
                    self.const_ints.clone(),
                    self.barrier_vars.clone(),
                );
                let saved = self.hints;
                self.hints = parse_attrs(attrs, self.hints);
                let inner = self.lower_block(body);
                self.hints = saved;
                self.pure_env = saved_env.0;
                self.const_ints = saved_env.1;
                self.barrier_vars = saved_env.2;
                self.invalidate_vars(&mutated);
                if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                    self.strip_mem_dependent_pure_env();
                    self.eg.bump_mem_epoch();
                }
                let deps = inner.into_iter().collect();
                Some(self.push_barrier(
                    *id,
                    EffectMask::PARALLEL_FORK_MASK,
                    "par_block".into(),
                    deps,
                ))
            }
            Stmt::ParFor {
                id,
                attrs,
                var,
                iter,
                body,
                ..
            } => {
                let loop_hints = parse_attrs(attrs, self.hints);
                let trip = estimate_range_trip(iter, &self.const_ints);
                let mut effective_hints = loop_hints;
                effective_hints.parallel_trip_count = trip.or(effective_hints.parallel_trip_count);

                let iter_cid = self.lower_expr(iter);
                let mut mutated = HashSet::new();
                collect_mutated_vars_in_block(body, &mut mutated);
                let epoch_before = self.eg.mem_epoch();
                let saved_env = (self.pure_env.clone(), self.const_ints.clone());
                self.invalidate_vars(&mutated);
                self.strip_mem_dependent_pure_env();
                self.eg.bump_mem_epoch();
                self.pure_env.remove(var);
                self.const_ints.remove(var);
                self.bump_var_version(var);
                let saved = self.hints;
                self.hints = effective_hints;
                let body_cid = self.lower_block(body);
                self.hints = saved;
                self.pure_env = saved_env.0;
                self.const_ints = saved_env.1;
                mutated.remove(var);
                self.invalidate_vars(&mutated);
                self.bump_var_version(var);
                if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                    self.strip_mem_dependent_pure_env();
                    self.eg.bump_mem_epoch();
                }

                let op = PhaseOp::ParFor {
                    tile: effective_hints.tile,
                    gpu_hint: effective_hints.gpu_attr,
                    simd_hint: effective_hints.simd_attr,
                };
                let target = self.cost_model.select_target(&op, &effective_hints);
                self.loop_decisions.push(ScheduleDecision {
                    node_id: *id,
                    op_kind: "par_for".to_string(),
                    target,
                    tile: effective_hints.tile,
                    fast_math: effective_hints.fast_math,
                    cache_line_align: self.cost_model.cache_line,
                    l1d_budget_bytes: self.cost_model.l1d_perf,
                });

                let mut deps = vec![iter_cid];
                if let Some(bc) = body_cid {
                    deps.push(bc);
                }
                let cid = self.push_barrier(
                    *id,
                    EffectMask::PARALLEL_FORK_MASK,
                    "par_for".into(),
                    deps,
                );
                Some(cid)
            }
            Stmt::For {
                id,
                attrs,
                var,
                iter,
                body,
                ..
            } => {
                let mut loop_hints = parse_attrs(attrs, self.hints);
                loop_hints.parallel_trip_count =
                    estimate_range_trip(iter, &self.const_ints).or(loop_hints.parallel_trip_count);
                let iter_cid = self.lower_expr(iter);
                let mut mutated = HashSet::new();
                collect_mutated_vars_in_block(body, &mut mutated);
                let epoch_before = self.eg.mem_epoch();
                let saved_env = (self.pure_env.clone(), self.const_ints.clone());
                self.invalidate_vars(&mutated);
                self.strip_mem_dependent_pure_env();
                self.eg.bump_mem_epoch();
                self.pure_env.remove(var);
                self.const_ints.remove(var);
                self.bump_var_version(var);
                let saved = self.hints;
                self.hints = loop_hints;
                let body_cid = self.lower_block(body);
                self.hints = saved;
                self.pure_env = saved_env.0;
                self.const_ints = saved_env.1;
                mutated.remove(var);
                self.invalidate_vars(&mutated);
                self.bump_var_version(var);
                if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                    self.strip_mem_dependent_pure_env();
                    self.eg.bump_mem_epoch();
                }

                let op = PhaseOp::LoopNest {
                    tile: loop_hints.tile,
                    parallel: false,
                };
                let target = self.cost_model.select_target(&op, &loop_hints);
                self.loop_decisions.push(ScheduleDecision {
                    node_id: *id,
                    op_kind: "for_loop".to_string(),
                    target,
                    tile: loop_hints.tile,
                    fast_math: loop_hints.fast_math,
                    cache_line_align: self.cost_model.cache_line,
                    l1d_budget_bytes: self.cost_model.l1d_perf,
                });

                let mut children = vec![iter_cid];
                if let Some(bc) = body_cid {
                    children.push(bc);
                }
                let mut node = ENode::new(op, children, ValueType::Unit)
                    .with_tile_hint(loop_hints.tile)
                    .with_fast_math(loop_hints.fast_math);
                node.hir_node = Some(*id);
                Some(self.eg.add(node))
            }
            Stmt::While { id, cond, body, .. } => {
                let mut mutated = HashSet::new();
                collect_mutated_vars_in_expr(cond, &mut mutated);
                collect_mutated_vars_in_block(body, &mut mutated);
                let epoch_before = self.eg.mem_epoch();
                self.invalidate_vars(&mutated);
                let saved_env = (self.pure_env.clone(), self.const_ints.clone());
                self.strip_mem_dependent_pure_env();
                self.eg.bump_mem_epoch();
                let c = self.lower_expr(cond);
                let b = self.lower_block(body);
                self.pure_env = saved_env.0;
                self.const_ints = saved_env.1;
                self.invalidate_vars(&mutated);
                if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                    self.strip_mem_dependent_pure_env();
                    self.eg.bump_mem_epoch();
                }
                let mut deps = vec![c];
                if let Some(bc) = b {
                    deps.push(bc);
                }
                Some(self.push_barrier(*id, EffectMask::MEM_WRITE_MASK, "while".into(), deps))
            }
            Stmt::Unsafe { id, body, .. } => {
                let mut mutated = HashSet::new();
                collect_mutated_vars_in_block(body, &mut mutated);
                let epoch_before = self.eg.mem_epoch();
                let saved_env = (
                    self.pure_env.clone(),
                    self.const_ints.clone(),
                    self.barrier_vars.clone(),
                );
                let b = self.lower_block(body);
                self.pure_env = saved_env.0;
                self.const_ints = saved_env.1;
                self.barrier_vars = saved_env.2;
                self.invalidate_vars(&mutated);
                if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                    self.strip_mem_dependent_pure_env();
                    self.eg.bump_mem_epoch();
                }
                let deps = b.into_iter().collect();
                Some(self.push_barrier(*id, EffectMask::UNSAFE_OP_MASK, "unsafe".into(), deps))
            }
        }
    }

    fn lower_tail(&mut self, tail: &TailStmt) -> Option<EClassId> {
        match tail {
            TailStmt::Let {
                attrs,
                pattern,
                ty,
                init,
                ..
            } => {
                let saved = self.hints;
                self.hints = parse_attrs(attrs, self.hints);
                let init_cid = self.lower_expr(init);
                self.hints = saved;

                let init_eff = self
                    .node_effect(init.id)
                    .union(self.eg.class_effect_mask(init_cid));

                if let PatternKind::Path(p) = &pattern.kind {
                    if let Some(name) = p.segments.last() {
                        self.local_names.insert(name.clone());
                        self.bump_var_version(name);
                        if let Some(val) = eval_const_int(init, &self.const_ints) {
                            self.const_ints.insert(name.clone(), val);
                        } else {
                            self.const_ints.remove(name);
                        }
                        if let Some(shape) = ty
                            .as_ref()
                            .and_then(|t| extract_type_dims(t, &self.const_ints))
                            .or_else(|| self.node_shapes.get(&init.id).cloned())
                        {
                            self.tensor_shapes.insert(name.clone(), shape);
                        }
                        if init_eff.is_barrier() {
                            self.pure_env.remove(name);
                            self.barrier_vars.insert(name.clone(), init_eff);
                        } else {
                            self.barrier_vars.remove(name);
                            self.pure_env.insert(name.clone(), init_cid);
                        }
                    }
                } else {
                    let mut pat_names = HashSet::new();
                    collect_pattern_idents(pattern, &mut pat_names);
                    for name in &pat_names {
                        self.local_names.insert(name.clone());
                        self.bump_var_version(name);
                        self.pure_env.remove(name);
                        self.const_ints.remove(name);
                        if init_eff.is_barrier() {
                            self.barrier_vars.insert(name.clone(), init_eff);
                        } else {
                            self.barrier_vars.remove(name);
                        }
                    }
                }
                Some(init_cid)
            }
            TailStmt::Assign { id, lhs, rhs, .. } => {
                let r = self.lower_expr(rhs);
                let l = self.lower_expr(lhs);
                let field = match &lhs.kind {
                    ExprKind::FieldAccess { field, .. } => field.clone(),
                    ExprKind::Index { .. } => "slice_elem".to_string(),
                    ExprKind::Path(p) => p.as_joined(),
                    _ => "slot".to_string(),
                };
                if let Some(root_name) = extract_root_ident_egraph(lhs) {
                    self.pure_env.remove(&root_name);
                    self.const_ints.remove(&root_name);
                    self.bump_var_version(&root_name);
                    if matches!(&lhs.kind, ExprKind::Path(_)) {
                        let rhs_eff = self.node_effect(rhs.id).union(self.eg.class_effect_mask(r));
                        if rhs_eff.is_barrier() {
                            self.barrier_vars.insert(root_name, rhs_eff);
                        } else {
                            self.barrier_vars.remove(&root_name);
                        }
                    }
                }
                let cid = self.push_barrier(
                    *id,
                    EffectMask::MEM_WRITE_MASK,
                    format!("store:{field}"),
                    vec![l, r],
                );
                Some(cid)
            }
            TailStmt::Return { value, .. } | TailStmt::Break { value, .. } => {
                value.as_ref().map(|e| self.lower_expr(e))
            }
            TailStmt::Continue { .. } => None,
            TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
                Some(self.lower_expr(cond))
            }
            TailStmt::Expr(expr) => Some(self.lower_expr(expr)),
        }
    }

    fn expr_shape(&self, expr: &Expr) -> Option<Vec<usize>> {
        if let Some(s) = self.node_shapes.get(&expr.id) {
            return Some(s.clone());
        }
        if let ExprKind::Path(p) = &expr.kind {
            return self.tensor_shapes.get(&p.as_joined()).cloned();
        }
        None
    }

    fn bump_var_version(&mut self, name: &str) {
        let entry = self.var_versions.entry(name.to_string()).or_insert(0);
        *entry += 1;
    }

    fn versioned_var_name(&self, name: &str) -> String {
        match self.var_versions.get(name).copied().unwrap_or(0) {
            0 => name.to_string(),
            v => format!("{name}@v{v}"),
        }
    }

    fn invalidate_vars(&mut self, vars: &HashSet<String>) {
        for v in vars {
            self.pure_env.remove(v);
            self.const_ints.remove(v);
            self.bump_var_version(v);
        }
    }

    fn record_expr(&mut self, expr_id: NodeId, cid: EClassId, op: PhaseOp) -> EClassId {
        self.expr_records.push((expr_id, cid, op));
        cid
    }

    fn lower_expr(&mut self, expr: &Expr) -> EClassId {
        let rec_start = self.expr_records.len();
        let cid = self.lower_expr_inner(expr);
        let rec_end = self.expr_records.len();
        self.expr_spans.insert(expr.id, (rec_start, rec_end));
        cid
    }

    fn lower_expr_inner(&mut self, expr: &Expr) -> EClassId {
        let ty = self.node_type(expr.id);
        let eff = self.node_effect(expr.id);

        match &expr.kind {
            ExprKind::Literal(lit) => {
                let op = match lit {
                    Literal::Int { value, .. } => {
                        let (signed, bits) = match ty {
                            ValueType::Int { signed, bits } => (signed, bits),
                            _ => (true, 64),
                        };
                        PhaseOp::ConstInt {
                            value: crate::rewrite::wrap_int_width(*value as i128, signed, bits),
                            signed,
                            bits,
                        }
                    }
                    Literal::Float { value, .. } => {
                        let width = match ty {
                            ValueType::Float(w) => w,
                            _ => 64,
                        };
                        PhaseOp::ConstFloat {
                            bits: encode_const_float_bits(*value, width),
                            width,
                        }
                    }
                    Literal::Bool(b) => PhaseOp::ConstBool(*b),
                    Literal::Char(c) => PhaseOp::ConstInt {
                        value: *c as i128,
                        signed: false,
                        bits: 32,
                    },
                    Literal::Str(s) => PhaseOp::Opaque(format!("str:{s}")),
                };
                let cid = self.eg.add(
                    ENode::new(op.clone(), vec![], ty)
                        .with_effect(eff)
                        .with_fast_math(self.hints.fast_math)
                        .with_par_reduce(self.in_par_reduce)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, op)
            }
            ExprKind::Path(p) => {
                let name = p.as_joined();
                if let Some(&bound_cid) = self.pure_env.get(&name) {
                    return self.record_expr(expr.id, bound_cid, PhaseOp::Var(name));
                }
                let var_eff = self
                    .barrier_vars
                    .get(&name)
                    .copied()
                    .map(|m| eff.union(m))
                    .unwrap_or(eff);
                let op = PhaseOp::Var(self.versioned_var_name(&name));
                let cid = self.eg.add(
                    ENode::new(op.clone(), vec![], ty)
                        .with_effect(var_eff)
                        .with_fast_math(self.hints.fast_math)
                        .with_par_reduce(self.in_par_reduce)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, op)
            }
            ExprKind::Unit => {
                let op = PhaseOp::Opaque("unit".into());
                let cid = self.eg.add(
                    ENode::new(op.clone(), vec![], ValueType::Unit)
                        .with_effect(eff)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, op)
            }
            ExprKind::Tuple(elems) | ExprKind::Array(elems) => {
                let ch = elems.iter().map(|e| self.lower_expr(e)).collect();
                let op = PhaseOp::Opaque("aggregate".into());
                let cid = self.eg.add(
                    ENode::new(op.clone(), ch, ty)
                        .with_effect(eff)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, op)
            }
            ExprKind::Block(b) => {
                let mut mutated = HashSet::new();
                collect_mutated_vars_in_block(b, &mut mutated);
                let epoch_before = self.eg.mem_epoch();
                let saved_env = (
                    self.pure_env.clone(),
                    self.const_ints.clone(),
                    self.barrier_vars.clone(),
                );
                let res = self.lower_block(b).unwrap_or_else(|| {
                    self.eg.add(
                        ENode::new(PhaseOp::Opaque("unit".into()), vec![], ValueType::Unit)
                            .with_effect(eff)
                            .with_hir_node(expr.id),
                    )
                });
                self.pure_env = saved_env.0;
                self.const_ints = saved_env.1;
                self.barrier_vars = saved_env.2;
                self.invalidate_vars(&mutated);
                if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                    self.strip_mem_dependent_pure_env();
                    self.eg.bump_mem_epoch();
                }
                res
            }
            ExprKind::Region { body, .. } => {
                let mut mutated = HashSet::new();
                collect_mutated_vars_in_block(body, &mut mutated);
                let epoch_before = self.eg.mem_epoch();
                let saved_env = (
                    self.pure_env.clone(),
                    self.const_ints.clone(),
                    self.barrier_vars.clone(),
                );
                let res = self.lower_block(body).unwrap_or_else(|| {
                    self.eg.add(
                        ENode::new(PhaseOp::Opaque("region".into()), vec![], ty)
                            .with_effect(eff)
                            .with_hir_node(expr.id),
                    )
                });
                self.pure_env = saved_env.0;
                self.const_ints = saved_env.1;
                self.barrier_vars = saved_env.2;
                self.invalidate_vars(&mutated);
                if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                    self.strip_mem_dependent_pure_env();
                    self.eg.bump_mem_epoch();
                }
                res
            }
            ExprKind::Unary { op, expr: inner } => {
                let inner_cid = self.lower_expr(inner);
                if let Some(s) = self.expr_shape(inner) {
                    self.node_shapes.insert(expr.id, s);
                }
                let pop = match op {
                    UnaryOp::Neg => PhaseOp::Neg,
                    UnaryOp::Not => PhaseOp::Not,
                    UnaryOp::Deref | UnaryOp::Ref | UnaryOp::RefMut => {
                        PhaseOp::Opaque(op.as_str().to_string())
                    }
                };
                let unary_eff = if matches!(op, UnaryOp::Deref) {
                    eff.union(EffectMask::MEM_READ_MASK)
                } else {
                    eff
                };
                let cid = self.eg.add(
                    ENode::new(pop.clone(), vec![inner_cid], ty)
                        .with_effect(unary_eff)
                        .with_fast_math(self.hints.fast_math)
                        .with_par_reduce(self.in_par_reduce)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.lower_expr(lhs);
                let r = self.lower_expr(rhs);
                let lhs_shape = self.expr_shape(lhs);
                let rhs_shape = self.expr_shape(rhs);

                let mut shape_hint = self.hints.shape;
                if matches!(op, BinOp::MatMul) {
                    if let (Some(ls), Some(rs)) = (&lhs_shape, &rhs_shape) {
                        if ls.len() >= 2 && rs.len() >= 2 {
                            let m = ls[ls.len() - 2];
                            let k = ls[ls.len() - 1];
                            let n = rs[rs.len() - 1];
                            shape_hint = Some((m, n, k));
                            self.node_shapes.insert(expr.id, vec![m, n]);
                        }
                    }
                } else if let Some(s) = lhs_shape.or(rhs_shape) {
                    self.node_shapes.insert(expr.id, s);
                }

                let pop = match op {
                    BinOp::Add => PhaseOp::Add,
                    BinOp::Sub => PhaseOp::Sub,
                    BinOp::Mul => PhaseOp::Mul,
                    BinOp::Div => PhaseOp::Div,
                    BinOp::Rem => PhaseOp::Rem,
                    BinOp::Shl => PhaseOp::Shl,
                    BinOp::Shr => PhaseOp::Shr,
                    BinOp::BitAnd => PhaseOp::BitAnd,
                    BinOp::BitOr => PhaseOp::BitOr,
                    BinOp::BitXor => PhaseOp::BitXor,
                    BinOp::Eq => PhaseOp::Eq,
                    BinOp::Neq => PhaseOp::Neq,
                    BinOp::Lt => PhaseOp::Lt,
                    BinOp::Le => PhaseOp::Le,
                    BinOp::Gt => PhaseOp::Gt,
                    BinOp::Ge => PhaseOp::Ge,
                    BinOp::AndAnd => PhaseOp::And,
                    BinOp::OrOr => PhaseOp::Or,
                    BinOp::MatMul => PhaseOp::MatMul,
                };
                let bin_eff = if matches!(op, BinOp::Div | BinOp::Rem)
                    && !is_safe_nonzero_divisor(rhs, ty, &self.const_ints)
                {
                    eff.union(EffectMask::MAY_TRAP_MASK)
                } else if matches!(op, BinOp::Shl | BinOp::Shr)
                    && !is_safe_shift_count(rhs, ty, self.node_type(rhs.id), &self.const_ints)
                {
                    eff.union(EffectMask::MAY_TRAP_MASK)
                } else {
                    eff
                };
                let node = ENode::new(pop.clone(), vec![l, r], ty)
                    .with_effect(bin_eff)
                    .with_fast_math(self.hints.fast_math)
                    .with_par_reduce(self.in_par_reduce)
                    .with_tile_hint(self.hints.tile)
                    .with_shape_hint(shape_hint)
                    .with_hir_node(expr.id);
                let cid = self.eg.add(node);
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::TensorContract { terms, out_indices } => {
                let mut children = Vec::with_capacity(terms.len());
                let mut term_shapes = Vec::with_capacity(terms.len());
                for t in terms {
                    let s = self.tensor_shapes.get(&t.tensor).cloned();
                    term_shapes.push((t, s));
                    let cid = self.pure_env.get(&t.tensor).copied().unwrap_or_else(|| {
                        self.eg.add(ENode::new(
                            PhaseOp::Var(t.tensor.clone()),
                            vec![],
                            ValueType::Tensor {
                                elem_bits: 64,
                                is_float: true,
                                rank: t.indices.len(),
                            },
                        ))
                    });
                    children.push(cid);
                }
                let shape_hint = derive_contract_shape_hint(&term_shapes, out_indices).or(self.hints.shape);
                let pop = PhaseOp::Contract {
                    out_indices: out_indices.clone(),
                };
                let node = ENode::new(pop.clone(), children, ty)
                    .with_effect(eff)
                    .with_fast_math(self.hints.fast_math)
                    .with_tile_hint(self.hints.tile)
                    .with_shape_hint(shape_hint)
                    .with_hir_node(expr.id);
                let cid = self.eg.add(node);
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::Index { target, indices } => {
                let t = self.lower_expr(target);
                let mut ch = vec![t];
                for idx in indices {
                    ch.push(self.lower_expr(idx));
                }
                let field = match &target.kind {
                    ExprKind::Path(p) => p.as_joined(),
                    ExprKind::FieldAccess { field, .. } => field.clone(),
                    _ => "slice".to_string(),
                };
                let pop = PhaseOp::SoaLoad { field };
                let cid = self.eg.add(
                    ENode::new(pop.clone(), ch, ty)
                        .with_effect(eff.union(EffectMask::MEM_READ_MASK).union(EffectMask::MAY_TRAP_MASK))
                        .with_fast_math(self.hints.fast_math)
                        .with_par_reduce(self.in_par_reduce)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::FieldAccess { target, field } => {
                let t = self.lower_expr(target);
                let pop = PhaseOp::SoaLoad {
                    field: field.clone(),
                };
                let cid = self.eg.add(
                    ENode::new(pop.clone(), vec![t], ty)
                        .with_effect(eff.union(EffectMask::MEM_READ_MASK))
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::Call { callee, args, .. } => {
                let mut call_children = Vec::with_capacity(args.len() + 1);
                let mut is_method = false;
                let callee_name = match &callee.kind {
                    ExprKind::Path(p) => p.as_joined(),
                    ExprKind::FieldAccess { target, field } => {
                        is_method = true;
                        call_children.push(self.lower_expr(target));
                        field.clone()
                    }
                    _ => {
                        call_children.push(self.lower_expr(callee));
                        "call".to_string()
                    }
                };
                let arg_cids: Vec<EClassId> = args.iter().map(|a| self.lower_expr(&a.value)).collect();
                let mut call_mut = HashSet::new();
                for a in args {
                    collect_mutated_vars_in_expr(&a.value, &mut call_mut);
                }
                self.invalidate_vars(&call_mut);
                call_children.extend(arg_cids.iter().copied());

                let is_shadowed_by_user = is_method
                    || self.user_fn_names.contains(&callee_name)
                    || self.local_names.contains(&callee_name);

                if !is_shadowed_by_user
                    && matches!(callee_name.as_str(), "relu" | "phase::relu")
                    && arg_cids.len() == 1
                    && !eff.is_barrier()
                {
                    if let Some(s) = self.expr_shape(&args[0].value) {
                        self.node_shapes.insert(expr.id, s);
                    }
                    let shape_hint = self.node_shapes.get(&expr.id).and_then(|s| shape2_to_3(s)).or(self.hints.shape);
                    let pop = PhaseOp::Relu;
                    let cid = self.eg.add(
                        ENode::new(pop.clone(), arg_cids, ty)
                            .with_effect(eff)
                            .with_fast_math(self.hints.fast_math)
                            .with_par_reduce(self.in_par_reduce)
                            .with_tile_hint(self.hints.tile)
                            .with_shape_hint(shape_hint)
                            .with_hir_node(expr.id),
                    );
                    return self.record_expr(expr.id, cid, pop);
                }
                if !is_shadowed_by_user
                    && matches!(callee_name.as_str(), "bias_relu" | "phase::bias_relu")
                    && arg_cids.len() == 2
                    && !eff.is_barrier()
                {
                    if let Some(s) = self.expr_shape(&args[0].value) {
                        self.node_shapes.insert(expr.id, s);
                    }
                    let shape_hint = self.node_shapes.get(&expr.id).and_then(|s| shape2_to_3(s)).or(self.hints.shape);
                    let pop = PhaseOp::BiasRelu;
                    let cid = self.eg.add(
                        ENode::new(pop.clone(), arg_cids, ty)
                            .with_effect(eff)
                            .with_fast_math(self.hints.fast_math)
                            .with_par_reduce(self.in_par_reduce)
                            .with_tile_hint(self.hints.tile)
                            .with_shape_hint(shape_hint)
                            .with_hir_node(expr.id),
                    );
                    return self.record_expr(expr.id, cid, pop);
                }
                if !is_shadowed_by_user
                    && matches!(callee_name.as_str(), "fma" | "phase::fma")
                    && arg_cids.len() == 3
                    && !eff.is_barrier()
                {
                    let pop = PhaseOp::Fma;
                    let cid = self.eg.add(
                        ENode::new(pop.clone(), arg_cids, ty)
                            .with_effect(eff)
                            .with_fast_math(self.hints.fast_math)
                            .with_par_reduce(self.in_par_reduce)
                            .with_hir_node(expr.id),
                    );
                    return self.record_expr(expr.id, cid, pop);
                }

                let is_quantum_builtin = !is_shadowed_by_user
                    && matches!(
                        callee_name.as_str(),
                        "h" | "x"
                            | "y"
                            | "z"
                            | "s"
                            | "sdg"
                            | "t"
                            | "tdg"
                            | "rx"
                            | "ry"
                            | "rz"
                            | "cnot"
                            | "cx"
                            | "cz"
                            | "swap"
                            | "toffoli"
                            | "measure"
                            | "mz"
                            | "measure_all"
                            | "reset"
                            | "reset_q"
                            | "mps_last_truncation_error"
                            | "mps_last_max_bond_dim"
                    );
                let is_opaque_ffi_call = eff.is_barrier() || is_quantum_builtin;
                if is_opaque_ffi_call {
                    let bmask = if is_quantum_builtin {
                        EffectMask::from_raw(eff.bits() | effect::QUANTUM_UNITARY)
                    } else {
                        eff
                    };
                    let cid = self.push_barrier(
                        expr.id,
                        bmask,
                        format!("call:{callee_name}"),
                        call_children,
                    );
                    return self.record_expr(
                        expr.id,
                        cid,
                        PhaseOp::Call {
                            name: callee_name,
                        },
                    );
                }

                let pop = PhaseOp::Call { name: callee_name };
                let cid = self.eg.add(
                    ENode::new(pop.clone(), call_children, ty)
                        .with_effect(eff.union(EffectMask::MAY_TRAP_MASK))
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::ParReduce {
                op,
                init,
                var,
                iter,
                body,
                ..
            } => {
                let init_cid = self.lower_expr(init);
                let iter_cid = self.lower_expr(iter);
                let mut mutated = HashSet::new();
                collect_mutated_vars_in_block(body, &mut mutated);
                let epoch_before = self.eg.mem_epoch();
                let saved_env = (self.pure_env.clone(), self.const_ints.clone());
                self.invalidate_vars(&mutated);
                self.strip_mem_dependent_pure_env();
                self.eg.bump_mem_epoch();
                self.pure_env.remove(var);
                self.const_ints.remove(var);
                self.bump_var_version(var);
                let prev_par = self.in_par_reduce;
                self.in_par_reduce = true;
                let body_cid = self.lower_block(body);
                self.in_par_reduce = prev_par;
                self.pure_env = saved_env.0;
                self.const_ints = saved_env.1;
                mutated.remove(var);
                self.invalidate_vars(&mutated);
                self.bump_var_version(var);
                if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                    self.strip_mem_dependent_pure_env();
                    self.eg.bump_mem_epoch();
                }

                let rkind = ReduceKind::from(op);
                let pop = PhaseOp::ParReduce {
                    op: rkind.clone(),
                    fast_math: self.hints.fast_math,
                };
                let mut pr_hints = self.hints;
                pr_hints.parallel_trip_count =
                    estimate_range_trip(iter, &self.const_ints).or(pr_hints.parallel_trip_count);
                let target = self.cost_model.select_target(&pop, &pr_hints);

                self.par_reduces.push(ParReducePlan {
                    hir_node: expr.id,
                    fn_name: self.fn_name.clone(),
                    op: rkind,
                    target,
                    fast_math: self.hints.fast_math,
                    allows_fma_and_reassoc: true,
                });
                self.loop_decisions.push(ScheduleDecision {
                    node_id: expr.id,
                    op_kind: "par_reduce".to_string(),
                    target,
                    tile: self.hints.tile,
                    fast_math: self.hints.fast_math,
                    cache_line_align: self.cost_model.cache_line,
                    l1d_budget_bytes: self.cost_model.l1d_perf,
                });

                let mut deps = vec![init_cid, iter_cid];
                if let Some(bc) = body_cid {
                    deps.push(bc);
                }
                let mut node = ENode::new(pop.clone(), deps, ty)
                    .with_effect(eff.union(EffectMask::PARALLEL_FORK_MASK))
                    .with_fast_math(self.hints.fast_math)
                    .with_par_reduce(true)
                    .with_hir_node(expr.id);
                node.tile_hint = self.hints.tile;
                let cid = self.eg.add(node);
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::If { .. } => {
                let mut frames = Vec::new();
                let mut cur = expr;
                let mut e_id = loop {
                    let cur_ty = self.node_type(cur.id);
                    let cur_eff = self.node_effect(cur.id);
                    let ExprKind::If {
                        cond,
                        then_block,
                        else_branch,
                    } = &cur.kind
                    else {
                        break self.lower_expr(cur);
                    };
                    let c = self.lower_expr(cond);
                    let mut mutated = HashSet::new();
                    collect_mutated_vars_in_block(then_block, &mut mutated);
                    match else_branch {
                        Some(ElseBranch::Block(b)) => collect_mutated_vars_in_block(b, &mut mutated),
                        Some(ElseBranch::If(ie)) => collect_mutated_vars_in_expr(ie, &mut mutated),
                        None => {}
                    }
                    let epoch_before = self.eg.mem_epoch();
                    let saved_env = (self.pure_env.clone(), self.const_ints.clone());
                    let t = self.lower_block(then_block).unwrap_or_else(|| {
                        self.eg.add(ENode::new(
                            PhaseOp::Opaque("unit".into()),
                            vec![],
                            ValueType::Unit,
                        ))
                    });
                    self.pure_env = saved_env.0.clone();
                    self.const_ints = saved_env.1.clone();
                    frames.push((cur.id, cur_ty, cur_eff, c, t, mutated, epoch_before, saved_env));
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            break self.lower_block(b).unwrap_or_else(|| {
                                self.eg.add(ENode::new(
                                    PhaseOp::Opaque("unit".into()),
                                    vec![],
                                    ValueType::Unit,
                                ))
                            });
                        }
                        Some(ElseBranch::If(ie)) => {
                            cur = ie;
                        }
                        None => {
                            break self.eg.add(ENode::new(
                                PhaseOp::Opaque("unit".into()),
                                vec![],
                                ValueType::Unit,
                            ));
                        }
                    }
                };
                for (id, f_ty, f_eff, c, t, mutated, epoch_before, saved_env) in
                    frames.into_iter().rev()
                {
                    self.pure_env = saved_env.0;
                    self.const_ints = saved_env.1;
                    self.invalidate_vars(&mutated);
                    if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                        self.strip_mem_dependent_pure_env();
                        self.eg.bump_mem_epoch();
                    }
                    let pop = PhaseOp::Select;
                    let cid = self.eg.add(
                        ENode::new(pop.clone(), vec![c, t, e_id], f_ty)
                            .with_effect(f_eff)
                            .with_fast_math(self.hints.fast_math)
                            .with_par_reduce(self.in_par_reduce)
                            .with_hir_node(id),
                    );
                    e_id = self.record_expr(id, cid, pop);
                }
                e_id
            }
            ExprKind::Range { start, end, .. } => {
                let s = self.lower_expr(start);
                let e = self.lower_expr(end);
                let pop = PhaseOp::Opaque("range".into());
                let cid = self.eg.add(
                    ENode::new(pop.clone(), vec![s, e], ty)
                        .with_effect(eff)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::Cast { expr: inner, .. } => {
                let i = self.lower_expr(inner);
                let pop = PhaseOp::Opaque("cast".into());
                let cid = self.eg.add(
                    ENode::new(pop.clone(), vec![i], ty)
                        .with_effect(eff)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::Match { scrutinee, arms } => {
                let s = self.lower_expr(scrutinee);
                let mut mutated = HashSet::new();
                for arm in arms {
                    collect_mutated_vars_in_expr(&arm.body, &mut mutated);
                }
                let epoch_before = self.eg.mem_epoch();
                let saved_env = (self.pure_env.clone(), self.const_ints.clone());
                let mut ch = vec![s];
                for arm in arms {
                    self.pure_env = saved_env.0.clone();
                    self.const_ints = saved_env.1.clone();
                    let mut pat_names = HashSet::new();
                    collect_pattern_idents(&arm.pattern, &mut pat_names);
                    self.invalidate_vars(&pat_names);
                    ch.push(self.lower_expr(&arm.body));
                }
                self.pure_env = saved_env.0;
                self.const_ints = saved_env.1;
                self.invalidate_vars(&mutated);
                if self.eg.mem_epoch() != epoch_before || !mutated.is_empty() {
                    self.strip_mem_dependent_pure_env();
                    self.eg.bump_mem_epoch();
                }
                let pop = PhaseOp::Opaque("match".into());
                let cid = self.eg.add(
                    ENode::new(pop.clone(), ch, ty)
                        .with_effect(eff)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::Closure { params, body, .. } => {
                // Isolate closure body into a completely separate e-graph / barrier scope
                // so creating a closure never pollutes the enclosing function's `last_barrier`.
                let closure_block = Block {
                    id: body.id,
                    span: body.span,
                    stmts: Vec::new(),
                    tail: Some(Box::new(TailStmt::Expr((**body).clone()))),
                };
                let mut closure_locals = self.local_names.clone();
                let mut closure_const_ints = self.const_ints.clone();
                for p in params {
                    closure_locals.insert(p.name.clone());
                    closure_const_ints.remove(&p.name);
                }
                let closure_plan = optimize_function(
                    &format!("{}::closure_{}", self.fn_name, expr.id.0),
                    expr.id,
                    &closure_block,
                    self.hints,
                    closure_const_ints,
                    self.tensor_shapes.clone(),
                    closure_locals,
                    self.user_fn_names,
                    self.hir,
                    self.cost_model,
                );
                self.nested_rewrites.extend(closure_plan.rewrites);
                self.nested_node_rewrites.extend(closure_plan.node_rewrites);
                self.nested_fused_kernels.extend(closure_plan.fused_kernels);
                self.nested_par_reduces.extend(closure_plan.par_reduces);
                self.nested_schedule_decisions
                    .extend(closure_plan.schedule_decisions);

                let pop = PhaseOp::Opaque("closure".into());
                let cid = self.eg.add(
                    ENode::new(pop.clone(), vec![], ty)
                        .with_effect(eff)
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::Alloc { size, .. } => {
                let s = self.lower_expr(size);
                let pop = PhaseOp::Opaque("alloc".into());
                let cid = self.eg.add(
                    ENode::new(pop.clone(), vec![s], ty)
                        .with_effect(eff.union(EffectMask::REGION_ALLOC_MASK))
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::QRegNew { .. } => {
                let cid = self.push_barrier(
                    expr.id,
                    eff.union(EffectMask::QUANTUM_UNITARY_MASK),
                    "qreg_new".into(),
                    vec![],
                );
                self.record_expr(expr.id, cid, PhaseOp::Opaque("qreg_new".into()))
            }
            ExprKind::TensorNew { dims, args, .. } => {
                let mut evaluated_dims = Vec::with_capacity(dims.len());
                let mut all_known = !dims.is_empty();
                let mut ch: Vec<EClassId> = Vec::with_capacity(dims.len() + args.len());
                for d in dims {
                    if let Some(v) = eval_const_int(d, &self.const_ints) {
                        if v >= 0 {
                            evaluated_dims.push(v as usize);
                        } else {
                            all_known = false;
                        }
                    } else {
                        all_known = false;
                    }
                    ch.push(self.lower_expr(d));
                }
                if all_known {
                    self.node_shapes.insert(expr.id, evaluated_dims);
                }
                ch.extend(args.iter().map(|a| self.lower_expr(&a.value)));
                let pop = PhaseOp::Opaque("tensor_new".into());
                let cid = self.eg.add(
                    ENode::new(pop.clone(), ch, ty)
                        .with_effect(eff.union(EffectMask::REGION_ALLOC_MASK))
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
            ExprKind::MpsNew {
                length, chi, args, ..
            } => {
                let mut ch = vec![self.lower_expr(length), self.lower_expr(chi)];
                ch.extend(args.iter().map(|a| self.lower_expr(&a.value)));
                let pop = PhaseOp::Opaque("mps_new".into());
                let cid = self.eg.add(
                    ENode::new(pop.clone(), ch, ty)
                        .with_effect(eff.union(EffectMask::REGION_ALLOC_MASK))
                        .with_hir_node(expr.id),
                );
                self.record_expr(expr.id, cid, pop)
            }
        }
    }
}

fn is_safe_nonzero_divisor(
    rhs: &Expr,
    ty: ValueType,
    const_ints: &HashMap<String, i128>,
) -> bool {
    if let ValueType::Float(_) = ty {
        return match &rhs.kind {
            ExprKind::Literal(Literal::Float { value, .. }) => value.is_finite() && *value != 0.0,
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => matches!(
                &inner.kind,
                ExprKind::Literal(Literal::Float { value, .. }) if value.is_finite() && *value != 0.0
            ),
            _ => false,
        };
    }
    if let Some(v) = eval_const_int(rhs, const_ints) {
        let (signed, bits) = match ty {
            ValueType::Int { signed, bits } if bits > 0 && bits <= 64 => (signed, bits),
            _ => return false,
        };
        let wv = crate::rewrite::wrap_int_width(v, signed, bits);
        if wv == 0 {
            return false;
        }
        if signed && wv == -1 {
            return false;
        }
        return true;
    }
    false
}

fn is_safe_shift_count(
    rhs: &Expr,
    lhs_ty: ValueType,
    rhs_ty: ValueType,
    const_ints: &HashMap<String, i128>,
) -> bool {
    let ValueType::Int { bits, .. } = lhs_ty else {
        return false;
    };
    if bits == 0 || bits > 64 {
        return false;
    }
    let Some(v) = eval_const_int(rhs, const_ints) else {
        return false;
    };
    let (r_signed, r_bits) = match rhs_ty {
        ValueType::Int { signed, bits } if bits > 0 && bits <= 64 => (signed, bits),
        _ => (true, 64),
    };
    let wv = crate::rewrite::wrap_int_width(v, r_signed, r_bits);
    wv >= 0 && wv < bits as i128
}

fn shape2_to_3(s: &[usize]) -> Option<(usize, usize, usize)> {
    if s.len() >= 2 {
        let m = s[s.len() - 2];
        let n = s[s.len() - 1];
        Some((m, n, n))
    } else {
        None
    }
}

fn derive_contract_shape_hint(
    terms: &[(&phase_ast::ContractTerm, Option<Vec<usize>>)],
    out_indices: &[String],
) -> Option<(usize, usize, usize)> {
    if terms.len() < 2 {
        return None;
    }
    let mut index_dims: HashMap<&str, usize> = HashMap::new();
    for (term, shape_opt) in terms {
        if let Some(shape) = shape_opt {
            for (idx_name, &dim) in term.indices.iter().zip(shape.iter()) {
                index_dims.insert(idx_name.as_str(), dim);
            }
        }
    }
    if index_dims.is_empty() {
        return None;
    }
    let mut contracted = 1usize;
    let mut out_prod = 1usize;
    for (idx, dim) in &index_dims {
        if out_indices.iter().any(|o| o == idx) {
            out_prod = out_prod.saturating_mul(*dim);
        } else {
            contracted = contracted.saturating_mul(*dim);
        }
    }
    let m = out_indices
        .first()
        .and_then(|i| index_dims.get(i.as_str()).copied())
        .unwrap_or(out_prod);
    let n = (out_prod / m.max(1)).max(1);
    Some((m, n, contracted.max(1)))
}

fn collect_pattern_idents(pat: &phase_ast::Pattern, out: &mut HashSet<String>) {
    match &pat.kind {
        PatternKind::Path(p) if p.segments.len() == 1 => {
            out.insert(p.segments[0].clone());
        }
        PatternKind::Tuple(ps) | PatternKind::VariantTuple { patterns: ps, .. } => {
            for p in ps {
                collect_pattern_idents(p, out);
            }
        }
        _ => {}
    }
}

fn collect_mutated_vars_in_block(block: &Block, out: &mut HashSet<String>) {
    for s in &block.stmts {
        match s {
            Stmt::Tail(t) => collect_mutated_vars_in_tail(t, out),
            Stmt::For { iter, body, .. } | Stmt::ParFor { iter, body, .. } => {
                collect_mutated_vars_in_expr(iter, out);
                collect_mutated_vars_in_block(body, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_mutated_vars_in_expr(cond, out);
                collect_mutated_vars_in_block(body, out);
            }
            Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
                collect_mutated_vars_in_block(body, out);
            }
        }
    }
    if let Some(t) = &block.tail {
        collect_mutated_vars_in_tail(t, out);
    }
}

fn extract_root_ident_egraph(e: &Expr) -> Option<String> {
    match &e.kind {
        ExprKind::Path(p) => p.segments.first().cloned(),
        ExprKind::FieldAccess { target, .. } | ExprKind::Index { target, .. } => {
            extract_root_ident_egraph(target)
        }
        ExprKind::Unary {
            op: UnaryOp::Deref | UnaryOp::Ref | UnaryOp::RefMut,
            expr: inner,
        } => extract_root_ident_egraph(inner),
        _ => None,
    }
}

fn collect_mutated_vars_in_tail(t: &TailStmt, out: &mut HashSet<String>) {
    match t {
        TailStmt::Let { init, .. } => collect_mutated_vars_in_expr(init, out),
        TailStmt::Assign { lhs, rhs, .. } => {
            if let Some(name) = extract_root_ident_egraph(lhs) {
                out.insert(name);
            }
            collect_mutated_vars_in_expr(lhs, out);
            collect_mutated_vars_in_expr(rhs, out);
        }
        TailStmt::Return { value, .. } | TailStmt::Break { value, .. } => {
            if let Some(e) = value {
                collect_mutated_vars_in_expr(e, out);
            }
        }
        TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
            collect_mutated_vars_in_expr(cond, out);
        }
        TailStmt::Expr(e) => collect_mutated_vars_in_expr(e, out),
        TailStmt::Continue { .. } => {}
    }
}

fn collect_mutated_vars_in_expr(e: &Expr, out: &mut HashSet<String>) {
    match &e.kind {
        ExprKind::Unary {
            op: UnaryOp::RefMut,
            expr: inner,
        } => {
            if let Some(name) = extract_root_ident_egraph(inner) {
                out.insert(name);
            }
            collect_mutated_vars_in_expr(inner, out);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::FieldAccess { target: inner, .. } => collect_mutated_vars_in_expr(inner, out),
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
            collect_mutated_vars_in_expr(lhs, out);
            collect_mutated_vars_in_expr(rhs, out);
        }
        ExprKind::Index { target, indices } => {
            collect_mutated_vars_in_expr(target, out);
            for i in indices {
                collect_mutated_vars_in_expr(i, out);
            }
        }
        ExprKind::Call { callee, args, .. } => {
            collect_mutated_vars_in_expr(callee, out);
            for a in args {
                collect_mutated_vars_in_expr(&a.value, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            for x in es {
                collect_mutated_vars_in_expr(x, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
            collect_mutated_vars_in_block(b, out);
        }
        ExprKind::If { .. } => {
            let mut cur = e;
            loop {
                let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                else {
                    collect_mutated_vars_in_expr(cur, out);
                    break;
                };
                collect_mutated_vars_in_expr(cond, out);
                collect_mutated_vars_in_block(then_block, out);
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        collect_mutated_vars_in_block(b, out);
                        break;
                    }
                    Some(ElseBranch::If(ie)) => cur = ie,
                    None => break,
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_mutated_vars_in_expr(scrutinee, out);
            for arm in arms {
                collect_mutated_vars_in_expr(&arm.body, out);
            }
        }
        ExprKind::ParReduce {
            init, iter, body, ..
        } => {
            collect_mutated_vars_in_expr(init, out);
            collect_mutated_vars_in_expr(iter, out);
            collect_mutated_vars_in_block(body, out);
        }
        ExprKind::Closure { body, .. } => collect_mutated_vars_in_expr(body, out),
        ExprKind::Alloc { size, .. } => collect_mutated_vars_in_expr(size, out),
        ExprKind::TensorNew { dims, args, .. } => {
            for d in dims {
                collect_mutated_vars_in_expr(d, out);
            }
            for a in args {
                collect_mutated_vars_in_expr(&a.value, out);
            }
        }
        _ => {}
    }
}

fn estimate_range_trip(expr: &Expr, const_ints: &HashMap<String, i128>) -> Option<usize> {
    if let ExprKind::Range {
        inclusive,
        start,
        end,
    } = &expr.kind
    {
        let s = eval_const_int(start, const_ints)?;
        let e = eval_const_int(end, const_ints)?;
        let diff = if *inclusive { e - s + 1 } else { e - s };
        return Some(diff.max(0) as usize);
    }
    None
}
