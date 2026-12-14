use std::collections::{HashMap, HashSet};

use phase_ast::*;
use phase_egraph::{ExecutionTarget, HardwareCostModel, OptimizationPlan, ReduceKind};
use phase_hir::{HirType, TypedHir};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SplitParamAbi {
    Direct,
    SplitSlice { is_mut: bool },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParCapture {
    pub name: String,
    pub is_mut_slice_write: bool,
    pub is_slice: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParLoopKind {
    ParFor,
    ParReduce { op: ReduceKind, fast_math: bool },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParRegionPlan {
    pub node_id: NodeId,
    pub fn_name: String,
    pub kind: ParLoopKind,
    pub target: ExecutionTarget,
    pub allows_reassoc_fp: bool,
    pub noalias_mut_slices: Vec<String>,
    pub proven_len_slices: Vec<String>,
    pub proven_len_plus1_slices: Vec<String>,
    pub captures: Vec<ParCapture>,
    pub thunk_eligible: bool,
    pub ineligible_reason: Option<String>,
    pub gcd_threshold: usize,
    #[serde(default)]
    pub tile_chunks: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GemmKernelPlan {
    pub fn_name: String,
    pub node_id: NodeId,
    pub target: ExecutionTarget,
    pub is_f64: bool,
    pub a_name: String,
    pub b_name: String,
    pub c_name: String,
    pub bias_name: Option<String>,
    pub apply_relu: bool,
    pub m_expr: Expr,
    pub n_expr: Expr,
    pub k_expr: Expr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetalReduceKernelPlan {
    pub fn_name: String,
    pub node_id: NodeId,
    pub input_slice: String,
    pub count_expr: Expr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetalEcsKernelPlan {
    pub fn_name: String,
    pub node_id: NodeId,
    pub px: String,
    pub py: String,
    pub pz: String,
    pub vx: String,
    pub vy: String,
    pub vz: String,
    pub mass: String,
    pub energy: String,
    pub count_expr: Expr,
    pub dt_expr: Expr,
    pub damping_expr: Expr,
    pub gravity_expr: Expr,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoistedRegionPlan {
    pub loop_id: NodeId,
    pub region_id: NodeId,
    pub region_name: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParallelReport {
    pub split_slice_fn_count: usize,
    pub split_slice_param_count: usize,
    pub gcd_par_for_count: usize,
    pub gcd_par_reduce_count: usize,
    pub sme2_gemm_count: usize,
    pub metal_kernel_count: usize,
    pub hoisted_region_count: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParallelPlan {
    pub split_slice_fns: HashMap<String, Vec<SplitParamAbi>>,
    pub par_loops: HashMap<NodeId, ParRegionPlan>,
    pub gemm_kernels: HashMap<NodeId, GemmKernelPlan>,
    pub metal_reduces: HashMap<NodeId, MetalReduceKernelPlan>,
    pub metal_ecs: HashMap<NodeId, MetalEcsKernelPlan>,
    pub hoisted_regions: HashMap<NodeId, HoistedRegionPlan>,
    pub fast_math_fns: HashSet<String>,
    pub gpu_fns: HashSet<String>,
    pub uses_par_runtime: bool,
    pub uses_sme2: bool,
    pub uses_metal: bool,
    pub report: ParallelReport,
}

impl ParallelPlan {
    pub fn is_split_slice_fn(&self, fn_name: &str) -> bool {
        self.split_slice_fns
            .get(fn_name)
            .is_some_and(|params| params.iter().any(|p| matches!(p, SplitParamAbi::SplitSlice { .. })))
    }
}

pub fn analyze_parallel(
    prog: &Program,
    hir: &TypedHir,
    opt_plan: &OptimizationPlan,
    cost_model: &HardwareCostModel,
) -> ParallelPlan {
    let mut plan = ParallelPlan::default();
    let mut all_fn_names: HashSet<String> = HashSet::new();
    let mut const_names: HashSet<String> = HashSet::new();

    for item in &prog.items {
        match &item.body {
            ItemBody::Fn(f) => {
                all_fn_names.insert(f.sig.name.clone());
            }
            ItemBody::QKernel(q) => {
                all_fn_names.insert(q.name.clone());
            }
            ItemBody::Extern(ext) => {
                for sig in &ext.sigs {
                    all_fn_names.insert(sig.name.clone());
                }
            }
            ItemBody::Const { name, .. } => {
                const_names.insert(name.clone());
            }
            ItemBody::Struct(s) => {
                all_fn_names.insert(s.name.clone());
            }
            ItemBody::SoaTable(s) => {
                all_fn_names.insert(s.name.clone());
            }
            ItemBody::Enum(e) => {
                all_fn_names.insert(e.name.clone());
            }
            _ => {}
        }
    }

    for item in &prog.items {
        let fn_has_gpu = has_attr(&item.attrs, "gpu");
        let fn_has_fast_math = has_attr(&item.attrs, "fast_math");
        let fn_has_simd = has_attr(&item.attrs, "simd");
        let fn_tile_chunks = parse_tile_chunks(&item.attrs);

        if let ItemBody::Fn(f) = &item.body {
            if fn_has_fast_math {
                plan.fast_math_fns.insert(f.sig.name.clone());
            }
            if fn_has_gpu {
                plan.gpu_fns.insert(f.sig.name.clone());
            }

            // 1. Split-scalar slice ABI for internal Phase functions (non-extern, non-main, non-generic)
            let is_generic = f
                .sig
                .type_params
                .iter()
                .any(|tp| matches!(tp.kind, TypeParamKind::Type { .. }));
            if !is_generic && f.sig.name != "main" {
                let mut param_abis = Vec::with_capacity(f.sig.params.len());
                let mut any_split = false;
                for p in &f.sig.params {
                    if let BaseType::Ref { is_mut, inner } = &p.ty.base {
                        if matches!(inner.as_ref(), RefInner::Slice { len: None, .. }) {
                            param_abis.push(SplitParamAbi::SplitSlice { is_mut: *is_mut });
                            plan.report.split_slice_param_count += 1;
                            any_split = true;
                            continue;
                        }
                    }
                    param_abis.push(SplitParamAbi::Direct);
                }
                if any_split {
                    plan.report.split_slice_fn_count += 1;
                    plan.split_slice_fns.insert(f.sig.name.clone(), param_abis);
                }
            }

            let mut var_types: HashMap<String, HirType> = HashMap::new();
            for p in &f.sig.params {
                if let Some(ht) = hir.node_types.get(&p.id) {
                    var_types.insert(p.name.clone(), ht.clone());
                } else if let Some(ht) = type_expr_hint_to_hir(&p.ty) {
                    var_types.insert(p.name.clone(), ht);
                }
            }
            let eq_ctx =
                LengthEqContext::from_contracts_and_block(&f.sig.params, &f.contracts, &f.body);

            let mut walker = FnAnalyzer {
                fn_name: &f.sig.name,
                fn_has_gpu,
                fn_has_fast_math,
                fn_has_simd,
                fn_tile_chunks,
                hir,
                opt_plan,
                cost_model,
                all_fn_names: &all_fn_names,
                const_names: &const_names,
                var_types,
                eq_ctx,
                plan: &mut plan,
            };
            walker.visit_block(&f.body);
        }
    }

    plan
}

fn has_attr(attrs: &[Attr], name: &str) -> bool {
    attrs.iter().any(|a| a.name == name)
}

fn parse_tile_chunks(attrs: &[Attr]) -> Option<usize> {
    for a in attrs {
        if a.name == "tile" {
            for arg in &a.args {
                if let ExprKind::Literal(Literal::Int { value, .. }) = arg.value.kind {
                    if value >= 1 {
                        return Some((value as usize).min(4096));
                    }
                    break;
                }
            }
        }
    }
    None
}

fn type_expr_hint_to_hir(te: &TypeExpr) -> Option<HirType> {
    match &te.base {
        BaseType::Ref { is_mut, inner } => match inner.as_ref() {
            RefInner::Slice { elem, len: None } => {
                let e = type_expr_hint_to_hir(elem)?;
                let sl = HirType::Slice { elem: Box::new(e) };
                Some(if *is_mut {
                    HirType::MutRef {
                        region: None,
                        inner: Box::new(sl),
                    }
                } else {
                    HirType::Ref {
                        region: None,
                        inner: Box::new(sl),
                    }
                })
            }
            _ => None,
        },
        BaseType::Named { path, .. } => match path.as_joined().as_str() {
            "f32" => Some(HirType::Float(32)),
            "f64" => Some(HirType::Float(64)),
            "i32" => Some(HirType::Int(32)),
            "i64" => Some(HirType::Int(64)),
            "usize" => Some(HirType::UInt(64)),
            "bool" => Some(HirType::Bool),
            _ => None,
        },
        _ => None,
    }
}

#[derive(Debug, Default)]
struct LengthEqContext {
    slice_eq_vars: HashMap<String, HashSet<String>>,
    slice_plus1_vars: HashMap<String, HashSet<String>>,
    var_is_slice_len: HashMap<String, String>,
}

impl LengthEqContext {
    fn from_contracts_and_block(
        params: &[phase_ast::Param],
        contracts: &[ContractClause],
        body: &Block,
    ) -> Self {
        let mut ctx = Self::default();
        for c in contracts {
            if c.kind == ContractKind::Requires {
                ctx.ingest_cond(&c.expr);
            }
        }
        ctx.ingest_block_lets(body);
        let mut seen_top = HashSet::new();
        for p in params {
            seen_top.insert(p.name.clone());
        }
        for c in contracts {
            if c.kind == ContractKind::Requires {
                collect_expr_idents(&c.expr, &mut seen_top);
            }
        }
        let mut invalidated = HashSet::new();
        collect_invalidated_in_block(body, 0, &mut seen_top, &mut invalidated);
        for v in invalidated {
            ctx.invalidate_var(&v);
        }
        ctx
    }

    fn invalidate_var(&mut self, name: &str) {
        self.slice_eq_vars.remove(name);
        self.slice_plus1_vars.remove(name);
        self.var_is_slice_len.remove(name);
        let len_key = format!("{name}.len");
        for set in self.slice_eq_vars.values_mut() {
            set.remove(name);
            set.remove(&len_key);
        }
        for set in self.slice_plus1_vars.values_mut() {
            set.remove(name);
            set.remove(&len_key);
        }
        self.var_is_slice_len.retain(|_, sl| sl != name);
    }

    fn ingest_cond(&mut self, expr: &Expr) {
        if let ExprKind::Binary { op, lhs, rhs } = &expr.kind {
            if *op == BinOp::AndAnd {
                self.ingest_cond(lhs);
                self.ingest_cond(rhs);
            } else if *op == BinOp::Eq {
                self.record_eq(lhs, rhs);
                self.record_eq(rhs, lhs);
            }
        }
    }

    fn record_eq(&mut self, lhs: &Expr, rhs: &Expr) {
        if let Some(sl) = as_slice_len_name(lhs) {
            if let Some(v) = as_ident(rhs) {
                self.slice_eq_vars.entry(sl).or_default().insert(v);
            } else if let Some(other_sl) = as_slice_len_name(rhs) {
                self.slice_eq_vars
                    .entry(sl)
                    .or_default()
                    .insert(format!("{other_sl}.len"));
            } else if let ExprKind::Binary {
                op: BinOp::Add,
                lhs: al,
                rhs: ar,
            } = &rhs.kind
            {
                if is_int_one(ar) {
                    if let Some(v) = as_ident(al) {
                        self.slice_plus1_vars.entry(sl).or_default().insert(v);
                    } else if let Some(other_sl) = as_slice_len_name(al) {
                        self.slice_plus1_vars
                            .entry(sl)
                            .or_default()
                            .insert(format!("{other_sl}.len"));
                    }
                }
            }
        }
    }

    fn ingest_block_lets(&mut self, block: &Block) {
        for s in &block.stmts {
            if let Stmt::Tail(TailStmt::Let {
                pattern, init, ..
            }) = s
            {
                if let PatternKind::Path(p) = &pattern.kind {
                    if p.segments.len() == 1 {
                        let vname = &p.segments[0];
                        if let Some(sl) = as_slice_len_name(init) {
                            self.var_is_slice_len.insert(vname.clone(), sl.clone());
                            self.slice_eq_vars
                                .entry(sl)
                                .or_default()
                                .insert(vname.clone());
                        } else if let ExprKind::Alloc { size, .. } = &init.kind {
                            if let Some(sz_v) = as_ident(size) {
                                self.slice_eq_vars
                                    .entry(vname.clone())
                                    .or_default()
                                    .insert(sz_v);
                            } else if let Some(sl) = as_slice_len_name(size) {
                                self.slice_eq_vars
                                    .entry(vname.clone())
                                    .or_default()
                                    .insert(format!("{sl}.len"));
                            }
                        } else if let ExprKind::Call { callee, args, .. } = &init.kind {
                            if args.len() == 1 {
                                if let ExprKind::Path(cp) = &callee.kind {
                                    if cp.segments.len() == 2 && cp.segments[1] == "new" {
                                        let size = &args[0].value;
                                        if let Some(sz_v) = as_ident(size) {
                                            self.slice_eq_vars
                                                .entry(vname.clone())
                                                .or_default()
                                                .insert(sz_v);
                                        } else if let Some(sl) = as_slice_len_name(size) {
                                            self.slice_eq_vars
                                                .entry(vname.clone())
                                                .or_default()
                                                .insert(format!("{sl}.len"));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if let Stmt::Tail(TailStmt::Expr(Expr {
                kind: ExprKind::Region { body, .. },
                ..
            })) = s
            {
                self.ingest_block_lets(body);
            }
        }
        if let Some(tail) = &block.tail {
            if let TailStmt::Expr(Expr {
                kind: ExprKind::Region { body, .. },
                ..
            }) = tail.as_ref()
            {
                self.ingest_block_lets(body);
            }
        }
    }

    fn proven_for_end(&self, end_expr: &Expr) -> (Vec<String>, Vec<String>) {
        let mut keys = Vec::new();
        if let Some(v) = as_ident(end_expr) {
            keys.push(v.clone());
            if let Some(sl) = self.var_is_slice_len.get(&v) {
                keys.push(format!("{sl}.len"));
            }
        } else if let Some(sl) = as_slice_len_name(end_expr) {
            keys.push(format!("{sl}.len"));
        }

        let mut eq_slices = Vec::new();
        for (sl, set) in &self.slice_eq_vars {
            if keys.iter().any(|k| set.contains(k)) {
                eq_slices.push(sl.clone());
            }
        }
        if let Some(sl) = as_slice_len_name(end_expr) {
            if !eq_slices.contains(&sl) {
                eq_slices.push(sl);
            }
        }
        if let Some(v) = as_ident(end_expr) {
            if let Some(sl) = self.var_is_slice_len.get(&v) {
                if !eq_slices.contains(sl) {
                    eq_slices.push(sl.clone());
                }
            }
        }

        let mut added = true;
        while added {
            added = false;
            let snapshot = eq_slices.clone();
            for s in &snapshot {
                let key = format!("{s}.len");
                for (sl, set) in &self.slice_eq_vars {
                    if set.contains(&key) && !eq_slices.contains(sl) {
                        eq_slices.push(sl.clone());
                        added = true;
                    }
                }
            }
        }

        let mut plus1_slices = Vec::new();
        for (sl, set) in &self.slice_plus1_vars {
            if keys.iter().any(|k| set.contains(k))
                || eq_slices.iter().any(|es| set.contains(&format!("{es}.len")))
            {
                plus1_slices.push(sl.clone());
            }
        }

        eq_slices.sort();
        plus1_slices.sort();
        (eq_slices, plus1_slices)
    }
}

struct FnAnalyzer<'a> {
    fn_name: &'a str,
    fn_has_gpu: bool,
    fn_has_fast_math: bool,
    fn_has_simd: bool,
    fn_tile_chunks: Option<usize>,
    hir: &'a TypedHir,
    opt_plan: &'a OptimizationPlan,
    cost_model: &'a HardwareCostModel,
    all_fn_names: &'a HashSet<String>,
    const_names: &'a HashSet<String>,
    var_types: HashMap<String, HirType>,
    eq_ctx: LengthEqContext,
    plan: &'a mut ParallelPlan,
}

impl<'a> FnAnalyzer<'a> {
    fn visit_block(&mut self, block: &Block) {
        let mut local_types_added = Vec::new();
        for stmt in &block.stmts {
            if let Stmt::Tail(TailStmt::Let {
                id,
                pattern,
                ty,
                init,
                ..
            }) = stmt
            {
                if let PatternKind::Path(p) = &pattern.kind {
                    if p.segments.len() == 1 {
                        let name = p.segments[0].clone();
                        let hty = self
                            .hir
                            .node_types
                            .get(&init.id)
                            .or_else(|| {
                                self.hir
                                    .node_types
                                    .get(id)
                                    .filter(|t| !matches!(t, HirType::Unit))
                            })
                            .cloned()
                            .or_else(|| ty.as_ref().and_then(type_expr_hint_to_hir))
                            .or_else(|| {
                                if let ExprKind::Alloc { ty: alloc_ty, .. } = &init.kind {
                                    type_expr_hint_to_hir(alloc_ty).map(|e| HirType::MutRef {
                                        region: None,
                                        inner: Box::new(HirType::Slice { elem: Box::new(e) }),
                                    })
                                } else {
                                    None
                                }
                            });
                        if let Some(t) = hty {
                            self.var_types.insert(name.clone(), t);
                            local_types_added.push(name);
                        }
                    }
                }
            }
            self.visit_stmt(stmt);
        }
        if let Some(tail) = &block.tail {
            self.visit_tail(tail);
        }
        for name in local_types_added {
            self.var_types.remove(&name);
        }
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Tail(t) => self.visit_tail(t),
            Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => self.visit_block(body),
            Stmt::For {
                id,
                var,
                iter,
                body,
                ..
            } => {
                self.visit_expr(iter);
                if let Some((reg_id, reg_name)) = detect_single_region_body(body) {
                    self.plan.hoisted_regions.insert(
                        *id,
                        HoistedRegionPlan {
                            loop_id: *id,
                            region_id: reg_id,
                            region_name: reg_name,
                        },
                    );
                    self.plan.report.hoisted_region_count += 1;
                }
                self.var_types.insert(var.clone(), HirType::UInt(64));
                self.visit_block(body);
                self.var_types.remove(var);
            }
            Stmt::While { cond, body, .. } => {
                self.visit_expr(cond);
                self.visit_block(body);
            }
            Stmt::ParFor {
                id,
                attrs,
                var,
                iter,
                body,
                ..
            } => {
                let is_gpu = self.fn_has_gpu || has_attr(attrs, "gpu");
                let is_fast_math = self.fn_has_fast_math || has_attr(attrs, "fast_math");
                let is_simd = self.fn_has_simd || has_attr(attrs, "simd");
                let tile_chunks = parse_tile_chunks(attrs).or(self.fn_tile_chunks);

                if let Some(gemm) = self.try_match_gemm(*id, var, iter, body, is_gpu) {
                    match gemm.target {
                        ExecutionTarget::Metal4Gpu => {
                            self.plan.uses_metal = true;
                            self.plan.report.metal_kernel_count += 1;
                        }
                        ExecutionTarget::Sme2Fmopa32x32 => {
                            self.plan.uses_sme2 = true;
                            self.plan.report.sme2_gemm_count += 1;
                        }
                        _ => {}
                    }
                    self.plan.gemm_kernels.insert(*id, gemm);
                    return;
                }

                if is_gpu {
                    if let Some(ecs) = self.try_match_metal_ecs(*id, var, iter, body) {
                        self.plan.uses_metal = true;
                        self.plan.report.metal_kernel_count += 1;
                        self.plan.metal_ecs.insert(*id, ecs);
                        return;
                    }
                }

                let par_plan = self.analyze_par_loop(
                    *id,
                    ParLoopKind::ParFor,
                    var,
                    iter,
                    body,
                    is_gpu,
                    is_fast_math,
                    is_simd,
                    tile_chunks,
                );
                if par_plan.thunk_eligible {
                    self.plan.uses_par_runtime = true;
                    self.plan.report.gcd_par_for_count += 1;
                }
                self.plan.par_loops.insert(*id, par_plan);
            }
        }
    }

    fn visit_tail(&mut self, tail: &TailStmt) {
        match tail {
            TailStmt::Let { init, .. } => self.visit_expr(init),
            TailStmt::Assign { lhs, rhs, .. } => {
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            TailStmt::Return { value, .. } | TailStmt::Break { value, .. } => {
                if let Some(v) = value {
                    self.visit_expr(v);
                }
            }
            TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
                self.visit_expr(cond);
            }
            TailStmt::Expr(e) => self.visit_expr(e),
            TailStmt::Continue { .. } => {}
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => self.visit_block(b),
            ExprKind::If { .. } => {
                let mut cur = expr;
                loop {
                    let ExprKind::If {
                        cond,
                        then_block,
                        else_branch,
                    } = &cur.kind
                    else {
                        self.visit_expr(cur);
                        break;
                    };
                    self.visit_expr(cond);
                    self.visit_block(then_block);
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            self.visit_block(b);
                            break;
                        }
                        Some(ElseBranch::If(e)) => cur = e,
                        None => break,
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.visit_expr(scrutinee);
                for a in arms {
                    self.visit_expr(&a.body);
                }
            }
            ExprKind::ParReduce {
                op,
                init,
                var,
                iter,
                body,
                ..
            } => {
                self.visit_expr(init);
                self.visit_expr(iter);

                if self.fn_has_gpu {
                    if let Some(mred) =
                        self.try_match_metal_reduce_sum(expr.id, op, init, var, iter, body)
                    {
                        self.plan.uses_metal = true;
                        self.plan.report.metal_kernel_count += 1;
                        self.plan.metal_reduces.insert(expr.id, mred);
                        return;
                    }
                }

                let par_plan = self.analyze_par_loop(
                    expr.id,
                    ParLoopKind::ParReduce {
                        op: ReduceKind::from(op),
                        fast_math: self.fn_has_fast_math,
                    },
                    var,
                    iter,
                    body,
                    self.fn_has_gpu,
                    self.fn_has_fast_math,
                    self.fn_has_simd,
                    self.fn_tile_chunks,
                );
                if par_plan.thunk_eligible {
                    self.plan.uses_par_runtime = true;
                    self.plan.report.gcd_par_reduce_count += 1;
                }
                self.plan.par_loops.insert(expr.id, par_plan);
            }
            ExprKind::Binary { op, lhs, rhs } => {
                if *op == BinOp::MatMul {
                    if self.fn_has_gpu {
                        self.plan.uses_metal = true;
                    } else {
                        self.plan.uses_sme2 = true;
                    }
                }
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            ExprKind::TensorContract { .. } => {
                if self.fn_has_gpu {
                    self.plan.uses_metal = true;
                } else {
                    self.plan.uses_sme2 = true;
                }
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::FieldAccess { target: inner, .. } => self.visit_expr(inner),
            ExprKind::Range { start, end, .. } => {
                self.visit_expr(start);
                self.visit_expr(end);
            }
            ExprKind::Index { target, indices } => {
                self.visit_expr(target);
                for idx in indices {
                    self.visit_expr(idx);
                }
            }
            ExprKind::Call { callee, args, .. } => {
                self.visit_expr(callee);
                for a in args {
                    self.visit_expr(&a.value);
                }
            }
            ExprKind::Tuple(es) | ExprKind::Array(es) => {
                for e in es {
                    self.visit_expr(e);
                }
            }
            ExprKind::Alloc { size, .. } => self.visit_expr(size),
            ExprKind::TensorNew { dims, args, .. } => {
                for d in dims {
                    self.visit_expr(d);
                }
                for a in args {
                    self.visit_expr(&a.value);
                }
            }
            ExprKind::Closure { body, .. } => self.visit_expr(body),
            _ => {}
        }
    }

    fn slice_elem_float_bits(&self, slice_name: &str) -> Option<u16> {
        let ht = self.var_types.get(slice_name)?;
        match ht {
            HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => match inner.as_ref() {
                HirType::Slice { elem } => match elem.as_ref() {
                    HirType::Float(bits) => Some(*bits),
                    _ => None,
                },
                _ => None,
            },
            HirType::Slice { elem } | HirType::RefSlice { elem, .. } => match elem.as_ref() {
                HirType::Float(bits) => Some(*bits),
                _ => None,
            },
            _ => None,
        }
    }

    fn is_mut_slice(&self, name: &str) -> bool {
        match self.var_types.get(name) {
            Some(HirType::MutRef { inner, .. }) => {
                matches!(inner.as_ref(), HirType::Slice { .. } | HirType::RefSlice { is_mut: true, .. })
            }
            Some(HirType::Slice { .. }) => true, // `alloc<T>(n)` returns an owned mutable slice
            Some(HirType::RefSlice { is_mut, .. }) => *is_mut,
            _ => false,
        }
    }

    fn is_slice(&self, name: &str) -> bool {
        match self.var_types.get(name) {
            Some(HirType::Ref { inner, .. }) | Some(HirType::MutRef { inner, .. }) => {
                matches!(inner.as_ref(), HirType::Slice { .. } | HirType::RefSlice { .. })
            }
            Some(HirType::Slice { .. }) | Some(HirType::RefSlice { .. }) => true,
            _ => false,
        }
    }

    fn try_match_gemm(
        &self,
        par_id: NodeId,
        i_var: &str,
        i_iter: &Expr,
        i_body: &Block,
        is_gpu: bool,
    ) -> Option<GemmKernelPlan> {
        let (false, i_start, m_expr) = match_range(i_iter)? else {
            return None;
        };
        if !is_int_zero(i_start) || i_body.tail.is_some() || i_body.stmts.len() != 1 {
            return None;
        }
        let Stmt::For {
            var: j_var,
            iter: j_iter,
            body: j_body,
            ..
        } = &i_body.stmts[0]
        else {
            return None;
        };
        let (false, j_start, n_expr) = match_range(j_iter)? else {
            return None;
        };
        if !is_int_zero(j_start) {
            return None;
        }

        // Flatten j_body stmts + tail into a list of steps:
        // Step 0: `let mut acc = 0.0`
        // Step 1: `for p in 0..K { acc += a[i * k + p] * b[p * n + j] }`
        // Optional epilogue + final `c[i * n + j] = ...`
        let mut j_stmts = j_body.stmts.clone();
        if let Some(t) = &j_body.tail {
            j_stmts.push(Stmt::Tail((**t).clone()));
        }
        if j_stmts.len() < 3 || j_stmts.len() > 4 {
            return None;
        }

        let Stmt::Tail(TailStmt::Let {
            is_mut: true,
            pattern: acc_pat,
            init: acc_init,
            ..
        }) = &j_stmts[0]
        else {
            return None;
        };
        let acc_var = match_pat_ident(acc_pat)?;
        if !is_float_zero(acc_init) {
            return None;
        }

        let Stmt::For {
            var: p_var,
            iter: p_iter,
            body: p_body,
            ..
        } = &j_stmts[1]
        else {
            return None;
        };
        let (false, p_start, k_expr) = match_range(p_iter)? else {
            return None;
        };
        let p_stmt = if p_body.stmts.len() == 1 && p_body.tail.is_none() {
            &p_body.stmts[0]
        } else if p_body.stmts.is_empty() {
            let tail_s = p_body.tail.as_deref()?;
            // Use temporary Stmt wrapper via match below
            return self.finish_match_gemm(
                par_id,
                i_var,
                j_var,
                p_var,
                m_expr,
                n_expr,
                k_expr,
                p_start,
                &Stmt::Tail(tail_s.clone()),
                &j_stmts,
                &acc_var,
                is_gpu,
            );
        } else {
            return None;
        };
        self.finish_match_gemm(
            par_id,
            i_var,
            j_var,
            p_var,
            m_expr,
            n_expr,
            k_expr,
            p_start,
            p_stmt,
            &j_stmts,
            &acc_var,
            is_gpu,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_match_gemm(
        &self,
        par_id: NodeId,
        i_var: &str,
        j_var: &str,
        p_var: &str,
        m_expr: &Expr,
        n_expr: &Expr,
        k_expr: &Expr,
        p_start: &Expr,
        p_stmt: &Stmt,
        j_stmts: &[Stmt],
        acc_var: &str,
        is_gpu: bool,
    ) -> Option<GemmKernelPlan> {
        if !is_int_zero(p_start) {
            return None;
        }

        let (a_name, a_stride, b_name, b_stride) =
            match_gemm_mac(p_stmt, acc_var, i_var, j_var, p_var)?;
        if !expr_equiv(&a_stride, k_expr) || !expr_equiv(&b_stride, n_expr) {
            return None;
        }

        // Match epilogue + store into c[i * n + j]
        let (c_name, c_stride, bias_name, apply_relu) = if j_stmts.len() == 3 {
            let Stmt::Tail(TailStmt::Assign {
                lhs,
                op: AssignOp::Assign,
                rhs,
                ..
            }) = &j_stmts[2]
            else {
                return None;
            };
            let (cn, cs) = match_2d_index(lhs, i_var, j_var)?;
            let (bn, relu) = match_gemm_epilogue(rhs, acc_var, j_var, None)?;
            (cn, cs, bn, relu)
        } else {
            // j_stmts.len() == 4: `let z = acc + bias[j]`, then `c[i * n + j] = if z > 0 { z } else { 0 }`
            let Stmt::Tail(TailStmt::Let {
                pattern: z_pat,
                init: z_init,
                ..
            }) = &j_stmts[2]
            else {
                return None;
            };
            let z_var = match_pat_ident(z_pat)?;
            let (bn_z, relu_z) = match_gemm_epilogue(z_init, acc_var, j_var, None)?;
            if relu_z {
                return None;
            }
            let Stmt::Tail(TailStmt::Assign {
                lhs,
                op: AssignOp::Assign,
                rhs,
                ..
            }) = &j_stmts[3]
            else {
                return None;
            };
            let (cn, cs) = match_2d_index(lhs, i_var, j_var)?;
            let (bn_final, relu_final) = match_gemm_epilogue(rhs, &z_var, j_var, None)?;
            if bn_z.is_some() && bn_final.is_some() {
                return None;
            }
            (cn, cs, bn_z.or(bn_final), relu_final)
        };

        if !expr_equiv(&c_stride, n_expr) {
            return None;
        }

        let a_bits = self.slice_elem_float_bits(&a_name)?;
        let b_bits = self.slice_elem_float_bits(&b_name)?;
        let c_bits = self.slice_elem_float_bits(&c_name)?;
        if a_bits != b_bits || a_bits != c_bits {
            return None;
        }
        if let Some(ref bn) = bias_name {
            if self.slice_elem_float_bits(bn) != Some(a_bits) {
                return None;
            }
        }
        let is_f64 = match a_bits {
            32 => false,
            64 => true,
            _ => return None,
        };

        if is_f64 && (is_gpu || bias_name.is_some() || apply_relu) {
            return None;
        }

        let target = if is_gpu {
            ExecutionTarget::Metal4Gpu
        } else {
            ExecutionTarget::Sme2Fmopa32x32
        };

        Some(GemmKernelPlan {
            fn_name: self.fn_name.to_string(),
            node_id: par_id,
            target,
            is_f64,
            a_name,
            b_name,
            c_name,
            bias_name,
            apply_relu,
            m_expr: m_expr.clone(),
            n_expr: n_expr.clone(),
            k_expr: k_expr.clone(),
        })
    }

    fn try_match_metal_reduce_sum(
        &self,
        red_id: NodeId,
        op: &ReduceOp,
        init: &Expr,
        var: &str,
        iter: &Expr,
        body: &Block,
    ) -> Option<MetalReduceKernelPlan> {
        if *op != ReduceOp::Add || !is_float_zero(init) {
            return None;
        }
        let (false, start, end) = match_range(iter)? else {
            return None;
        };
        if !is_int_zero(start) || !body.stmts.is_empty() {
            return None;
        }
        let tail = body.tail.as_deref()?;
        let TailStmt::Expr(Expr {
            kind: ExprKind::Index { target, indices },
            ..
        }) = tail
        else {
            return None;
        };
        if indices.len() != 1 || as_ident(&indices[0]).as_deref() != Some(var) {
            return None;
        }
        let slice_name = as_ident(target)?;
        if self.slice_elem_float_bits(&slice_name) != Some(32) {
            return None;
        }
        Some(MetalReduceKernelPlan {
            fn_name: self.fn_name.to_string(),
            node_id: red_id,
            input_slice: slice_name,
            count_expr: end.clone(),
        })
    }

    fn try_match_metal_ecs(
        &self,
        par_id: NodeId,
        var: &str,
        iter: &Expr,
        body: &Block,
    ) -> Option<MetalEcsKernelPlan> {
        let (false, start, count_expr) = match_range(iter)? else {
            return None;
        };
        if !is_int_zero(start) {
            return None;
        }

        for req in ["vx", "vy", "vz", "px", "py", "pz", "mass", "energy"] {
            if self.slice_elem_float_bits(req) != Some(32) {
                return None;
            }
        }

        // Collect all statements + tail sequentially; allow only `let` bindings and `[var]` assignments.
        let mut all_stmts: Vec<Stmt> = body.stmts.clone();
        if let Some(tail) = &body.tail {
            all_stmts.push(Stmt::Tail((**tail).clone()));
        }

        let mut env: HashMap<String, (Expr, HashSet<String>)> = HashMap::new();
        let mut invalidated_lets: HashSet<String> = HashSet::new();
        let mut writes: HashMap<String, (usize, Expr)> = HashMap::new();
        for (stmt_idx, s) in all_stmts.iter().enumerate() {
            match s {
                Stmt::Tail(TailStmt::Let {
                    is_mut: false,
                    pattern,
                    init,
                    ..
                }) => {
                    let nm = match_pat_ident(pattern)?;
                    if env.contains_key(&nm) || invalidated_lets.contains(&nm) {
                        return None;
                    }
                    let expanded = substitute_lets_checked(init, &env, &invalidated_lets)?;
                    let mut deps = HashSet::new();
                    collect_expr_idents(&expanded, &mut deps);
                    deps.retain(|d| {
                        matches!(
                            d.as_str(),
                            "vx" | "vy" | "vz" | "px" | "py" | "pz" | "mass" | "energy"
                        )
                    });
                    env.insert(nm, (expanded, deps));
                }
                Stmt::Tail(TailStmt::Assign { lhs, op, rhs, .. }) => {
                    let (target_slice, idx_var) = match_slice_elem_1d(lhs)?;
                    if idx_var != var {
                        return None;
                    }
                    if !matches!(
                        target_slice.as_str(),
                        "vx" | "vy" | "vz" | "px" | "py" | "pz" | "energy"
                    ) {
                        return None;
                    }
                    let subst_rhs = substitute_lets_checked(rhs, &env, &invalidated_lets)?;
                    let effective_rhs = match op {
                        AssignOp::Assign => subst_rhs,
                        AssignOp::AddAssign => Expr {
                            id: NodeId(0),
                            span: rhs.span,
                            kind: ExprKind::Binary {
                                op: BinOp::Add,
                                lhs: Box::new(lhs.clone()),
                                rhs: Box::new(subst_rhs),
                            },
                        },
                        AssignOp::MulAssign => Expr {
                            id: NodeId(0),
                            span: rhs.span,
                            kind: ExprKind::Binary {
                                op: BinOp::Mul,
                                lhs: Box::new(lhs.clone()),
                                rhs: Box::new(subst_rhs),
                            },
                        },
                        _ => return None,
                    };
                    if writes.contains_key(&target_slice) {
                        return None;
                    }
                    // Any previously bound `let` reading `target_slice` captured the pre-write value and
                    // must not be substituted across this mutation (unless it equals `effective_rhs`).
                    env.retain(|k, (bound, deps)| {
                        if deps.contains(&target_slice) && !expr_struct_eq(bound, &effective_rhs) {
                            invalidated_lets.insert(k.clone());
                            false
                        } else {
                            true
                        }
                    });
                    writes.insert(target_slice, (stmt_idx, effective_rhs));
                }
                _ => return None,
            }
        }

        if writes.len() != 7 {
            return None;
        }

        // Validate vx[i] = vx[i] * damp, vz[i] = vz[i] * damp
        let (vx_ord, vx_rhs) = writes.get("vx")?;
        let damp_x = match_mul_with_slice_elem(vx_rhs, "vx", var)?;
        let (vz_ord, vz_rhs) = writes.get("vz")?;
        let damp_z = match_mul_with_slice_elem(vz_rhs, "vz", var)?;
        if !expr_struct_eq(&damp_x, &damp_z) {
            return None;
        }

        // Validate vy[i] = (vy[i] + grav * dt) * damp
        let (vy_ord, vy_rhs) = writes.get("vy")?;
        let (vy_inner, damp_y) = match_binary_comm(vy_rhs, BinOp::Mul)?;
        let (vy_base, grav_dt, dt_from_vy, grav_expr) = if is_slice_elem(vy_inner, "vy", var) {
            return None;
        } else {
            let (l, r) = match_binary_add(vy_inner)?;
            let (gd, is_y_lhs) = if is_slice_elem(l, "vy", var) {
                (r, true)
            } else if is_slice_elem(r, "vy", var) {
                (l, false)
            } else {
                return None;
            };
            let _ = is_y_lhs;
            let (ga, gb) = match_binary_mul(gd)?;
            (vy_inner, gd, ga, gb)
        };
        let _ = (vy_base, grav_dt);
        if !expr_struct_eq(&damp_x, &damp_y) {
            return None;
        }

        // Validate semi-implicit Euler ordering for px/py/pz:
        // Direct `vx[i]`/`vy[i]`/`vz[i]` reads are ONLY semi-implicit when performed AFTER vx/vy/vz were updated.
        let (px_ord, px_rhs) = writes.get("px")?;
        let dt_px = match_pos_update(px_rhs, "px", "vx", vx_rhs, var, px_ord > vx_ord)?;
        let (py_ord, py_rhs) = writes.get("py")?;
        let dt_py = match_pos_update(py_rhs, "py", "vy", vy_rhs, var, py_ord > vy_ord)?;
        let (pz_ord, pz_rhs) = writes.get("pz")?;
        let dt_pz = match_pos_update(pz_rhs, "pz", "vz", vz_rhs, var, pz_ord > vz_ord)?;
        if !expr_struct_eq(&dt_px, &dt_py) || !expr_struct_eq(&dt_px, &dt_pz) {
            return None;
        }
        let dt_expr = dt_px.clone();
        let actual_gravity = if expr_struct_eq(&dt_from_vy, &dt_expr) {
            grav_expr.clone()
        } else if expr_struct_eq(&grav_expr, &dt_expr) {
            dt_from_vy.clone()
        } else {
            return None;
        };

        // Validate energy[i] = 0.5 * mass[i] * (nvx^2 + nvy^2 + nvz^2) using post-update velocities
        let (en_ord, en_rhs) = writes.get("energy")?;
        if !match_kinetic_energy(
            en_rhs,
            var,
            vx_rhs,
            vy_rhs,
            vz_rhs,
            en_ord > vx_ord,
            en_ord > vy_ord,
            en_ord > vz_ord,
        ) {
            return None;
        }

        if !self.is_pure_loop_invariant_f32(&dt_expr, var)
            || !self.is_pure_loop_invariant_f32(&damp_x, var)
            || !self.is_pure_loop_invariant_f32(&actual_gravity, var)
        {
            return None;
        }

        Some(MetalEcsKernelPlan {
            fn_name: self.fn_name.to_string(),
            node_id: par_id,
            px: "px".into(),
            py: "py".into(),
            pz: "pz".into(),
            vx: "vx".into(),
            vy: "vy".into(),
            vz: "vz".into(),
            mass: "mass".into(),
            energy: "energy".into(),
            count_expr: count_expr.clone(),
            dt_expr,
            damping_expr: damp_x,
            gravity_expr: actual_gravity,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_par_loop(
        &self,
        node_id: NodeId,
        kind: ParLoopKind,
        var: &str,
        iter: &Expr,
        body: &Block,
        is_gpu: bool,
        is_fast_math: bool,
        is_simd: bool,
        tile_chunks: Option<usize>,
    ) -> ParRegionPlan {
        let is_par_reduce = matches!(kind, ParLoopKind::ParReduce { .. });
        let allows_reassoc_fp = is_par_reduce || is_fast_math;

        let mut collector = BodyCaptureCollector {
            loop_var: var,
            all_fn_names: self.all_fn_names,
            const_names: self.const_names,
            local_scopes: vec![HashSet::from([var.to_string()])],
            local_regions: HashSet::new(),
            captures_order: Vec::new(),
            captures_seen: HashSet::new(),
            mut_slice_writes: HashSet::new(),
            has_inner_loop: false,
            ineligible_reason: None,
        };
        collector.visit_block(body);

        // Verify range iterator
        let range_info = match_range(iter);
        if range_info.is_none() && collector.ineligible_reason.is_none() {
            collector.ineligible_reason = Some("iterator is not a range".into());
        }

        // Check capture types: reject non-Copy non-Slice/non-Tensor/non-Ref captures
        let mut captures = Vec::new();
        let mut noalias_mut_slices = Vec::new();
        for cname in collector.captures_order {
            let is_sl = self.is_slice(&cname);
            let is_mut_sl = self.is_mut_slice(&cname) && collector.mut_slice_writes.contains(&cname);
            if let Some(ht) = self.var_types.get(&cname) {
                if ht.is_quantum() {
                    collector.ineligible_reason =
                        Some(format!("cannot capture quantum binding `{cname}` in GCD thunk"));
                }
            }
            if is_mut_sl {
                noalias_mut_slices.push(cname.clone());
            }
            captures.push(ParCapture {
                name: cname,
                is_mut_slice_write: is_mut_sl,
                is_slice: is_sl,
            });
        }

        let (proven_len_slices, proven_len_plus1_slices) =
            if let Some((false, start, end)) = range_info {
                if is_int_zero(start) {
                    self.eq_ctx.proven_for_end(end)
                } else {
                    (Vec::new(), Vec::new())
                }
            } else {
                (Vec::new(), Vec::new())
            };

        let target = if let Some(sd) = self.opt_plan.schedule_by_node.get(&node_id) {
            sd.target
        } else if is_gpu {
            ExecutionTarget::Metal4Gpu
        } else if is_simd {
            ExecutionTarget::NeonSimd
        } else {
            ExecutionTarget::GcdParallel
        };

        let gcd_threshold = if collector.has_inner_loop && tile_chunks.is_some() {
            // Coarse-grained explicitly tiled outer loop (e.g., `#tile(15) par for`
            // over chunk/tile work items with nested loops): parallelize from 2+ items.
            2
        } else if collector.has_inner_loop {
            (self.cost_model.gcd_crossover_elements / 8).max(256)
        } else {
            self.cost_model.gcd_crossover_elements
        };

        ParRegionPlan {
            node_id,
            fn_name: self.fn_name.to_string(),
            kind,
            target,
            allows_reassoc_fp,
            noalias_mut_slices,
            proven_len_slices,
            proven_len_plus1_slices,
            captures,
            thunk_eligible: collector.ineligible_reason.is_none(),
            ineligible_reason: collector.ineligible_reason,
            gcd_threshold,
            tile_chunks,
        }
    }
}

struct BodyCaptureCollector<'a> {
    loop_var: &'a str,
    all_fn_names: &'a HashSet<String>,
    const_names: &'a HashSet<String>,
    local_scopes: Vec<HashSet<String>>,
    local_regions: HashSet<String>,
    captures_order: Vec<String>,
    captures_seen: HashSet<String>,
    mut_slice_writes: HashSet<String>,
    has_inner_loop: bool,
    ineligible_reason: Option<String>,
}

impl<'a> BodyCaptureCollector<'a> {
    fn is_local(&self, name: &str) -> bool {
        self.local_scopes.iter().rev().any(|s| s.contains(name))
    }

    fn record_ref(&mut self, name: &str) {
        if self.is_local(name)
            || self.all_fn_names.contains(name)
            || self.const_names.contains(name)
            || is_pure_math_builtin_name(name)
        {
            return;
        }
        if self.captures_seen.insert(name.to_string()) {
            self.captures_order.push(name.to_string());
        }
    }

    fn push_scope(&mut self) {
        self.local_scopes.push(HashSet::new());
    }

    fn pop_scope(&mut self) {
        self.local_scopes.pop();
    }

    fn define_pat(&mut self, pat: &Pattern) {
        match &pat.kind {
            PatternKind::Path(p) if p.segments.len() == 1 => {
                if let Some(top) = self.local_scopes.last_mut() {
                    top.insert(p.segments[0].clone());
                }
            }
            PatternKind::Tuple(ps) | PatternKind::VariantTuple { patterns: ps, .. } => {
                for p in ps {
                    self.define_pat(p);
                }
            }
            _ => {}
        }
    }

    fn visit_block(&mut self, b: &Block) {
        self.push_scope();
        for s in &b.stmts {
            self.visit_stmt(s, 0);
        }
        if let Some(t) = &b.tail {
            self.visit_tail(t, 0);
        }
        self.pop_scope();
    }

    fn visit_stmt(&mut self, s: &Stmt, inner_loop_depth: usize) {
        match s {
            Stmt::Tail(t) => self.visit_tail(t, inner_loop_depth),
            Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
                self.push_scope();
                for st in &body.stmts {
                    self.visit_stmt(st, inner_loop_depth);
                }
                if let Some(t) = &body.tail {
                    self.visit_tail(t, inner_loop_depth);
                }
                self.pop_scope();
            }
            Stmt::For {
                var, iter, body, ..
            }
            | Stmt::ParFor {
                var, iter, body, ..
            } => {
                self.has_inner_loop = true;
                self.visit_expr(iter, inner_loop_depth);
                self.push_scope();
                if let Some(top) = self.local_scopes.last_mut() {
                    top.insert(var.clone());
                }
                for st in &body.stmts {
                    self.visit_stmt(st, inner_loop_depth + 1);
                }
                if let Some(t) = &body.tail {
                    self.visit_tail(t, inner_loop_depth + 1);
                }
                self.pop_scope();
            }
            Stmt::While { cond, body, .. } => {
                self.has_inner_loop = true;
                self.visit_expr(cond, inner_loop_depth);
                self.push_scope();
                for st in &body.stmts {
                    self.visit_stmt(st, inner_loop_depth + 1);
                }
                if let Some(t) = &body.tail {
                    self.visit_tail(t, inner_loop_depth + 1);
                }
                self.pop_scope();
            }
        }
    }

    fn visit_tail(&mut self, t: &TailStmt, inner_loop_depth: usize) {
        match t {
            TailStmt::Let { pattern, init, .. } => {
                self.visit_expr(init, inner_loop_depth);
                self.define_pat(pattern);
            }
            TailStmt::Assign { lhs, rhs, .. } => {
                if let ExprKind::Index { target, .. } = &lhs.kind {
                    if let Some(nm) = as_ident(target) {
                        if !self.is_local(&nm) {
                            self.mut_slice_writes.insert(nm);
                        }
                    }
                }
                self.visit_expr(lhs, inner_loop_depth);
                self.visit_expr(rhs, inner_loop_depth);
            }
            TailStmt::Return { .. } => {
                self.ineligible_reason = Some("return inside par loop body".into());
            }
            TailStmt::Break { .. } | TailStmt::Continue { .. } => {
                if inner_loop_depth == 0 {
                    self.ineligible_reason = Some("break/continue targeting par loop".into());
                }
            }
            TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
                self.visit_expr(cond, inner_loop_depth);
            }
            TailStmt::Expr(e) => self.visit_expr(e, inner_loop_depth),
        }
    }

    fn visit_expr(&mut self, e: &Expr, inner_loop_depth: usize) {
        match &e.kind {
            ExprKind::Path(p) => {
                if p.segments.len() == 1 {
                    let nm = &p.segments[0];
                    if nm != self.loop_var {
                        self.record_ref(nm);
                    }
                }
            }
            ExprKind::Block(b) => {
                self.push_scope();
                for st in &b.stmts {
                    self.visit_stmt(st, inner_loop_depth);
                }
                if let Some(t) = &b.tail {
                    self.visit_tail(t, inner_loop_depth);
                }
                self.pop_scope();
            }
            ExprKind::Region { name, body, .. } => {
                self.local_regions.insert(name.clone());
                self.push_scope();
                for st in &body.stmts {
                    self.visit_stmt(st, inner_loop_depth);
                }
                if let Some(t) = &body.tail {
                    self.visit_tail(t, inner_loop_depth);
                }
                self.pop_scope();
                self.local_regions.remove(name);
            }
            ExprKind::Alloc { size, in_region, .. } => {
                if let Some(rn) = in_region {
                    if !self.local_regions.contains(rn) {
                        self.ineligible_reason =
                            Some(format!("alloc in outer region `{rn}` inside par loop"));
                    }
                } else if self.local_regions.is_empty() {
                    self.ineligible_reason = Some("alloc in outer region inside par loop".into());
                }
                self.visit_expr(size, inner_loop_depth);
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
                        self.visit_expr(cur, inner_loop_depth);
                        break;
                    };
                    self.visit_expr(cond, inner_loop_depth);
                    self.push_scope();
                    for st in &then_block.stmts {
                        self.visit_stmt(st, inner_loop_depth);
                    }
                    if let Some(t) = &then_block.tail {
                        self.visit_tail(t, inner_loop_depth);
                    }
                    self.pop_scope();
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            self.push_scope();
                            for st in &b.stmts {
                                self.visit_stmt(st, inner_loop_depth);
                            }
                            if let Some(t) = &b.tail {
                                self.visit_tail(t, inner_loop_depth);
                            }
                            self.pop_scope();
                            break;
                        }
                        Some(ElseBranch::If(ie)) => cur = ie,
                        None => break,
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.visit_expr(scrutinee, inner_loop_depth);
                for a in arms {
                    self.push_scope();
                    self.define_pat(&a.pattern);
                    self.visit_expr(&a.body, inner_loop_depth);
                    self.pop_scope();
                }
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::FieldAccess { target: inner, .. } => {
                self.visit_expr(inner, inner_loop_depth)
            }
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
                self.visit_expr(lhs, inner_loop_depth);
                self.visit_expr(rhs, inner_loop_depth);
            }
            ExprKind::Index { target, indices } => {
                self.visit_expr(target, inner_loop_depth);
                for idx in indices {
                    self.visit_expr(idx, inner_loop_depth);
                }
            }
            ExprKind::Call {
                callee,
                args,
                in_region,
            } => {
                if let Some(rn) = in_region {
                    if !self.local_regions.contains(rn) {
                        self.ineligible_reason =
                            Some(format!("region call in outer region `{rn}` inside par loop"));
                    }
                } else if let ExprKind::Path(cp) = &callee.kind {
                    if cp.segments.len() == 2
                        && cp.segments[1] == "new"
                        && self.all_fn_names.contains(&cp.segments[0])
                        && self.local_regions.is_empty()
                    {
                        self.ineligible_reason =
                            Some("soa table alloc in outer region inside par loop".into());
                    }
                }
                self.visit_expr(callee, inner_loop_depth);
                for a in args {
                    self.visit_expr(&a.value, inner_loop_depth);
                }
            }
            ExprKind::Tuple(es) | ExprKind::Array(es) => {
                for el in es {
                    self.visit_expr(el, inner_loop_depth);
                }
            }
            ExprKind::TensorNew { dims, args, .. } => {
                for d in dims {
                    self.visit_expr(d, inner_loop_depth);
                }
                for a in args {
                    self.visit_expr(&a.value, inner_loop_depth);
                }
            }
            ExprKind::Closure { params, body, .. } => {
                self.push_scope();
                for p in params {
                    if let Some(top) = self.local_scopes.last_mut() {
                        top.insert(p.name.clone());
                    }
                }
                self.visit_expr(body, inner_loop_depth);
                self.pop_scope();
            }
            ExprKind::ParReduce {
                init, iter, body, var, ..
            } => {
                self.has_inner_loop = true;
                self.visit_expr(init, inner_loop_depth);
                self.visit_expr(iter, inner_loop_depth);
                self.push_scope();
                if let Some(top) = self.local_scopes.last_mut() {
                    top.insert(var.clone());
                }
                for st in &body.stmts {
                    self.visit_stmt(st, inner_loop_depth + 1);
                }
                if let Some(t) = &body.tail {
                    self.visit_tail(t, inner_loop_depth + 1);
                }
                self.pop_scope();
            }
            _ => {}
        }
    }
}

fn detect_single_region_body(body: &Block) -> Option<(NodeId, String)> {
    if !body.stmts.is_empty() {
        return None;
    }
    if let Some(tail) = &body.tail {
        if let TailStmt::Expr(Expr {
            id,
            kind: ExprKind::Region { name, .. },
            ..
        }) = tail.as_ref()
        {
            return Some((*id, name.clone()));
        }
    }
    None
}

fn match_range(expr: &Expr) -> Option<(bool, &Expr, &Expr)> {
    if let ExprKind::Range {
        inclusive,
        start,
        end,
    } = &expr.kind
    {
        Some((*inclusive, start.as_ref(), end.as_ref()))
    } else {
        None
    }
}

fn is_int_zero(expr: &Expr) -> bool {
    matches!(&expr.kind, ExprKind::Literal(Literal::Int { value: 0, .. }))
}

fn is_int_one(expr: &Expr) -> bool {
    matches!(&expr.kind, ExprKind::Literal(Literal::Int { value: 1, .. }))
}

fn is_float_zero(expr: &Expr) -> bool {
    matches!(
        &expr.kind,
        ExprKind::Literal(Literal::Float { value, .. }) if *value == 0.0
    )
}

fn as_ident(expr: &Expr) -> Option<String> {
    if let ExprKind::Path(p) = &expr.kind {
        if p.segments.len() == 1 {
            return Some(p.segments[0].clone());
        }
    }
    None
}

fn as_slice_len_name(expr: &Expr) -> Option<String> {
    if let ExprKind::FieldAccess { target, field } = &expr.kind {
        if field == "len" {
            if let Some(id) = as_ident(target) {
                return Some(id);
            }
            if let ExprKind::FieldAccess { target: tbl, .. } = &target.kind {
                return as_ident(tbl);
            }
        }
    } else if let ExprKind::Call { callee, args, .. } = &expr.kind {
        if args.is_empty() {
            if let ExprKind::FieldAccess { target, field } = &callee.kind {
                if field == "len" {
                    if let Some(id) = as_ident(target) {
                        return Some(id);
                    }
                    if let ExprKind::FieldAccess { target: tbl, .. } = &target.kind {
                        return as_ident(tbl);
                    }
                }
            }
        }
    }
    None
}

fn match_pat_ident(pat: &Pattern) -> Option<String> {
    if let PatternKind::Path(p) = &pat.kind {
        if p.segments.len() == 1 {
            return Some(p.segments[0].clone());
        }
    }
    None
}

fn collect_pat_idents(pat: &Pattern, out: &mut HashSet<String>) {
    match &pat.kind {
        PatternKind::Path(p) if p.segments.len() == 1 => {
            out.insert(p.segments[0].clone());
        }
        PatternKind::Tuple(ps) | PatternKind::VariantTuple { patterns: ps, .. } => {
            for p in ps {
                collect_pat_idents(p, out);
            }
        }
        _ => {}
    }
}

fn collect_expr_idents(expr: &Expr, out: &mut HashSet<String>) {
    match &expr.kind {
        ExprKind::Path(p) if p.segments.len() == 1 => {
            out.insert(p.segments[0].clone());
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
            collect_expr_idents(lhs, out);
            collect_expr_idents(rhs, out);
        }
        ExprKind::Index { target, indices } => {
            collect_expr_idents(target, out);
            for i in indices {
                collect_expr_idents(i, out);
            }
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::FieldAccess { target: inner, .. } => collect_expr_idents(inner, out),
        ExprKind::Call { callee, args, .. } => {
            collect_expr_idents(callee, out);
            for a in args {
                collect_expr_idents(&a.value, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            for e in es {
                collect_expr_idents(e, out);
            }
        }
        ExprKind::If { .. } => {
            let mut cur = expr;
            loop {
                let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                else {
                    collect_expr_idents(cur, out);
                    break;
                };
                collect_expr_idents(cond, out);
                for s in &then_block.stmts {
                    if let Stmt::Tail(TailStmt::Expr(e)) = s {
                        collect_expr_idents(e, out);
                    }
                }
                if let Some(t) = &then_block.tail {
                    if let TailStmt::Expr(e) = t.as_ref() {
                        collect_expr_idents(e, out);
                    }
                }
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        for s in &b.stmts {
                            if let Stmt::Tail(TailStmt::Expr(e)) = s {
                                collect_expr_idents(e, out);
                            }
                        }
                        if let Some(t) = &b.tail {
                            if let TailStmt::Expr(e) = t.as_ref() {
                                collect_expr_idents(e, out);
                            }
                        }
                        break;
                    }
                    Some(ElseBranch::If(ie)) => cur = ie,
                    None => break,
                }
            }
        }
        _ => {}
    }
}

fn collect_invalidated_in_block(
    block: &Block,
    depth: usize,
    seen_top: &mut HashSet<String>,
    out: &mut HashSet<String>,
) {
    for s in &block.stmts {
        collect_invalidated_in_stmt(s, depth, seen_top, out);
    }
    if let Some(t) = &block.tail {
        collect_invalidated_in_tail(t, depth, seen_top, out);
    }
}

fn collect_invalidated_in_stmt(
    stmt: &Stmt,
    depth: usize,
    seen_top: &mut HashSet<String>,
    out: &mut HashSet<String>,
) {
    match stmt {
        Stmt::Tail(t) => collect_invalidated_in_tail(t, depth, seen_top, out),
        Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
            collect_invalidated_in_block(body, depth + 1, seen_top, out);
        }
        Stmt::For {
            var, iter, body, ..
        }
        | Stmt::ParFor {
            var, iter, body, ..
        } => {
            out.insert(var.clone());
            collect_invalidated_in_expr(iter, depth, seen_top, out);
            collect_invalidated_in_block(body, depth + 1, seen_top, out);
        }
        Stmt::While { cond, body, .. } => {
            collect_invalidated_in_expr(cond, depth, seen_top, out);
            collect_invalidated_in_block(body, depth + 1, seen_top, out);
        }
    }
}

fn collect_invalidated_in_tail(
    tail: &TailStmt,
    depth: usize,
    seen_top: &mut HashSet<String>,
    out: &mut HashSet<String>,
) {
    match tail {
        TailStmt::Let { pattern, init, .. } => {
            collect_invalidated_in_expr(init, depth, seen_top, out);
            let mut bound = HashSet::new();
            collect_pat_idents(pattern, &mut bound);
            for b in bound {
                if depth > 0 || !seen_top.insert(b.clone()) {
                    out.insert(b);
                }
            }
        }
        TailStmt::Assign { lhs, rhs, .. } => {
            if let Some(nm) = as_ident(lhs) {
                out.insert(nm);
            }
            collect_invalidated_in_expr(lhs, depth, seen_top, out);
            collect_invalidated_in_expr(rhs, depth, seen_top, out);
        }
        TailStmt::Return { value, .. } | TailStmt::Break { value, .. } => {
            if let Some(v) = value {
                collect_invalidated_in_expr(v, depth, seen_top, out);
            }
        }
        TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
            collect_invalidated_in_expr(cond, depth, seen_top, out);
        }
        TailStmt::Expr(e) => collect_invalidated_in_expr(e, depth, seen_top, out),
        TailStmt::Continue { .. } => {}
    }
}

fn collect_invalidated_in_expr(
    expr: &Expr,
    depth: usize,
    seen_top: &mut HashSet<String>,
    out: &mut HashSet<String>,
) {
    match &expr.kind {
        ExprKind::Unary {
            op: UnaryOp::RefMut,
            expr: inner,
        } => {
            if let Some(nm) = as_ident(inner) {
                out.insert(nm);
            }
            collect_invalidated_in_expr(inner, depth, seen_top, out);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::FieldAccess { target: inner, .. } => {
            collect_invalidated_in_expr(inner, depth, seen_top, out)
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
            collect_invalidated_in_expr(lhs, depth, seen_top, out);
            collect_invalidated_in_expr(rhs, depth, seen_top, out);
        }
        ExprKind::Block(b) => {
            collect_invalidated_in_block(b, depth + 1, seen_top, out);
        }
        ExprKind::Region { body: b, .. } => {
            collect_invalidated_in_block(b, depth, seen_top, out);
        }
        ExprKind::If { .. } => {
            let mut cur = expr;
            let mut d = depth;
            loop {
                let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                else {
                    collect_invalidated_in_expr(cur, d, seen_top, out);
                    break;
                };
                collect_invalidated_in_expr(cond, d, seen_top, out);
                collect_invalidated_in_block(then_block, d + 1, seen_top, out);
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        collect_invalidated_in_block(b, d + 1, seen_top, out);
                        break;
                    }
                    Some(ElseBranch::If(e)) => {
                        cur = e;
                        d += 1;
                    }
                    None => break,
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_invalidated_in_expr(scrutinee, depth, seen_top, out);
            for a in arms {
                collect_pat_idents(&a.pattern, out);
                collect_invalidated_in_expr(&a.body, depth + 1, seen_top, out);
            }
        }
        ExprKind::Call { callee, args, .. } => {
            collect_invalidated_in_expr(callee, depth, seen_top, out);
            for a in args {
                collect_invalidated_in_expr(&a.value, depth, seen_top, out);
            }
        }
        ExprKind::Index { target, indices } => {
            collect_invalidated_in_expr(target, depth, seen_top, out);
            for i in indices {
                collect_invalidated_in_expr(i, depth, seen_top, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            for e in es {
                collect_invalidated_in_expr(e, depth, seen_top, out);
            }
        }
        ExprKind::ParReduce {
            init, iter, body, ..
        } => {
            collect_invalidated_in_expr(init, depth, seen_top, out);
            collect_invalidated_in_expr(iter, depth, seen_top, out);
            collect_invalidated_in_block(body, depth + 1, seen_top, out);
        }
        ExprKind::Closure { body, .. } => {
            collect_invalidated_in_expr(body, depth + 1, seen_top, out)
        }
        ExprKind::Alloc { size, .. } => collect_invalidated_in_expr(size, depth, seen_top, out),
        ExprKind::TensorNew { dims, args, .. } => {
            for d in dims {
                collect_invalidated_in_expr(d, depth, seen_top, out);
            }
            for a in args {
                collect_invalidated_in_expr(&a.value, depth, seen_top, out);
            }
        }
        _ => {}
    }
}

fn match_slice_elem_1d(expr: &Expr) -> Option<(String, String)> {
    let ExprKind::Index { target, indices } = &expr.kind else {
        return None;
    };
    if indices.len() != 1 {
        return None;
    }
    Some((as_ident(target)?, as_ident(&indices[0])?))
}

fn is_slice_elem(expr: &Expr, slice: &str, idx_var: &str) -> bool {
    match_slice_elem_1d(expr).is_some_and(|(s, i)| s == slice && i == idx_var)
}

fn is_pure_math_builtin_name(name: &str) -> bool {
    matches!(
        name,
        "abs"
            | "fabs"
            | "sqrt"
            | "sin"
            | "cos"
            | "tan"
            | "atan"
            | "atan2"
            | "tanh"
            | "exp"
            | "log"
            | "floor"
            | "ceil"
            | "round"
            | "pow"
            | "min"
            | "max"
            | "relu"
            | "gelu"
            | "silu"
            | "sigmoid"
            | "softmax"
            | "bias_relu"
            | "prng_f64"
            | "prng_u64"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "rotl32"
            | "rotr32"
            | "rotl64"
            | "rotr64"
            | "bswap16"
            | "bswap32"
            | "bswap64"
            | "clz32"
            | "ctz32"
            | "clz64"
            | "ctz64"
            | "popcnt32"
            | "popcnt64"
            | "bitcast_f32_u32"
            | "bitcast_u32_f32"
            | "bitcast_f64_u64"
            | "bitcast_u64_f64"
            | "load_le32"
            | "load_be32"
    )
}

fn substitute_lets_checked(
    expr: &Expr,
    env: &HashMap<String, (Expr, HashSet<String>)>,
    invalidated_lets: &HashSet<String>,
) -> Option<Expr> {
    if let ExprKind::Path(p) = &expr.kind {
        if p.segments.len() == 1 {
            let nm = &p.segments[0];
            if invalidated_lets.contains(nm) {
                return None;
            }
            if let Some((bound, _)) = env.get(nm) {
                return Some(bound.clone());
            }
        }
    }
    let mut cloned = expr.clone();
    match &mut cloned.kind {
        ExprKind::Binary { lhs, rhs, .. } => {
            *lhs = Box::new(substitute_lets_checked(lhs, env, invalidated_lets)?);
            *rhs = Box::new(substitute_lets_checked(rhs, env, invalidated_lets)?);
        }
        ExprKind::Unary { expr: inner, .. } => {
            *inner = Box::new(substitute_lets_checked(inner, env, invalidated_lets)?);
        }
        _ => {}
    }
    Some(cloned)
}

impl<'a> FnAnalyzer<'a> {
    fn is_pure_loop_invariant_f32(&self, expr: &Expr, loop_var: &str) -> bool {
        if expr.id != NodeId(0) {
            if let Some(ht) = self.hir.node_types.get(&expr.id) {
                if !matches!(ht, HirType::Float(32)) {
                    return false;
                }
            }
        }
        match &expr.kind {
            ExprKind::Literal(Literal::Float { suffix, .. }) => {
                suffix.is_none() || suffix.as_deref() == Some("f32")
            }
            ExprKind::Path(p) => {
                if p.segments.len() != 1 {
                    return false;
                }
                let nm = &p.segments[0];
                if nm == loop_var
                    || matches!(
                        nm.as_str(),
                        "px" | "py" | "pz" | "vx" | "vy" | "vz" | "mass" | "energy"
                    )
                {
                    return false;
                }
                if let Some(ht) = self.var_types.get(nm) {
                    return matches!(ht, HirType::Float(32));
                }
                expr.id != NodeId(0)
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.is_pure_loop_invariant_f32(inner, loop_var),
            ExprKind::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div,
                lhs,
                rhs,
            } => {
                self.is_pure_loop_invariant_f32(lhs, loop_var)
                    && self.is_pure_loop_invariant_f32(rhs, loop_var)
            }
            _ => false,
        }
    }
}

fn expr_struct_eq(a: &Expr, b: &Expr) -> bool {
    match (&a.kind, &b.kind) {
        (ExprKind::Path(pa), ExprKind::Path(pb)) => pa.as_joined() == pb.as_joined(),
        (
            ExprKind::Literal(Literal::Float { value: va, .. }),
            ExprKind::Literal(Literal::Float { value: vb, .. }),
        ) => va.to_bits() == vb.to_bits(),
        (
            ExprKind::Literal(Literal::Int { value: va, .. }),
            ExprKind::Literal(Literal::Int { value: vb, .. }),
        ) => va == vb,
        (
            ExprKind::Unary { op: oa, expr: ea },
            ExprKind::Unary { op: ob, expr: eb },
        ) => oa == ob && expr_struct_eq(ea, eb),
        (
            ExprKind::Binary { op: oa, lhs: la, rhs: ra },
            ExprKind::Binary { op: ob, lhs: lb, rhs: rb },
        ) => {
            oa == ob
                && ((expr_struct_eq(la, lb) && expr_struct_eq(ra, rb))
                    || (matches!(oa, BinOp::Add | BinOp::Mul)
                        && expr_struct_eq(la, rb)
                        && expr_struct_eq(ra, lb)))
        }
        (
            ExprKind::Index { target: ta, indices: ia },
            ExprKind::Index { target: tb, indices: ib },
        ) => {
            ia.len() == ib.len()
                && expr_struct_eq(ta, tb)
                && ia.iter().zip(ib.iter()).all(|(x, y)| expr_struct_eq(x, y))
        }
        _ => false,
    }
}

fn match_binary_comm(expr: &Expr, op: BinOp) -> Option<(&Expr, &Expr)> {
    let ExprKind::Binary { op: eop, lhs, rhs } = &expr.kind else {
        return None;
    };
    if *eop == op {
        Some((lhs.as_ref(), rhs.as_ref()))
    } else {
        None
    }
}

fn match_binary_add(expr: &Expr) -> Option<(&Expr, &Expr)> {
    match_binary_comm(expr, BinOp::Add)
}

fn match_binary_mul(expr: &Expr) -> Option<(&Expr, &Expr)> {
    match_binary_comm(expr, BinOp::Mul)
}

fn match_mul_with_slice_elem(expr: &Expr, slice: &str, idx_var: &str) -> Option<Expr> {
    let (l, r) = match_binary_mul(expr)?;
    if is_slice_elem(l, slice, idx_var) {
        Some(r.clone())
    } else if is_slice_elem(r, slice, idx_var) {
        Some(l.clone())
    } else {
        None
    }
}

fn match_pos_update(
    rhs: &Expr,
    pos_slice: &str,
    vel_slice: &str,
    vel_rhs: &Expr,
    idx_var: &str,
    allow_vel_slice_read: bool,
) -> Option<Expr> {
    let (l, r) = match_binary_add(rhs)?;
    let vel_dt = if is_slice_elem(l, pos_slice, idx_var) {
        r
    } else if is_slice_elem(r, pos_slice, idx_var) {
        l
    } else {
        return None;
    };
    let (vl, vr) = match_binary_mul(vel_dt)?;
    if (allow_vel_slice_read && is_slice_elem(vl, vel_slice, idx_var)) || expr_struct_eq(vl, vel_rhs)
    {
        Some(vr.clone())
    } else if (allow_vel_slice_read && is_slice_elem(vr, vel_slice, idx_var))
        || expr_struct_eq(vr, vel_rhs)
    {
        Some(vl.clone())
    } else {
        None
    }
}

fn is_half_literal(expr: &Expr) -> bool {
    matches!(
        &expr.kind,
        ExprKind::Literal(Literal::Float { value, .. }) if (*value - 0.5).abs() < 1e-6
    )
}

fn is_vel_sq(
    expr: &Expr,
    vel_slice: &str,
    vel_rhs: &Expr,
    idx_var: &str,
    allow_vel_slice_read: bool,
) -> bool {
    let Some((l, r)) = match_binary_mul(expr) else {
        return false;
    };
    (allow_vel_slice_read && is_slice_elem(l, vel_slice, idx_var) && is_slice_elem(r, vel_slice, idx_var))
        || (expr_struct_eq(l, vel_rhs) && expr_struct_eq(r, vel_rhs))
}

fn extract_sum_of_three_terms<'a>(expr: &'a Expr) -> Option<Vec<&'a Expr>> {
    let (l, r) = match_binary_add(expr)?;
    if let Some((ll, lr)) = match_binary_add(l) {
        return Some(vec![ll, lr, r]);
    }
    if let Some((rl, rr)) = match_binary_add(r) {
        return Some(vec![l, rl, rr]);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn match_kinetic_energy(
    expr: &Expr,
    idx_var: &str,
    vx_rhs: &Expr,
    vy_rhs: &Expr,
    vz_rhs: &Expr,
    allow_vx_read: bool,
    allow_vy_read: bool,
    allow_vz_read: bool,
) -> bool {
    // Flatten product factors of `expr`: expect {0.5, mass[i], v2}
    let Some((l, r)) = match_binary_mul(expr) else {
        return false;
    };
    let mut factors = Vec::new();
    if let Some((ll, lr)) = match_binary_mul(l) {
        factors.push(ll);
        factors.push(lr);
        factors.push(r);
    } else if let Some((rl, rr)) = match_binary_mul(r) {
        factors.push(l);
        factors.push(rl);
        factors.push(rr);
    } else {
        return false;
    }

    let has_half = factors.iter().any(|f| is_half_literal(f));
    let has_mass = factors.iter().any(|f| is_slice_elem(f, "mass", idx_var));
    let v2_cand = factors
        .iter()
        .find(|f| !is_half_literal(f) && !is_slice_elem(f, "mass", idx_var));
    let (Some(v2_expr),) = (v2_cand,) else {
        return false;
    };
    if !has_half || !has_mass {
        return false;
    }
    let Some(terms) = extract_sum_of_three_terms(v2_expr) else {
        return false;
    };
    let has_vx2 = terms
        .iter()
        .any(|t| is_vel_sq(t, "vx", vx_rhs, idx_var, allow_vx_read));
    let has_vy2 = terms
        .iter()
        .any(|t| is_vel_sq(t, "vy", vy_rhs, idx_var, allow_vy_read));
    let has_vz2 = terms
        .iter()
        .any(|t| is_vel_sq(t, "vz", vz_rhs, idx_var, allow_vz_read));
    has_vx2 && has_vy2 && has_vz2
}

fn expr_equiv(a: &Expr, b: &Expr) -> bool {
    match (&a.kind, &b.kind) {
        (ExprKind::Path(pa), ExprKind::Path(pb)) => pa.as_joined() == pb.as_joined(),
        (
            ExprKind::Literal(Literal::Int { value: va, .. }),
            ExprKind::Literal(Literal::Int { value: vb, .. }),
        ) => va == vb,
        _ => false,
    }
}

/// Match `slice[row_var * stride + col_var]`.
fn match_2d_index(expr: &Expr, row_var: &str, col_var: &str) -> Option<(String, Expr)> {
    let ExprKind::Index { target, indices } = &expr.kind else {
        return None;
    };
    if indices.len() != 1 {
        return None;
    }
    let slice_name = as_ident(target)?;
    let ExprKind::Binary {
        op: BinOp::Add,
        lhs,
        rhs,
    } = &indices[0].kind
    else {
        return None;
    };
    let (mul_expr, col_expr) = if as_ident(rhs).as_deref() == Some(col_var) {
        (lhs.as_ref(), rhs.as_ref())
    } else if as_ident(lhs).as_deref() == Some(col_var) {
        (rhs.as_ref(), lhs.as_ref())
    } else {
        return None;
    };
    let _ = col_expr;
    let ExprKind::Binary {
        op: BinOp::Mul,
        lhs: ml,
        rhs: mr,
    } = &mul_expr.kind
    else {
        return None;
    };
    if as_ident(ml).as_deref() == Some(row_var) {
        Some((slice_name, mr.as_ref().clone()))
    } else if as_ident(mr).as_deref() == Some(row_var) {
        Some((slice_name, ml.as_ref().clone()))
    } else {
        None
    }
}

/// Match `acc += a[i * k + p] * b[p * n + j]` or `acc = acc + a[...] * b[...]`.
fn match_gemm_mac(
    stmt: &Stmt,
    acc_var: &str,
    i_var: &str,
    j_var: &str,
    p_var: &str,
) -> Option<(String, Expr, String, Expr)> {
    let Stmt::Tail(TailStmt::Assign { lhs, op, rhs, .. }) = stmt else {
        return None;
    };
    if as_ident(lhs).as_deref() != Some(acc_var) {
        return None;
    }
    let prod_expr = match op {
        AssignOp::AddAssign => rhs,
        AssignOp::Assign => {
            let ExprKind::Binary {
                op: BinOp::Add,
                lhs: al,
                rhs: ar,
            } = &rhs.kind
            else {
                return None;
            };
            if as_ident(al).as_deref() == Some(acc_var) {
                ar.as_ref()
            } else if as_ident(ar).as_deref() == Some(acc_var) {
                al.as_ref()
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let ExprKind::Binary {
        op: BinOp::Mul,
        lhs: ml,
        rhs: mr,
    } = &prod_expr.kind
    else {
        return None;
    };
    if let (Some((an, ks)), Some((bn, ns))) = (
        match_2d_index(ml, i_var, p_var),
        match_2d_index(mr, p_var, j_var),
    ) {
        Some((an, ks, bn, ns))
    } else if let (Some((an, ks)), Some((bn, ns))) = (
        match_2d_index(mr, i_var, p_var),
        match_2d_index(ml, p_var, j_var),
    ) {
        Some((an, ks, bn, ns))
    } else {
        None
    }
}

fn match_bias_index(expr: &Expr, j_var: &str) -> Option<String> {
    let ExprKind::Index { target, indices } = &expr.kind else {
        return None;
    };
    if indices.len() == 1 && as_ident(&indices[0]).as_deref() == Some(j_var) {
        as_ident(target)
    } else {
        None
    }
}

fn match_gemm_epilogue(
    expr: &Expr,
    base_var: &str,
    j_var: &str,
    existing_bias: Option<&str>,
) -> Option<(Option<String>, bool)> {
    // 1. Direct `acc` or `z`
    if as_ident(expr).as_deref() == Some(base_var) {
        return Some((existing_bias.map(ToString::to_string), false));
    }
    // 2. `acc + bias[j]` or `bias[j] + acc`
    if let ExprKind::Binary {
        op: BinOp::Add,
        lhs,
        rhs,
    } = &expr.kind
    {
        if existing_bias.is_some() {
            return None;
        }
        if as_ident(lhs).as_deref() == Some(base_var) {
            if let Some(bn) = match_bias_index(rhs, j_var) {
                return Some((Some(bn), false));
            }
        } else if as_ident(rhs).as_deref() == Some(base_var) {
            if let Some(bn) = match_bias_index(lhs, j_var) {
                return Some((Some(bn), false));
            }
        }
    }
    // 3. `if z > 0.0 { z } else { 0.0 }` or `if 0.0 < z { z } else { 0.0 }`
    if let ExprKind::If {
        cond,
        then_block,
        else_branch: Some(ElseBranch::Block(else_block)),
    } = &expr.kind
    {
        if let (
            Some(TailStmt::Expr(then_e)),
            Some(TailStmt::Expr(else_e)),
        ) = (then_block.tail.as_deref(), else_block.tail.as_deref())
        {
            if then_block.stmts.is_empty() && else_block.stmts.is_empty() && is_float_zero(else_e)
            {
                let cond_matches = match &cond.kind {
                    ExprKind::Binary {
                        op: BinOp::Gt | BinOp::Ge,
                        lhs,
                        rhs,
                    } => is_float_zero(rhs) && as_ident(lhs).as_deref() == Some(base_var),
                    ExprKind::Binary {
                        op: BinOp::Lt | BinOp::Le,
                        lhs,
                        rhs,
                    } => is_float_zero(lhs) && as_ident(rhs).as_deref() == Some(base_var),
                    _ => false,
                };
                if cond_matches && as_ident(then_e).as_deref() == Some(base_var) {
                    return Some((existing_bias.map(ToString::to_string), true));
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use phase_egraph::optimize_hir;
    use phase_hir::check_program;
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    fn analyze_src(src: &str) -> ParallelPlan {
        let toks = tokenize(0, src).expect("lex");
        let prog = parse_program(&toks).expect("parse");
        let mut hir = check_program(&prog).expect("hir");
        let model = HardwareCostModel::m5_pro();
        let report = optimize_hir(&prog, &mut hir, &model);
        analyze_parallel(&prog, &hir, &report.plan, &model)
    }

    #[test]
    fn test_split_scalar_slice_abi_and_noalias_classification() {
        let src = include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph");
        let plan = analyze_src(src);
        assert!(plan.is_split_slice_fn("dot"));
        assert!(plan.is_split_slice_fn("norm2"));
        assert_eq!(
            plan.split_slice_fns.get("dot"),
            Some(&vec![
                SplitParamAbi::SplitSlice { is_mut: false },
                SplitParamAbi::SplitSlice { is_mut: false },
            ])
        );
        assert!(plan.uses_par_runtime);
        assert_eq!(plan.report.gcd_par_reduce_count, 1);
    }

    #[test]
    fn test_gemm_and_bias_relu_pattern_recognition_cpu_and_gpu() {
        let gpu_src = include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph");
        let gpu_plan = analyze_src(gpu_src);
        assert!(gpu_plan.uses_metal);
        assert!(!gpu_plan.uses_sme2);
        assert_eq!(gpu_plan.gemm_kernels.len(), 1);
        let gk = gpu_plan.gemm_kernels.values().next().unwrap();
        assert_eq!(gk.target, ExecutionTarget::Metal4Gpu);
        assert!(!gk.apply_relu);
        assert!(gk.bias_name.is_none());

        let cpu_fused = r#"
pub fn gemm_bias_relu(
  a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32],
  m: usize, n: usize, k: usize
)
  requires a.len == m * k && b.len == k * n && bias.len == n && c.len == m * n
{
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0f32
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      let z = acc + bias[j]
      c[i * n + j] = if z > 0.0f32 { z } else { 0.0f32 }
    }
  }
}
"#;
        let cpu_plan = analyze_src(cpu_fused);
        assert!(cpu_plan.uses_sme2);
        assert!(!cpu_plan.uses_metal);
        assert_eq!(cpu_plan.gemm_kernels.len(), 1);
        let ck = cpu_plan.gemm_kernels.values().next().unwrap();
        assert_eq!(ck.target, ExecutionTarget::Sme2Fmopa32x32);
        assert_eq!(ck.bias_name.as_deref(), Some("bias"));
        assert!(ck.apply_relu);
        assert!(!ck.is_f64);
    }

    #[test]
    fn test_pagerank_proven_lengths_and_hoisted_region_ecs() {
        let pr_src = include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph");
        let pr_plan = analyze_src(pr_src);
        assert!(pr_plan.uses_par_runtime);
        assert_eq!(pr_plan.report.gcd_par_for_count, 1);
        assert_eq!(pr_plan.report.gcd_par_reduce_count, 1);

        let par_for_plan = pr_plan
            .par_loops
            .values()
            .find(|p| matches!(p.kind, ParLoopKind::ParFor))
            .unwrap();
        assert!(par_for_plan.thunk_eligible);
        assert!(par_for_plan.proven_len_slices.contains(&"next".to_string()));
        assert!(par_for_plan.proven_len_slices.contains(&"rank".to_string()));
        assert!(par_for_plan
            .proven_len_plus1_slices
            .contains(&"row_ptr".to_string()));
        assert!(par_for_plan.noalias_mut_slices.contains(&"next".to_string()));

        let par_red_plan = pr_plan
            .par_loops
            .values()
            .find(|p| matches!(p.kind, ParLoopKind::ParReduce { .. }))
            .unwrap();
        assert!(par_red_plan.thunk_eligible);
        assert!(par_red_plan.allows_reassoc_fp);
        assert!(par_red_plan.noalias_mut_slices.contains(&"rank".to_string()));

        let ecs_src = include_str!("../../../examples/stage2/04_gamedev_ecs_frame_ml.ph");
        let ecs_plan = analyze_src(ecs_src);
        assert_eq!(ecs_plan.report.hoisted_region_count, 1);
        assert!(ecs_plan.uses_par_runtime);
    }

    #[test]
    fn test_metal_ecs_pattern_validation_and_length_eq_invalidation() {
        let valid_ecs = r#"
#gpu
pub fn ecs_step(
  px: &mut [f32], py: &mut [f32], pz: &mut [f32],
  vx: &mut [f32], vy: &mut [f32], vz: &mut [f32],
  mass: &[f32], energy: &mut [f32],
  n: usize, dt: f32, damping: f32, gravity: f32
)
  requires px.len == n && py.len == n && pz.len == n && vx.len == n && vy.len == n && vz.len == n && mass.len == n && energy.len == n
{
  par for i in 0..n {
    let nvx = vx[i] * damping
    let nvy = (vy[i] + gravity * dt) * damping
    let nvz = vz[i] * damping
    vx[i] = nvx
    vy[i] = nvy
    vz[i] = nvz
    px[i] = px[i] + nvx * dt
    py[i] = py[i] + nvy * dt
    pz[i] = pz[i] + nvz * dt
    energy[i] = 0.5f32 * mass[i] * (nvx * nvx + nvy * nvy + nvz * nvz)
  }
}
"#;
        let vplan = analyze_src(valid_ecs);
        assert_eq!(vplan.metal_ecs.len(), 1);
        assert!(vplan.uses_metal);

        let bogus_ecs = r#"
#gpu
pub fn bogus_ecs(
  px: &mut [f32], py: &mut [f32], pz: &mut [f32],
  vx: &mut [f32], vy: &mut [f32], vz: &mut [f32],
  mass: &[f32], energy: &mut [f32],
  n: usize
) {
  par for i in 0..n {
    vx[i] = 1.0f32
    vy[i] = 2.0f32
    vz[i] = 3.0f32
    px[i] = 4.0f32
    py[i] = 5.0f32
    pz[i] = 6.0f32
    energy[i] = mass[i] + 7.0f32
  }
}
"#;
        let bplan = analyze_src(bogus_ecs);
        assert!(bplan.metal_ecs.is_empty(), "bogus ECS formula must NOT match MetalEcsKernelPlan");

        // LengthEqContext must invalidate mutated slices/bounds
        let mut_slice_src = r#"
pub fn f(mut s: &mut [f64], small: &mut [f64], n: usize, flag: bool)
  requires n <= s.len && s.len == n
{
  if flag {
    s = small
  }
  par for i in 0..n {
    s[i] = 1.0
  }
}
"#;
        let mplan = analyze_src(mut_slice_src);
        let lp = mplan.par_loops.values().next().unwrap();
        assert!(!lp.proven_len_slices.contains(&"s".to_string()));
    }
}
